from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "data" / "models"
REPORTS = ROOT / "reports"
PROC.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

# ─── Конфиг (зафиксирован дизайн-доком, Этапы 1-2) ───────────────────────────────────────
TICKERS = [
    "SBER",
    "GAZP",
    "LKOH",
    "GMKN",
    "YDEX",
    "ROSN",
    "TATN",
    "MGNT",
    "MTSS",
    "NVTK",
    "PLZL",
    "CHMF",
    "NLMK",
    "AFKS",
    "VTBR",
]

SECTOR_MAP = {
    "SBER": "banking",
    "VTBR": "banking",
    "GAZP": "oil_gas",
    "ROSN": "oil_gas",
    "TATN": "oil_gas",
    "LKOH": "oil_gas",
    "NVTK": "oil_gas",
    "GMKN": "metals_mining",
    "PLZL": "metals_mining",
    "CHMF": "steel",
    "NLMK": "steel",
    "MGNT": "retail",
    "MTSS": "telecom_it",
    "YDEX": "telecom_it",
    "AFKS": "holding",
}

HORIZONS = [1, 2, 3, 5]  # торговых дней (AINV-003)
H_MAX = 5  # максимальный горизонт метки → зазор purge (Этап 2.2)
FLAT_THRESHOLD = 0.005  # ±0.5% — порог flat (Этап 2.1)
WINSOR_SIGMA = 3.0  # winsorization целевого return_pct на ±3σ (Этап 2.3)
LAG_CLIP = 10.0  # clip лаговых return-фичей на ±10% (Этап 2.3)
SEED = 42
N_BOOT = 1000  # итерации paired bootstrap (Этап 2.1/3.1)

# Walk-forward: 3 фолда (Этап 2.2) + финальный hold-out 2025-08..2025-11
CV_FOLDS = [
    {
        "fold": 1,
        "train_end": "2025-03-31",
        "val": ("2025-04-01", "2025-04-30"),
        "test": ("2025-05-01", "2025-05-31"),
    },
    {
        "fold": 2,
        "train_end": "2025-04-30",
        "val": ("2025-05-01", "2025-05-31"),
        "test": ("2025-06-01", "2025-06-30"),
    },
    {
        "fold": 3,
        "train_end": "2025-05-31",
        "val": ("2025-06-01", "2025-06-30"),
        "test": ("2025-07-01", "2025-07-31"),
    },
]
HOLDOUT = {
    "fold": "holdout",
    "train_end": "2025-06-30",
    "val": ("2025-07-01", "2025-07-31"),
    "test": ("2025-08-01", "2025-11-13"),
}

CAT_FEATURES = ["ticker", "sector"]
LAGGED_RET_FEATURES = [f"ret_lag_{k}" for k in [1, 2, 3, 5, 10, 20]]


# ─── 1. Загрузка и предобработка сырых данных (Этап 2.3 п.1-2) ──────────────────────────


def load_ohlcv(source: str = "auto") -> tuple[pd.DataFrame, str]:
    """Загрузка OHLCV + предобработка:
    (1) dropna(subset=['close']) — переходные дни корпоративных действий (Этап 1.2 п.7);
    (2) adjust_corporate_actions — forward-adjust цен по официальным коэффициентам
        эмитентов из reference-справочника (Этап 1.2 п.1). Для TradingView-источника
        ряд уже сплит-adjusted — шаг остаётся как контроль качества (|ret| < 50%).
    Возвращает (dataframe, название источника).
    """
    candidates = {"tv": RAW / "ohlcv_tv_all.csv", "moex": RAW / "ohlcv_all.csv"}
    if source == "auto":
        path = candidates["tv"] if candidates["tv"].exists() else candidates["moex"]
    else:
        path = candidates[source]
    src_name = (
        "tradingview (fallback, split-adjusted)"
        if path.name.startswith("ohlcv_tv")
        else "moex iss (canonical)"
    )

    df = pd.read_csv(path, parse_dates=["TRADEDATE"])
    df = df.rename(
        columns={
            "TRADEDATE": "date",
            "SECID": "ticker",
            "SHORTNAME": "name",
            "OPEN": "open",
            "HIGH": "high",
            "LOW": "low",
            "CLOSE": "close",
            "VOLUME": "volume",
            "VALUE": "value",
        }
    )
    df["ticker"] = df["ticker"].astype(str)
    df = df[df["ticker"].isin(TICKERS)].copy()
    df["sector"] = df["ticker"].map(SECTOR_MAP)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    n_raw = len(df)
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    n_dropped = n_raw - len(df)

    df["ret_raw"] = df.groupby("ticker")["close"].pct_change(fill_method=None)

    # corporate actions: |ret| > 50% — сигнал; корректировка ТОЛЬКО по официальным
    # коэффициентам из справочника (ratio-поправка не используется — см. Этап 1.2)
    n_adjusted, n_unresolved = 0, 0
    factors_path = ROOT / "data" / "reference" / "corporate_action_factors.csv"
    if factors_path.exists():
        factors = pd.read_csv(factors_path, parse_dates=["event_date"])
        factor_map = {
            (r.ticker, r.event_date.date()): float(r.factor) for r in factors.itertuples()
        }
        price_cols = ["open", "high", "low", "close"]
        events = df.index[df["ret_raw"].abs() > 0.50]
        for idx in events:
            tk, dt_ = df.loc[idx, "ticker"], df.loc[idx, "date"].date()
            if (tk, dt_) in factor_map:
                mask = (df["ticker"] == tk) & (df["date"] < pd.Timestamp(dt_))
                df.loc[mask, price_cols] *= factor_map[(tk, dt_)]
                n_adjusted += 1
            else:
                n_unresolved += 1
                print(f"[WARN] |ret|>50% без коэффициента: {tk} {dt_} — NEEDS_MANUAL_REVIEW")
    df["ret"] = df.groupby("ticker")["close"].pct_change(fill_method=None)

    max_ret = float(df["ret"].abs().max())
    if max_ret > 0.50:
        print(f"[WARN] после adjustment max|ret| = {max_ret:.1%} > 50% — проверьте данные")

    print(
        f"[load] источник: {src_name}; строк: {len(df)} (dropped close-NaN: {n_dropped}); "
        f"adjusted events: {n_adjusted}, unresolved: {n_unresolved}; "
        f"max|ret| = {max_ret:.1%}; период {df['date'].min().date()}..{df['date'].max().date()}"
    )
    return df, src_name


def load_macro() -> pd.DataFrame | None:
    """Макро-ряды для MVP-фичей (Этап 2.4): IMOEX, Brent, USD/RUB + ключевая
    ставка ЦБ. Все значения causal: на дату t модель знает только t и раньше."""
    path = RAW / "macro_tv.csv"
    if not path.exists():
        return None
    m = pd.read_csv(path, parse_dates=["date"])
    # ключевая ставка приходит в macro_tv.csv (CBR hd_base, объединён при загрузке);
    # на всякий случай поддержан отдельный key_rate.csv
    if "key_rate" not in m.columns or m["key_rate"].notna().sum() == 0:
        kr_path = RAW / "key_rate.csv"
        if kr_path.exists():
            kr = pd.read_csv(kr_path, parse_dates=["date"])
            m = m.merge(kr, on="date", how="left")
    m = m.sort_values("date").reset_index(drop=True)
    for col in ["imoex_close", "brent_close", "usdrub_close", "key_rate"]:
        if col in m.columns:
            m[col] = m[col].ffill()
    return m


# ─── 2. Feature engineering (все фичи causal) ────────────────────────────────────────────


def build_features(
    df: pd.DataFrame, macro: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Генерация фичей на adjusted OHLCV. Baseline set (~25 фичей, Этап 2.3):
    лаги ret (1/2/3/5/10/20), RSI-14, MACD, BB width, ATR-14, OBV-flow,
    объём (2), волатильность (3), календарь (3), cross-sectional (2),
    категориальные ticker/sector.

    MVP extension (Этап 2.4; новостной блок недоступен — исторических новостей
    за бэктест-окно нет, см. Этап 1.3 п.5): macro_features (ключевая ставка,
    USD/RUB, Brent), market context (IMOEX), relative strength, sector momentum,
    momentum, MA-дистанция — 15 фичей.

    Возвращает (dataframe, baseline_feature_list, mvp_extra_feature_list).
    """
    out = df.copy()
    out["ret_pct"] = out.groupby("ticker", sort=False)["ret"].transform(lambda s: s * 100)
    g = out.groupby("ticker", sort=False)

    # Лаговые доходности (в %)
    for k in [1, 2, 3, 5, 10, 20]:
        out[f"ret_lag_{k}"] = g["ret_pct"].shift(k)

    # RSI-14
    delta = g["close"].diff()
    avg_gain = (
        delta.clip(lower=0)
        .groupby(out["ticker"], sort=False)
        .transform(lambda s: s.rolling(14, min_periods=14).mean())
    )
    avg_loss = (
        (-delta.clip(upper=0))
        .groupby(out["ticker"], sort=False)
        .transform(lambda s: s.rolling(14, min_periods=14).mean())
    )
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi_14"] = 100 - 100 / (1 + rs)

    # MACD (12/26/9), нормированный на цену
    ema12 = g["close"].transform(lambda s: s.ewm(span=12, adjust=False).mean())
    ema26 = g["close"].transform(lambda s: s.ewm(span=26, adjust=False).mean())
    macd = ema12 - ema26
    macd_sig = macd.groupby(out["ticker"], sort=False).transform(
        lambda s: s.ewm(span=9, adjust=False).mean()
    )
    out["macd_pct"] = macd / out["close"] * 100
    out["macd_signal_pct"] = macd_sig / out["close"] * 100

    # Bollinger Bands width (20, 2σ): (upper − lower)/close = 4σ/close
    std20 = g["close"].transform(lambda s: s.rolling(20, min_periods=20).std())
    out["bb_width_pct"] = 4 * std20 / out["close"] * 100

    # ATR-14 (% от цены)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - g["close"].shift(1)).abs(),
            (out["low"] - g["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14_pct"] = (
        tr.groupby(out["ticker"], sort=False).transform(
            lambda s: s.rolling(14, min_periods=14).mean()
        )
        / out["close"]
        * 100
    )

    # OBV → нормированный signed volume flow за 10 дней (сырой OBV нестационарен)
    direction = np.sign(out["ret"].fillna(0.0))
    obv = (direction * out["volume"]).groupby(out["ticker"], sort=False).cumsum()
    obv_diff10 = obv.groupby(out["ticker"], sort=False).diff(10)
    vol_sum10 = g["volume"].transform(lambda s: s.rolling(10, min_periods=10).sum())
    out["obv_flow_10d"] = obv_diff10 / vol_sum10.replace(0, np.nan)

    # Объём
    out["log_volume"] = np.log(out["volume"].replace(0, np.nan))
    vol_ma5 = g["volume"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    vol_ma20 = g["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    out["volume_ratio_5d_20d"] = vol_ma5 / vol_ma20.replace(0, np.nan)

    # Волатильность + cross-sectional ранги (через pivot — быстро и без циклов)
    ret_wide = out.pivot(index="date", columns="ticker", values="ret_pct")
    vol20 = ret_wide.rolling(20, min_periods=15).std()
    vol60 = ret_wide.rolling(60, min_periods=40).std()
    for name, wide in [
        ("vol_20d", vol20),
        ("vol_60d", vol60),
        ("vol_rank_cs", vol20.rank(axis=1, pct=True)),
        ("rank_ret_1d_cs", ret_wide.rank(axis=1, pct=True)),
    ]:
        long = wide.rename_axis("date").stack().rename(name).reset_index()
        out = out.merge(long, on=["date", "ticker"], how="left")

    # Календарь (торговый календарь MOEX — is_month_end = последний торговый день месяца)
    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["is_month_end"] = out["date"] == out.groupby(out["date"].dt.to_period("M"))[
        "date"
    ].transform("max")

    baseline_features = (
        LAGGED_RET_FEATURES
        + [
            "rsi_14",
            "macd_pct",
            "macd_signal_pct",
            "bb_width_pct",
            "atr_14_pct",
            "obv_flow_10d",
            "log_volume",
            "volume_ratio_5d_20d",
            "vol_20d",
            "vol_60d",
            "vol_rank_cs",
            "day_of_week",
            "month",
            "is_month_end",
            "rank_ret_1d_cs",
        ]
        + CAT_FEATURES
    )

    # ─── MVP extension (Этап 2.4) ───
    mvp_extra: list[str] = []
    if macro is not None:
        mac = macro.copy()
        for col, name in [
            ("imoex_close", "imoex"),
            ("brent_close", "brent"),
            ("usdrub_close", "usdrub"),
        ]:
            mac[f"{name}_ret_1d"] = mac[col].pct_change(fill_method=None) * 100
            mac[f"{name}_ret_5d"] = mac[col].pct_change(5, fill_method=None) * 100
            mac[f"{name}_ret_20d"] = mac[col].pct_change(20, fill_method=None) * 100
        mac["key_rate_chg_20d"] = mac["key_rate"].diff(20)
        mac_feats = [
            "imoex_ret_1d",
            "imoex_ret_5d",
            "imoex_ret_20d",
            "brent_ret_1d",
            "brent_ret_5d",
            "brent_ret_20d",
            "usdrub_ret_1d",
            "usdrub_ret_5d",
            "usdrub_ret_20d",
            "key_rate",
            "key_rate_chg_20d",
        ]
        # ─── FIX HW3 #1: разделить заполнение макро- и тикер-фичей ───
        # Макропризнаки (imoex_ret_*, brent_ret_*, usdrub_ret_*, key_rate*) —
        # одинаковы для всех тикеров в день t; заполняем по дате ДО merge,
        # чтобы избежать межтикерного переноса значения через ffill по строкам.
        mac = mac.sort_values("date", kind="mergesort").reset_index(drop=True)
        mac[mac_feats] = mac[mac_feats].ffill()

        # merge_asof (direction="backward") присоединяет макропризнаки по
        # последней доступной дате ≤ date строки — корректно для торговых дней,
        # отсутствующих в макро-календаре (causal, без lookahead).
        out_sorted = out.sort_values("date", kind="mergesort")
        out_sorted = pd.merge_asof(
            out_sorted, mac, on="date", direction="backward", allow_exact_matches=True
        )
        # Возвращаем исходный порядок (важно для walk-forward сплитов по индексу).
        out = out_sorted.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)

        # momentum 5d тикера + relative strength vs IMOEX (mitigation из Этапа 2.5)
        out["momentum_5d"] = g["ret_pct"].transform(lambda s: s.rolling(5, min_periods=5).sum())
        imoex_map = mac.set_index("date")["imoex_ret_5d"]
        out["rel_strength_5d"] = out["momentum_5d"] - out["date"].map(imoex_map)

        # Sector momentum (cross-sectional средний momentum сектора, causal)
        sec_mom = (
            out.groupby(["date", "sector"], sort=False)["momentum_5d"]
            .mean()
            .rename("sector_mom_5d")
        )
        out = out.merge(sec_mom.reset_index(), on=["date", "sector"], how="left")

        out["momentum_20d"] = g["ret_pct"].transform(lambda s: s.rolling(20, min_periods=20).sum())
        ma50 = g["close"].transform(lambda s: s.rolling(50, min_periods=50).mean())
        out["ma50_dist_pct"] = (out["close"] / ma50 - 1) * 100

        mvp_extra = mac_feats + [
            "momentum_5d",
            "rel_strength_5d",
            "sector_mom_5d",
            "momentum_20d",
            "ma50_dist_pct",
        ]
        # Тикер-специфичные признаки заполняем строго в пределах ряда тикера —
        # никакого переноса последнего значения тикера A в начало ряда тикера B.
        ticker_feats = [
            "momentum_5d",
            "rel_strength_5d",
            "sector_mom_5d",
            "momentum_20d",
            "ma50_dist_pct",
        ]
        out[ticker_feats] = out.groupby("ticker", sort=False)[ticker_feats].ffill()

    out = out.dropna(subset=["ret"])
    return out, baseline_features, mvp_extra


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Целевые переменные (Этап 2.1): return_pct(t+h) = (close(t+h)/close(t) − 1)×100
    и направление dir(t+h) ∈ {up, down, flat} с порогом flat ±0.5%."""
    out = df.copy()
    g = out.groupby("ticker", sort=False)["close"]
    for h in HORIZONS:
        out[f"ret_fwd_{h}d"] = g.shift(-h) / out["close"] - 1
        out[f"return_pct_{h}d"] = out[f"ret_fwd_{h}d"] * 100
        out[f"dir_{h}d"] = np.where(
            out[f"ret_fwd_{h}d"] > FLAT_THRESHOLD,
            "up",
            np.where(out[f"ret_fwd_{h}d"] < -FLAT_THRESHOLD, "down", "flat"),
        )
    return out


# ─── 3. Walk-forward сплиты с purge по горизонту метки (Этап 2.2) ────────────────────────


def make_splits(df: pd.DataFrame, folds: list[dict]) -> list[dict]:
    """Splits по датам. Purge: метка t+h смотрит на h_max=5 торговых дней вперёд,
    поэтому (а) из train отбрасываются последние H_MAX торговых дней — их метки
    уходят в val; (б) из val отбрасываются последние H_MAX торговых дней — их
    метки уходят в test. Лаговые фичи смотрят только в прошлое — зазор задаётся
    горизонтом метки, а не длиной лагов (обоснование в диздоке 2.2)."""
    dates = sorted(df["date"].unique())
    splits = []
    for f in folds:
        train_end = pd.Timestamp(f["train_end"])
        test_start, test_end = pd.Timestamp(f["test"][0]), pd.Timestamp(f["test"][1])

        # train: всё до train_end, минус последние H_MAX торговых дней
        train_dates = [d for d in dates if d <= train_end]
        train_cut = train_dates[-(H_MAX + 1)] if len(train_dates) > H_MAX else train_dates[0]
        # val: (train_end, val_end], минус последние H_MAX торговых дней перед test_start
        before_test = [d for d in dates if d < test_start]
        val_cut = before_test[-(H_MAX + 1)] if len(before_test) > H_MAX else before_test[0]

        train_mask = (df["date"] <= train_cut) & df[f"return_pct_{max(HORIZONS)}d"].notna()
        val_mask = (
            (df["date"] > train_end)
            & (df["date"] <= val_cut)
            & df[f"return_pct_{max(HORIZONS)}d"].notna()
        )
        test_mask = (
            (df["date"] >= test_start)
            & (df["date"] <= test_end)
            & df[f"return_pct_{max(HORIZONS)}d"].notna()
        )
        splits.append(
            {
                "fold": f["fold"],
                "train_idx": df.index[train_mask],
                "val_idx": df.index[val_mask],
                "test_idx": df.index[test_mask],
            }
        )
    return splits


def make_holdout_split(df: pd.DataFrame) -> dict:
    return make_splits(df, [HOLDOUT])[0]


# ─── 4. Предобработка внутри фолда (Этап 2.3 п.4-6) ─────────────────────────────────────


def preprocess_fold(
    train_df: pd.DataFrame,
    other_dfs: list[pd.DataFrame],
    num_cols: list[str],
) -> tuple[pd.DataFrame, list[pd.DataFrame], dict]:
    """(4) standard scaling числовых фичей — fit на train, transform на val/test
    (деревья инвариантны к монотонным преобразованиям, шаг зафиксирован по диздоку
    как общая схема предобработки); (5) winsorization целевого на ±3σ train
    (выполняется в train-скрипте, т.к. разные цели); (6) clip лаговых ret-фичей ±10%.
    Возвращает (train, others, масштабы)."""
    stats: dict = {}
    for c in num_cols:
        mu, sd = float(train_df[c].mean()), float(train_df[c].std() or 1.0)
        stats[c] = (mu, sd)
    tr = train_df.copy()
    tr[num_cols] = (tr[num_cols] - pd.Series({c: stats[c][0] for c in num_cols})) / pd.Series(
        {c: stats[c][1] for c in num_cols}
    )
    outs = []
    for o in other_dfs:
        o2 = o.copy()
        o2[num_cols] = (o2[num_cols] - pd.Series({c: stats[c][0] for c in num_cols})) / pd.Series(
            {c: stats[c][1] for c in num_cols}
        )
        outs.append(o2)
    # (6) clip лаговых return-фичей на ±10% (в %, фикс. константа — без leakage)
    for part in [tr, *outs]:
        part[LAGGED_RET_FEATURES] = part[LAGGED_RET_FEATURES].clip(-LAG_CLIP, LAG_CLIP)
    return tr, outs, stats


def winsorize_target(y: pd.Series, sigma: float = WINSOR_SIGMA) -> tuple[pd.Series, float]:
    """Winsorization целевого return_pct на ±3σ train-фолда (Этап 2.3 п.5)."""
    bound = float(y.std() * sigma)
    return y.clip(-bound, bound), bound


# ─── 5. Метрики (Этап 2.1) ───────────────────────────────────────────────────────────────


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def paired_bootstrap_delta_da(
    dates: pd.Series,
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Paired cluster-bootstrap для ΔDA = DA(A) − DA(B) (Этап 2.1/3.1):
    ресемплинг с возвращением по торговым дням (учёт cross-sectional зависимости
    строк одного дня), 1000 итераций. p-value двусторонний."""
    df = pd.DataFrame({"date": dates.values, "y": y_true, "a": pred_a, "b": pred_b})
    per_day = df.groupby("date").apply(
        lambda g: pd.Series({"da_a": (g["a"] == g["y"]).mean(), "da_b": (g["b"] == g["y"]).mean()})
    )
    n_days = len(per_day)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n_days, n_days)
        s = per_day.iloc[idx]
        deltas[i] = s["da_a"].mean() - s["da_b"].mean()
    obs = float(per_day["da_a"].mean() - per_day["da_b"].mean())
    p_two = float(2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return {
        "delta_da": obs,
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value": min(1.0, p_two),
    }


def hit_rate_top5(pred_pct: pd.Series, actual_pct: pd.Series, k: int = 5) -> float:
    """Hit Rate top-5 (Этап 3.2): по каждому дню — top-k тикеров по predicted
    return, доля выборов с фактическим ростом на горизонте (actual > 0)."""
    df = pd.DataFrame(
        {
            "date": pred_pct.index.get_level_values("date"),
            "ticker": pred_pct.index.get_level_values("ticker"),
            "p": pred_pct.values,
            "a": actual_pct.values,
        }
    )
    hits, total = 0, 0
    for _, g in df.groupby("date"):
        top = g.nlargest(k, "p")
        hits += int((top["a"] > 0).sum())
        total += len(top)
    return hits / total if total else float("nan")
