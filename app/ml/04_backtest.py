import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_lib as T  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402

BT_START, BT_END = pd.Timestamp("2024-08-01"), pd.Timestamp("2025-07-31")
ENTRY_THRESHOLD = 1.0  # вход при expected return ≥ +1% (Этап 3.1)
H_BT = 5  # горизонт удержания = 5 торговых дней
CAPITAL = 300_000  # депозит (Этап 3.2)
MAX_POSITIONS = 5
COMMISSION = 0.0005  # 0.05% на сторону

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def month_starts(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    months = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append(pd.Timestamp(year=y, month=m, day=1))
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return months


def predict_month(
    data: pd.DataFrame, feature_cols: list[str], month_start: pd.Timestamp, tag: str
) -> pd.DataFrame:
    """Ретрейн на всех данных до начала месяца (минус purge 5 т.д.), прогноз
    return_pct_5d на каждый торговый день месяца для всех тикеров.

    Purge: train_cut = 5 торговых дней до последнего дня перед месяцем —
    метки h=5 train-строк не выходят за границу месяца (без утечки)."""
    num_cols = [c for c in feature_cols if c not in C.CAT_FEATURES]
    dates = sorted(data["date"].unique())
    before = [d for d in dates if d < month_start]
    if len(before) <= C.H_MAX + 1:
        raise ValueError(f"Недостаточно истории перед {month_start}")
    train_cut = before[-(C.H_MAX + 1)]
    train = data[data["date"] <= train_cut].copy()
    # единый pipeline с walk-forward CV: scale fit на train + clip лагов + winsorize цели
    train_p = C.preprocess_fold(train, [], num_cols)[0]
    y_tr, _ = C.winsorize_target(train_p["return_pct_5d"])

    reg = CatBoostRegressor(**T._with_device(T.REG_PARAMS))
    reg.fit(T._make_pool(train_p, feature_cols, y_tr.to_numpy()))
    reg.save_model(C.MODELS / f"bt_{tag}_{month_start.strftime('%Y%m')}.cbm")

    month_df = data[data["date"].dt.to_period("M") == month_start.to_period("M")].copy()
    # применяем масштабы train к строкам месяца (тот же transform, что в CV)
    month_p = month_df.copy()
    mu = train[num_cols].mean()
    sd = train[num_cols].std().replace(0, 1.0)
    month_p[num_cols] = (month_p[num_cols] - mu) / sd
    month_p[C.LAGGED_RET_FEATURES] = month_p[C.LAGGED_RET_FEATURES].clip(-C.LAG_CLIP, C.LAG_CLIP)
    preds = reg.predict(T._make_pool(month_p, feature_cols, None))
    out = pd.DataFrame(
        {
            "date": month_p["date"].to_numpy(),
            "ticker": month_p["ticker"].to_numpy(),
            "pred": preds,
            "actual": month_p["return_pct_5d"].to_numpy(),
            "actual_dir": month_p["dir_5d"].to_numpy(),
        }
    )
    return out


def simulate(preds: pd.DataFrame, data: pd.DataFrame) -> dict:
    """Симуляция long-only top-слоты стратегии на предсказаниях ветки."""
    # торговый календарь из данных
    dates = sorted(preds["date"].unique())

    cash = CAPITAL
    # positions: list of dict(ticker, entry_date_idx, entry_px, shares, slot_capital)
    positions: list[dict] = []
    equity_curve = []
    trades = []

    by_day = {d: g for d, g in preds.groupby("date")}
    close_dict = data.set_index(["date", "ticker"])["close"].to_dict()

    def px_at(idx: int, ticker: str) -> float | None:
        """Цена close на дату idx; если тикер в этот день не торговался —
        берём последний известный close (не пропускаем сделку по NaN)."""
        for j in range(idx, -1, -1):
            px = close_dict.get((dates[j], ticker))
            if px is not None and not np.isnan(px):
                return px
        return None

    for i, d in enumerate(dates):
        # 1) закрытие позиций, у которых exit = entry_idx + 5
        for pos in [p for p in positions if p["entry_idx"] + H_BT <= i]:
            exit_px = px_at(min(pos["entry_idx"] + H_BT, len(dates) - 1), pos["ticker"])
            if exit_px is None:
                continue
            gross = pos["shares"] * exit_px
            net = gross * (1 - COMMISSION)
            cash += net
            ret = net / pos["capital"] - 1
            trades.append(
                {
                    "ticker": pos["ticker"],
                    "entry_date": dates[pos["entry_idx"]],
                    "exit_date": dates[min(pos["entry_idx"] + H_BT, len(dates) - 1)],
                    "entry_px": pos["entry_px"],
                    "exit_px": exit_px,
                    "ret_pct": ret * 100,
                    "expected_pct": pos["expected"],
                }
            )
            positions.remove(pos)

        # 2) открытие новых позиций в свободные слоты
        if d in by_day and len(positions) < MAX_POSITIONS:
            day = by_day[d]
            held = {p["ticker"] for p in positions}
            candidates = day[(day["pred"] >= ENTRY_THRESHOLD) & (~day["ticker"].isin(held))]
            top = candidates.nlargest(MAX_POSITIONS - len(positions), "pred")
            slot_capital = cash / (MAX_POSITIONS - len(positions))
            for _, r in top.iterrows():
                entry_px = close_dict.get((d, r["ticker"]))
                if entry_px is None or np.isnan(entry_px) or entry_px <= 0:
                    continue
                # ─── FIX HW3 #2: списываем из cash ПОЛНУЮ стоимость сделки ───
                # (cost + commission), симметрично с выходом (net = gross × (1 − COMMISSION)).
                # Прежде cash -= gross_cap списывал только стоимость акций без комиссии —
                # деньги «удваивались» (есть и shares, и несписанный cash), PnL/Sharpe завышались.
                gross_cap = slot_capital / (1 + COMMISSION)
                shares = gross_cap / entry_px
                cash -= slot_capital  # полная стоимость позиции + комиссия за вход
                positions.append(
                    {
                        "ticker": r["ticker"],
                        "entry_idx": i,
                        "entry_px": entry_px,
                        "shares": shares,
                        "capital": slot_capital,  # реальный объём задействованного капитала (cost + commission)
                        "expected": float(r["pred"]),
                    }
                )

        # 3) MTM equity на конец дня
        mtm = cash
        for pos in positions:
            px = px_at(i, pos["ticker"])
            if px is not None:
                pos["last_px"] = px
                mtm += pos["shares"] * px * (1 - COMMISSION)
            else:
                mtm += pos["shares"] * pos.get("last_px", pos["entry_px"]) * (1 - COMMISSION)
        equity_curve.append(mtm)

    eq = pd.Series(equity_curve, index=pd.to_datetime(dates))
    daily_ret = eq.pct_change(fill_method=None).dropna()
    sharpe = (
        float(daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else np.nan
    )
    cum_return = float(eq.iloc[-1] / CAPITAL - 1)
    roll_max = eq.cummax()
    max_dd = float(((eq - roll_max) / roll_max).min())
    trades_df = pd.DataFrame(trades)
    win_rate = float((trades_df["ret_pct"] > 0).mean()) if len(trades_df) else np.nan
    return {
        "equity": eq,
        "cum_return_pct": cum_return * 100,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd * 100,
        "n_trades": len(trades_df),
        "win_rate": win_rate,
        "final_pnl": float(eq.iloc[-1] - CAPITAL),
        "trades": trades_df,
        "daily_ret": daily_ret,
    }


def main() -> None:
    data, baseline_features, mvp_extra = T.load_dataset()
    feature_map = {"A_baseline": baseline_features, "B_mvp": baseline_features + mvp_extra}

    results = {}
    trades_all = []
    months = month_starts(BT_START, BT_END)
    print(f"[backtest] окно {BT_START.date()}..{BT_END.date()}, месяцев: {len(months)}")

    if "--report-only" in sys.argv:
        for tag in feature_map:
            p = pd.read_parquet(C.PROC / f"backtest_preds_{tag}.parquet")
            p["date"] = pd.to_datetime(p["date"])
            res = simulate(p, data)
            results[tag] = res
            if len(res["trades"]):
                res["trades"]["branch"] = tag
                trades_all.append(res["trades"])
            print(f"[backtest/report-only] {tag}: cum={res['cum_return_pct']:+.2f}%")
    else:
        for tag, feats in feature_map.items():
            pred_frames = []
            t0 = time.time()
            for ms in months:
                pred_frames.append(predict_month(data, feats, ms, tag))
            p = pd.concat(pred_frames, ignore_index=True)
            p.to_parquet(C.PROC / f"backtest_preds_{tag}.parquet", index=False)
            res = simulate(p, data)
            results[tag] = res
            if len(res["trades"]):
                res["trades"]["branch"] = tag
                trades_all.append(res["trades"])
            print(
                f"[backtest] {tag}: cum={res['cum_return_pct']:+.2f}% sharpe={res['sharpe']:.2f} "
                f"maxDD={res['max_drawdown_pct']:.2f}% trades={res['n_trades']} "
                f"win={res['win_rate']:.2f} ({time.time() - t0:.0f}s)",
                flush=True,
            )

    # Buy-and-hold IMOEX benchmark
    macro = C.load_macro()
    if macro is not None and "imoex_close" in macro.columns:
        idx = macro[["date", "imoex_close"]].dropna()
        idx["date"] = pd.to_datetime(idx["date"])
        idx = idx[(idx["date"] >= BT_START) & (idx["date"] <= BT_END)].set_index("date")[
            "imoex_close"
        ]
    else:
        print("[backtest] IMOEX недоступен — buy-and-hold пропущен")

    # график
    fig_dir = C.REPORTS / "backtest" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    for tag, color, label in [
        ("A_baseline", "#1A1A1A", "A — бейзлайн (OHLCV)"),
        ("B_mvp", "#D4875A", "B — MVP−LLM (расширенные фичи)"),
    ]:
        eq = results[tag]["equity"]
        ax.plot(eq.index, eq / CAPITAL * 100, color=color, linewidth=1.8, label=label)
    if macro is not None:
        idx_n = idx / idx.iloc[0] * 100
        ax.plot(idx_n.index, idx_n, color="#3DDBB5", linewidth=1.8, label="buy-and-hold IMOEX")
    ax.axhline(100, color="grey", linestyle="--", linewidth=0.8)
    ax.set_title(
        "Кумулятивная стоимость портфеля (база = 100), 2024-08..2025-07",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_ylabel("Портфель, % от начальных 300 000 ₽")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3)
    fig.savefig(fig_dir / "ab_cumulative.png", dpi=120)
    plt.close(fig)

    if trades_all:
        pd.concat(trades_all, ignore_index=True).to_csv(C.PROC / "backtest_trades.csv", index=False)


if __name__ == "__main__":
    main()
