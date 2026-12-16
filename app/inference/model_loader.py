"""
Реестр CatBoost-моделей с real-feature inference из ml_dataset.parquet.

Грузит финальные holdout-модели baseline_reg_foldholdout_h{1,2,3,5}.cbm
(обучены на train ≤ 2025-06-30 минус purge; hold-out 2025-08..2025-11).

Для прогноза на (ticker, as_of_date, horizon):
  1. Берёт готовую строку фичей из ml_dataset.parquet (тот же build_features,
     что при обучении — никакого рассинхрона).
  2. Воспроизводит preprocess_fold из common.py: standard scaling числовых фичей
     по holdout-train mean/std + clip ret_lag ±10% (порядок идентичен обучению).
  3. CatBoost predict → return_pct_h; close(t+h) = close(t) × (1 + return_pct/100).

last_close = close(t) из той же строки (causal: на дату t модель знает t и раньше).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import Request

from .schemas import PredictResponse  # noqa: F401  (оставлено для обратной совместимости)

logger = logging.getLogger(__name__)

HORIZONS: tuple[int, ...] = (1, 2, 3, 5)
HOLDOUT_TRAIN_END = pd.Timestamp("2025-06-30")
H_MAX_PURGE = 6  # H_MAX + 1 торговых дней purge из конца train (см. common.make_splits)
LAGGED_RET_FEATURES = [f"ret_lag_{k}" for k in [1, 2, 3, 5, 10, 20]]
CAT_FEATURES = ["ticker", "sector"]
BASELINE_FEATURES = (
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
NUM_FEATURES = [c for c in BASELINE_FEATURES if c not in CAT_FEATURES]


@dataclass
class BaselinePrediction:
    """Результат boosting-инференса."""

    close: float
    horizon: int
    ticker: str
    source: str  # "catboost" | "stub"
    return_pct: float
    last_close: float


class ModelRegistry:
    """
    Хранит загруженные CatBoost-модели по горизонтам + готовый feature-датасет.

    Использование:
        registry = ModelRegistry(Path("app/data/models"))
        registry.load_all()
        pred = registry.predict(ticker="SBER", horizon=5, as_of_date=date(2025, 11, 13))
    """

    def __init__(self, model_dir: Path | str, data_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir)
        # data_dir по умолчанию = model_dir.parent (app/data)
        self.data_dir = Path(data_dir) if data_dir else self.model_dir.parent
        self._models: dict[int, object] = {}  # horizon -> CatBoost model
        self._dataset: pd.DataFrame | None = None
        self._scaler: dict[str, tuple[float, float]] | None = None  # num_col -> (mean, std)
        self._stub_mode: bool = False

    def load_all(self) -> None:
        """Загрузить holdout-модели + ml_dataset + вычислить scaler-статистики."""
        try:
            import catboost  # type: ignore
        except ImportError:
            logger.warning("catboost not installed — running in stub mode")
            self._stub_mode = True
            return

        # 1) Модели: baseline_reg_foldholdout_h{1,2,3,5}.cbm (финальные holdout).
        for h in HORIZONS:
            path = self.model_dir / f"baseline_reg_foldholdout_h{h}.cbm"
            if path.exists():
                try:
                    m = catboost.CatBoostRegressor()
                    m.load_model(str(path))
                    self._models[h] = m
                    logger.info("Loaded holdout model for horizon=%d from %s", h, path.name)
                except Exception as exc:
                    logger.error("Failed to load %s: %s", path, exc)
            else:
                logger.warning("Model file not found: %s", path)

        if not self._models:
            logger.warning("No holdout models found in %s — running in stub mode", self.model_dir)
            self._stub_mode = True
            return

        # 2) Feature-датасет (готовые фичи из build_features — тот же, что при обучении).
        ds_path = self.data_dir / "processed" / "ml_dataset.parquet"
        if not ds_path.exists():
            logger.error("ml_dataset.parquet not found at %s — running in stub mode", ds_path)
            self._stub_mode = True
            return
        self._dataset = pd.read_parquet(ds_path)
        self._dataset["date"] = pd.to_datetime(self._dataset["date"])
        logger.info(
            "Loaded ml_dataset: %d rows, %d tickers, %s..%s",
            len(self._dataset),
            self._dataset["ticker"].nunique(),
            self._dataset["date"].min().date(),
            self._dataset["date"].max().date(),
        )

        # 3) Scaler-статистики: mean/std числовых фичей по holdout-train окну.
        #    Воспроизводит common.preprocess_fold: fit на train (≤ train_end минус purge).
        self._scaler = self._compute_holdout_scaler()
        logger.info("Computed holdout-train scaler over %d features", len(self._scaler))

    def _compute_holdout_scaler(self) -> dict[str, tuple[float, float]]:
        """mean/std по NUM_FEATURES на holdout-train окне (≤ 2025-06-30 минус purge 6 дней).

        Идентично common.make_splits: train_cut = train_dates[-(H_MAX+1)].
        """
        ds = self._dataset
        train_dates = sorted(d for d in ds["date"].unique() if d <= HOLDOUT_TRAIN_END)
        train_cut = train_dates[-H_MAX_PURGE]  # 6-я с конца дата
        train = ds[ds["date"] <= train_cut]
        stats: dict[str, tuple[float, float]] = {}
        for c in NUM_FEATURES:
            mu = float(train[c].mean())
            sd = float(train[c].std() or 1.0)
            stats[c] = (mu, sd)
        return stats

    def predict(
        self,
        ticker: str,
        horizon: int,
        as_of_date: date,
        use_mvp: bool = False,  # оставлено для API-совместимости; baseline-модели единые
    ) -> BaselinePrediction:
        """
        Вернуть прогноз close(t+horizon).

        Берёт готовую строку фичей из ml_dataset по (ticker, as_of_date),
        масштабирует holdout-train scaler'ом + clip ret_lag ±10%,
        CatBoost predict → return_pct; close(t+h)=close(t)×(1+return_pct/100).
        """
        if horizon not in HORIZONS:
            raise KeyError(f"horizon {horizon} not in supported {HORIZONS}")

        if self._stub_mode or horizon not in self._models or self._dataset is None:
            return self._stub_predict(ticker, horizon, as_of_date)

        # 1) Найти строку фичей в ml_dataset.
        ts = pd.Timestamp(as_of_date)
        row = self._dataset[(self._dataset["ticker"] == ticker) & (self._dataset["date"] == ts)]
        if len(row) == 0:
            raise KeyError(
                f"no features for ticker={ticker} as_of_date={as_of_date} in ml_dataset "
                f"(dataset covers {self._dataset['date'].min().date()}.."
                f"{self._dataset['date'].max().date()})"
            )
        row = row.iloc[0]

        # 2) Собрать фичи в порядке BASELINE_FEATURES, воспроизводя preprocess_fold:
        #    (а) scale числовых по holdout-train mean/std; (б) clip ret_lag ±10%.
        feats: list[float | str] = []
        for c in BASELINE_FEATURES:
            if c in CAT_FEATURES:
                feats.append(str(row[c]))
            else:
                mu, sd = self._scaler[c]
                v = (float(row[c]) - mu) / sd
                if c in LAGGED_RET_FEATURES:
                    v = max(-10.0, min(10.0, v))
                feats.append(v)

        # 3) CatBoost predict. Pool с cat_features — обязательно (модель так обучалась).
        import catboost  # type: ignore

        cat_idx = [BASELINE_FEATURES.index(c) for c in CAT_FEATURES]
        pool = catboost.Pool(
            [feats],
            cat_features=cat_idx,
            feature_names=list(BASELINE_FEATURES),
        )
        return_pct = float(self._models[horizon].predict(pool)[0])

        # 4) close(t+h) = close(t) × (1 + return_pct/100). close(t) causal из той же строки.
        last_close = float(row["close"])
        close_h = last_close * (1 + return_pct / 100.0)
        return BaselinePrediction(
            close=close_h,
            horizon=horizon,
            ticker=ticker,
            source="catboost",
            return_pct=return_pct,
            last_close=last_close,
        )

    def _stub_predict(self, ticker: str, horizon: int, as_of_date: date) -> BaselinePrediction:
        """Детерминированный псевдо-прогноз (fallback если нет моделей/датасета)."""
        import hashlib

        key = f"{ticker}|{as_of_date.isoformat()}|{horizon}".encode()
        h = int(hashlib.sha256(key).hexdigest(), 16)
        noise = ((h % 200) - 100) / 1000.0  # [-0.1, +0.1]
        base = 300.0 * (1 + 0.01 * horizon)
        close = base * (1 + noise)
        return BaselinePrediction(
            close=close,
            horizon=horizon,
            ticker=ticker,
            source="stub",
            return_pct=noise * 100,
            last_close=300.0,
        )

    def __len__(self) -> int:
        return len(self._models)

    @property
    def is_stub(self) -> bool:
        return self._stub_mode


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------


def get_model_registry(request: Request) -> ModelRegistry:
    """FastAPI-зависимость: возвращает реестр из app.state."""
    return request.app.state.model_registry
