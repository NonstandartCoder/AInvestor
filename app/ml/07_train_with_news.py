import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_lib as T  # noqa: E402

TAG = "[news-b]"

QUICK = "--quick" in sys.argv


def main() -> None:
    data, baseline_features, _ = T.load_dataset()
    news = pd.read_csv(C.PROC / "news_features.csv", parse_dates=["date"])
    news_cols = [c for c in news.columns if c not in ("date", "ticker")]
    data = data.merge(news, on=["date", "ticker"], how="left")
    # даты без новостей в архиве → «нет сигнала» (нули, causal)
    data[news_cols] = data[news_cols].fillna(0.0)

    feature_cols = baseline_features + news_cols
    print(
        f"{TAG} строк датасета {len(data)}, фичей {len(feature_cols)} "
        f"(baseline {len(baseline_features)} + news {len(news_cols)})"
    )

    folds = [*C.CV_FOLDS, C.HOLDOUT]
    preds, metrics = T.run_experiment("news_b", feature_cols, data, folds, quick=QUICK)

    cv = metrics[metrics["fold"].isin(["1", "2", "3"])]
    hold = metrics[metrics["fold"] == "holdout"]
    print(
        f"{TAG} summary variant B: CV RMSE={cv['rmse'].mean():.3f} MAE={cv['mae'].mean():.3f} "
        f"DA(clf)={cv['da_clf'].mean():.3f} DA(reg)={cv['da_reg_sign'].mean():.3f}; "
        f"hold-out RMSE={hold['rmse'].mean():.3f} MAE={hold['mae'].mean():.3f} "
        f"DA(clf)={hold['da_clf'].mean():.3f} DA(reg)={hold['da_reg_sign'].mean():.3f}",
        flush=True,
    )

    if QUICK:
        return

    preds.to_parquet(C.PROC / "preds_news_b.parquet", index=False)
    metrics.to_csv(C.PROC / "metrics_news_b.csv", index=False)
    print(f"{TAG} сохранено: preds_news_b.parquet ({len(preds)} строк), metrics_news_b.csv")


if __name__ == "__main__":
    main()
