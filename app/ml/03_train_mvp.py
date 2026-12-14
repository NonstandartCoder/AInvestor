import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_lib as T  # noqa: E402

QUICK = "--quick" in sys.argv


def main() -> None:
    data, baseline_features, mvp_extra = T.load_dataset()
    feature_cols = baseline_features + mvp_extra

    print(
        f"[mvp] features: {len(feature_cols)} (baseline {len(baseline_features)} + mvp {len(mvp_extra)})"
    )

    preds, metrics = T.run_experiment(
        "mvp", feature_cols, data, C.CV_FOLDS + [C.HOLDOUT], quick=QUICK
    )
    if QUICK:
        print("[quick] артефакты не сохраняются")
        return

    preds.to_parquet(C.PROC / "preds_mvp.parquet", index=False)
    metrics.to_csv(C.PROC / "metrics_mvp.csv", index=False)

    cv = metrics[metrics["fold"].isin(["1", "2", "3"])]
    hold = metrics[metrics["fold"] == "holdout"]
    print(
        f"[summary] mvp: CV RMSE={cv['rmse'].mean():.3f} MAE={cv['mae'].mean():.3f} "
        f"DA={cv['da_clf'].mean():.3f}; hold-out RMSE={hold['rmse'].mean():.3f} "
        f"MAE={hold['mae'].mean():.3f} DA={hold['da_clf'].mean():.3f}"
    )


if __name__ == "__main__":
    main()
