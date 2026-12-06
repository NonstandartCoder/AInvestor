import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_lib as T  # noqa: E402

QUICK = "--quick" in sys.argv


def main() -> None:
    data, baseline_features, _ = T.load_dataset()

    print(f"[baseline] features: {len(baseline_features)}")
    preds, metrics = T.run_experiment(
        "baseline", baseline_features, data, C.CV_FOLDS + [C.HOLDOUT], quick=QUICK
    )

    if QUICK:
        print("[quick] артефакты не сохраняются")
        return

    preds.to_parquet(C.PROC / "preds_baseline.parquet", index=False)
    metrics.to_csv(C.PROC / "metrics_baseline.csv", index=False)

    print(f"[save] {C.PROC / 'preds_baseline.parquet'}, {C.PROC / 'metrics_baseline.csv'}")

    cv = metrics[metrics["fold"].isin(["1", "2", "3"])]
    hold = metrics[metrics["fold"] == "holdout"]
    print(
        f"[summary] baseline: CV RMSE={cv['rmse'].mean():.3f} MAE={cv['mae'].mean():.3f} "
        f"DA={cv['da_clf'].mean():.3f}; hold-out RMSE={hold['rmse'].mean():.3f} "
        f"MAE={hold['mae'].mean():.3f} DA={hold['da_clf'].mean():.3f}"
    )


if __name__ == "__main__":
    main()
