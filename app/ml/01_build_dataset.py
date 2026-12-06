import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main() -> None:
    df, src = C.load_ohlcv("auto")
    macro = C.load_macro()
    if macro is not None:
        n_days_macro = macro["date"].nunique()
    else:
        n_days_macro = 0
        print("[WARN] macro_tv.csv не найден — MVP extension недоступен")

    feats, baseline_features, mvp_extra = C.build_features(df, macro=macro)
    data = C.build_targets(feats)

    # Контроль качества
    n_tickers = data["ticker"].nunique()
    dup = data.duplicated(subset=["ticker", "date"]).sum()
    max_fwd = data[[f"ret_fwd_{h}d" for h in C.HORIZONS]].abs().max().max()
    up_down_flat = (
        data["dir_1d"]
        .value_counts(normalize=True, dropna=True)
        .reindex(["up", "flat", "down"])
        .round(4)
        * 100
    )

    print(f"\n[dataset] источник: {src}")
    print(f"[dataset] строк: {len(data)}, тикеров: {n_tickers}, дублей (ticker,date): {dup}")
    print(f"[dataset] период: {data['date'].min().date()}..{data['date'].max().date()}")
    print(f"[dataset] max|ret_fwd| после adjustment: {max_fwd:.1%} (контроль < 50%)")
    print(f"[dataset] dir_1d up/flat/down: {up_down_flat.tolist()} %")
    print(f"[dataset] baseline features: {len(baseline_features)} -> {baseline_features}")
    print(f"[dataset] MVP extra features: {len(mvp_extra)} -> {mvp_extra}")

    # Проверка purge-логики: строки train не должны иметь меток, выходящих в val/test
    splits = C.make_splits(data, C.CV_FOLDS + [C.HOLDOUT])
    for s in splits:
        tr_end = data.loc[s["train_idx"], "date"].max()
        va_rng = (
            data.loc[s["val_idx"], "date"].min(),
            data.loc[s["val_idx"], "date"].max(),
        )
        te_rng = (
            data.loc[s["test_idx"], "date"].min(),
            data.loc[s["test_idx"], "date"].max(),
        )
        print(
            f"[split] fold={s['fold']}: train до {tr_end.date()} "
            f"(n={len(s['train_idx'])}), val {va_rng[0].date()}..{va_rng[1].date()} "
            f"(n={len(s['val_idx'])}), test {te_rng[0].date()}..{te_rng[1].date()} "
            f"(n={len(s['test_idx'])})"
        )
        assert va_rng[1] <= te_rng[0] or s["fold"] == "holdout", "val пересекает test"
        assert tr_end < va_rng[0], "train пересекает val"

    data.to_parquet(C.PROC / "ml_dataset.parquet", index=False)
    pd.DataFrame(
        {"baseline_features": baseline_features, "mvp_extra": [None] * len(baseline_features)}
    ).to_csv(C.PROC / "feature_list_baseline.csv", index=False)
    pd.DataFrame({"mvp_extra_features": mvp_extra}).to_csv(
        C.PROC / "feature_list_mvp_extra.csv", index=False
    )
    print(f"\n[save] {C.PROC / 'ml_dataset.parquet'}")
    print(f"[save] {C.PROC / 'feature_list_baseline.csv'}, feature_list_mvp_extra.csv")
    print(f"[macro] макро-строк: {n_days_macro}")


if __name__ == "__main__":
    main()
