import importlib.util
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_lib as T  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "fi05", Path(__file__).resolve().parent / "05_feature_importance.py"
)
fi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fi)

TAG = "[fi-news]"
NEWS_COLS = [
    "news_cnt_1d",
    "news_cnt_3d",
    "news_cnt_7d",
    "news_src_7d",
    "lex_pos_1d",
    "lex_neg_1d",
    "lex_pos_3d",
    "lex_neg_3d",
    "lex_net_7d",
    "news_burst_1d",
]


def holdout_test() -> pd.DataFrame:
    data, baseline_features, _ = T.load_dataset()
    news = pd.read_csv(C.PROC / "news_features.csv", parse_dates=["date"])
    news_cols = [c for c in news.columns if c not in ("date", "ticker")]
    data = data.merge(news, on=["date", "ticker"], how="left")
    data[news_cols] = data[news_cols].fillna(0.0)
    feature_cols = baseline_features + news_cols
    split = next(iter(C.make_splits(data, [C.HOLDOUT])))
    train, test = data.loc[split["train_idx"]], data.loc[split["test_idx"]]
    num_cols = [c for c in feature_cols if c not in C.CAT_FEATURES]
    _, others_p, _ = C.preprocess_fold(train, [test], num_cols)
    return others_p[0], feature_cols, news_cols


def main() -> None:
    test_p, feature_cols, news_cols = holdout_test()
    print(f"{TAG} hold-out test: {len(test_p)} строк, фичей {len(feature_cols)}")

    for h in [1, 5]:
        for kind in ["reg", "clf"]:
            path = C.MODELS / f"news_b_{kind}_foldholdout_h{h}.cbm"
            if not path.exists():
                print(f"{TAG} {path.name} не найден — пропущен")
                continue
            df = fi.shap_top(path, test_p, feature_cols, top_n=len(feature_cols))
            total_share = df.loc[news_cols, "mean_abs_shap"].sum()
            print(f"{TAG} h={h} {kind}: news share {total_share:.1%}")


if __name__ == "__main__":
    main()
