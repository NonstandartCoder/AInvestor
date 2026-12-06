import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_lib as T  # noqa: E402
from catboost import CatBoost  # noqa: E402


def shap_top(
    model_path: Path, test_p: pd.DataFrame, feature_cols: list[str], top_n: int = 20
) -> pd.DataFrame:
    model = CatBoost()
    model.load_model(model_path)
    shap = model.get_feature_importance(
        type="ShapValues", data=T._make_pool(test_p, feature_cols, None)
    )
    shap_vals = shap[:, :-1]  # последняя колонка — bias
    mean_abs = pd.Series(np.abs(shap_vals).mean(axis=0), index=feature_cols, name="mean_abs_shap")
    global_imp = pd.Series(
        model.get_feature_importance(data=T._make_pool(test_p, feature_cols, None)),
        index=feature_cols,
        name="global_importance",
    )
    df = pd.concat([mean_abs, global_imp], axis=1)
    df["mean_abs_shap"] = df["mean_abs_shap"] / df["mean_abs_shap"].sum()  # нормировка в доли
    df["global_importance"] = df["global_importance"] / df["global_importance"].sum()
    return df.sort_values("mean_abs_shap", ascending=False).head(top_n)


def render_table(df: pd.DataFrame, title: str) -> str:
    lines = [
        f"### {title}",
        "",
        "| # | Фича | mean\\|SHAP\\|, доля | Global importance, доля |",
        "|---:|---|---:|---:|",
    ]
    for i, (feat, r) in enumerate(df.iterrows(), 1):
        lines.append(
            f"| {i} | `{feat}` | {r['mean_abs_shap']:.3f} | {r['global_importance']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    data, baseline_features, mvp_extra = T.load_dataset()
    feature_map = {"baseline": baseline_features, "mvp": baseline_features + mvp_extra}

    # hold-out сплит с той же предобработкой, что при обучении
    hold = C.make_holdout_split(data)
    num_cols = {
        tag: [c for c in feats if c not in C.CAT_FEATURES] for tag, feats in feature_map.items()
    }

    sections = []
    for tag, feats in feature_map.items():
        train, others, _ = C.preprocess_fold(
            data.loc[hold["train_idx"]],
            [data.loc[hold["val_idx"]], data.loc[hold["test_idx"]]],
            num_cols[tag],
        )
        test_p = others[1]
        for h in [1, 5]:
            for kind, suffix in [
                ("regressor (Huber)", "reg"),
                ("classifier (Logloss, up/down)", "clf"),
            ]:
                path = C.MODELS / f"{tag}_{suffix}_foldholdout_h{h}.cbm"
                if not path.exists():
                    print(f"[skip] {path.name} не найден")
                    continue
                df = shap_top(path, test_p, feats, top_n=20)
                sections.append(render_table(df, f"{tag}: {kind}, h={h} (hold-out)"))
                print(f"[shap] {tag} {suffix} h={h}: top-5 = {df.index[:5].tolist()}")


if __name__ == "__main__":
    main()
