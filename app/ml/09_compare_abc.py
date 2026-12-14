import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TAG = "[abc]"
DELTA_CLIP = 10.0


def load_preds(llm_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pa = pd.read_parquet(C.PROC / "preds_baseline.parquet")
    pb = pd.read_parquet(C.PROC / "preds_news_b.parquet")
    for p in (pa, pb):
        p["date"] = pd.to_datetime(p["date"])
    # C = B + ΔLLM (на тикер-день; Δ применяется ко всем горизонтам)
    pc = pb.merge(llm_df[["date", "ticker", "delta_pct"]], on=["date", "ticker"], how="left")
    pc["delta_pct"] = pc["delta_pct"].fillna(0.0).clip(-DELTA_CLIP, DELTA_CLIP)
    pc["pred_reg"] = pc["pred_reg"] + pc["delta_pct"]
    pc["dir_pred_reg_sign"] = np.where(pc["pred_reg"] > 0, "up", "down")
    pc["model"] = "C_mvp_llm"
    return {"A_baseline": pa, "B_news": pb, "C_mvp_llm": pc}


def _da(preds: pd.DataFrame, col: str) -> float:
    m = preds.dropna(subset=[col])
    return C.directional_accuracy(m["actual_dir"], m[col])


def _fold_folds(window: str) -> list[str]:
    return ["1", "2", "3"] if window == "cv" else [window]


def window_metrics(preds: dict[str, pd.DataFrame], window: str) -> list[dict]:
    rows = []
    folds = _fold_folds(window)
    for name, p in preds.items():
        w = p[p["fold"].isin(folds)]
        naive_rmse = C.rmse(w["actual_ret_pct"].to_numpy(), np.zeros(len(w)))
        rows.append(
            {
                "window": window,
                "model": name,
                "rmse": round(C.rmse(w["actual_ret_pct"].to_numpy(), w["pred_reg"].to_numpy()), 4),
                "mae": round(C.mae(w["actual_ret_pct"].to_numpy(), w["pred_reg"].to_numpy()), 4),
                "rmse_naive": round(naive_rmse, 4),
                "da_reg_sign": round(_da(w, "dir_pred_reg_sign"), 4),
                "da_clf": round(_da(w, "dir_pred_clf"), 4),
                "n": len(w),
            }
        )
    return rows


def bootstrap_table(preds: dict[str, pd.DataFrame], window: str) -> list[dict]:
    rows = []
    pairs = [
        ("B_news", "A_baseline", "B − A (вклад новостей)"),
        ("C_mvp_llm", "B_news", "C − B (вклад LLM-коррекции)"),
    ]
    folds = _fold_folds(window)
    for hi, lo, label in pairs:
        a = preds[hi][preds[hi]["fold"].isin(folds)].dropna(subset=["dir_pred_reg_sign"])
        b = preds[lo][preds[lo]["fold"].isin(folds)].dropna(subset=["dir_pred_reg_sign"])
        key = ["fold", "horizon", "date", "ticker"]
        m = a[key + ["actual_dir", "dir_pred_reg_sign"]].merge(
            b[key + ["dir_pred_reg_sign"]], on=key, suffixes=("_hi", "_lo")
        )
        res = C.paired_bootstrap_delta_da(
            m["date"],
            m["actual_dir"].to_numpy(),
            m["dir_pred_reg_sign_hi"].to_numpy(),
            m["dir_pred_reg_sign_lo"].to_numpy(),
        )
        rows.append(
            {
                "window": window,
                "pair": label,
                "delta_da": round(res["delta_da"], 4),
                "ci_low": round(res["ci_low"], 4),
                "ci_high": round(res["ci_high"], 4),
                "p_value": round(res["p_value"], 4),
                "n_pairs": len(m),
            }
        )
    return rows


def main() -> None:
    sfx = ""
    if "--llm-tag" in sys.argv:
        sfx = "_" + sys.argv[sys.argv.index("--llm-tag") + 1]
    llm = pd.read_csv(C.PROC / f"llm_scores{sfx}.csv", parse_dates=["date"])
    preds = load_preds(llm)

    metrics = pd.DataFrame(
        window_metrics(preds, "1") + window_metrics(preds, "2") + window_metrics(preds, "3")
    )
    metrics_hold = pd.DataFrame(window_metrics(preds, "holdout"))
    metrics_all = pd.concat([metrics, metrics_hold], ignore_index=True)
    metrics_all.to_csv(C.PROC / f"metrics_news_abc{sfx}.csv", index=False)

    boot = pd.DataFrame(
        bootstrap_table(preds, "holdout") + bootstrap_table(preds, "cv"),
    )
    boot["window"] = boot["window"].replace({"cv": "cv_folds_1_2_3"})

    # Hit rate top-5 на hold-out
    hits = {}
    for name, p in preds.items():
        h = p[(p["fold"] == "holdout") & (p["horizon"] == 1)]
        idx = pd.MultiIndex.from_arrays([h["date"], h["ticker"]])
        hits[name] = C.hit_rate_top5(
            pd.Series(h["pred_reg"].to_numpy(), index=idx),
            pd.Series(h["actual_ret_pct"].to_numpy(), index=idx),
        )

    # Статистика поведения LLM (уже загружен с учётом --llm-tag)
    nn = llm[llm["n_news"] > 0]
    llm_stats = {
        "rows": len(llm),
        "with_news": int(len(nn)),
        "share_delta_nonzero": float((nn["delta_pct"].abs() > 1e-9).mean()),
        "median_abs_delta": float(nn["delta_pct"].abs().median()),
        "median_conf": float(nn["confidence"].median()),
        "median_relevant_share": float((nn["n_relevant"] / nn["n_news"].clip(lower=1)).median()),
        "errors": int((llm["status"].str.startswith(("error", "parse"))).sum()),
    }

    print("[metrics cv]\n", metrics.to_string(index=False))
    print("\n[metrics holdout]\n", metrics_hold.to_string(index=False))
    print("\n[bootstrap]\n", boot.to_string(index=False))
    print("\n[hit-rate top5 holdout h=1]", {k: round(v, 3) for k, v in hits.items()})
    print("\n[llm]", json.dumps(llm_stats, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
