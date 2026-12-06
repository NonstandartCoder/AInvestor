import importlib.util
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_lib as T  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "bt04", Path(__file__).resolve().parent / "04_backtest.py"
)
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)

TAG = "[horizons]"
HORIZONS = [1, 2, 3, 5]
MODELS = ["A_baseline", "B_news", "C_mvp_llm"]
LABELS = {"A_baseline": "A: baseline", "B_news": "B: + новостные фичи", "C_mvp_llm": "C: + Δ LLM"}
COLORS = {"A_baseline": "#7f8c8d", "B_news": "#2980b9", "C_mvp_llm": "#c0392b"}


def load_branches() -> dict[str, pd.DataFrame]:
    pa = pd.read_parquet(C.PROC / "preds_baseline.parquet")
    pb = pd.read_parquet(C.PROC / "preds_news_b.parquet")
    for p in (pa, pb):
        p["date"] = pd.to_datetime(p["date"])
    llm = pd.read_csv(C.PROC / "llm_scores.csv", parse_dates=["date"])
    pc = pb.merge(llm[["date", "ticker", "delta_pct"]], on=["date", "ticker"], how="left")
    pc["delta_pct"] = pc["delta_pct"].fillna(0.0).clip(-10.0, 10.0)
    pc["pred_reg"] = pc["pred_reg"] + pc["delta_pct"]
    pc["dir_pred_reg_sign"] = np.where(pc["pred_reg"] > 0, "up", "down")
    return {"A_baseline": pa, "B_news": pb, "C_mvp_llm": pc}


def _da(w: pd.DataFrame, col: str) -> float:
    m = w.dropna(subset=[col])
    return C.directional_accuracy(m["actual_dir"], m[col])


def metrics_by_horizon(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        for window, folds in (("cv", ["1", "2", "3"]), ("holdout", ["holdout"])):
            for name, p in preds.items():
                w = p[(p["fold"].isin(folds)) & (p["horizon"] == h)]
                rows.append(
                    {
                        "horizon": h,
                        "window": window,
                        "model": name,
                        "n": len(w.dropna(subset=["dir_pred_reg_sign"])),
                        "rmse": round(
                            C.rmse(w["actual_ret_pct"].to_numpy(), w["pred_reg"].to_numpy()), 4
                        ),
                        "da_reg_sign": round(_da(w, "dir_pred_reg_sign"), 4),
                        "da_clf": round(_da(w, "dir_pred_clf"), 4),
                    }
                )
    return pd.DataFrame(rows)


def bootstrap_by_horizon(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    pairs = [("B_news", "A_baseline", "B − A"), ("C_mvp_llm", "B_news", "C − B")]
    for h in HORIZONS:
        for window, folds in (("cv", ["1", "2", "3"]), ("holdout", ["holdout"])):
            for hi, lo, label in pairs:
                a = preds[hi][(preds[hi]["fold"].isin(folds)) & (preds[hi]["horizon"] == h)]
                b = preds[lo][(preds[lo]["fold"].isin(folds)) & (preds[lo]["horizon"] == h)]
                key = ["fold", "date", "ticker"]
                m = (
                    a[key + ["actual_dir", "dir_pred_reg_sign"]]
                    .merge(b[key + ["dir_pred_reg_sign"]], on=key, suffixes=("_hi", "_lo"))
                    .dropna(subset=["dir_pred_reg_sign_hi", "dir_pred_reg_sign_lo"])
                )
                res = C.paired_bootstrap_delta_da(
                    m["date"],
                    m["actual_dir"].to_numpy(),
                    m["dir_pred_reg_sign_hi"].to_numpy(),
                    m["dir_pred_reg_sign_lo"].to_numpy(),
                )
                rows.append(
                    {
                        "horizon": h,
                        "window": window,
                        "pair": label,
                        "delta_da": round(res["delta_da"], 4),
                        "ci_low": round(res["ci_low"], 4),
                        "ci_high": round(res["ci_high"], 4),
                        "p_value": round(res["p_value"], 4),
                        "n_pairs": len(m),
                    }
                )
    return pd.DataFrame(rows)


def hitrate_by_horizon(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        row = {"horizon": h}
        for name, p in preds.items():
            w = p[(p["fold"] == "holdout") & (p["horizon"] == h)]
            idx = pd.MultiIndex.from_arrays([w["date"], w["ticker"]])
            row[name] = round(
                C.hit_rate_top5(
                    pd.Series(w["pred_reg"].to_numpy(), index=idx),
                    pd.Series(w["actual_ret_pct"].to_numpy(), index=idx),
                ),
                4,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def backtest_by_horizon(preds: dict[str, pd.DataFrame], data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        bt.H_BT = h  # выход через h торговых дней вместо дефолтных 5
        for name in MODELS:
            p = preds[name][preds[name]["horizon"] == h]
            pdf = pd.DataFrame(
                {
                    "date": p["date"].to_numpy(),
                    "ticker": p["ticker"].to_numpy(),
                    "pred": p["pred_reg"].to_numpy(),
                    "actual": p["actual_ret_pct"].to_numpy(),
                }
            )
            res = bt.simulate(pdf, data)
            rows.append(
                {
                    "horizon": h,
                    "model": name,
                    "pnl_pct": round(res["cum_return_pct"], 2),
                    "sharpe": round(res["sharpe"], 2),
                    "max_dd": round(res["max_drawdown_pct"], 2),
                    "trades": res["n_trades"],
                    "win_rate": round(res["win_rate"], 2),
                }
            )
            print(
                f"{TAG} h={h} {name}: cum={res['cum_return_pct']:+.2f}% "
                f"trades={res['n_trades']}",
                flush=True,
            )
    bt.H_BT = 5
    return pd.DataFrame(rows)


def main() -> None:
    preds = load_branches()
    data, _, _ = T.load_dataset()

    met = metrics_by_horizon(preds)
    boot = bootstrap_by_horizon(preds)
    hitrate_by_horizon(preds)
    btres = backtest_by_horizon(preds, data)
    met.to_csv(C.PROC / "metrics_horizons_abc.csv", index=False)

    # ── график: ΔDA по горизонтам + PnL по горизонтам ──
    fig_dir = C.REPORTS / "backtest" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    ax = axes[0]
    for pair, color in (("C − B", "#c0392b"), ("B − A", "#2980b9")):
        d = boot[(boot["window"] == "holdout") & (boot["pair"] == pair)].sort_values("horizon")
        y = d["delta_da"].to_numpy() * 100
        yerr = np.array([y - d["ci_low"].to_numpy() * 100, d["ci_high"].to_numpy() * 100 - y])
        ax.errorbar(
            d["horizon"],
            y,
            yerr=yerr,
            marker="o",
            color=color,
            lw=1.5,
            capsize=3,
            label=f"{pair} (hold-out, 95% CI)",
        )
    ax.axhline(0, color="k", lw=0.7, ls=":")
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Горизонт h, торговых дней")
    ax.set_ylabel("ΔDA, п.п.")
    ax.set_title("Вклад коррекций в направление (hold-out)")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    width = 0.25
    xs = np.arange(len(HORIZONS))
    for i, name in enumerate(MODELS):
        d = btres[btres["model"] == name].sort_values("horizon")
        ax.bar(xs + (i - 1) * width, d["pnl_pct"], width, color=COLORS[name], label=LABELS[name])
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"h={h}" for h in HORIZONS])
    ax.set_xlabel("Горизонт")
    ax.set_ylabel("PnL, %")
    ax.set_title("Бэктест по горизонтам (вход ≥ +1%, выход h т.д.)")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(fig_dir / "horizon_abc.png", dpi=140)
    plt.close(fig)

    print("\n[bootstrap C−B по горизонтам]\n", boot[boot["pair"] == "C − B"].to_string(index=False))


if __name__ == "__main__":
    main()
