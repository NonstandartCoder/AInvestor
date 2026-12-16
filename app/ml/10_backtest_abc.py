import importlib.util
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_lib as T  # noqa: E402

# реиспользуем simulate() и константы стратегии из 04_backtest.py (имя с цифрой)
spec = importlib.util.spec_from_file_location(
    "bt04", Path(__file__).resolve().parent / "04_backtest.py"
)
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
TAG = "[backtest-abc]"


def load_branch_preds() -> dict[str, pd.DataFrame]:
    """Прогнозы h=5 трёх веток в формате simulate: date, ticker, pred, actual, actual_dir."""
    pa = pd.read_parquet(C.PROC / "preds_baseline.parquet")
    pb = pd.read_parquet(C.PROC / "preds_news_b.parquet")
    for p in (pa, pb):
        p["date"] = pd.to_datetime(p["date"])
    llm = pd.read_csv(C.PROC / "llm_scores.csv", parse_dates=["date"])

    def to_bt_format(p: pd.DataFrame) -> pd.DataFrame:
        h = p[p["horizon"] == 5]
        return pd.DataFrame(
            {
                "date": h["date"].to_numpy(),
                "ticker": h["ticker"].to_numpy(),
                "pred": h["pred_reg"].to_numpy(),
                "actual": h["actual_ret_pct"].to_numpy(),
                "actual_dir": h["actual_dir"].to_numpy(),
            }
        )

    preds = {"A_baseline": to_bt_format(pa), "B_news": to_bt_format(pb)}
    pc = pb.merge(llm[["date", "ticker", "delta_pct"]], on=["date", "ticker"], how="left")
    pc["delta_pct"] = pc["delta_pct"].fillna(0.0).clip(-10.0, 10.0)
    pc["pred_reg"] = pc["pred_reg"] + pc["delta_pct"]
    preds["C_mvp_llm"] = to_bt_format(pc)
    for name, p in preds.items():
        print(f"{TAG} {name}: {len(p)} строк, {p['date'].min().date()}..{p['date'].max().date()}")
    return preds


def main() -> None:
    data, _, _ = T.load_dataset()
    preds = load_branch_preds()

    results, trades_all = {}, []
    for tag, p in preds.items():
        res = bt.simulate(p, data)
        results[tag] = res
        if len(res["trades"]):
            res["trades"]["branch"] = tag
            trades_all.append(res["trades"])
        print(
            f"{TAG} {tag}: cum={res['cum_return_pct']:+.2f}% sharpe={res['sharpe']:.2f} "
            f"maxDD={res['max_drawdown_pct']:.2f}% "
            f"trades={res['n_trades']} win={res['win_rate']:.2f}",
            flush=True,
        )

    trades_df = pd.concat(trades_all, ignore_index=True) if trades_all else pd.DataFrame()
    trades_df.to_csv(C.PROC / "backtest_trades_abc.csv", index=False)

    # ── бенчмарк buy-and-hold IMOEX на том же окне ──
    dates_all = preds["A_baseline"]["date"]
    bt_start, bt_end = dates_all.min(), dates_all.max()
    macro = C.load_macro()
    if macro is not None and "imoex_close" in macro.columns:
        idx = macro[["date", "imoex_close"]].dropna()
        idx["date"] = pd.to_datetime(idx["date"])
        idx = idx[(idx["date"] >= bt_start) & (idx["date"] <= bt_end)].set_index("date")[
            "imoex_close"
        ]
        bh_equity = idx / idx.iloc[0] * bt.CAPITAL
    else:
        bh_equity = None
        print(f"{TAG} IMOEX недоступен — бенчмарк пропущен")

    # ── график ──
    fig_dir = C.REPORTS / "backtest" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    colors = {"A_baseline": "#7f8c8d", "B_news": "#2980b9", "C_mvp_llm": "#c0392b"}
    labels = {
        "A_baseline": "A: baseline (OHLCV)",
        "B_news": "B: + новостные фичи",
        "C_mvp_llm": "C: + Δ LLM",
    }
    for tag, res in results.items():
        ax.plot(
            res["equity"].index,
            res["equity"].values / 1000,
            color=colors[tag],
            lw=1.5,
            label=labels[tag],
        )
    if bh_equity is not None:
        ax.plot(
            bh_equity.index,
            bh_equity.values / 1000,
            color="#27ae60",
            lw=1.2,
            ls="--",
            label="IMOEX buy&hold",
        )
    ax.axhline(bt.CAPITAL / 1000, color="k", lw=0.7, ls=":")
    ax.set_title(
        f"Long-only бэктест веток A/B/C, {bt_start.date()}..{bt_end.date()} (депозит 300 тыс. ₽)"
    )
    ax.set_ylabel("Equity, тыс. ₽")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(fig_dir / "abc_news_cumulative.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
