import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402

fm.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
TAG = "[news-check]"
# Пилотное окно проверки (отчёт news_archive_check.md). Архив в data/raw теперь
# полный (2023-2025) — скрипт анализирует тот же малый отрезок, на котором
# принималось решение о сборке полного архива.
CHECK_TICKERS = ["CHMF", "GAZP", "MGNT", "SBER", "YDEX"]
CHECK_START = pd.Timestamp("2025-09-01")
CHECK_END = pd.Timestamp("2025-09-28")


def load_archive() -> tuple[pd.DataFrame, int]:
    rows = [
        json.loads(line) for line in (RAW / "news_gnews.jsonl").read_text().splitlines() if line
    ]
    df = pd.DataFrame(rows)
    # tz-aware строки → наивные datetime в UTC/МСК (+03, без DST) для работы с календарём цен
    df["pub_utc"] = pd.to_datetime(df["pub_utc"], utc=True).dt.tz_localize(None)
    df["pub_msk"] = (
        pd.to_datetime(df["pub_msk"], utc=True).dt.tz_convert("Etc/GMT-3").dt.tz_localize(None)
    )
    df["slice_start"] = pd.to_datetime(df["slice_start"])
    df["slice_end"] = pd.to_datetime(df["slice_end"])
    n0 = len(df)
    df = df.drop_duplicates(subset=["ticker", "title", "pub_utc"]).reset_index(drop=True)
    print(f"{TAG} загружено {n0}, после дедупа (ticker,title,pub_utc) {len(df)}")
    return df, n0


def load_trading_calendar() -> pd.DatetimeIndex:
    px = pd.read_csv(RAW / "ohlcv_tv_all.csv", parse_dates=["TRADEDATE"])
    return pd.DatetimeIndex(sorted(px["TRADEDATE"].unique()))


def first_visible_bar(pub_msk: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """Консервативное ДНЕВНОЕ правило видимости.

    Эмпирика малого окна: Google News нормализует pubDate по часам (98.5% записей
    в 10:00 МСК) — внутридневной момент публикации ненадёжен. Значит статья,
    опубликованная в день d, может выйти в любой момент дня d (включая после
    закрытия 18:45 МСК) — безопасно считать её легальной для фичей только с
    первого торгового дня СТРОГО ПОСЛЕ d. Ноль заглядывания в будущее."""
    cal = pd.DatetimeIndex(cal)

    def _one(ts: pd.Timestamp) -> pd.Timestamp | None:
        nxt = cal[cal > ts.normalize()]
        return nxt[0] if len(nxt) else None

    return pub_msk.map(_one)


def main() -> None:
    df, n_raw = load_archive()
    df = df[df["ticker"].isin(CHECK_TICKERS)]
    df = df[df["pub_msk"].dt.normalize().between(CHECK_START, CHECK_END)].reset_index(drop=True)
    print(
        f"{TAG} окно проверки {CHECK_START.date()}..{CHECK_END.date()} "
        f"({', '.join(CHECK_TICKERS)}): {len(df)} статей"
    )
    cal = load_trading_calendar()
    print(f"{TAG} торговый календарь: {cal.min().date()}..{cal.max().date()}, {len(cal)} дней")

    df["first_bar"] = first_visible_bar(df["pub_msk"], cal)
    assert df["first_bar"].notna().all()
    df["pub_day"] = df["pub_msk"].dt.normalize()
    df["pub_is_trading"] = df["pub_day"].isin(cal)

    # ── покрытие по тикерам ──
    per_t = df.groupby("ticker").agg(
        n=("title", "size"),
        days=("pub_day", "nunique"),
        sources=("source", "nunique"),
    )
    per_t["per_day_mean"] = (per_t["n"] / df.groupby("ticker")["pub_day"].nunique()).round(1)
    print("\n[coverage]\n", per_t.to_string())

    # ── дневные счётчики ──
    day_counts = df.groupby(["ticker", "pub_day"]).size()
    print(
        f"\n[per-day] mean={day_counts.mean():.1f}, median={day_counts.median():.0f}, "
        f"max={day_counts.max()} ({day_counts.idxmax()[0]} {day_counts.idxmax()[1].date()})"
    )

    # ── насыщение: слайс вернул ≥100 (кап Google News RSS) ──
    slice_counts = df.groupby(["ticker", "slice_start", "slice_end"]).size()
    saturated = slice_counts[slice_counts >= 100]
    print(f"[saturation] слайсов ≥100 статей: {len(saturated)} из {len(slice_counts)}")
    if len(saturated):
        print(saturated.to_string())

    # ── источники ──
    top_src = df["source"].value_counts().head(12)
    print(f"\n[top-sources] уникальных источников: {df['source'].nunique()}\n{top_src.to_string()}")

    # ── таймстампы: нормализация часов ──
    hour = df["pub_msk"].dt.hour.value_counts().sort_index()
    norm_share = (df["pub_msk"].dt.time == pd.Timestamp("10:00:00").time()).mean()
    print(f"\n[timestamps] доля записей в 10:00 МСК (нормализация Google): {norm_share:.1%}")
    print("часы (МСК):", dict(hour))

    # ── point-in-time: перенос публикаций на следующий торговый бар ──
    print(
        f"\n[point-in-time] публикаций в торговый день: {df['pub_is_trading'].mean():.1%}, "
        f"в выходной/праздник: {1 - df['pub_is_trading'].mean():.1%} "
        f"(все переносы → первый следующий торговый бар, без потерь)"
    )

    # ── примеры ──
    ex_cols = ["ticker", "pub_msk", "source", "title", "first_bar"]
    examples = df.sort_values("pub_msk").groupby("ticker").head(1)[ex_cols].reset_index(drop=True)
    print("\n[examples]\n", examples.to_string())

    # ── дубликаты заголовков (re-publish) ──
    dup_titles = df["title"].duplicated().mean()
    print(f"\n[dup] доля повторяющихся заголовков: {dup_titles:.1%}")

    # ── график: дневные счётчики + топ-источники ──
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), constrained_layout=True)
    wide = day_counts.unstack(0).fillna(0)
    bottom = pd.Series(0.0, index=wide.index)
    for tk in wide.columns:
        axes[0].bar(wide.index, wide[tk], bottom=bottom, label=tk, width=0.85)
        bottom = bottom + wide[tk]
    axes[0].set_title("Новостной архив Google News: статей в день по тикерам")
    axes[0].legend(ncol=5, fontsize=8)
    axes[0].tick_params(axis="x", rotation=45)
    ts = top_src.iloc[::-1]
    axes[1].barh(ts.index, ts.values)
    axes[1].set_title("Топ-10 источников (outlets)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(REPORTS / "news_archive_check.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
