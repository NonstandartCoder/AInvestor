import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TAG = "[news-features]"

# Позитивные/негативные стемы для заголовков (substring-матч по нижнему регистру).
POS_STEMS = [
    "рекорд",
    "прибыл",
    "вырос",
    "рост ",
    "выручка выросла",
    "превысил",
    "дивиденд",
    "выкуп",
    "повышение",
    "повысил",
    "повышен",
    "одобрил",
    "успех",
    "контракт",
    "победа",
    "восстановлен",
    "расширени",
    "запуск",
    "инвестици",
    "обновил максимум",
    "обновила максимум",
    "увеличил",
    "увеличен",
    "улучш",
    "выпла",
    "модернизация",
    "новый завод",
    "лярд",
    "млрд на",
    "снизил долг",
    "погасил",
    "купил",
    "приобрел",
    "премия",
    "бонус",
    "дочерка прибыли",
]
NEG_STEMS = [
    "убыт",
    "упал",
    "падение",
    "обвал",
    "сниж",
    "штраф",
    "суд",
    "иск ",
    "иска",
    "расследован",
    "отставк",
    "сокращ",
    "урезал",
    "приостанов",
    "приостан",
    "отмен",
    "дефолт",
    "санкц",
    "просроч",
    "кризис",
    "срыв",
    "задержк",
    "проверк",
    "арест",
    "задержан",
    "понизил",
    "понижен",
    "отозвал",
    "взятк",
    "взяточ",
    "разводнени",
    "уволен",
    "против ",
    "жалоб",
    "долг вырос",
    "заморозк",
    "конфиск",
    "перебои",
    "авария",
    "отзыв лиценз",
    "отзыв рейтин",
    "понижен прогноз",
    "урезает прогноз",
]


def _count_stems(title: str, stems: list[str]) -> int:
    t = title.lower()
    return sum(1 for s in stems if s in t)


def load_legal_archive(cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Архив → дедуп → пост-фильтр по датам окна → first_bar (первый торговый
    день строго после дня публикации)."""
    rows = [
        json.loads(line) for line in (C.RAW / "news_gnews.jsonl").read_text().splitlines() if line
    ]
    df = pd.DataFrame(rows)
    df["pub_utc"] = pd.to_datetime(df["pub_utc"], utc=True).dt.tz_localize(None)
    df["pub_msk"] = (
        pd.to_datetime(df["pub_msk"], utc=True).dt.tz_convert("Etc/GMT-3").dt.tz_localize(None)
    )
    n0 = len(df)
    df = df.drop_duplicates(subset=["ticker", "title", "pub_utc"]).reset_index(drop=True)
    # пост-фильтр: Google after:/before: неточны — оставляем только архив в окне данных
    lo, hi = pd.Timestamp("2022-12-01"), cal.max() + pd.Timedelta(days=1)
    df = df[(df["pub_msk"].dt.normalize() >= lo) & (df["pub_msk"].dt.normalize() <= hi)]
    df = df[df["ticker"].isin(C.TICKERS)].copy()
    df["pub_day"] = df["pub_msk"].dt.normalize()

    pos_map = {d: i for i, d in enumerate(cal)}

    def _first_bar(d: pd.Timestamp) -> pd.Timestamp:
        """Первый торговый день строго после дня публикации (консервативное
        правило этапа 1). Публикации после последнего бара календаря → NaT/drop."""
        if d in pos_map and pos_map[d] + 1 < len(cal):
            return cal[pos_map[d] + 1]
        if d in pos_map:
            return pd.NaT
        nxt = cal[cal > d]
        return nxt[0] if len(nxt) else pd.NaT

    df["first_bar"] = df["pub_day"].map(_first_bar)
    # публикации в день позже последнего бара календаря не имеют легального бара — drop
    df = df[df["first_bar"].notna()].reset_index(drop=True)

    df["lex_pos"] = df["title"].map(lambda t: _count_stems(str(t), POS_STEMS))
    df["lex_neg"] = df["title"].map(lambda t: _count_stems(str(t), NEG_STEMS))
    df["lex_net"] = df["lex_pos"] - df["lex_neg"]
    print(
        f"{TAG} архив: сырых {n0}, после дедупа и пост-фильтра {len(df)}; "
        f"период {df['pub_day'].min().date()}..{df['pub_day'].max().date()}; "
        f"титулов с lex|net|>0: {(df['lex_net'] != 0).mean():.1%}"
    )
    cols = [
        "ticker",
        "pub_day",
        "first_bar",
        "pub_msk",
        "source",
        "title",
        "lex_pos",
        "lex_neg",
        "lex_net",
    ]
    df[cols].to_csv(C.PROC / "news_legal.csv", index=False)
    return df[cols]


def build_features(legal: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Rolling-фичи по (ticker, date). Фичи датируются полем first_bar (момент
    легальности), rolling — по торговому календарю."""
    g = (
        legal.groupby(["ticker", "first_bar"])
        .agg(
            n=("title", "size"),
            n_src=("source", "nunique"),
            lex_pos=("lex_pos", "sum"),
            lex_neg=("lex_neg", "sum"),
            lex_net=("lex_net", "sum"),
        )
        .reset_index()
        .rename(columns={"first_bar": "date"})
    )

    # pivot: одинаковый торговый календарь для всех тикеров → rolling по оси дат
    def roll(col: str, k: int, how: str = "sum") -> pd.DataFrame:
        w = g.pivot(index="date", columns="ticker", values=col).reindex(cal)
        w.index.name = "date"  # reindex(cal) сбрасывает имя индекса
        if how == "sum":
            w = w.rolling(k, min_periods=1).sum()
        elif how == "max":
            w = w.rolling(k, min_periods=1).max()
        return w.stack().rename(f"{col}_{k}d").reset_index()

    feats = None
    for col, k in [
        ("n", 1),
        ("n", 3),
        ("n", 7),
        ("n_src", 7),
        ("lex_pos", 1),
        ("lex_neg", 1),
        ("lex_pos", 3),
        ("lex_neg", 3),
        ("lex_net", 7),
    ]:
        r = roll(col, k)
        feats = r if feats is None else feats.merge(r, on=["date", "ticker"], how="outer")

    # burst: счётчик 1d относительно среднего дневного темпа за предыдущие 30 дней
    n1 = g.pivot(index="date", columns="ticker", values="n").reindex(cal)
    n1.index.name = "date"
    n1 = n1.fillna(0.0)
    base30 = n1.rolling(30, min_periods=5).mean().shift(1)
    burst = (n1 / base30.replace(0, np.nan)).clip(0, 10).fillna(0.0)
    burst.index.name = "date"
    feats = feats.merge(
        burst.stack().rename("news_burst_1d").reset_index(), on=["date", "ticker"], how="outer"
    )

    feats["date"] = pd.to_datetime(feats["date"])
    out = feats.rename(
        columns={
            "n_1d": "news_cnt_1d",
            "n_3d": "news_cnt_3d",
            "n_7d": "news_cnt_7d",
            "n_src_7d": "news_src_7d",
        }
    )
    news_cols = [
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
    out = out[["date", "ticker"] + news_cols].sort_values(["ticker", "date"]).reset_index(drop=True)
    out[news_cols] = out[news_cols].fillna(0.0)
    print(
        f"{TAG} фичи: {len(out)} строк (ticker×дата календаря), "
        f"строк с news_cnt_7d>0: {(out['news_cnt_7d'] > 0).mean():.1%}"
    )
    out.to_csv(C.PROC / "news_features.csv", index=False)
    return out


def main() -> None:
    ohlcv = pd.read_csv(C.RAW / "ohlcv_tv_all.csv", parse_dates=["TRADEDATE"])
    cal = pd.DatetimeIndex(sorted(ohlcv["TRADEDATE"].unique()))
    print(f"{TAG} календарь {cal.min().date()}..{cal.max().date()} ({len(cal)} баров)")

    legal = load_legal_archive(cal)
    feats = build_features(legal, cal)
    print(
        f"{TAG} готово: news_legal.csv ({len(legal)} записей), "
        f"news_features.csv ({len(feats)} строк)"
    )


if __name__ == "__main__":
    main()
