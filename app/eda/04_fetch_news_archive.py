import argparse
import email.utils
import json
import random
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# Тот же universe, что в 01/03-скриптах. Поисковая фраза — имя эмитента в кавычках
# (уточнено против омонимов: "Система" → "АФК Система", "Полюс" — оставлен как есть,
# доля шума оценивается в отчёте 05_news_archive_check.py).
TICKER_QUERY = {
    "SBER": "Сбербанк",
    "GAZP": "Газпром",
    "LKOH": "Лукойл",
    "GMKN": "Норникель",
    "YDEX": "Яндекс",
    "ROSN": "Роснефть",
    "TATN": "Татнефть",
    "MGNT": "Магнит",
    "MTSS": "МТС",
    "NVTK": "Новатэк",
    "PLZL": "Полюс",
    "CHMF": "Северсталь",
    "NLMK": "НЛМК",
    "AFKS": "АФК Система",
    "VTBR": "ВТБ",
}

MSK = timezone(timedelta(hours=3))
DEFAULT_OUT = RAW / "news_gnews.jsonl"
DEFAULT_STATE = RAW / "news_fetch_state.json"
RSS_URL = "https://news.google.com/rss/search?q={query}&hl=ru&gl=RU&ceid=RU:ru"
MAX_RETRIES = 4
BACKOFFS = [10, 25, 60, 120]
TAG = "[news-fetch]"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tickers", default="SBER,GAZP,YDEX,MGNT,CHMF", help="комма-список тикеров")
    p.add_argument("--start", default="2025-09-01", help="начало окна (YYYY-MM-DD, включительно)")
    p.add_argument("--end", default="2025-09-28", help="конец окна (YYYY-MM-DD, включительно)")
    p.add_argument("--slice", choices=["month", "week", "day"], default="week")
    p.add_argument("--sleep", type=float, default=1.5, help="пауза между запросами, сек (±0.5)")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--state", default=str(DEFAULT_STATE))
    return p.parse_args()


def _slices(start: datetime, end: datetime, kind: str) -> list[tuple[datetime, datetime]]:
    """Разбиение окна на слайсы (границы включаются в after:/before:)."""
    out, cur = [], start
    step = {"month": timedelta(days=30), "week": timedelta(days=6), "day": timedelta(days=0)}[kind]
    while cur <= end:
        nxt = min(cur + step, end)
        out.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return out


def _fetch_slice(query: str, sl: tuple[datetime, datetime]) -> list[dict]:
    """Один запрос Google News RSS с ретраями на 429/пустой ответ."""
    after, before = sl[0].strftime("%Y-%m-%d"), sl[1].strftime("%Y-%m-%d")
    q = f"{query} after:{after} before:{before}"
    url = RSS_URL.format(query=requests.utils.quote(q))
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(
                url,
                timeout=30,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AInvestor/0.1"},
            )
            if r.status_code == 429:
                raise RuntimeError("HTTP 429 (rate limit)")
            items = _parse_rss(r.text)
            if r.status_code == 200:
                return items
            raise RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:
            wait = BACKOFFS[min(attempt, len(BACKOFFS) - 1)]
            print(
                f"{TAG} {q[:40]}... попытка {attempt + 1} ошибка: {e} — пауза {wait}s",
                flush=True,
            )
            time.sleep(wait)
    print(f"{TAG} {q[:40]}... slice пропущен после {MAX_RETRIES} попыток", flush=True)
    return []


def _parse_rss(xml_text: str) -> list[dict]:
    """Парсинг RSS: title/link/source/pubDate → нормализованные записи."""
    root = ET.fromstring(xml_text.encode() if isinstance(xml_text, str) else xml_text)
    ch = root.find("channel")
    if ch is None:
        return []
    out = []
    for it in ch.findall("item"):

        def get(tag: str, _it=it) -> str:
            return (_it.findtext(tag) or "").strip()

        pub_raw = get("pubDate")
        try:
            pub_utc = email.utils.parsedate_to_datetime(pub_raw).astimezone(UTC)
        except Exception:
            continue  # без даты публикации статья непригодна для point-in-time
        src_el = it.find("source")
        out.append(
            {
                "title": re.sub(r"\s+", " ", get("title")),
                "link": get("link"),
                "source": (src_el.text or "").strip() if src_el is not None else "",
                "pub_utc": pub_utc.isoformat(),
                "pub_msk": pub_utc.astimezone(MSK).isoformat(),
            }
        )
    return out


def _fetch_range(query: str, sl: tuple[datetime, datetime]) -> list[dict]:
    """Загрузка диапазона с авто-декомпозицией при капе ~100 записей Google News:
    если слайс вернул ≥100 — делим пополам рекурсивно (до 1 дня). Пуб Date всё
    равно пост-фильтруется по датам при merge (после: /до: в Google неточны)."""
    items = _fetch_slice(query, sl)
    span = (sl[1] - sl[0]).days
    if len(items) >= 100 and span >= 2:
        mid = sl[0] + timedelta(days=span // 2)
        print(
            f"{TAG} кап на {sl[0].date()}..{sl[1].date()} ({len(items)}) → декомпозиция",
            flush=True,
        )
        time.sleep(1.5 + random.uniform(0.0, 0.5))
        left = _fetch_range(query, (sl[0], mid))
        time.sleep(1.5 + random.uniform(0.0, 0.5))
        right = _fetch_range(query, (mid + timedelta(days=1), sl[1]))
        items = left + right
    return items


def main() -> None:
    args = _parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")
    out_path, state_path = Path(args.out), Path(args.state)

    state: dict = {}
    if state_path.exists():
        state = json.loads(state_path.read_text())
    done: set = set(tuple(x) for x in state.get("done", []))
    out_path.touch(exist_ok=True)

    all_slices = _slices(start, end, args.slice)
    todo = [
        (tk, sl)
        for tk in tickers
        for sl in all_slices
        if (tk, sl[0].date().isoformat(), sl[1].date().isoformat()) not in done
    ]
    print(
        f"{TAG} тикеры={len(tickers)}, окно {args.start}..{args.end}, "
        f"слайс={args.slice}: всего {len(tickers) * len(all_slices)}, к загрузке {len(todo)}",
        flush=True,
    )

    n_articles, n_done = 0, 0
    with out_path.open("a", encoding="utf-8") as f:
        for tk, sl in todo:
            query = TICKER_QUERY[tk]
            items = _fetch_range(query, sl)
            for it in items:
                it.update(
                    ticker=tk,
                    query=query,
                    slice_start=sl[0].date().isoformat(),
                    slice_end=sl[1].date().isoformat(),
                    fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                )
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
            f.flush()
            n_articles += len(items)
            n_done += 1
            done.add((tk, sl[0].date().isoformat(), sl[1].date().isoformat()))
            if n_done % 10 == 0 or n_done == len(todo):
                state["done"] = sorted(done)
                state_path.write_text(json.dumps(state, ensure_ascii=False, indent=0))
                print(f"{TAG} прогресс {n_done}/{len(todo)}, статей {n_articles}", flush=True)
            time.sleep(args.sleep + random.uniform(0.0, 0.5))

    state["done"] = sorted(done)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=0))
    print(f"{TAG} готово: слайсов {n_done}, статей {n_articles} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
