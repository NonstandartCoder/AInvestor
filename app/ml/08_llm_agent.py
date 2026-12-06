import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TAG = "[llm-agent]"
WORKERS = 1  # последовательный режим: параллельные вызовы триггерят 429 бэкенда
BATCH = 8
OLLAMA_MODEL: str | None = None  # --ollama MODEL: локальный Qwen вместо z-ai (GLM)
SFX = ""  # --tag NAME: кэш llm_scores_raw_NAME.jsonl и выход llm_scores_NAME.csv
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")  # адрес сервера Ollama
SPACING_S = 3.0  # пауза между батчами
CACHE = C.PROC / "llm_scores_raw.jsonl"

TICKER_NAME = {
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

SYSTEM_PROMPT = (
    "Ты — помощник квант-инвестора, оцениваешь новостной фон для российских акций. "
    "Отвечай ТОЛЬКО валидным JSON без markdown и пояснений."
)

USER_TMPL = """Ниже {n} событий (тикер-день) из бэктеста. Для КАЖДОГО события оцени новостной фон и верни JSON-массив строго вида:
[{{"id": <номер события>, "n_relevant": <int, сколько заголовков релевантны компании>, "delta_pct": <float, поправка к прогнозу доходности в п.п., от -10 до 10>, "confidence": <float 0..1>, "reasoning": "<кратко, до 120 символов>", "key_news_ids": [<номера 1-3 важных новостей этого события>]}}]
Правила: отбрасывай омонимы и чужие отрасли (учитывай в n_relevant); если релевантных новостей нет — delta_pct: 0, confidence: 0; верни ровно {n} элементов массива, порядок — по id.

{items}"""


def load_digest_pairs() -> pd.DataFrame:
    """Тикер-дни тестовых окон (folds 1-3 + holdout) с дайджестом новостей."""
    preds = pd.read_parquet(C.PROC / "preds_news_b.parquet")
    preds["date"] = pd.to_datetime(preds["date"])
    test_pairs = (
        preds[preds["horizon"] == 1][["date", "ticker", "pred_reg"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    legal = pd.read_csv(C.PROC / "news_legal.csv", parse_dates=["pub_day", "first_bar"])

    rows = []
    for r in test_pairs.itertuples():
        win = legal[
            (legal["ticker"] == r.ticker)
            & (legal["first_bar"] > r.date - pd.Timedelta(days=7))
            & (legal["first_bar"] <= r.date)
        ].sort_values("first_bar", ascending=False)
        digest = ""
        if len(win):
            digest = "\n".join(
                f"{i + 1}. [{row.first_bar.date()}, {row.source}] {row.title[:180]}"
                for i, row in enumerate(win.head(10).itertuples())
            )
        rows.append(
            {
                "date": r.date,
                "ticker": r.ticker,
                "pred_reg": r.pred_reg,
                "n_news": len(win),
                "digest": digest,
                "name": TICKER_NAME.get(r.ticker, r.ticker),
            }
        )
    df = pd.DataFrame(rows)
    print(f"{TAG} тестовых тикер-дней: {len(df)}, с дайджестом: {(df['n_news'] > 0).sum()}")
    return df


def _empty_row(row: dict) -> dict:
    return {
        "date": row["date"].date().isoformat(),
        "ticker": row["ticker"],
        "n_news": row["n_news"],
        "delta_pct": 0.0,
        "confidence": 0.0,
        "n_relevant": 0,
        "reasoning": "",
        "key_news_ids": [],
        "status": "empty" if not row["digest"] else "batch_error",
    }


def _llm_call(user: str, tmp: str) -> None:
    """Один вызов LLM: по умолчанию z-ai chat (GLM, преднастроен в песочнице);
    --ollama MODEL — локальный Qwen через HTTP API Ollama (:11434; RTX 5070 12GB).
    Оба пути пишут OpenAI-style JSON в tmp, парсинг ниже общий."""
    if OLLAMA_MODEL:
        import urllib.request

        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 2048},
        }
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read())
        content = body["message"]["content"]
        Path(tmp).write_text(
            json.dumps({"choices": [{"message": {"content": content}}]}, ensure_ascii=False)
        )
    else:
        subprocess.run(
            ["z-ai", "chat", "-p", user, "-s", SYSTEM_PROMPT, "-o", tmp],
            capture_output=True,
            timeout=180,
            check=True,
        )


def _call_batch(batch: list[dict]) -> list[dict]:
    """Один вызов LLM на батч тикер-дней; возвращает per-item записи."""
    items = []
    for i, row in enumerate(batch, 1):
        items.append(
            f"=== Событие {i}: {row['ticker']} ({row['name']}), дата {row['date'].date()}, "
            f"прогноз бустинга на 1 день: {row['pred_reg']:+.2f}% ===\n{row['digest']}"
        )
    user = USER_TMPL.format(n=len(batch), items="\n\n".join(items))
    out_rows = []
    for attempt in range(6):
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tmp = tf.name
            _llm_call(user, tmp)
            content = json.loads(Path(tmp).read_text())["choices"][0]["message"]["content"]
            m = re.search(r"\[.*\]", content, re.S)
            arr = json.loads(m.group(0)) if m else []
            by_id = {}
            for el in arr if isinstance(arr, list) else []:
                if isinstance(el, dict) and "id" in el:
                    by_id[int(el["id"])] = el
            for i, row in enumerate(batch, 1):
                el = by_id.get(i)
                rec = _empty_row(row)
                if el is not None:
                    rec.update(
                        delta_pct=float(np.clip(float(el.get("delta_pct", 0.0)), -10, 10)),
                        confidence=float(np.clip(float(el.get("confidence", 0.0)), 0, 1)),
                        n_relevant=int(el.get("n_relevant", 0)),
                        reasoning=str(el.get("reasoning", ""))[:200],
                        key_news_ids=el.get("key_news_ids", []),
                        status="ok",
                    )
                else:
                    rec["status"] = "missing_item"
                out_rows.append(rec)
            time.sleep(SPACING_S)  # темп между батчами (последовательный режим)
            return out_rows
        except Exception as e:
            if tmp:
                Path(tmp).unlink(missing_ok=True)
            err_text = getattr(e, "stderr", "") or ""
            if isinstance(err_text, bytes):
                err_text = err_text.decode("utf-8", "replace")
            if "429" in err_text:
                wait = 300  # лимит бэкенда: длинная пауза
            else:
                wait = (20, 40, 80)[min(attempt, 2)]
            print(
                f"{TAG} батч попытка {attempt + 1}: {type(e).__name__} — пауза {wait}s", flush=True
            )
            time.sleep(wait)
    return [_empty_row(r) for r in batch]


def main() -> None:
    global OLLAMA_MODEL, CACHE, SFX
    if "--ollama" in sys.argv:
        OLLAMA_MODEL = sys.argv[sys.argv.index("--ollama") + 1]
        print(f"{TAG} LLM: локальная Ollama-модель {OLLAMA_MODEL}")
    if "--tag" in sys.argv:
        SFX = "_" + sys.argv[sys.argv.index("--tag") + 1]
        CACHE = C.PROC / f"llm_scores_raw{SFX}.jsonl"
        print(f"{TAG} кэш/выход с суффиксом '{SFX}': {CACHE.name}")
    df = load_digest_pairs()
    done: set = set()
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["status"] in ("ok", "empty"):
                    done.add((r["date"], r["ticker"]))
    todo = [
        r for r in df.to_dict("records") if (r["date"].date().isoformat(), r["ticker"]) not in done
    ]
    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
    print(
        f"{TAG} к запросам: {len(todo)} тикер-дней → {len(batches)} батчей × {BATCH} (кэш: {len(done)})"
    )

    t0 = time.time()
    n_ok = 0
    with CACHE.open("a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = {ex.submit(_call_batch, b): b for b in batches}
            for i, fut in enumerate(as_completed(futs), 1):
                results = fut.result()
                for rec in results:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_ok += rec["status"] in ("ok", "empty")
                f.flush()
                if i % 5 == 0:
                    print(
                        f"{TAG} батчей {i}/{len(batches)}, тикер-дней ok {n_ok} "
                        f"({time.time() - t0:.0f}s)",
                        flush=True,
                    )

    scores = pd.DataFrame(
        [json.loads(line) for line in CACHE.read_text().splitlines() if line.strip()]
    )
    scores = scores.drop_duplicates(subset=["date", "ticker"], keep="last")
    # неуспешные статусы не должны попадать в итог (пара доскорится при следующем запуске)
    scores = scores[scores["status"].isin(["ok", "empty"])]
    scores["date"] = pd.to_datetime(scores["date"])
    scores = scores[
        [
            "date",
            "ticker",
            "n_news",
            "n_relevant",
            "delta_pct",
            "confidence",
            "reasoning",
            "key_news_ids",
            "status",
        ]
    ]
    scores.to_csv(C.PROC / f"llm_scores{SFX}.csv", index=False)
    nn = scores[scores["n_news"] > 0]
    n_err = int((scores["status"].str.startswith(("error", "batch", "missing"))).sum())
    print(
        f"{TAG} готово: {len(scores)} строк; Δ≠0 у {(nn['delta_pct'].abs() > 1e-9).mean():.1%} строк с новостями; "
        f"median |Δ|={nn['delta_pct'].abs().median():.2f} п.п.; median confidence={nn['confidence'].median():.2f}; "
        f"ошибок/пропусков: {n_err}"
    )


if __name__ == "__main__":
    main()
