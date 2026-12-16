"""
LLM-шлюз для коррекции boosting-прогноза.

Поддерживает провайдеры:
    - stub    : детерминированная псевдо-коррекция (для dev/load-test, без GPU/API)
    - cache   : готовые LLM-коррекции из llm_scores.csv (ветка C из HW4, ~1995 пар;
                Ollama-скоринг уже выполнен офлайн — мгновенный ответ, без GPU)
    - ollama  : локальная Qwen2.5-7B через Ollama HTTP API (live, нужен GPU;
                если для пары (date,ticker) есть кэш — берётся оттуда, без вызова)

Все провайдеры возвращают одинаковый LLMCorrection (валидированный pydantic-схемой).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import Request

from .schemas import LLMCorrection

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты — помощник квант-инвестора, оцениваешь новостной фон для российских акций.
Отвечай ТОЛЬКО валидным JSON без markdown и пояснений.

JSON schema:
{
  "delta_pct": float в [-10, +10],   # поправка к прогнозу доходности, п.п.
  "confidence": float в [0, 1],
  "reasoning": str (кратко, до 120 символов),
  "key_news_ids": [int]  # номера 1-3 важных новостей из дайджеста
}

Если релевантных новостей нет — delta_pct: 0, confidence: 0."""

USER_TMPL = """
Тикер: {ticker} ({name}), дата прогноза: {date}, прогноз бустинга на 1 день: {pred:+.2f}%.

Свежие новости за 7 дней до даты (id | дата | заголовок):
{digest}

Оцени новостной фон и верни JSON-поправку по схеме. Если релевантных для компании
новостей нет — delta_pct: 0, confidence: 0."""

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


def _data_dir() -> Path:
    """app/data: ищем относительно этого файла (app/inference/llm_gateway.py)."""
    return Path(__file__).resolve().parents[1] / "data"


class LLMGateway:
    """Унифицированный интерфейс к LLM-провайдерам."""

    def __init__(self, provider: str = "stub", model: str | None = None) -> None:
        self.provider = provider.lower()
        self.model = model or os.getenv("LLM_MODEL", "qwen2.5-7b-instruct-q4")
        self._cache: pd.DataFrame | None = None
        self._news: pd.DataFrame | None = None
        if self.provider in ("cache", "ollama"):
            self._load_cache()
        self._ready = self._check_ready()

    def _load_cache(self) -> None:
        """Загрузить llm_scores.csv (готовые C-коррекции из HW4) и news_legal.csv."""
        cache_path = _data_dir() / "processed" / "llm_scores.csv"
        if cache_path.exists():
            self._cache = pd.read_csv(cache_path)
            self._cache["date"] = pd.to_datetime(self._cache["date"])
            logger.info(
                "LLM cache loaded: %d rows, %s..%s",
                len(self._cache),
                self._cache["date"].min().date(),
                self._cache["date"].max().date(),
            )
        else:
            logger.warning(
                "llm_scores.csv not found at %s — cache/ollama fallback to stub", cache_path
            )

        news_path = _data_dir() / "processed" / "news_legal.csv"
        if news_path.exists() and self.provider == "ollama":
            self._news = pd.read_csv(news_path, parse_dates=["pub_day", "first_bar"])
            logger.info("News archive loaded: %d rows", len(self._news))

    def _check_ready(self) -> bool:
        """Проверка доступности провайдера при инициализации."""
        if self.provider == "stub":
            return True
        if self.provider == "cache":
            return self._cache is not None and len(self._cache) > 0
        if self.provider == "ollama":
            return True  # live-вызов; готовность проверяется при первом запросе
        if self.provider in ("openai", "anthropic"):
            return bool(os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY"))
        return False

    def is_ready(self) -> bool:
        return self._ready

    async def correct(
        self,
        ticker: str,
        target_date: date,
        baseline_close: float,
        horizon: int,
        baseline_return_pct: float = 0.0,
    ) -> LLMCorrection:
        """
        Запросить LLM-коррекцию для baseline-прогноза.

        provider="cache": мгновенный возврат готовой коррекции из llm_scores.csv
            (если пара (date, ticker) есть в кэше; иначе delta=0).
        provider="ollama": если пара в кэше — берётся оттуда; иначе live-вызов Qwen.
        provider="stub": детерминированная псевдо-коррекция.
        """
        # cache и ollama сначала смотрят в кэш llm_scores.csv (ветка C уже посчитана).
        if self.provider in ("cache", "ollama") and self._cache is not None:
            hit = self._cache_lookup(ticker, target_date)
            if hit is not None:
                return hit
            # cache-провайдер без попадания → delta=0 (не выдумываем)
            if self.provider == "cache":
                logger.info("cache miss for %s %s — returning delta=0", ticker, target_date)
                return LLMCorrection(
                    delta_pct=0.0,
                    confidence=0.0,
                    reasoning="no cached LLM correction for this (ticker, date)",
                    key_news=[],
                )
            # ollama: промахнулись по кэшу → live-вызов ниже

        if self.provider == "stub":
            return self._stub_correct(ticker, target_date, baseline_close, horizon)

        if self.provider == "ollama":
            return await self._ollama_correct(ticker, target_date, baseline_return_pct)

        if self.provider == "openai":
            return await self._openai_correct(ticker, target_date, baseline_close, horizon)

        if self.provider == "anthropic":
            return await self._anthropic_correct(ticker, target_date, baseline_close, horizon)

        logger.warning("Unknown LLM provider %r, falling back to stub", self.provider)
        return self._stub_correct(ticker, target_date, baseline_close, horizon)

    def _cache_lookup(self, ticker: str, target_date: date) -> LLMCorrection | None:
        """Поиск готовой коррекции в llm_scores.csv по (ticker, date)."""
        if self._cache is None:
            return None
        ts = pd.Timestamp(target_date)
        hit = self._cache[(self._cache["ticker"] == ticker) & (self._cache["date"] == ts)]
        if len(hit) == 0:
            return None
        r = hit.iloc[0]
        # key_news_ids хранится как строка-список "[1, 2]" — парсим
        try:
            kids = json.loads(str(r["key_news_ids"])) if r["key_news_ids"] else []
        except (json.JSONDecodeError, TypeError):
            kids = []
        return LLMCorrection(
            delta_pct=float(r["delta_pct"]),
            confidence=float(r["confidence"]),
            reasoning=str(r["reasoning"]) if pd.notna(r["reasoning"]) else "",
            key_news=[str(k) for k in kids],
        )

    # ------------------------------------------------------------------
    # Stub — детерминированная псевдо-коррекция
    # ------------------------------------------------------------------

    def _stub_correct(
        self,
        ticker: str,
        target_date: date,
        baseline_close: float,
        horizon: int,
    ) -> LLMCorrection:
        """Детерминированная псевдо-коррекция: delta = hash(ticker, date) % 21 - 10 ∈ [-10, +10]."""
        key = f"{ticker}|{target_date.isoformat()}|{baseline_close:.2f}".encode()
        h = int(hashlib.sha256(key).hexdigest(), 16)
        delta = (h % 21) - 10  # [-10, +10]
        confidence = 0.3 + (h % 70) / 100.0  # [0.3, 1.0)
        return LLMCorrection(
            delta_pct=float(delta),
            confidence=float(confidence),
            reasoning=f"stub correction for {ticker} on {target_date}: delta={delta}%",
            key_news=[f"news_{h % 1000:03d}"],
        )

    # ------------------------------------------------------------------
    # Ollama — локальная Qwen2.5-7B (live, для пар вне кэша)
    # ------------------------------------------------------------------

    def _build_digest(self, ticker: str, target_date: date, limit: int = 10) -> str:
        """Дайджест свежих новостей за 7 дней до target_date (как в 08_llm_agent.py)."""
        if self._news is None:
            return "(новости недоступны)"
        ts = pd.Timestamp(target_date)
        win = self._news[
            (self._news["ticker"] == ticker)
            & (self._news["first_bar"] > ts - pd.Timedelta(days=7))
            & (self._news["first_bar"] <= ts)
        ].sort_values("first_bar", ascending=False)
        if len(win) == 0:
            return "(релевантных новостей за 7 дней нет)"
        lines = []
        for i, row in enumerate(win.head(limit).itertuples(), 1):
            title = str(row.title)[:180]
            d = row.first_bar.date() if pd.notna(row.first_bar) else "?"
            src = getattr(row, "source", "?")
            lines.append(f"{i}. [{d}, {src}] {title}")
        return "\n".join(lines)

    async def _ollama_correct(
        self,
        ticker: str,
        target_date: date,
        baseline_return_pct: float,
    ) -> LLMCorrection:
        """Live-вызов локальной Ollama HTTP API: POST {OLLAMA_HOST}/api/chat."""
        import httpx

        digest = self._build_digest(ticker, target_date)
        user_prompt = USER_TMPL.format(
            ticker=ticker,
            name=TICKER_NAME.get(ticker, ticker),
            date=target_date.isoformat(),
            pred=baseline_return_pct,
            digest=digest,
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 512},
        }
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                resp = await client.post(f"{host}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                content = data["message"]["content"]
                return self._parse_json_correction(content)
            except Exception as exc:
                logger.warning("Ollama call failed: %s — returning delta=0", exc)
                return LLMCorrection(
                    delta_pct=0.0,
                    confidence=0.0,
                    reasoning=f"ollama error: {exc}",
                    key_news=[],
                )

    # ------------------------------------------------------------------
    # Хелперы
    # ------------------------------------------------------------------

    def _build_user_prompt(
        self, ticker: str, target_date: date, baseline_close: float, horizon: int
    ) -> str:
        return (
            f"Ticker: {ticker}\n"
            f"Target date: {target_date.isoformat()}\n"
            f"Baseline close forecast (boosting): {baseline_close:.2f} RUB\n"
            f"Horizon: {horizon} trading days\n\n"
            f"Recent news (id | date | headline | summary):\n"
            f"news_001 | 2025-11-12 | {ticker} reports Q3 earnings | "
            f"Net income up 12% YoY, in line with consensus.\n"
            f"news_002 | 2025-11-11 | CBR keeps key rate at 16% | "
            f"Central Bank signals dovish tilt for Q1 2026.\n\n"
            f"Output JSON correction per schema."
        )

    def _parse_json_correction(self, content: str) -> LLMCorrection:
        """Парсинг JSON-ответа LLM с валидацией через pydantic."""
        try:
            data = json.loads(content)
            delta = max(-10.0, min(10.0, float(data.get("delta_pct", 0.0))))
            return LLMCorrection(
                delta_pct=delta,
                confidence=max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
                reasoning=str(data.get("reasoning", "")),
                key_news=[str(k) for k in data.get("key_news_ids", data.get("key_news", []))],
            )
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning("LLM returned invalid JSON: %s — returning delta=0", exc)
            return LLMCorrection(
                delta_pct=0.0,
                confidence=0.0,
                reasoning=f"invalid LLM JSON: {exc}",
                key_news=[],
            )


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------


def get_llm_gateway(request: Request) -> LLMGateway:
    """Возвращает LLM-шлюз из app.state."""
    return request.app.state.llm_gateway
