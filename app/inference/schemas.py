"""Pydantic-схемы запросов и ответов AInvestor Inference API."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Horizon = Literal[1, 2, 3, 5]


class PredictRequest(BaseModel):
    """Запрос разового long-режим прогноза."""

    ticker: str = Field(..., examples=["SBER"], description="MOEX ticker (без суффикса .ME)")
    horizon: Horizon = Field(..., examples=[5], description="Горизонт прогноза в торговых днях")
    as_of_date: date = Field(
        default_factory=lambda: date.today(),
        examples=["2025-11-13"],
        description="Дата, на которую строится прогноз (по умолчанию сегодня)",
    )
    use_mvp: bool = Field(
        default=False,
        description="True — MVP-режим (boosting + LLM-коррекция); False — только baseline",
    )
    include_llm: bool = Field(
        default=True,
        description="Включить LLM-коррекцию (только если use_mvp=True). False — boosting-only MVP.",
    )


class PredictResponse(BaseModel):
    """Ответ прогноза: baseline + (опц.) MVP с delta/confidence/news."""

    ticker: str
    as_of_date: date
    horizon: int
    baseline_close: float = Field(..., description="Прогноз boosting-модели цены закрытия")
    mvp_close: float | None = Field(None, description="Финальный прогноз после LLM-коррекции")
    delta_pct: float | None = Field(
        None, ge=-10, le=10, description="Коррекция LLM в процентах, клиппed [-10, +10]"
    )
    confidence: float | None = Field(None, ge=0, le=1, description="Confidence LLM-агента")
    key_news: list[str] = Field(
        default_factory=list, description="ID новостей, повлиявших на коррекцию"
    )
    reasoning: str | None = Field(
        None, description="Краткое объяснение коррекции (1-2 предложения)"
    )
    latency_ms: float = Field(..., description="Время обработки запроса в миллисекундах")
    disclaimer: str = Field(
        default="Не является индивидуальной инвестиционной рекомендацией в смысле 39-ФЗ."
    )


class SubscriptionRequest(BaseModel):
    """Запрос подписки тикера на short-режим мониторинга."""

    ticker: str = Field(..., examples=["GAZP"])


class SubscriptionResponse(BaseModel):
    """Подтверждение подписки."""

    ticker: str
    subscription_id: str
    active: bool
    message: str


class PortfolioResponse(BaseModel):
    """Текущий портфель прогнозов автора."""

    watchlist: list[str]
    last_predictions: dict[str, dict]
    count: int


class HealthResponse(BaseModel):
    """Healthcheck-ответ."""

    status: Literal["ok", "degraded", "down"]
    version: str
    uptime_s: float
    models_loaded: int
    llm_provider: str
    llm_ready: bool
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LLMCorrection(BaseModel):
    """Внутренняя схема LLM-коррекции (возвращается LLM-шлюзом)."""

    delta_pct: float = Field(..., ge=-10, le=10)
    confidence: float = Field(..., ge=0, le=1)
    reasoning: str
    key_news: list[str] = Field(default_factory=list)
