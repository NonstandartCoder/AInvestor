"""
AInvestor — FastAPI inference service.

Эндпоинты:
    POST /predict            — прогноз boosting-моделью (real CatBoost, holdout-модели)
    POST /predict_corrected  — прогноз boosting + LLM-коррекция Qwen (cache/ollama)
    GET  /health             — healthcheck (статус модели, LLM, uptime)
    GET  /portfolio          — текущий портфель прогнозов автора
    GET  /docs               — OpenAPI Swagger UI (автогенерируется FastAPI)

Архитектура (соответствует §4.1 дизайн-дока):
    Request → Auth (static token) → FeatureBuilder (ml_dataset) → CatBoost inference
           → (опц.) LLM-correction (cache llm_scores.csv | live Ollama) → Combinator → Response

Запуск локально (рабочий real-CatBoost инференс):
    cd AInvestor
    uv run uvicorn app.inference.main:app --host 0.0.0.0 --port 8000 --reload
    # /predict отдаёт реальный прогноз обученной holdout-модели;
    # /predict_corrected отдаёт baseline + LLM-коррекцию из кэша llm_scores.csv
    #   (мгновенно, без GPU). Для live-Qwen: LLM_PROVIDER=ollama + запущенная Ollama.

Запуск в Docker:
    docker compose up -d --build
    docker compose exec AInvestor uvicorn app.inference.main:app --host 0.0.0.0 --port 8000

Переменные окружения (.env):
    AUTH_TOKEN=...                  # статический Bearer-токен (single-user)
    MODEL_DIR=app/data/models       # путь к CatBoost .cbm артефактам (holdout)
    DATA_DIR=app/data               # путь к ml_dataset.parquet + llm_scores.csv
    LLM_PROVIDER=cache              # cache | ollama | stub | openai | anthropic
    LLM_MODEL=qwen2.5-7b-instruct-q4
    OLLAMA_HOST=http://localhost:11434  # только для LLM_PROVIDER=ollama
    REDIS_URL=redis://localhost:6379/0
    POSTGRES_DSN=postgresql://ainvestor:ainvestor@localhost:5432/ainvestor
    LOG_LEVEL=INFO
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from .llm_gateway import LLMGateway, get_llm_gateway
from .model_loader import ModelRegistry, get_model_registry
from .schemas import (
    HealthResponse,
    PortfolioResponse,
    PredictRequest,
    PredictResponse,
    SubscriptionRequest,
    SubscriptionResponse,
)

logger = logging.getLogger("ainvestor.inference")
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

AUTH_TOKEN = os.getenv("AUTH_TOKEN", "dev-token-change-me")


# ---------------------------------------------------------------------------
# Auth dependency — один статический токен (single-user MVP)
# ---------------------------------------------------------------------------


async def verify_token(authorization: str | None = Header(default=None)) -> str:
    """Проверка Bearer-токена. Возвращает 'author' если ок, иначе 401."""
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or token != AUTH_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return "author"


# ---------------------------------------------------------------------------
# In-memory state (для MVP без PostgreSQL; в prod — SQLAlchemy)
# ---------------------------------------------------------------------------

_SUBSCRIPTIONS: set[str] = set()
_LAST_PREDICTIONS: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Lifespan — загрузка моделей при старте
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загрузить CatBoost-модели и LLM-шлюз при старте, освободить при остановке."""
    model_dir = Path(os.getenv("MODEL_DIR", "app/data/models"))
    data_dir = Path(os.getenv("DATA_DIR", "app/data"))
    registry = ModelRegistry(model_dir=model_dir, data_dir=data_dir)
    try:
        registry.load_all()
        logger.info("Loaded %d CatBoost models from %s", len(registry), model_dir)
    except Exception as exc:
        logger.warning("Model loading failed (running in stub mode): %s", exc)

    llm = LLMGateway(provider=os.getenv("LLM_PROVIDER", "cache"))
    app.state.model_registry = registry
    app.state.llm_gateway = llm
    app.state.started_at = time.time()
    yield
    logger.info("Shutting down inference service")


app = FastAPI(
    title="AInvestor Inference API",
    description="ML System Design - "
    "Iteration 1. Hybrid boosting + LLM-agent for MOEX short-term forecasting.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8501"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Эндпоинты
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Healthcheck — статус модели, LLM, uptime. Без авторизации (для k8s/Docker probes)."""
    registry: ModelRegistry = app.state.model_registry
    llm: LLMGateway = app.state.llm_gateway
    uptime_s = time.time() - app.state.started_at
    return HealthResponse(
        status="ok" if len(registry) > 0 else "degraded",
        version=app.version,
        uptime_s=round(uptime_s, 1),
        models_loaded=len(registry),
        llm_provider=llm.provider,
        llm_ready=llm.is_ready(),
        timestamp=datetime.now(UTC),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(verify_token)],
)
async def predict(
    req: PredictRequest,
    registry: ModelRegistry = Depends(get_model_registry),  # noqa: B008
    llm: LLMGateway = Depends(get_llm_gateway),  # noqa: B008
) -> PredictResponse:
    """
    Разовый long-режим прогноз.

    Поток:
      1. Build features для тикера на дату t (lagged OHLCV, макро, fundamentals).
      2. CatBoost inference → baseline_close(t+h).
      3. (опц.) LLM-correction → delta_pct, confidence.
      4. Combinator: F = baseline_close × (1 + delta_pct/100).
      5. Cache в _LAST_PREDICTIONS (TTL 30 мин в Redis в prod).

    Latency-бюджет: ≤ 5 минут (см. §4.3 дизайн-дока).
    """
    t0 = time.perf_counter()
    if req.horizon not in (1, 2, 3, 5):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"horizon must be in {{1, 2, 3, 5}}, got {req.horizon}",
        )

    # 1) Baseline прогноз boosting-моделью.
    try:
        baseline = registry.predict(
            ticker=req.ticker,
            horizon=req.horizon,
            as_of_date=req.as_of_date,
            use_mvp=req.use_mvp,
        )
    except KeyError as exc:
        # Различаем: модель не загружена vs нет фичей для (ticker, date).
        msg = str(exc)
        if "no features for ticker" in msg or "as_of_date" in msg:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=msg,
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"model not loaded for horizon={req.horizon} (run training first)",
        ) from exc
    except Exception as exc:
        logger.exception("boosting inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"boosting inference error: {exc}",
        ) from exc

    # 2) LLM-коррекция (только для MVP-режима и если есть новости).
    delta_pct = 0.0
    confidence = 0.7
    key_news: list[str] = []
    reasoning = "no news signal"

    if req.use_mvp and req.include_llm:
        try:
            correction = await llm.correct(
                ticker=req.ticker,
                target_date=req.as_of_date,
                baseline_close=baseline.close,
                horizon=req.horizon,
            )
            delta_pct = correction.delta_pct
            confidence = correction.confidence
            key_news = correction.key_news
            reasoning = correction.reasoning
        except Exception as exc:
            logger.warning("LLM correction failed, returning baseline only: %s", exc)

    # 3) Combinator: F = baseline × (1 + delta/100), delta clipped to [-10, +10].
    delta_clipped = max(-10.0, min(10.0, delta_pct))
    final_close = baseline.close * (1 + delta_clipped / 100)

    latency_ms = (time.perf_counter() - t0) * 1000

    response = PredictResponse(
        ticker=req.ticker,
        as_of_date=req.as_of_date,
        horizon=req.horizon,
        baseline_close=round(baseline.close, 4),
        mvp_close=round(final_close, 4) if req.use_mvp else None,
        delta_pct=round(delta_clipped, 3) if req.use_mvp else None,
        confidence=round(confidence, 3) if req.use_mvp else None,
        key_news=key_news,
        reasoning=reasoning if req.use_mvp else None,
        latency_ms=round(latency_ms, 1),
        disclaimer="Не является индивидуальной инвестиционной рекомендацией в смысле 39-ФЗ.",
    )

    # Кэш в памяти (в prod — Redis с TTL 30 мин).
    _LAST_PREDICTIONS[req.ticker] = response.model_dump()
    return response


@app.post(
    "/predict_corrected",
    response_model=PredictResponse,
    dependencies=[Depends(verify_token)],
)
async def predict_corrected(
    req: PredictRequest,
    registry: ModelRegistry = Depends(get_model_registry),  # noqa: B008
    llm: LLMGateway = Depends(get_llm_gateway),  # noqa: B008
) -> PredictResponse:
    """
    Прогноз boosting + LLM-коррекция Qwen (комбинатор A→C из дизайн-дока).

    Поток:
      1. Build features для тикера на дату t (готовая строка из ml_dataset).
      2. CatBoost inference → baseline close(t+h).
      3. LLM-correction: провайдер cache → готовая коррекция из llm_scores.csv
         (мгновенно); провайдер ollama → live-Qwen через Ollama (если пары нет в кэше).
      4. Combinator: F = baseline_close × (1 + delta_pct/100), delta clipped [-10, +10].
      5. Cache в _LAST_PREDICTIONS.
    """
    t0 = time.perf_counter()
    if req.horizon not in (1, 2, 3, 5):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"horizon must be in {{1, 2, 3, 5}}, got {req.horizon}",
        )

    # 1) Baseline прогноз boosting-моделью.
    try:
        baseline = registry.predict(
            ticker=req.ticker,
            horizon=req.horizon,
            as_of_date=req.as_of_date,
            use_mvp=req.use_mvp,
        )
    except KeyError as exc:
        # Различаем: модель не загружена vs нет фичей для (ticker, date).
        msg = str(exc)
        if "no features for ticker" in msg or "as_of_date" in msg:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=msg,
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"model not loaded for horizon={req.horizon} (run training first)",
        ) from exc
    except Exception as exc:
        logger.exception("boosting inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"boosting inference error: {exc}",
        ) from exc

    # 2) LLM-коррекция.
    delta_pct = 0.0
    confidence = 0.7
    key_news: list[str] = []
    reasoning = "no llm signal"
    try:
        correction = await llm.correct(
            ticker=req.ticker,
            target_date=req.as_of_date,
            baseline_close=baseline.close,
            horizon=req.horizon,
            baseline_return_pct=baseline.return_pct,
        )
        delta_pct = correction.delta_pct
        confidence = correction.confidence
        key_news = correction.key_news
        reasoning = correction.reasoning
    except Exception as exc:
        logger.warning("LLM correction failed, returning baseline only: %s", exc)

    # 3) Combinator: F = baseline × (1 + delta/100), delta clipped to [-10, +10].
    delta_clipped = max(-10.0, min(10.0, delta_pct))
    final_close = baseline.close * (1 + delta_clipped / 100)

    latency_ms = (time.perf_counter() - t0) * 1000

    response = PredictResponse(
        ticker=req.ticker,
        as_of_date=req.as_of_date,
        horizon=req.horizon,
        baseline_close=round(baseline.close, 4),
        mvp_close=round(final_close, 4),
        delta_pct=round(delta_clipped, 3),
        confidence=round(confidence, 3),
        key_news=key_news,
        reasoning=reasoning,
        latency_ms=round(latency_ms, 1),
        disclaimer="Не является индивидуальной инвестиционной рекомендацией в смысле 39-ФЗ.",
    )

    _LAST_PREDICTIONS[req.ticker] = response.model_dump()
    return response


@app.post(
    "/subscribe",
    response_model=SubscriptionResponse,
    dependencies=[Depends(verify_token)],
)
async def subscribe(req: SubscriptionRequest) -> SubscriptionResponse:
    """Подписать тикер на short-режим мониторинга (cron каждые 30 мин)."""
    _SUBSCRIPTIONS.add(req.ticker)
    return SubscriptionResponse(
        ticker=req.ticker,
        subscription_id=f"sub_{abs(hash(req.ticker)) % 100000}",
        active=True,
        message=f"Subscribed {req.ticker} to short-mode monitoring (cron 30 min)",
    )


@app.get(
    "/portfolio",
    response_model=PortfolioResponse,
    dependencies=[Depends(verify_token)],
)
async def portfolio() -> PortfolioResponse:
    """Текущий портфель: watchlist + последние прогнозы по каждому тикеру."""
    return PortfolioResponse(
        watchlist=sorted(_SUBSCRIPTIONS),
        last_predictions=_LAST_PREDICTIONS,
        count=len(_LAST_PREDICTIONS),
    )


@app.get("/")
async def root() -> dict:
    """Корневой эндпоинт — ссылки на основные ресурсы."""
    return {
        "service": "AInvestor Inference API",
        "docs": "/docs",
        "health": "/health",
        "endpoints": ["/predict", "/predict_corrected", "/subscribe", "/portfolio", "/health"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.inference.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
