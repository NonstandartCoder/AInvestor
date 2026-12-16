# AInvestor

AI agent, который помогает инвестировать без необходимости самостоятельного мониторинга новостей, отчетов и других источников.
В тоже время инструмент предполагается достаточно гибким, степень самостоятельности агента будет настраиваемой.
В 1 итерации преподлагается лишь выдача определенных прогнозов на некоторый горизонт. На данном этапе проект рассматривается
лишь для личного использования и выдача предсказаний не является инвестиционной рекомендацией в смысле 39-ФЗ «О рынке ценных бумаг».

## Запуск проекта

Проект основан на [uv](https://docs.astral.sh/uv/) и Docker. Запуск предполагается полностью локальным, на локальных моделях.
При необходимости можно подключать внешние API (MOEX ISS, CBR, новостные RSS) — ключи прокидываются через `.env`.

### Через Docker (рекомендуется)

~~~bash
# 1. Сборка и запуск контейнера в фоне
docker compose up -d --build

# 2. Войти в контейнер для интерактивной работы
docker compose exec AInvestor bash

# 3. Запуск EDA-скриптов внутри контейнера
uv run python app/eda/01_fetch_moex_ohlcv.py    # загрузка OHLCV с MOEX ISS API
uv run python app/eda/02_eda_analysis.py        # очистка, adjustment, визуализации, отчёт
uv run python app/eda/03_fetch_ohlcv_tradingview.py  # fallback-источник: TradingView + CBR

# 4. HW3: ML-пайплайн (данные -> бейзлайн/MVP -> бэктест -> SHAP)
uv run python app/ml/01_build_dataset.py        # предобработка, фичи, цели, QC
uv run python app/ml/02_train_baseline.py       # бейзлайн: Naive + CatBoost (walk-forward + hold-out)
uv run python app/ml/03_train_mvp.py            # основная модель: расширенные фичи + ΔDA-абляция
uv run python app/ml/04_backtest.py             # A/B-бэктест long-only стратегии 2024-08..2025-07
uv run python app/ml/05_feature_importance.py   # SHAP top-20 по hold-out-моделям

# 5. HW3, новостной блок: ветки A/B/C (диздок Этап 2.7, Этап 3)
uv run python app/eda/04_fetch_news_archive.py  # архив новостей Google News RSS (2023-01..2025-11, resume)
uv run python app/eda/05_news_archive_check.py  # проверка архива на малом отрезке: покрытие + point-in-time
uv run python app/ml/06_build_news_features.py  # новостные фичи (без LLM): счётчики + словарный сентимент
uv run python app/ml/07_train_with_news.py      # вариант B: baseline + новостные фичи (те же фолды)
uv run python app/ml/08_llm_agent.py            # вариант C: LLM-коррекция Δ на тикер-день (z-ai GLM; resume)
uv run python app/ml/08_llm_agent.py --ollama qwen2.5:7b-instruct-q4_K_M  # то же локально на GPU (Этап 3)
./app/ml/run_qwen_local.sh                      # локальный прогон Qwen + сравнение с GLM (A/B LLM, Этап 3)
uv run python app/ml/09_compare_abc.py          # сравнение A/B/C: метрики + bootstrap + hit-rate
uv run python app/ml/10_backtest_abc.py         # long-only бэктест A/B/C на общих окнах (simulate из 04)
uv run python app/ml/11_feature_importance_news.py  # SHAP-вклад новостного блока (B vs A)
uv run python app/ml/12_horizon_ablation.py     # эффект Δ-коррекции по горизонтам h=1..5 (диздок Этап 2.7)

# Локальная Ollama для 08 через docker-compose (GPU 5070):
docker compose up -d ollama                     # сервис ollama на :11434; AInvestor (host-сеть)
                                                # видит его как http://localhost:11434 — OLLAMA_URL не нужна
docker compose exec AInvestor bash              # внутри контейнера:
./app/ml/run_qwen_local.sh                      # pull модели → скоринг Qwen → news_block_report_qwen.md

# Остановить контейнер
docker compose down
~~~

Bind mount `./app:/srv/project/app` пробрасывает исходный код с хоста в контейнер —
правки в `app/` видны сразу без пересборки. Пересобирать образ нужно только при изменении
`pyproject.toml` / `uv.lock`.

### Локально без Docker

Если uv уже установлен на хосте (Python 3.12+):
~~~bash
uv sync --group eda --group dev
uv run python app/eda/01_fetch_moex_ohlcv.py
uv run python app/eda/02_eda_analysis.py
~~~

### Inference API (рабочий real-CatBoost инференс)

FastAPI-сервис `app/inference/main.py` с двумя прогнозными эндпоинтами:

| Эндпоинт | Что возвращает |
| --- | --- |
| `POST /predict` | Прогноз boosting-моделью: real CatBoost, holdout-модели `baseline_reg_foldholdout_h{1,2,3,5}.cbm` (фичи из `ml_dataset.parquet`, масштабирование holdout-train scaler'ом) |
| `POST /predict_corrected` | То же + LLM-коррекция Qwen: `LLM_PROVIDER=cache` берёт готовую коррекцию из `llm_scores.csv` (мгновенно, без GPU); `=ollama` — live-Qwen через Ollama для пар вне кэша |
| `GET /health` | Healthcheck: статус, кол-во загруженных моделей, готовность LLM |
| `GET /portfolio` | Последние прогнозы по подписанным тикерам |
| `GET /docs` | Swagger UI |

Запуск локально (stub-LLM не нужен — кэш `llm_scores.csv` уже в репо):
~~~bash
cp .env_example .env   # при необходимости поправьте AUTH_TOKEN
uv run uvicorn app.inference.main:app --host 0.0.0.0 --port 8000 --reload
~~~

Проверка:
~~~bash
# health (без авторизации)
curl -s localhost:8000/health

# baseline-прогноз SBER на 5 дней от 2025-11-13 (real CatBoost)
curl -s -X POST localhost:8000/predict \
  -H "Authorization: Bearer dev-token-change-me" \
  -H "Content-Type: application/json" \
  -d '{"ticker":"SBER","as_of_date":"2025-11-13","horizon":5,"use_mvp":false}'

# прогноз + LLM-коррекция из кэша (пара 2025-11-06 скорена в HW4)
curl -s -X POST localhost:8000/predict_corrected \
  -H "Authorization: Bearer dev-token-change-me" \
  -H "Content-Type: application/json" \
  -d '{"ticker":"SBER","as_of_date":"2025-11-06","horizon":1,"use_mvp":true}'
~~~

Поддерживаемые тикеры (15): `SBER GAZP LKOH GMKN YDEX ROSN TATN MGNT MTSS NVTK PLZL CHMF NLMK AFKS VTBR`.
Даты — из покрытия `ml_dataset.parquet` (`2023-01-04 .. 2025-11-13`); горизонт `{1, 2, 3, 5}` торговых дней.

Для live-Qwen через Ollama (пары вне кэша `llm_scores.csv`, нужен GPU):
~~~bash
docker compose up -d ollama        # Ollama на :11434 с GPU-рантаймом
OLLAMA_HOST=http://localhost:11434 LLM_PROVIDER=ollama \
  uv run uvicorn app.inference.main:app --host 0.0.0.0 --port 8000
~~~

### Переменные окружения

Перед запуском создайте `.env` в корне репозитория (см. `.env_example`):

~~~dotenv
# MOEX ISS API не требует ключа, но при наличии повышает rate-limit
MOEX_ISS_TOKEN=

# Таймзона для дат в данных
TZ=Europe/Moscow

# ─── Inference API ───
AUTH_TOKEN=dev-token-change-me            # Bearer-токен для /predict, /predict_corrected
MODEL_DIR=app/data/models                 # holdout .cbm-модели
DATA_DIR=app/data                         # ml_dataset.parquet + processed/llm_scores.csv
LLM_PROVIDER=cache                        # cache | ollama | stub
LLM_MODEL=qwen2.5-7b-instruct-q4
OLLAMA_HOST=http://localhost:11434        # только для LLM_PROVIDER=ollama
LOG_LEVEL=INFO
~~~

## Структура репозитория

~~~
.
├── app/
│   ├── eda/
│   │   ├── 01_fetch_moex_ohlcv.py   # загрузка OHLCV с MOEX ISS API
│   │   ├── 02_eda_analysis.py       # EDA: очистка, adjustment, визуализации, отчёт
│   │   └── 03_fetch_ohlcv_tradingview.py  # fallback: TradingView (цены) + CBR (USD/RUB, ключевая ставка)
│   ├── ml/                          # HW3: ML-пайплайн
│   │   ├── common.py                # конфиг, загрузка, adjustment, фичи, цели, сплиты с purge, метрики, bootstrap
│   │   ├── train_lib.py             # walk-forward эксперимент: CatBoost reg (Huber) + clf (Logloss)
│   │   ├── 01_build_dataset.py      # предобработка (Этап 2.3 диздока), фичи, цели, QC -> data/processed
│   │   ├── 02_train_baseline.py     # бейзлайн: Naive + OHLCV-CatBoost -> reports/baseline_metrics.md
│   │   ├── 03_train_mvp.py          # основная модель (MVP−LLM): расширенные фичи -> reports/mvp_metrics.md
│   │   ├── 04_backtest.py           # A/B-бэктест long-only 2024-08..2025-07 -> reports/ab_backtest.md
│   │   └── 05_feature_importance.py # SHAP top-20 по hold-out-моделям -> reports/feature_importance.md
│   ├── data/
│   │   ├── reference/               # справочники (вручную поддерживаемые)
│   │   │   └── corporate_action_factors.csv  # официальные коэффициенты сплитов/консолидаций
│   │   ├── raw/                     # сырые данные
│   │   │   ├── ohlcv_all.csv        # combined OHLCV (MOEX ISS), 10 582 строки × 15 тикеров
│   │   │   ├── ohlcv_tv_all.csv     # combined OHLCV (TradingView fallback), 11 349 строк × 15 тикеров
│   │   │   ├── macro_tv.csv         # IMOEX, Brent, USD/RUB, ключевая ставка
│   │   │   └── ohlcv_<TICKER>.csv   # по тикерам
│   │   ├── models/                  # артефакты .cbm (baseline/mvp × fold × horizon)
│   │   └── processed/               # обработанные агрегаты и ML-датасеты
│   │       ├── ml_dataset.parquet   # ML-датасет: фичи + цели (11 334 строки)
│   │       ├── preds_baseline.parquet / preds_mvp.parquet  # предсказания test-окон
│   │       ├── metrics_baseline.csv / metrics_mvp.csv      # метрики по фолдам
│   │       ├── backtest_preds_*.parquet / backtest_trades.csv
│   │       ├── returns_long.parquet # long-format с fwd-1d/5d/20d returns (10 559 строк)
│   │       ├── summary_stats.csv    # сводная по тикерам
│   │       ├── up_down_flat.csv     # структура направлений
│   │       ├── corr_returns.csv     # корреляционная матрица
│   │       └── corporate_actions.csv # детектированные КД + официальные коэффициенты
│   └── reports/
│       ├── eda/
│       │   ├── EDA_report.md        # EDA-отчёт с выводами
│       │   └── figures/             # визуализации PNG
│       ├── baseline_metrics.md      # HW3: метрики бейзлайна (walk-forward + hold-out)
│       ├── mvp_metrics.md           # HW3: метрики основной модели + ΔDA-абляция vs baseline
│       ├── ab_backtest.md           # HW3: A/B-бэктест long-only стратегии
│       ├── feature_importance.md    # HW3: SHAP top-20
│       └── backtest/figures/        # графики бэктеста
├── docs/
│   └── ml_system_design_doc.md      # основной дизайн-документ
├── .dockerignore
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── uv.lock
└── README.md                        # этот файл
~~~

## Дизайн-документ
Основной файл — `docs/ml_system_design_doc.md`.

Структура:

- **1. Цели и предпосылки**.
- **2. Методология**.
  - 2.1. Постановка задачи.
  - 2.2. Архитектура решения.
  - 2.3. Этапы решения задачи:
    - Этап 1. Подготовка данных (1.1–1.7: сущности, проблемы EDA, генерация, достаточность, конфиденциальность, результат).
    - Этап 2. Построение прогнозных моделей (2.1–2.8: метрики/loss, валидация, бейзлайн, развитие, интерпретация, риски, результат).
    - Этап 3. Разработка LLM-агента-корректировщика (MVP).
    - Этап 4. Интеграция и финальный прогноз.
    - Этап 5. Подготовка инференса (short/long).
    - Этап 6. Финальный отчёт для бизнеса.
- **3. Подготовка пилота**.
- **4. Внедрение**.

## EDA — ключевые находки

Период: 2023-01-03 … 2025-11-13 (~746 торговых дней). 15 тикеров MOEX (топ IMOEX по ликвидности).

- **Объём**: 10 582 сырых строк; 23 строки с NaN close (переходные дни корпоративных действий); после dropna по close = 10 559; дубликатов 0.
- **Корпоративные действия** (3 события): GMKN 2024-04-08 (сплит 1:100), PLZL 2025-03-27 (сплит 1:10), VTBR 2024-07-15 (консолидация 5000:1). MOEX ISS не делает price-adjustment — реализован `forward-adjust` по официальным коэффициентам эмитентов (справочник `app/data/reference/corporate_action_factors.csv`), скачок |ret| > 50% используется только как сигнал детекции; см. `app/eda/02_eda_analysis.py` секция 3. Доходность в день события сохраняет реальное рыночное движение (GMKN +1.6%, PLZL −1.8%, VTBR −6.7%), а не обнуляется поправкой `close_after / close_before`.
- **YDEX**: только 348 строк с 2024-07-08 (после редомициляции Yandex NV → YDEX).
- **Cross-ticker корреляция**: средняя 0.538, максимум SBER↔YDEX = 0.795 — типично для MOEX; ограничивает ценность purely price-based фичей.
- **Распределение доходностей**: mean +0.028%/день, std 1.94%/день (annualized vol 30.7%), kurtosis 6.44 (тяжёлые хвосты).
- **Направления** (fwd-1d, порог flat ±0.5%): up 34.5% / flat 29.7% / down 35.8% — class imbalance.
- **Оборот**: ~50 млрд ₽/день по 15 тикерам; ликвидность достаточна для paper trading с депозитом 300 000 ₽.

## HW3 — обучение и валидация моделей (ключевые результаты)

Данные: 15 тикеров MOEX, 2023-01-04..2025-11-13, 11 334 строки. Источник — TradingView fallback
(MOEX ISS недоступен из datacenter-инфраструктуры; якоря сверены с EDA) + CBR (USD/RUB, ключевая ставка).
Предобработка и валидация — по диздоку (Этап 2.3: adjustment/scaling/winsorization/clip; Этап 2.2:
walk-forward 3 фолда + hold-out 2025-08..2025-11, purge по горизонту метки h_max=5).

- **Бейзлайн (Naive + OHLCV-CatBoost)**: DA = 54.4% (CV pooled) / 54.6% (hold-out) — в ожидаемом
  диапазоне диздока 52–58%, выше majority-class naive (51.4%); RMSE h=1 = 1.9% (цель ≤ 2.5% на
  коротком горизонте). Отчёт: [app/reports/baseline_metrics.md](app/reports/baseline_metrics.md).
- **Основная модель (MVP−LLM: +16 макро/рыночных фичей)**: ΔDA(CV) = −3.1 п.п. (p = 0.178),
  ΔDA(hold-out) = +0.3 п.п. (p = 0.944) — значимого прироста направления нет; Hit Rate top-5 чуть
  выше (+2.4/+2.7 п.п.). Вывод go/no-go (Этап 2.7): остаёмся на бейзлайне, ценность — в новостном
  блоке (news embeddings + LLM-коррекция, Этапы 2.4/3). Отчёт: [app/reports/mvp_metrics.md](app/reports/mvp_metrics.md).
- **A/B-бэктест long-only (2024-08..2025-07)**: B (+7.1%, Sharpe 0.38) vs A (−4.6%, −0.04) vs
  buy-and-hold IMOEX (−6.9%) — разница B−A статистически незначима (p = 0.478).
  Отчёт: [app/reports/ab_backtest.md](app/reports/ab_backtest.md).
- **SHAP**: бейзлайн — лаги/MACD/календарь; MVP — имоекс/brent/key rate выходят в топ.
  Отчёт: [app/reports/feature_importance.md](app/reports/feature_importance.md).

Запуск: `uv sync --group ml` затем скрипты `app/ml/01..05` (см. блок «Запуск проекта» выше).

## Литература и источники
- MOEX ISS API: https://iss.moex.com/iss/
- CBR API: https://www.cbr.ru/daily_json
- e-disclosure.ru: https://e-disclosure.ru/
- TradingView (fallback-фид цен): https://www.tradingview.com/
