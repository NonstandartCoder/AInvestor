#!/usr/bin/env bash
# Локальный прогон LLM-варианта C на Qwen (RTX 5070 12GB) — A/B сравнение с GLM-прогоном
# (диздок Этап 3: выбор LLM). Результаты пишутся с суффиксом _qwen и НЕ трогают
# основной прогон (llm_scores.csv остаётся GLM).
#
# Сервер Ollama: по умолчанию http://localhost:11434. Если Ollama стоит на ХОСТЕ,
# а скрипт запускается в контейнере (docker-desktop), укажи адрес хоста:
#   OLLAMA_URL=http://host.docker.internal:11434 ./app/ml/run_qwen_local.sh
#
# Требования:
#   - Ollama: на хосте (лучший путь для GPU), отдельным контейнером с --gpus all
#     или CLI в этом окружении — сервер определяется автоматически;
#   - uv; ~6 GB VRAM свободно;
#   - данные и preds варианта B: app/data/processed/preds_news_b.parquet
#     (последовательность их получения — README, раздел «HW3, новостной блок»).
#
# Запуск: ./app/ml/run_qwen_local.sh
#         (или MODEL=qwen2.5:14b-instruct-q4_K_M ./app/ml/run_qwen_local.sh)
set -euo pipefail
MODEL="${MODEL:-qwen2.5:7b-instruct-q4_K_M}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
export OLLAMA_URL  # 08_llm_agent.py читает этот адрес для /api/chat

api() { curl -s --max-time 5 "$OLLAMA_URL/api/version" || true; }
pull_log=/tmp/qwen_pull.log

echo "[qwen-local] модель: $MODEL, сервер: $OLLAMA_URL"
if [ -z "$(api)" ]; then
  if command -v ollama >/dev/null 2>&1; then
    echo "[qwen-local] сервер не отвечает — запускаю ollama serve"
    ollama serve > /tmp/ollama-serve.log 2>&1 &
    for _ in $(seq 1 15); do [ -n "$(api)" ] && break; sleep 1; done
  fi
fi
if [ -z "$(api)" ]; then
  cat <<EOF
[qwen-local] ОШИБКА: сервер Ollama не найден на $OLLAMA_URL и CLI \`ollama\` не установлен.

Варианты (для GPU 5070 — первый):
  1) Установить Ollama на хосте: https://ollama.com/download (Windows: OllamaSetup.exe),
     затем из контейнера указать адрес хоста:
       OLLAMA_URL=http://host.docker.internal:11434 ./app/ml/run_qwen_local.sh
  2) Запустить Ollama отдельным контейнером с GPU:
       docker run -d --gpus all -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
     затем так же: OLLAMA_URL=http://host.docker.internal:11434 ./app/ml/run_qwen_local.sh
  3) Установить CLI в текущем окружении (если контейнер имеет прямой доступ к GPU):
       curl -fsSL https://ollama.com/install.sh | sh
EOF
  exit 1
fi
echo "[qwen-local] сервер OK: $(api)"

echo "[qwen-local] загрузка модели через API (лог: $pull_log, ~4.7 GB, 5–15 мин;"
echo "             прогресс можно смотреть: tail -f $pull_log)"
curl -N -s -X POST "$OLLAMA_URL/api/pull" -H 'Content-Type: application/json' \
  -d "{\"model\": \"$MODEL\"}" > "$pull_log"
grep -q '"status":"success"' "$pull_log" || { echo "[qwen-local] ошибка пулла:"; tail -3 "$pull_log"; exit 1; }
echo "[qwen-local] модель загружена"

echo "[qwen-local] шаг 1/2: скоринг тикер-дней (~327 батчей × 8; на 5070 ~2-4 ч, resume-safe)"
uv run python app/ml/08_llm_agent.py --ollama "$MODEL" --tag qwen

echo "[qwen-local] шаг 2/2: сравнение A/B/C с этой LLM + согласованность с GLM"
uv run python app/ml/09_compare_abc.py --llm-tag qwen

echo "[qwen-local] готово: app/reports/news_block_report_qwen.md"
echo "             (раздел 7 внутри — GLM vs Qwen: согласованность Δ и метрики C)"
