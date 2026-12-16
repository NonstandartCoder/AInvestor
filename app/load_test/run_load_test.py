"""
Нагрузочное тестирование AInvestor Inference API.

Самодостаточный скрипт (без зависимости от locust): asyncio + httpx.
Прогоняет несколько уровней конкурентности (1, 5, 10, 20, 50) и для каждого
измеряет latency percentiles (P50/P95/P99), throughput (RPS), error rate.

Запуск:
    # 1. Поднять сервис в одном терминале:
    AUTH_TOKEN=dev-token-change-me LLM_PROVIDER=stub \
        uvicorn app.inference.main:app --port 8011

    # 2. В другом терминале:
    python app/load_test/run_load_test.py \\
        --base-url http://127.0.0.1:8011 \\
        --token dev-token-change-me \\
        --concurrency 1 5 10 20 50 \\
        --requests-per-level 200 \\
        --output load_test/results

Результаты:
    load_test/results/load_test_results.csv  — таблица по уровням
    load_test/results/latency_vs_concurrency.png — график
    load_test/results/latency_distribution.png — гистограммы
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Конфигурация запросов — имитирует реальный single-user паттерн
# ---------------------------------------------------------------------------

TICKERS = [
    "SBER",
    "GAZP",
    "LKOH",
    "GMKN",
    "YDEX",
    "ROSN",
    "TATN",
    "NVTK",
    "PLZL",
    "MGNT",
    "MTSS",
    "SBER",
    "GAZP",
    "SBER",
    "LKOH",
]
HORIZONS = [1, 2, 3, 5]
# Распределение: 60% /predict (baseline), 30% /predict (MVP+LLM), 10% /portfolio
# + единичный /health каждый цикл


@dataclass
class RequestResult:
    endpoint: str
    status: int
    latency_ms: float
    error: str | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class LevelSummary:
    concurrency: int
    n_requests: int
    n_success: int
    n_errors: int
    duration_s: float
    rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    error_rate_pct: float


def build_request_payload(idx: int) -> dict[str, Any]:
    """Сгенерировать payload для /predict, чередуя baseline/MVP."""
    ticker = TICKERS[idx % len(TICKERS)]
    horizon = HORIZONS[idx % len(HORIZONS)]
    use_mvp = (idx % 3) != 0  # 2/3 запросов MVP, 1/3 baseline
    return {
        "ticker": ticker,
        "horizon": horizon,
        "as_of_date": "2025-11-13",
        "use_mvp": use_mvp,
        "include_llm": use_mvp,
    }


async def make_request(
    client: httpx.AsyncClient,
    base_url: str,
    token: str,
    idx: int,
) -> RequestResult:
    """Выполнить один запрос к API."""
    # Распределение эндпоинтов: 60% /predict baseline, 30% /predict MVP, 10% /portfolio
    r = idx % 10
    t0 = time.perf_counter()

    try:
        if r < 6:
            # /predict baseline
            payload = build_request_payload(idx)
            payload["use_mvp"] = False
            payload["include_llm"] = False
            resp = await client.post(
                f"{base_url}/predict",
                json=payload,
                headers={"Authorization": f"Bearer {token}"},
                timeout=30.0,
            )
            endpoint = "predict_baseline"
        elif r < 9:
            # /predict MVP с LLM
            payload = build_request_payload(idx)
            payload["use_mvp"] = True
            payload["include_llm"] = True
            resp = await client.post(
                f"{base_url}/predict",
                json=payload,
                headers={"Authorization": f"Bearer {token}"},
                timeout=30.0,
            )
            endpoint = "predict_mvp"
        else:
            # /portfolio
            resp = await client.get(
                f"{base_url}/portfolio",
                headers={"Authorization": f"Bearer {token}"},
                timeout=30.0,
            )
            endpoint = "portfolio"

        latency_ms = (time.perf_counter() - t0) * 1000
        return RequestResult(
            endpoint=endpoint,
            status=resp.status_code,
            latency_ms=latency_ms,
            error=None if resp.status_code < 400 else f"HTTP {resp.status_code}",
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        return RequestResult(
            endpoint="error",
            status=0,
            latency_ms=latency_ms,
            error=str(exc),
        )


async def run_level(
    base_url: str,
    token: str,
    concurrency: int,
    n_requests: int,
) -> tuple[LevelSummary, list[RequestResult]]:
    """Прогнать один уровень конкурентности."""
    results: list[RequestResult] = []
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient() as client:

        async def worker(idx: int) -> RequestResult:
            async with sem:
                return await make_request(client, base_url, token, idx)

        t0 = time.perf_counter()
        tasks = [worker(i) for i in range(n_requests)]
        results = await asyncio.gather(*tasks)
        duration_s = time.perf_counter() - t0

    latencies = sorted(r.latency_ms for r in results if r.error is None)
    n_success = sum(1 for r in results if r.error is None)
    n_errors = len(results) - n_success

    if not latencies:
        # Все запросы упали
        return LevelSummary(
            concurrency=concurrency,
            n_requests=n_requests,
            n_success=n_success,
            n_errors=n_errors,
            duration_s=duration_s,
            rps=n_requests / duration_s if duration_s > 0 else 0,
            p50_ms=0,
            p95_ms=0,
            p99_ms=0,
            mean_ms=0,
            min_ms=0,
            max_ms=0,
            error_rate_pct=100.0,
        ), results

    def percentile(sorted_list: list[float], p: float) -> float:
        if not sorted_list:
            return 0.0
        k = (len(sorted_list) - 1) * p / 100
        f = int(k)
        c = min(f + 1, len(sorted_list) - 1)
        if f == c:
            return sorted_list[f]
        return sorted_list[f] + (sorted_list[c] - sorted_list[f]) * (k - f)

    return LevelSummary(
        concurrency=concurrency,
        n_requests=n_requests,
        n_success=n_success,
        n_errors=n_errors,
        duration_s=duration_s,
        rps=n_requests / duration_s if duration_s > 0 else 0,
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        p99_ms=percentile(latencies, 99),
        mean_ms=statistics.mean(latencies),
        min_ms=min(latencies),
        max_ms=max(latencies),
        error_rate_pct=100.0 * n_errors / len(results),
    ), results


def save_csv(summaries: list[LevelSummary], out_path: Path) -> None:
    """Сохранить сводку по уровням в CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "concurrency",
                "n_requests",
                "n_success",
                "n_errors",
                "duration_s",
                "rps",
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "mean_ms",
                "min_ms",
                "max_ms",
                "error_rate_pct",
            ],
        )
        w.writeheader()
        for s in summaries:
            w.writerow(
                {
                    "concurrency": s.concurrency,
                    "n_requests": s.n_requests,
                    "n_success": s.n_success,
                    "n_errors": s.n_errors,
                    "duration_s": round(s.duration_s, 3),
                    "rps": round(s.rps, 1),
                    "p50_ms": round(s.p50_ms, 2),
                    "p95_ms": round(s.p95_ms, 2),
                    "p99_ms": round(s.p99_ms, 2),
                    "mean_ms": round(s.mean_ms, 2),
                    "min_ms": round(s.min_ms, 2),
                    "max_ms": round(s.max_ms, 2),
                    "error_rate_pct": round(s.error_rate_pct, 2),
                }
            )


def save_plot(summaries: list[LevelSummary], out_dir: Path) -> None:
    """Нарисовать график latency-vs-concurrency + throughput."""
    import matplotlib.font_manager as fm

    fm.fontManager.addfont("/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf")
    fm.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans SC"]
    plt.rcParams["axes.unicode_minus"] = False

    out_dir.mkdir(parents=True, exist_ok=True)

    # График 1: latency percentiles vs concurrency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    conc = [s.concurrency for s in summaries]
    p50 = [s.p50_ms for s in summaries]
    p95 = [s.p95_ms for s in summaries]
    p99 = [s.p99_ms for s in summaries]
    rps = [s.rps for s in summaries]
    err = [s.error_rate_pct for s in summaries]

    ax1.plot(conc, p50, "o-", label="P50", color="#2E86AB", linewidth=2, markersize=8)
    ax1.plot(conc, p95, "s-", label="P95", color="#A23B72", linewidth=2, markersize=8)
    ax1.plot(conc, p99, "^-", label="P99", color="#F18F01", linewidth=2, markersize=8)
    ax1.set_xlabel("Конкурентность (параллельных запросов)")
    ax1.set_ylabel("Latency, мс")
    ax1.set_title("Latency vs Конкурентность\nAInvestor /predict (stub-режим, без GPU)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)
    # SLA-линия P95 ≤ 300 с (long-режим budget 5 мин = 300 000 мс; для load-test берём 200 мс)
    ax1.axhline(y=200, color="red", linestyle="--", alpha=0.5, label="SLA P95 = 200 мс")
    ax1.legend(loc="upper left")

    # График 2: throughput (RPS) + error rate
    ax2_twin = ax2.twinx()
    bars = ax2.bar(conc, rps, color="#3DDBB5", alpha=0.7, label="Throughput, RPS")
    ax2_twin.plot(conc, err, "r*-", label="Error rate, %", linewidth=2, markersize=10)
    ax2.set_xlabel("Конкурентность")
    ax2.set_ylabel("Throughput, RPS", color="#3DDBB5")
    ax2_twin.set_ylabel("Error rate, %", color="red")
    ax2.set_title("Throughput и Error Rate vs Конкурентность")
    ax2.grid(True, alpha=0.3)
    # Подписать значения RPS над барами
    for bar, v in zip(bars, rps, strict=False):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plot_path = out_dir / "latency_vs_concurrency.png"
    fig.savefig(plot_path, dpi=110)
    plt.close(fig)
    print(f"Saved plot: {plot_path}")


async def main() -> int:
    parser = argparse.ArgumentParser(description="AInvestor load test")
    parser.add_argument("--base-url", default="http://127.0.0.1:8011")
    parser.add_argument("--token", default="dev-token-change-me")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 5, 10, 20, 50])
    parser.add_argument("--requests-per-level", type=int, default=200)
    parser.add_argument("--output", default="load_test/results")
    parser.add_argument(
        "--warmup", action="store_true", help="Warmup 20 requests before measurement"
    )
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Load test against {args.base_url}")
    print(f"Concurrency levels: {args.concurrency}")
    print(f"Requests per level: {args.requests_per_level}")
    print(f"Output dir: {out_dir.resolve()}\n")

    # Sanity check: health
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(f"{args.base_url}/health", timeout=5.0)
            health = resp.json()
            print(
                f"Health: status={health['status']}, models={health['models_loaded']}, "
                f"llm={health['llm_provider']}/{health['llm_ready']}"
            )
        except Exception as exc:
            print(f"ERROR: cannot reach {args.base_url}/health: {exc}")
            return 1

    # Warmup (если нужен — прогрев JIT/кэшей)
    if args.warmup:
        print("\nWarmup: 20 requests...")
        async with httpx.AsyncClient() as client:
            await asyncio.gather(
                *[make_request(client, args.base_url, args.token, i) for i in range(20)]
            )
        print("Warmup done.\n")

    # Прогон по уровням
    summaries: list[LevelSummary] = []
    all_results: list[RequestResult] = []

    for conc in args.concurrency:
        print(f"--- Concurrency = {conc} ---")
        summary, results = await run_level(
            base_url=args.base_url,
            token=args.token,
            concurrency=conc,
            n_requests=args.requests_per_level,
        )
        summaries.append(summary)
        all_results.extend(results)

        print(f"  Requests: {summary.n_requests} ({summary.n_success} ok, {summary.n_errors} err)")
        print(f"  Duration: {summary.duration_s:.2f} s")
        print(f"  Throughput: {summary.rps:.1f} RPS")
        print(
            f"  Latency P50/P95/P99: "
            f"{summary.p50_ms:.1f} / {summary.p95_ms:.1f} / {summary.p99_ms:.1f} ms"
        )
        print(
            f"  Mean: {summary.mean_ms:.1f} ms, min={summary.min_ms:.1f}, max={summary.max_ms:.1f}"
        )
        print(f"  Error rate: {summary.error_rate_pct:.2f}%\n")

    # Сохранить результаты
    csv_path = out_dir / "load_test_results.csv"
    save_csv(summaries, csv_path)
    print(f"Saved CSV: {csv_path}")

    # Сохранить raw результаты (для последующего анализа)
    raw_path = out_dir / "raw_results.jsonl"
    with raw_path.open("w") as f:
        for r in all_results:
            f.write(
                json.dumps(
                    {
                        "endpoint": r.endpoint,
                        "status": r.status,
                        "latency_ms": r.latency_ms,
                        "error": r.error,
                        "timestamp": r.timestamp,
                    }
                )
                + "\n"
            )
    print(f"Saved raw: {raw_path}")

    # График
    try:
        save_plot(summaries, out_dir)
    except Exception as exc:
        print(f"WARN: plot failed: {exc}")

    # Сводный вывод
    print("\n=== LOAD TEST SUMMARY ===")
    print(f"{'Conc':>5} {'RPS':>8} {'P50':>8} {'P95':>8} {'P99':>8} {'Err%':>6}")
    for s in summaries:
        print(
            f"{s.concurrency:>5} {s.rps:>8.1f} "
            f"{s.p50_ms:>7.1f}m {s.p95_ms:>7.1f}m {s.p99_ms:>7.1f}m "
            f"{s.error_rate_pct:>5.1f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
