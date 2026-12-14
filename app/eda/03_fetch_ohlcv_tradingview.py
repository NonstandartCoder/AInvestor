import datetime as dt
import json
import random
import re
import string
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from websocket import create_connection

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# Топ-15 тикеров MOEX по ликвидности — тот же universe, что в 01_fetch_moex_ohlcv.py
TICKERS = [
    ("SBER", "Сбербанк"),
    ("GAZP", "Газпром"),
    ("LKOH", "Лукойл"),
    ("GMKN", "Норникель"),
    ("YDEX", "Яндекс"),
    ("ROSN", "Роснефть"),
    ("TATN", "Татнефть"),
    ("MGNT", "Магнит"),
    ("MTSS", "МТС"),
    ("NVTK", "Новатэк"),
    ("PLZL", "Полюс"),
    ("CHMF", "Северсталь"),
    ("NLMK", "НЛМК"),
    ("AFKS", "Система"),
    ("VTBR", "ВТБ"),
]

MACRO_SYMBOLS = [
    ("IMOEX", "MOEX", "imoex_close"),
    ("BZ1!", "NYMEX", "brent_close"),
]

# Окно исследования зафиксировано дизайн-доком: 2023-01-03..2025-11-13.
DATE_TILL = "2025-11-13"
# Баров с запасом: ~1030 торговых дней от последнего бара до 2023-01-03.
N_BARS = 1250
PER_SYMBOL_TIMEOUT = 60
RETRIES = 3


def gen_session(prefix: str) -> str:
    return prefix + "_" + "".join(random.choice(string.ascii_lowercase) for _ in range(12))


def prepend(st: str) -> str:
    return f"~m~{len(st)}~m~{st}"


def send(ws, func: str, params: list) -> None:
    ws.send(prepend(json.dumps({"m": func, "p": params}, separators=(",", ":"))))


def get_daily_bars(symbol: str, exchange: str, n_bars: int = N_BARS) -> list[dict] | None:
    """Минимальный анонимный клиент TradingView WebSocket (история дневных баров)."""
    for attempt in range(1, RETRIES + 1):
        bars: list[dict] | None = None
        deadline = time.time() + PER_SYMBOL_TIMEOUT
        try:
            ws = create_connection(
                "wss://data.tradingview.com/socket.io/websocket",
                timeout=20,
                header={"Origin": "https://data.tradingview.com"},
            )
            cs = gen_session("cs")
            send(ws, "set_auth_token", ["unauthorized_user_token"])
            send(ws, "chart_create_session", [cs, ""])
            send(
                ws,
                "resolve_symbol",
                [cs, "sds_sym_1", f'={{"symbol":"{exchange}:{symbol}","adjustment":"splits"}}'],
            )
            send(ws, "create_series", [cs, "sds_1", "sds_1", "sds_sym_1", "1D", n_bars, ""])
            done = False
            while time.time() < deadline:
                try:
                    raw = ws.recv()
                except Exception:
                    break
                # Сервер присылает heartbeat ~h~N — protocol требует echo того же фрейма.
                if raw.startswith("~m~") and "~h~" in raw:
                    ws.send(raw)
                    continue
                if any(err in raw for err in ("tv-error", "critical_error", "protocol_error")):
                    break
                if '"v":[' in raw:
                    if bars is None:
                        bars = []
                    for seg in re.findall(r'"v":\[([^\[\]]+)\]', raw):
                        parts = seg.split(",")
                        # 5 элементов = OHLC без объёма (индексы); 6 = OHLCV
                        if len(parts) >= 5:
                            ts = float(parts[0])
                            bars.append(
                                {
                                    "date": dt.datetime.fromtimestamp(ts, dt.UTC).date(),
                                    "open": float(parts[1]),
                                    "high": float(parts[2]),
                                    "low": float(parts[3]),
                                    "close": float(parts[4]),
                                    "volume": float(parts[5]) if len(parts) > 5 else np.nan,
                                }
                            )
                if "series_completed" in raw:
                    done = True
                    break
            ws.close()
            if done and bars:
                return bars
        except Exception:
            pass
        print(f"  [retry {attempt}/{RETRIES}] {exchange}:{symbol}", flush=True)
        time.sleep(2)
    return None


def fetch_cbr_usd() -> pd.DataFrame | None:
    """USD/RUB (R01235) с CBR API — canonical источник по дизайн-доку (Этап 1)."""
    url = (
        "https://www.cbr.ru/scripts/XML_dynamic.asp"
        "?date_req1=01/01/2023&date_req2=13/11/2025&VAL_NM_RQ=R01235"
    )
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        records = re.findall(
            r'<Record Date="(\d{2}\.\d{2}\.\d{4})"[^>]*>.*?<Value>([\d,]+)</Value>',
            r.text,
            flags=re.S,
        )
        if not records:
            return None
        df = pd.DataFrame(records, columns=["d", "usdrub_close"])
        df["date"] = pd.to_datetime(df["d"], format="%d.%m.%Y")
        df["usdrub_close"] = df["usdrub_close"].str.replace(",", ".").astype(float)
        return df[["date", "usdrub_close"]]
    except Exception as e:
        print(f"  [WARN] CBR USD: {e}")
        return None


def fetch_cbr_key_rate() -> pd.DataFrame | None:
    """Ключевая ставка ЦБ РФ с hd_base.cbr.ru (таблица истории ставки)."""
    url = (
        "https://www.cbr.ru/hd_base/KeyRate/"
        "?UniDbQuery.Posted=True&UniDbQuery.From=01.01.2023&UniDbQuery.To=13.11.2025"
    )
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        records = re.findall(
            r"<td[^>]*>\s*(\d{2}\.\d{2}\.\d{4})\s*</td>\s*<td[^>]*>\s*([\d,]+)\s*</td>",
            r.text,
        )
        if not records:
            return None
        df = pd.DataFrame(records, columns=["d", "key_rate"])
        df["date"] = pd.to_datetime(df["d"], format="%d.%m.%Y")
        df["key_rate"] = df["key_rate"].str.replace(",", ".").astype(float)
        df = df.groupby("date", as_index=False)["key_rate"].max().sort_values("date")
        return df
    except Exception as e:
        print(f"  [WARN] CBR key rate: {e}")
        return None


def fetch_all() -> None:
    frames = []
    for secid, name in TICKERS:
        print(f"[fetch] {secid} ({name}) ...", flush=True)
        bars = get_daily_bars(secid, "MOEX")
        if not bars:
            print(f"  EMPTY — {secid} недоступен", flush=True)
            continue
        df = pd.DataFrame(bars)
        if secid == "YDEX":
            # TradingView склеивает историю YDEX со старым YNDX; на MOEX тикер
            # торгуется с редомициляции 2024-07-08 (Этап 1.2 п.2) — обрезаем.
            df = df[df["date"] >= dt.date(2024, 7, 8)]
        df = df[(df["date"] >= dt.date(2023, 1, 1)) & (df["date"] <= dt.date(2025, 11, 13))]
        df = df.sort_values("date").reset_index(drop=True)
        df.insert(0, "SHORTNAME", name)
        df.insert(0, "SECID", secid)
        df = df.rename(columns={"date": "TRADEDATE"})
        df.to_csv(RAW / f"ohlcv_tv_{secid}.csv", index=False)
        print(f"  {len(df)} строк, {df['TRADEDATE'].min()}..{df['TRADEDATE'].max()}", flush=True)
        frames.append(
            df[["TRADEDATE", "SECID", "SHORTNAME", "open", "high", "low", "close", "volume"]]
        )
        time.sleep(0.5)

    if not frames:
        raise SystemExit("Не удалось скачать ни одного тикера с TradingView.")
    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.rename(
        columns={"open": "OPEN", "high": "HIGH", "low": "LOW", "close": "CLOSE", "volume": "VOLUME"}
    )
    all_df.to_csv(RAW / "ohlcv_tv_all.csv", index=False)
    print(
        f"\nCombined: {len(all_df)} строк, {all_df['SECID'].nunique()} тикеров -> ohlcv_tv_all.csv"
    )

    # Макро-фичи: IMOEX (индекс, без объёма) и Brent (NYMEX:BZ1!) с TradingView,
    # USD/RUB и ключевая ставка — CBR API (canonical)
    macro_frames = []
    for sym, ex, col in MACRO_SYMBOLS:
        print(f"[macro] {ex}:{sym} ...", flush=True)
        bars = get_daily_bars(sym, ex)
        if not bars:
            print("  EMPTY — пропускаю", flush=True)
            continue
        df = pd.DataFrame(bars)[["date", "close"]].rename(columns={"close": col})
        df = df[(df["date"] >= dt.date(2023, 1, 1)) & (df["date"] <= dt.date(2025, 11, 13))]
        macro_frames.append(df)
        print(f"  {len(df)} строк, {df['date'].min()}..{df['date'].max()}", flush=True)
        time.sleep(0.5)

    usd = fetch_cbr_usd()
    if usd is not None:
        print(f"[macro] CBR USD/RUB: {len(usd)} строк", flush=True)
        macro_frames.append(usd)
    kr = fetch_cbr_key_rate()
    if kr is not None:
        print(f"[macro] CBR key rate: {len(kr)} строк", flush=True)
        macro_frames.append(kr)

    if macro_frames:
        macro = macro_frames[0]
        macro["date"] = pd.to_datetime(macro["date"])
        for m in macro_frames[1:]:
            m["date"] = pd.to_datetime(m["date"])
            macro = macro.merge(m, on="date", how="outer")
        macro = macro.sort_values("date").reset_index(drop=True)
        macro.to_csv(RAW / "macro_tv.csv", index=False)
        print(f"Macro: {macro.shape} -> macro_tv.csv", flush=True)


if __name__ == "__main__":
    fetch_all()
