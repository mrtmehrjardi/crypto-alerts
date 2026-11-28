import json
import os
import time
import traceback
from datetime import datetime, timezone

import ccxt
import pandas as pd
import requests

EXCHANGE = os.getenv("EXCHANGE", "kraken")
SYMBOLS = [s.strip() for s in os.getenv("SYMBOLS", "BTC/USD,ETH/USD,SOL/USD,XRP/USD").split(",")]
LOOP_SECONDS = int(os.getenv("LOOP_SECONDS", "300"))
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
STATE_FILE = os.getenv("STATE_FILE", "positions.json")

TREND_TF = "4h"
ENTRY_TF = "1h"
MIN_RISK_PCT = 0.4
MAX_RISK_PCT = 6.0
TP1_R = 1.5
TP2_R = 3.0
COOLDOWN_HOURS = 12


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def notify(text):
    print(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M}] {text}\n", flush=True)
    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=15,
        )
    except Exception as e:
        print("Telegram error:", e)


def fetch(ex, symbol, tf, limit=300):
    raw = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
    return pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"positions": {}, "last_signal": {}}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def fmt(x):
    return f"{x:,.2f}" if x >= 1 else f"{x:.6f}"


def trend_is_up(df4):
    c = df4["close"]
    e50, e200 = ema(c, 50), ema(c, 200)
    i = -2
    return bool(c.iloc[i] > e50.iloc[i] > e200.iloc[i])


def find_entry(df1):
    c = df1["close"]
    e20, e50 = ema(c, 20), ema(c, 50)
    r = rsi(c)
    a = atr(df1)
    vol_avg = df1["volume"].rolling(20).mean()

    i = -2
    prev = i - 1
    touched = (
        df1["low"].iloc[i] <= max(e20.iloc[i], e50.iloc[i]) + 0.25 * a.iloc[i]
        or df1["low"].iloc[prev] <= max(e20.iloc[prev], e50.iloc[prev]) + 0.25 * a.iloc[prev]
    )
    reclaimed = c.iloc[i] > e20.iloc[i] and c.iloc[i] > df1["open"].iloc[i]
    rsi_ok = 45 <= r.iloc[i] <= 65 and r.iloc[i] > r.iloc[prev]
    vol_ok = df1["volume"].iloc[i] >= vol_avg.iloc[i]

    if not (touched and reclaimed and rsi_ok and vol_ok):
        return None

    entry = float(c.iloc[i])
    swing_low = float(df1["low"].iloc[i - 4: i + 1].min())
    sl = swing_low - 0.5 * float(a.iloc[i])
    risk = entry - sl
    risk_pct = risk / entry * 100
    if risk <= 0 or not (MIN_RISK_PCT <= risk_pct <= MAX_RISK_PCT):
        return None
    return {
        "entry": entry,
        "sl": sl,
        "tp1": entry + TP1_R * risk,
        "tp2": entry + TP2_R * risk,
        "risk_pct": risk_pct,
        "rsi": float(r.iloc[i]),
    }


def scan_symbol(ex, symbol, state):
    pos = state["positions"].get(symbol)
    df4 = fetch(ex, symbol, TREND_TF)
    price = float(ex.fetch_ticker(symbol)["last"])

    if pos:
        if price <= pos["sl"]:
            result = "stop at entry (breakeven)" if pos["tp1_hit"] else "stop loss"
            notify(f"🔴 EXIT {symbol}\nPrice {fmt(price)} hit {result} ({fmt(pos['sl'])}).\nEntry was {fmt(pos['entry'])}.")
            del state["positions"][symbol]
        elif price >= pos["tp2"]:
            notify(f"🟢 EXIT {symbol}\nTP2 reached: {fmt(price)} (target {fmt(pos['tp2'])}).\nConsider closing the rest.")
            del state["positions"][symbol]
        elif price >= pos["tp1"] and not pos["tp1_hit"]:
            pos["tp1_hit"] = True
            pos["sl"] = pos["entry"]
            notify(f"🟡 TP1 {symbol}\nPrice {fmt(price)} reached TP1 ({fmt(pos['tp1'])}).\nConsider taking partial profit and moving stop to entry {fmt(pos['entry'])}.")
        elif not trend_is_up(df4):
            notify(f"🟠 TREND BROKEN {symbol}\n4h trend no longer bullish while position is open.\nPrice {fmt(price)}. Consider exiting.")
            del state["positions"][symbol]
        return

    last = state["last_signal"].get(symbol, 0)
    if time.time() - last < COOLDOWN_HOURS * 3600:
        return
    if not trend_is_up(df4):
        return
    df1 = fetch(ex, symbol, ENTRY_TF)
    sig = find_entry(df1)
    if not sig:
        return

    state["positions"][symbol] = {**sig, "tp1_hit": False, "opened": time.time()}
    state["last_signal"][symbol] = time.time()
    notify(
        f"🟢 LONG SETUP {symbol}\n"
        f"Entry ~ {fmt(sig['entry'])}\n"
        f"Stop  : {fmt(sig['sl'])}  (risk {sig['risk_pct']:.2f}%)\n"
        f"TP1   : {fmt(sig['tp1'])}  ({TP1_R}R)\n"
        f"TP2   : {fmt(sig['tp2'])}  ({TP2_R}R)\n"
        f"RSI(1h): {sig['rsi']:.0f}\n"
        f"Risk max 1-2% of capital. Alert only, not financial advice."
    )


def main():
    ex = getattr(ccxt, EXCHANGE)({"enableRateLimit": True})
    state = load_state()
    once = os.getenv("RUN_ONCE") == "1"
    if not once:
        notify(f"✅ Agent started on {EXCHANGE} | {', '.join(SYMBOLS)} | every {LOOP_SECONDS}s")
    while True:
        for sym in SYMBOLS:
            try:
                scan_symbol(ex, sym, state)
            except Exception:
                print(f"Error on {sym}:\n{traceback.format_exc()}", flush=True)
        save_state(state)
        if once:
            break
        time.sleep(LOOP_SECONDS)


if __name__ == "__main__":
    main()
