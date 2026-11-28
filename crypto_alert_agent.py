import json
import math
import os
import time
import traceback
from datetime import datetime, timezone

import ccxt
import pandas as pd
import requests

EXCHANGE = os.getenv("EXCHANGE", "kucoinfutures")
SYMBOLS = [s.strip() for s in os.getenv("SYMBOLS", "BTC/USDT:USDT,ETH/USDT:USDT").split(",") if s.strip()]
LOOP_SECONDS = int(os.getenv("LOOP_SECONDS", "300"))
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
STATE_FILE = os.getenv("STATE_FILE", "positions.json")

# Futures settings (all optional)
ACCOUNT_USDT = float(os.getenv("ACCOUNT_USDT") or 0)   # your futures account size; 0 = skip sizing
RISK_PCT = float(os.getenv("RISK_PCT") or 1)           # % of account risked per trade
MAX_LEVERAGE = float(os.getenv("MAX_LEVERAGE") or 3)   # leverage cap
ALLOW_LONG = (os.getenv("ALLOW_LONG") or "1") == "1"
ALLOW_SHORT = (os.getenv("ALLOW_SHORT") or "1") == "1"

TREND_TF = "4h"
ENTRY_TF = "1h"
MIN_RISK_PCT = 0.4
MAX_RISK_PCT = 6.0
TP1_R = 1.5
TP2_R = 3.0
COOLDOWN_HOURS = 12


# ---------- indicators ----------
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


# ---------- helpers ----------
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


def short_name(symbol):
    return symbol.split(":")[0]


# ---------- logic ----------
def trend_side(df4):
    """Return 'long', 'short' or None from the last closed 4h candle."""
    c = df4["close"]
    e50, e200 = ema(c, 50), ema(c, 200)
    i = -2
    if c.iloc[i] > e50.iloc[i] > e200.iloc[i]:
        return "long"
    if c.iloc[i] < e50.iloc[i] < e200.iloc[i]:
        return "short"
    return None


def find_entry(df1, side):
    c = df1["close"]
    e20, e50 = ema(c, 20), ema(c, 50)
    r = rsi(c)
    a = atr(df1)
    vol_avg = df1["volume"].rolling(20).mean()

    i = -2
    prev = i - 1
    vol_ok = df1["volume"].iloc[i] >= vol_avg.iloc[i]

    if side == "long":
        touched = (
            df1["low"].iloc[i] <= max(e20.iloc[i], e50.iloc[i]) + 0.25 * a.iloc[i]
            or df1["low"].iloc[prev] <= max(e20.iloc[prev], e50.iloc[prev]) + 0.25 * a.iloc[prev]
        )
        confirmed = c.iloc[i] > e20.iloc[i] and c.iloc[i] > df1["open"].iloc[i]
        rsi_ok = 45 <= r.iloc[i] <= 65 and r.iloc[i] > r.iloc[prev]
    else:
        touched = (
            df1["high"].iloc[i] >= min(e20.iloc[i], e50.iloc[i]) - 0.25 * a.iloc[i]
            or df1["high"].iloc[prev] >= min(e20.iloc[prev], e50.iloc[prev]) - 0.25 * a.iloc[prev]
        )
        confirmed = c.iloc[i] < e20.iloc[i] and c.iloc[i] < df1["open"].iloc[i]
        rsi_ok = 35 <= r.iloc[i] <= 55 and r.iloc[i] < r.iloc[prev]

    if not (touched and confirmed and rsi_ok and vol_ok):
        return None

    entry = float(c.iloc[i])
    if side == "long":
        sl = float(df1["low"].iloc[i - 4: i + 1].min()) - 0.5 * float(a.iloc[i])
        risk = entry - sl
    else:
        sl = float(df1["high"].iloc[i - 4: i + 1].max()) + 0.5 * float(a.iloc[i])
        risk = sl - entry
    risk_pct = risk / entry * 100
    if risk <= 0 or not (MIN_RISK_PCT <= risk_pct <= MAX_RISK_PCT):
        return None

    k = 1 if side == "long" else -1
    return {
        "side": side,
        "entry": entry,
        "sl": sl,
        "tp1": entry + k * TP1_R * risk,
        "tp2": entry + k * TP2_R * risk,
        "risk_pct": risk_pct,
        "rsi": float(r.iloc[i]),
    }


def sizing_text(sig):
    if ACCOUNT_USDT <= 0:
        return ""
    risk_usdt = ACCOUNT_USDT * RISK_PCT / 100
    notional = min(risk_usdt / (sig["risk_pct"] / 100), ACCOUNT_USDT * MAX_LEVERAGE)
    lev = max(1.0, min(MAX_LEVERAGE, math.ceil(notional / ACCOUNT_USDT)))
    margin = notional / lev
    real_risk = notional * sig["risk_pct"] / 100
    liq_dist = 100 / lev  # rough, isolated margin, ignores fees and maintenance margin
    text = (
        f"\n--- Futures sizing (account {ACCOUNT_USDT:,.0f} USDT) ---\n"
        f"Position size: ~{notional:,.0f} USDT | Leverage: {lev:g}x (isolated)\n"
        f"Margin: ~{margin:,.0f} USDT | Loss if stopped: ~{real_risk:,.1f} USDT\n"
        f"Rough liquidation distance: ~{liq_dist:.0f}% from entry"
    )
    if sig["risk_pct"] > 0.7 * liq_dist:
        text += "\n⚠️ Stop is close to liquidation: lower leverage or skip this trade."
    return text


def scan_symbol(ex, symbol, state):
    name = short_name(symbol)
    pos = state["positions"].get(symbol)
    df4 = fetch(ex, symbol, TREND_TF)
    price = float(ex.fetch_ticker(symbol)["last"])
    tside = trend_side(df4)

    # --- manage open (virtual) position ---
    if pos:
        side = pos.get("side", "long")
        label = "LONG" if side == "long" else "SHORT"
        if side == "long":
            hit_sl, hit_tp1, hit_tp2 = price <= pos["sl"], price >= pos["tp1"], price >= pos["tp2"]
        else:
            hit_sl, hit_tp1, hit_tp2 = price >= pos["sl"], price <= pos["tp1"], price <= pos["tp2"]

        if hit_sl:
            result = "stop at entry (breakeven)" if pos["tp1_hit"] else "stop loss"
            notify(f"🔴 EXIT {label} {name}\nPrice {fmt(price)} hit {result} ({fmt(pos['sl'])}).\nEntry was {fmt(pos['entry'])}.")
            del state["positions"][symbol]
        elif hit_tp2:
            notify(f"🟢 EXIT {label} {name}\nTP2 reached: {fmt(price)} (target {fmt(pos['tp2'])}).\nConsider closing the rest.")
            del state["positions"][symbol]
        elif hit_tp1 and not pos["tp1_hit"]:
            pos["tp1_hit"] = True
            pos["sl"] = pos["entry"]
            notify(f"🟡 TP1 {label} {name}\nPrice {fmt(price)} reached TP1 ({fmt(pos['tp1'])}).\nConsider taking partial profit and moving stop to entry {fmt(pos['entry'])}.")
        elif tside != side:
            notify(f"🟠 TREND BROKEN {label} {name}\n4h trend no longer supports this {label}.\nPrice {fmt(price)}. Consider exiting.")
            del state["positions"][symbol]
        return

    # --- look for new entry ---
    last = state["last_signal"].get(symbol, 0)
    if time.time() - last < COOLDOWN_HOURS * 3600:
        return
    if tside is None:
        return
    if (tside == "long" and not ALLOW_LONG) or (tside == "short" and not ALLOW_SHORT):
        return
    df1 = fetch(ex, symbol, ENTRY_TF)
    sig = find_entry(df1, tside)
    if not sig:
        return

    state["positions"][symbol] = {**sig, "tp1_hit": False, "opened": time.time()}
    state["last_signal"][symbol] = time.time()
    label = "LONG" if tside == "long" else "SHORT"
    emoji = "🟢" if tside == "long" else "🔴"
    notify(
        f"{emoji} {label} SETUP {name} (futures)\n"
        f"Entry ~ {fmt(sig['entry'])}\n"
        f"Stop  : {fmt(sig['sl'])}  (risk {sig['risk_pct']:.2f}%)\n"
        f"TP1   : {fmt(sig['tp1'])}  ({TP1_R}R)\n"
        f"TP2   : {fmt(sig['tp2'])}  ({TP2_R}R)\n"
        f"RSI(1h): {sig['rsi']:.0f}"
        f"{sizing_text(sig)}\n"
        f"Set the stop on the exchange. Alert only, not financial advice."
    )


def main():
    ex = getattr(ccxt, EXCHANGE)({"enableRateLimit": True})
    state = load_state()
    once = os.getenv("RUN_ONCE") == "1"
    if not once:
        notify(f"✅ Agent started on {EXCHANGE} | {len(SYMBOLS)} symbols | every {LOOP_SECONDS}s")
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
