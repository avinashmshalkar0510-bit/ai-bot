import math
import time
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# =========================================================
# 1. ब्रोकर और वॉचडॉग टाइमर मॉड्यूल
# =========================================================
class BrokerModule:
    def __init__(self, broker_name, max_latency_sec=1.5):
        self.broker_name = broker_name
        self.max_latency_sec = max_latency_sec

    def place_order(self, side, symbol, qty, entry_price, sl, tp, expected_price, max_slippage_pts=15.0):
        start_time = time.time()

        # स्लिपेज सुरक्षा जांच
        slippage = abs(entry_price - expected_price)
        if slippage > max_slippage_pts:
            return False, f"हार्ड लिमिट ट्रिगर: स्लिपेज ({slippage:.2f} pts) तय सीमा से अधिक है।"

        # ऑर्डर निष्पादन सिमुलेशन
        time.sleep(0.05)
        latency = time.time() - start_time

        # वॉचडॉग टाइमर: ब्रोकर लेटेंसी जांच
        if latency > self.max_latency_sec:
            return False, f"वॉचडॉग अलर्ट: ब्रोकर लेटेंसी ({latency:.2f}s) सीमा से अधिक।"

        msg = f"[{self.broker_name}] ऑर्डर कन्फर्म: {side} {symbol} | Qty: {qty} @ {entry_price:.2f} | SL: {sl:.2f}, TP: {tp:.2f}"
        return True, msg

# =========================================================
# 2. मोबाइल-फ्रेंडली पेज सेटअप
# =========================================================
st.set_page_config(
    page_title="Unified 21-Model AI Trading System",
    page_icon="📈",
    layout="wide",
)

# =========================================================
# 3. सेशन स्टेट
# =========================================================
defaults = {
    "bot_running": False,
    "initial_capital": 10000.0,
    "net_profit": 0.0,
    "today_pnl": 0.0,
    "trades": [],
    "activetrade": None,
    "live_spot": 24500.0,
    "live_vix": 14.5,
    "live_df": None,
    "consecutive_losses": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================================================
# 4. सुरक्षा गार्ड्स (सर्किट ब्रेकर, हार्ड लिमिट्स, न्यूज़)
# =========================================================
def check_safety_guards(daily_loss_limit, max_consec_losses, is_news_event, current_vix, max_vix=24.0):
    # डेली P&L सर्किट ब्रेकर
    if st.session_state.today_pnl <= -abs(daily_loss_limit):
        st.session_state.bot_running = False
        return False, f"सर्किट ब्रेकर सक्रिय: आज का नुकसान (₹{st.session_state.today_pnl:.2f}) सीमा पार कर चुका है।"

    # लगातार नुकसान की सीमा
    if st.session_state.consecutive_losses >= max_consec_losses:
        st.session_state.bot_running = False
        return False, f"हार्ड लिमिट सक्रिय: लगातार {st.session_state.consecutive_losses} SL हिट होने के कारण सिस्टम रोका गया।"

    # न्यूज़ फ़िल्टर
    if is_news_event:
        return False, "न्यूज़ फ़िल्टर सक्रिय: महत्वपूर्ण आर्थिक घोषणा के दौरान नई एंट्री ब्लॉक है।"

    # VIX लिमिट
    if current_vix > max_vix:
        return False, f"VIX सुरक्षा रोक: मौजूदा VIX ({current_vix}) सुरक्षित सीमा ({max_vix}) से ऊपर है।"

    return True, "सभी सुरक्षा जांच सामान्य हैं।"

# =========================================================
# 5. लाइव मार्केट डेटा फ़ेचिंग
# =========================================================
def fetch_market_data(ticker="^NSEI"):
    try:
        df = yf.download(ticker, period="5d", interval="15m", progress=False)
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return df
    except Exception:
        pass
    return None

# =========================================================
# 6. 21-मॉडल कंसेंसस इंजन (अपलोडेड बेस मॉडल + सेफगार्ड्स)
# =========================================================
def evaluate_21_models(df, spot, vix, bid_vol, ask_vol):
    votes = {"BUY": 0, "SELL": 0, "HOLD": 0}

    if df is None or len(df) < 55:
        return "HOLD", "डेटा अपर्याप्त है।"

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(1.0, index=df.index)

    # --- A. ICT & SMC स्ट्रक्चर मॉडल्स (Models 1-5) ---
    swing_high_20 = float(high.iloc[-21:-1].max())
    swing_low_20 = float(low.iloc[-21:-1].min())

    votes["BUY" if spot > swing_high_20 else "SELL"] += 2  # BOS
    
    # Fair Value Gap
    if float(low.iloc[-1]) > float(high.iloc[-3]):
        votes["BUY"] += 1
    elif float(high.iloc[-1]) < float(low.iloc[-3]):
        votes["SELL"] += 1
    else:
        votes["HOLD"] += 1

    # Liquidity Sweep
    swept_low = (float(low.iloc[-1]) < float(low.iloc[-10:-1].min())) and (spot > float(low.iloc[-10:-1].min()))
    swept_high = (float(high.iloc[-1]) > float(high.iloc[-10:-1].max())) and (spot < float(high.iloc[-10:-1].max()))
    if swept_low: votes["BUY"] += 1
    elif swept_high: votes["SELL"] += 1
    else: votes["HOLD"] += 1

    # Premium/Discount Zone
    eq_level = (swing_high_20 + swing_low_20) / 2.0
    votes["BUY" if spot < eq_level else "SELL"] += 1

    # --- B. ट्रेंड और मूविंग एवरेज मॉडल्स (Models 6-10) ---
    for span in [9, 21, 50, 100]:
        ema_val = close.ewm(span=span).mean().iloc[-1]
        votes["BUY" if spot > ema_val else "SELL"] += 1

    # --- C. मोमेंटम और ऑसिलेटर मॉडल्स (Models 11-15) ---
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).iloc[-1]
    
    if rsi > 52: votes["BUY"] += 1
    elif rsi < 48: votes["SELL"] += 1
    else: votes["HOLD"] += 1

    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9).mean()
    votes["BUY" if macd.iloc[-1] > signal.iloc[-1] else "SELL"] += 1

    roc = ((spot - close.iloc[-10]) / close.iloc[-10]) * 100
    votes["BUY" if roc > 0 else "SELL"] += 1

    mom = spot - close.iloc[-5]
    votes["BUY" if mom > 0 else "SELL"] += 1

    low14 = low.rolling(14).min().iloc[-1]
    high14 = high.rolling(14).max().iloc[-1]
    stoch = ((spot - low14) / max(1e-5, (high14 - low14))) * 100
    votes["BUY" if stoch > 50 else "SELL"] += 1

    # --- D. वोलेटिलिटी और वॉल्यूम फ्लो मॉडल्स (Models 16-20) ---
    sma20 = close.rolling(20).mean().iloc[-1]
    std20 = close.rolling(20).std().iloc[-1]
    upper_bb = sma20 + 2 * std20
    lower_bb = sma20 - 2 * std20
    
    if spot > sma20 and spot < upper_bb: votes["BUY"] += 1
    elif spot < sma20 and spot > lower_bb: votes["SELL"] += 1
    else: votes["HOLD"] += 1

    vol_avg = vol.rolling(20).mean().iloc[-1]
    if vol.iloc[-1] > vol_avg:
        votes["BUY" if close.iloc[-1] >= close.iloc[-2] else "SELL"] += 2
    else:
        votes["HOLD"] += 2

    # --- E. 21वाँ मॉडल: Footprint + VIX रेंज फ़िल्टर ---
    buy_ratio = ask_vol / max(1, bid_vol)
    vix_daily = (vix / 100.0) / math.sqrt(252)
    
    # मोड़ों के बहुमत का निर्धारण
    total_bull = votes["BUY"]
    total_bear = votes["SELL"]

    action = "HOLD"
    if total_bull >= 11 and buy_ratio >= 1.25 and spot <= spot * (1 + vix_daily):
        action = "BUY"
    elif total_bear >= 11 and buy_ratio <= 0.8 and spot >= spot * (1 - vix_daily):
        action = "SELL"

    return action, f"{total_bull}B/{total_bear}S | Ratio: {buy_ratio:.2f}"

# =========================================================
# 7. यूनिफ़ाइड पाइपलाइन
# =========================================================
def run_unified_system(broker, spot, vix, is_news, daily_loss_limit, max_consec_losses, bid_vol, ask_vol, qty):
    # सुरक्षा जांच
    safe, guard_msg = check_safety_guards(daily_loss_limit, max_consec_losses, is_news, vix)
    if not safe:
        return {"status": "BLOCKED", "message": guard_msg}

    # 21-Model कंसेंसस
    action, debug_str = evaluate_21_models(st.session_state.live_df, spot, vix, bid_vol, ask_vol)
    if action == "HOLD":
        return {"status": "SKIPPED", "message": f"सिग्नल नहीं मिला ({debug_str})"}

    # हार्ड SL/TP गणना
    sl_points = round(spot * 0.0025, 2)
    tp_points = round(sl_points * 2.0, 2)
    sl = spot - sl_points if action == "BUY" else spot + sl_points
    tp = spot + tp_points if action == "BUY" else spot - tp_points

    # ऑर्डर निष्पादन + वॉचडॉग जांच
    ok, order_msg = broker.place_order(
        side=action,
        symbol="NIFTY",
        qty=qty,
        entry_price=spot,
        sl=sl,
        tp=tp,
        expected_price=spot,
    )
    if not ok:
        return {"status": "BLOCKED", "message": order_msg}

    trade_record = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "side": action,
        "entry": spot,
        "sl": sl,
        "tp": tp,
        "info": debug_str,
    }
    st.session_state.activetrade = trade_record
    st.session_state.trades.append(trade_record)
    return {"status": "APPROVED", "message": order_msg}

# =========================================================
# 8. UI डैशबोर्ड
# =========================================================
st.title("🤖 Unified 21-Model AI Trading System")

broker = BrokerModule("PrimaryBroker_NSE", max_latency_sec=1.5)

with st.sidebar:
    st.header("⚙️ रिस्क और सुरक्षा सेटिंग्स")
    daily_loss_limit = st.number_input("डेली लॉस सर्किट ब्रेकर (₹)", value=1500.0, step=100.0)
    max_consec_losses = st.number_input("अधिकतम लगातार SL सीमा", value=2, min_value=1, max_value=5)
    qty = st.number_input("ऑर्डर क्वांटिटी", value=50, step=25)
    is_news_event = st.checkbox("हाई-इम्पैक्ट न्यूज़ अलर्ट सक्रिय है", value=False)

    if st.button("🔄 लाइव मार्केट डेटा अपडेट करें"):
        fetched = fetch_market_data("^NSEI")
        if fetched is not None:
            st.session_state.live_df = fetched
            st.session_state.live_spot = float(fetched["Close"].iloc[-1])
            st.success("लाइव डेटा लोड हो गया।")

# मेट्रिक्स
m1, m2, m3, m4 = st.columns(4)
m1.metric("कुल पूंजी", f"₹{st.session_state.initial_capital + st.session_state.net_profit:,.2f}")
m2.metric("आज का P&L", f"₹{st.session_state.today_pnl:,.2f}")
m3.metric("लगातार SL", st.session_state.consecutive_losses)
m4.metric("कुल ट्रेड्स", len(st.session_state.trades))

st.divider()

c1, c2, c3, c4 = st.columns(4)
st.session_state.live_spot = c1.number_input("लाइव स्पॉट प्राइस", value=float(st.session_state.live_spot))
st.session_state.live_vix = c2.number_input("India VIX", value=float(st.session_state.live_vix))
bid_vol = c3.number_input("Footprint Bid (Sellers)", value=1200)
ask_vol = c4.number_input("Footprint Ask (Buyers)", value=1800)

if st.button("🚀 एकीकृत सिस्टम चलाएँ", type="primary"):
    if st.session_state.live_df is None:
        st.session_state.live_df = fetch_market_data("^NSEI")

    res = run_unified_system(
        broker=broker,
        spot=st.session_state.live_spot,
        vix=st.session_state.live_vix,
        is_news=is_news_event,
        daily_loss_limit=daily_loss_limit,
        max_consec_losses=max_consec_losses,
        bid_vol=bid_vol,
        ask_vol=ask_vol,
        qty=qty,
    )

    if res["status"] == "APPROVED":
        st.success(res["message"])
    elif res["status"] == "BLOCKED":
        st.error(res["message"])
    else:
        st.warning(res["message"])

if st.session_state.trades:
    st.subheader("📋 आज के ट्रेड लॉग्स")
    st.dataframe(pd.DataFrame(st.session_state.trades), use_container_width=True)
