import warnings
from datetime import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# Page Setup
st.set_page_config(
    page_title="Master Pro ICT - Multi-Timeframe Voting Dashboard",
    layout="wide",
)

INITIAL_CAPITAL = 10000.0  # ₹10,000 Starting Capital
RISK_PER_TRADE = 0.01      # 1% Risk per trade
MAX_DAILY_TRADES = 3

MARKET_SYMBOLS = {
    "🇮🇳 NSE Indices": {
        "Nifty 50": "^NSEI",
        "Bank Nifty": "^NSEBANK",
        "Fin Nifty": "NIFTY_FIN_SERVICE.NS",
        "Nifty Next 50": "^NSMIDCP",
        "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS",
        "Nifty IT": "^CNXIT",
        "Nifty Auto": "^CNXAUTO",
        "Nifty Pharma": "^CNXPHARMA",
        "Nifty FMCG": "^CNXFMCG",
        "Nifty Metal": "^CNXMETAL",
    },
    "🇮🇳 BSE Indices": {
        "BSE Sensex": "^BSESN",
        "BSE 100": "^BSBSE100",
        "BSE MidCap": "BSMITH.BO",
        "BSE SmallCap": "BSSMALL.BO",
    },
    "📈 Top Indian Stocks": {
        "Reliance": "RELIANCE.NS",
        "TCS": "TCS.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS",
    },
}

_PERIOD_MAP = {
    "60 Days": "60d",
    "90 Days": "90d",
    "1 Year": "1y",
    "2 Years": "2y",
    "3 Years": "3y",
    "5 Years": "5y",
    "10 Years": "10y",
}

@st.cache_data(ttl=3600)
def fetch_data(symbol, period="60d", interval="15m"):
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False)
        if df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [str(c).lower() for c in df.columns]
        if df.index.tz is not None:
            df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
        df.dropna(inplace=True)
        return df
    except Exception:
        return pd.DataFrame()

def compute_all_indicators(df):
    data = df.copy()
    data["trade_date"] = data.index.strftime("%Y-%m-%d")
    data["trade_time"] = data.index.time

    # Moving Averages (Trend)
    for p in [5, 9, 10, 13, 20, 21, 34, 50, 100, 200]:
        data[f"sma_{p}"] = data["close"].rolling(p).mean()
        data[f"ema_{p}"] = data["close"].ewm(span=p, adjust=False).mean()

    # RSI (7, 14, 21)
    for p in [7, 14, 21]:
        delta = data["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(p).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
        rs = gain / loss.replace(0, 1e-6)
        data[f"rsi_{p}"] = 100 - (100 / (1 + rs))

    # MACD
    fast_ema = data["close"].ewm(span=12, adjust=False).mean()
    slow_ema = data["close"].ewm(span=26, adjust=False).mean()
    data["macd"] = fast_ema - slow_ema
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_hist"] = data["macd"] - data["macd_signal"]

    # Bollinger Bands & ATR (Volatility)
    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum(
            abs(data["high"] - data["close"].shift(1)),
            abs(data["low"] - data["close"].shift(1)),
        ),
    )
    data["atr_14"] = pd.Series(tr, index=data.index).rolling(14).mean()
    data["bb_mid"] = data["sma_20"]
    bb_std = data["close"].rolling(20).std()
    data["bb_upper"] = data["bb_mid"] + (2 * bb_std)
    data["bb_lower"] = data["bb_mid"] - (2 * bb_std)

    # Stochastic Oscillator
    low_14 = data["low"].rolling(14).min()
    high_14 = data["high"].rolling(14).max()
    data["stoch_k"] = 100 * ((data["close"] - low_14) / (high_14 - low_14).replace(0, 1e-6))
    data["stoch_d"] = data["stoch_k"].rolling(3).mean()

    # ADX (Trend Strength)
    up_move = data["high"].diff()
    down_move = -data["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_14 = pd.Series(tr, index=data.index).rolling(14).sum().replace(0, 1e-6)
    plus_di = 100 * (pd.Series(plus_dm, index=data.index).rolling(14).sum() / tr_14)
    minus_di = 100 * (pd.Series(minus_dm, index=data.index).rolling(14).sum() / tr_14)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, 1e-6)
    data["adx"] = dx.rolling(14).mean()
    data["plus_di"] = plus_di
    data["minus_di"] = minus_di

    # Volume Profile & Tick-to-Tick / Big Player Footprint Proxy
    vol_safe = data["volume"].replace(0, 1)
    data["vol_sma_20"] = vol_safe.rolling(20).mean()
    data["vol_spike"] = vol_safe > (1.8 * data["vol_sma_20"])
    data["range_spike"] = (data["high"] - data["low"]) > (1.8 * data["atr_14"])
    data["is_spike"] = data["vol_spike"] | data["range_spike"]

    # VWAP & Volume Profile POC
    tp = (data["high"] + data["low"] + data["close"]) / 3.0
    data["vwap"] = (tp * vol_safe).rolling(20).sum() / vol_safe.rolling(20).sum()
    data["vp_poc"] = data["close"].rolling(30).apply(
        lambda x: x.iloc[np.argmax(vol_safe.loc[x.index].to_numpy())] if len(x) > 0 else np.nan, raw=False
    )

    # Big Player / Tick-to-Tick Absorption
    candle_range = (data["high"] - data["low"]).replace(0, 1e-6)
    buy_pressure = (data["close"] - data["low"]) / candle_range
    sell_pressure = (data["high"] - data["close"]) / candle_range
    data["tick_delta"] = (buy_pressure - sell_pressure) * vol_safe
    data["big_player_buy"] = (buy_pressure > 0.65) & (vol_safe > data["vol_sma_20"])
    data["big_player_sell"] = (sell_pressure > 0.65) & (vol_safe > data["vol_sma_20"])

    # Price Action & SMC / ICT Concepts
    data["swing_high"] = data["high"].rolling(10).max().shift(1)
    data["swing_low"] = data["low"].rolling(10).min().shift(1)

    # Liquidity Sweep
    data["bull_liq_sweep"] = (data["low"] < data["swing_low"]) & (data["close"] > data["swing_low"])
    data["bear_liq_sweep"] = (data["high"] > data["swing_high"]) & (data["close"] < data["swing_high"])

    # Fair Value Gap (FVG)
    data["bull_fvg"] = data["low"] > data["high"].shift(2)
    data["bear_fvg"] = data["high"] < data["low"].shift(2)

    # Order Block (OB) Proxy
    prev_bear = data["close"].shift(1) < data["open"].shift(1)
    prev_bull = data["close"].shift(1) > data["open"].shift(1)
    strong_bull = (data["close"] > data["open"]) & ((data["close"] - data["open"]) > 1.2 * data["atr_14"])
    strong_bear = (data["close"] < data["open"]) & ((data["open"] - data["close"]) > 1.2 * data["atr_14"])
    data["bull_ob"] = prev_bear & strong_bull
    data["bear_ob"] = prev_bull & strong_bear

    # Market Structure Shift (MSS / BOS)
    data["bull_mss"] = data["close"] > data["swing_high"]
    data["bear_mss"] = data["close"] < data["swing_low"]

    # Confirmation Candle
    body = abs(data["close"] - data["open"])
    data["bull_confirm_candle"] = (data["close"] > data["open"]) & (body > 0.55 * candle_range) & (data["close"] > data["high"].shift(1))
    data["bear_confirm_candle"] = (data["close"] < data["open"]) & (body > 0.55 * candle_range) & (data["close"] < data["low"].shift(1))

    return data

def get_mtf_bias(symbol):
    df_1d = fetch_data(symbol, period="1y", interval="1d")
    df_1h = fetch_data(symbol, period="60d", interval="1h")

    daily_bias, hourly_bias = "NEUTRAL", "NEUTRAL"

    if not df_1d.empty and len(df_1d) > 50:
        ema20_d = df_1d["close"].ewm(span=20, adjust=False).mean().iloc[-1]
        ema50_d = df_1d["close"].ewm(span=50, adjust=False).mean().iloc[-1]
        close_d = df_1d["close"].iloc[-1]
        if close_d > ema20_d > ema50_d: daily_bias = "BULLISH"
        elif close_d < ema20_d < ema50_d: daily_bias = "BEARISH"

    if not df_1h.empty and len(df_1h) > 50:
        ema20_h = df_1h["close"].ewm(span=20, adjust=False).mean().iloc[-1]
        ema50_h = df_1h["close"].ewm(span=50, adjust=False).mean().iloc[-1]
        close_h = df_1h["close"].iloc[-1]
        if close_h > ema20_h and close_h > ema50_h: hourly_bias = "BULLISH"
        elif close_h < ema20_h and close_h < ema50_h: hourly_bias = "BEARISH"

    if daily_bias == hourly_bias and daily_bias != "NEUTRAL":
        return daily_bias, daily_bias, hourly_bias
    elif hourly_bias != "NEUTRAL":
        return hourly_bias, daily_bias, hourly_bias
    return daily_bias, daily_bias, hourly_bias

def run_voting_system(row):
    votes_buy, votes_sell = 0, 0
    for p in [5, 9, 10, 13, 20, 21, 34, 50, 100, 200]:
        if pd.notna(row[f"sma_{p}"]):
            if row["close"] > row[f"sma_{p}"]: votes_buy += 1
            else: votes_sell += 1
        if pd.notna(row[f"ema_{p}"]):
            if row["close"] > row[f"ema_{p}"]: votes_buy += 1
            else: votes_sell += 1
    
    ma_pairs = [("ema_9", "ema_21"), ("ema_20", "ema_50"), ("ema_50", "ema_200"),
                ("sma_10", "sma_20"), ("sma_20", "sma_50"), ("sma_50", "sma_200")]
    for fast, slow in ma_pairs:
        if pd.notna(row[fast]) and pd.notna(row[slow]):
            if row[fast] > row[slow]: votes_buy += 1
            else: votes_sell += 1

    for p in [7, 14, 21]:
        val = row[f"rsi_{p}"]
        if pd.notna(val):
            if val > 52: votes_buy += 2
            elif val < 48: votes_sell += 2

    if pd.notna(row["macd"]) and pd.notna(row["macd_signal"]):
        if row["macd"] > row["macd_signal"]: votes_buy += 2
        else: votes_sell += 2
        if row["macd_hist"] > 0: votes_buy += 2
        else: votes_sell += 2

    if pd.notna(row["stoch_k"]) and pd.notna(row["stoch_d"]):
        if row["stoch_k"] > row["stoch_d"] and row["stoch_k"] < 80: votes_buy += 2
        elif row["stoch_k"] < row["stoch_d"] and row["stoch_k"] > 20: votes_sell += 2

    if pd.notna(row["adx"]) and row["adx"] > 20:
        if row["plus_di"] > row["minus_di"]: votes_buy += 4
        else: votes_sell += 4

    if pd.notna(row["vwap"]):
        if row["close"] > row["vwap"]: votes_buy += 2
        else: votes_sell += 2
    if pd.notna(row["vp_poc"]):
        if row["close"] > row["vp_poc"]: votes_buy += 2
        else: votes_sell += 2

    return votes_buy, votes_sell

def analyze_sl_reason(entry_row, exit_row, direction):
    reasons = []
    if direction == "BUY":
        if exit_row["low"] < entry_row["swing_low"]:
            reasons.append("लिक्विडिटी स्वीप (पिछले स्विंग लो के नीचे स्टॉप हंटिंग)")
        if exit_row["is_spike"]:
            reasons.append("अचानक तेज सेलिंग स्पाइक / हाई वोलैटिलिटी")
        if exit_row["close"] < exit_row["vwap"] and exit_row["close"] < exit_row["vp_poc"]:
            reasons.append("वॉल्यूम प्रोफाइल POC और VWAP के नीचे ब्रेकडाउन")
        if exit_row["big_player_sell"]:
            reasons.append("बड़े प्लेयर्स (Smart Money) की भारी बिकवाली")
    else:
        if exit_row["high"] > entry_row["swing_high"]:
            reasons.append("लिक्विडिटी स्वीप (पिछले स्विंग हाई के ऊपर स्टॉप हंटिंग)")
        if exit_row["is_spike"]:
            reasons.append("अचानक तेज बाइंग स्पाइक / हाई वोलैटिलिटी")
        if exit_row["close"] > exit_row["vwap"] and exit_row["close"] > exit_row["vp_poc"]:
            reasons.append("वॉल्यूम प्रोफाइल POC और VWAP के ऊपर ब्रेकआउट")
        if exit_row["big_player_buy"]:
            reasons.append("बड़े प्लेयर्स (Smart Money) की भारी खरीदारी")

    if not reasons:
        reasons.append("मार्केट स्ट्रक्चर में अचानक रिवर्सल और मोमेंटम शिफ्ट")
    return " + ".join(reasons)

def run_backtest(df, mtf_bias):
    capital = INITIAL_CAPITAL
    trades = []
    active_trade = None
    daily_trade_counts = {}

    for i in range(50, len(df)):
        prev_row = df.iloc[i - 1]
        curr_row = df.iloc[i]
        c_date = curr_row["trade_date"]
        c_time = curr_row["trade_time"]

        if c_date not in daily_trade_counts: daily_trade_counts[c_date] = 0

        if active_trade is not None:
            if c_time >= time(15, 0) or curr_row["trade_date"] != active_trade["entry_date"]:
                exit_price = curr_row["close"]
                pnl = (exit_price - active_trade["entry_price"]) * active_trade["qty"] if active_trade["direction"] == "BUY" else (active_trade["entry_price"] - exit_price) * active_trade["qty"]
                capital += pnl
                trades.append({
                    "Date": active_trade["entry_date"],
                    "Entry Time": active_trade["entry_time"],
                    "Exit Time": str(c_time),
                    "Direction": active_trade["direction"],
                    "Entry": round(active_trade["entry_price"], 2),
                    "Exit": round(exit_price, 2),
                    "Qty": active_trade["qty"],
                    "Outcome": "TARGET" if pnl > 0 else "TIME_EXIT",
                    "PnL": round(pnl, 2),
                    "Capital": round(capital, 2),
                    "SL_Reason": "3:00 PM इंट्राडे क्लोजिंग नियम" if pnl < 0 else "-",
                })
                active_trade = None
                continue

            if active_trade["direction"] == "BUY":
                if curr_row["low"] <= active_trade["sl"]:
                    exit_price = active_trade["sl"]
                    pnl = (exit_price - active_trade["entry_price"]) * active_trade["qty"]
                    capital += pnl
                    sl_reason = analyze_sl_reason(active_trade["entry_row"], curr_row, "BUY")
                    trades.append({
                        "Date": active_trade["entry_date"], "Entry Time": active_trade["entry_time"], "Exit Time": str(c_time),
                        "Direction": "BUY", "Entry": round(active_trade["entry_price"], 2), "Exit": round(exit_price, 2),
                        "Qty": active_trade["qty"], "Outcome": "SL_HIT", "PnL": round(pnl, 2), "Capital": round(capital, 2), "SL_Reason": sl_reason,
                    })
                    active_trade = None
                    continue
                elif curr_row["high"] >= active_trade["target"]:
                    exit_price = active_trade["target"]
                    pnl = (exit_price - active_trade["entry_price"]) * active_trade["qty"]
                    capital += pnl
                    trades.append({
                        "Date": active_trade["entry_date"], "Entry Time": active_trade["entry_time"], "Exit Time": str(c_time),
                        "Direction": "BUY", "Entry": round(active_trade["entry_price"], 2), "Exit": round(exit_price, 2),
                        "Qty": active_trade["qty"], "Outcome": "TARGET", "PnL": round(pnl, 2), "Capital": round(capital, 2), "SL_Reason": "-",
                    })
                    active_trade = None
                    continue
            else:
                if curr_row["high"] >= active_trade["sl"]:
                    exit_price = active_trade["sl"]
                    pnl = (active_trade["entry_price"] - exit_price) * active_trade["qty"]
                    capital += pnl
                    sl_reason = analyze_sl_reason(active_trade["entry_row"], curr_row, "SELL")
                    trades.append({
                        "Date": active_trade["entry_date"], "Entry Time": active_trade["entry_time"], "Exit Time": str(c_time),
                        "Direction": "SELL", "Entry": round(active_trade["entry_price"], 2), "Exit": round(exit_price, 2),
                        "Qty": active_trade["qty"], "Outcome": "SL_HIT", "PnL": round(pnl, 2), "Capital": round(capital, 2), "SL_Reason": sl_reason,
                    })
                    active_trade = None
                    continue
                elif curr_row["low"] <= active_trade["target"]:
                    exit_price = active_trade["target"]
                    pnl = (active_trade["entry_price"] - exit_price) * active_trade["qty"]
                    capital += pnl
                    trades.append({
                        "Date": active_trade["entry_date"], "Entry Time": active_trade["entry_time"], "Exit Time": str(c_time),
                        "Direction": "SELL", "Entry": round(active_trade["entry_price"], 2), "Exit": round(exit_price, 2),
                        "Qty": active_trade["qty"], "Outcome": "TARGET", "PnL": round(pnl, 2), "Capital": round(capital, 2), "SL_Reason": "-",
                    })
                    active_trade = None
                    continue

        if active_trade is None:
            if daily_trade_counts[c_date] >= MAX_DAILY_TRADES: continue
            if c_time >= time(15, 0) or c_time < time(9, 15): continue
            if c_time >= time(14, 30) and not curr_row["is_spike"]: continue

            v_buy, v_sell = run_voting_system(prev_row)
            smc_ict_bull = ((prev_row["bull_liq_sweep"] or prev_row["bull_fvg"] or prev_row["bull_ob"] or prev_row["bull_mss"]) and (prev_row["close"] > prev_row["vp_poc"] or prev_row["big_player_buy"]))
            smc_ict_bear = ((prev_row["bear_liq_sweep"] or prev_row["bear_fvg"] or prev_row["bear_ob"] or prev_row["bear_mss"]) and (prev_row["close"] < prev_row["vp_poc"] or prev_row["big_player_sell"]))

            atr = curr_row["atr_14"] if pd.notna(curr_row["atr_14"]) and curr_row["atr_14"] > 0 else (curr_row["close"] * 0.005)
            risk_amount = capital * RISK_PER_TRADE

            if v_buy > v_sell + 6 and smc_ict_bull and mtf_bias in ["BULLISH", "NEUTRAL"] and curr_row["bull_confirm_candle"]:
                entry_price, sl_price = curr_row["close"], curr_row["close"] - (1.5 * atr)
                sl_points = max(entry_price - sl_price, 1.0)
                qty = max(1, int(risk_amount / sl_points))
                active_trade = {"entry_date": c_date, "entry_time": str(c_time), "direction": "BUY", "entry_price": entry_price, "sl": sl_price, "target": entry_price + (2.5 * sl_points), "qty": qty, "entry_row": curr_row}
                daily_trade_counts[c_date] += 1

            elif v_sell > v_buy + 6 and smc_ict_bear and mtf_bias in ["BEARISH", "NEUTRAL"] and curr_row["bear_confirm_candle"]:
                entry_price, sl_price = curr_row["close"], curr_row["close"] + (1.5 * atr)
                sl_points = max(sl_price - entry_price, 1.0)
                qty = max(1, int(risk_amount / sl_points))
                active_trade = {"entry_date": c_date, "entry_time": str(c_time), "direction": "SELL", "entry_price": entry_price, "sl": sl_price, "target": entry_price - (2.5 * sl_points), "qty": qty, "entry_row": curr_row}
                daily_trade_counts[c_date] += 1

    return pd.DataFrame(trades), capital

# UI
st.title("Master Pro ICT - Multi-Timeframe Voting Dashboard")

with st.sidebar:
    category = st.selectbox("Select Market Category", list(MARKET_SYMBOLS.keys()))
    selected_stock = st.selectbox("Select Asset", list(MARKET_SYMBOLS[category].keys()))
    symbol = MARKET_SYMBOLS[category][selected_stock]
    timeframe = st.selectbox("Execution Timeframe", ["15m", "5m"], index=0)
    period_option = st.selectbox("Backtest History Period", list(_PERIOD_MAP.keys()), index=5)

if st.button("Run Analysis"):
    actual_period = _PERIOD_MAP[period_option]
    df_exec = fetch_data(symbol, period=actual_period, interval=timeframe)
    mtf_overall, daily_b, hourly_b = get_mtf_bias(symbol)
    if not df_exec.empty and len(df_exec) > 50:
        df_ind = compute_all_indicators(df_exec)
        latest_row = df_ind.iloc[-1]
        v_buy, v_sell = run_voting_system(latest_row)
        trades_df, final_capital = run_backtest(df_ind, mtf_overall)

        st.subheader("Voting System & Multi-Timeframe Alignment")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Buy Votes", v_buy)
        col2.metric("Sell Votes", v_sell)
        col3.metric("Bias", f"{daily_b}/{hourly_b}")
        col4.metric(
            "POC/Big Player",
            "BUY" if latest_row["big_player_buy"] else ("SELL" if latest_row["big_player_sell"] else "NEUTRAL"),
        )

        st.subheader("Backtest Performance Summary")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Trades", len(trades_df))
        m2.metric("Target Hits", int((trades_df["Outcome"] == "TARGET").sum()) if not trades_df.empty else 0)
        m3.metric("SL Hits", int((trades_df["Outcome"] == "SL_HIT").sum()) if not trades_df.empty else 0)
        m4.metric("3:00 PM Exits", int((trades_df["Outcome"] == "TIME_EXIT").sum()) if not trades_df.empty else 0)
        m5.metric("Net Capital (₹)", f"₹{final_capital:,.2f}")

        if not trades_df.empty:
            st.dataframe(trades_df, use_container_width=True)
            sl_df = trades_df[trades_df["Outcome"] == "SL_HIT"]
            if not sl_df.empty:
                st.subheader("Stop-Loss Hit Reasons (Hindi)")
                for _, row in sl_df.iterrows():
                    with st.container(border=True):
                        st.markdown(
                            f"**{row['Date']}** | `{row['Direction']}` | "
                            f"Entry: `{row['Entry']}` → Exit: `{row['Exit']}` | "
                            f"PnL: **₹{row['PnL']}**\n\n"
                            f"**कारण:** {row['SL_Reason']}"
                        )
    else:
        st.error("डेटा लोड करने में समस्या हुई।")
