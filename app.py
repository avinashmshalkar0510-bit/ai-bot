import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# Page Setup
st.set_page_config(
    page_title="Master Pro ICT (Dynamic Multi-Year Period + Capital Tracker)",
    layout="wide",
)

# Constants
INITIAL_CAPITAL = 10000.0
LOT_SIZE = 50  # Assumed standard lot multiplier for PnL calculation

MARKET_SYMBOLS = {
    "🇮🇳 NSE Indices": {
        "Nifty 50": "^NSEI",
        "Bank Nifty": "^NSEBANK",
    },
    "📈 Top Indian Stocks": {
        "Reliance": "RELIANCE.NS",
        "TCS": "TCS.NS",
    },
}


@st.cache_data(ttl=86400)
def fetch_historical_data(symbol, period="5y", interval="1d"):
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False)
        if df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [str(c).lower() for c in df.columns]
        df.dropna(inplace=True)
        return df
    except Exception as e:
        st.error(f"Data Load Error: {e}")
        return pd.DataFrame()


def compute_volume_profile(df, bins=30):
    temp_df = df.copy()
    if "volume" not in temp_df.columns or temp_df["volume"].sum() == 0:
        mid = float(temp_df["close"].mean())
        return mid, float(temp_df["high"].max()), float(temp_df["low"].min())

    price_min = float(temp_df["low"].min())
    price_max = float(temp_df["high"].max())
    if price_min == price_max:
        return float(temp_df["close"].iloc[0]), price_max, price_min

    bin_size = (price_max - price_min) / bins
    temp_df["bin"] = np.floor((temp_df["low"] - price_min) / bin_size).clip(0, bins - 1)

    profile = temp_df.groupby("bin")["volume"].sum()
    poc_bin = profile.idxmax()
    poc_price = price_min + (poc_bin * bin_size) + (bin_size / 2)

    total_vol = temp_df["volume"].sum()
    val_vol_threshold = 0.70 * total_vol

    val_bin, vah_bin = poc_bin, poc_bin
    accumulated_vol = profile.get(poc_bin, 0)

    while accumulated_vol < val_vol_threshold and (val_bin > 0 or vah_bin < bins - 1):
        vol_lower = profile.get(val_bin - 1, 0) if val_bin > 0 else 0
        vol_higher = profile.get(vah_bin + 1, 0) if vah_bin < bins - 1 else 0

        if vol_lower >= vol_higher and val_bin > 0:
            val_bin -= 1
            accumulated_vol += vol_lower
        elif vah_bin < bins - 1:
            vah_bin += 1
            accumulated_vol += vol_higher
        else:
            break

    val_price = price_min + (val_bin * bin_size)
    vah_price = price_min + ((vah_bin + 1) * bin_size)

    return poc_price, vah_price, val_price


def compute_chart_fibonacci(df):
    high_max = float(df["high"].max())
    low_min = float(df["low"].min())
    diff = high_max - low_min
    return {
        "Fib 0.0 (High)": high_max,
        "Fib 0.382": high_max - 0.382 * diff,
        "Fib 0.500 (Mid)": high_max - 0.500 * diff,
        "Fib 0.618 (Golden)": high_max - 0.618 * diff,
        "Fib 1.0 (Low)": low_min,
    }


class MasterCapitalEngine:

    def __init__(self, sl_mult=1.50, tp_mult=0.75, min_daily_trades=3):
        self.sl_mult = sl_mult
        self.tp_mult = tp_mult
        self.min_daily_trades = min_daily_trades

    def compute_indicators(self, df):
        data = df.copy()
        data["trade_date"] = data.index.strftime("%Y-%m-%d")
        data["month_key"] = data.index.strftime("%Y-%m")
        data["year_key"] = data.index.strftime("%Y")
        data["hour"] = data.index.hour
        data["minute"] = data.index.minute
        data["candles_left"] = data.groupby("trade_date").cumcount(ascending=False)

        # VWAP
        tp = (data["high"] + data["low"] + data["close"]) / 3.0
        vol = (
            data["volume"].replace(0, 1)
            if "volume" in data.columns
            else pd.Series(1.0, index=data.index)
        )
        data["pv"] = tp * vol
        data["vol_c"] = vol
        data["vwap"] = (
            data.groupby("trade_date")["pv"].cumsum()
            / data.groupby("trade_date")["vol_c"].cumsum()
        )

        if len(df) > 500:
            htf_sma = data["close"].rolling(200).mean().bfill()
            data["htf_bull"] = data["close"] >= htf_sma
            data["htf_bear"] = data["close"] <= htf_sma
        else:
            htf_ema = data["close"].ewm(span=9, adjust=False).mean()
            data["htf_bull"] = (data["close"] >= htf_ema).shift(1).bfill()
            data["htf_bear"] = (data["close"] <= htf_ema).shift(1).bfill()

        # ATR & ADX
        high_low = data["high"] - data["low"]
        high_close = abs(data["high"] - data["close"].shift(1))
        low_close = abs(data["low"] - data["close"].shift(1))
        tr = np.maximum(high_low, np.maximum(high_close, low_close))
        data["atr"] = tr.rolling(10).mean().bfill()

        up_move = data["high"] - data["high"].shift(1)
        down_move = data["low"].shift(1) - data["low"]
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        atr_14 = tr.rolling(14).mean().replace(0, 1e-6)
        plus_di = 100 * (pd.Series(plus_dm, index=data.index).rolling(14).mean() / atr_14)
        minus_di = 100 * (pd.Series(minus_dm, index=data.index).rolling(14).mean() / atr_14)
        dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, 1e-6))
        data["adx"] = dx.rolling(14).mean().fillna(20.0)

        data["swing_high"] = data["high"].rolling(5).max().shift(1).bfill()
        data["swing_low"] = data["low"].rolling(5).min().shift(1).bfill()

        fib_high = data["high"].rolling(20).max().shift(1).bfill()
        fib_low = data["low"].rolling(20).min().shift(1).bfill()
        fib_range = (fib_high - fib_low).replace(0, 1e-6)

        data["fib_bull_500"] = fib_high - (0.500 * fib_range)
        data["fib_bull_618"] = fib_high - (0.618 * fib_range)
        data["fib_bear_500"] = fib_low + (0.500 * fib_range)
        data["fib_bear_618"] = fib_low + (0.618 * fib_range)

        data["rolling_poc"] = (tp * vol).rolling(20).sum() / vol.rolling(20).sum().replace(0, 1)
        data["rolling_poc"] = data["rolling_poc"].bfill()

        data["ema_9"] = data["close"].ewm(span=9, adjust=False).mean()
        data["ema_20"] = data["close"].ewm(span=20, adjust=False).mean()

        return data

    def run_backtest(self, df, is_24h_market=False):
        data = self.compute_indicators(df)
        is_daily_mode = len(df) > 500

        daily_stats = {}
        monthly_stats = {}
        yearly_stats = {}
        sl_reasons = {}
        prevented_stats = {}
        setup_stats = {}
        trade_logs = []

        in_trade = False
        trade_type = None
        entry_price = 0.0
        sl_price = 0.0
        tp_price = 0.0
        entry_time = None
        entry_idx = None
        entry_setup = ""
        be_moved = False
        current_capital = INITIAL_CAPITAL

        def ensure_setup(name):
            if name not in setup_stats:
                setup_stats[name] = {
                    "कुल ट्रेड": 0,
                    "टारगेट हिट ✅": 0,
                    "SL हिट                     "SL प्रिवेंटेड 🛡️": 0,
                    "कुल PnL (₹)": 0.0,
                }

        def record_prevented(reason_name, c_date, m_key, y_key, setup_name):
            daily_stats[c_date]["SL प्रिवेंटेड 🛡️"] += 1
            monthly_stats[m_key]["SL प्रिवेंटेड 🛡️"] += 1
            yearly_stats[y_key]["SL प्रिवेंटेड 🛡️"] += 1
            prevented_stats[reason_name] = prevented_stats.get(reason_name, 0) + 1
            ensure_setup(setup_name)
            setup_stats[setup_name]["SL प्रिवेंटेड 🛡️"] += 1

        for i in range(20, len(data)):
            row = data.iloc[i]
            prev2 = data.iloc[i - 2]
            curr_idx = data.index[i]
            curr_time = curr_idx.strftime("%Y-%m-%d %H:%M")
            curr_date = row["trade_date"]
            month_key = row["month_key"]
            year_key = row["year_key"]
            curr_hour = int(row["hour"])
            candles_left = int(row["candles_left"])

            for stat_dict, key in [
                (daily_stats, curr_date),
                (monthly_stats, month_key),
                (yearly_stats, year_key),
            ]:
                if key not in stat_dict:
                    stat_dict[key] = {
                        "कुल ट्रेड": 0,
                        "टारगेट हिट ✅": 0,
                        "SL हिट ❌": 0,
                        "SL प्रिवेंटेड 🛡️": 0,
                        "कुल PnL (₹)": 0.0,
                    }

            open_p = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])
            vwap = float(row["vwap"])
            atr = max(float(row["atr"]), 0.05)
            adx = float(row["adx"])
            sh = float(row["swing_high"])
            sl_lvl = float(row["swing_low"])
            ema9 = float(row["ema_9"])
            ema20 = float(row["ema_20"])
            htf_bull = bool(row["htf_bull"])
            htf_bear = bool(row["htf_bear"])
            poc_lvl = float(row["rolling_poc"])

            fib_b50 = float(row["fib_bull_500"])
            fib_b618 = float(row["fib_bull_618"])
            fib_s50 = float(row["fib_bear_500"])
            fib_s618 = float(row["fib_bear_618"])

            candle_range = max(high - low, 1e-6)
            candle_body = abs(close - open_p)
            body_ratio = candle_body / candle_range

            if is_daily_mode or is_24h_market:
                is_force_exit_3pm = False
            else:
                is_force_exit_3pm = (curr_hour >= 15) or (candles_left == 0)

            if in_trade:
                trade_pnl = 0.0
                outcome_label = ""
                exit_price = 0.0

                if trade_type == "BUY":
                    if not be_moved and high >= entry_price + (0.40 * (tp_price - entry_price)):
                        sl_price = entry_price + (0.08 * atr)
                        be_moved = True

                    if low <= sl_price:
                        in_trade = False
                        exit_price = sl_price
                        trade_pnl = (exit_price - entry_price) * LOT_SIZE
                        outcome_label = "SL हिट ❌"

                        daily_stats[curr_date]["SL हिट ❌"] += 1
                        monthly_stats[month_key]["SL हिट ❌"] += 1
                        yearly_stats[year_key]["SL हिट ❌"] += 1
                        ensure_setup(entry_setup)
                        setup_stats[entry_setup]["SL हिट ❌"] += 1

                    elif high >= tp_price:
                        in_trade = False
                        exit_price = tp_price
                        trade_pnl = (exit_price - entry_price) * LOT_SIZE
                        outcome_label = "टारगेट हिट ✅"

                        daily_stats[curr_date]["टारगेट हिट ✅"] += 1
                        monthly_stats[month_key]["टारगेट हिट ✅"] += 1
                        yearly_stats[year_key]["टारगेट हिट ✅"] += 1
                        ensure_setup(entry_setup)
                        setup_stats[entry_setup]["टारगेट हिट ✅"] += 1

                    elif is_force_exit_3pm:
                        in_trade = False
                        exit_price = close
                        trade_pnl = (exit_price - entry_price) * LOT_SIZE
                        is_win = trade_pnl >= 0
                        outcome_label = "टारगेट हिट ✅" if is_win else "SL हिट ❌"

                        daily_stats[curr_date][outcome_label] += 1
                        monthly_stats[month_key][outcome_label] += 1
                        yearly_stats[year_key][outcome_label] += 1
                        ensure_setup(entry_setup)
                        setup_stats[entry_setup][outcome_label] += 1

                elif trade_type == "SELL":
                    if not be_moved and low <= entry_price - (0.40 * (entry_price - tp_price)):
                        sl_price = entry_price - (0.08 * atr)
                        be_moved = True

                    if high >= sl_price:
                        in_trade = False
                        exit_price = sl_price
                        trade_pnl = (entry_price - exit_price) * LOT_SIZE
                        outcome_label = "SL हिट ❌"

                        daily_stats[curr_date]["SL हिट ❌"] += 1
                        monthly_stats[month_key]["SL हिट ❌"] += 1
                        yearly_stats[year_key]["SL हिट ❌"] += 1
                        ensure_setup(entry_setup)
                        setup_stats[entry_setup]["SL हिट ❌"] += 1

                    elif low <= tp_price:
                        in_trade = False
                        exit_price = tp_price
                        trade_pnl = (entry_price - exit_price) * LOT_SIZE
                        outcome_label = "टारगेट हिट ✅"

                        daily_stats[curr_date]["टारगेट हिट ✅"] += 1
                        monthly_stats[month_key]["टारगेट हिट ✅"] += 1
                        yearly_stats[year_key]["टारगेट हिट ✅"] += 1
                        ensure_setup(entry_setup)
                        setup_stats[entry_setup]["टारगेट हिट ✅"] += 1

                    elif is_force_exit_3pm:
                        in_trade = False
                        exit_price = close
                        trade_pnl = (entry_price - exit_price) * LOT_SIZE
                        is_win = trade_pnl >= 0
                        outcome_label = "टारगेट हिट ✅" if is_win else "SL हिट ❌"

                        daily_stats[curr_date][outcome_label] += 1
                        monthly_stats[month_key][outcome_label] += 1
                        yearly_stats[year_key][outcome_label] += 1
                        ensure_setup(entry_setup)
                        setup_stats[entry_setup][outcome_label] += 1

                if not in_trade:
                    current_capital += trade_pnl
                    daily_stats[curr_date]["कुल PnL (₹)"] += trade_pnl
                    monthly_stats[month_key]["कुल PnL (₹)"] += trade_pnl
                    yearly_stats[year_key]["कुल PnL (₹)"] += trade_pnl
                    setup_stats[entry_setup]["कुल PnL (₹)"] += trade_pnl

                    trade_logs.append({
                        "एंट्री समय": entry_time,
                        "निकास समय": curr_time,
                        "दिशा": "BUY (खरीद)" if trade_type == "BUY" else "SELL (बिक्री)",
                        "एंट्री सेटअप": entry_setup,
                        "एंट्री भाव": round(entry_price, 2),
                        "निकास भाव": round(exit_price, 2),
                        "नतीजा": outcome_label,
                        "ट्रेड PnL (₹)": round(trade_pnl, 2),
                        "कुल कैपिटल (₹)": round(current_capital, 2),
                    })

            if not in_trade and not is_force_exit_3pm and not (candle_range > 2.1 * atr):
                sl_dist = atr * self.sl_mult
                tp_dist = atr * self.tp_mult
                trades_today = daily_stats[curr_date]["कुल ट्रेड"]

                bull_aligned = htf_bull and ((close >= vwap) or (close > ema9))
                bear_aligned = htf_bear and ((close <= vwap) or (close < ema9))

                is_before_2pm = is_daily_mode or is_24h_market or (curr_hour < 14)
                is_2to3_window = (not is_daily_mode) and (not is_24h_market) and (curr_hour == 14)

                if is_before_2pm and body_ratio >= 0.20:
                    if (low <= fib_b50) and (close >= fib_b618) and (close > open_p):
                        in_trade, trade_type = True, "BUY"
                        entry_setup = "📐 Fibonacci Golden Zone बाउंस (0.50-0.618)"
                    elif (high >= fib_s50) and (close <= fib_s618) and (close < open_p):
                        in_trade, trade_type = True, "SELL"
                        entry_setup = "📐 Fibonacci Golden Zone रिजेक्शन (0.50-0.618)"
                    elif (low <= poc_lvl) and (close > poc_lvl) and (close > open_p):
                        in_trade, trade_type = True, "BUY"
                        entry_setup = "📊 Volume Profile POC सपोर्ट बाउंस"
                    elif (high >= poc_lvl) and (close < poc_lvl) and (close < open_p):
                        in_trade, trade_type = True, "SELL"
                        entry_setup = "📊 Volume Profile POC रेजिस्टेंस रिजेक्शन"
                    elif bull_aligned and low < sl_lvl and close > open_p:
                        in_trade, trade_type = True, "BUY"
                        entry_setup = "1. लिक्विडिटी स्वीप (SSL Turtle Soup)"
                    elif bear_aligned and high > sh and close < open_p:
                        in_trade, trade_type = True, "SELL"
                        entry_setup = "1. लिक्विडिटी स्वीप (BSL Turtle Soup)"
                    elif bull_aligned and (low - float(prev2["high"])) >= (0.12 * atr):
                        in_trade, trade_type = True, "BUY"
                        entry_setup = "2. संस्थागत FVG गैप (Bullish FVG)"
                    elif bear_aligned and (float(prev2["low"]) - high) >= (0.12 * atr):
                        in_trade, trade_type = True, "SELL"
                        entry_setup = "2. संस्थागत FVG गैप (Bearish FVG)"
                    elif trades_today < self.min_daily_trades:
                        if bull_aligned and close > open_p:
                            in_trade, trade_type = True, "BUY"
                            entry_setup = "🚀 हाई-फ्रीक्वेंसी मोमेंटम (Bullish)"
                        elif bear_aligned and close < open_p:
                            in_trade, trade_type = True, "SELL"
                            entry_setup = "🚀 हाई-फ्रीक्वेंसी मोमेंटम (Bearish)"

                elif is_2to3_window and adx >= 14.0:
                    if bull_aligned and close > ema9 and ema9 > ema20:
                        in_trade, trade_type = True, "BUY"
                        entry_setup = "⚡ 2-3 PM स्ट्रॉन्ग स्कैल्प (Bullish)"
                        tp_dist = atr * 0.55
                        sl_dist = atr * 1.15
                    elif bear_aligned and close < ema9 and ema9 < ema20:
                        in_trade, trade_type = True, "SELL"
                        entry_setup = "⚡ 2-3 PM स्ट्रॉन्ग स्कैल्प (Bearish)"
                        tp_dist = atr * 0.55
                        sl_dist = atr * 1.15

                if in_trade:
                    daily_stats[curr_date]["कुल ट्रेड"] += 1
                    monthly_stats[month_key]["कुल ट्रेड"] += 1
                    yearly_stats[year_key]["कुल ट्रेड"] += 1
                    ensure_setup(entry_setup)
                    setup_stats[entry_setup]["कुल ट्रेड"] += 1

                    entry_price = close
                    entry_idx = curr_idx
                    entry_time = curr_time
                    be_moved = False

                    if trade_type == "BUY":
                        sl_price = min(entry_price - sl_dist, sl_lvl - (0.30 * atr))
                        tp_price = entry_price + tp_dist
                    else:
                        sl_price = max(entry_price + sl_dist, sh + (0.30 * atr))
                        tp_price = entry_price - tp_dist

        return (
            pd.DataFrame.from_dict(daily_stats, orient="index"),
            pd.DataFrame.from_dict(monthly_stats, orient="index"),
            pd.DataFrame.from_dict(yearly_stats, orient="index"),
            pd.Series(prevented_stats),
            pd.DataFrame.from_dict(setup_stats, orient="index"),
            pd.DataFrame(trade_logs),
        )


# Dashboard
st.title("🚀 Master Pro ICT (Multi-Year Backtester + 10k Capital)")

with st.sidebar:
    st.header("⚙️ इंजन सेटिंग्स")
    category = st.selectbox("मार्केट श्रेणी", list(MARKET_SYMBOLS.keys()))
    selected_name = st.selectbox("इंडेक्स / स्टॉक", list(MARKET_SYMBOLS[category].keys()))
    symbol = MARKET_SYMBOLS[category][selected_name]

    period_option = st.radio(
        "बैकटेस्ट अवधि (Period):",
        ["2 Years (2 साल)", "3 Years (3 साल)", "5 Years (5 साल)", "10 Years (10 साल)"],
        index=2,
    )
    candles_per_page = st.slider("चार्ट पर कैंडल्स", 50, 500, 150)

run_clicked = st.button("🚀 मास्टर बैकटेस्ट चलाएं", type="primary", use_container_width=True)

if run_clicked:
    st.session_state["master_run"] = True

if st.session_state.get("master_run", False):
    period_map = {
        "2 Years (2 साल)": "2y",
        "3 Years (3 साल)": "3y",
        "5 Years (5 साल)": "5y",
        "10 Years (10 साल)": "10y",
    }
    period = period_map.get(period_option, "5y")
    is_24h = ("-USD" in symbol) or ("=F" in symbol)

    with st.spinner("डेटा प्रोसेस हो रहा है..."):
        df = fetch_historical_data(symbol, period=period, interval="1d")

    if not df.empty and len(df) > 25:
        page_df = df.tail(candles_per_page)
        poc, vah, val = compute_volume_profile(page_df)
        fib_levels = compute_chart_fibonacci(page_df)

        engine = MasterCapitalEngine()
        daily_df, monthly_df, yearly_df, prevented_stats, setup_stats, logs_df = (
            engine.run_backtest(df, is_24h_market=is_24h)
        )

        st.success("✅ बैकटेस्ट पूरा हुआ!")

        # Net PnL Summary
        total_pnl = yearly_df["कुल PnL (₹)"].sum() if "कुल PnL (₹)" in yearly_df else 0
        final_capital = INITIAL_CAPITAL + total_pnl

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("अंतिम कैपिटल (₹)", f"₹{final_capital:,.2f}")
        c2.metric("कुल PnL (₹)", f"₹{total_pnl:,.2f}", delta_color="normal")
        c3.metric("कुल ट्रेड", int(yearly_df["कुल ट्रेड"].sum()))
        c4.metric("SL प्रिवेंटेड 🛡️", int(yearly_df["SL प्रिवेंटेड 🛡️"].sum()))

        st.divider()

        # Tabs for tables
        tab1, tab2, tab3, tab4 = st.tabs(["सालाना (Yearly)", "मासिक (Monthly)", "प्रतिदिन (Daily)", "ट्रेड लॉग्स (Trade Logs)"])

        with tab1:
            st.dataframe(yearly_df, use_container_width=True)
        with tab2:
            st.dataframe(monthly_df.iloc[::-1], use_container_width=True)
        with tab3:
            st.dataframe(daily_df.iloc[::-1], use_container_width=True)
        with tab4:
            st.dataframe(logs_df.iloc[::-1] if not logs_df.empty else pd.DataFrame(), use_container_width=True)

        st.divider()

        # Chart
        st.subheader(f"📈 {selected_name} प्राइस चार्ट विथ Volume Profile & Fibonacci")
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=page_df.index,
                    open=page_df["open"],
                    high=page_df["high"],
                    low=page_df["low"],
                    close=page_df["close"],
                    name=selected_name,
                )
            ]
        )
        fig.add_hline(y=poc, line_color="yellow", annotation_text=f"POC: {round(poc, 2)}")
        fig.add_hline(y=fib_levels["Fib 0.500 (Mid)"], line_color="lime", annotation_text="Fib 0.5")
        fig.add_hline(y=fib_levels["Fib 0.618 (Golden)"], line_color="magenta", annotation_text="Fib 0.618")

        fig.update_layout(xaxis_rangeslider_visible=False, height=500, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
