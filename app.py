
# app.py
# Streamlit Intraday Trading Dashboard
# ICT + SMC + Price Action + Multi-Timeframe Analysis
# Yahoo Finance data | Signal voting | Reversal Radar | Backtesting
# Research/paper-trading only. No live order execution.
# Candle-based estimates are NOT true footprint/order-flow data.

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Smart Intraday AI Dashboard",
    page_icon="📈",
    layout="wide"
)

# ---------------- CONFIG ----------------

DEFAULT_SYMBOL = "RELIANCE.NS"
TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "1d"]

st.title("📈 Smart Intraday AI Trading Dashboard")
st.caption(
    "ICT • Smart Money Concepts • Price Action • Multi-Timeframe • "
    "Signal Voting • Backtesting"
)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.header("Dashboard Settings")

    symbol = st.text_input(
        "Yahoo Finance Symbol",
        value=DEFAULT_SYMBOL
    ).strip().upper()

    interval = st.selectbox(
        "Main Timeframe",
        ["1m", "5m", "15m", "30m", "60m", "1d"],
        index=2
    )

    period_options = {
        "1m": ["1d", "5d", "7d"],
        "5m": ["5d", "1mo", "3mo"],
        "15m": ["5d", "1mo", "3mo"],
        "30m": ["5d", "1mo", "3mo"],
        "60m": ["5d", "1mo", "3mo", "6mo"],
        "1d": ["1mo", "3mo", "6mo", "1y", "2y", "5y"]
    }

    period = st.selectbox(
        "Historical Data Period",
        period_options[interval],
        index=min(1, len(period_options[interval]) - 1)
    )

    capital = st.number_input(
        "Paper Trading Capital (₹)",
        min_value=1000.0,
        value=10000.0,
        step=1000.0
    )

    risk_percent = st.slider(
        "Risk per Trade (%)",
        min_value=0.1,
        max_value=3.0,
        value=1.0,
        step=0.1
    )

    reward_risk = st.slider(
        "Reward / Risk Ratio",
        min_value=1.0,
        max_value=5.0,
        value=2.0,
        step=0.25
    )

    brokerage_percent = st.number_input(
        "Estimated Total Costs (%)",
        min_value=0.0,
        max_value=2.0,
        value=0.10,
        step=0.01
    )

    slippage_percent = st.number_input(
        "Estimated Slippage (%)",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01
    )

    swing_length = st.slider(
        "Swing Detection Length",
        min_value=2,
        max_value=10,
        value=3
    )

    run_button = st.button(
        "🔄 Load Data & Analyze",
        type="primary",
        use_container_width=True
    )

# ---------------- DATA DOWNLOAD ----------------

@st.cache_data(ttl=60, show_spinner=False)
def download_data(ticker, selected_period, selected_interval):
    data = yf.download(
        ticker,
        period=selected_period,
        interval=selected_interval,
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if data is None or data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.columns = [
        str(c).lower().replace(" ", "_")
        for c in data.columns
    ]

    required = ["open", "high", "low", "close", "volume"]

    if not all(c in data.columns for c in required):
        return pd.DataFrame()

    data = data[required].copy()
    data = data.dropna(subset=["open", "high", "low", "close"])
    data = data[~data.index.duplicated(keep="last")]
    data = data.sort_index()

    return data


# ---------------- INDICATORS ----------------

def calculate_indicators(df):
    df = df.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Moving averages
    df["ema_9"] = close.ewm(span=9, adjust=False).mean()
    df["ema_20"] = close.ewm(span=20, adjust=False).mean()
    df["ema_50"] = close.ewm(span=50, adjust=False).mean()
    df["ema_200"] = close.ewm(span=200, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(50)

    # MACD
    fast = close.ewm(span=12, adjust=False).mean()
    slow = close.ewm(span=26, adjust=False).mean()

    df["macd"] = fast - slow
    df["macd_signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # ATR
    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1/14,
        adjust=False
    ).mean()

    # ADX approximation
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move) & (up_move > 0),
            up_move,
            0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move,
            0
        ),
        index=df.index
    )

    atr_safe = df["atr"].replace(0, np.nan)

    plus_di = 100 * plus_dm.ewm(
        alpha=1/14,
        adjust=False
    ).mean() / atr_safe

    minus_di = 100 * minus_dm.ewm(
        alpha=1/14,
        adjust=False
    ).mean() / atr_safe

    dx = (
        (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    ) * 100

    df["adx"] = dx.ewm(
        alpha=1/14,
        adjust=False
    ).mean().fillna(0)

    # Bollinger Bands
    middle = close.rolling(20).mean()
    deviation = close.rolling(20).std()

    df["bb_mid"] = middle
    df["bb_upper"] = middle + 2 * deviation
    df["bb_lower"] = middle - 2 * deviation

    # VWAP approximation: session-independent cumulative VWAP
    typical = (high + low + close) / 3
    cumulative_volume = volume.cumsum().replace(0, np.nan)

    df["vwap"] = (
        (typical * volume).cumsum()
        / cumulative_volume
    )

    # Volume average and relative volume
    df["volume_sma"] = volume.rolling(20).mean()
    df["relative_volume"] = (
        volume / df["volume_sma"].replace(0, np.nan)
    )

    # Candle structure
    df["body"] = (close - df["open"]).abs()
    df["candle_range"] = (high - low).replace(0, np.nan)

    df["upper_wick"] = (
        high - df[["open", "close"]].max(axis=1)
    )

    df["lower_wick"] = (
        df[["open", "close"]].min(axis=1) - low
    )

    df["body_ratio"] = (
        df["body"] / df["candle_range"]
    ).fillna(0)

    return df.replace([np.inf, -np.inf], np.nan)


# ---------------- MARKET STRUCTURE ----------------

def detect_market_structure(df, length=3):
    df = df.copy()

    df["swing_high"] = np.nan
    df["swing_low"] = np.nan

    highs = df["high"].values
    lows = df["low"].values

    for i in range(length, len(df) - length):
        high_window = highs[i-length:i+length+1]
        low_window = lows[i-length:i+length+1]

        if highs[i] == np.max(high_window):
            df.iloc[
                i, df.columns.get_loc("swing_high")
            ] = highs[i]

        if lows[i] == np.min(low_window):
            df.iloc[
                i, df.columns.get_loc("swing_low")
            ] = lows[i]

    # Shift confirmation by the right-side swing length.
    # This avoids using a swing before it is confirmed.
    df["confirmed_swing_high"] = df["swing_high"].shift(length)
    df["confirmed_swing_low"] = df["swing_low"].shift(length)

    df["last_swing_high"] = (
        df["confirmed_swing_high"].ffill()
    )

    df["last_swing_low"] = (
        df["confirmed_swing_low"].ffill()
    )

    df["bos_bull"] = (
        df["close"] > df["last_swing_high"].shift(1)
    )

    df["bos_bear"] = (
        df["close"] < df["last_swing_low"].shift(1)
    )

    df["choch_bull"] = (
        df["bos_bull"]
        & (df["close"].shift(1) < df["ema_20"].shift(1))
    )

    df["choch_bear"] = (
        df["bos_bear"]
        & (df["close"].shift(1) > df["ema_20"].shift(1))
    )

    return df


# ---------------- ICT / SMC FEATURES ----------------

def add_ict_smc_features(df):
    df = df.copy()

    # Fair Value Gap approximation
    df["bullish_fvg"] = (
        df["low"] > df["high"].shift(2)
    )

    df["bearish_fvg"] = (
        df["high"] < df["low"].shift(2)
    )

    df["bull_fvg_low"] = np.where(
        df["bullish_fvg"],
        df["high"].shift(2),
        np.nan
    )

    df["bull_fvg_high"] = np.where(
        df["bullish_fvg"],
        df["low"],
        np.nan
    )

    df["bear_fvg_low"] = np.where(
        df["bearish_fvg"],
        df["high"],
        np.nan
    )

    df["bear_fvg_high"] = np.where(
        df["bearish_fvg"],
        df["low"].shift(2),
        np.nan
    )

    # Liquidity sweeps using prior rolling extremes
    prior_high = df["high"].rolling(20).max().shift(1)
    prior_low = df["low"].rolling(20).min().shift(1)

    df["buy_side_sweep"] = (
        (df["high"] > prior_high)
        & (df["close"] < prior_high)
    )

    df["sell_side_sweep"] = (
        (df["low"] < prior_low)
        & (df["close"] > prior_low)
    )

    # Displacement candle
    df["bull_displacement"] = (
        (df["close"] > df["open"])
        & (df["body_ratio"] > 0.65)
        & (df["body"] > df["atr"] * 0.8)
    )

    df["bear_displacement"] = (
        (df["close"] < df["open"])
        & (df["body_ratio"] > 0.65)
        & (df["body"] > df["atr"] * 0.8)
    )

    # Premium / discount approximation
    range_high = df["high"].rolling(50).max()
    range_low = df["low"].rolling(50).min()

    df["equilibrium"] = (range_high + range_low) / 2

    df["discount"] = df["close"] < df["equilibrium"]
    df["premium"] = df["close"] > df["equilibrium"]

    return df


# ---------------- PRICE ACTION ----------------

def add_price_action(df):
    df = df.copy()

    previous_high = df["high"].shift(1)
    previous_low = df["low"].shift(1)

    df["bull_engulfing"] = (
        (df["close"] > df["open"])
        & (df["close"].shift(1) < df["open"].shift(1))
        & (df["close"] >= df["open"].shift(1))
        & (df["open"] <= df["close"].shift(1))
    )

    df["bear_engulfing"] = (
        (df["close"] < df["open"])
        & (df["close"].shift(1) > df["open"].shift(1))
        & (df["close"] <= df["open"].shift(1))
        & (df["open"] >= df["close"].shift(1))
    )

    df["bull_inside_break"] = (
        (df["high"].shift(1) < df["high"].shift(2))
        & (df["low"].shift(1) > df["low"].shift(2))
        & (df["close"] > previous_high)
    )

    df["bear_inside_break"] = (
        (df["high"].shift(1) < df["high"].shift(2))
        & (df["low"].shift(1) > df["low"].shift(2))
        & (df["close"] < previous_low)
    )

    df["bull_pinbar"] = (
        (df["lower_wick"] > df["body"] * 2)
        & (df["upper_wick"] < df["body"])
        & (df["close"] > df["open"])
    )

    df["bear_pinbar"] = (
        (df["upper_wick"] > df["body"] * 2)
        & (df["lower_wick"] < df["body"])
        & (df["close"] < df["open"])
    )

    return df


# ---------------- SIGNAL ENGINE ----------------

def generate_signals(df):
    df = df.copy()

    # Directional votes
    bull_votes = pd.DataFrame(index=df.index)
    bear_votes = pd.DataFrame(index=df.index)

    bull_votes["EMA"] = df["ema_9"] > df["ema_20"]
    bear_votes["EMA"] = df["ema_9"] < df["ema_20"]

    bull_votes["TREND"] = df["close"] > df["ema_50"]
    bear_votes["TREND"] = df["close"] < df["ema_50"]

    bull_votes["MACD"] = df["macd"] > df["macd_signal"]
    bear_votes["MACD"] = df["macd"] < df["macd_signal"]

    bull_votes["RSI"] = (
        (df["rsi"] > 50) & (df["rsi"] < 75)
    )

    bear_votes["RSI"] = (
        (df["rsi"] < 50) & (df["rsi"] > 25)
    )

    bull_votes["VWAP"] = df["close"] > df["vwap"]
    bear_votes["VWAP"] = df["close"] < df["vwap"]

    bull_votes["BOS"] = df["bos_bull"].fillna(False)
    bear_votes["BOS"] = df["bos_bear"].fillna(False)

    bull_votes["FVG"] = df["bullish_fvg"].fillna(False)
    bear_votes["FVG"] = df["bearish_fvg"].fillna(False)

    bull_votes["LIQUIDITY"] = (
        df["sell_side_sweep"].fillna(False)
    )

    bear_votes["LIQUIDITY"] = (
        df["buy_side_sweep"].fillna(False)
    )

    bull_votes["DISPLACEMENT"] = (
        df["bull_displacement"].fillna(False)
    )

    bear_votes["DISPLACEMENT"] = (
        df["bear_displacement"].fillna(False)
    )

    bull_votes["PRICE_ACTION"] = (
        df["bull_engulfing"]
        | df["bull_pinbar"]
        | df["bull_inside_break"]
    ).fillna(False)

    bear_votes["PRICE_ACTION"] = (
        df["bear_engulfing"]
        | df["bear_pinbar"]
        | df["bear_inside_break"]
    ).fillna(False)

    bull_votes["VOLUME"] = (
        df["relative_volume"] > 1.2
    )

    bear_votes["VOLUME"] = (
        df["relative_volume"] > 1.2
    )

    bull_votes["DISCOUNT"] = df["discount"].fillna(False)
    bear_votes["PREMIUM"] = df["premium"].fillna(False)

    df["bull_votes"] = bull_votes.sum(axis=1)
    df["bear_votes"] = bear_votes.sum(axis=1)

    df["vote_difference"] = (
        df["bull_votes"] - df["bear_votes"]
    )

    # Signal threshold
    df["signal"] = "WAIT"

    df.loc[
        (df["bull_votes"] >= 8)
        & (df["vote_difference"] >= 3)
        & (df["adx"] >= 15),
        "signal"
    ] = "BUY"

    df.loc[
        (df["bear_votes"] >= 8)
        & (df["vote_difference"] <= -3)
        & (df["adx"] >= 15),
        "signal"
    ] = "SELL"

    return df


# ---------------- MULTI-TIMEFRAME ANALYSIS ----------------

def resample_ohlcv(df, rule):
    return df.resample(rule).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna()


def timeframe_bias(df):
    if len(df) < 55:
        return "INSUFFICIENT DATA"

    analyzed = calculate_indicators(df)
    last = analyzed.iloc[-1]

    if (
        last["close"] > last["ema_20"]
        and last["ema_20"] > last["ema_50"]
    ):
        return "BULLISH"

    if (
        last["close"] < last["ema_20"]
        and last["ema_20"] < last["ema_50"]
    ):
        return "BEARISH"

    return "SIDEWAYS"


# ---------------- POSITION SIZING ----------------

def calculate_trade_levels(df, capital, risk_percent, rr):
    last = df.iloc[-1]

    price = float(last["close"])
    atr = float(last["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    risk_amount = capital * risk_percent / 100

    stop_distance = max(
        atr * 1.5,
        price * 0.001
    )

    if last["signal"] == "BUY":
        entry = price
        stop = entry - stop_distance
        target = entry + stop_distance * rr

    elif last["signal"] == "SELL":
        entry = price
        stop = entry + stop_distance
        target = entry - stop_distance * rr

    else:
        return None

    risk_per_unit = abs(entry - stop)

    quantity_by_risk = int(
        risk_amount / risk_per_unit
    )

    quantity_by_capital = int(
        capital / entry
    )

    quantity = max(
        0,
        min(quantity_by_risk, quantity_by_capital)
    )

    return {
        "entry": entry,
        "stop": stop,
        "target": target,
        "quantity": quantity,
        "risk_amount": risk_amount,
        "risk_per_unit": risk_per_unit,
        "potential_reward": risk_per_unit * rr
    }


# ---------------- REVERSAL RADAR ----------------

def reversal_radar(df):
    last = df.iloc[-1]

    bullish_score = 0
    bearish_score = 0

    if last["rsi"] < 30:
        bullish_score += 2

    if last["rsi"] > 70:
        bearish_score += 2

    if last["bull_pinbar"] or last["bull_engulfing"]:
        bullish_score += 2

    if last["bear_pinbar"] or last["bear_engulfing"]:
        bearish_score += 2

    if last["sell_side_sweep"]:
        bullish_score += 2

    if last["buy_side_sweep"]:
        bearish_score += 2

    if last["macd_hist"] > 0:
        bullish_score += 1

    if last["macd_hist"] < 0:
        bearish_score += 1

    if last["choch_bull"]:
        bullish_score += 2

    if last["choch_bear"]:
        bearish_score += 2

    if bullish_score >= 5 and bullish_score > bearish_score:
        result = "POSSIBLE BULLISH REVERSAL"

    elif bearish_score >= 5 and bearish_score > bullish_score:
        result = "POSSIBLE BEARISH REVERSAL"

    else:
        result = "NO STRONG REVERSAL CONFIRMATION"

    return result, bullish_score, bearish_score


# ---------------- BACKTEST ENGINE ----------------

def run_backtest(
    df,
    capital,
    risk_percent,
    rr,
    cost_percent,
    slippage_percent
):
    """
    Signal is generated at candle close.
    Entry is at the NEXT candle open.
    Stop/target are fixed from the signal candle.
    If stop and target both touch in one candle,
    the conservative assumption is that stop is hit first.
    One position at a time. No leverage.
    """

    data = df.copy().dropna(
        subset=["signal", "atr", "open", "high", "low", "close"]
    )

    cash = float(capital)
    trades = []
    position = None

    cost_rate = (
        cost_percent + 2 * slippage_percent
    ) / 100

    for i in range(1, len(data)):
        row = data.iloc[i]
        previous = data.iloc[i - 1]

        # Manage an existing position first
        if position is not None:
            exit_price = None
            exit_reason = None

            if position["side"] == "BUY":
                stop_hit = row["low"] <= position["stop"]
                target_hit = row["high"] >= position["target"]

                if stop_hit:
                    exit_price = position["stop"]
                    exit_reason = "STOP"
                elif target_hit:
                    exit_price = position["target"]
                    exit_reason = "TARGET"

            else:
                stop_hit = row["high"] >= position["stop"]
                target_hit = row["low"] <= position["target"]

                if stop_hit:
                    exit_price = position["stop"]
                    exit_reason = "STOP"
                elif target_hit:
                    exit_price = position["target"]
                    exit_reason = "TARGET"

            if exit_price is not None:
                if position["side"] == "BUY":
                    gross = (
                        exit_price - position["entry"]
                    ) * position["quantity"]
                else:
                    gross = (
                        position["entry"] - exit_price
                    ) * position["quantity"]

                turnover = (
                    position["entry"] + exit_price
                ) * position["quantity"]

                costs = turnover * cost_rate
                net = gross - costs
                cash += net

                trades.append({
                    "Entry Time": position["time"],
                    "Exit Time": data.index[i],
                    "Side": position["side"],
                    "Entry": position["entry"],
                    "Exit": exit_price,
                    "Quantity": position["quantity"],
                    "Gross P&L": gross,
                    "Costs": costs,
                    "Net P&L": net,
                    "Reason": exit_reason,
                    "Capital": cash
                })

                position = None

        # Generate entry from previous completed candle signal
        if position is None and previous["signal"] in ["BUY", "SELL"]:
            side = previous["signal"]

            entry = float(row["open"])
            atr = float(previous["atr"])

            if not np.isfinite(atr) or atr <= 0 or entry <= 0:
                continue

            stop_distance = max(
                atr * 1.5,
                entry * 0.001
            )

            if side == "BUY":
                stop = entry - stop_distance
                target = entry + stop_distance * rr
            else:
                stop = entry + stop_distance
                target = entry - stop_distance * rr

            risk_budget = max(
                0,
                cash * risk_percent / 100
            )

            risk_per_unit = abs(entry - stop)

            qty_risk = int(
                risk_budget / risk_per_unit
            )

            qty_cash = int(cash / entry)

            quantity = max(
                0,
                min(qty_risk, qty_cash)
            )

            if quantity > 0:
                position = {
                    "side": side,
                    "entry": entry,
                    "stop": stop,
                    "target": target,
                    "quantity": quantity,
                    "time": data.index[i]
                }

    # Close any open trade at the final available close
    if position is not None:
        final_price = float(data.iloc[-1]["close"])

        if position["side"] == "BUY":
            gross = (
                final_price - position["entry"]
            ) * position["quantity"]
        else:
            gross = (
                position["entry"] - final_price
            ) * position["quantity"]

        turnover = (
            position["entry"] + final_price
        ) * position["quantity"]

        costs = turnover * cost_rate
        net = gross - costs
        cash += net

        trades.append({
            "Entry Time": position["time"],
            "Exit Time": data.index[-1],
            "Side": position["side"],
            "Entry": position["entry"],
            "Exit": final_price,
            "Quantity": position["quantity"],
            "Gross P&L": gross,
            "Costs": costs,
            "Net P&L": net,
            "Reason": "END OF DATA",
            "Capital": cash
        })

    return pd.DataFrame(trades)


# ---------------- CHART ----------------

def create_chart(df, symbol):
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ema_20"],
            name="EMA 20",
            line=dict(width=1)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ema_50"],
            name="EMA 50",
            line=dict(width=1)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["vwap"],
            name="VWAP",
            line=dict(width=1, dash="dot")
        )
    )

    buys = df[df["signal"] == "BUY"]
    sells = df[df["signal"] == "SELL"]

    fig.add_trace(
        go.Scatter(
            x=buys.index,
            y=buys["low"],
            mode="markers",
            name="BUY Signal",
            marker=dict(
                symbol="triangle-up",
                size=12,
                color="green"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sells.index,
            y=sells["high"],
            mode="markers",
            name="SELL Signal",
            marker=dict(
                symbol="triangle-down",
                size=12,
                color="red"
            )
        )
    )

    fig.update_layout(
        title=f"{symbol} Price & Signals",
        height=650,
        xaxis_rangeslider_visible=False,
        template="plotly_dark"
    )

    return fig


# ---------------- MAIN APP ----------------

if run_button:
    st.cache_data.clear()

try:
    with st.spinner("Downloading market data..."):
        raw = download_data(symbol, period, interval)

    if raw.empty:
        st.error(
            "Data नहीं मिला। Symbol, timeframe या Yahoo Finance availability जाँचें।"
        )
        st.stop()

    if len(raw) < 60:
        st.warning(
            "Analysis के लिए पर्याप्त candles उपलब्ध नहीं हैं। "
            "बड़ा historical period चुनें।"
        )
        st.stop()

    df = calculate_indicators(raw)
    df = detect_market_structure(df, swing_length)
    df = add_ict_smc_features(df)
    df = add_price_action(df)
    df = generate_signals(df)

    # ---------------- CURRENT MARKET ----------------

    last = df.iloc[-1]

    current_price = float(last["close"])
    current_signal = last["signal"]

    st.subheader(f"Market Overview: {symbol}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Latest Price",
        f"₹{current_price:,.2f}"
    )

    col2.metric(
        "RSI",
        f"{last['rsi']:.2f}"
    )

    col3.metric(
        "ADX",
        f"{last['adx']:.2f}"
    )

    col4.metric(
        "Relative Volume",
        f"{last['relative_volume']:.2f}x"
        if pd.notna(last["relative_volume"])
        else "N/A"
    )

    # ---------------- SIGNAL ----------------

    st.subheader("AI Signal Voting")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Bullish Votes",
        int(last["bull_votes"])
    )

    col2.metric(
        "Bearish Votes",
        int(last["bear_votes"])
    )

    col3.metric(
        "Final Signal",
        current_signal
    )

    if current_signal == "BUY":
        st.success("BUY setup detected — paper-trading analysis only.")

    elif current_signal == "SELL":
        st.error("SELL setup detected — paper-trading analysis only.")

    else:
        st.warning("WAIT — conditions are not sufficiently aligned.")

    # ---------------- TRADE PLAN ----------------

    st.subheader("Risk Management & Trade Plan")

    trade = calculate_trade_levels(
        df,
        capital,
        risk_percent,
        reward_risk
    )

    if trade:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Entry Reference",
            f"₹{trade['entry']:,.2f}"
        )

        c2.metric(
            "Stop Loss",
            f"₹{trade['stop']:,.2f}"
        )

        c3.metric(
            "Target",
            f"₹{trade['target']:,.2f}"
        )

        c4.metric(
            "Paper Quantity",
            trade["quantity"]
        )

        st.write(
            f"Estimated risk budget: ₹{trade['risk_amount']:,.2f}"
        )

        st.write(
            f"Estimated risk per unit: ₹{trade['risk_per_unit']:,.2f}"
        )

        st.write(
            f"Estimated reward before costs: "
            f"₹{trade['potential_reward'] * trade['quantity']:,.2f}"
        )

        if trade["quantity"] == 0:
            st.warning(
                "Available capital is insufficient for the calculated "
                "risk-based quantity."
            )

    else:
        st.info(
            "No active BUY/SELL setup. Trade levels are not generated."
        )

    # ---------------- REVERSAL RADAR ----------------

    st.subheader("Reversal Radar")

    reversal, bull_score, bear_score = reversal_radar(df)

    r1, r2, r3 = st.columns(3)

    r1.metric("Bullish Reversal Score", bull_score)
    r2.metric("Bearish Reversal Score", bear_score)
    r3.metric("Reversal Assessment", reversal)

    # ---------------- MULTI-TIMEFRAME ----------------

    st.subheader("Multi-Timeframe Bias")

    timeframe_map = {
        "5m": "5min",
        "15m": "15min",
        "30m": "30min",
        "60m": "60min",
        "1h": "60min",
        "1d": "1D"
    }

    mtf_results = []

    for label, rule in timeframe_map.items():
        try:
            higher_df = resample_ohlcv(raw, rule)

            if len(higher_df) >= 55:
                bias = timeframe_bias(higher_df)
            else:
                bias = "INSUFFICIENT DATA"

            mtf_results.append({
                "Timeframe": label,
                "Bias": bias,
                "Candles": len(higher_df)
            })

        except Exception:
            mtf_results.append({
                "Timeframe": label,
                "Bias": "UNAVAILABLE",
                "Candles": 0
            })

    st.dataframe(
        pd.DataFrame(mtf_results),
        use_container_width=True,
        hide_index=True
    )

    # ---------------- ICT / SMC STATUS ----------------

    st.subheader("ICT & Smart Money Concepts")

    smc1, smc2, smc3 = st.columns(3)

    smc1.metric(
        "Bullish FVG",
        "YES" if bool(last["bullish_fvg"]) else "NO"
    )

    smc2.metric(
        "Bearish FVG",
        "YES" if bool(last["bearish_fvg"]) else "NO"
    )

    smc3.metric(
        "Liquidity Sweep",
        "BUY-SIDE" if bool(last["buy_side_sweep"])
        else "SELL-SIDE" if bool(last["sell_side_sweep"])
        else "NONE"
    )

    st.write(
        "BOS:",
        "Bullish" if bool(last["bos_bull"])
        else "Bearish" if bool(last["bos_bear"])
        else "None"
    )

    st.write(
        "CHoCH:",
        "Bullish" if bool(last["choch_bull"])
        else "Bearish" if bool(last["choch_bear"])
        else "None"
    )

    st.write(
        "Market Location:",
        "Discount" if bool(last["discount"])
        else "Premium" if bool(last["premium"])
        else "Unknown"
    )

    st.caption(
        "FVG, BOS, CHoCH, liquidity sweep और premium/discount "
        "यहाँ OHLC candle-based approximations हैं। "
        "इन्हें verified institutional order-flow data न समझें।"
    )

    # ---------------- PRICE CHART ----------------

    st.subheader("Price Action Chart")

    chart_data = df.tail(300)

    st.plotly_chart(
        create_chart(chart_data, symbol),
        use_container_width=True
    )

    # ---------------- INDICATOR TABLE ----------------

    st.subheader("Indicator Details")

    indicator_columns = [
        "close",
        "ema_9",
        "ema_20",
        "ema_50",
        "ema_200",
        "rsi",
        "macd",
        "macd_signal",
        "adx",
        "atr",
        "vwap",
        "relative_volume",
        "bull_votes",
        "bear_votes",
        "signal"
    ]

    st.dataframe(
        df[indicator_columns].tail(30).round(3),
        use_container_width=True
    )

    # ---------------- BACKTEST ----------------

    st.subheader("Historical Paper Backtest")

    trades = run_backtest(
        df,
        capital,
        risk_percent,
        reward_risk,
        brokerage_percent,
        slippage_percent
    )

    if trades.empty:
        st.info(
            "Selected historical data में backtest के लिए "
            "कोई completed trade नहीं मिला।"
        )

    else:
        total_trades = len(trades)

        winners = int(
            (trades["Net P&L"] > 0).sum()
        )

        losers = int(
            (trades["Net P&L"] <= 0).sum()
        )

        win_rate = winners / total_trades * 100

        total_pnl = trades["Net P&L"].sum()

        ending_capital = capital + total_pnl

        gross_profit = trades.loc[
            trades["Net P&L"] > 0,
            "Net P&L"
        ].sum()

        gross_loss = abs(
            trades.loc[
                trades["Net P&L"] < 0,
                "Net P&L"
            ].sum()
        )

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.nan
        )

        b1, b2, b3, b4 = st.columns(4)

        b1.metric("Total Trades", total_trades)
        b2.metric("Win Rate", f"{win_rate:.2f}%")
        b3.metric("Net P&L", f"₹{total_pnl:,.2f}")
        b4.metric("Ending Capital", f"₹{ending_capital:,.2f}")

        b5, b6, b7 = st.columns(3)

        b5.metric("Winning Trades", winners)
        b6.metric("Losing Trades", losers)

        b7.metric(
            "Profit Factor",
            f"{profit_factor:.2f}"
            if np.isfinite(profit_factor)
            else "N/A"
        )

        trades["Equity"] = (
            capital + trades["Net P&L"].cumsum()
        )

        st.subheader("Backtest Equity Curve")

        equity_fig = go.Figure()

        equity_fig.add_trace(
            go.Scatter(
                x=trades["Exit Time"],
                y=trades["Equity"],
                mode="lines",
                name="Equity"
            )
        )

        equity_fig.update_layout(
            height=350,
            template="plotly_dark",
            title="Paper Backtest Equity"
        )

        st.plotly_chart(
            equity_fig,
            use_container_width=True
        )

        st.subheader("Trade History")

        st.dataframe(
            trades.round(2),
            use_container_width=True,
            hide_index=True
        )

        csv = trades.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Backtest CSV",
            data=csv,
            file_name=f"{symbol}_backtest.csv",
            mime="text/csv"
        )

    # ---------------- DATA DOWNLOAD ----------------

    st.subheader("Historical Data")

    st.download_button(
        "Download Historical OHLCV CSV",
        data=raw.to_csv().encode("utf-8"),
        file_name=f"{symbol}_historical_data.csv",
        mime="text/csv"
    )

    st.caption(
        f"Last available candle: {df.index[-1]} | "
        f"Data source: Yahoo Finance | "
        f"Fetched at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

except Exception as error:
    st.error(f"Dashboard error: {error}")
    st.exception(error)


# ---------------- IMPORTANT LIMITATIONS ----------------

st.divider()

st.caption(
    "IMPORTANT: यह research और paper-trading dashboard है। "
    "Yahoo Finance data delayed, incomplete या unavailable हो सकता है। "
    "Intraday history और intervals पर provider restrictions लागू होती हैं। "
    "यह code live trading या guaranteed accuracy/profitability प्रदान नहीं करता। "
    "Backtest में वास्तविक exchange charges, taxes, market impact, "
    "partial fills और सभी execution conditions पूरी तरह simulate नहीं होते। "
    "Live trading से पहले independent validation, out-of-sample testing "
    "और broker/exchange data verification आवश्यक है।"
)
