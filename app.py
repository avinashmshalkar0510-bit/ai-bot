
# app.py
# MASTER PRO ICT + SMC + PRICE ACTION DASHBOARD
# Streamlit | Hindi Mobile Dashboard | Yahoo Finance
# Backtesting: 60 Days to 10 Years
# Paper Trading / Research Only - No Live Order Execution

import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Master Pro AI Trading Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    padding-left: 1rem;
    padding-right: 1rem;
}
.metric-card {
    border: 1px solid rgba(128,128,128,.35);
    border-radius: 10px;
    padding: 12px;
}
.small-note {
    font-size: 12px;
    opacity: .8;
}
div[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,.25);
    padding: 9px;
    border-radius: 9px;
}
@media (max-width: 700px) {
    .block-container {
        padding-left: .65rem;
        padding-right: .65rem;
    }
    h1 {font-size: 1.55rem !important;}
    h2 {font-size: 1.25rem !important;}
    h3 {font-size: 1.05rem !important;}
}
</style>
""", unsafe_allow_html=True)

st.title("📈 Master Pro ICT + SMC Trading Dashboard")
st.caption(
    "हिंदी मोबाइल डैशबोर्ड | Price Action | ICT | SMC | MTF | "
    "Risk Management | Historical Backtesting"
)


# ============================================================
# DEFAULT SETTINGS
# ============================================================

INITIAL_CAPITAL = 10000.0
DEFAULT_RISK_PCT = 1.0

MAX_DAILY_TRADES = 5
MAX_DAILY_LOSS_PCT = 2.0
MAX_CONSECUTIVE_LOSSES = 3

MAX_EXPOSURE_MULTIPLE = 1.0

# Estimated costs. Replace with actual broker/exchange charges.
SLIPPAGE_BPS = 5.0
CHARGES_BPS_PER_SIDE = 3.0
TAXES_BPS_PER_SIDE = 0.0

RISK_MIN_ATR = 1.2
RISK_MAX_ATR = 2.6

PARTIAL_BOOKING_PCT = 50.0
TARGET1_R = 1.0
FINAL_TARGET_R = 2.0

TIME_EXIT_BARS = 20

MARKET_SYMBOLS = {
    "NSE Indices": {
        "Nifty 50": "^NSEI",
        "Bank Nifty": "^NSEBANK",
        "Nifty IT": "^CNXIT",
        "Nifty Auto": "^CNXAUTO",
        "Nifty Pharma": "^CNXPHARMA",
        "Nifty FMCG": "^CNXFMCG",
        "Nifty Metal": "^CNXMETAL",
    },
    "BSE Indices": {
        "BSE Sensex": "^BSESN",
    },
    "Indian Stocks": {
        "Reliance": "RELIANCE.NS",
        "TCS": "TCS.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS",
        "ITC": "ITC.NS",
        "Infosys": "INFY.NS",
        "SBIN": "SBIN.NS",
        "Larsen & Toubro": "LT.NS",
    },
}

PERIOD_MAP = {
    "60 दिन": "60d",
    "90 दिन": "90d",
    "1 वर्ष": "1y",
    "2 वर्ष": "2y",
    "3 वर्ष": "3y",
    "5 वर्ष": "5y",
    "10 वर्ष": "10y",
}

INTERVAL_MAP = {
    "5 मिनट": "5m",
    "15 मिनट": "15m",
    "30 मिनट": "30m",
    "1 घंटा": "1h",
    "1 दिन": "1d",
}


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("⚙️ Dashboard Settings")

    category = st.selectbox(
        "Market Category",
        list(MARKET_SYMBOLS.keys())
    )

    instrument = st.selectbox(
        "Instrument",
        list(MARKET_SYMBOLS[category].keys())
    )

    symbol = MARKET_SYMBOLS[category][instrument]

    st.divider()
    st.subheader("Backtesting Settings")

    period_label = st.selectbox(
        "Backtest Historical Period",
        list(PERIOD_MAP.keys()),
        index=2
    )

    interval_label = st.selectbox(
        "Chart / Trading Timeframe",
        list(INTERVAL_MAP.keys()),
        index=1
    )

    interval = INTERVAL_MAP[interval_label]
    period = PERIOD_MAP[period_label]

    st.divider()
    st.subheader("Capital & Risk")

    capital = st.number_input(
        "शुरुआती पूँजी (₹)",
        min_value=1000.0,
        max_value=100000000.0,
        value=INITIAL_CAPITAL,
        step=1000.0
    )

    risk_pct = st.slider(
        "प्रति ट्रेड जोखिम (%)",
        0.1, 3.0, DEFAULT_RISK_PCT, 0.1
    )

    max_rupee_risk = st.number_input(
        "प्रति ट्रेड अधिकतम जोखिम (₹)",
        min_value=10.0,
        value=100.0,
        step=10.0
    )

    daily_loss_pct = st.slider(
        "अधिकतम दैनिक नुकसान (%)",
        0.5, 5.0, MAX_DAILY_LOSS_PCT, 0.5
    )

    daily_trade_limit = st.slider(
        "अधिकतम दैनिक ट्रेड",
        1, 20, MAX_DAILY_TRADES
    )

    consecutive_loss_limit = st.slider(
        "लगातार नुकसान की सीमा",
        1, 10, MAX_CONSECUTIVE_LOSSES
    )

    st.divider()
    st.subheader("Trade Management")

    target1_r = st.slider(
        "Target 1 (R)",
        0.5, 2.0, TARGET1_R, 0.25
    )

    final_target_r = st.slider(
        "Final Target (R)",
        1.0, 5.0, FINAL_TARGET_R, 0.25
    )

    partial_pct = st.slider(
        "Target 1 पर Partial Booking (%)",
        10, 90, int(PARTIAL_BOOKING_PCT), 5
    )

    time_exit_bars = st.slider(
        "अधिकतम ट्रेड अवधि (Candles)",
        2, 100, TIME_EXIT_BARS
    )

    st.divider()
    st.subheader("Estimated Trading Costs")

    slippage_bps = st.number_input(
        "Slippage (Basis Points)",
        0.0, 100.0, SLIPPAGE_BPS, 1.0
    )

    charges_bps = st.number_input(
        "Brokerage / Charges per side (BPS)",
        0.0, 100.0, CHARGES_BPS_PER_SIDE, 1.0
    )

    taxes_bps = st.number_input(
        "Other Taxes per side (BPS)",
        0.0, 100.0, TAXES_BPS_PER_SIDE, 1.0
    )

    run_button = st.button(
        "🚀 डेटा डाउनलोड और विश्लेषण",
        type="primary",
        use_container_width=True
    )

    st.caption(
        "लंबे इतिहास के लिए Yahoo Finance का Daily Data इस्तेमाल होगा। "
        "Intraday इतिहास की provider limits लागू होंगी।"
    )


# ============================================================
# DATA DOWNLOAD
# ============================================================

def resolve_period_interval(selected_period, selected_interval):
    note = ""

    if selected_interval in ("5m", "15m", "30m"):
        if selected_period != "60d":
            note = (
                f"{selected_interval} के लिए Yahoo Finance की "
                "historical intraday सीमा के कारण 60 दिन का डेटा लिया गया।"
            )
            return "60d", selected_interval, note

    if selected_interval == "1h":
        if selected_period in ("3y", "5y", "10y"):
            note = (
                "लंबे historical backtest के लिए 1h के स्थान पर "
                "Daily data इस्तेमाल किया गया।"
            )
            return selected_period, "1d", note

    return selected_period, selected_interval, note


def normalize_yf_columns(raw, ticker):
    if raw is None or raw.empty:
        return pd.DataFrame()

    data = raw.copy()

    if isinstance(data.columns, pd.MultiIndex):
        selected = None

        for level in range(data.columns.nlevels):
            values = data.columns.get_level_values(level)

            if ticker in values:
                selected = data.xs(
                    ticker,
                    axis=1,
                    level=level
                )
                break

        if selected is not None:
            data = selected
        else:
            data.columns = [
                "_".join(
                    str(x) for x in col if str(x) != ""
                )
                for col in data.columns
            ]

    data.columns = [
        str(c).lower().strip()
        for c in data.columns
    ]

    rename = {}

    for col in data.columns:
        if col.startswith("open"):
            rename[col] = "open"
        elif col.startswith("high"):
            rename[col] = "high"
        elif col.startswith("low"):
            rename[col] = "low"
        elif col.startswith("close"):
            rename[col] = "close"
        elif col.startswith("volume"):
            rename[col] = "volume"

    data = data.rename(columns=rename)

    required = ["open", "high", "low", "close"]

    if not all(c in data.columns for c in required):
        return pd.DataFrame()

    if "volume" not in data.columns:
        data["volume"] = 0.0

    for col in required + ["volume"]:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data[required + ["volume"]]
    data = data[~data.index.duplicated(keep="last")]
    data = data.sort_index()
    data = data.dropna(subset=required)

    if getattr(data.index, "tz", None) is not None:
        data.index = data.index.tz_convert(
            "Asia/Kolkata"
        ).tz_localize(None)

    data = data[
        (data["high"] >= data["low"])
        & (data["high"] >= data["open"])
        & (data["high"] >= data["close"])
        & (data["low"] <= data["open"])
        & (data["low"] <= data["close"])
    ]

    return data


@st.cache_data(ttl=900, show_spinner=False)
def fetch_data(ticker, selected_period, selected_interval):
    effective_period, effective_interval, note = (
        resolve_period_interval(
            selected_period,
            selected_interval
        )
    )

    try:
        raw = yf.download(
            ticker,
            period=effective_period,
            interval=effective_interval,
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=30
        )

        data = normalize_yf_columns(raw, ticker)

        return data, note, effective_period, effective_interval

    except Exception as exc:
        return (
            pd.DataFrame(),
            f"डेटा डाउनलोड त्रुटि: {exc}",
            effective_period,
            effective_interval
        )


# ============================================================
# INDICATORS
# ============================================================

def compute_indicators(df):
    data = df.copy().sort_index()

    o = data["open"]
    h = data["high"]
    l = data["low"]
    c = data["close"]
    v = data["volume"].fillna(0).clip(lower=0)

    data["trade_date"] = data.index.date

    for p in [9, 20, 21, 34, 50, 100, 200]:
        data[f"ema_{p}"] = c.ewm(
            span=p,
            adjust=False
        ).mean()

    data["sma_20"] = c.rolling(20).mean()
    data["sma_50"] = c.rolling(50).mean()

    # RSI Wilder-style smoothing
    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["rsi_14"] = 100 - (100 / (1 + rs))
    data.loc[avg_loss == 0, "rsi_14"] = 100
    data.loc[avg_gain == 0, "rsi_14"] = 0

    # MACD
    fast = c.ewm(span=12, adjust=False).mean()
    slow = c.ewm(span=26, adjust=False).mean()

    data["macd"] = fast - slow
    data["macd_signal"] = data["macd"].ewm(
        span=9,
        adjust=False
    ).mean()

    data["macd_hist"] = (
        data["macd"] - data["macd_signal"]
    )

    # ATR
    prev_close = c.shift(1)

    tr = pd.concat(
        [
            h - l,
            (h - prev_close).abs(),
            (l - prev_close).abs()
        ],
        axis=1
    ).max(axis=1)

    data["true_range"] = tr

    data["atr_14"] = tr.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    # ADX
    up = h.diff()
    down = -l.diff()

    plus_dm = pd.Series(
        np.where(
            (up > down) & (up > 0),
            up,
            0.0
        ),
        index=data.index
    )

    minus_dm = pd.Series(
        np.where(
            (down > up) & (down > 0),
            down,
            0.0
        ),
        index=data.index
    )

    atr_safe = data["atr_14"].replace(0, np.nan)

    plus_di = (
        100 * plus_dm.ewm(
            alpha=1/14,
            adjust=False
        ).mean() / atr_safe
    )

    minus_di = (
        100 * minus_dm.ewm(
            alpha=1/14,
            adjust=False
        ).mean() / atr_safe
    )

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )

    data["plus_di"] = plus_di
    data["minus_di"] = minus_di

    data["adx"] = dx.ewm(
        alpha=1/14,
        adjust=False
    ).mean()

    # Bollinger Bands
    data["bb_mid"] = c.rolling(20).mean()
    std = c.rolling(20).std()

    data["bb_upper"] = data["bb_mid"] + 2 * std
    data["bb_lower"] = data["bb_mid"] - 2 * std

    # Stochastic
    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()

    data["stoch_k"] = (
        100 * (c - low14)
        / (high14 - low14).replace(0, np.nan)
    )

    data["stoch_d"] = data["stoch_k"].rolling(3).mean()

    # Volume
    data["vol_sma_20"] = v.rolling(20).mean()

    data["relative_volume"] = (
        v / data["vol_sma_20"].replace(0, np.nan)
    )

    data["vol_spike"] = (
        (v > 1.6 * data["vol_sma_20"])
        & (data["vol_sma_20"] > 0)
    ).fillna(False)

    # Session VWAP; reset each calendar date
    typical = (h + l + c) / 3

    pv = typical * v

    cumulative_pv = pv.groupby(data["trade_date"]).cumsum()
    cumulative_volume = v.groupby(data["trade_date"]).cumsum()

    data["vwap"] = (
        cumulative_pv
        / cumulative_volume.replace(0, np.nan)
    )

    # Candle anatomy
    candle_range = (h - l).replace(0, np.nan)

    data["body"] = (c - o).abs()
    data["body_ratio"] = (
        data["body"] / candle_range
    ).fillna(0)

    data["upper_wick"] = (
        h - pd.concat([o, c], axis=1).max(axis=1)
    )

    data["lower_wick"] = (
        pd.concat([o, c], axis=1).min(axis=1) - l
    )

    data["bull_confirm_candle"] = (
        (c > o)
        & (data["body_ratio"] >= 0.45)
    ).fillna(False)

    data["bear_confirm_candle"] = (
        (c < o)
        & (data["body_ratio"] >= 0.45)
    ).fillna(False)

    data["bull_engulfing"] = (
        (c > o)
        & (c.shift(1) < o.shift(1))
        & (c >= o.shift(1))
        & (o <= c.shift(1))
    ).fillna(False)

    data["bear_engulfing"] = (
        (c < o)
        & (c.shift(1) > o.shift(1))
        & (c <= o.shift(1))
        & (o >= c.shift(1))
    ).fillna(False)

    data["bull_pinbar"] = (
        (data["lower_wick"] > data["body"] * 2)
        & (data["upper_wick"] < data["body"])
        & (c > o)
    ).fillna(False)

    data["bear_pinbar"] = (
        (data["upper_wick"] > data["body"] * 2)
        & (data["lower_wick"] < data["body"])
        & (c < o)
    ).fillna(False)

    # Previous completed rolling swing levels
    data["swing_high"] = h.rolling(10).max().shift(1)
    data["swing_low"] = l.rolling(10).min().shift(1)

    # Liquidity sweeps
    data["bull_liq_sweep"] = (
        (l < data["swing_low"])
        & (c > data["swing_low"])
    ).fillna(False)

    data["bear_liq_sweep"] = (
        (h > data["swing_high"])
        & (c < data["swing_high"])
    ).fillna(False)

    # FVG
    data["bull_fvg"] = (
        l > h.shift(2)
    ).fillna(False)

    data["bear_fvg"] = (
        h < l.shift(2)
    ).fillna(False)

    # Displacement
    data["bull_displacement"] = (
        (c > o)
        & (data["body"] > data["atr_14"] * 0.8)
    ).fillna(False)

    data["bear_displacement"] = (
        (c < o)
        & (data["body"] > data["atr_14"] * 0.8)
    ).fillna(False)

    # OB approximation: prior opposite candle followed by displacement
    data["bull_ob"] = (
        (c.shift(1) < o.shift(1))
        & data["bull_displacement"]
    ).fillna(False)

    data["bear_ob"] = (
        (c.shift(1) > o.shift(1))
        & data["bear_displacement"]
    ).fillna(False)

    # MSS / BOS approximation
    data["bull_mss"] = (
        c > data["swing_high"]
    ).fillna(False)

    data["bear_mss"] = (
        c < data["swing_low"]
    ).fillna(False)

    # Premium / Discount
    range_high = h.rolling(25).max()
    range_low = l.rolling(25).min()
    equilibrium = (range_high + range_low) / 2

    data["equilibrium"] = equilibrium
    data["in_discount"] = (c < equilibrium).fillna(False)
    data["in_premium"] = (c > equilibrium).fillna(False)

    # Volatility
    data["extreme_volatility"] = (
        (h - l) > 2.8 * data["atr_14"]
    ).fillna(False)

    data["range_spike"] = (
        (h - l) > 1.6 * data["atr_14"]
    ).fillna(False)

    # OHLCV-only candle location proxy.
    # This is NOT real bid/ask footprint or true delta.
    buy_location = (c - l) / candle_range
    sell_location = (h - c) / candle_range

    data["tick_delta_proxy"] = (
        (buy_location - sell_location) * v
    )

    data["vol_imbalance_bull"] = (
        (buy_location > 0.62)
        & (data["relative_volume"] > 1.1)
    ).fillna(False)

    data["vol_imbalance_bear"] = (
        (sell_location > 0.62)
        & (data["relative_volume"] > 1.1)
    ).fillna(False)

    # Rolling highest-volume candle close: NOT true Volume Profile POC.
    data["vp_poc_proxy"] = np.nan

    for i in range(29, len(data)):
        volumes = v.iloc[i-29:i+1]

        if volumes.sum() > 0:
            idx = volumes.idxmax()
            data.iloc[
                i,
                data.columns.get_loc("vp_poc_proxy")
            ] = c.loc[idx]

    return data


# ============================================================
# MULTI-TIMEFRAME BIAS WITHOUT FUTURE DATA
# ============================================================

def make_mtf_bias(df, rule):
    """
    Higher timeframe candle is labelled at its closing boundary.
    merge_asof only exposes a completed higher-timeframe candle.
    """

    higher = df.resample(
        rule,
        closed="right",
        label="right"
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna()

    if len(higher) < 55:
        return pd.Series(
            "NEUTRAL",
            index=df.index
        )

    ema20 = higher["close"].ewm(
        span=20,
        adjust=False
    ).mean()

    ema50 = higher["close"].ewm(
        span=50,
        adjust=False
    ).mean()

    higher_bias = np.select(
        [
            (higher["close"] > ema20)
            & (ema20 > ema50),

            (higher["close"] < ema20)
            & (ema20 < ema50)
        ],
        ["BULLISH", "BEARISH"],
        default="NEUTRAL"
    )

    bias_frame = pd.DataFrame({
        "time": higher.index,
        "bias": higher_bias
    }).sort_values("time")

    left = pd.DataFrame({
        "time": df.index
    }).sort_values("time")

    merged = pd.merge_asof(
        left,
        bias_frame,
        on="time",
        direction="backward",
        allow_exact_matches=True
    )

    return pd.Series(
        merged["bias"].fillna("NEUTRAL").values,
        index=df.index
    )


def add_mtf_columns(df, interval):
    data = df.copy()

    if interval in ("5m", "15m"):
        rule = "1h"
    elif interval in ("30m", "1h"):
        rule = "1D"
    else:
        rule = "1W"

    data["mtf_bias"] = make_mtf_bias(data, rule)

    return data


# ============================================================
# INDICATOR VOTING
# ============================================================

def indicator_votes(row):
    buy = 0
    sell = 0
    reasons_buy = []
    reasons_sell = []

    # Trend family
    trend = []

    for key in ["ema_20", "ema_50", "ema_200"]:
        value = row.get(key, np.nan)

        if pd.notna(value):
            trend.append(
                1 if row["close"] > value else -1
            )

    if trend:
        score = sum(trend)

        if score > 0:
            buy += 3
            reasons_buy.append(
                "कीमत EMA ट्रेंड के ऊपर है"
            )
        elif score < 0:
            sell += 3
            reasons_sell.append(
                "कीमत EMA ट्रेंड के नीचे है"
            )

    # Momentum family
    momentum = 0

    if pd.notna(row.get("rsi_14")):
        if row["rsi_14"] > 52:
            momentum += 1
        elif row["rsi_14"] < 48:
            momentum -= 1

    if (
        pd.notna(row.get("macd"))
        and pd.notna(row.get("macd_signal"))
    ):
        if row["macd"] > row["macd_signal"]:
            momentum += 1
        else:
            momentum -= 1

    if momentum > 0:
        buy += 2
        reasons_buy.append(
            "RSI और MACD में सकारात्मक Momentum"
        )
    elif momentum < 0:
        sell += 2
        reasons_sell.append(
            "RSI और MACD में नकारात्मक Momentum"
        )

    # ADX directional family
    if (
        pd.notna(row.get("adx"))
        and row["adx"] >= 18
    ):
        if row["plus_di"] > row["minus_di"]:
            buy += 2
            reasons_buy.append(
                "ADX के साथ खरीदारों का Directional दबाव"
            )
        elif row["minus_di"] > row["plus_di"]:
            sell += 2
            reasons_sell.append(
                "ADX के साथ विक्रेताओं का Directional दबाव"
            )

    # VWAP
    if pd.notna(row.get("vwap")):
        if row["close"] > row["vwap"]:
            buy += 1
            reasons_buy.append(
                "कीमत Session VWAP के ऊपर"
            )
        elif row["close"] < row["vwap"]:
            sell += 1
            reasons_sell.append(
                "कीमत Session VWAP के नीचे"
            )

    # Volume family
    if bool(row.get("vol_spike", False)):
        if row["close"] > row["open"]:
            buy += 1
            reasons_buy.append(
                "तेज Volume के साथ सकारात्मक Candle"
            )
        elif row["close"] < row["open"]:
            sell += 1
            reasons_sell.append(
                "तेज Volume के साथ नकारात्मक Candle"
            )

    # Stochastic
    if (
        pd.notna(row.get("stoch_k"))
        and pd.notna(row.get("stoch_d"))
    ):
        if (
            row["stoch_k"] > row["stoch_d"]
            and row["stoch_k"] < 80
        ):
            buy += 1
            reasons_buy.append(
                "Stochastic Momentum ऊपर"
            )
        elif (
            row["stoch_k"] < row["stoch_d"]
            and row["stoch_k"] > 20
        ):
            sell += 1
            reasons_sell.append(
                "Stochastic Momentum नीचे"
            )

    return buy, sell, reasons_buy, reasons_sell


# ============================================================
# ICT / SMC MODULE
# ============================================================

def smc_ict_analysis(row):
    bull = 0
    bear = 0
    bull_reasons = []
    bear_reasons = []

    bull_checks = [
        ("bull_liq_sweep", 2, "नीचे की Liquidity Sweep का संकेत"),
        ("bull_fvg", 1, "Bullish Fair Value Gap"),
        ("bull_ob", 2, "Bullish Order Block का अनुमान"),
        ("bull_mss", 2, "Bullish Market Structure Break"),
        ("bull_displacement", 1, "Bullish Displacement Candle"),
        ("vol_imbalance_bull", 1, "Candle-based Buying Pressure")
    ]

    bear_checks = [
        ("bear_liq_sweep", 2, "ऊपर की Liquidity Sweep का संकेत"),
        ("bear_fvg", 1, "Bearish Fair Value Gap"),
        ("bear_ob", 2, "Bearish Order Block का अनुमान"),
        ("bear_mss", 2, "Bearish Market Structure Break"),
        ("bear_displacement", 1, "Bearish Displacement Candle"),
        ("vol_imbalance_bear", 1, "Candle-based Selling Pressure")
    ]

    for key, weight, reason in bull_checks:
        if bool(row.get(key, False)):
            bull += weight
            bull_reasons.append(reason)

    for key, weight, reason in bear_checks:
        if bool(row.get(key, False)):
            bear += weight
            bear_reasons.append(reason)

    return (
        bull >= 2,
        bear >= 2,
        bull_reasons,
        bear_reasons
    )


# ============================================================
# PRICE ACTION MODULE
# ============================================================

def price_action_analysis(row, previous):
    bull = False
    bear = False
    bull_reasons = []
    bear_reasons = []

    if bool(row.get("bull_engulfing", False)):
        bull = True
        bull_reasons.append(
            "Bullish Engulfing Candle"
        )

    if bool(row.get("bear_engulfing", False)):
        bear = True
        bear_reasons.append(
            "Bearish Engulfing Candle"
        )

    if bool(row.get("bull_pinbar", False)):
        bull = True
        bull_reasons.append(
            "Bullish Pin Bar"
        )

    if bool(row.get("bear_pinbar", False)):
        bear = True
        bear_reasons.append(
            "Bearish Pin Bar"
        )

    if (
        bool(row.get("bull_confirm_candle", False))
        and row["close"] > previous["high"]
    ):
        bull = True
        bull_reasons.append(
            "पिछली Candle के High के ऊपर Bullish Break"
        )

    if (
        bool(row.get("bear_confirm_candle", False))
        and row["close"] < previous["low"]
    ):
        bear = True
        bear_reasons.append(
            "पिछली Candle के Low के नीचे Bearish Break"
        )

    return bull, bear, bull_reasons, bear_reasons


# ============================================================
# REVERSAL DETECTION
# ============================================================

def detect_reversal(row, direction):
    if direction == "BUY":
        checks = [
            (
                bool(row.get("bear_mss", False)),
                "Bearish Market Structure Shift"
            ),
            (
                bool(row.get("bear_liq_sweep", False)),
                "ऊपर की Liquidity Sweep"
            ),
            (
                bool(row.get("bear_engulfing", False)),
                "Bearish Engulfing"
            ),
            (
                bool(row.get("vol_imbalance_bear", False)),
                "Candle-based Selling Pressure"
            ),
        ]
    else:
        checks = [
            (
                bool(row.get("bull_mss", False)),
                "Bullish Market Structure Shift"
            ),
            (
                bool(row.get("bull_liq_sweep", False)),
                "नीचे की Liquidity Sweep"
            ),
            (
                bool(row.get("bull_engulfing", False)),
                "Bullish Engulfing"
            ),
            (
                bool(row.get("vol_imbalance_bull", False)),
                "Candle-based Buying Pressure"
            ),
        ]

    reasons = [
        reason for passed, reason in checks if passed
    ]

    return len(reasons) >= 2, reasons


# ============================================================
# SIGNAL GENERATION
# ============================================================

def generate_signal_frame(df):
    data = df.copy()

    data["signal"] = "WAIT"
    data["buy_votes"] = 0
    data["sell_votes"] = 0
    data["signal_reason"] = ""
    data["signal_reasons"] = ""

    for i in range(1, len(data)):
        row = data.iloc[i]
        previous = data.iloc[i - 1]

        if (
            pd.isna(row["atr_14"])
            or pd.isna(row["ema_50"])
            or pd.isna(row["rsi_14"])
        ):
            continue

        if bool(row["extreme_volatility"]):
            data.iloc[
                i, data.columns.get_loc("signal_reason")
            ] = "अत्यधिक Volatility: जोखिम के कारण ट्रेड रोका गया"
            continue

        buy_votes, sell_votes, buy_reasons, sell_reasons = (
            indicator_votes(row)
        )

        smc_bull, smc_bear, smc_buy_reasons, smc_sell_reasons = (
            smc_ict_analysis(row)
        )

        pa_bull, pa_bear, pa_buy_reasons, pa_sell_reasons = (
            price_action_analysis(row, previous)
        )

        mtf = row.get("mtf_bias", "NEUTRAL")

        buy_reversal, buy_reversal_reasons = detect_reversal(
            row, "SELL"
        )

        sell_reversal, sell_reversal_reasons = detect_reversal(
            row, "BUY"
        )

        buy_confluence = (
            (buy_votes >= sell_votes + 3 and (smc_bull or pa_bull))
            or (smc_bull and pa_bull)
        )

        sell_confluence = (
            (sell_votes >= buy_votes + 3 and (smc_bear or pa_bear))
            or (smc_bear and pa_bear)
        )

        buy_ready = (
            buy_confluence
            and not buy_reversal
            and mtf in ("BULLISH", "NEUTRAL")
        )

        sell_ready = (
            sell_confluence
            and not sell_reversal
            and mtf in ("BEARISH", "NEUTRAL")
        )

        data.iloc[
            i, data.columns.get_loc("buy_votes")
        ] = buy_votes

        data.iloc[
            i, data.columns.get_loc("sell_votes")
        ] = sell_votes

        if buy_ready and not sell_ready:
            reasons = (
                buy_reasons
                + smc_buy_reasons
                + pa_buy_reasons
            )

            if mtf == "BULLISH":
                reasons.append(
                    "Higher Timeframe Bias Bullish"
                )

            data.iloc[
                i, data.columns.get_loc("signal")
            ] = "BUY"

            data.iloc[
                i, data.columns.get_loc("signal_reason")
            ] = "BUY: सभी मुख्य शर्तें पूरी"

            data.iloc[
                i, data.columns.get_loc("signal_reasons")
            ] = " | ".join(dict.fromkeys(reasons))

        elif sell_ready and not buy_ready:
            reasons = (
                sell_reasons
                + smc_sell_reasons
                + pa_sell_reasons
            )

            if mtf == "BEARISH":
                reasons.append(
                    "Higher Timeframe Bias Bearish"
                )

            data.iloc[
                i, data.columns.get_loc("signal")
            ] = "SELL"

            data.iloc[
                i, data.columns.get_loc("signal_reason")
            ] = "SELL: सभी मुख्य शर्तें पूरी"

            data.iloc[
                i, data.columns.get_loc("signal_reasons")
            ] = " | ".join(dict.fromkeys(reasons))

        elif buy_reversal or sell_reversal:
            data.iloc[
                i, data.columns.get_loc("signal_reason")
            ] = "विपरीत Reversal संकेत: नया ट्रेड नहीं लिया"

        else:
            data.iloc[
                i, data.columns.get_loc("signal_reason")
            ] = (
                f"पर्याप्त Confluence नहीं: "
                f"BUY Votes {buy_votes}, SELL Votes {sell_votes}"
            )

    return data


# ============================================================
# STOP LOSS AND POSITION SIZING
# ============================================================

def compute_stop(entry, row, direction):
    atr = row.get("atr_14", np.nan)

    if not np.isfinite(atr) or atr <= 0:
        return None

    min_distance = RISK_MIN_ATR * atr
    max_distance = RISK_MAX_ATR * atr

    if direction == "BUY":
        if pd.notna(row.get("swing_low")):
            structure = (
                float(row["swing_low"]) - 0.25 * atr
            )
        else:
            structure = entry - 1.8 * atr

        distance = entry - structure
        distance = float(
            np.clip(
                distance,
                min_distance,
                max_distance
            )
        )

        stop = entry - distance

    else:
        if pd.notna(row.get("swing_high")):
            structure = (
                float(row["swing_high"]) + 0.25 * atr
            )
        else:
            structure = entry + 1.8 * atr

        distance = structure - entry
        distance = float(
            np.clip(
                distance,
                min_distance,
                max_distance
            )
        )

        stop = entry + distance

    return stop


def calculate_quantity(
    equity,
    entry,
    stop,
    risk_pct,
    max_rupee_risk
):
    if entry <= 0 or stop <= 0 or entry == stop:
        return 0

    risk_budget = min(
        equity * risk_pct / 100,
        max_rupee_risk
    )

    risk_per_unit = abs(entry - stop)

    quantity_by_risk = int(
        risk_budget / risk_per_unit
    )

    max_exposure = equity * MAX_EXPOSURE_MULTIPLE

    quantity_by_exposure = int(
        max_exposure / entry
    )

    quantity_by_cash = int(
        equity / entry
    )

    quantity = max(
        0,
        min(
            quantity_by_risk,
            quantity_by_exposure,
            quantity_by_cash
        )
    )

    return quantity


# ============================================================
# EXECUTION COST MODEL
# ============================================================

def execution_cost(price, quantity, side, slippage_bps,
                   charges_bps, taxes_bps):
    rate = (
        slippage_bps
        + charges_bps
        + taxes_bps
    ) / 10000

    if side == "BUY":
        return price * (1 + rate)

    return price * (1 - rate)


def round_trip_cost_rate(
    slippage_bps,
    charges_bps,
    taxes_bps
):
    one_side = (
        slippage_bps
        + charges_bps
        + taxes_bps
    ) / 10000

    return one_side


# ============================================================
# BACKTEST ENGINE
# ============================================================

def run_backtest(
    df,
    starting_capital,
    risk_pct,
    max_rupee_risk,
    daily_loss_limit_pct,
    max_daily_trades,
    max_consecutive_losses,
    target1_r,
    final_target_r,
    partial_pct,
    max_bars,
    slippage_bps,
    charges_bps,
    taxes_bps
):
    """
    Signal is confirmed at candle close.
    Entry occurs at the NEXT candle open.
    Partial booking at Target 1.
    Remaining quantity exits at final target, SL,
    reversal, time exit, or end of data.

    If SL and target touch in the same candle,
    stop is assumed first (conservative assumption).

    Gap through stop exits at the available candle open,
    not at the original stop price.
    """

    data = df.copy().dropna(
        subset=["open", "high", "low", "close", "signal"]
    )

    equity = float(starting_capital)
    trades = []
    position = None

    daily_trades = {}
    daily_realized = {}
    daily_consecutive_losses = {}

    cost_rate = round_trip_cost_rate(
        slippage_bps,
        charges_bps,
        taxes_bps
    )

    def book_exit(pos, raw_price, quantity, timestamp, reason,
                  bar_row, entry_row):
        nonlocal equity

        if quantity <= 0:
            return None

        exit_price = execution_cost(
            raw_price,
            quantity,
            "SELL" if pos["side"] == "BUY" else "BUY",
            slippage_bps,
            charges_bps,
            taxes_bps
        )

        if pos["side"] == "BUY":
            gross = (
                exit_price - pos["entry_exec"]
            ) * quantity
        else:
            gross = (
                pos["entry_exec"] - exit_price
            ) * quantity

        entry_charge = (
            pos["entry_exec"] * quantity
            * (charges_bps + taxes_bps) / 10000
        )

        exit_charge = (
            abs(exit_price * quantity)
            * (charges_bps + taxes_bps) / 10000
        )

        slippage_cost = (
            abs(pos["entry_raw"] - pos["entry_exec"])
            + abs(raw_price - exit_price)
        ) * quantity

        net = gross - entry_charge - exit_charge
        equity += net

        reason_hindi = {
            "SL_HIT": "Stop Loss लगा",
            "GAP_STOP": "Gap के कारण Stop Loss से खराब भाव पर Exit",
            "TARGET1": "Target 1 पर Partial Booking",
            "FINAL_TARGET": "Final Target पूरा",
            "REVERSAL_EXIT": "विपरीत Reversal संकेत पर Exit",
            "TIME_EXIT": "अधिकतम ट्रेड अवधि पूरी",
            "END_OF_DATA": "डेटा समाप्त होने पर Position बंद",
        }.get(reason, reason)

        if reason in ("SL_HIT", "GAP_STOP"):
            sl_reason = analyze_sl_reason(
                entry_row,
                bar_row,
                pos["side"]
            )
        else:
            sl_reason = ""

        return {
            "Entry Time": pos["entry_time"],
            "Exit Time": timestamp,
            "Side": pos["side"],
            "Entry Price": pos["entry_raw"],
            "Exit Price": raw_price,
            "Quantity": quantity,
            "Net P&L": net,
            "Exit Type": reason,
            "Exit Reason Hindi": reason_hindi,
            "SL Reason Hindi": sl_reason,
            "Capital After Exit": equity,
        }

    def analyze_sl_reason(entry_row, exit_row, direction):
        reasons = []

        if direction == "BUY":
            if (
                pd.notna(entry_row.get("swing_low"))
                and exit_row["low"] < entry_row["swing_low"]
            ):
                reasons.append(
                    "Swing Low के नीचे Liquidity Sweep का संकेत"
                )

            if bool(exit_row.get("range_spike", False)):
                reasons.append(
                    "अचानक बड़ा Candle Range / Volatility Spike"
                )

            if (
                pd.notna(exit_row.get("vwap"))
                and exit_row["close"] < exit_row["vwap"]
            ):
                reasons.append(
                    "कीमत Session VWAP के नीचे बंद हुई"
                )

            if bool(exit_row.get("vol_imbalance_bear", False)):
                reasons.append(
                    "OHLCV Candle से Selling Pressure का अनुमान"
                )

        else:
            if (
                pd.notna(entry_row.get("swing_high"))
                and exit_row["high"] > entry_row["swing_high"]
            ):
                reasons.append(
                    "Swing High के ऊपर Liquidity Sweep का संकेत"
                )

            if bool(exit_row.get("range_spike", False)):
                reasons.append(
                    "अचानक बड़ा Candle Range / Volatility Spike"
                )

            if (
                pd.notna(exit_row.get("vwap"))
                and exit_row["close"] > exit_row["vwap"]
            ):
                reasons.append(
                    "कीमत Session VWAP के ऊपर बंद हुई"
                )

            if bool(exit_row.get("vol_imbalance_bull", False)):
                reasons.append(
                    "OHLCV Candle से Buying Pressure का अनुमान"
                )

        if not reasons:
            reasons.append(
                "उपलब्ध OHLCV से निश्चित SL कारण प्रमाणित नहीं हुआ"
            )

        return " | ".join(reasons)

    for i in range(1, len(data)):
        timestamp = data.index[i]
        row = data.iloc[i]
        previous = data.iloc[i - 1]
        date_key = timestamp.date()

        daily_trades.setdefault(date_key, 0)
        daily_realized.setdefault(date_key, 0.0)
        daily_consecutive_losses.setdefault(date_key, 0)

        # ----------------------------------------------------
        # MANAGE OPEN POSITION
        # ----------------------------------------------------

        if position is not None:
            position["bars_held"] += 1

            side = position["side"]
            stop = position["stop"]
            target1 = position["target1"]
            final_target = position["final_target"]

            stop_hit = False
            target1_hit = False
            final_hit = False
            gap_stop = False

            if side == "BUY":
                if row["open"] <= stop:
                    stop_hit = True
                    gap_stop = True
                    stop_price = float(row["open"])
                elif row["low"] <= stop:
                    stop_hit = True
                    stop_price = stop
                else:
                    stop_price = stop

                if not stop_hit:
                    target1_hit = row["high"] >= target1
                    final_hit = row["high"] >= final_target

            else:
                if row["open"] >= stop:
                    stop_hit = True
                    gap_stop = True
                    stop_price = float(row["open"])
                elif row["high"] >= stop:
                    stop_hit = True
                    stop_price = stop
                else:
                    stop_price = stop

                if not stop_hit:
                    target1_hit = row["low"] <= target1
                    final_hit = row["low"] <= final_target

            # Conservative: SL first if SL and target touch together.
            if stop_hit:
                reason = "GAP_STOP" if gap_stop else "SL_HIT"

                record = book_exit(
                    position,
                    stop_price,
                    position["remaining_qty"],
                    timestamp,
                    reason,
                    row,
                    position["entry_row"]
                )

                if record:
                    trades.append(record)
                    daily_realized[date_key] += record["Net P&L"]

                    if record["Net P&L"] < 0:
                        daily_consecutive_losses[date_key] += 1
                    else:
                        daily_consecutive_losses[date_key] = 0

                position = None

            else:
                # Partial Target 1
                if target1_hit and not position["target1_done"]:
                    partial_qty = max(
                        1,
                        int(
                            position["initial_qty"]
                            * partial_pct / 100
                        )
                    )

                    partial_qty = min(
                        partial_qty,
                        position["remaining_qty"]
                    )

                    record = book_exit(
                        position,
                        target1,
                        partial_qty,
                        timestamp,
                        "TARGET1",
                        row,
                        position["entry_row"]
                    )

                    if record:
                        trades.append(record)
                        daily_realized[date_key] += record["Net P&L"]

                    position["remaining_qty"] -= partial_qty
                    position["target1_done"] = True

                    # Move remaining SL to entry after partial booking.
                    position["stop"] = position["entry_raw"]

                # Final Target
                if (
                    position is not None
                    and final_hit
                    and position["remaining_qty"] > 0
                ):
                    record = book_exit(
                        position,
                        final_target,
                        position["remaining_qty"],
                        timestamp,
                        "FINAL_TARGET",
                        row,
                        position["entry_row"]
                    )

                    if record:
                        trades.append(record)
                        daily_realized[date_key] += record["Net P&L"]

                        if record["Net P&L"] < 0:
                            daily_consecutive_losses[date_key] += 1
                        else:
                            daily_consecutive_losses[date_key] = 0

                    position = None

                # Trailing SL after Target 1
                if position is not None and position["target1_done"]:
                    atr_now = row.get("atr_14", np.nan)

                    if np.isfinite(atr_now) and atr_now > 0:
                        if side == "BUY":
                            new_stop = float(
                                row["close"] - 1.2 * atr_now
                            )
                            position["stop"] = max(
                                position["stop"],
                                new_stop
                            )
                        else:
                            new_stop = float(
                                row["close"] + 1.2 * atr_now
                            )
                            position["stop"] = min(
                                position["stop"],
                                new_stop
                            )

                # Reversal Exit
                if position is not None:
                    opposite = (
                        "SELL" if side == "BUY" else "BUY"
                    )

                    reversal, reversal_reasons = detect_reversal(
                        row,
                        side
                    )

                    if reversal:
                        record = book_exit(
                            position,
                            float(row["close"]),
                            position["remaining_qty"],
                            timestamp,
                            "REVERSAL_EXIT",
                            row,
                            position["entry_row"]
                        )

                        if record:
                            record["Exit Reason Hindi"] = (
                                " | ".join(reversal_reasons)
                            )
                            trades.append(record)
                            daily_realized[date_key] += record["Net P&L"]

                            if record["Net P&L"] < 0:
                                daily_consecutive_losses[date_key] += 1
                            else:
                                daily_consecutive_losses[date_key] = 0

                        position = None

                # Time Exit
                if (
                    position is not None
                    and position["bars_held"] >= max_bars
                ):
                    record = book_exit(
                        position,
                        float(row["close"]),
                        position["remaining_qty"],
                        timestamp,
                        "TIME_EXIT",
                        row,
                        position["entry_row"]
                    )

                    if record:
                        trades.append(record)
                        daily_realized[date_key] += record["Net P&L"]

                    position = None

        # ----------------------------------------------------
        # ENTRY CONTROL
        # ----------------------------------------------------

        if position is not None:
            continue

        if previous["signal"] not in ("BUY", "SELL"):
            continue

        if daily_trades[date_key] >= max_daily_trades:
            continue

        daily_loss_limit = (
            starting_capital
            * daily_loss_limit_pct / 100
        )

        if daily_realized[date_key] <= -daily_loss_limit:
            continue

        if (
            daily_consecutive_losses[date_key]
            >= max_consecutive_losses
        ):
            continue

        side = previous["signal"]

        entry_raw = float(row["open"])

        if not np.isfinite(entry_raw) or entry_raw <= 0:
            continue

        stop = compute_stop(
            entry_raw,
            previous,
            side
        )

        if stop is None:
            continue

        risk_distance = abs(entry_raw - stop)

        if risk_distance <= 0:
            continue

        qty = calculate_quantity(
            equity,
            entry_raw,
            stop,
            risk_pct,
            max_rupee_risk
        )

        if qty <= 0:
            continue

        entry_exec = execution_cost(
            entry_raw,
            qty,
            side,
            slippage_bps,
            charges_bps,
            taxes_bps
        )

        # Use actual risk distance for target levels.
        if side == "BUY":
            target1 = entry_raw + risk_distance * target1_r
            final_target = entry_raw + risk_distance * final_target_r
        else:
            target1 = entry_raw - risk_distance * target1_r
            final_target = entry_raw - risk_distance * final_target_r

        position = {
            "side": side,
            "entry_time": timestamp,
            "entry_raw": entry_raw,
            "entry_exec": entry_exec,
            "stop": stop,
            "target1": target1,
            "final_target": final_target,
            "initial_qty": qty,
            "remaining_qty": qty,
            "target1_done": False,
            "bars_held": 0,
            "entry_row": previous
        }

        daily_trades[date_key] += 1

    # --------------------------------------------------------
    # FORCE CLOSE LAST POSITION
    # --------------------------------------------------------

    if position is not None:
        last_row = data.iloc[-1]
        last_time = data.index[-1]

        record = book_exit(
            position,
            float(last_row["close"]),
            position["remaining_qty"],
            last_time,
            "END_OF_DATA",
            last_row,
            position["entry_row"]
        )

        if record:
            trades.append(record)

    trades_df = pd.DataFrame(trades)

    if trades_df.empty:
        return trades_df, equity

    trades_df["Cumulative P&L"] = (
        trades_df["Net P&L"].cumsum()
    )

    trades_df["Equity"] = (
        starting_capital
        + trades_df["Cumulative P&L"]
    )

    return trades_df, equity


# ============================================================
# CURRENT SIGNAL REASONS
# ============================================================

def current_signal_explanation(row):
    signal = row["signal"]

    if signal == "BUY":
        return (
            "BUY क्यों चुना गया?",
            row.get(
                "signal_reasons",
                "BUY के लिए आवश्यक Confluence मिला।"
            )
        )

    if signal == "SELL":
        return (
            "SELL क्यों चुना गया?",
            row.get(
                "signal_reasons",
                "SELL के लिए आवश्यक Confluence मिला।"
            )
        )

    reason = row.get(
        "signal_reason",
        "अभी पर्याप्त शर्तें पूरी नहीं हुईं।"
    )

    return (
        "अभी WAIT क्यों है?",
        reason
    )


# ============================================================
# CHART
# ============================================================

def make_price_chart(df, title):
    chart = df.tail(300)

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=chart.index,
            open=chart["open"],
            high=chart["high"],
            low=chart["low"],
            close=chart["close"],
            name="Price"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=chart.index,
            y=chart["ema_20"],
            name="EMA 20",
            line=dict(width=1)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=chart.index,
            y=chart["ema_50"],
            name="EMA 50",
            line=dict(width=1)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=chart.index,
            y=chart["vwap"],
            name="Session VWAP",
            line=dict(width=1, dash="dot")
        )
    )

    buys = chart[chart["signal"] == "BUY"]
    sells = chart[chart["signal"] == "SELL"]

    fig.add_trace(
        go.Scatter(
            x=buys.index,
            y=buys["low"],
            mode="markers",
            name="BUY",
            marker=dict(
                symbol="triangle-up",
                size=11,
                color="green"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sells.index,
            y=sells["high"],
            mode="markers",
            name="SELL",
            marker=dict(
                symbol="triangle-down",
                size=11,
                color="red"
            )
        )
    )

    fig.update_layout(
        title=title,
        height=520,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        margin=dict(l=5, r=5, t=45, b=5),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    return fig


# ============================================================
# METRICS
# ============================================================

def calculate_backtest_metrics(trades, initial_capital):
    if trades.empty:
        return {}

    pnl = trades["Net P&L"]

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    total = len(trades)
    win_rate = len(wins) / total * 100

    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf
    )

    equity = (
        initial_capital + pnl.cumsum()
    )

    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100
    max_drawdown = abs(drawdown.min())

    avg_win = wins.mean() if len(wins) else 0
    avg_loss = losses.mean() if len(losses) else 0

    expectancy = pnl.mean()

    return {
        "Total Trades": total,
        "Winning Trades": len(wins),
        "Losing Trades": len(losses),
        "Win Rate": win_rate,
        "Net P&L": pnl.sum(),
        "Ending Capital": initial_capital + pnl.sum(),
        "Profit Factor": profit_factor,
        "Maximum Drawdown": max_drawdown,
        "Average Win": avg_win,
        "Average Loss": avg_loss,
        "Expectancy": expectancy
    }


# ============================================================
# MAIN APPLICATION
# ============================================================

if run_button:
    st.cache_data.clear()

with st.spinner("Market Data डाउनलोड और विश्लेषण हो रहा है..."):
    raw, data_note, actual_period, actual_interval = fetch_data(
        symbol,
        period,
        interval
    )

if data_note:
    st.info(data_note)

if raw.empty:
    st.error(
        "डेटा उपलब्ध नहीं है। Symbol, timeframe या Yahoo Finance "
        "की data availability जाँचें।"
    )
    st.stop()

if len(raw) < 80:
    st.error(
        "इस timeframe में पर्याप्त historical candles नहीं हैं। "
        "कृपया अधिक डेटा या Daily timeframe चुनें।"
    )
    st.stop()

df = compute_indicators(raw)

with st.spinner("Multi-Timeframe Analysis और Signal Engine चल रहा है..."):
    df = add_mtf_columns(df, actual_interval)
    df = generate_signal_frame(df)

last = df.iloc[-1]
previous = df.iloc[-2]

# ============================================================
# MARKET OVERVIEW
# ============================================================

st.header("📊 Market Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Instrument",
    instrument
)

c2.metric(
    "Latest Price",
    f"₹{last['close']:,.2f}"
)

c3.metric(
    "RSI 14",
    f"{last['rsi_14']:.2f}"
    if pd.notna(last["rsi_14"])
    else "N/A"
)

c4.metric(
    "ADX",
    f"{last['adx']:.2f}"
    if pd.notna(last["adx"])
    else "N/A"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "MTF Bias",
    str(last["mtf_bias"])
)

c2.metric(
    "BUY Votes",
    int(last["buy_votes"])
)

c3.metric(
    "SELL Votes",
    int(last["sell_votes"])
)

c4.metric(
    "Relative Volume",
    f"{last['relative_volume']:.2f}x"
    if pd.notna(last["relative_volume"])
    else "N/A"
)

# ============================================================
# FINAL SIGNAL
# ============================================================

st.header("🎯 Final Trading Signal")

signal = last["signal"]

if signal == "BUY":
    st.success("🟢 BUY SETUP")
elif signal == "SELL":
    st.error("🔴 SELL SETUP")
else:
    st.warning("🟡 WAIT - अभी ट्रेड न लें")

reason_title, reason_text = current_signal_explanation(last)

st.subheader(reason_title)
st.write(reason_text if reason_text else "अभी कोई स्पष्ट कारण उपलब्ध नहीं है।")

with st.expander("Signal की पूरी जाँच / Confluence Details", expanded=True):
    st.write(
        "**Indicator Votes:**",
        f"BUY {int(last['buy_votes'])} | SELL {int(last['sell_votes'])}"
    )

    st.write(
        "**MTF Bias:**",
        last["mtf_bias"]
    )

    st.write(
        "**Trend:**",
        "Bullish" if last["close"] > last["ema_50"]
        else "Bearish"
    )

    st.write(
        "**VWAP:**",
        "कीमत VWAP के ऊपर"
        if last["close"] > last["vwap"]
        else "कीमत VWAP के नीचे"
        if pd.notna(last["vwap"])
        else "VWAP उपलब्ध नहीं"
    )

    st.write(
        "**Liquidity Sweep:**",
        "Bullish" if last["bull_liq_sweep"]
        else "Bearish" if last["bear_liq_sweep"]
        else "नहीं मिला"
    )

    st.write(
        "**FVG:**",
        "Bullish" if last["bull_fvg"]
        else "Bearish" if last["bear_fvg"]
        else "नहीं मिला"
    )

    st.write(
        "**Market Structure:**",
        "Bullish MSS/BOS" if last["bull_mss"]
        else "Bearish MSS/BOS" if last["bear_mss"]
        else "स्पष्ट Break नहीं"
    )

# ============================================================
# TRADE PLAN
# ============================================================

st.header("🛡️ Risk Management और Trade Plan")

if signal in ("BUY", "SELL"):
    reference_entry = float(last["close"])

    reference_stop = compute_stop(
        reference_entry,
        last,
        signal
    )

    if reference_stop is not None:
        risk_distance = abs(
            reference_entry - reference_stop
        )

        risk_budget = min(
            capital * risk_pct / 100,
            max_rupee_risk
        )

        qty = calculate_quantity(
            capital,
            reference_entry,
            reference_stop,
            risk_pct,
            max_rupee_risk
        )

        if signal == "BUY":
            target1 = (
                reference_entry + risk_distance * target1_r
            )
            target2 = (
                reference_entry + risk_distance * final_target_r
            )
        else:
            target1 = (
                reference_entry - risk_distance * target1_r
            )
            target2 = (
                reference_entry - risk_distance * final_target_r
            )

        t1, t2, t3, t4 = st.columns(4)

        t1.metric(
            "Reference Entry",
            f"₹{reference_entry:,.2f}"
        )

        t2.metric(
            "Stop Loss",
            f"₹{reference_stop:,.2f}"
        )

        t3.metric(
            "Target 1",
            f"₹{target1:,.2f}"
        )

        t4.metric(
            "Final Target",
            f"₹{target2:,.2f}"
        )

        t1, t2, t3 = st.columns(3)

        t1.metric(
            "Suggested Quantity",
            qty
        )

        t2.metric(
            "Maximum Planned Risk",
            f"₹{risk_budget:,.2f}"
        )

        t3.metric(
            "Partial Booking",
            f"{partial_pct}%"
        )

        if qty == 0:
            st.warning(
                "इस Entry और Stop Loss के अनुसार Quantity शून्य है। "
                "जोखिम सीमा बढ़ाकर जबरन ट्रेड न लें।"
            )

        st.info(
            "यह Reference Trade Plan है। Backtest में Entry अगले Candle "
            "के Open पर होती है। वास्तविक Entry, Gap और Slippage से "
            "अलग हो सकती है।"
        )

else:
    st.info(
        "अभी BUY या SELL Signal नहीं है। इसलिए नया Trade Plan नहीं बनाया गया।"
    )

# ============================================================
# REVERSAL RADAR
# ============================================================

st.header("🔄 Reversal Radar")

buy_reversal, buy_reversal_reasons = detect_reversal(
    last,
    "BUY"
)

sell_reversal, sell_reversal_reasons = detect_reversal(
    last,
    "SELL"
)

r1, r2 = st.columns(2)

with r1:
    st.subheader("BUY Position के विरुद्ध संकेत")

    if buy_reversal:
        st.error(
            "Bearish Reversal Risk"
        )
        for reason in buy_reversal_reasons:
            st.write("•", reason)
    else:
        st.success(
            "मजबूत Bearish Reversal पुष्टि नहीं हुई"
        )

with r2:
    st.subheader("SELL Position के विरुद्ध संकेत")

    if sell_reversal:
        st.error(
            "Bullish Reversal Risk"
        )
        for reason in sell_reversal_reasons:
            st.write("•", reason)
    else:
        st.success(
            "मजबूत Bullish Reversal पुष्टि नहीं हुई"
        )

# ============================================================
# PRICE CHART
# ============================================================

st.header("📉 Price Action Chart")

st.plotly_chart(
    make_price_chart(df, instrument),
    use_container_width=True,
    config={
        "displayModeBar": True,
        "responsive": True
    }
)

# ============================================================
# ICT / SMC DETAILS
# ============================================================

st.header("🏦 ICT और Smart Money Analysis")

smc_columns = st.columns(3)

smc_columns[0].metric(
    "Bullish Liquidity Sweep",
    "हाँ" if last["bull_liq_sweep"] else "नहीं"
)

smc_columns[1].metric(
    "Bearish Liquidity Sweep",
    "हाँ" if last["bear_liq_sweep"] else "नहीं"
)

smc_columns[2].metric(
    "Bullish FVG",
    "हाँ" if last["bull_fvg"] else "नहीं"
)

smc_columns = st.columns(3)

smc_columns[0].metric(
    "Bearish FVG",
    "हाँ" if last["bear_fvg"] else "नहीं"
)

smc_columns[1].metric(
    "Bullish OB Approximation",
    "हाँ" if last["bull_ob"] else "नहीं"
)

smc_columns[2].metric(
    "Bearish OB Approximation",
    "हाँ" if last["bear_ob"] else "नहीं"
)

st.caption(
    "महत्वपूर्ण: Yahoo OHLCV से बने OB, FVG, MSS, Liquidity और "
    "Volume संकेत तकनीकी अनुमान हैं। इन्हें वास्तविक institutional "
    "orders या verified footprint data नहीं माना जा सकता।"
)

# ============================================================
# MULTI-TIMEFRAME SUMMARY
# ============================================================

st.header("⏱️ Multi-Timeframe Summary")

mtf_rows = []

for label, rule in [
    ("15 मिनट", "15min"),
    ("1 घंटा", "1h"),
    ("1 दिन", "1D"),
    ("1 सप्ताह", "1W"),
]:
    try:
        bias_series = make_mtf_bias(df, rule)
        bias = bias_series.iloc[-1]

        mtf_rows.append({
            "Timeframe": label,
            "Bias": bias,
            "व्याख्या": (
                "Higher High / Higher Trend की तरफ"
                if bias == "BULLISH"
                else "Lower Low / Lower Trend की तरफ"
                if bias == "BEARISH"
                else "स्पष्ट Trend नहीं"
            )
        })

    except Exception:
        mtf_rows.append({
            "Timeframe": label,
            "Bias": "Unavailable",
            "व्याख्या": "डेटा उपलब्ध नहीं"
        })

st.dataframe(
    pd.DataFrame(mtf_rows),
    use_container_width=True,
    hide_index=True
)

# ============================================================
# BACKTEST
# ============================================================

st.header("🧪 Historical Backtesting")

st.write(
    f"**चुनी गई अवधि:** {period_label}  |  "
    f"**चुना गया Timeframe:** {interval_label}"
)

st.caption(
    f"वास्तविक Yahoo Finance Data: {actual_period} / {actual_interval}. "
    "Provider restrictions के कारण चयनित अवधि या interval बदला गया हो सकता है।"
)

with st.spinner("Backtest चल रहा है..."):
    trades, ending_equity = run_backtest(
        df=df,
        starting_capital=capital,
        risk_pct=risk_pct,
        max_rupee_risk=max_rupee_risk,
        daily_loss_limit_pct=daily_loss_pct,
        max_daily_trades=daily_trade_limit,
        max_consecutive_losses=consecutive_loss_limit,
        target1_r=target1_r,
        final_target_r=final_target_r,
        partial_pct=partial_pct,
        max_bars=time_exit_bars,
        slippage_bps=slippage_bps,
        charges_bps=charges_bps,
        taxes_bps=taxes_bps
    )

if trades.empty:
    st.warning(
        "चुनी गई अवधि में कोई Completed Trade नहीं मिला। "
        "अलग Timeframe या अधिक Historical Data चुनें।"
    )

else:
    metrics = calculate_backtest_metrics(
        trades,
        capital
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Total Trades",
        int(metrics["Total Trades"])
    )

    m2.metric(
        "Win Rate",
        f"{metrics['Win Rate']:.2f}%"
    )

    m3.metric(
        "Net P&L",
        f"₹{metrics['Net P&L']:,.2f}"
    )

    m4.metric(
        "Ending Capital",
        f"₹{metrics['Ending Capital']:,.2f}"
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Winning Trades",
        int(metrics["Winning Trades"])
    )

    m2.metric(
        "Losing Trades",
        int(metrics["Losing Trades"])
    )

    pf = metrics["Profit Factor"]

    m3.metric(
        "Profit Factor",
        "∞" if np.isinf(pf) else f"{pf:.2f}"
    )

    m4.metric(
        "Maximum Drawdown",
        f"{metrics['Maximum Drawdown']:.2f}%"
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Average Winning Trade",
        f"₹{metrics['Average Win']:,.2f}"
    )

    m2.metric(
        "Average Losing Trade",
        f"₹{metrics['Average Loss']:,.2f}"
    )

    m3.metric(
        "Expectancy per Exit",
        f"₹{metrics['Expectancy']:,.2f}"
    )

    # Equity Curve
    st.subheader("📈 Equity Curve")

    equity_fig = go.Figure()

    equity_fig.add_trace(
        go.Scatter(
            x=trades["Exit Time"],
            y=trades["Equity"],
            mode="lines",
            name="Equity",
            line=dict(width=2)
        )
    )

    equity_fig.add_hline(
        y=capital,
        line_dash="dash",
        annotation_text="Initial Capital"
    )

    equity_fig.update_layout(
        height=350,
        template="plotly_dark",
        margin=dict(l=5, r=5, t=35, b=5)
    )

    st.plotly_chart(
        equity_fig,
        use_container_width=True
    )

    # Exit reasons
    st.subheader("Exit Reasons का विश्लेषण")

    exit_summary = (
        trades.groupby(
            ["Exit Type", "Exit Reason Hindi"],
            dropna=False
        )
        .agg(
            Trades=("Net P&L", "count"),
            Net_PnL=("Net P&L", "sum")
        )
        .reset_index()
    )

    st.dataframe(
        exit_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

    # Trade history
    st.subheader("पूरी Trade History")

    display_trades = trades.copy()

    for col in ["Entry Time", "Exit Time"]:
        display_trades[col] = (
            pd.to_datetime(display_trades[col])
            .astype(str)
        )

    st.dataframe(
        display_trades.round(2),
        use_container_width=True,
        hide_index=True
    )

    csv = trades.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Backtest Trade History CSV डाउनलोड करें",
        data=csv,
        file_name=f"{symbol}_backtest_trades.csv",
        mime="text/csv",
        use_container_width=True
    )

# ============================================================
# INDICATOR DATA
# ============================================================

with st.expander("सभी Indicators और Historical Signals देखें"):
    columns_to_show = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "ema_20",
        "ema_50",
        "ema_200",
        "rsi_14",
        "macd",
        "macd_signal",
        "adx",
        "atr_14",
        "vwap",
        "relative_volume",
        "mtf_bias",
        "buy_votes",
        "sell_votes",
        "signal",
        "signal_reason",
        "signal_reasons"
    ]

    available_columns = [
        c for c in columns_to_show
        if c in df.columns
    ]

    st.dataframe(
        df[available_columns].tail(100).round(3),
        use_container_width=True
    )

# ============================================================
# DATA DOWNLOAD
# ============================================================

st.header("📥 Historical Data")

st.download_button(
    "Historical OHLCV CSV डाउनलोड करें",
    data=raw.to_csv().encode("utf-8"),
    file_name=f"{symbol}_historical_data.csv",
    mime="text/csv",
    use_container_width=True
)

# ============================================================
# FINAL WARNINGS
# ============================================================

st.divider()

st.subheader("⚠️ जरूरी जानकारी")

st.markdown("""
- यह Dashboard Research और Paper Backtesting के लिए है। इसमें Live Order Execution नहीं है।
- Yahoo Finance की 60 दिन से 10 वर्ष की उपलब्धता चुने गए interval और instrument पर निर्भर करती है।
- 60 दिन, 90 दिन, 1 वर्ष, 2 वर्ष, 3 वर्ष, 5 वर्ष और 10 वर्ष के विकल्प उपलब्ध हैं।
- लंबे historical backtest के लिए Daily candles इस्तेमाल किए जाते हैं।
- Intraday data की उपलब्धता Yahoo Finance की अपनी सीमाओं के अधीन है।
- Signal का मतलब निश्चित लाभ नहीं है।
- Target 1 पर Partial Booking के बाद बची Quantity पर Break-even और Trailing SL लागू होता है।
- एक ही Candle में Stop Loss और Target दोनों छूने पर Backtest में Stop Loss पहले माना जाता है।
- Gap Stop पर Stop Price नहीं, बल्कि उपलब्ध Open Price से Exit माना जाता है।
- वास्तविक Brokerage, STT, GST, Stamp Duty, Exchange Charges और अन्य Taxes को अपने Broker के अनुसार सेट करें।
- OHLCV से अनुमानित Buying/Selling Pressure वास्तविक Bid/Ask Footprint या Order Flow नहीं है।
- Live Trading से पहले अलग Out-of-Sample और Walk-Forward Testing आवश्यक है।
""")

st.caption(
    f"Data: Yahoo Finance | Symbol: {symbol} | "
    f"Last Candle: {df.index[-1]} | "
    f"Dashboard Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
)
