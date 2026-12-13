import warnings
from datetime import time

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# ============================================================
# MASTER PRO ICT + SMC + PRICE ACTION DASHBOARD
# Corrected research / paper-backtest version
# ============================================================

st.set_page_config(
    page_title="Master Pro ICT + SMC + Price Action",
    layout="wide",
)

INITIAL_CAPITAL = 10000.0
RISK_PER_TRADE = 0.01
MAX_DAILY_TRADES = 5

MAX_DAILY_LOSS_PCT = 0.02
MAX_CONSECUTIVE_LOSSES = 3
MAX_EXPOSURE_MULTIPLE = 5.0

# Estimated costs; adjust to the actual instrument/broker.
SLIPPAGE_BPS = 5.0
CHARGES_BPS_PER_SIDE = 3.0

RISK_MIN_ATR = 1.2
RISK_MAX_ATR = 2.6

MARKET_SYMBOLS = {
    "NSE Indices": {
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
    "BSE Indices": {
        "BSE Sensex": "^BSESN",
        "BSE 100": "BSE-100.BO",
        "BSE MidCap": "BSE-MIDCAP.BO",
        "BSE SmallCap": "BSE-SMLCAP.BO",
    },
    "Top Indian Stocks": {
        "Reliance": "RELIANCE.NS",
        "TCS": "TCS.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS",
        "ITC": "ITC.NS",
    },
}

PERIOD_MAP = {
    "60 Days": "60d",
    "90 Days": "90d",
    "1 Year": "1y",
    "2 Years": "2y",
    "3 Years": "3y",
    "5 Years": "5y",
    "10 Years": "10y",
}


# ============================================================
# DATA DOWNLOAD AND VALIDATION
# ============================================================

def resolve_valid_period_and_interval(period, interval):
    note = ""

    intraday_limits = {
        "5m": 60,
        "15m": 60,
        "1h": 730,
    }

    if interval in intraday_limits:
        if period in ("3y", "5y", "10y"):
            note = (
                f"Yahoo Finance intraday history limit reached for {interval}. "
                "Switched to daily data for the selected long history."
            )
            return period, "1d", note

        if interval in ("5m", "15m") and period not in ("60d",):
            note = (
                f"Yahoo Finance generally restricts {interval} history. "
                "Switched to 60 days."
            )
            return "60d", interval, note

        if interval == "1h" and period == "2y":
            note = "1h history may be restricted to approximately 730 days."

    return period, interval, note


def normalize_yf_columns(df, symbol):
    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()

    if isinstance(data.columns, pd.MultiIndex):
        selected = None

        for level in range(data.columns.nlevels):
            values = data.columns.get_level_values(level)
            if symbol in values:
                selected = data.xs(symbol, axis=1, level=level)
                break

        if selected is not None:
            data = selected
        else:
            data.columns = [
                "_".join(str(x) for x in col if str(x) != "")
                for col in data.columns
            ]

    data.columns = [str(c).lower().strip() for c in data.columns]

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
        data[col] = pd.to_numeric(data[col], errors="coerce")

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
def fetch_data(symbol, period="1y", interval="15m"):
    eff_period, eff_interval, note = (
        resolve_valid_period_and_interval(period, interval)
    )

    try:
        raw = yf.download(
            symbol,
            period=eff_period,
            interval=eff_interval,
            progress=False,
            auto_adjust=True,
            threads=False,
            timeout=30,
        )

        data = normalize_yf_columns(raw, symbol)

        return data, note

    except Exception as exc:
        return pd.DataFrame(), f"Data download error: {exc}"


# ============================================================
# INDICATORS
# ============================================================

def compute_all_indicators(df):
    data = df.copy()

    data = data.sort_index()

    data["trade_date"] = data.index.strftime("%Y-%m-%d")
    data["trade_time"] = data.index.time

    differences = data.index.to_series().diff().dt.total_seconds()
    data["is_intraday"] = differences.fillna(86400) < 86400

    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"].fillna(0).clip(lower=0)

    for p in [5, 9, 10, 13, 20, 21, 34, 50, 100, 200]:
        data[f"sma_{p}"] = close.rolling(p).mean()
        data[f"ema_{p}"] = close.ewm(
            span=p, adjust=False
        ).mean()

    delta = close.diff()

    for p in [7, 14, 21]:
        gain = delta.clip(lower=0).rolling(p).mean()
        loss = (-delta.clip(upper=0)).rolling(p).mean()

        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))

        rsi = rsi.where(loss != 0, 100)
        rsi = rsi.where(gain != 0, 0)
        data[f"rsi_{p}"] = rsi

    fast_ema = close.ewm(span=12, adjust=False).mean()
    slow_ema = close.ewm(span=26, adjust=False).mean()

    data["macd"] = fast_ema - slow_ema
    data["macd_signal"] = data["macd"].ewm(
        span=9, adjust=False
    ).mean()
    data["macd_hist"] = data["macd"] - data["macd_signal"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    data["true_range"] = tr
    data["atr_14"] = tr.rolling(14).mean()

    data["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()

    data["bb_upper"] = data["bb_mid"] + 2 * bb_std
    data["bb_lower"] = data["bb_mid"] - 2 * bb_std

    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()

    data["stoch_k"] = (
        100 * (close - low_14)
        / (high_14 - low_14).replace(0, np.nan)
    )
    data["stoch_d"] = data["stoch_k"].rolling(3).mean()

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move) & (up_move > 0),
            up_move,
            0.0,
        ),
        index=data.index,
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move,
            0.0,
        ),
        index=data.index,
    )

    tr_sum = tr.rolling(14).sum().replace(0, np.nan)

    plus_di = 100 * plus_dm.rolling(14).sum() / tr_sum
    minus_di = 100 * minus_dm.rolling(14).sum() / tr_sum

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )

    data["plus_di"] = plus_di
    data["minus_di"] = minus_di
    data["adx"] = dx.rolling(14).mean()

    # Volume indicators
    data["vol_sma_20"] = volume.rolling(20).mean()
    data["vol_spike"] = (
        (volume > 1.6 * data["vol_sma_20"])
        & (data["vol_sma_20"] > 0)
    )

    data["range_spike"] = (
        (high - low) > 1.6 * data["atr_14"]
    )

    data["is_spike"] = (
        data["vol_spike"] | data["range_spike"]
    ).fillna(False)

    data["extreme_volatility"] = (
        (high - low) > 2.8 * data["atr_14"]
    ).fillna(False)

    # Rolling VWAP proxy; not exchange session VWAP.
    typical_price = (high + low + close) / 3

    rolling_volume = volume.rolling(20).sum()
    data["vwap"] = (
        (typical_price * volume).rolling(20).sum()
        / rolling_volume.replace(0, np.nan)
    )

    # Local proxy: close of highest-volume candle in window.
    data["vp_poc"] = np.nan
    poc_col_idx = data.columns.get_loc("vp_poc")

    for i in range(29, len(data)):
        window_volume = volume.iloc[i - 29:i + 1]
        window_close = close.iloc[i - 29:i + 1]

        if window_volume.sum() > 0:
            pos = int(np.argmax(window_volume.to_numpy()))
            data.iloc[i, poc_col_idx] = float(window_close.iloc[pos])

    data["vp_poc_is_proxy"] = True

    candle_range = (high - low).replace(0, np.nan)

    buy_pressure = (close - low) / candle_range
    sell_pressure = (high - close) / candle_range

    # OHLCV candle-location estimate only.
    data["tick_delta_proxy"] = (
        (buy_pressure - sell_pressure) * volume
    )

    data["vol_imbalance_bull"] = (
        (buy_pressure > 0.62)
        & (volume > 1.1 * data["vol_sma_20"])
    ).fillna(False)

    data["vol_imbalance_bear"] = (
        (sell_pressure > 0.62)
        & (volume > 1.1 * data["vol_sma_20"])
    ).fillna(False)

    # Confirmed previous-bar swing levels; no future candle used.
    data["swing_high"] = high.rolling(10).max().shift(1)
    data["swing_low"] = low.rolling(10).min().shift(1)

    data["bull_liq_sweep"] = (
        (low < data["swing_low"])
        & (close > data["swing_low"])
    ).fillna(False)

    data["bear_liq_sweep"] = (
        (high > data["swing_high"])
        & (close < data["swing_high"])
    ).fillna(False)

    data["bull_fvg"] = (
        low > high.shift(2)
    ).fillna(False)

    data["bear_fvg"] = (
        high < low.shift(2)
    ).fillna(False)

    prev_bear = close.shift(1) < data["open"].shift(1)
    prev_bull = close.shift(1) > data["open"].shift(1)

    body = (close - data["open"]).abs()

    strong_bull = (
        (close > data["open"])
        & (body > data["atr_14"])
    )

    strong_bear = (
        (close < data["open"])
        & (body > data["atr_14"])
    )

    data["bull_ob"] = (
        prev_bear & strong_bull
    ).fillna(False)

    data["bear_ob"] = (
        prev_bull & strong_bear
    ).fillna(False)

    data["bull_mss"] = (
        close > data["swing_high"]
    ).fillna(False)

    data["bear_mss"] = (
        close < data["swing_low"]
    ).fillna(False)

    range_high = high.rolling(25).max()
    range_low = low.rolling(25).min()

    equilibrium = (range_high + range_low) / 2

    data["in_discount"] = (
        close <= equilibrium
    ).fillna(False)

    data["in_premium"] = (
        close >= equilibrium
    ).fillna(False)

    data["bull_confirm_candle"] = (
        (close > data["open"])
        & (body > 0.45 * candle_range)
        & (close > close.shift(1))
    ).fillna(False)

    data["bear_confirm_candle"] = (
        (close < data["open"])
        & (body > 0.45 * candle_range)
        & (close < close.shift(1))
    ).fillna(False)

    # Historical MTF proxy calculated from execution data only.
    data["mtf_ema20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    data["mtf_ema50"] = close.ewm(
        span=50, adjust=False
    ).mean()

    data["mtf_bias"] = np.select(
        [
            (close > data["mtf_ema20"])
            & (data["mtf_ema20"] > data["mtf_ema50"]),

            (close < data["mtf_ema20"])
            & (data["mtf_ema20"] < data["mtf_ema50"]),
        ],
        ["BULLISH", "BEARISH"],
        default="NEUTRAL",
    )

    return data


# ============================================================
# CURRENT MULTI-TIMEFRAME DISPLAY
# ============================================================

def get_mtf_bias(symbol):
    monthly, _ = fetch_data(symbol, "5y", "1mo")
    daily, _ = fetch_data(symbol, "1y", "1d")
    hourly, _ = fetch_data(symbol, "60d", "1h")

    monthly_bias = "NEUTRAL"
    daily_bias = "NEUTRAL"
    hourly_bias = "NEUTRAL"

    if not monthly.empty and len(monthly) >= 12:
        ema = monthly["close"].ewm(
            span=12, adjust=False
        ).mean()
        monthly_bias = (
            "BULLISH"
            if monthly["close"].iloc[-1] > ema.iloc[-1]
            else "BEARISH"
        )

    if not daily.empty and len(daily) >= 50:
        ema20 = daily["close"].ewm(
            span=20, adjust=False
        ).mean().iloc[-1]

        ema50 = daily["close"].ewm(
            span=50, adjust=False
        ).mean().iloc[-1]

        price = daily["close"].iloc[-1]

        if price > ema20 > ema50:
            daily_bias = "BULLISH"
        elif price < ema20 < ema50:
            daily_bias = "BEARISH"

    if not hourly.empty and len(hourly) >= 50:
        ema20 = hourly["close"].ewm(
            span=20, adjust=False
        ).mean().iloc[-1]

        ema50 = hourly["close"].ewm(
            span=50, adjust=False
        ).mean().iloc[-1]

        price = hourly["close"].iloc[-1]

        if price > ema20 and price > ema50:
            hourly_bias = "BULLISH"
        elif price < ema20 and price < ema50:
            hourly_bias = "BEARISH"

    votes = [
        monthly_bias,
        daily_bias,
        hourly_bias,
    ]

    if votes.count("BULLISH") >= 2:
        overall = "BULLISH"
    elif votes.count("BEARISH") >= 2:
        overall = "BEARISH"
    else:
        overall = "NEUTRAL"

    return overall, monthly_bias, daily_bias, hourly_bias


# ============================================================
# INDICATOR VOTING
# ============================================================

def module_indicator_voting(row):
    votes_buy = 0
    votes_sell = 0

    trend_values = []

    for name in ["ema_20", "ema_50", "ema_200"]:
        value = row.get(name, np.nan)
        if pd.notna(value):
            trend_values.append(
                1 if row["close"] > value else -1
            )

    if trend_values:
        trend_score = sum(trend_values)

        if trend_score > 0:
            votes_buy += 3
        elif trend_score < 0:
            votes_sell += 3

    momentum = []

    for name in ["rsi_14", "rsi
