import warnings
from datetime import time

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# ============================================================
# MASTER PRO ICT + SMC + PRICE ACTION DASHBOARD
# High-Frequency Signal & Realistic Capital Version
# ============================================================

st.set_page_config(
    page_title="Master Pro ICT + SMC + Price Action",
    layout="wide",
)

INITIAL_CAPITAL = 100000.0
RISK_PER_TRADE = 0.015
MAX_DAILY_TRADES = 8

MAX_DAILY_LOSS_PCT = 0.04
MAX_CONSECUTIVE_LOSSES = 5
MAX_EXPOSURE_MULTIPLE = 5.0

# Estimated costs; adjust to the actual instrument/broker.
SLIPPAGE_BPS = 5.0
CHARGES_BPS_PER_SIDE = 3.0

RISK_MIN_ATR = 1.0
RISK_MAX_ATR = 2.4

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
        (volume > 1.4 * data["vol_sma_20"])
        & (data["vol_sma_20"] > 0)
    )

    data["range_spike"] = (
        (high - low) > 1.5 * data["atr_14"]
    )

    data["is_spike"] = (
        data["vol_spike"] | data["range_spike"]
    ).fillna(False)

    data["extreme_volatility"] = (
        (high - low) > 3.2 * data["atr_14"]
    ).fillna(False)

    # Rolling VWAP proxy; not exchange session VWAP.
    typical_price = (high + low + close) / 3

    rolling_volume = volume.rolling(20).sum()
    data["vwap"] = (
        (typical_price * volume).rolling(20).sum()
        / rolling_volume.replace(0, np.nan)
    )

    # Local proxy: close of highest-volume candle in 30-bar window.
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

    data["tick_delta_proxy"] = (
        (buy_pressure - sell_pressure) * volume
    )

    data["vol_imbalance_bull"] = (
        (buy_pressure > 0.58)
        & (volume > 1.0 * data["vol_sma_20"])
    ).fillna(False)

    data["vol_imbalance_bear"] = (
        (sell_pressure > 0.58)
        & (volume > 1.0 * data["vol_sma_20"])
    ).fillna(False)

    # Confirmed previous-bar swing levels; no future candle used.
    data["swing_high"] = high.rolling(8).max().shift(1)
    data["swing_low"] = low.rolling(8).min().shift(1)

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
        & (body > 0.75 * data["atr_14"])
    )

    strong_bear = (
        (close < data["open"])
        & (body > 0.75 * data["atr_14"])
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

    range_high = high.rolling(20).max()
    range_low = low.rolling(20).min()

    equilibrium = (range_high + range_low) / 2

    data["in_discount"] = (
        close <= equilibrium
    ).fillna(False)

    data["in_premium"] = (
        close >= equilibrium
    ).fillna(False)

    # Relaxed confirmation candle body threshold (0.30) to capture more valid setups
    data["bull_confirm_candle"] = (
        (close > data["open"])
        & (body > 0.30 * candle_range)
        & (close > close.shift(1))
    ).fillna(False)

    data["bear_confirm_candle"] = (
        (close < data["open"])
        & (body > 0.30 * candle_range)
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

    for name in ["rsi_14", "rsi_21"]:
        value = row.get(name, np.nan)

        if pd.notna(value):
            if value > 50:
                momentum.append(1)
            elif value < 50:
                momentum.append(-1)

    if pd.notna(row.get("macd")) and pd.notna(
        row.get("macd_signal")
    ):
        momentum.append(
            1 if row["macd"] > row["macd_signal"] else -1
        )

    if momentum:
        score = sum(momentum)

        if score > 0:
            votes_buy += 2
        elif score < 0:
            votes_sell += 2

    if pd.notna(row.get("stoch_k")) and pd.notna(
        row.get("stoch_d")
    ):
        if (
            row["stoch_k"] > row["stoch_d"]
            and row["stoch_k"] < 85
        ):
            votes_buy += 1

        elif (
            row["stoch_k"] < row["stoch_d"]
            and row["stoch_k"] > 15
        ):
            votes_sell += 1

    if (
        pd.notna(row.get("adx"))
        and row["adx"] >= 15
        and pd.notna(row.get("plus_di"))
        and pd.notna(row.get("minus_di"))
    ):
        if row["plus_di"] > row["minus_di"]:
            votes_buy += 2
        elif row["minus_di"] > row["plus_di"]:
            votes_sell += 2

    if pd.notna(row.get("vwap")):
        if row["close"] > row["vwap"]:
            votes_buy += 1
        elif row["close"] < row["vwap"]:
            votes_sell += 1

    if pd.notna(row.get("vp_poc")):
        if row["close"] > row["vp_poc"]:
            votes_buy += 1
        elif row["close"] < row["vp_poc"]:
            votes_sell += 1

    return votes_buy, votes_sell


# ============================================================
# SMC / ICT (RELAXED THRESHOLD >= 1 FOR MORE SETUPS)
# ============================================================

def module_smc_ict(row):
    bull = 0
    bear = 0

    if bool(row.get("bull_liq_sweep", False)):
        bull += 2

    if bool(row.get("bull_fvg", False)):
        bull += 1

    if bool(row.get("bull_ob", False)):
        bull += 2

    if bool(row.get("bull_mss", False)):
        bull += 2

    if bool(row.get("vol_imbalance_bull", False)):
        bull += 1

    if bool(row.get("bear_liq_sweep", False)):
        bear += 2

    if bool(row.get("bear_fvg", False)):
        bear += 1

    if bool(row.get("bear_ob", False)):
        bear += 2

    if bool(row.get("bear_mss", False)):
        bear += 2

    if bool(row.get("vol_imbalance_bear", False)):
        bear += 1

    return bull >= 1, bear >= 1


def module_price_action(prev_row, curr_row):
    pa_bull = (
        bool(curr_row["bull_confirm_candle"])
        and (
            curr_row["close"] > prev_row["close"]
            or bool(prev_row["in_discount"])
            or bool(curr_row["bull_liq_sweep"])
        )
    )

    pa_bear = (
        bool(curr_row["bear_confirm_candle"])
        and (
            curr_row["close"] < prev_row["close"]
            or bool(prev_row["in_premium"])
            or bool(curr_row["bear_liq_sweep"])
        )
    )

    return pa_bull, pa_bear


def detect_sudden_reversal(curr_row, direction):
    if direction == "BUY":
        reversal = (
            bool(curr_row["bear_mss"])
            and bool(curr_row["vol_imbalance_bear"])
        )

        vwap_rejection = (
            pd.notna(curr_row["vwap"])
            and curr_row["close"] < curr_row["vwap"]
            and bool(curr_row["is_spike"])
        )

        if reversal or vwap_rejection:
            return True, (
                "संभावित Bearish MSS / Selling Pressure Reversal"
            )

    else:
        reversal = (
            bool(curr_row["bull_mss"])
            and bool(curr_row["vol_imbalance_bull"])
        )

        vwap_rejection = (
            pd.notna(curr_row["vwap"])
            and curr_row["close"] > curr_row["vwap"]
            and bool(curr_row["is_spike"])
        )

        if reversal or vwap_rejection:
            return True, (
                "संभावित Bullish MSS / Buying Pressure Reversal"
            )

    return False, ""


def run_unified_signal_engine(prev_prev_row, prev_row, mtf_bias=None):
    v_buy, v_sell = module_indicator_voting(prev_row)

    smc_bull, smc_bear = module_smc_ict(prev_row)

    pa_bull, pa_bear = module_price_action(
        prev_prev_row, prev_row
    )

    if bool(prev_row["extreme_volatility"]):
        return False, False, v_buy, v_sell

    bias = prev_row.get("mtf_bias", "NEUTRAL")

    if mtf_bias is not None:
        bias = mtf_bias

    sudden_bull, _ = detect_sudden_reversal(
        prev_row, "SELL"
    )

    sudden_bear, _ = detect_sudden_reversal(
        prev_row, "BUY"
    )

    # Relaxed vote spread (+1 instead of +3) for higher trade frequency
    vote_bull = v_buy >= v_sell + 1
    vote_bear = v_sell >= v_buy + 1

    buy_confluence = (
        (vote_bull and (smc_bull or pa_bull))
        or (smc_bull and pa_bull)
        or sudden_bull
    )

    sell_confluence = (
        (vote_bear and (smc_bear or pa_bear))
        or (smc_bear and pa_bear)
        or sudden_bear
    )

    buy_ready = (
        buy_confluence
        and not sudden_bear
        and bias in ("BULLISH", "NEUTRAL")
    )

    sell_ready = (
        sell_confluence
        and not sudden_bull
        and bias in ("BEARISH", "NEUTRAL")
    )

    return buy_ready, sell_ready, v_buy, v_sell


# ============================================================
# STOP LOSS
# ============================================================

def compute_protective_sl(signal_row, direction, atr, entry_price=None):
    if entry_price is None:
        entry_price = float(signal_row["close"])

    if not np.isfinite(atr) or atr <= 0:
        atr = entry_price * 0.005

    min_distance = RISK_MIN_ATR * atr
    max_distance = RISK_MAX_ATR * atr

    if direction == "BUY":
        if pd.notna(signal_row["swing_low"]):
            structure_sl = (
                float(signal_row["swing_low"]) - 0.25 * atr
            )
        else:
            structure_sl = entry_price - 1.5 * atr

        distance = entry_price - structure_sl
        distance = float(
            np.clip(distance, min_distance, max_distance)
        )

        return entry_price - distance

    else:
        if pd.notna(signal_row["swing_high"]):
            structure_sl = (
                float(signal_row["swing_high"]) + 0.25 * atr
            )
        else:
            structure_sl = entry_price + 1.5 * atr

        distance = structure_sl - entry_price
        distance = float(
            np.clip(distance, min_distance, max_distance)
        )

        return entry_price + distance


# ============================================================
# STOP-LOSS REASON ANALYSIS (DETAILED HINDI FOR MOBILE)
# ============================================================

def analyze_sl_reason(entry_row, exit_row, direction):
    reasons = []

    if direction == "BUY":
        if (
            pd.notna(entry_row.get("swing_low"))
            and exit_row["low"] < entry_row["swing_low"]
        ):
            reasons.append(
                "लिक्विडिटी स्वीप: कीमत पिछले स्विंग लो (Swing Low) के नीचे जाकर स्टॉप-लॉस हंट कर गई"
            )

        if bool(exit_row.get("is_spike", False)):
            reasons.append(
                "अचानक तेज वोलैटिलिटी स्पाइक: बाज़ार में बड़ी कैंडल के साथ अचानक भारी गिरावट आई"
            )

        if (
            pd.notna(exit_row.get("vwap"))
            and exit_row["close"] < exit_row["vwap"]
        ):
            reasons.append(
                "VWAP के नीचे कमजोरी: कीमत औसत खरीद स्तर (VWAP) से नीचे फिसल गई"
            )

        if bool(exit_row.get("vol_imbalance_bear", False)):
            reasons.append(
                "भारी बिकवाली दबाव (Selling Pressure): वॉल्यूम के साथ अचानक सेलिंग आई"
            )

    else:
        if (
            pd.notna(entry_row.get("swing_high"))
            and exit_row["high"] > entry_row["swing_high"]
        ):
            reasons.append(
                "लिक्विडिटी स्वीप: कीमत पिछले स्विंग हाई (Swing High) के ऊपर जाकर स्टॉप-लॉस हंट कर गई"
            )

        if bool(exit_row.get("is_spike", False)):
            reasons.append(
                "अचानक तेज वोलैटिलिटी स्पाइक: बाज़ार में बड़ी कैंडल के साथ अचानक भारी उछाल आया"
            )

        if (
            pd.notna(exit_row.get("vwap"))
            and exit_row["close"] > exit_row["vwap"]
        ):
            reasons.append(
                "VWAP के ऊपर मजबूती: कीमत औसत बिक्री स्तर (VWAP) के ऊपर निकल गई"
            )

        if bool(exit_row.get("vol_imbalance_bull", False)):
            reasons.append(
                "भारी खरीदारी दबाव (Buying Pressure): वॉल्यूम के साथ अचानक बाइंग आई"
            )

    if not reasons:
        reasons.append(
            "मार्केट स्ट्रक्चर शिफ्ट: ट्रेंड में अचानक बदलाव आने के कारण स्टॉप-लॉस हिट हुआ"
        )

    return " | ".join(reasons)


# ============================================================
# COSTS AND POSITION SIZING
# ============================================================

def estimated_cost(price, qty):
    turnover = abs(price * qty)

    one_side = (
        SLIPPAGE_BPS + CHARGES_BPS_PER_SIDE
    ) / 10000.0

    return turnover * one_side


def calculate_position_size(
    capital,
    entry_price,
    stop_price,
    risk_pct=RISK_PER_TRADE,
    max_exposure_multiple=MAX_EXPOSURE_MULTIPLE,
):
    risk_budget = max(0.0, capital * risk_pct)
    stop_distance = abs(entry_price - stop_price)

    if (
        not np.isfinite(entry_price)
        or not np.isfinite(stop_price)
        or entry_price <= 0
        or stop_distance <= 0
        or risk_budget <= 0
    ):
        return 0, 0.0, risk_budget

    cost_per_unit = (
        entry_price
        * 2
        * (SLIPPAGE_BPS + CHARGES_BPS_PER_SIDE)
        / 10000.0
    )

    risk_per_unit = stop_distance + cost_per_unit
    qty_by_risk = int(risk_budget // risk_per_unit)

    max_notional = capital * max_exposure_multiple
    qty_by_exposure = int(max_notional // entry_price)

    qty = min(qty_by_risk, qty_by_exposure)

    # Allow 1 unit minimum if single-unit risk is within 5% of capital
    if qty < 1 and qty_by_exposure >= 1 and risk_per_unit <= (capital * 0.05):
        qty = 1

    if qty < 1:
        return 0, 0.0, risk_budget

    planned_risk = qty * risk_per_unit
    return qty, planned_risk, risk_budget


# ============================================================
# BACKTEST ENGINE
# ============================================================

def run_backtest(
    df,
    mtf_bias="NEUTRAL",
    initial_capital=INITIAL_CAPITAL,
    max_daily_trades=MAX_DAILY_TRADES,
    execution_interval="15m",
    risk_pct=RISK_PER_TRADE,
    daily_loss_pct=MAX_DAILY_LOSS_PCT,
    consecutive_loss_limit=MAX_CONSECUTIVE_LOSSES,
):
    capital = float(initial_capital)

    trades = []
    equity_curve = []

    active_trade = None

    daily_trade_counts = {}
    daily_realized_pnl = {}
    daily_start_equity = {}

    consecutive_losses = 0

    total_capital_deployed = 0.0
    skipped_risk_trades = 0

    is_intraday_interval = execution_interval in (
        "5m", "15m", "1h"
    )

    def calculate_pnl(direction, entry, exit_price, qty):
        if direction == "BUY":
            return (exit_price - entry) * qty
        return (entry - exit_price) * qty

    def close_trade(
        trade,
        exit_price,
        exit_time,
        exit_row,
        outcome,
        reason="-",
        gap=False,
    ):
        nonlocal capital, consecutive_losses

        remaining_qty = trade["remaining_qty"]

        if remaining_qty <= 0:
            return None

        gross = calculate_pnl(
            trade["direction"],
            trade["entry_price"],
            exit_price,
            remaining_qty,
        )

        exit_cost = estimated_cost(
            exit_price, remaining_qty
        )

        net = gross - exit_cost

        trade["realized_pnl"] += net
        trade["gross_realized"] += gross
        trade["remaining_qty"] = 0

        capital += net

        if trade["realized_pnl"] < 0:
            consecutive_losses += 1
        elif trade["realized_pnl"] > 0:
            consecutive_losses = 0

        entry_date = trade["entry_date"]

        daily_realized_pnl[entry_date] = (
            daily_realized_pnl.get(entry_date, 0.0)
            + trade["realized_pnl"]
        )

        if outcome in ("SL_HIT", "GAP_STOP"):
            reason = analyze_sl_reason(
                trade["entry_row"],
                exit_row,
                trade["direction"],
            )
            if gap:
                reason = "गैप ओपनिंग के कारण स्टॉप-लॉस के पार एग्जिट | " + reason

        record = {
            "Date": entry_date,
            "Entry Time": trade["entry_time"],
            "Exit Time": str(exit_time),
            "Direction": trade["direction"],
            "Entry": round(trade["entry_price"], 2),
            "Exit": round(float(exit_price), 2),
            "Qty": trade["qty"],
            "Capital Used": round(
                trade["capital_used"], 2
            ),
            "Outcome": outcome,
            "Gross PnL": round(
                trade["gross_realized"], 2
            ),
            "Costs": round(
                trade["total_costs"] + exit_cost, 2
            ),
            "PnL": round(
                trade["realized_pnl"], 2
            ),
            "Capital": round(capital, 2),
            "Risk Budget": round(
                trade["risk_budget"], 2
            ),
            "Planned Risk": round(
                trade["planned_risk"], 2
            ),
            "SL_Reason": reason,
            "Gap Exit": bool(gap),
        }

        return record

    def record_partial(
        trade, exit_price, qty, exit_row
    ):
        nonlocal capital

        if qty <= 0:
            return 0.0

        gross = calculate_pnl(
            trade["direction"],
            trade["entry_price"],
            exit_price,
            qty,
        )

        exit_cost = estimated_cost(
            exit_price, qty
        )

        net = gross - exit_cost

        trade["realized_pnl"] += net
        trade["gross_realized"] += gross
        trade["remaining_qty"] -= qty

        trade["total_costs"] += exit_cost
        capital += net

        return net

    for i in range(51, len(df)):
        prev_prev_row = df.iloc[i - 2]
        prev_row = df.iloc[i - 1]
        curr_row = df.iloc[i]

        current_date = curr_row["trade_date"]
        current_time = curr_row["trade_time"]

        if current_date not in daily_trade_counts:
            daily_trade_counts[current_date] = 0
            daily_realized_pnl[current_date] = 0.0
            daily_start_equity[current_date] = capital
            consecutive_losses = 0

        # ----------------------------------------------------
        # Manage existing trade first.
        # ----------------------------------------------------

        if active_trade is not None:

            trade = active_trade

            # Intraday forced exit.
            if is_intraday_interval and (
                current_date != trade["entry_date"]
                or current_time >= time(15, 15)
            ):
                exit_price = float(curr_row["open"])

                record = close_trade(
                    trade,
                    exit_price,
                    current_time,
                    curr_row,
                    "TIME_EXIT",
                    "इंट्राडे समय सीमा (3:15 PM) समाप्त होने पर स्क्वायर-ऑफ",
                )

                if record:
                    trades.append(record)

                active_trade = None
                equity_curve.append({
                    "Date": current_date,
                    "Equity": capital,
                })
                continue

            # Conservative gap-aware stop.
            if trade["direction"] == "BUY":
                stop_hit = curr_row["low"] <= trade["sl"]
                target1_hit = (
                    curr_row["high"] >= trade["target_1"]
                )
                target2_hit = (
                    curr_row["high"] >= trade["target_2"]
                )
                gap_through = (
                    curr_row["open"] < trade["sl"]
                )

            else:
                stop_hit = curr_row["high"] >= trade["sl"]
                target1_hit = (
                    curr_row["low"] <= trade["target_1"]
                )
                target2_hit = (
                    curr_row["low"] <= trade["target_2"]
                )
                gap_through = (
                    curr_row["open"] > trade["sl"]
                )

            if stop_hit:
                exit_price = (
                    float(curr_row["open"])
                    if gap_through
                    else float(trade["sl"])
                )

                outcome = (
                    "GAP_STOP"
                    if gap_through
                    else ("BREAKEVEN_EXIT" if trade["target1_done"] else "SL_HIT")
                )

                record = close_trade(
                    trade,
                    exit_price,
                    current_time,
                    curr_row,
                    outcome,
                    "Target 1 मिलने के बाद सुरक्षित ब्रेकइवन (Breakeven) एग्जिट" if trade["target1_done"] else "-",
                    gap=gap_through,
                )

                if record:
                    trades.append(record)

                active_trade = None

                equity_curve.append({
                    "Date": current_date,
                    "Equity": capital,
                })
                continue

            # Target 1: book 50% once.
            if target1_hit and not trade["target1_done"]:
                partial_qty = max(
                    1,
                    int(trade["qty"] * 0.50),
                )

                partial_qty = min(
                    partial_qty,
                    trade["remaining_qty"],
                )

                record_partial(
                    trade,
                    trade["target_1"],
                    partial_qty,
                    curr_row,
                )

                trade["target1_done"] = True

                if trade["direction"] == "BUY":
                    trade["sl"] = max(
                        trade["sl"],
                        trade["entry_price"]
                        + trade["entry_price"] * 0.0005,
                    )
                else:
                    trade["sl"] = min(
                        trade["sl"],
                        trade["entry_price"]
                        - trade["entry_price"] * 0.0005,
                    )

            # Target 2: close remaining quantity.
            if target2_hit and trade["remaining_qty"] > 0:
                record = close_trade(
                    trade,
                    trade["target_2"],
                    current_time,
                    curr_row,
                    "TARGET_2",
                )

                if record:
                    trades.append(record)

                active_trade = None

                equity_curve.append({
                    "Date": current_date,
                    "Equity": capital,
                })
                continue

            # Reversal exit: only when close confirms reversal.
            reversal, reversal_message = (
                detect_sudden_reversal(
                    curr_row, trade["direction"]
                )
            )

            if reversal:
                adverse_close = (
                    curr_row["close"] < trade["entry_price"]
                    if trade["direction"] == "BUY"
                    else curr_row["close"] > trade["entry_price"]
                )

                if adverse_close:
                    record = close_trade(
                        trade,
                        float(curr_row["close"]),
                        current_time,
                        curr_row,
                        "REVERSAL_EXIT",
                        reversal_message,
                    )

                    if record:
                        trades.append(record)

                    active_trade = None

                    equity_curve.append({
                        "Date": current_date,
                        "Equity": capital,
                    })
                    continue

        # ----------------------------------------------------
        # New entries: signal candle is previous completed bar.
        # Execution is at current candle OPEN.
        # ----------------------------------------------------

        if active_trade is None:

            if daily_trade_counts[current_date] >= max_daily_trades:
                continue

            day_start = daily_start_equity[current_date]

            day_loss_limit = (
                day_start * daily_loss_pct
            )

            if (
                daily_realized_pnl[current_date]
                <= -day_loss_limit
            ):
                continue

            if consecutive_losses >= consecutive_loss_limit:
                continue

            if is_intraday_interval:
                if (
                    current_time < time(9, 15)
                    or current_time >= time(14, 45)
                ):
                    continue

            buy_ready, sell_ready, _, _ = (
                run_unified_signal_engine(
                    prev_prev_row,
                    prev_row,
                )
            )

            if buy_ready and sell_ready:
                continue

            if not buy_ready and not sell_ready:
                continue

            direction = "BUY" if buy_ready else "SELL"

            entry_price = float(curr_row["open"])

            atr = prev_row["atr_14"]

            if pd.isna(atr) or atr <= 0:
                continue

            sl_price = compute_protective_sl(
                prev_row,
                direction,
                float(atr),
                entry_price,
            )

            stop_distance = (
                entry_price - sl_price
                if direction == "BUY"
                else sl_price - entry_price
            )

            if stop_distance <= 0:
                continue

            qty, planned_risk, risk_budget = (
                calculate_position_size(
                    capital,
                    entry_price,
                    sl_price,
                    risk_pct,
                )
            )

            if qty < 1:
                skipped_risk_trades += 1
                continue

            entry_cost = estimated_cost(
                entry_price, qty
            )

            capital -= entry_cost

            if direction == "BUY":
                target1 = (
                    entry_price + 1.5 * stop_distance
                )
                target2 = (
                    entry_price + 2.2 * stop_distance
                )
            else:
                target1 = (
                    entry_price - 1.5 * stop_distance
                )
                target2 = (
                    entry_price - 2.2 * stop_distance
                )

            capital_used = (
                entry_price * qty / 5.0
            )

            total_capital_deployed += capital_used

            active_trade = {
                "entry_date": current_date,
                "entry_time": str(current_time),
                "direction": direction,
                "entry_price": entry_price,
                "sl": float(sl_price),
                "target_1": float(target1),
                "target_2": float(target2),
                "qty": qty,
                "remaining_qty": qty,
                "capital_used": capital_used,
                "risk_budget": risk_budget,
                "planned_risk": planned_risk,
                "target1_done": False,
                "entry_row": prev_row.copy(),
                "realized_pnl": -entry_cost,
                "gross_realized": 0.0,
                "total_costs": entry_cost,
            }

            daily_trade_counts[current_date] += 1

        equity_curve.append({
            "Date": current_date,
            "Equity": capital,
        })

    # --------------------------------------------------------
    # Close remaining position at final available candle.
    # --------------------------------------------------------

    if active_trade is not None:
        last_row = df.iloc[-1]
        final_price = float(last_row["close"])

        record = close_trade(
            active_trade,
            final_price,
            last_row["trade_time"],
            last_row,
            "END_OF_DATA",
            "बैकटेस्ट अवधि समाप्त होने पर खुला ट्रेड बंद किया गया",
        )

        if record:
            trades.append(record)

        active_trade = None

    return (
        pd.DataFrame(trades),
        capital,
        total_capital_deployed,
        pd.DataFrame(equity_curve),
        skipped_risk_trades,
    )


# ============================================================
# PERFORMANCE METRICS
# ============================================================

def performance_metrics(trades_df, final_capital, equity_df, init_cap=INITIAL_CAPITAL):
    if trades_df.empty:
        return {
            "total": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "net_pnl": final_capital - init_cap,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    pnl = trades_df["PnL"].astype(float)

    wins = int((pnl > 0).sum())
    losses = int((pnl < 0).sum())

    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = abs(float(pnl[pnl < 0].sum()))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else 0.0

    win_rate = wins / len(trades_df) * 100

    max_drawdown = 0.0

    if not equity_df.empty:
        curve = equity_df["Equity"].astype(float)

        running_peak = curve.cummax()
        drawdown = (
            (running_peak - curve)
            / running_peak.replace(0, np.nan)
        ) * 100

        max_drawdown = float(
            drawdown.max()
        ) if drawdown.notna().any() else 0.0

    return {
        "total": len(trades_df),
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "net_pnl": final_capital - init_cap,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# STREAMLIT DASHBOARD
# ============================================================

st.title(
    "Master Pro ICT + SMC + Price Action Dashboard"
)

st.caption(
    "Research / Paper Backtest Mode — Live Trading is not enabled."
)

with st.sidebar:
    st.header("Market Settings")

    category = st.selectbox(
        "Select Market Category",
        list(MARKET_SYMBOLS.keys()),
    )

    selected_stock = st.selectbox(
        "Select Asset",
        list(MARKET_SYMBOLS[category].keys()),
    )

    symbol = MARKET_SYMBOLS[category][selected_stock]

    timeframe = st.selectbox(
        "Execution Timeframe",
        ["15m", "5m", "1h", "1d", "1mo"],
        index=0,
    )

    period_option = st.selectbox(
        "Backtest History Period",
        list(PERIOD_MAP.keys()),
        index=2,
    )

    daily_limit = st.slider(
        "Max Trades Per Day",
        min_value=1,
        max_value=15,
        value=MAX_DAILY_TRADES,
    )

    st.divider()

    st.header("Capital & Risk Controls")

    user_capital = st.number_input(
        "Initial Capital (₹)",
        min_value=10000.0,
        max_value=5000000.0,
        value=INITIAL_CAPITAL,
        step=10000.0,
    )

    risk_percent = st.slider(
        "Risk Per Trade (%)",
        min_value=0.5,
        max_value=3.0,
        value=1.5,
        step=0.25,
    )

    daily_loss_percent = st.slider(
        "Maximum Daily Loss (%)",
        min_value=1.0,
        max_value=6.0,
        value=4.0,
        step=0.5,
    )

    consecutive_limit = st.slider(
        "Stop After Consecutive Losses",
        min_value=2,
        max_value=10,
        value=5,
    )

    st.caption(
        "Risk limits are simulation controls. "
        "Actual gap losses can exceed planned risk."
    )


if st.button("Run Analysis", type="primary"):

    actual_period = PERIOD_MAP[period_option]

    with st.spinner("Downloading market data and calculating indicators..."):

        df_exec, api_note = fetch_data(
            symbol,
            period=actual_period,
            interval=timeframe,
        )

        if api_note:
            st.info(api_note)

        if df_exec.empty or len(df_exec) < 60:
            st.error(
                "डेटा उपलब्ध नहीं है या पर्याप्त candles नहीं हैं। "
                "कृपया दूसरा timeframe या period चुनें।"
            )

        else:
            df_ind = compute_all_indicators(df_exec)

            mtf_overall, monthly_b, daily_b, hourly_b = (
                get_mtf_bias(symbol)
            )

            latest_row = df_ind.iloc[-1]

            v_buy, v_sell = module_indicator_voting(
                latest_row
            )

            smc_bull, smc_bear = module_smc_ict(
                latest_row
            )

            rev_buy_alert, rev_buy_msg = (
                detect_sudden_reversal(
                    latest_row, "SELL"
                )
            )

            rev_sell_alert, rev_sell_msg = (
                detect_sudden_reversal(
                    latest_row, "BUY"
                )
            )

            (
                trades_df,
                final_capital,
                total_cap_used,
                equity_df,
                skipped_risk_trades,
            ) = run_backtest(
                df_ind,
                mtf_overall,
                initial_capital=user_capital,
                max_daily_trades=daily_limit,
                execution_interval=timeframe,
                risk_pct=risk_percent / 100,
                daily_loss_pct=daily_loss_percent / 100,
                consecutive_loss_limit=consecutive_limit,
            )

            st.subheader(
                "Unified Engine: Voting + SMC/ICT + Price Action + Reversal Radar"
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Buy / Sell Votes",
                f"{v_buy} / {v_sell}",
            )

            col2.metric(
                "MTF Bias (1M/1D/1H)",
                f"{monthly_b}/{daily_b}/{hourly_b}",
            )

            col3.metric(
                "SMC + ICT Signal",
                (
                    "BULLISH" if smc_bull
                    else "BEARISH" if smc_bear
                    else "NEUTRAL"
                ),
            )

            reversal_status = (
                "BULL REVERSAL" if rev_buy_alert
                else "BEAR REVERSAL" if rev_sell_alert
                else "STABLE"
            )

            col4.metric(
                "Reversal Radar",
                reversal_status,
            )

            st.caption(
                "Current MTF display is not reused as a fixed "
                "historical backtest bias. Historical signals use "
                "the execution-data MTF proxy."
            )

            st.divider()

            st.subheader(
                "Backtest Performance & Capital Summary"
            )

            if trades_df.empty:
                st.warning(
                    "इस अवधि में कोई valid trade execute नहीं हुआ। "
                    "Risk filter के कारण भी trades skip हो सकते हैं।"
                )

            metrics = performance_metrics(
                trades_df,
                final_capital,
                equity_df,
                init_cap=user_capital,
            )

            if not trades_df.empty:
                sl_df = trades_df[
                    trades_df["Outcome"].isin(
                        ["SL_HIT", "GAP_STOP"]
                    )
                ]

                reversal_df = trades_df[
                    trades_df["Outcome"] == "REVERSAL_EXIT"
                ]

                target_df = trades_df[
                    trades_df["Outcome"] == "TARGET_2"
                ]

                time_df = trades_df[
                    trades_df["Outcome"] == "TIME_EXIT"
                ]

                be_df = trades_df[
                    trades_df["Outcome"] == "BREAKEVEN_EXIT"
                ]

                end_df = trades_df[
                    trades_df["Outcome"] == "END_OF_DATA"
                ]

            else:
                sl_df = pd.DataFrame()
                reversal_df = pd.DataFrame()
                target_df = pd.DataFrame()
                time_df = pd.DataFrame()
                be_df = pd.DataFrame()
                end_df = pd.DataFrame()

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "कुल ट्रेड (Total Trades)",
                metrics["total"],
            )

            m2.metric(
                "Win Rate",
                f"{metrics['win_rate']:.2f}%",
            )

            m3.metric(
                "Profit Factor",
                (
                    "∞"
                    if np.isinf(metrics["profit_factor"])
                    else f"{metrics['profit_factor']:.2f}"
                ),
            )

            m4.metric(
                "Max Drawdown",
                f"{metrics['max_drawdown']:.2f}%",
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Net PnL",
                f"₹{metrics['net_pnl']:,.2f}",
            )

            c2.metric(
                "Final Capital",
                f"₹{final_capital:,.2f}",
            )

            c3.metric(
                "Capital Used (Estimated Margin)",
                f"₹{total_cap_used:,.2f}",
            )

            st.divider()

            st.subheader(
                "Exit Classification — अलग-अलग गिनती"
            )

            x1, x2, x3, x4, x5 = st.columns(5)

            x1.metric(
                "Actual SL Hits",
                len(sl_df),
            )

            x2.metric(
                "Reversal Exits",
                len(reversal_df),
            )

            x3.metric(
                "Target 2",
                len(target_df),
            )

            x4.metric(
                "Time Exits",
                len(time_df),
            )

            x5.metric(
                "Breakeven",
                len(be_df),
            )

            st.caption(
                f"Risk filter से छोड़े गए trades: {skipped_risk_trades} | "
                f"अंतिम candle पर बंद हुए trades: {len(end_df)}"
            )

            st.divider()

            if not trades_df.empty:

                # ----------------------------------------------------
                # MOBILE-FRIENDLY HINDI SL HIT REASONS CARDS
                # ----------------------------------------------------
                if not sl_df.empty:
                    st.subheader(
                        "स्टॉप-लॉस (SL Hit) होने के कारण — हिंदी विवरण (Mobile View)"
                    )

                    for idx, (_, row) in enumerate(sl_df.iterrows(), start=1):
                        with st.container(border=True):
                            st.markdown(
                                f"#### #{idx} | तारीख: {row['Date']} ({row['Direction']})"
                            )
                            st.markdown(
                                f"**एंट्री समय:** `{row['Entry Time']}` ➔ **एग्जिट समय:** `{row['Exit Time']}`"
                            )
                            st.markdown(
                                f"**एंट्री प्राइस:** `₹{row['Entry']}` ➔ **SL एग्जिट प्राइस:** `₹{row['Exit']}`"
                            )
                            st.markdown(
                                f"**कुल नुकसान (Net PnL):** :red[**₹{row['PnL']:,.2f}**] (बची हुई कैपिटल: ₹{row['Capital']:,.2f})"
                            )
                            st.info(
                                f"**SL हिट होने का मुख्य कारण:**\n\n{row['SL_Reason']}"
                            )
                            st.caption(
                                f"एग्जिट प्रकार: {row['Outcome']} | निर्धारित रिस्क: ₹{row['Planned Risk']:.2f} | ब्रोकरेज/चार्ज: ₹{row['Costs']:.2f}"
                            )

                if not reversal_df.empty:
                    st.subheader(
                        "रिवर्सल एग्जिट विवरण (Reversal Exit Details)"
                    )

                    for idx, (_, row) in enumerate(reversal_df.iterrows(), start=1):
                        with st.container(border=True):
                            st.markdown(
                                f"**#{idx} | {row['Date']}** | `{row['Direction']}` | Entry: `{row['Entry']}` ➔ Exit: `{row['Exit']}` | PnL: **₹{row['PnL']:,.2f}**"
                            )
                            st.markdown(
                                f"**कारण:** {row['SL_Reason']}"
                            )

                st.divider()

                st.subheader("Complete Trade History")

                st.dataframe(
                    trades_df,
                    use_container_width=True,
                    hide_index=True,
                )

                csv = trades_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Trade History CSV",
                    data=csv,
                    file_name="master_pro_backtest_trades.csv",
                    mime="text/csv",
                )

                if not equity_df.empty:
                    st.subheader("Equity Curve")

                    chart_df = equity_df.copy()

                    chart_df["Trade Number"] = np.arange(
                        len(chart_df)
                    )

                    st.line_chart(
                        chart_df.set_index("Trade Number")[
                            ["Equity"]
                        ]
                    )

            st.divider()

            st.subheader("Latest Market Data")

            latest_display = pd.DataFrame(
                {
                    "Metric": [
                        "Close",
                        "ATR 14",
                        "RSI 14",
                        "ADX",
                        "MACD",
                        "VWAP Proxy",
                        "Volume Profile POC Proxy",
                        "Historical MTF Proxy",
                    ],
                    "Value": [
                        latest_row["close"],
                        latest_row["atr_14"],
                        latest_row["rsi_14"],
                        latest_row["adx"],
                        latest_row["macd"],
                        latest_row["vwap"],
                        latest_row["vp_poc"],
                        latest_row["mtf_bias"],
                    ],
                }
            )

            st.dataframe(
                latest_display,
                use_container_width=True,
                hide_index=True,
            )

            st.warning(
                "महत्वपूर्ण: यह historical research/paper-backtest है। "
                "Yahoo Finance डेटा में वास्तविक bid/ask footprint, "
                "Level-2 order book या verified institutional flow उपलब्ध "
                "होना सुनिश्चित नहीं है। Index point simulation को "
                "वास्तविक tradable contract PnL न मानें। "
                "Live trading इस code में सक्षम नहीं है।"
            )

else:
    st.info(
        "Market चुनें और Run Analysis दबाएँ। "
        "पहली बार डेटा डाउनलोड होने में कुछ समय लग सकता है।"
    )
