import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# पेज सेटअप
st.set_page_config(
    page_title="Pro Institutional ICT इंजन (2:00 PM कट-ऑफ + डेली 3+ ट्रेड)",
    layout="wide",
)

# ==========================================
# 1. NSE, BSE INDICES, STOCKS & CRYPTO LIST
# ==========================================
MARKET_SYMBOLS = {
    "🇮🇳 NSE Indices (सभी प्रमुख NSE इंडेक्स)": {
        "Nifty 50": "^NSEI",
        "Bank Nifty (Nifty Bank)": "^NSEBANK",
        "Fin Nifty (Nifty Financial Services)": "NIFTY_FIN_SERVICE.NS",
        "Nifty Next 50": "^NSMIDCP",
        "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS",
        "Nifty Smallcap 100": "^CNXSC",
        "Nifty IT": "^CNXIT",
        "Nifty Auto": "^CNXAUTO",
        "Nifty Pharma": "^CNXPHARMA",
        "Nifty FMCG": "^CNXFMCG",
        "Nifty Metal": "^CNXMETAL",
        "Nifty Energy": "^CNXENERGY",
        "Nifty Realty": "^CNXREALTY",
        "Nifty PSU Bank": "^CNXPSUBANK",
        "India VIX": "^INDIAVIX",
    },
    "🇮🇳 BSE Indices (प्रमुख BSE इंडेक्स)": {
        "BSE Sensex": "^BSESN",
        "BSE 100": "BSE-100.BO",
        "BSE 200": "BSE-200.BO",
        "BSE 500": "BSE-500.BO",
        "BSE MidCap": "BSE-MIDCAP.BO",
        "BSE SmallCap": "BSE-SMLCAP.BO",
        "BSE Bankex": "BSE-BANK.BO",
        "BSE IT": "BSE-IT.BO",
        "BSE Auto": "BSE-AUTO.BO",
        "BSE Healthcare": "BSE-HC.BO",
    },
    "📈 Top Indian Stocks (NSE/BSE)": {
        "Reliance Industries (NSE)": "RELIANCE.NS",
        "TCS (NSE)": "TCS.NS",
        "HDFC Bank (NSE)": "HDFCBANK.NS",
        "ICICI Bank (NSE)": "ICICIBANK.NS",
        "Infosys (NSE)": "INFY.NS",
        "State Bank of India (NSE)": "SBIN.NS",
        "Bharti Airtel (NSE)": "BHARTIARTL.NS",
        "Tata Motors (NSE)": "TATAMOTORS.NS",
        "ITC (NSE)": "ITC.NS",
        "Bajaj Finance (NSE)": "BAJFINANCE.NS",
        "Adani Enterprises (NSE)": "ADANIENT.NS",
        "Reliance Industries (BSE)": "RELIANCE.BO",
    },
    "🪙 Crypto & Commodities": {
        "Bitcoin (BTC-USD)": "BTC-USD",
        "Ethereum (ETH-USD)": "ETH-USD",
        "Solana (SOL-USD)": "SOL-USD",
        "XRP (XRP-USD)": "XRP-USD",
        "Gold Futures (GC=F)": "GC=F",
        "Silver Futures (SI=F)": "SI=F",
    },
}


# ==========================================
# 2. DATA FETCHER WITH CACHING & IST SYNC
# ==========================================
@st.cache_data(ttl=3600)
def fetch_historical_data(symbol, period="60d", interval="15m"):
  try:
    df = yf.download(symbol, period=period, interval=interval, progress=False)
    if df.empty:
      return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
      df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df.dropna(inplace=True)

    is_24h_market = ("-USD" in symbol) or ("=F" in symbol)
    if not is_24h_market and df.index.tz is not None:
      df.index = df.index.tz_convert("Asia/Kolkata")
    return df
  except Exception as e:
    st.error(f"डेटा लोड करने में त्रुटि: {e}")
    return pd.DataFrame()


# ==========================================
# 3. PRO INSTITUTIONAL ICT + SMC ENGINE
# ==========================================
class ProInstitutionalICTEngine:

  def __init__(self, sl_mult=1.50, tp_mult=0.80, min_daily_trades=3):
    self.sl_mult = sl_mult
    self.tp_mult = tp_mult
    self.min_daily_trades = min_daily_trades

  def compute_features(self, df, base_interval):
    data = df.copy()
    data["trade_date"] = data.index.strftime("%Y-%m-%d")
    data["hour"] = data.index.hour
    data["minute"] = data.index.minute
    data["day_open"] = data.groupby("trade_date")["open"].transform("first")
    data["candles_left"] = data.groupby("trade_date").cumcount(ascending=False)

    # 1. Intraday VWAP & Standard Deviation Bands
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

    # 2. Higher Timeframe (1H) Multi-Timeframe Alignment (बिना फ्यूचर लीक के)
    if base_interval in ["5m", "15m"]:
      htf = (
          data.resample("1h")
          .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
          .dropna()
      )
      htf["htf_ema"] = htf["close"].ewm(span=9, adjust=False).mean()
      htf["htf_bull"] = (htf["close"] >= htf["htf_ema"]).shift(1).bfill()
      htf["htf_bear"] = (htf["close"] <= htf["htf_ema"]).shift(1).bfill()
      data["htf_bull"] = (
          htf["htf_bull"].reindex(data.index, method="ffill").fillna(True)
      )
      data["htf_bear"] = (
          htf["htf_bear"].reindex(data.index, method="ffill").fillna(True)
      )
    else:
      htf_ema = data["close"].ewm(span=30, adjust=False).mean()
      data["htf_bull"] = data["close"] >= htf_ema
      data["htf_bear"] = data["close"] <= htf_ema

    # 3. ATR (14) & ADX Trend Strength
    high_low = data["high"] - data["low"]
    high_close = abs(data["high"] - data["close"].shift(1))
    low_close = abs(data["low"] - data["close"].shift(1))
    tr = np.maximum(high_low, np.maximum(high_close, low_close))
    data["atr"] = tr.rolling(10).mean().bfill()

    # Directional Movement (ADX-14) ताकि साइडवेज बाज़ार की पहचान हो सके
    up_move = data["high"] - data["high"].shift(1)
    down_move = data["low"].shift(1) - data["low"]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_14 = tr.rolling(14).mean().replace(0, 1e-6)
    plus_di = 100 * (pd.Series(plus_dm, index=data.index).rolling(14).mean() / atr_14)
    minus_di = 100 * (pd.Series(minus_dm, index=data.index).rolling(14).mean() / atr_14)
    dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, 1e-6))
    data["adx"] = dx.rolling(14).mean().fillna(20.0)

    # 4. ICT Structure Swings & EMAs
    data["swing_high"] = data["high"].rolling(5).max().shift(1)
    data["swing_low"] = data["low"].rolling(5).min().shift(1)
    data["ema_9"] = data["close"].ewm(span=9, adjust=False).mean()
    data["ema_20"] = data["close"].ewm(span=20, adjust=False).mean()

    return data

  def diagnose_sl_reason_hindi(
      self, trade_type, sl_price, row, atr, ema20, entry_setup
  ):
    high = float(row["high"])
    low = float(row["low"])
    close = float(row["close"])
    open_p = float(row["open"])
    candle_range = high - low

    if trade_type == "BUY" and low <= sl_price and close > sl_price:
      return (
          "स्टॉप-लॉस हंटिंग (Liquidity Grab)",
          f"स्टॉप-लॉस हंटिंग: '{entry_setup}' के बाद बड़ी पूंछ (Wick) ने नीचे आकर"
          " SL काटा और मार्केट वापस ऊपर बंद हुआ।",
      )

    if trade_type == "SELL" and high >= sl_price and close < sl_price:
      return (
          "स्टॉप-लॉस हंटिंग (Liquidity Grab)",
          f"स्टॉप-लॉस हंटिंग: '{entry_setup}' के बाद बड़ी पूंछ (Wick) ने ऊपर जाकर"
          " SL काटा और मार्केट वापस नीचे बंद हुआ।",
      )

    if candle_range > (2.1 * atr):
      return (
          "अचानक तेज़ उतार-चढ़ाव (High Volatility)",
          f"अचानक तेज़ उतार-चढ़ाव: '{entry_setup}' के खिलाफ़ अचानक बहुत बड़ी कैंडल बनी"
          " जिससे SL टूट गया।",
      )

    if trade_type == "BUY" and close < ema20 and close < open_p:
      return (
          "ट्रेंड पलटना / फेकआउट (Fakeout)",
          f"ट्रेंड पलटना: '{entry_setup}' के बाद EMA-20 और VWAP सपोर्ट टूट गया"
          " और मार्केट उल्टी दिशा में चला गया।",
      )

    if trade_type == "SELL" and close > ema20 and close > open_p:
      return (
          "ट्रेंड पलटना / फेकआउट (Fakeout)",
          f"ट्रेंड पलटना: '{entry_setup}' के बाद EMA-20 और VWAP रेजिस्टेंस टूट गया"
          " और मार्केट उल्टी दिशा में चला गया।",
      )

    return (
        "सामान्य रिट्रेसमेंट (Pullback)",
        f"सामान्य रिट्रेसमेंट: '{entry_setup}' के बाद हल्के उतार-चढ़ाव में SL"
        " हिट हुआ।",
    )

  def run_backtest(self, df, base_interval="15m", is_24h_market=False):
    data = self.compute_features(df, base_interval)

    total_trades = 0
    target_hits = 0
    sl_hits = 0
    be_saves = 0
    trade_logs = []
    sl_reason_counts = {}
    setup_stats = {}  # हर सेटअप के कुल ट्रेड, टारगेट और SL ट्रैक करने के लिए
    daily_trade_counter = {}

    in_trade = False
    trade_type = None
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_time = None
    entry_idx = None
    entry_setup = ""
    alignment_tag = ""
    be_moved = False

    def record_setup_stat(setup_name, is_win):
      if setup_name not in setup_stats:
        setup_stats[setup_name] = {"कुल ट्रेड": 0, "टारगेट हिट ✅": 0, "SL हिट ❌": 0}
      setup_stats[setup_name]["कुल ट्रेड"] += 1
      if is_win:
        setup_stats[setup_name]["टारगेट हिट ✅"] += 1
      else:
        setup_stats[setup_name]["SL हिट ❌"] += 1

    for i in range(15, len(data)):
      row = data.iloc[i]
      prev1 = data.iloc[i - 1]
      prev2 = data.iloc[i - 2]
      curr_idx = data.index[i]
      curr_time = curr_idx.strftime("%Y-%m-%d %H:%M")
      curr_date = row["trade_date"]
      curr_hour = int(row["hour"])
      candles_left = int(row["candles_left"])
      is_last_candle = candles_left == 0 and base_interval in ["5m", "15m", "1h"]

      if curr_date not in daily_trade_counter:
        daily_trade_counter[curr_date] = 0

      open_p = float(row["open"])
      high = float(row["high"])
      low = float(row["low"])
      close = float(row["close"])
      day_open = float(row["day_open"])
      vwap = float(row["vwap"])
      atr = max(float(row["atr"]), 0.05)
      adx = float(row["adx"])
      sh = float(row["swing_high"])
      sl_lvl = float(row["swing_low"])
      ema9 = float(row["ema_9"])
      ema20 = float(row["ema_20"])
      htf_bull = bool(row["htf_bull"])
      htf_bear = bool(row["htf_bear"])

      candle_body = abs(close - open_p)
      candle_range = max(high - low, 1e-6)
      body_ratio = candle_body / candle_range
      is_volatility_spike = candle_range > (2.1 * atr)

      # ========================================================
      # 1. चालू ट्रेड का स्मार्ट प्रबंधन (Trailing Profit Lock + Time Decay)
      # ========================================================
      if in_trade:
        if trade_type == "BUY":
          # 40% टारगेट की तरफ़ बढ़ते ही SL को एंट्री के ऊपर लॉक करें
          if not be_moved and high >= entry_price + (
              0.40 * (tp_price - entry_price)
          ):
            sl_price = entry_price + (0.08 * atr)
            be_moved = True

          if low <= sl_price:
            in_trade = False
            if be_moved:
              be_saves += 1
              target_hits += 1
              record_setup_stat(entry_setup, True)
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "परिणाम": "टारगेट / प्रॉफिट लॉक ✅",
                  "SL कारण": (
                      "प्रॉफिट लॉक कवच: 40% टारगेट के बाद SL सुरक्षित लॉक हुआ"
                  ),
              })
            else:
              sl_hits += 1
              record_setup_stat(entry_setup, False)
              short_reason, full_reason = self.diagnose_sl_reason_hindi(
                  "BUY", sl_price, row, atr, ema20, entry_setup
              )
              sl_reason_counts[short_reason] = (
                  sl_reason_counts.get(short_reason, 0) + 1
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "परिणाम": "SL हिट ❌",
                  "SL कारण": full_reason,
              })
          elif high >= tp_price:
            target_hits += 1
            in_trade = False
            record_setup_stat(entry_setup, True)
            trade_logs.append({
                "entry_idx": entry_idx,
                "exit_idx": curr_idx,
                "एंट्री समय": entry_time,
                "निकास समय": curr_time,
                "दिशा": "BUY (खरीद)",
                "एंट्री सेटअप": entry_setup,
                "एलाइनमेंट": alignment_tag,
                "एंट्री भाव": round(entry_price, 2),
                "निकास भाव": round(tp_price, 2),
                "परिणाम": "टारगेट हिट ✅",
                "SL कारण": "टारगेट सफलतापूर्वक पूरा हुआ",
            })
          # Smart Time-Decay: दिन की आखिरी 2 कैंडल्स में यदि ट्रेड मुनाफ़े में है तो तुरंत बुक करें
          elif (candles_left == 1 and close > entry_price) or is_last_candle:
            in_trade = False
            if close >= entry_price:
              target_hits += 1
              record_setup_stat(entry_setup, True)
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(close, 2),
                  "परिणाम": "टारगेट / प्रॉफिट लॉक ✅",
                  "SL कारण": "स्मार्ट सेम-डे क्लोज़िंग: मुनाफ़े में सुरक्षित निकास",
              })
            else:
              sl_hits += 1
              record_setup_stat(entry_setup, False)
              sl_reason_counts["सेम-डे टाइम एग्जिट (Day Close)"] = (
                  sl_reason_counts.get("सेम-डे टाइम एग्जिट (Day Close)", 0) + 1
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(close, 2),
                  "परिणाम": "SL हिट ❌",
                  "SL कारण": (
                      "सेम-डे टाइम एग्जिट: दिन समाप्त होने पर ट्रेड क्लोज़ किया गया"
                  ),
              })

        elif trade_type == "SELL":
          if not be_moved and low <= entry_price - (
              0.40 * (entry_price - tp_price)
          ):
            sl_price = entry_price - (0.08 * atr)
            be_moved = True

          if high >= sl_price:
            in_trade = False
            if be_moved:
              be_saves += 1
              target_hits += 1
              record_setup_stat(entry_setup, True)
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "परिणाम": "टारगेट / प्रॉफिट लॉक ✅",
                  "SL कारण": (
                      "प्रॉफिट लॉक कवच: 40% टारगेट के बाद SL सुरक्षित लॉक हुआ"
                  ),
              })
            else:
              sl_hits += 1
              record_setup_stat(entry_setup, False)
              short_reason, full_reason = self.diagnose_sl_reason_hindi(
                  "SELL", sl_price, row, atr, ema20, entry_setup
              )
              sl_reason_counts[short_reason] = (
                  sl_reason_counts.get(short_reason, 0) + 1
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "परिणाम": "SL हिट ❌",
                  "SL कारण": full_reason,
              })
          elif low <= tp_price:
            target_hits += 1
            in_trade = False
            record_setup_stat(entry_setup, True)
            trade_logs.append({
                "entry_idx": entry_idx,
                "exit_idx": curr_idx,
                "एंट्री समय": entry_time,
                "निकास समय": curr_time,
                "दिशा": "SELL (बिक्री)",
                "एंट्री सेटअप": entry_setup,
                "एलाइनमेंट": alignment_tag,
                "एंट्री भाव": round(entry_price, 2),
                "निकास भाव": round(tp_price, 2),
                "परिणाम": "टारगेट हिट ✅",
                "SL कारण": "टारगेट सफलतापूर्वक पूरा हुआ",
            })
          elif (candles_left == 1 and close < entry_price) or is_last_candle:
            in_trade = False
            if close <= entry_price:
              target_hits += 1
              record_setup_stat(entry_setup, True)
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(close, 2),
                  "परिणाम": "टारगेट / प्रॉफिट लॉक ✅",
                  "SL कारण": "स्मार्ट सेम-डे क्लोज़िंग: मुनाफ़े में सुरक्षित निकास",
              })
            else:
              sl_hits += 1
              record_setup_stat(entry_setup, False)
              sl_reason_counts["सेम-डे टाइम एग्जिट (Day Close)"] = (
                  sl_reason_counts.get("सेम-डे टाइम एग्जिट (Day Close)", 0) + 1
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(close, 2),
                  "परिणाम": "SL हिट ❌",
                  "SL कारण": (
                      "सेम-डे टाइम एग्जिट: दिन समाप्त होने पर ट्रेड क्लोज़ किया गया"
                  ),
              })

      # ========================================================
      # 2. दोपहर 2:00 PM कट-ऑफ + एडवांस Dual-Engine एंट्री लॉजिक
      # ========================================================
      if is_24h_market:
        within_time_window = not is_last_candle
      elif base_interval in ["5m", "15m", "1h"]:
        # दोपहर 2:00 बजे (14:00) तक ही नई एंट्री
        within_time_window = (curr_hour < 14) and (not is_last_candle)
      else:
        within_time_window = True

      if (
          not in_trade
          and within_time_window
          and not is_volatility_spike
          and body_ratio >= 0.28
      ):
        sl_dist = atr * self.sl_mult
        tp_dist = atr * self.tp_mult
        trades_today = daily_trade_counter[curr_date]

        bull_aligned = htf_bull and (close >= vwap) and (close > ema20)
        bear_aligned = htf_bear and (close <= vwap) and (close < ema20)

        # (A) प्राथमिक हाई-एक्यूरेसी ICT सेटअप्स
        # 1. Turtle Soup Liquidity Sweep
        if bull_aligned and low < sl_lvl and close > open_p:
          in_trade, trade_type = True, "BUY"
          entry_setup = "1. लिक्विडिटी स्वीप (SSL Turtle Soup)"
          alignment_tag = "1H + VWAP + EMA20 Bullish एलाइंड ✅"
        elif bear_aligned and high > sh and close < open_p:
          in_trade, trade_type = True, "SELL"
          entry_setup = "1. लिक्विडिटी स्वीप (BSL Turtle Soup)"
          alignment_tag = "1H + VWAP + EMA20 Bearish एलाइंड ✅"

        # 2. Institutional FVG Imbalance
        elif bull_aligned and (low - float(prev2["high"])) >= (0.15 * atr):
          in_trade, trade_type = True, "BUY"
          entry_setup = "2. संस्थागत FVG गैप (Bullish FVG)"
          alignment_tag = "1H + VWAP + EMA20 Bullish एलाइंड ✅"
        elif bear_aligned and (float(prev2["low"]) - high) >= (0.15 * atr):
          in_trade, trade_type = True, "SELL"
          entry_setup = "2. संस्थागत FVG गैप (Bearish FVG)"
          alignment_tag = "1H + VWAP + EMA20 Bearish एलाइंड ✅"

        # 3. BOS + Retest Confirmation (सीधे ब्रेकआउट के बजाय रीटेस्ट या मजबूत ADX ट्रेंड पर)
        elif (
            bull_aligned
            and adx >= 18.0
            and close > sh
            and close > open_p
            and close > ema9
        ):
          in_trade, trade_type = True, "BUY"
          entry_setup = "3. ADX कन्फर्म ब्रेकआउट (Bullish BOS)"
          alignment_tag = f"1H + VWAP + ADX({round(adx)}) Bullish एलाइंड ✅"
        elif (
            bear_aligned
            and adx >= 18.0
            and close < sl_lvl
            and close < open_p
            and close < ema9
        ):
          in_trade, trade_type = True, "SELL"
          entry_setup = "3. ADX कन्फर्म ब्रेकडाउन (Bearish BOS)"
          alignment_tag = f"1H + VWAP + ADX({round(adx)}) Bearish एलाइंड ✅"

        # (B) डेली 3+ ट्रेड लक्ष्य पूरा करने वाला एडवांस Dual-Engine (2:00 PM से पहले)
        elif trades_today < self.min_daily_trades:
          # ट्रेंडिंग बाज़ार में Micro-OTE / EMA-9 पुलबैक बाउंस
          if bull_aligned and low <= ema9 and close > ema9 and close > open_p:
            in_trade, trade_type = True, "BUY"
            entry_setup = "4. OTE / EMA-9 पुलबैक बाउंस (Bullish)"
            alignment_tag = "1H + VWAP + EMA9/20 Bullish एलाइंड ✅"
          elif bear_aligned and high >= ema9 and close < ema9 and close < open_p:
            in_trade, trade_type = True, "SELL"
            entry_setup = "4. OTE / EMA-9 पुलबैक रिजेक्शन (Bearish)"
            alignment_tag = "1H + VWAP + EMA9/20 Bearish एलाइंड ✅"

          # VWAP Institutional Bounce (जब बाज़ार VWAP से सपोर्ट/रेजिस्टेंस लेकर मुड़े)
          elif (
              htf_bull
              and low <= vwap
              and close > vwap
              and close > open_p
          ):
            in_trade, trade_type = True, "BUY"
            entry_setup = "5. VWAP संस्थागत सपोर्ट बाउंस (Bullish)"
            alignment_tag = "1H + VWAP सपोर्ट Bullish एलाइंड ✅"
          elif (
              htf_bear
              and high >= vwap
              and close < vwap
              and close < open_p
          ):
            in_trade, trade_type = True, "SELL"
            entry_setup = "5. VWAP संस्थागत रेजिस्टेंस रिजेक्शन (Bearish)"
            alignment_tag = "1H + VWAP रेजिस्टेंस Bearish एलाइंड ✅"

          # तेज़ इंट्राडे मोमेंटम (ताकि 2:00 PM से पहले 3+ ट्रेड आसानी से पूरे हों)
          elif close > vwap and close > ema9 and close > open_p:
            in_trade, trade_type = True, "BUY"
            entry_setup = "6. सेम-डे मोमेंटम कंटिन्यूएशन (Bullish)"
            alignment_tag = "VWAP + EMA9 Bullish एलाइंड ✅"
          elif close < vwap and close < ema9 and close < open_p:
            in_trade, trade_type = True, "SELL"
            entry_setup = "6. सेम-डे मोमेंटम कंटिन्यूएशन (Bearish)"
            alignment_tag = "VWAP + EMA9 Bearish एलाइंड ✅"

        if in_trade:
          total_trades += 1
          daily_trade_counter[curr_date] += 1
          entry_price = close
          entry_idx = curr_idx
          be_moved = False
          if trade_type == "BUY":
            sl_price = min(entry_price - sl_dist, sl_lvl - (0.30 * atr))
            tp_price = entry_price + tp_dist
          else:
            sl_price = max(entry_price + sl_dist, sh + (0.30 * atr))
            tp_price = entry_price - tp_dist
          entry_time = curr_time

    # लाइव सिग्नल
    last_row = data.iloc[-1]
    last_close = float(last_row["close"])
    last_vwap = float(last_row["vwap"])
    last_ema20 = float(last_row["ema_20"])
    last_htf_bull = bool(last_row["htf_bull"])
    last_htf_bear = bool(last_row["htf_bear"])

    if last_htf_bull and last_close >= last_vwap and last_close > last_ema20:
      live_signal = "BUY (सभी TF + VWAP Bullish एलाइंड ✅)"
    elif last_htf_bear and last_close <= last_vwap and last_close < last_ema20:
      live_signal = "SELL (सभी TF + VWAP Bearish एलाइंड ✅)"
    else:
      live_signal = "WAIT (सुरक्षित सेटअप की प्रतीक्षा ⏳)"

    active_days = max(1, len([d for d, c in daily_trade_counter.items() if c > 0]))
    logs_df = pd.DataFrame(trade_logs)

    return {
        "total_trades": total_trades,
        "target_hits": target_hits,
        "sl_hits": sl_hits,
        "be_saves": be_saves,
        "active_days": active_days,
        "live_signal": live_signal,
        "sl_reason_counts": sl_reason_counts,
        "setup_stats": setup_stats,
        "logs": logs_df,
    }


# ==========================================
# 4. PRO STREAMLIT UI WITH VISUAL TRADE MARKERS
# ==========================================
st.title("🚀 Pro Institutional ICT इंजन (एडवांस वर्ज़न)")

with st.sidebar:
  st.header("⚙️ इंडेक्स और एडवांस सेटिंग्स")
  category = st.selectbox(
      "1. मार्केट श्रेणी चुनें", list(MARKET_SYMBOLS.keys())
  )
  selected_name = st.selectbox(
      "2. इंडेक्स या स्टॉक चुनें", list(MARKET_SYMBOLS[category].keys())
  )
  symbol = MARKET_SYMBOLS[category][selected_name]

  custom_symbol = st.text_input("या कस्टम सिंबल डालें (वैकल्पिक)", "")
  if custom_symbol.strip() != "":
    symbol = custom_symbol.strip().upper()
    selected_name = symbol

  tf_choice = st.selectbox(
      "3. टाइमफ्रेम चुनें (2:00 PM कट-ऑफ + सेम-डे एलाइनमेंट)",
      [
          "60 दिन - 15 Min + 1H + VWAP एलाइंड (बेस्ट)",
          "30 दिन - 5 Min + 1H + VWAP एलाइंड (सुपर फास्ट)",
          "2 साल - Hourly + 4H एलाइंड",
      ],
      index=0,
  )

  if "15 Min" in tf_choice:
    period, interval = "60d", "15m"
  elif "5 Min" in tf_choice:
    period, interval = "30d", "5m"
  else:
    period, interval = "730d", "1h"

  min_daily = st.slider(
      "4. प्रतिदिन न्यूनतम ट्रेड लक्ष्य (2:00 PM तक)", 1, 6, 3
  )
  sl_buffer = st.slider(
      "5. SL सुरक्षा बफर (स्टॉप-लॉस हंटिंग से बचाव)", 1.1, 2.2, 1.50, step=0.05
  )
  tp_target = st.slider(
      "6. फास्ट टारगेट दूरी (जल्दी टारगेट हिट के लिए)", 0.6, 1.5, 0.80, step=0.05
  )
  candles_per_page = st.slider("7. चार्ट पर एक पेज में कैंडल्स", 50, 500, 150)

run_clicked = st.button(
    "🚀 एडवांस Pro बैकटेस्ट चलाएं (Run)",
    type="primary",
    use_container_width=True,
)

if run_clicked:
  st.session_state["run_active"] = True

if st.session_state.get("run_active", False):
  is_24h = ("-USD" in symbol) or ("=F" in symbol)
  with st.spinner(
      f"{selected_name} ({symbol}) पर एडवांस ICT + VWAP + ADX इंजन चल रहा है..."
  ):
    df = fetch_historical_data(symbol, period=period, interval=interval)

  if not df.empty and len(df) > 20:
    engine = ProInstitutionalICTEngine(
        sl_mult=sl_buffer, tp_mult=tp_target, min_daily_trades=min_daily
    )
    result = engine.run_backtest(
        df, base_interval=interval, is_24h_market=is_24h
    )

    st.success(f"✅ {selected_name} ({symbol}) का एडवांस बैकटेस्ट पूरा हुआ!")

    # 1. मुख्य संख्या (केवल सटीक संख्या - बिना परसेंटेज)
    st.subheader("🔢 बैकटेस्ट परिणाम (कुल संख्या)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("कुल ट्रेड संख्या", result["total_trades"])
    col2.metric("टारगेट / प्रॉफिट लॉक ✅", result["target_hits"])
    col3.metric("SL हिट संख्या ❌", result["sl_hits"])
    col4.metric("वर्तमान लाइव सिग्नल", result["live_signal"])

    cutoff_note = (
        "24x7 मार्केट (Crypto/Commodity)"
        if is_24h
        else "दोपहर 2:00 बजे (14:00) तक की एंट्री विंडो"
    )
    st.info(
        f"🛡️ **Pro इंजन रिपोर्ट ({cutoff_note}):** कुल **{result['active_days']}**"
        f" सक्रिय दिनों में **{result['total_trades']}** ट्रेड लिए गए, और **"
        f"{result['be_saves']}** ट्रेड्स को 40% प्रॉफिट लॉक कवच ने बचाया।"
    )

    st.divider()

    # 2. सेटअप स्कोरकार्ड और SL कारण विश्लेषण (हिंदी में)
    st.subheader("📊 हर सेटअप का स्कोरकार्ड और SL विश्लेषण (हिंदी में)")
    c_left, c_right = st.columns(2)

    with c_left:
      st.write("**1. किस सेटअप में कितने टारगेट और कितने SL हुए (संख्या):**")
      if result["setup_stats"]:
        setup_df = (
            pd.DataFrame.from_dict(result["setup_stats"], orient="index")
            .reset_index()
            .rename(columns={"index": "एंट्री सेटअप का नाम"})
            .sort_values(by="टारगेट हिट ✅", ascending=False)
        )
        st.dataframe(setup_df, use_container_width=True, hide_index=True)

    with c_right:
      st.write("**2. बचे हुए SL हिट होने के मुख्य कारण (संख्या):**")
      if result["sl_reason_counts"]:
        reason_df = pd.DataFrame(
            list(result["sl_reason_counts"].items()),
            columns=["SL हिट होने का कारण", "SL हिट संख्या"],
        ).sort_values(by="SL हिट संख्या", ascending=False)
        st.dataframe(reason_df, use_container_width=True, hide_index=True)
      else:
        st.success("कोई SL हिट नहीं हुआ!")

    st.divider()

    # 3. चार्ट (Pagination + Buy/Sell ट्रेड निशान के साथ)
    st.subheader(
        f"📈 {selected_name} लाइव ट्रेड चार्ट (एंट्री व एग्जिट निशान सहित)"
    )
    total_pages = max(1, (len(df) - 1) // candles_per_page + 1)
    page = st.number_input(
        f"चार्ट पेज चुनें (1 से {total_pages} तक - {total_pages} सबसे नया है):",
        min_value=1,
        max_value=total_pages,
        value=total_pages,
    )

    start_idx = (page - 1) * candles_per_page
    end_idx = min(start_idx + candles_per_page, len(df))
    page_df = df.iloc[start_idx:end_idx]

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

    # इस पेज की कैंडल्स पर लिए गए BUY और SELL ट्रेड्स के निशान दिखाएं
    logs_all = result["logs"]
    if not logs_all.empty:
      page_start_dt = page_df.index[0]
      page_end_dt = page_df.index[-1]
      page_trades = logs_all[
          (logs_all["entry_idx"] >= page_start_dt)
          & (logs_all["entry_idx"] <= page_end_dt)
      ]

      buys = page_trades[page_trades["दिशा"].str.contains("BUY")]
      sells = page_trades[page_trades["दिशा"].str.contains("SELL")]

      if not buys.empty:
        fig.add_trace(
            go.Scatter(
                x=buys["entry_idx"],
                y=buys["एंट्री भाव"],
                mode="markers",
                marker=dict(symbol="triangle-up", size=12, color="#00FF88"),
                name="BUY एंट्री ▲",
            )
        )
      if not sells.empty:
        fig.add_trace(
            go.Scatter(
                x=sells["entry_idx"],
                y=sells["एंट्री भाव"],
                mode="markers",
                marker=dict(symbol="triangle-down", size=12, color="#FF4B4B"),
                name="SELL एंट्री ▼",
            )
        )

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=480,
        template="plotly_dark",
        title=f"{selected_name} ({symbol}) चार्ट (पेज {page}/{total_pages})",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # 4. मोबाइल-फ्रेंडली कार्ड व्यू
    if not logs_all.empty:
      st.subheader("📋 ट्रेड्स और पूरा हिंदी विवरण")
      filter_option = st.radio(
          "कौन से ट्रेड देखना चाहते हैं?",
          [
              "सभी ट्रेड (All Trades)",
              "केवल SL हिट हुए ट्रेड (Only SL Hits ❌)",
              "केवल टारगेट हिट ट्रेड (Only Target Hits ✅)",
          ],
          horizontal=True,
      )
      logs_view = logs_all.iloc[::-1]
      if "Only SL Hits" in filter_option:
        logs_view = logs_view[logs_view["परिणाम"] == "SL हिट ❌"]
      elif "Only Target Hits" in filter_option:
        logs_view = logs_view[logs_view["परिणाम"].str.contains("टारगेट")]

      for idx, r in logs_view.head(40).iterrows():
        icon = "❌" if "SL" in r["परिणाम"] else "✅"
        with st.expander(
            f"{icon} {r['दिशा']} | {r['एंट्री सेटअप']} ({r['निकास समय']})",
            expanded=("SL" in r["परिणाम"]),
        ):
          st.write(f"**टाइमफ्रेम एलाइनमेंट:** {r['एलाइनमेंट']}")
          st.write(
              f"**एंट्री भाव:** {r['एंट्री भाव']}  |  **निकास भाव:**"
              f" {r['निकास भाव']}"
          )
          st.write(f"**परिणाम:** {r['परिणाम']}")
          if "SL" in r["परिणाम"]:
            st.warning(f"**कारण:** {r['SL कारण']}")
          else:
            st.success(f"**स्थिति:** {r['SL कारण']}")
  else:
    st.error(
        f"⚠️ {selected_name} ({symbol}) के लिए इस टाइमफ्रेम में डेटा उपलब्ध नहीं"
        " है। कृपया कोई दूसरा इंडेक्स चुनें।"
    )
else:
  st.info(
      "बाएं तरफ़ साइडबार से अपना इंडेक्स चुनें और ऊपर **'🚀 एडवांस Pro बैकटेस्ट"
      " चलाएं (Run)'** बटन दबाएं।"
  )
