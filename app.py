import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# पेज सेटअप
st.set_page_config(
    page_title="5-लेयर SL सुरक्षा और सेम-डे ICT बैकटेस्ट", layout="wide"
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
# 2. DATA FETCHER WITH CACHING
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
    return df
  except Exception as e:
    st.error(f"डेटा लोड करने में त्रुटि: {e}")
    return pd.DataFrame()


# ==========================================
# 3. 5-LAYER SL PROTECTION & SAME-DAY ENGINE
# ==========================================
class FiveLayerSLProtectedEngine:

  def __init__(self, sl_mult=1.45, tp_mult=1.10, min_daily_trades=3):
    self.sl_mult = sl_mult
    self.tp_mult = tp_mult
    self.min_daily_trades = min_daily_trades

  def build_same_day_alignment(self, df, base_interval):
    data = df.copy()
    data["trade_date"] = data.index.strftime("%Y-%m-%d")
    data["day_open"] = data.groupby("trade_date")["open"].transform("first")

    # दिन की बची हुई कैंडल्स की गिनती (ताकि दिन के अंत में देर से एंट्री न हो)
    data["candles_left_in_day"] = (
        data.groupby("trade_date").cumcount(ascending=False)
    )

    if base_interval in ["5m", "15m"]:
      htf = (
          data.resample("1h")
          .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
          .dropna()
      )
      htf["htf_ema"] = htf["close"].ewm(span=12, adjust=False).mean()
      htf["htf_bull"] = (htf["close"] > htf["htf_ema"]).shift(1).bfill()
      htf["htf_bear"] = (htf["close"] < htf["htf_ema"]).shift(1).bfill()

      data["htf_bull"] = (
          htf["htf_bull"].reindex(data.index, method="ffill").fillna(True)
      )
      data["htf_bear"] = (
          htf["htf_bear"].reindex(data.index, method="ffill").fillna(True)
      )
    else:
      htf_ema = data["close"].ewm(span=40, adjust=False).mean()
      data["htf_bull"] = data["close"] > htf_ema
      data["htf_bear"] = data["close"] < htf_ema

    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum(
            abs(data["high"] - data["close"].shift(1)),
            abs(data["low"] - data["close"].shift(1)),
        ),
    )
    data["atr"] = tr.rolling(14).mean().bfill()
    # 5-कैंडल असली स्ट्रक्चर स्विंग ताकि स्टॉप-लॉस हंटिंग (Wick) से बचा जा सके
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
          f"स्टॉप-लॉस हंटिंग: '{entry_setup}' के बाद असामान्य बड़ी पूंछ (Wick) ने"
          " नीचे आकर SL काटा और मार्केट वापस ऊपर बंद हुआ।",
      )

    if trade_type == "SELL" and high >= sl_price and close < sl_price:
      return (
          "स्टॉप-लॉस हंटिंग (Liquidity Grab)",
          f"स्टॉप-लॉस हंटिंग: '{entry_setup}' के बाद असामान्य बड़ी पूंछ (Wick) ने"
          " ऊपर जाकर SL काटा और मार्केट वापस नीचे बंद हुआ।",
      )

    if candle_range > (2.2 * atr):
      return (
          "अचानक तेज़ उतार-चढ़ाव (High Volatility)",
          f"अचानक तेज़ उतार-चढ़ाव: '{entry_setup}' के खिलाफ़ अचानक बहुत बड़ी कैंडल बनी"
          " जिससे SL टूट गया।",
      )

    if trade_type == "BUY" and close < ema20 and close < open_p:
      return (
          "ट्रेंड पलटना / फेकआउट (Fakeout)",
          f"ट्रेंड पलटना: '{entry_setup}' के बाद EMA-20 सपोर्ट टूट गया और"
          " मार्केट उल्टी दिशा में चला गया।",
      )

    if trade_type == "SELL" and close > ema20 and close > open_p:
      return (
          "ट्रेंड पलटना / फेकआउट (Fakeout)",
          f"ट्रेंड पलटना: '{entry_setup}' के बाद EMA-20 रेजिस्टेंस टूट गया और"
          " मार्केट उल्टी दिशा में चला गया।",
      )

    return (
        "सामान्य रिट्रेसमेंट (Pullback)",
        f"सामान्य रिट्रेसमेंट: '{entry_setup}' के बाद हल्के उतार-चढ़ाव में SL"
        " हिट हुआ।",
    )

  def run_backtest(self, df, base_interval="15m"):
    data = self.build_same_day_alignment(df, base_interval)

    total_trades = 0
    target_hits = 0
    sl_hits = 0
    be_saves = 0
    trade_logs = []
    sl_reason_counts = {}
    setup_sl_counts = {}
    daily_trade_counter = {}

    in_trade = False
    trade_type = None
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_time = None
    entry_setup = ""
    alignment_tag = ""
    be_moved = False

    for i in range(15, len(data)):
      row = data.iloc[i]
      prev2 = data.iloc[i - 2]
      curr_time = data.index[i].strftime("%Y-%m-%d %H:%M")
      curr_date = row["trade_date"]
      candles_left = int(row["candles_left_in_day"])
      is_last_candle = candles_left == 0 and base_interval in ["5m", "15m", "1h"]

      if curr_date not in daily_trade_counter:
        daily_trade_counter[curr_date] = 0

      open_p = float(row["open"])
      high = float(row["high"])
      low = float(row["low"])
      close = float(row["close"])
      day_open = float(row["day_open"])
      atr = max(float(row["atr"]), 0.05)
      sh = float(row["swing_high"])
      sl_lvl = float(row["swing_low"])
      ema9 = float(row["ema_9"])
      ema20 = float(row["ema_20"])
      htf_bull = bool(row["htf_bull"])
      htf_bear = bool(row["htf_bear"])

      candle_body = abs(close - open_p)
      candle_range = max(high - low, 1e-6)
      body_ratio = candle_body / candle_range

      # सुधार 3: अचानक बहुत बड़ी अस्थिर कैंडल (Volatility Spike) पर एंट्री न लें
      is_volatility_spike = candle_range > (2.0 * atr)

      # 1. चालू ट्रेड का प्रबंधन (50% टारगेट पर Profit Lock + Same-Day Close)
      if in_trade:
        if trade_type == "BUY":
          # 50% टारगेट की ओर बढ़ते ही SL को एंट्री के पास लॉक करें
          if not be_moved and high >= entry_price + (
              0.50 * (tp_price - entry_price)
          ):
            sl_price = entry_price + (0.05 * atr)
            be_moved = True

          if low <= sl_price:
            in_trade = False
            if be_moved:
              be_saves += 1
              target_hits += 1
              trade_logs.append({
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "परिणाम": "टारगेट / प्रॉफिट लॉक ✅",
                  "SL कारण": (
                      "प्रॉफिट लॉक कवच: 50% टारगेट के बाद SL सुरक्षित लॉक हुआ"
                  ),
              })
            else:
              sl_hits += 1
              short_reason, full_reason = self.diagnose_sl_reason_hindi(
                  "BUY", sl_price, row, atr, ema20, entry_setup
              )
              sl_reason_counts[short_reason] = (
                  sl_reason_counts.get(short_reason, 0) + 1
              )
              setup_sl_counts[entry_setup] = (
                  setup_sl_counts.get(entry_setup, 0) + 1
              )
              trade_logs.append({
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
            trade_logs.append({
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
          elif is_last_candle:
            in_trade = False
            if close >= entry_price:
              target_hits += 1
              trade_logs.append({
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(close, 2),
                  "परिणाम": "टारगेट / प्रॉफिट लॉक ✅",
                  "SL कारण": "सेम-डे क्लोज़िंग: दिन के अंत में मुनाफ़े में निकास",
              })
            else:
              sl_hits += 1
              sl_reason_counts["सेम-डे टाइम एग्जिट (Day Close)"] = (
                  sl_reason_counts.get("सेम-डे टाइम एग्जिट (Day Close)", 0) + 1
              )
              setup_sl_counts[entry_setup] = (
                  setup_sl_counts.get(entry_setup, 0) + 1
              )
              trade_logs.append({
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
              0.50 * (entry_price - tp_price)
          ):
            sl_price = entry_price - (0.05 * atr)
            be_moved = True

          if high >= sl_price:
            in_trade = False
            if be_moved:
              be_saves += 1
              target_hits += 1
              trade_logs.append({
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "परिणाम": "टारगेट / प्रॉफिट लॉक ✅",
                  "SL कारण": (
                      "प्रॉफिट लॉक कवच: 50% टारगेट के बाद SL सुरक्षित लॉक हुआ"
                  ),
              })
            else:
              sl_hits += 1
              short_reason, full_reason = self.diagnose_sl_reason_hindi(
                  "SELL", sl_price, row, atr, ema20, entry_setup
              )
              sl_reason_counts[short_reason] = (
                  sl_reason_counts.get(short_reason, 0) + 1
              )
              setup_sl_counts[entry_setup] = (
                  setup_sl_counts.get(entry_setup, 0) + 1
              )
              trade_logs.append({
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
            trade_logs.append({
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
          elif is_last_candle:
            in_trade = False
            if close <= entry_price:
              target_hits += 1
              trade_logs.append({
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एलाइनमेंट": alignment_tag,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(close, 2),
                  "परिणाम": "टारगेट / प्रॉफिट लॉक ✅",
                  "SL कारण": "सेम-डे क्लोज़िंग: दिन के अंत में मुनाफ़े में निकास",
              })
            else:
              sl_hits += 1
              sl_reason_counts["सेम-डे टाइम एग्जिट (Day Close)"] = (
                  sl_reason_counts.get("सेम-डे टाइम एग्जिट (Day Close)", 0) + 1
              )
              setup_sl_counts[entry_setup] = (
                  setup_sl_counts.get(entry_setup, 0) + 1
              )
              trade_logs.append({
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

      # 2. सभी 5 SL सुरक्षा नियमों के साथ नई एंट्री
      # सुधार 4: दिन की आखिरी 3 कैंडल्स में नई एंट्री बंद (ताकि सेम-डे टाइम एग्जिट SL न हो)
      can_enter_today = (
          candles_left >= 3 if base_interval in ["5m", "15m"] else True
      )

      if (
          not in_trade
          and can_enter_today
          and not is_volatility_spike
          and body_ratio >= 0.42
      ):
        sl_dist = atr * self.sl_mult
        tp_dist = atr * self.tp_mult
        trades_today = daily_trade_counter[curr_date]

        # सुधार 2: पूर्ण ट्रेंड और टाइमफ्रेम एलाइनमेंट (Fakeout से बचाव)
        bull_aligned = (
            htf_bull
            and (close >= day_open)
            and (close > ema9)
            and (ema9 > ema20)
        )
        bear_aligned = (
            htf_bear
            and (close <= day_open)
            and (close < ema9)
            and (ema9 < ema20)
        )

        # सबसे सुरक्षित ICT सेटअप्स
        if bull_aligned and low < sl_lvl and close > open_p:
          in_trade, trade_type = True, "BUY"
          entry_setup = "सुरक्षित लिक्विडिटी स्वीप (SSL Sweep)"
          alignment_tag = "1H + Day Open + EMA9/20 Bullish एलाइंड ✅"
        elif bear_aligned and high > sh and close < open_p:
          in_trade, trade_type = True, "SELL"
          entry_setup = "सुरक्षित लिक्विडिटी स्वीप (BSL Sweep)"
          alignment_tag = "1H + Day Open + EMA9/20 Bearish एलाइंड ✅"
        elif bull_aligned and (low - float(prev2["high"])) >= (0.20 * atr):
          in_trade, trade_type = True, "BUY"
          entry_setup = "मजबूत FVG गैप (Bullish FVG)"
          alignment_tag = "1H + Day Open + EMA9/20 Bullish एलाइंड ✅"
        elif bear_aligned and (float(prev2["low"]) - high) >= (0.20 * atr):
          in_trade, trade_type = True, "SELL"
          entry_setup = "मजबूत FVG गैप (Bearish FVG)"
          alignment_tag = "1H + Day Open + EMA9/20 Bearish एलाइंड ✅"
        elif bull_aligned and close > sh and close > open_p:
          in_trade, trade_type = True, "BUY"
          entry_setup = "कन्फर्म ब्रेकआउट (Bullish BOS)"
          alignment_tag = "1H + Day Open + EMA9/20 Bullish एलाइंड ✅"
        elif bear_aligned and close < sl_lvl and close < open_p:
          in_trade, trade_type = True, "SELL"
          entry_setup = "कन्फर्म ब्रेकडाउन (Bearish BOS)"
          alignment_tag = "1H + Day Open + EMA9/20 Bearish एलाइंड ✅"

        # डेली 3+ ट्रेड लक्ष्य के लिए ट्रेंड-एलाइंड पुलबैक एंट्री
        elif trades_today < self.min_daily_trades:
          if bull_aligned and close > open_p:
            in_trade, trade_type = True, "BUY"
            entry_setup = "ट्रेंड-एलाइंड पुलबैक (Bullish Continuation)"
            alignment_tag = "1H + Day Open + EMA9/20 Bullish एलाइंड ✅"
          elif bear_aligned and close < open_p:
            in_trade, trade_type = True, "SELL"
            entry_setup = "ट्रेंड-एलाइंड पुलबैक (Bearish Continuation)"
            alignment_tag = "1H + Day Open + EMA9/20 Bearish एलाइंड ✅"

        if in_trade:
          total_trades += 1
          daily_trade_counter[curr_date] += 1
          entry_price = close
          be_moved = False
          if trade_type == "BUY":
            # सुधार 1: 5-कैंडल स्विंग लो और 1.45x ATR के बाहर सुरक्षित SL (Wick Hunt से बचाव)
            sl_price = min(entry_price - sl_dist, sl_lvl - (0.35 * atr))
            tp_price = entry_price + tp_dist
          else:
            sl_price = max(entry_price + sl_dist, sh + (0.35 * atr))
            tp_price = entry_price - tp_dist
          entry_time = curr_time

    last_row = data.iloc[-1]
    last_close = float(last_row["close"])
    last_day_open = float(last_row["day_open"])
    last_ema20 = float(last_row["ema_20"])
    last_htf_bull = bool(last_row["htf_bull"])
    last_htf_bear = bool(last_row["htf_bear"])

    if last_htf_bull and last_close >= last_day_open and last_close > last_ema20:
      live_signal = "BUY (सभी TF Bullish एलाइंड ✅)"
    elif (
        last_htf_bear and last_close <= last_day_open and last_close < last_ema20
    ):
      live_signal = "SELL (सभी TF Bearish एलाइंड ✅)"
    else:
      live_signal = "WAIT (सुरक्षित सेटअप की प्रतीक्षा ⏳)"

    active_days = max(1, len([d for d, c in daily_trade_counter.items() if c > 0]))

    return {
        "total_trades": total_trades,
        "target_hits": target_hits,
        "sl_hits": sl_hits,
        "be_saves": be_saves,
