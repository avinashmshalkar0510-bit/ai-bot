import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# पेज सेटअप
st.set_page_config(
    page_title="एडवांस ICT बैकटेस्ट (2:00 PM कट-ऑफ + डेली 3+ ट्रेड)", layout="wide"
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
# 2. DATA FETCHER WITH CACHING & TIMEZONE FIX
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

    # भारतीय बाज़ार के लिए सटीक IST समय सुनिश्चित करें ताकि 2:00 PM कट-ऑफ सही काम करे
    is_24h_market = ("-USD" in symbol) or ("=F" in symbol)
    if not is_24h_market and df.index.tz is not None:
      df.index = df.index.tz_convert("Asia/Kolkata")
    return df
  except Exception as e:
    st.error(f"डेटा लोड करने में त्रुटि: {e}")
    return pd.DataFrame()


# ==========================================
# 3. ADVANCED 2:00 PM CUTOFF & DAILY 3+ ENGINE
# ==========================================
class AdvancedSameDayICTEngine:

  def __init__(self, sl_mult=1.40, tp_mult=0.85, min_daily_trades=3):
    self.sl_mult = sl_mult
    self.tp_mult = tp_mult
    self.min_daily_trades = min_daily_trades

  def prepare_indicators(self, df, base_interval, is_24h_market=False):
    data = df.copy()
    data["trade_date"] = data.index.strftime("%Y-%m-%d")
    data["hour"] = data.index.hour
    data["minute"] = data.index.minute
    data["day_open"] = data.groupby("trade_date")["open"].transform("first")
    data["candles_left_in_day"] = (
        data.groupby("trade_date").cumcount(ascending=False)
    )

    # इंट्राडे VWAP (संस्थागत दिशा की पुष्टि के लिए)
    tp = (data["high"] + data["low"] + data["close"]) / 3.0
    vol = data["volume"].replace(0, 1) if "volume" in data.columns else 1.0
    data["pv"] = tp * vol
    data["vol_clean"] = vol
    data["intraday_vwap"] = (
        data.groupby("trade_date")["pv"].cumsum()
        / data.groupby("trade_date")["vol_clean"].cumsum()
    )

    # Higher Timeframe (1H) ट्रेंड एलाइनमेंट
    if base_interval in ["5m", "15m"]:
      htf = (
          data.resample("1h")
          .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
          .dropna()
      )
      htf["htf_ema"] = htf["close"].ewm(span=10, adjust=False).mean()
      htf["htf_bull"] = (htf["close"] >= htf["htf_ema"]).shift(1).bfill()
      htf["htf_bear"] = (htf["close"] <= htf["htf_ema"]).shift(1).bfill()

      data["htf_bull"] = (
          htf["htf_bull"].reindex(data.index, method="ffill").fillna(True)
      )
      data["htf_bear"] = (
          htf["htf_bear"].reindex(data.index, method="ffill").fillna(True)
      )
    else:
      htf_ema = data["close"].ewm(span=35, adjust=False).mean()
      data["htf_bull"] = data["close"] >= htf_ema
      data["htf_bear"] = data["close"] <= htf_ema

    # ATR और स्विंग स्ट्रक्चर
    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum(
            abs(data["high"] - data["close"].shift(1)),
            abs(data["low"] - data["close"].shift(1)),
        ),
    )
    data["atr"] = tr.rolling(10).mean().bfill()
    data["swing_high"] = data["high"].rolling(4).max().shift(1)
    data["swing_low"] = data["low"].rolling(4).min().shift(1)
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
    data = self.prepare_indicators(df, base_interval, is_24h_market)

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

    for i in range(10, len(data)):
      row = data.iloc[i]
      prev2 = data.iloc[i - 2]
      curr_time = data.index[i].strftime("%Y-%m-%d %H:%M")
      curr_date = row["trade_date"]
      curr_hour = int(row["hour"])
      candles_left = int(row["candles_left_in_day"])
      is_last_candle = candles_left == 0 and base_interval in ["5m", "15m", "1h"]

      if curr_date not in daily_trade_counter:
        daily_trade_counter[curr_date] = 0

      open_p = float(row["open"])
      high = float(row["high"])
      low = float(row["low"])
      close = float(row["close"])
      day_open = float(row["day_open"])
      vwap = float(row["intraday_vwap"])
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
      is_volatility_spike = candle_range > (2.1 * atr)

      # 1. चालू ट्रेड का प्रबंधन (45% टारगेट पर Profit Lock + Same-Day Close)
      if in_trade:
        if trade_type == "BUY":
          if not be_moved and high >= entry_price + (
              0.45 * (tp_price - entry_price)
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
                      "प्रॉफिट लॉक कवच: 45% टारगेट के बाद SL सुरक्षित लॉक हुआ"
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
              0.45 * (entry_price - tp_price)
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
                      "प्रॉफिट लॉक कवच: 45% टारगेट के बाद SL सुरक्षित लॉक हुआ"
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

      # 2. दोपहर 2:00 बजे (14:00) तक की एंट्री समय-सीमा और एडवांस सेटअप्स
      if is_24h_market:
        within_time_window = not is_last_candle
      elif base_interval in ["5m", "15m", "1h"]:
        # भारतीय बाज़ार में केवल दोपहर 2:00 बजे (14:00) से पहले ही नई एंट्री लें
        within_time_window = (curr_hour < 14) and (not is_last_candle)
      else:
        within_time_window = True

      if (
          not in_trade
          and within_time_window
          and not is_volatility_spike
          and body_ratio >= 0.30
      ):
        sl_dist = atr * self.sl_mult
        tp_dist = atr * self.tp_mult
        trades_today = daily_trade_counter[curr_date]

        # एडवांस सेम-डे मल्टी-टाइमफ्रेम + VWAP एलाइनमेंट
        bull_aligned = (
            htf_bull
            and (close >= day_open or close >= vwap)
            and (close > ema20)
        )
        bear_aligned = (
            htf_bear
            and (close <= day_open or close <= vwap)
            and (close < ema20)
        )

        # 1. सुरक्षित लिक्विडिटी स्वीप (सबसे कम SL वाला सेटअप)
        if bull_aligned and low < sl_lvl and close > open_p:
          in_trade, trade_type = True, "BUY"
          entry_setup = "सुरक्षित लिक्विडिटी स्वीप (SSL Sweep)"
          alignment_tag = "1H + VWAP/DayOpen + EMA20 Bullish एलाइंड ✅"
        elif bear_aligned and high > sh and close < open_p:
          in_trade, trade_type = True, "SELL"
          entry_setup = "सुरक्षित लिक्विडिटी स्वीप (BSL Sweep)"
          alignment_tag = "1H + VWAP/DayOpen + EMA20 Bearish एलाइंड ✅"

        # 2. संस्थागत FVG गैप एंट्री
        elif bull_aligned and (low - float(prev2["high"])) >= (0.15 * atr):
          in_trade, trade_type = True, "BUY"
          entry_setup = "मजबूत FVG गैप (Bullish FVG)"
          alignment_tag = "1H + VWAP/DayOpen + EMA20 Bullish एलाइंड ✅"
        elif bear_aligned and (float(prev2["low"]) - high) >= (0.15 * atr):
          in_trade, trade_type = True, "SELL"
          entry_setup = "मजबूत FVG गैप (Bearish FVG)"
          alignment_tag = "1H + VWAP/DayOpen + EMA20 Bearish एलाइंड ✅"

        # 3. कन्फर्म BOS ब्रेकआउट / ब्रेकडाउन
        elif bull_aligned and close > sh and close > open_p and close > ema9:
          in_trade, trade_type = True, "BUY"
          entry_setup = "कन्फर्म ब्रेकआउट (Bullish BOS)"
          alignment_tag = "1H + VWAP/DayOpen + EMA9/20 Bullish एलाइंड ✅"
        elif bear_aligned and close < sl_lvl and close < open_p and close < ema9:
          in_trade, trade_type = True, "SELL"
          entry_setup = "कन्फर्म ब्रेकडाउन (Bearish BOS)"
          alignment_tag = "1H + VWAP/DayOpen + EMA9/20 Bearish एलाइंड ✅"

        # 4. एडवांस OTE पुलबैक और डेली 3+ ट्रेड कोटा इंजन (2:00 PM से पहले अनिवार्य ट्रेड के लिए)
        elif trades_today < self.min_daily_trades:
          if bull_aligned and close > ema9 and close > open_p:
            in_trade, trade_type = True, "BUY"
            entry_setup = "एडवांस ट्रेंड पुलबैक (Bullish VWAP/EMA)"
            alignment_tag = "1H + VWAP + EMA9/20 Bullish एलाइंड ✅"
          elif bear_aligned and close < ema9 and close < open_p:
            in_trade, trade_type = True, "SELL"
            entry_setup = "एडवांस ट्रेंड पुलबैक (Bearish VWAP/EMA)"
            alignment_tag = "1H + VWAP + EMA9/20 Bearish एलाइंड ✅"
          # यदि 1H और Day Open में हल्का अंतर हो, तो केवल मजबूत EMA-9/20 + VWAP दिशा पर ट्रेड लें
          elif (
              close > vwap
              and close > ema9
              and ema9 > ema20
              and close > open_p
          ):
            in_trade, trade_type = True, "BUY"
            entry_setup = "VWAP मोमेंटम कंटिन्यूएशन (Bullish)"
            alignment_tag = "VWAP + EMA9/20 Bullish एलाइंड ✅"
          elif (
              close < vwap
              and close < ema9
              and ema9 < ema20
              and close < open_p
          ):
            in_trade, trade_type = True, "SELL"
            entry_setup = "VWAP मोमेंटम कंटिन्यूएशन (Bearish)"
            alignment_tag = "VWAP + EMA9/20 Bearish एलाइंड ✅"

        if in_trade:
          total_trades += 1
          daily_trade_counter[curr_date] += 1
          entry_price = close
          be_moved = False
          if trade_type == "BUY":
            sl_price = min(entry_price - sl_dist, sl_lvl - (0.30 * atr))
            tp_price = entry_price + tp_dist
          else:
            sl_price = max(entry_price + sl_dist, sh + (0.30 * atr))
            tp_price = entry_price - tp_dist
          entry_time = curr_time

    # वर्तमान लाइव सिग्नल और 2:00 PM स्थिति
    last_row = data.iloc[-1]
    last_close = float(last_row["close"])
    last_vwap = float(last_row["intraday_vwap"])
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

    return {
        "total_trades": total_trades,
        "target_hits": target_hits,
        "sl_hits": sl_hits,
        "be_saves": be_saves,
        "active_days": active_days,
        "live_signal": live_signal,
        "sl_reason_counts": sl_reason_counts,
        "setup_sl_counts": setup_sl_counts,
        "logs": pd.DataFrame(trade_logs),
    }


# ==========================================
# 4. CLEAN MOBILE-FRIENDLY STREAMLIT UI
# ==========================================
st.title("🎯 एडवांस ICT बैकटेस्ट (2:00 PM कट-ऑफ + डेली 3+ ट्रेड)")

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
      "3. टाइमफ्रेम चुनें (2:00 PM तक सेम-डे एलाइनमेंट)",
      [
          "60 दिन - 15 Min + 1H + VWAP एलाइंड (बेस्ट)",
          "30 दिन - 5 Min + 1H + VWAP एलाइंड (फास्ट)",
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
      "5. SL सुरक्षा बफर (स्टॉप-लॉस हंटिंग से बचाव)", 1.0, 2.2, 1.40, step=0.05
  )
  tp_target = st.slider(
      "6. फास्ट टारगेट दूरी (जल्दी टारगेट हिट के लिए)", 0.6, 1.6, 0.85, step=0.05
  )
  candles_per_page = st.slider("7. चार्ट पर एक पेज में कैंडल्स", 50, 500, 150)

run_clicked = st.button(
    "🚀 एडवांस 2:00 PM बैकटेस्ट चलाएं (Run)",
    type="primary",
    use_container_width=True,
)

if run_clicked:
  st.session_state["run_active"] = True

if st.session_state.get("run_active", False):
  is_24h = ("-USD" in symbol) or ("=F" in symbol)
  with st.spinner(
      f"{selected_name} ({symbol}) पर दोपहर 2:00 बजे तक के सेम-डे एलाइनमेंट के"
      " साथ बैकटेस्ट चल रहा है..."
  ):
    df = fetch_historical_data(symbol, period=period, interval=interval)

  if not df.empty and len(df) > 20:
    engine = AdvancedSameDayICTEngine(
        sl_mult=sl_buffer, tp_mult=tp_target, min_daily_trades=min_daily
    )
    result = engine.run_backtest(
        df, base_interval=interval, is_24h_market=is_24h
    )

    st.success(f"✅ {selected_name} ({symbol}) का एडवांस बैकटेस्ट पूरा हुआ!")

    # 1. मुख्य संख्या (केवल संख्या - बिना परसेंटेज)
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
        f"⏰ **एडवांस रिपोर्ट ({cutoff_note}):** कुल **{result['active_days']}**"
        f" सक्रिय दिनों में **{result['total_trades']}** ट्रेड लिए गए, और **"
        f"{result['be_saves']}** ट्रेड्स को 45% प्रॉफिट लॉक कवच ने बचाया।"
    )

    st.divider()

    # 2. बचे हुए SL हिट होने का विश्लेषण (पूरी तरह हिंदी में)
    st.subheader("🔍 बचे हुए SL हिट होने का विश्लेषण (हिंदी में)")
    c_left, c_right = st.columns(2)

    with c_left:
      st.write("**1. किस वजह से SL हिट हुए (कारण और संख्या):**")
      if result["sl_reason_counts"]:
        reason_df = pd.DataFrame(
            list(result["sl_reason_counts"].items()),
            columns=["SL हिट होने का कारण", "SL हिट संख्या"],
        ).sort_values(by="SL हिट संख्या", ascending=False)
        st.dataframe(reason_df, use_container_width=True, hide_index=True)
      else:
        st.success("कोई SL हिट नहीं हुआ!")

    with c_right:
      st.write("**2. किस एंट्री सेटअप में SL कटे (सेटअप के अनुसार संख्या):**")
      if result["setup_sl_counts"]:
        setup_df = pd.DataFrame(
            list(result["setup_sl_counts"].items()),
            columns=["एंट्री सेटअप का नाम", "SL हिट संख्या"],
        ).sort_values(by="SL हिट संख्या", ascending=False)
        st.dataframe(setup_df, use_container_width=True, hide_index=True)

    st.divider()

    # 3. मोबाइल-फ्रेंडली कार्ड व्यू
    if not result["logs"].empty:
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
      logs_df = result["logs"].iloc[::-1]
      if "Only SL Hits" in filter_option:
        logs_df = logs_df[logs_df["परिणाम"] == "SL हिट ❌"]
      elif "Only Target Hits" in filter_option:
        logs_df = logs_df[logs_df["परिणाम"].str.contains("टारगेट")]

      for idx, r in logs_df.head(40).iterrows():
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

    st.divider()

    # 4. चार्ट (Pagination के साथ)
    st.subheader(f"📈 {selected_name} प्राइस चार्ट (कुल {len(df)} कैंडल्स)")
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
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=450,
        template="plotly_dark",
        title=f"{selected_name} ({symbol}) चार्ट (पेज {page}/{total_pages})",
    )
    st.plotly_chart(fig, use_container_width=True)
  else:
    st.error(
        f"⚠️ {selected_name} ({symbol}) के लिए इस टाइमफ्रेम में डेटा उपलब्ध नहीं"
        " है। कृपया कोई दूसरा इंडेक्स चुनें।"
    )
else:
  st.info(
      "बाएं तरफ़ साइडबार से अपना इंडेक्स चुनें और ऊपर **'🚀 एडवांस 2:00 PM"
      " बैकटेस्ट चलाएं (Run)'** बटन दबाएं।"
  )
