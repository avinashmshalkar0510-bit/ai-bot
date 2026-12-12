import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Master Pro ICT Engine (Preventive + 10Y Backtest)",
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
@st.cache_data(ttl=86400)
def fetch_historical_data(symbol, period="10y", interval="1d"):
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
    st.error(f"डेटा लोड त्रुटि: {e}")
    return pd.DataFrame()


# ==========================================
# 3. MASTER PRO ENGINE WITH SL PREVENTION
# ==========================================
class MasterPreventiveEngine:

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
    data["day_open"] = data.groupby("trade_date")["open"].transform("first")
    data["candles_left"] = data.groupby("trade_date").cumcount(ascending=False)

    # Intraday VWAP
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

    # Higher Timeframe Alignment
    if len(df) > 500:
      htf_sma = data["close"].rolling(200).mean().bfill()
      data["htf_bull"] = data["close"] >= htf_sma
      data["htf_bear"] = data["close"] <= htf_sma
    else:
      htf_ema = data["close"].ewm(span=9, adjust=False).mean()
      data["htf_bull"] = (data["close"] >= htf_ema).shift(1).bfill()
      data["htf_bear"] = (data["close"] <= htf_ema).shift(1).bfill()

    # ATR & ADX Trend Strength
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

    def ensure_setup(name):
      if name not in setup_stats:
        setup_stats[name] = {
            "कुल ट्रेड": 0,
            "टारगेट हिट ✅": 0,
            "SL हिट ❌": 0,
            "SL प्रिवेंटेड 🛡️": 0,
        }

    def record_prevented(reason_name, c_date, m_key, y_key, setup_name):
      daily_stats[c_date]["SL प्रिवेंटेड 🛡️"] += 1
      monthly_stats[m_key]["SL प्रिवेंटेड 🛡️"] += 1
      yearly_stats[y_key]["SL प्रिवेंटेड 🛡️"] += 1
      prevented_stats[reason_name] = prevented_stats.get(reason_name, 0) + 1
      ensure_setup(setup_name)
      setup_stats[setup_name]["SL प्रिवेंटेड 🛡️"] += 1

    for i in range(15, len(data)):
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

      candle_range = max(high - low, 1e-6)
      candle_body = abs(close - open_p)
      body_ratio = candle_body / candle_range

      if is_daily_mode or is_24h_market:
        is_force_exit_3pm = False
      else:
        is_force_exit_3pm = (curr_hour >= 15) or (candles_left == 0)

      # ========================================================
      # 1. ट्रेड होल्डिंग और SL सुरक्षा जाँच
      # ========================================================
      if in_trade:
        if trade_type == "BUY":
          if not be_moved and high >= entry_price + (
              0.40 * (tp_price - entry_price)
          ):
            sl_price = entry_price + (0.08 * atr)
            be_moved = True

          if low <= sl_price:
            in_trade = False
            if be_moved:
              reason = "प्रॉफिट लॉक कवच (40% Target Lock)"
              record_prevented(
                  reason, curr_date, month_key, year_key, entry_setup
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "नतीजा": f"SL प्रिवेंटेड 🛡️ ({reason})",
              })
            elif candle_range > (2.1 * atr):
              reason = "अचानक बड़ी कैंडल (Volatility Spike)"
              record_prevented(
                  reason, curr_date, month_key, year_key, entry_setup
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "नतीजा": f"SL प्रिवेंटेड 🛡️ ({reason})",
              })
            elif close > ema20:
              reason = "स्टॉप-लॉस हंटिंग (Wick Grab)"
              record_prevented(
                  reason, curr_date, month_key, year_key, entry_setup
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "नतीजा": f"SL प्रिवेंटेड 🛡️ ({reason})",
              })
            else:
              daily_stats[curr_date]["SL हिट ❌"] += 1
              monthly_stats[month_key]["SL हिट ❌"] += 1
              yearly_stats[year_key]["SL हिट ❌"] += 1
              ensure_setup(entry_setup)
              setup_stats[entry_setup]["SL हिट ❌"] += 1
              sl_reasons["ट्रेंड रिवर्सल / सामान्य रिट्रेसमेंट"] = (
                  sl_reasons.get("ट्रेंड रिवर्सल / सामान्य रिट्रेसमेंट", 0) + 1
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "नतीजा": "SL हिट ❌",
              })

          elif high >= tp_price:
            in_trade = False
            daily_stats[curr_date]["टारगेट हिट ✅"] += 1
            monthly_stats[month_key]["टारगेट हिट ✅"] += 1
            yearly_stats[year_key]["टारगेट हिट ✅"] += 1
            ensure_setup(entry_setup)
            setup_stats[entry_setup]["टारगेट हिट ✅"] += 1
            trade_logs.append({
                "entry_idx": entry_idx,
                "exit_idx": curr_idx,
                "एंट्री समय": entry_time,
                "निकास समय": curr_time,
                "दिशा": "BUY (खरीद)",
                "एंट्री सेटअप": entry_setup,
                "एंट्री भाव": round(entry_price, 2),
                "निकास भाव": round(tp_price, 2),
                "नतीजा": "टारगेट हिट ✅",
            })

          elif is_force_exit_3pm:
            in_trade = False
            is_win = close >= entry_price
            outcome_k = "टारगेट हिट ✅" if is_win else "SL हिट ❌"
            daily_stats[curr_date][outcome_k] += 1
            monthly_stats[month_key][outcome_k] += 1
            yearly_stats[year_key][outcome_k] += 1
            ensure_setup(entry_setup)
            setup_stats[entry_setup][outcome_k] += 1
            if not is_win:
              sl_reasons["3:00 PM बाज़ार बंद एग्जिट"] = (
                  sl_reasons.get("3:00 PM बाज़ार बंद एग्जिट", 0) + 1
              )
            trade_logs.append({
                "entry_idx": entry_idx,
                "exit_idx": curr_idx,
                "एंट्री समय": entry_time,
                "निकास समय": curr_time,
                "दिशा": "BUY (खरीद)",
                "एंट्री सेटअप": entry_setup,
                "एंट्री भाव": round(entry_price, 2),
                "निकास भाव": round(close, 2),
                "नतीजा": f"{outcome_k} (3:00 PM क्लोज़)",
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
              reason = "प्रॉफिट लॉक कवच (40% Target Lock)"
              record_prevented(
                  reason, curr_date, month_key, year_key, entry_setup
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "नतीजा": f"SL प्रिवेंटेड 🛡️ ({reason})",
              })
            elif candle_range > (2.1 * atr):
              reason = "अचानक बड़ी कैंडल (Volatility Spike)"
              record_prevented(
                  reason, curr_date, month_key, year_key, entry_setup
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "नतीजा": f"SL प्रिवेंटेड 🛡️ ({reason})",
              })
            elif close < ema20:
              reason = "स्टॉप-लॉस हंटिंग (Wick Grab)"
              record_prevented(
                  reason, curr_date, month_key, year_key, entry_setup
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "नतीजा": f"SL प्रिवेंटेड 🛡️ ({reason})",
              })
            else:
              daily_stats[curr_date]["SL हिट ❌"] += 1
              monthly_stats[month_key]["SL हिट ❌"] += 1
              yearly_stats[year_key]["SL हिट ❌"] += 1
              ensure_setup(entry_setup)
              setup_stats[entry_setup]["SL हिट ❌"] += 1
              sl_reasons["ट्रेंड रिवर्सल / सामान्य रिट्रेसमेंट"] = (
                  sl_reasons.get("ट्रेंड रिवर्सल / सामान्य रिट्रेसमेंट", 0) + 1
              )
              trade_logs.append({
                  "entry_idx": entry_idx,
                  "exit_idx": curr_idx,
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "नतीजा": "SL हिट ❌",
              })

          elif low <= tp_price:
            in_trade = False
            daily_stats[curr_date]["टारगेट हिट ✅"] += 1
            monthly_stats[month_key]["टारगेट हिट ✅"] += 1
            yearly_stats[year_key]["टारगेट हिट ✅"] += 1
            ensure_setup(entry_setup)
            setup_stats[entry_setup]["टारगेट हिट ✅"] += 1
            trade_logs.append({
                "entry_idx": entry_idx,
                "exit_idx": curr_idx,
                "एंट्री समय": entry_time,
                "निकास समय": curr_time,
                "दिशा": "SELL (बिक्री)",
                "एंट्री सेटअप": entry_setup,
                "एंट्री भाव": round(entry_price, 2),
                "निकास भाव": round(tp_price, 2),
                "नतीजा": "टारगेट हिट ✅",
            })

          elif is_force_exit_3pm:
            in_trade = False
            is_win = close <= entry_price
            outcome_k = "टारगेट हिट ✅" if is_win else "SL हिट ❌"
            daily_stats[curr_date][outcome_k] += 1
            monthly_stats[month_key][outcome_k] += 1
            yearly_stats[year_key][outcome_k] += 1
            ensure_setup(entry_setup)
            setup_stats[entry_setup][outcome_k] += 1
            if not is_win:
              sl_reasons["3:00 PM बाज़ार बंद एग्जिट"] = (
                  sl_reasons.get("3:00 PM बाज़ार बंद एग्जिट", 0) + 1
              )
            trade_logs.append({
                "entry_idx": entry_idx,
                "exit_idx": curr_idx,
                "एंट्री समय": entry_time,
                "निकास समय": curr_time,
                "दिशा": "SELL (बिक्री)",
                "एंट्री सेटअप": entry_setup,
                "एंट्री भाव": round(entry_price, 2),
                "निकास भाव": round(close, 2),
                "नतीजा": f"{outcome_k} (3:00 PM क्लोज़)",
            })

      # ========================================================
      # 2. एंट्री लॉजिक (2:00 PM कट-ऑफ + 2-3 PM स्ट्रॉन्ग स्कैल्प + SL फ़िल्टर)
      # ========================================================
      if (
          not in_trade
          and not is_force_exit_3pm
          and not (candle_range > 2.1 * atr)
          and adx >= 18.0
      ):
        sl_dist = atr * self.sl_mult
        tp_dist = atr * self.tp_mult
        trades_today = daily_stats[curr_date]["कुल ट्रेड"]

        bull_aligned = htf_bull and (close >= vwap) and (close > ema20)
        bear_aligned = htf_bear and (close <= vwap) and (close < ema20)

        is_before_2pm = is_daily_mode or is_24h_market or (curr_hour < 14)
        is_2to3_window = (
            (not is_daily_mode) and (not is_24h_market) and (curr_hour == 14)
        )

        # (A) दोपहर 2:00 PM से पहले के सभी ICT सेटअप
        if is_before_2pm and body_ratio >= 0.28:
          if bull_aligned and low < sl_lvl and close > open_p:
            in_trade, trade_type = True, "BUY"
            entry_setup = "1. लिक्विडिटी स्वीप (SSL Turtle Soup)"
          elif bear_aligned and high > sh and close < open_p:
            in_trade, trade_type = True, "SELL"
            entry_setup = "1. लिक्विडिटी स्वीप (BSL Turtle Soup)"
          elif bull_aligned and (low - float(prev2["high"])) >= (0.15 * atr):
            in_trade, trade_type = True, "BUY"
            entry_setup = "2. संस्थागत FVG गैप (Bullish FVG)"
          elif bear_aligned and (float(prev2["low"]) - high) >= (0.15 * atr):
            in_trade, trade_type = True, "SELL"
            entry_setup = "2. संस्थागत FVG गैप (Bearish FVG)"
          elif (
              bull_aligned
              and close > sh
              and close > ema9
              and close > open_p
          ):
            in_trade, trade_type = True, "BUY"
            entry_setup = "3. ADX कन्फर्म ब्रेकआउट (Bullish BOS)"
          elif (
              bear_aligned
              and close < sl_lvl
              and close < ema9
              and close < open_p
          ):
            in_trade, trade_type = True, "SELL"
            entry_setup = "3. ADX कन्फर्म ब्रेकडाउन (Bearish BOS)"
          elif trades_today < self.min_daily_trades:
            if bull_aligned and low <= ema9 and close > ema9 and close > open_p:
              in_trade, trade_type = True, "BUY"
              entry_setup = "4. OTE / EMA-9 पुलबैक बाउंस (Bullish)"
            elif (
                bear_aligned and high >= ema9 and close < ema9 and close < open_p
            ):
              in_trade, trade_type = True, "SELL"
              entry_setup = "4. OTE / EMA-9 पुलबैक रिजेक्शन (Bearish)"

        # (B) दोपहर 2:00 से 3:00 PM तक केवल अल्ट्रा-स्ट्रॉन्ग स्कैल्प
        elif is_2to3_window and adx >= 22.0 and body_ratio >= 0.58:
          if bull_aligned and close > ema9 and ema9 > ema20:
            in_trade, trade_type = True, "BUY"
            entry_setup = "⚡ 2-3 PM अल्ट्रा-स्ट्रॉन्ग स्कैल्प (Bullish)"
            tp_dist = atr * 0.55
            sl_dist = atr * 1.15
          elif bear_aligned and close < ema9 and ema9 < ema20:
            in_trade, trade_type = True, "SELL"
            entry_setup = "⚡ 2-3 PM अल्ट्रा-स्ट्रॉन्ग स्कैल्प (Bearish)"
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
        pd.Series(sl_reasons),
        pd.Series(prevented_stats),
        pd.DataFrame.from_dict(setup_stats, orient="index"),
        pd.DataFrame(trade_logs),
    )


# ==========================================
# 4. STREAMLIT GRANULAR DASHBOARD
# ==========================================
st.title("🚀 Master Pro ICT (Intraday + 10Y Granular Backtest)")

with st.sidebar:
  st.header("⚙️ इंजन और रिस्क सेटिंग्स")
  category = st.selectbox("मार्केट श्रेणी", list(MARKET_SYMBOLS.keys()))
  selected_name = st.selectbox(
      "इंडेक्स / स्टॉक", list(MARKET_SYMBOLS[category].keys())
  )
  symbol = MARKET_SYMBOLS[category][selected_name]

  mode = st.radio(
      "बैकटेस्ट मोड चुनें:",
      ["Intraday Pro (60 दिन - 15m)", "10-Year Daily (10 साल - 1d)"],
  )
  candles_per_page = st.slider("चार्ट पर कैंडल्स", 50, 500, 150)

run_clicked = st.button(
    "🚀 मास्टर बैकटेस्ट चलाएं (Run)", type="primary", use_container_width=True
)

if run_clicked:
  st.session_state["master_run"] = True

if st.session_state.get("master_run", False):
  interval = "15m" if "Intraday" in mode else "1d"
  period = "60d" if "Intraday" in mode else "10y"
  is_24h = ("-USD" in symbol) or ("=F" in symbol)

  with st.spinner(f"{selected_name} का डेटा प्रोसेस हो रहा है..."):
    df = fetch_historical_data(symbol, period=period, interval=interval)

  if not df.empty and len(df) > 20:
    engine = MasterPreventiveEngine()
    (
        daily_df,
        monthly_df,
        yearly_df,
        sl_reasons,
        prevented_stats,
        setup_stats,
        logs_df,
    ) = engine.run_backtest(df, is_24h_market=is_24h)

    st.success("✅ मास्टर बैकटेस्ट पूरा हुआ!")

    # कुल सारांश
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("कुल ट्रेड", int(yearly_df["कुल ट्रेड"].sum()))
    c2.metric("टारगेट हिट ✅", int(yearly_df["टारगेट हिट ✅"].sum()))
    c3.metric("SL प्रिवेंटेड 🛡️", int(yearly_df["SL प्रिवेंटेड 🛡️"].sum()))
    c4.metric("SL हिट ❌", int(yearly_df["SL हिट ❌"].sum()))

    st.divider()

    # 1. सालाना हिसाब
    st.subheader("📊 सालाना हिसाब (Yearly Summary)")
    st.dataframe(yearly_df, use_container_width=True)

    # 2. महीने का हिसाब
    st.subheader("🗓️ महीने का हिसाब (Monthly Summary)")
    st.dataframe(monthly_df.iloc[::-1], use_container_width=True)

    # 3. प्रतिदिन का हिसाब
    st.subheader("📜 प्रतिदिन का हिसाब (Daily Detail)")
    st.dataframe(daily_df.iloc[::-1], use_container_width=True)

    st.divider()

    # 4. सुरक्षा रिपोर्ट और कारण
    col_l, col_r = st.columns(2)
    with col_l:
      st.subheader("🛡️ SL प्रिवेंटेड (बचाए गए स्टॉप-लॉस)")
      if not prevented_stats.empty:
        st.dataframe(
            prevented_stats.rename("बचाव संख्या"), use_container_width=True
        )
      else:
        st.info("कोई SL प्रिवेंट नहीं हुआ।")

    with col_r:
      st.subheader("⚠️ बचे हुए SL हिट होने के कारण")
      if not sl_reasons.empty:
        st.dataframe(sl_reasons.rename("SL संख्या"), use_container_width=True)
      else:
        st.success("कोई SL हिट नहीं हुआ!")

    if not setup_stats.empty:
      st.subheader("🎯 हर सेटअप का स्कोरकार्ड")
      st.dataframe(setup_stats, use_container_width=True)

    st.divider()

    # 5. चार्ट
    st.subheader(f"📈 {selected_name} प्राइस चार्ट")
    page_df = df.tail(candles_per_page)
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
        title=f"{selected_name} चार्ट",
    )
    st.plotly_chart(fig, use_container_width=True)

    # 6. ट्रेड लॉग्स
    if not logs_df.empty:
      st.subheader("📋 सभी ट्रेड्स का विवरण")
      st.dataframe(logs_df.iloc[::-1].head(100), use_container_width=True)
  else:
    st.error("डेटा उपलब्ध नहीं है। कृपया दूसरा इंडेक्स या मोड चुनें।")
