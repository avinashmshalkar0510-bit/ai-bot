import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# पेज सेटअप
st.set_page_config(
    page_title="अल्ट्रा-सेफ ICT बैकटेस्ट और SL सुरक्षा डैशबोर्ड", layout="wide"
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
def fetch_historical_data(symbol, period="10y", interval="1d"):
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
# 3. ULTRA-SAFE ALL-SETUP ICT ENGINE
# ==========================================
class UltraSafeICTEngine:

  def __init__(self, sl_mult=1.5, tp_mult=1.3):
    self.sl_mult = sl_mult
    self.tp_mult = tp_mult

  def diagnose_sl_reason_hindi(
      self, trade_type, sl_price, row, atr, ema20, entry_setup
  ):
    """बचे हुए SL हिट होने के कारण को साफ़ हिंदी में समझाता है।"""
    high = float(row["high"])
    low = float(row["low"])
    close = float(row["close"])
    open_p = float(row["open"])
    candle_range = high - low

    # 1. स्टॉप-लॉस हंटिंग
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

    # 2. अचानक बहुत बड़ी कैंडल / तेज़ उतार-चढ़ाव
    if candle_range > (2.3 * atr):
      return (
          "अचानक तेज़ उतार-चढ़ाव (High Volatility)",
          f"अचानक तेज़ उतार-चढ़ाव: '{entry_setup}' के खिलाफ़ न्यूज़ या बड़े ऑर्डर की"
          " बहुत बड़ी कैंडल बनी जिससे SL टूटा।",
      )

    # 3. ट्रेंड पलटना / फेकआउट
    if trade_type == "BUY" and close < ema20 and close < open_p:
      return (
          "ट्रेंड पलटना / फेकआउट (Fakeout)",
          f"ट्रेंड पलटना: '{entry_setup}' के बाद मुख्य ट्रेंड (EMA-20) टूट गया और"
          " मार्केट उल्टी दिशा में मुड़ गया।",
      )

    if trade_type == "SELL" and close > ema20 and close > open_p:
      return (
          "ट्रेंड पलटना / फेकआउट (Fakeout)",
          f"ट्रेंड पलटना: '{entry_setup}' के बाद मुख्य ट्रेंड (EMA-20) टूट गया और"
          " मार्केट उल्टी दिशा में मुड़ गया।",
      )

    # 4. सामान्य रिट्रेसमेंट
    return (
        "सामान्य गिरावट / रिट्रेसमेंट (Pullback)",
        f"सामान्य रिट्रेसमेंट: '{entry_setup}' के बाद मार्केट के सामान्य उतार-चढ़ाव"
        " में SL हिट हुआ।",
    )

  def run_backtest(self, df):
    data = df.copy()

    # इंडिकेटर्स और स्ट्रक्चर लेवल्स
    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum(
            abs(data["high"] - data["close"].shift(1)),
            abs(data["low"] - data["close"].shift(1)),
        ),
    )
    data["atr"] = tr.rolling(14).mean().bfill()
    data["swing_high"] = data["high"].rolling(4).max().shift(1)
    data["swing_low"] = data["low"].rolling(4).min().shift(1)
    data["ema_9"] = data["close"].ewm(span=9, adjust=False).mean()
    data["ema_20"] = data["close"].ewm(span=20, adjust=False).mean()
    data["ema_50"] = data["close"].ewm(span=50, adjust=False).mean()

    total_trades = 0
    target_hits = 0
    sl_hits = 0
    be_saves = 0  # ब्रेक-ईवन सुरक्षा से बचाए गए ट्रेड
    trade_logs = []
    sl_reason_counts = {}
    setup_sl_counts = {}

    in_trade = False
    trade_type = None
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_time = None
    entry_setup = ""
    be_moved = False

    for i in range(15, len(data)):
      row = data.iloc[i]
      prev1 = data.iloc[i - 1]
      prev2 = data.iloc[i - 2]
      curr_time = data.index[i].strftime("%Y-%m-%d %H:%M")

      open_p = float(row["open"])
      high = float(row["high"])
      low = float(row["low"])
      close = float(row["close"])
      atr = max(float(row["atr"]), 0.05)
      sh = float(row["swing_high"])
      sl_lvl = float(row["swing_low"])
      ema9 = float(row["ema_9"])
      ema20 = float(row["ema_20"])
      ema50 = float(row["ema_50"])

      candle_body = abs(close - open_p)
      candle_range = max(high - low, 1e-6)
      # मजबूत कैंडल फ़िल्टर (कमजोर कैंडल्स को बाहर रखने के लिए)
      strong_candle = (candle_body / candle_range) >= 0.50

      # 1. चालू ट्रेड का प्रबंधन (Break-Even Shield + SL/TP Check)
      if in_trade:
        if trade_type == "BUY":
          # यदि 65% टारगेट की ओर बढ़ गया है तो SL को एंट्री के पास सुरक्षित करें (Break-Even)
          if not be_moved and high >= entry_price + (
              0.65 * (tp_price - entry_price)
          ):
            sl_price = entry_price - (0.15 * atr)
            be_moved = True

          if low <= sl_price:
            in_trade = False
            if be_moved and sl_price >= entry_price - (0.2 * atr):
              be_saves += 1
              target_hits += 1  # सुरक्षित निकास (बिना बड़े नुकसान के बचाव)
              trade_logs.append({
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "BUY (खरीद)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "परिणाम": "टारगेट / सेफ एग्जिट ✅",
                  "SL कारण": (
                      "ब्रेक-ईवन सुरक्षा (Break-Even Shield) ने SL कटने से बचा लिया"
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
                "एंट्री भाव": round(entry_price, 2),
                "निकास भाव": round(tp_price, 2),
                "परिणाम": "टारगेट हिट ✅",
                "SL कारण": "टारगेट सफलतापूर्वक पूरा हुआ",
            })

        elif trade_type == "SELL":
          if not be_moved and low <= entry_price - (
              0.65 * (entry_price - tp_price)
          ):
            sl_price = entry_price + (0.15 * atr)
            be_moved = True

          if high >= sl_price:
            in_trade = False
            if be_moved and sl_price <= entry_price + (0.2 * atr):
              be_saves += 1
              target_hits += 1
              trade_logs.append({
                  "एंट्री समय": entry_time,
                  "निकास समय": curr_time,
                  "दिशा": "SELL (बिक्री)",
                  "एंट्री सेटअप": entry_setup,
                  "एंट्री भाव": round(entry_price, 2),
                  "निकास भाव": round(sl_price, 2),
                  "परिणाम": "टारगेट / सेफ एग्जिट ✅",
                  "SL कारण": (
                      "ब्रेक-ईवन सुरक्षा (Break-Even Shield) ने SL कटने से बचा लिया"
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
                "एंट्री भाव": round(entry_price, 2),
                "निकास भाव": round(tp_price, 2),
                "परिणाम": "टारगेट हिट ✅",
                "SL कारण": "टारगेट सफलतापूर्वक पूरा हुआ",
            })

      # 2. सभी 6 सेटअप्स का अपग्रेडेड और सुरक्षित एंट्री लॉजिक
      if not in_trade and strong_candle:
        sl_dist = atr * self.sl_mult
        tp_dist = atr * self.tp_mult

        # ट्रेंड और मोमेंटम कन्फर्मेशन
        uptrend = close > ema9 and ema9 > ema20 and ema20 > ema50
        downtrend = close < ema9 and ema9 < ema20 and ema20 < ema50

        # FVG गैप का आकार कम से कम 0.35 * ATR होना चाहिए (छोटे कमजोर गैप फ़िल्टर)
        bull_fvg_size = low - float(prev2["high"])
        bear_fvg_size = float(prev2["low"]) - high

        # BOS रीटेस्ट शर्त: पिछली कैंडल ने ब्रेकआउट किया और इस कैंडल ने लो का रीटेस्ट करके ऊपर क्लोज़ दिया
        bull_bos_retest = (
            float(prev1["close"]) > sh
            and low <= float(prev1["high"])
            and close > float(prev1["close"])
        )
        bear_bos_retest = (
            float(prev1["close"]) < sl_lvl
            and high >= float(prev1["low"])
            and close < float(prev1["close"])
        )

        # --- BUY SIDE (सबसे सुरक्षित से क्रमवार) ---
        if (
            uptrend
            and low < sl_lvl
            and close > float(prev1["high"])
            and close > open_p
        ):
          in_trade, trade_type, entry_setup = (
              True,
              "BUY",
              "सुरक्षित लिक्विडिटी स्वीप (SSL Sweep)",
          )
        elif uptrend and bull_fvg_size >= (0.35 * atr) and close > open_p:
          in_trade, trade_type, entry_setup = (
              True,
              "BUY",
              "मजबूत FVG गैप (Bullish FVG)",
          )
        elif uptrend and bull_bos_retest:
          in_trade, trade_type, entry_setup = (
              True,
              "BUY",
              "रीटेस्ट माइक्रो-ब्रेकआउट (Bullish BOS Retest)",
          )

        # --- SELL SIDE (सबसे सुरक्षित से क्रमवार) ---
        elif (
            downtrend
            and high > sh
            and close < float(prev1["low"])
            and close < open_p
        ):
          in_trade, trade_type, entry_setup = (
              True,
              "SELL",
              "सुरक्षित लिक्विडिटी स्वीप (BSL Sweep)",
          )
        elif downtrend and bear_fvg_size >= (0.35 * atr) and close < open_p:
          in_trade, trade_type, entry_setup = (
              True,
              "SELL",
              "मजबूत FVG गैप (Bearish FVG)",
          )
        elif downtrend and bear_bos_retest:
          in_trade, trade_type, entry_setup = (
              True,
              "SELL",
              "रीटेस्ट माइक्रो-ब्रेकडाउन (Bearish BOS Retest)",
          )

        if in_trade:
          total_trades += 1
          entry_price = close
          be_moved = False
          if trade_type == "BUY":
            # स्ट्रक्चर स्विंग लो और 1.5x ATR दोनों से नीचे सुरक्षित SL
            sl_price = min(entry_price - sl_dist, sl_lvl - (0.4 * atr))
            tp_price = entry_price + tp_dist
          else:
            sl_price = max(entry_price + sl_dist, sh + (0.4 * atr))
            tp_price = entry_price - tp_dist
          entry_time = curr_time

    last_close = float(data["close"].iloc[-1])
    last_ema20 = float(data["ema_20"].iloc[-1])
    live_signal = "BUY (खरीदें)" if last_close >= last_ema20 else "SELL (बेचें)"

    return {
        "total_trades": total_trades,
        "target_hits": target_hits,
        "sl_hits": sl_hits,
        "be_saves": be_saves,
        "live_signal": live_signal,
        "sl_reason_counts": sl_reason_counts,
        "setup_sl_counts": setup_sl_counts,
        "logs": pd.DataFrame(trade_logs),
    }


# ==========================================
# 4. CLEAN MOBILE-FRIENDLY STREAMLIT UI
# ==========================================
st.title("🛡️ अल्ट्रा-सेफ ICT बैकटेस्ट (सभी सेटअप सुधरे हुए)")

with st.sidebar:
  st.header("⚙️ इंडेक्स और सुरक्षा सेटिंग्स")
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
      "3. टाइमफ्रेम और अवधि चुनें",
      [
          "10 साल - Daily (1d)",
          "2 साल - Hourly (1h)",
          "60 दिन - 15 Min (15m)",
          "5 साल - Daily (1d)",
      ],
      index=0,
  )

  if "10 साल" in tf_choice:
    period, interval = "10y", "1d"
  elif "2 साल" in tf_choice:
    period, interval = "730d", "1h"
  elif "60 दिन" in tf_choice:
    period, interval = "60d", "15m"
  else:
    period, interval = "5y", "1d"

  sl_buffer = st.slider(
      "4. SL सुरक्षा बफर (विक हंटिंग से बचाव)", 1.1, 2.2, 1.5, step=0.05
  )
  tp_target = st.slider(
      "5. टारगेट दूरी (Target Multiplier)", 0.8, 2.0, 1.3, step=0.05
  )
  candles_per_page = st.slider("6. चार्ट पर एक पेज में कैंडल्स", 50, 500, 150)

run_clicked = st.button(
    "🚀 अल्ट्रा-सेफ बैकटेस्ट चलाएं (Run)",
    type="primary",
    use_container_width=True,
)

if run_clicked:
  st.session_state["run_active"] = True

if st.session_state.get("run_active", False):
  with st.spinner(
      f"{selected_name} ({symbol}) पर सभी सुधरे हुए सेटअप्स के साथ बैकटेस्ट चल"
      " रहा है..."
  ):
    df = fetch_historical_data(symbol, period=period, interval=interval)

  if not df.empty and len(df) > 20:
    engine = UltraSafeICTEngine(sl_mult=sl_buffer, tp_mult=tp_target)
    result = engine.run_backtest(df)

    st.success(f"✅ {selected_name} ({symbol}) का अल्ट्रा-सेफ बैकटेस्ट पूरा हुआ!")

    # 1. मुख्य संख्या (केवल संख्या - बिना परसेंटेज)
    st.subheader("🔢 बैकटेस्ट परिणाम (कुल संख्या)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("कुल ट्रेड की संख्या", result["total_trades"])
    col2.metric("टारगेट / सेफ हिट ✅", result["target_hits"])
    col3.metric("SL हिट संख्या ❌", result["sl_hits"])
    col4.metric("वर्तमान सिग्नल", result["live_signal"])

    st.info(
        "🛡️ **Break-Even Shield सुरक्षा:** इस बैकटेस्ट में कुल"
        f" **{result['be_saves']}** ट्रेड्स को ब्रेक-ईवन सुरक्षा ने SL कटने से बचाया है।"
    )

    st.divider()

    # 2. बचे हुए SL हिट होने का कारण (पूरी तरह हिंदी में)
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
        f"⚠️ {selected_name} ({symbol}) के लिए डेटा उपलब्ध नहीं है। कृपया दूसरा"
        " इंडेक्स चुनें।"
    )
else:
  st.info(
      "बाएं तरफ़ साइडबार से अपना इंडेक्स चुनें और ऊपर **'🚀 अल्ट्रा-सेफ बैकटेस्ट"
      " चलाएं (Run)'** बटन दबाएं।"
  )
