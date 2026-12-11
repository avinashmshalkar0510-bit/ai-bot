import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# पेज सेटअप
st.set_page_config(
    page_title="ICT बैकटेस्ट और हिंदी SL लॉजिक ट्रैकर", layout="wide"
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
# 3. IMPROVED ICT ENGINE (ANTI-WICK SL + TREND FILTER)
# ==========================================
class ImprovedICTEngine:

  def __init__(self, sl_mult=1.15, tp_mult=1.2):
    self.sl_mult = sl_mult
    self.tp_mult = tp_mult

  def diagnose_sl_reason_hindi(
      self, trade_type, sl_price, row, atr, ema9, entry_setup
  ):
    """SL हिट होने के सटीक कारण को साफ़ हिंदी में समझाता है।"""
    high = float(row["high"])
    low = float(row["low"])
    close = float(row["close"])
    open_p = float(row["open"])
    candle_range = high - low

    # 1. स्टॉप-लॉस हंटिंग / लिक्विडिटी ग्रैब
    if trade_type == "BUY" and low <= sl_price and close > sl_price:
      short_label = "स्टॉप-लॉस हंटिंग (Liquidity Grab)"
      full_detail = (
          f"स्टॉप-लॉस हंटिंग: '{entry_setup}' के बाद कैंडल की पूंछ (Wick) ने नीचे आकर"
          " SL काटा और मार्केट वापस ऊपर बंद हुआ।"
      )
      return short_label, full_detail

    if trade_type == "SELL" and high >= sl_price and close < sl_price:
      short_label = "स्टॉप-लॉस हंटिंग (Liquidity Grab)"
      full_detail = (
          f"स्टॉप-लॉस हंटिंग: '{entry_setup}' के बाद कैंडल की पूंछ (Wick) ने ऊपर जाकर"
          " SL काटा और मार्केट वापस नीचे बंद हुआ।"
      )
      return short_label, full_detail

    # 2. अचानक बहुत बड़ी कैंडल / तेज़ उतार-चढ़ाव
    if candle_range > (2.0 * atr):
      short_label = "अचानक तेज़ उतार-चढ़ाव (High Volatility)"
      full_detail = (
          f"अचानक तेज़ उतार-चढ़ाव: '{entry_setup}' के खिलाफ़ अचानक बहुत बड़ी कैंडल बनी"
          " जिससे SL टूट गया।"
      )
      return short_label, full_detail

    # 3. ट्रेंड पलटना / फेकआउट (Fakeout)
    if trade_type == "BUY" and close < ema9 and close < open_p:
      short_label = "ट्रेंड पलटना / फेकआउट (Fakeout)"
      full_detail = (
          f"फेकआउट (गलत ब्रेकआउट): '{entry_setup}' फेल हो गया और प्राइस EMA-9 के"
          " नीचे गिरकर उल्टी दिशा में चला गया।"
      )
      return short_label, full_detail

    if trade_type == "SELL" and close > ema9 and close > open_p:
      short_label = "ट्रेंड पलटना / फेकआउट (Fakeout)"
      full_detail = (
          f"फेकआउट (गलत ब्रेकआउट): '{entry_setup}' फेल हो गया और प्राइस EMA-9 के"
          " ऊपर चढ़कर उल्टी दिशा में चला गया।"
      )
      return short_label, full_detail

    # 4. सामान्य रिट्रेसमेंट
    short_label = "सामान्य गिरावट / रिट्रेसमेंट (Pullback)"
    full_detail = (
        f"सामान्य रिट्रेसमेंट: '{entry_setup}' के बाद मार्केट के हल्के उतार-चढ़ाव में"
        " SL हिट हो गया।"
    )
    return short_label, full_detail

  def run_backtest(self, df):
    data = df.copy()

    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum(
            abs(data["high"] - data["close"].shift(1)),
            abs(data["low"] - data["close"].shift(1)),
        ),
    )
    data["atr"] = tr.rolling(7).mean().bfill()
    data["micro_sh"] = data["high"].rolling(2).max().shift(1)
    data["micro_sl"] = data["low"].rolling(2).min().shift(1)
    data["ema_9"] = data["close"].ewm(span=9, adjust=False).mean()
    data["ema_20"] = data["close"].ewm(span=20, adjust=False).mean()

    total_trades = 0
    target_hits = 0
    sl_hits = 0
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

    for i in range(5, len(data)):
      row = data.iloc[i]
      prev2 = data.iloc[i - 2]
      curr_time = data.index[i].strftime("%Y-%m-%d %H:%M")

      open_p = float(row["open"])
      high = float(row["high"])
      low = float(row["low"])
      close = float(row["close"])
      atr = max(float(row["atr"]), 0.05)
      sh = float(row["micro_sh"])
      sl_lvl = float(row["micro_sl"])
      ema9 = float(row["ema_9"])
      ema20 = float(row["ema_20"])

      # 1. यदि ट्रेड चालू है तो Target या SL चेक करें
      if in_trade:
        if trade_type == "BUY":
          if low <= sl_price:
            sl_hits += 1
            in_trade = False
            short_reason, full_reason = self.diagnose_sl_reason_hindi(
                "BUY", sl_price, row, atr, ema9, entry_setup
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
          if high >= sl_price:
            sl_hits += 1
            in_trade = False
            short_reason, full_reason = self.diagnose_sl_reason_hindi(
                "SELL", sl_price, row, atr, ema9, entry_setup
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

      # 2. नया फास्ट सेटअप (कमजोर Micro-BOS पर EMA-20 ट्रेंड फ़िल्टर के साथ)
      if not in_trade:
        sl_dist = atr * self.sl_mult
        tp_dist = atr * self.tp_mult

        # Bullish Setups (केवल तभी जब प्राइस मुख्य ट्रेंड EMA-20 के ऊपर हो या मजबूत स्वीप/FVG बने)
        if close > sh and close > open_p and close > ema20:
          in_trade, trade_type, entry_setup = (
              True,
              "BUY",
              "माइक्रो-ब्रेकआउट (Bullish BOS)",
          )
        elif low > float(prev2["high"]) and close > ema20:
          in_trade, trade_type, entry_setup = (
              True,
              "BUY",
              "FVG गैप एंट्री (Bullish FVG)",
          )
        elif low < sl_lvl and close > open_p and close > ema9:
          in_trade, trade_type, entry_setup = (
              True,
              "BUY",
              "लिक्विडिटी स्वीप एंट्री (SSL Sweep)",
          )
        elif close > open_p and close > ema9 and close > ema20:
          in_trade, trade_type, entry_setup = (
              True,
              "BUY",
              "तेज़ मोमेंटम एंट्री (EMA-9)",
          )

        # Bearish Setups (केवल तभी जब प्राइस मुख्य ट्रेंड EMA-20 के नीचे हो या मजबूत स्वीप/FVG बने)
        elif close < sl_lvl and close < open_p and close < ema20:
          in_trade, trade_type, entry_setup = (
              True,
              "SELL",
              "माइक्रो-ब्रेकडाउन (Bearish BOS)",
          )
        elif high < float(prev2["low"]) and close < ema20:
          in_trade, trade_type, entry_setup = (
              True,
              "SELL",
              "FVG गैप एंट्री (Bearish FVG)",
          )
        elif high > sh and close < open_p and close < ema9:
          in_trade, trade_type, entry_setup = (
              True,
              "SELL",
              "लिक्विडिटी स्वीप एंट्री (BSL Sweep)",
          )
        elif close < open_p and close < ema9 and close < ema20:
          in_trade, trade_type, entry_setup = (
              True,
              "SELL",
              "तेज़ मोमेंटम एंट्री (EMA-9)",
          )

        if in_trade:
          total_trades += 1
          entry_price = close
          sl_price = (
              (entry_price - sl_dist)
              if trade_type == "BUY"
              else (entry_price + sl_dist)
          )
          tp_price = (
              (entry_price + tp_dist)
              if trade_type == "BUY"
              else (entry_price - tp_dist)
          )
          entry_time = curr_time

    last_close = float(data["close"].iloc[-1])
    last_ema9 = float(data["ema_9"].iloc[-1])
    live_signal = "BUY (खरीदें)" if last_close >= last_ema9 else "SELL (बेचें)"

    return {
        "total_trades": total_trades,
        "target_hits": target_hits,
        "sl_hits": sl_hits,
        "live_signal": live_signal,
        "sl_reason_counts": sl_reason_counts,
        "setup_sl_counts": setup_sl_counts,
        "logs": pd.DataFrame(trade_logs),
    }


# ==========================================
# 4. MOBILE-FRIENDLY STREAMLIT UI
# ==========================================
st.title("⚡ ICT बैकटेस्ट और हिंदी SL लॉजिक डैशबोर्ड")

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

  # विक हंटिंग से बचने के लिए SL बफर कंट्रोल
  sl_buffer = st.slider(
      "4. SL बफर (विक हंटिंग से बचने के लिए)", 0.8, 1.8, 1.15, step=0.05
  )
  candles_per_page = st.slider("5. चार्ट पर एक पेज में कैंडल्स", 50, 500, 150)

run_clicked = st.button(
    "🚀 बैकटेस्ट चलाएं और SL का कारण देखें (Run)",
    type="primary",
    use_container_width=True,
)

if run_clicked:
  st.session_state["run_active"] = True

if st.session_state.get("run_active", False):
  with st.spinner(
      f"{selected_name} ({symbol}) का डेटा लोड हो रहा है और SL लॉजिक की जांच"
      " हो रही है..."
  ):
    df = fetch_historical_data(symbol, period=period, interval=interval)

  if not df.empty and len(df) > 10:
    engine = ImprovedICTEngine(sl_mult=sl_buffer, tp_mult=1.2)
    result = engine.run_backtest(df)

    st.success(f"✅ {selected_name} ({symbol}) का बैकटेस्ट पूरा हुआ!")

    # 1. मुख्य संख्या (केवल संख्या - बिना परसेंटेज)
    st.subheader("🔢 बैकटेस्ट परिणाम (कुल संख्या)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("कुल ट्रेड की संख्या", result["total_trades"])
    col2.metric("टारगेट हिट संख्या ✅", result["target_hits"])
    col3.metric("SL हिट संख्या ❌", result["sl_hits"])
    col4.metric("वर्तमान सिग्नल", result["live_signal"])

    st.divider()

    # 2. SL हिट होने का लॉजिक (पूरी तरह हिंदी में)
    st.subheader("🔍 SL हिट होने का कारण (साफ़ हिंदी में समझें)")
    c_left, c_right = st.columns(2)

    with c_left:
      st.write("**1. किस वजह से कितने SL हिट हुए (मुख्य कारण और संख्या):**")
      if result["sl_reason_counts"]:
        reason_df = pd.DataFrame(
            list(result["sl_reason_counts"].items()),
            columns=["SL हिट होने का कारण (हिंदी में)", "SL हिट संख्या"],
        ).sort_values(by="SL हिट संख्या", ascending=False)
        st.dataframe(reason_df, use_container_width=True, hide_index=True)

    with c_right:
      st.write("**2. किस एंट्री सेटअप में कितने SL कटे (सेटअप के अनुसार संख्या):**")
      if result["setup_sl_counts"]:
        setup_df = pd.DataFrame(
            list(result["setup_sl_counts"].items()),
            columns=["एंट्री सेटअप का नाम", "SL हिट संख्या"],
        ).sort_values(by="SL हिट संख्या", ascending=False)
        st.dataframe(setup_df, use_container_width=True, hide_index=True)

    st.divider()

    # 3. मोबाइल-फ्रेंडली कार्ड व्यू (ताकि हिंदी वाक्य बिना कटे साफ़ दिखे)
    if not result["logs"].empty:
      st.subheader("📋 ट्रेड्स और SL कटने का पूरा हिंदी विवरण (Mobile View)")
      filter_option = st.radio(
          "कौन से ट्रेड देखना चाहते हैं?",
          ["केवल SL हिट हुए ट्रेड (Only SL Hits ❌)", "सभी ट्रेड (All Trades)"],
          horizontal=True,
      )
      logs_df = result["logs"].iloc[::-1]
      if "Only SL Hits" in filter_option:
        logs_df = logs_df[logs_df["परिणाम"] == "SL हिट ❌"]

      view_mode = st.radio(
          "देखने का तरीका चुनें:",
          ["📱 मोबाइल कार्ड (पूरा टेक्स्ट बिना कटे)", "📊 टेबल व्यू"],
          horizontal=True,
      )

      if "मोबाइल कार्ड" in view_mode:
        # मोबाइल पर बिना कटे पढ़ने के लिए टॉप 50 कार्ड्स दिखाएं
        for idx, r in logs_df.head(50).iterrows():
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
            st.info(f"**पूरा कारण:** {r['SL कारण']}")
      else:
        st.dataframe(
            logs_df.head(500), use_container_width=True, hide_index=True
        )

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
      "बाएं तरफ़ साइडबार से अपना इंडेक्स चुनें और ऊपर **'🚀 बैकटेस्ट चलाएं और SL का"
      " कारण देखें (Run)'** बटन दबाएं।"
  )
