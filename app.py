import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# पेज सेटअप
st.set_page_config(page_title="NSE/BSE & Crypto ICT Backtest", layout="wide")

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
# 2. 10-YEAR DATA FETCHER WITH CACHING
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
# 3. HIGH-FREQUENCY ICT BACKTEST ENGINE
# ==========================================
class HighFrequencyICTBacktester:

  def __init__(self, swing_lookback=5, rr_ratio=1.5):
    self.swing_lookback = swing_lookback
    self.rr_ratio = rr_ratio

  def run_backtest(self, df):
    """अधिक ट्रेड सेटअप्स के लिए 5-कैंडल इंटरनल स्विंग ब्रेकआउट (MSS/BOS) +

    डिस्काउंट/प्रीमियम मोमेंटम पर काम करता है और केवल संख्या (Count) देता है।
    """
    data = df.copy()

    # ATR (14) और शॉर्ट-टर्म इंटरनल स्विंग लेवल्स (अधिक ट्रेड्स के लिए 5 कैंडल)
    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum(
            abs(data["high"] - data["close"].shift(1)),
            abs(data["low"] - data["close"].shift(1)),
        ),
    )
    data["atr"] = tr.rolling(14).mean()
    data["internal_sh"] = data["high"].rolling(self.swing_lookback).max().shift(1)
    data["internal_sl"] = data["low"].rolling(self.swing_lookback).min().shift(1)
    data["ema_20"] = data["close"].ewm(span=20, adjust=False).mean()

    total_trades = 0
    target_hits = 0
    sl_hits = 0
    trade_logs = []

    in_trade = False
    trade_type = None
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_date = None

    # कैंडल-दर-कैंडल सिमुलेशन
    for i in range(21, len(data)):
      row = data.iloc[i]
      prev_row = data.iloc[i - 1]
      curr_date = data.index[i].strftime("%Y-%m-%d")

      open_p = float(row["open"])
      high = float(row["high"])
      low = float(row["low"])
      close = float(row["close"])
      atr = float(row["atr"]) if not np.isnan(row["atr"]) else 1.0
      sh = float(row["internal_sh"])
      sl_lvl = float(row["internal_sl"])
      ema20 = float(row["ema_20"])

      # यदि ट्रेड खुला है तो Target या SL चेक करें
      if in_trade:
        if trade_type == "BUY":
          if low <= sl_price:
            sl_hits += 1
            in_trade = False
            trade_logs.append({
                "Entry Date": entry_date,
                "Exit Date": curr_date,
                "Type": "BUY",
                "Entry": round(entry_price, 2),
                "Exit": round(sl_price, 2),
                "Result": "SL HIT ❌",
            })
          elif high >= tp_price:
            target_hits += 1
            in_trade = False
            trade_logs.append({
                "Entry Date": entry_date,
                "Exit Date": curr_date,
                "Type": "BUY",
                "Entry": round(entry_price, 2),
                "Exit": round(tp_price, 2),
                "Result": "TARGET HIT ✅",
            })
        elif trade_type == "SELL":
          if high >= sl_price:
            sl_hits += 1
            in_trade = False
            trade_logs.append({
                "Entry Date": entry_date,
                "Exit Date": curr_date,
                "Type": "SELL",
                "Entry": round(entry_price, 2),
                "Exit": round(sl_price, 2),
                "Result": "SL HIT ❌",
            })
          elif low <= tp_price:
            target_hits += 1
            in_trade = False
            trade_logs.append({
                "Entry Date": entry_date,
                "Exit Date": curr_date,
                "Type": "SELL",
                "Entry": round(entry_price, 2),
                "Exit": round(tp_price, 2),
                "Result": "TARGET HIT ✅",
            })
        continue

      # अधिक ट्रेड सेटअप्स के लिए तेज़ SL दूरी और मल्टी-कंडीशन एंट्री
      sl_dist = max(atr * 1.1, 0.5)

      # सेटअप 1: Bullish Internal BOS या Liquidity Sweep Reversal
      bull_bos = close > sh and close > open_p
      bull_sweep = (
          low < sl_lvl
          and close > sl_lvl
          and close > open_p
          and close > ema20
      )

      # सेटअप 2: Bearish Internal BOS या Liquidity Sweep Reversal
      bear_bos = close < sl_lvl and close < open_p
      bear_sweep = (
          high > sh and close < sh and close < open_p and close < ema20
      )

      if bull_bos or bull_sweep:
        in_trade = True
        trade_type = "BUY"
        total_trades += 1
        entry_price = close
        sl_price = entry_price - sl_dist
        tp_price = entry_price + (sl_dist * self.rr_ratio)
        entry_date = curr_date

      elif bear_bos or bear_sweep:
        in_trade = True
        trade_type = "SELL"
        total_trades += 1
        entry_price = close
        sl_price = entry_price + sl_dist
        tp_price = entry_price - (sl_dist * self.rr_ratio)
        entry_date = curr_date

    # लाइव सिग्नल स्थिति
    last_close = float(data["close"].iloc[-1])
    last_sh = float(data["internal_sh"].iloc[-1])
    last_sl = float(data["internal_sl"].iloc[-1])

    if last_close > last_sh:
      live_signal = "BUY / LONG"
    elif last_close < last_sl:
      live_signal = "SELL / SHORT"
    else:
      live_signal = "WAIT (प्रतीक्षा करें)"

    return {
        "total_trades": total_trades,
        "target_hits": target_hits,
        "sl_hits": sl_hits,
        "live_signal": live_signal,
        "logs": pd.DataFrame(trade_logs),
    }


# ==========================================
# 4. SIMPLE STREAMLIT UI WITH INDEX DROPDOWN
# ==========================================
st.title("📊 NSE / BSE & Crypto ICT Backtest Dashboard")

# साइडबार में इंडेक्स और मार्केट चुनने की ऑटोमेटिक लिस्ट
with st.sidebar:
  st.header("⚙️ इंडेक्स और मार्केट चुनें")
  category = st.selectbox(
      "1. मार्केट श्रेणी चुनें (Category)", list(MARKET_SYMBOLS.keys())
  )
  selected_name = st.selectbox(
      "2. इंडेक्स या स्टॉक चुनें (List)",
      list(MARKET_SYMBOLS[category].keys()),
  )
  symbol = MARKET_SYMBOLS[category][selected_name]

  # यदि यूज़र कोई अलग स्टॉक/इंडेक्स खुद टाइप करना चाहे
  custom_symbol = st.text_input(
      "या कस्टम सिंबल डालें (वैकल्पिक, जैसे TATAPOWER.NS)", ""
  )
  if custom_symbol.strip() != "":
    symbol = custom_symbol.strip().upper()
    selected_name = symbol

  st.info(f"चयनित टिकर: **{symbol}**")

  period = st.selectbox(
      "3. कितने साल का डेटा", ["10y", "5y", "2y", "1y"], index=0
  )
  candles_per_page = st.slider("4. चार्ट पर एक पेज में कैंडल्स", 50, 500, 150)

# मुख्य स्क्रीन पर बड़ा RUN बटन
run_clicked = st.button(
    "🚀 Run Backtest & Analysis", type="primary", use_container_width=True
)

if run_clicked:
  st.session_state["run_active"] = True

if st.session_state.get("run_active", False):
  with st.spinner(
      f"{selected_name} ({symbol}) का डेटा लोड हो रहा है और बैकटेस्ट चल रहा"
      " है..."
  ):
    df = fetch_historical_data(symbol, period=period, interval="1d")

  if not df.empty and len(df) > 25:
    engine = HighFrequencyICTBacktester(swing_lookback=5, rr_ratio=1.5)
    result = engine.run_backtest(df)

    st.success(f"✅ {selected_name} ({symbol}) - {period} का बैकटेस्ट पूरा हुआ!")

    # ==========================================
    # मुख्य बैकटेस्ट संख्या (सिर्फ़ संख्या - बिना परसेंटेज)
    # ==========================================
    st.subheader("🔢 बैकटेस्ट परिणाम (कुल संख्या)")
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        label="कुल ट्रेड की संख्या (Total Trades)", value=result["total_trades"]
    )
    col2.metric(
        label="टारगेट हिट संख्या (Target Hit)", value=result["target_hits"]
    )
    col3.metric(label="SL हिट संख्या (Stop Loss Hit)", value=result["sl_hits"])
    col4.metric(
        label="वर्तमान सिग्नल (Current Signal)", value=result["live_signal"]
    )

    st.divider()

    # ==========================================
    # चार्ट (Pagination के साथ)
    # ==========================================
    st.subheader(f"📈 {selected_name} प्राइस चार्ट ({period} डेटा)")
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
        height=480,
        template="plotly_dark",
        title=(
            f"{selected_name} ({symbol}) चार्ट (पेज {page}/{total_pages} :"
            f" {page_df.index[0].strftime('%Y-%m-%d')} से"
            f" {page_df.index[-1].strftime('%Y-%m-%d')})"
        ),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ==========================================
    # सभी ट्रेड्स की सरल सूची
    # ==========================================
    if not result["logs"].empty:
      st.subheader("📋 सभी ट्रेड्स का विवरण (Trade History)")
      st.dataframe(
          result["logs"].iloc[::-1], use_container_width=True, hide_index=True
      )
  else:
    st.error(
        f"⚠️ {selected_name} ({symbol}) के लिए डेटा उपलब्ध नहीं हो सका। कृपया"
        " लिस्ट से कोई दूसरा इंडेक्स चुनें।"
    )
else:
  st.info(
      "बाएं तरफ़ साइडबार से अपना पसंदीदा **NSE या BSE इंडेक्स** चुनें और ऊपर"
      " **'🚀 Run Backtest & Analysis'** बटन दबाएं।"
  )
