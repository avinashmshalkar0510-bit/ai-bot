import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# पेज सेटअप
st.set_page_config(page_title="Simple ICT Backtest Dashboard", layout="wide")


# ==========================================
# 1. 10-YEAR DATA FETCHER WITH CACHING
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
# 2. BACKTEST & ICT TRADING ENGINE
# ==========================================
class SimpleICTBacktester:

  def __init__(self, risk_per_trade=0.01):
    self.risk_per_trade = risk_per_trade

  def run_backtest(self, df):
    """पिछले डेटा पर ICT (BOS/CHoCH + Discount/Premium + ATR SL/TP) का बैकटेस्ट करता है

    और केवल संख्या (Count) में परिणाम देता है।
    """
    data = df.copy()

    # इंडिकेटर्स और स्विंग लेवल्स की गणना
    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum(
            abs(data["high"] - data["close"].shift(1)),
            abs(data["low"] - data["close"].shift(1)),
        ),
    )
    data["atr"] = tr.rolling(14).mean()
    data["swing_high"] = data["high"].rolling(20).max().shift(1)
    data["swing_low"] = data["low"].rolling(20).min().shift(1)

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
    for i in range(25, len(data)):
      row = data.iloc[i]
      prev_row = data.iloc[i - 1]
      curr_date = data.index[i].strftime("%Y-%m-%d")

      high = float(row["high"])
      low = float(row["low"])
      close = float(row["close"])
      atr = float(row["atr"]) if not np.isnan(row["atr"]) else 1.0
      sh = float(row["swing_high"])
      sl_lvl = float(row["swing_low"])

      # यदि ट्रेड चल रहा है, तो चेक करें कि Target हिट हुआ या SL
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

      # नया ट्रेड सेटअप खोजें (ICT Market Structure Shift + FVG/Momentum)
      sl_dist = max(atr * 1.5, 0.5)

      # Bullish Setup (Break of Structure ऊपर की तरफ)
      if close > sh and float(prev_row["close"]) <= sh:
        in_trade = True
        trade_type = "BUY"
        total_trades += 1
        entry_price = close
        sl_price = entry_price - sl_dist
        tp_price = entry_price + (sl_dist * 2.0)  # 1:2 Risk-Reward
        entry_date = curr_date

      # Bearish Setup (Break of Structure नीचे की तरफ)
      elif close < sl_lvl and float(prev_row["close"]) >= sl_lvl:
        in_trade = True
        trade_type = "SELL"
        total_trades += 1
        entry_price = close
        sl_price = entry_price + sl_dist
        tp_price = entry_price - (sl_dist * 2.0)  # 1:2 Risk-Reward
        entry_date = curr_date

    # अंतिम कैंडल के आधार पर वर्तमान लाइव सिग्नल
    last_close = float(data["close"].iloc[-1])
    last_sh = float(data["swing_high"].iloc[-1])
    last_sl = float(data["swing_low"].iloc[-1])
    eq = (last_sh + last_sl) / 2

    if last_close > last_sh:
      live_signal = "BUY / LONG"
    elif last_close < last_sl:
      live_signal = "SELL / SHORT"
    else:
      live_signal = "WAIT (प्रतीक्षा करें)"

    zone = "DISCOUNT (सस्ता ज़ोन)" if last_close < eq else "PREMIUM (महंगा ज़ोन)"

    return {
        "total_trades": total_trades,
        "target_hits": target_hits,
        "sl_hits": sl_hits,
        "open_trades": 1 if in_trade else 0,
        "live_signal": live_signal,
        "current_price": round(last_close, 2),
        "zone": zone,
        "logs": pd.DataFrame(trade_logs),
    }


# ==========================================
# 3. SIMPLE STREAMLIT UI & RUN BUTTON
# ==========================================
st.title("📊 Simple ICT Backtest & Trading Dashboard")

# साइडबार में साफ़ इनपुट विकल्प
with st.sidebar:
  st.header("⚙️ सेटिंग्स चुनें")
  market = st.selectbox("मार्केट", ["Indian Stocks (NSE)", "Crypto"])
  if market == "Indian Stocks (NSE)":
    symbol = st.text_input("सिंबल डालें (जैसे RELIANCE.NS, ^NSEI)", "RELIANCE.NS")
  else:
    symbol = st.text_input("सिंबल डालें (जैसे BTC-USD, ETH-USD)", "BTC-USD")

  period = st.selectbox("कितने साल का डेटा", ["10y", "5y", "2y", "1y"], index=0)
  candles_per_page = st.slider("चार्ट पर एक पेज में कैंडल्स", 50, 500, 150)

# मुख्य स्क्रीन पर बड़ा RUN बटन
run_clicked = st.button(
    "🚀 Run Backtest & Analysis", type="primary", use_container_width=True
)

# सेशन स्टेट का उपयोग ताकि पेज बदलने पर डेटा गायब न हो
if run_clicked:
  st.session_state["run_active"] = True

if st.session_state.get("run_active", False):
  with st.spinner("डेटा लोड हो रहा है और बैकटेस्ट चल रहा है..."):
    df = fetch_historical_data(symbol, period=period, interval="1d")

  if not df.empty and len(df) > 30:
    engine = SimpleICTBacktester()
    result = engine.run_backtest(df)

    st.success(f"✅ {symbol} ({period}) का बैकटेस्ट पूरा हुआ!")

    # ==========================================
    # मुख्य बैकटेस्ट संख्या (केवल संख्या - बिना परसेंटेज)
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
    # चार्ट (Pagination के साथ ताकि 10 साल का डेटा तेज़ चले)
    # ==========================================
    st.subheader(f"📈 प्राइस चार्ट ({period} हिस्टोरिकल डेटा)")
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
                name=symbol,
            )
        ]
    )
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=480,
        template="plotly_dark",
        title=(
            f"{symbol} चार्ट (पेज {page}/{total_pages} :"
            f" {page_df.index[0].strftime('%Y-%m-%d')} से"
            f" {page_df.index[-1].strftime('%Y-%m-%d')})"
        ),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ==========================================
    # सभी ट्रेड्स की सरल सूची (Trade Log Table)
    # ==========================================
    if not result["logs"].empty:
      st.subheader("📋 सभी ट्रेड्स का विवरण (Trade History)")
      st.dataframe(
          result["logs"].iloc[::-1], use_container_width=True, hide_index=True
      )
  else:
    st.error(
        "डेटा नहीं मिल सका। कृपया सही सिंबल डालें (जैसे RELIANCE.NS, ^NSEI, या"
        " BTC-USD)।"
    )
else:
  st.info(
      "ऊपर दिया गया **'🚀 Run Backtest & Analysis'** बटन दबाएं ताकि बैकटेस्ट शुरू हो"
      " सके।"
  )
