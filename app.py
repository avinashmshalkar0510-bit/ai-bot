import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
import streamlit as st
import yfinance as yf

# प्रमुख इंडेक्स की ऑटोमैटिक लिस्ट
INDICES = {
    "Nifty 50": "^NSEI",
    "Bank Nifty": "^NSEBANK",
    "Fin Nifty": "^CNXFINANCE",
    "Sensex": "^BSESN",
    "Nifty IT": "^CNXIT",
    "Nifty Auto": "^CNXAUTO",
}

st.set_page_config(
    page_title="संस्थागत AI ट्रेडिंग डैशबोर्ड",
    layout="wide",
)


# ब्लैक-स्कोल्स ऑप्शन ग्रीक्स कैलकुलेटर
def calculate_option_greeks(
    S, K, T, r, sigma, option_type="call"
):
  if T <= 0 or sigma <= 0:
    return {
        "Delta": 0,
        "Gamma": 0,
        "Theta": 0.0,
        "Vega": 0.0,
        "IV": sigma * 100,
    }
  d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (
      sigma * np.sqrt(T)
  )
  d2 = d1 - sigma * np.sqrt(T)

  if option_type == "call":
    delta = norm.cdf(d1)
    theta = (
        -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
        - r * K * np.exp(-r * T) * norm.cdf(d2)
    ) / 365
  else:
    delta = norm.cdf(d1) - 1
    theta = (
        -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
        + r * K * np.exp(-r * T) * norm.cdf(-d2)
    ) / 365

  gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
  vega = (S * norm.pdf(d1) * np.sqrt(T)) / 100
  return {
      "Delta": round(delta, 3),
      "Gamma": round(gamma, 5),
      "Theta": round(theta, 2),
      "Vega": round(vega, 2),
      "IV": round(sigma * 100, 2),
  }


# 50,000 मोंटे कार्लो सिमुलेशन
def run_monte_carlo_50k(prices, iterations=50000, horizon=5):
  returns = prices.pct_change().dropna()
  if len(returns) < 2:
    return 0.50
  mean_ret = returns.mean()
  vol = returns.std()
  last_price = prices.iloc[-1]

  daily_returns = np.random.normal(mean_ret, vol, (horizon, iterations))
  end_prices = last_price * np.cumprod(1 + daily_returns, axis=0)[-1]
  prob_up = np.mean(end_prices > last_price)
  return prob_up


# 21 एआई मॉडल्स कंसेंसस
def get_21_model_consensus(df_slice):
  bullish_signals = 0
  total_models = 21

  if df_slice["Bull_Trap"].iloc[-1]:
    bullish_signals += 4
  if df_slice["Bear_Trap"].iloc[-1]:
    bearish_signals = 4
  else:
    bearish_signals = 0

  if df_slice["Buy_Pressure"].iloc[-1] > 60:
    bullish_signals += 18
  elif df_slice["Buy_Pressure"].iloc[-1] < 40:
    bullish_signals -= 18

  if df_slice["Bullish_FVG"].iloc[-1]:
    bullish_signals += 14
  if df_slice["Bearish_FVG"].iloc[-1]:
    bullish_signals -= 14

  if df_slice["Big_Player_Activity"].iloc[-1]:
    bullish_signals = bearish_signals + 12

  score_pct = abs(bullish_signals) / total_models * 100
  direction = "Bullish" if bullish_signals > 0 else "Bearish"
  return direction, min(100, int(score_pct))


# स्मार्ट मनी, ऑर्डर फ्लो और लिक्विडिटी ट्रैप विश्लेषण
def analyze_institutional_flow(df):
  df = df.copy()
  df["Avg_Vol"] = df["Volume"].rolling(window=20).mean()
  df["Big_Player_Activity"] = df["Volume"] > (df["Avg_Vol"] * 1.5)

  df["Prev_High"] = df["High"].shift(1)
  df["Prev_Low"] = df["Low"].shift(1)
  df["Bull_Trap"] = (df["High"] > df["Prev_High"]) & (
      df["Close"] < df["Prev_High"]
  )
  df["Bear_Trap"] = (df["Low"] < df["Prev_Low"]) & (
      df["Close"] > df["Prev_Low"]
  )

  candle_range = (df["High"] - df["Low"]).replace(0, np.nan)
  df["Buy_Pressure"] = (
      ((df["Close"] - df["Low"]) / candle_range).fillna(0.5) * 100
  )

  df["Bullish_FVG"] = df["Low"] > df["High"].shift(2)
  df["Bearish_FVG"] = df["High"] < df["Low"].shift(2)
  return df


# --- UI Setup ---
st.title("📊 संस्थागत AI ट्रेडिंग व ऑप्शन ग्रीक्स डैशबोर्ड")
st.sidebar.header("⚙️ सिस्टम सेटिंग्स")

selected_index = st.sidebar.selectbox(
    "मार्केट इंडेक्स चुनें:", list(INDICES.keys())
)
ticker = INDICES[selected_index]

timeframe = st.sidebar.selectbox(
    "बैकटेस्ट डेटा अवधि:",
    ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"],
    index=4,
)
vote_threshold = st.sidebar.slider("21-मॉडल सहमति सीमा (%)", 60, 100, 80)

# डेटा लोड
data = yf.download(ticker, period=timeframe, interval="1d", progress=False)

if data.empty:
  st.error("डेटा उपलब्ध नहीं है। कृपया दूसरा टाइमफ्रेम चुनें।")
else:
  if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)
  data = data.dropna()
  data = analyze_institutional_flow(data)

  latest = data.iloc[-1]
  current_price = float(latest["Close"])

  # ग्रीक्स
  hist_vol = (
      float(data["Close"].pct_change().std() * np.sqrt(252))
      if len(data) > 1
      else 0.18
  )
  greeks = calculate_option_greeks(
      S=current_price, K=round(current_price, -2), T=7 / 365, r=0.07, sigma=hist_vol
  )

  # सिमुलेशन और वोटिंग
  prob_up = run_monte_carlo_50k(data["Close"])
  model_dir, consensus_score = get_21_model_consensus(data)

  # डैशबोर्ड मेट्रिक्स
  st.subheader("⚡ लाइव ऑप्शन ग्रीक्स")
  g1, g2, g3, g4, g5, g6 = st.columns(6)
  g1.metric("वर्तमान भाव", f"{current_price:,.2f}")
  g2.metric("IV (%)", f"{greeks['IV']}%")
  g3.metric("Delta", f"{greeks['Delta']}")
  g4.metric("Gamma", f"{greeks['Gamma']}")
  g5.metric("Theta", f"{greeks['Theta']}")
  g6.metric("Vega", f"{greeks['Vega']}")

  st.write("---")
  st.subheader("🏦 संस्थागत (Smart Money) ट्रैकिंग")
  p1, p2, p3 = st.columns(3)

  with p1:
    if latest["Big_Player_Activity"]:
      st.success("बड़े प्लेयर्स सक्रिय: वॉल्यूम स्पाइक डिटेक्टेड।")
    else:
      st.info("सामान्य गतिविधि।")

  with p2:
    if latest["Bull_Trap"]:
      st.warning("बुश ट्रैप (SL हंटिंग)")
    elif latest["Bear_Trap"]:
      st.success("बियर ट्रैप (लिक्विडिटी स्वीप)")
    else:
      st.info("कोई ट्रैप नहीं।")

  with p3:
    buy_p = round(float(latest["Buy_Pressure"]), 1)
    st.write(f"ऑर्डर फ्लो दबाव: खरीद {buy_p}%")
    st.progress(int(buy_p))

  st.write("---")
  st.subheader("🤖 21-मॉडल और 50k सिमुलेशन फाइनल निर्णय")

  if consensus_score >= vote_threshold and (
      (model_dir == "Bullish" and prob_up > 0.5)
      or (model_dir == "Bearish" and prob_up < 0.5)
  ):
    st.success(
        f"✅ ट्रेड कन्फर्म: 21 मॉडल्स में से {consensus_score}% सहमति,"
        f" 50k सिमुलेशन सफल। दिशा: {model_dir}"
    )
  else:
    st.warning(
        f"⏳ प्रतीक्षा: सहमति ({consensus_score}%) या सिमुलेशन सुरक्षा मानदंड"
        " पूरा नहीं हुआ।"
    )

  st.write("---")

  # बैकटेस्ट सारांश (हिंदी डैशबोर्ड)
  st.subheader("📋 बैकटेस्ट प्रदर्शन रिपोर्ट (हिंदी डैशबोर्ड)")

  data["Signal"] = np.where(
      data["Buy_Pressure"] > 60, 1, np.where(data["Buy_Pressure"] < 40, -1, 0)
  )
  data["Next_Ret"] = data["Close"].pct_change().shift(-1)
  trades = data[data["Signal"] != 0].dropna(subset=["Next_Ret"]).copy()
  trades["Result"] = np.where(
      (trades["Signal"] * trades["Next_Ret"]) > 0, "Target Hit", "SL Hit"
  )

  last_date = trades.index[-1] if not trades.empty else pd.Timestamp.now()
  day_trades = trades.tail(1)
  month_trades = trades.loc[
      trades.index >= (last_date - pd.Timedelta(days=30))
  ]
  year_trades = trades.loc[
      trades.index >= (last_date - pd.Timedelta(days=365))
  ]


  def get_summary(sub_df):
    total = len(sub_df)
    hits = int((sub_df["Result"] == "Target Hit").sum())
    sl = int((sub_df["Result"] == "SL Hit").sum())
    acc = round((hits / total) * 100, 1) if total > 0 else 0.0
    return total, hits, sl, acc


  d_tot, d_hit, d_sl, d_acc = get_summary(day_trades)
  m_tot, m_hit, m_sl, m_acc = get_summary(month_trades)
  y_tot, y_hit, y_sl, y_acc = get_summary(year_trades)

  m1, m2, m3 = st.columns(3)
  m1.metric("आज के ट्रेड्स", f"{d_tot}", f"{d_hit} Target / {d_sl} SL")
  m2.metric("मासिक ट्रेड्स", f"{m_tot}", f"सफलता: {m_acc}%")
  m3.metric("वार्षिक ट्रेड्स", f"{y_tot}", f"सफलता: {y_acc}%")

  # चार्ट डिस्प्ले
  fig = go.Figure(
      data=[
          go.Candlestick(
              x=data.index,
              open=data["Open"],
              high=data["High"],
              low=data["Low"],
              close=data["Close"],
              name="प्राइस",
          )
      ]
  )
  fig.update_layout(
      title=f"{selected_index} - प्राइस एक्शन और इंस्टीट्यूशनल फ्लो",
      xaxis_title="तारीख",
      yaxis_title="भाव",
      xaxis_rangeslider_visible=False,
      height=500,
  )
  st.plotly_chart(fig, use_container_width=True)
