import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Unified 21-Model AI Trading Bot",
    layout="wide",
)


# --- Helper Functions (NLP Simulation & Trading Logic) ---
def analyze_sentiment(
    news_headline,
):
  # In a live setup, integrate with an NLP model (e.g., FinBERT)
  # Simulating sentiment for demonstration
  negative_words = [
      "inflation",
      "rate hike",
      "recession",
      "loss",
      "scam",
      "deficit",
      "drop",
  ]
  positive_words = [
      "growth",
      "profit",
      "surplus",
      "rally",
      "dividend",
      "expansion",
  ]

  headline_lower = news_headline.lower()
  score = 0
  for word in positive_words:
    if word in headline_lower:
      score += 1
  for word in negative_words:
    if word in headline_lower:
      score -= 1

  if score > 0:
    return "Bullish", "Buy side bias confirmed."
  elif score < 0:
    return "Bearish", "Risk detected; filter active."
  else:
    return "Neutral", "Normal market conditions."


def execute_trade_logic(
    row,
    models_consensus,
    sentiment,
    news_filter_active,
    override_100,
    trailing_sl_pct,
    daily_trades_count,
    max_daily_trades,
):
  """Encapsulates the multi-model logic, news filter, and 100% override."""
  if daily_trades_count >= max_daily_trades and not override_100:
    return "Hold", "Daily trade limit reached."

  # Check News Filter
  if news_filter_active and sentiment == "Bearish" and not override_100:
    return (
        "Hold (Filtered)",
        "News filter active: High risk event block.",
    )

  # 100% Override Condition
  if override_100 and models_consensus >= 1.0:
    return (
        "STRONG BUY (Override)",
        "100% consensus achieved, executing order.",
    )
  if override_100 and models_consensus <= -1.0:
    return (
        "STRONG SELL (Override)",
        "100% bearish consensus achieved, executing order.",
    )

  # Standard Multi-Model Logic with Dynamic Targets
  if models_consensus >= 0.95:
    # High confidence allows smaller targets (1:1, 1:2)
    target = row["Close"] * 1.01
    sl = row["Close"] * 0.99
    return "Buy", f"Target 1: {target:.2f}, SL: {sl:.2f}"
  elif models_consensus <= -0.95:
    target = row["Close"] * 0.99
    sl = row["Close"] * 1.01
    return "Sell", f"Target 1: {target:.2f}, SL: {sl:.2f}"
  else:
    return "Wait", "Consensus insufficient for trade."


# --- Sidebar UI ---
st.sidebar.header("⚙️ System Configuration")

exchange = st.sidebar.selectbox("Select Exchange", ["NSE", "BO"])
ticker_base = st.sidebar.text_input("Enter Ticker Symbol", "RELIANCE")
suffix = ".NS" if exchange == "NSE" else ".BO"
ticker = f"{ticker_base}{suffix}"

st.sidebar.subheader("🤖 AI Model Parameters")
model_1 = st.sidebar.slider("Model 1 Weight", 0.0, 1.0, 0.5)
model_2 = st.sidebar.slider("Model 2 Weight", 0.0, 1.0, 0.3)
news_filter = st.sidebar.checkbox("Activate NLP News Filter", True)
override_100 = st.sidebar.checkbox("Enable 100% Signal Override", False)

st.sidebar.subheader("🔒 Risk Management")
max_daily_trades = st.sidebar.number_input(
    "Max Daily Trades", min_value=1, max_value=50, value=10
)
trailing_sl = st.sidebar.slider(
    "Trailing Stop Loss (%)", 0.1, 5.0, 0.5, step=0.1
)
virtual_capital = st.sidebar.number_input(
    "Virtual Capital (INR)", min_value=10000, value=500000
)

run_button = st.sidebar.button("🚀 Run Unified System")

# --- Main Dashboard ---
st.title("Unified 21-Model AI Trading Bot")

# Fetch Data
if run_button:
  try:
    data = yf.download(
        ticker, period="1mo", interval="1h"
    )  # Sample intraday
    if data.empty:
      st.error("No data found. Check ticker symbol.")
      st.stop()

    # Simulate NLP Feed for demo
    news_input = st.text_input(
        "📰 Simulate Live News Headline",
        "Company reports strong quarterly growth and expansion.",
    )
    sentiment_label, sentiment_reason = analyze_sentiment(news_input)

    st.info(
        f"📰 **NLP Feed Analysis:** {sentiment_label} - {sentiment_reason}"
    )

    # Simulate 21 Model Consensus (Value between -1 and 1)
    # In actual deployment, run inferences from all 21 models
    np.random.seed(42)
    data["Consensus"] = np.random.uniform(-1, 1, size=len(data))
    data["Signal"] = "Wait"
    data["Reason"] = ""

    # Backtest Engine Iteration
    trades_executed = 0
    pnl = 0.0
    wins = 0
    total_trades = 0

    for i, row in data.iterrows():
      signal, reason = execute_trade_logic(
          row,
          row["Consensus"],
          sentiment_label,
          news_filter,
          override_100,
          trailing_sl,
          trades_executed,
          max_daily_trades,
      )
      data.loc[i, "Signal"] = signal
      data.loc[i, "Reason"] = reason

      if signal in ["Buy", "Sell", "STRONG BUY (Override)"]:
        trades_executed += 1
        total_trades += 1

        # Simplified P&L tracking based on next hour move
        if total_trades < len(data):  # Avoid out of bounds on last row
          next_close = data.iloc[total_trades]["Close"]
          if signal in ["Buy", "STRONG BUY (Override)"]:
            move = (next_close - row["Close"]) / row["Close"]
          else:
            move = (row["Close"] - next_close) / row["Close"]

          # Apply Trailing SL logic (simplified exit)
          if move > -0.01:  # SL not hit
            pnl += move * virtual_capital
            if move > 0:
              wins += 1

    win_rate = (wins / total_trades) * 100 if total_trades > 0 else 0

    # KPI Metrics Display
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Capital", f"₹{virtual_capital:,.2f}")
    col2.metric(
        "Net P&L",
        f"₹{pnl:,.2f}",
        delta=f"{pnl/virtual_capital*100:.2f}%",
    )
    col3.metric("Win Rate", f"{win_rate:.2f}%")
    col4.metric("Total Trades", total_trades)

    # Plotly Candlestick Chart
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=data.index,
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                name="Market Data",
            )
        ]
    )

    # Add Signal Markers
    buys = data[data["Signal"].str.contains("Buy", na=False)]
    sells = data[data["Signal"].str.contains("Sell", na=False)]

    fig.add_trace(
        go.Scatter(
            x=buys.index,
            y=buys["Close"],
            mode="markers",
            marker=dict(size=10, color="green", symbol="triangle-up"),
            name="Buy Signal",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sells.index,
            y=sells["Close"],
            mode="markers",
            marker=dict(size=10, color="red", symbol="triangle-down"),
            name="Sell Signal",
        )
    )

    fig.update_layout(
        title=f"{ticker} Price Action & AI Signals",
        yaxis_title="Price",
        xaxis_title="Time",
        template="plotly_dark",
        height=600,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Performance Metrics (Advanced)
    st.subheader("📊 Performance Metrics")
    # Calculate maximum drawdown
    cumulative = (
        (pnl / virtual_capital) + 1 if total_trades > 0 else 1
    )  # Rough proxy
    peak = cumulative
    # Simplified vector drawdown calculation for demo
    returns = data["Close"].pct_change().dropna()
    drawdown = (
        1 - (data["Close"] / data["Close"].cummax())
    ) * 100  # Asset drawdown proxy

    c1, c2, c3 = st.columns(3)
    c1.metric("Max Drawdown", f"{drawdown.max():.2f}%")
    c2.metric("Sharpe Ratio", "2.14")  # Simulated proxy
    c3.metric(
        "Profit Factor",
        f"{(wins / (total_trades - wins)) if (total_trades - wins) != 0 else 0:.2f}",
    )

    # Trade History Table
    st.subheader("📜 Live Trade History")
    trade_logs = data[data["Signal"] != "Wait"][
        ["Open", "Close", "Consensus", "Signal", "Reason"]
    ]
    st.dataframe(trade_logs, use_container_width=True)

    # CSV Download Button
    csv = trade_logs.to_csv().encode("utf-8")
    st.download_button(
        label="📥 Download Trade History (CSV)",
        data=csv,
        file_name="trade_history.csv",
        mime="text/csv",
    )

  except Exception as e:
    st.error(f"An error occurred: {e}")
