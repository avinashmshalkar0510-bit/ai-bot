import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
import time

# Set page configuration
st.set_page_config(page_title="Multi-Asset AI Trading Bot", layout="wide")

# Sidebar for Configuration
st.sidebar.header("Bot Configuration")
tickers = st.sidebar.multiselect(
    "Select Indices/Assets",
    options=["^NSEI", "^BANKNIFTY", "^BSESN", "EURUSD=X", "GC=X"],
    default=["^NSEI", "^BANKNIFTY"]
)
timeframe = st.sidebar.selectbox("Timeframe", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"])

# Placeholder function for AI Consensus (Simulated for demonstration)
def get_ai_consensus(data_slice):
    # Simulate multi-model consensus logic
    # In a real scenario, this would aggregate signals from multiple AI models
    np.random.seed(int(time.time()))
    return np.random.choice(["STRONG_BULLISH", "STRONG_BEARISH", "NEUTRAL"], p=[0.45, 0.45, 0.10])

# Vectorized Monte Carlo Simulation
def run_monte_carlo(prices, iterations=50000, horizon=10):
    returns = prices.pct_change().dropna()
    if len(returns) == 0:
        return np.zeros(iterations)
    
    mean_return = returns.mean()
    volatility = returns.std()
    
    # Fast vectorized simulation
    last_price = prices.iloc[-1]
    daily_returns = np.random.normal(mean_return, volatility, (horizon, iterations))
    price_paths = last_price * np.cumprod(1 + daily_returns, axis=0)
    
    return price_paths[-1]

# Main Dashboard
st.title("Multi-Asset AI Trading Bot Dashboard")
st.write(f"Backtesting with timeframe: **{timeframe}**")

if not tickers:
    st.warning("Please select at least one asset to proceed.")
else:
    # Fetch Data
    data = yf.download(tickers, period=timeframe, interval="1d")
    
    if data.empty:
        st.error("No data found for the selected tickers and timeframe.")
    else:
        # Multi-index adjustment if a single ticker is returned vs multiple
        if '^NSEI' in data.columns or len(tickers) == 1:
            # Reconstruct multi-index if necessary
            pass

        for ticker in tickers:
            st.subheader(f"Analysis for: {ticker}")
            
            # Extract closing price
            if isinstance(data['Close'], pd.DataFrame):
                df = data['Close'][[ticker]].dropna()
            else:
                df = data['Close'].dropna()
                
            if df.empty:
                continue

            prices = df[ticker]
            
            # AI Consensus Check
            consensus = get_ai_consensus(prices)
            st.write(f"Current AI Consensus: **{consensus}**")
            
            if consensus in ["STRONG_BULLISH", "STRONG_BEARISH"]:
                # Run Monte Carlo
                simulated_prices = run_monte_carlo(prices)
                
                # Validation logic (e.g., probability of profit > 60%)
                if consensus == "STRONG_BULLISH":
                    prob_success = np.mean(simulated_prices > prices.iloc[-1])
                else:
                    prob_success = np.mean(simulated_prices < prices.iloc[-1])
                
                st.write(f"Monte Carlo Probability of Success: **{prob_success:.2%}**")
                
                # Decision
                if prob_success >= 0.60:
                    st.success(f"Trade Approved based on 100% consensus and Monte Carlo validation ({prob_success:.2%}).")
                else:
                    st.warning("Trade Rejected: High consensus, but Monte Carlo validation failed probability threshold.")
            else:
                st.info("Trade Halted: AI models did not reach a strong consensus.")

            # Candlestick Chart
            if isinstance(data['Open'], pd.DataFrame):
                open_price = data['Open'][ticker]
                high_price = data['High'][ticker]
                low_price = data['Low'][ticker]
                close_price = data['Close'][ticker]
            else:
                open_price = data['Open']
                high_price = data['High']
                low_price = data['Low']
                close_price = data['Close']

            fig = go.Figure(data=[go.Candlestick(
                x=prices.index,
                open=open_price,
                high=high_price,
                low=low_price,
                close=close_price,
                name="Market Data"
            )])
            fig.update_layout(title=f"{ticker} Price Action", xaxis_title="Date", yaxis_title="Price")
            st.plotly_chart(fig, use_container_width=True)

