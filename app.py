import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

# मोबाइल-फ्रेंडली पेज सेटअप
st.set_page_config(page_title="CRT + TBS + SMC Backtester", layout="wide")

st.title("📊 CRT + TBS + SMC मल्टी-टाइमफ्रेम बैकटेस्ट")
st.caption("Candle Range Theory • Turtle Body Soup • Order Block • MSS/CHoCH • Partial & Breakeven")

# --- साइडबार सेटिंग्स ---
st.sidebar.header("⚙️ बैकटेस्ट सेटिंग्स")
market_type = st.sidebar.selectbox("मार्केट चुनें", ["Forex / Gold / Crypto", "Indian Stocks (NSE)"])

if market_type == "Forex / Gold / Crypto":
    symbol = st.sidebar.text_input("टिकर सिंबल (जैसे EURUSD=X, GC=F, BTC-USD, GBPUSD=X)", value="EURUSD=X")
else:
    raw_sym = st.sidebar.text_input("NSE स्टॉक सिंबल (जैसे RELIANCE, TCS, HDFCBANK)", value="RELIANCE")
    symbol = raw_sym if raw_sym.endswith(".NS") else f"{raw_sym}.NS"

htf_choice = st.sidebar.selectbox("Higher Timeframe (CRT Range)", ["1h", "4h"], index=0)
ltf_choice = st.sidebar.selectbox("Lower Timeframe (TBS + SMC Entry)", ["5m", "15m"], index=1)
period_days = st.sidebar.selectbox("बैकटेस्ट अवधि", ["15d", "30d", "59d"], index=2)

initial_capital = st.sidebar.number_input("कुल कैपिटल (₹ / $)", min_value=1000, value=100000, step=5000)
risk_per_trade_pct = st.sidebar.slider("प्रति ट्रेड रिस्क (%)", 0.5, 5.0, 1.0, 0.5)

st.sidebar.subheader("🧩 रणनीति फ़िल्टर")
use_c_crt = st.sidebar.checkbox("C_CRT (Continuation CRT) शामिल करें", value=True)
use_double_purge = st.sidebar.checkbox("Double Purge CRT शामिल करें", value=True)
require_smc_mss = st.sidebar.checkbox("LTF पर MSS/CHoCH + OB कन्फर्मेशन अनिवार्य", value=True)


# --- डेटा डाउनलोड और क्लीनिंग (MultiIndex Fix के साथ) ---
@st.cache_data(ttl=300)
def fetch_data(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


def resample_4h(df_1h):
    agg = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}
    return df_1h.resample('4h').agg(agg).dropna()


# --- HTF CRT + Key Level पहचानना ---
def detect_htf_crt(df_htf, allow_c_crt=True, allow_double_purge=True):
    df = df_htf.copy()
    # पिछले 5 कैंडल्स का स्विंग हाई/लो = Key Level (OHP / OLP)
    df['Key_High'] = df['High'].shift(2).rolling(5).max()
    df['Key_Low'] = df['Low'].shift(2).rolling(5).min()

    # CRT Range (पिछली मुख्य कैंडल)
    df['CRTH'] = df['High'].shift(1)
    df['CRTL'] = df['Low'].shift(1)
    df['CRT_50'] = (df['CRTH'] + df['CRTL']) / 2.0

    signals = []
    for i in range(6, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        prev2 = df.iloc[i - 2]

        crth = row['CRTH']
        crtl = row['CRTL']
        crt_50 = row['CRT_50']
        k_high = row['Key_High']
        k_low = row['Key_Low']

        bias = None
        crt_type = ""

        # 1. Double Purge CRT (दोनों तरफ लिक्विडिटी स्वीप)
        if allow_double_purge and (row['High'] > crth) and (row['Low'] < crtl):
            if row['Close'] < crt_50:
                bias = "BEARISH"
                crt_type = "Double Purge CRT (Bearish)"
            elif row['Close'] > crt_50:
                bias = "BULLISH"
                crt_type = "Double Purge CRT (Bullish)"

        # 2. Classic / Two-Candle CRT Bearish Manipulation (CRTH + Key Level Sweep & Wick Rejection)
        if bias is None and (row['High'] > crth) and (row['Close'] < crth):
            if pd.notna(k_high) and row['High'] >= k_high * 0.9995:
                bias = "BEARISH"
                crt_type = "Classic/2-Candle CRT + KeyLevel Sweep"
            else:
                bias = "BEARISH"
                crt_type = "Classic CRT Bearish"

        # 3. Classic / Two-Candle CRT Bullish Manipulation (CRTL + Key Level Sweep & Wick Rejection)
        if bias is None and (row['Low'] < crtl) and (row['Close'] > crtl):
            if pd.notna(k_low) and row['Low'] <= k_low * 1.0005:
                bias = "BULLISH"
                crt_type = "Classic/2-Candle CRT + KeyLevel Sweep"
            else:
                bias = "BULLISH"
                crt_type = "Classic CRT Bullish"

        # 4. C_CRT (Continuation CRT)
        if bias is None and allow_c_crt:
            # डाउनट्रेंड में पिछली कैंडल का हाई स्वीप करके नीचे क्लोज
            if (prev['Close'] < prev['Open']) and (prev2['Close'] < prev2['Open']):
                if (row['High'] > crth) and (row['Close'] < prev['Close']):
                    bias = "BEARISH"
                    crt_type = "C_CRT (Continuation Bearish)"
            # अपट्रेंड में पिछली कैंडल का लो स्वीप करके ऊपर क्लोज
            elif (prev['Close'] > prev['Open']) and (prev2['Close'] > prev2['Open']):
                if (row['Low'] < crtl) and (row['Close'] > prev['Close']):
                    bias = "BULLISH"
                    crt_type = "C_CRT (Continuation Bullish)"

        signals.append({
            'HTF_Time': df.index[i],
            'Bias': bias,
            'CRT_Type': crt_type,
            'CRTH': crth,
            'CRTL': crtl,
            'CRT_50': crt_50
        })

    return pd.DataFrame(signals).set_index('HTF_Time')


# --- LTF TBS + SMC (MSS/CHoCH + Order Block + FVG) बैकटेस्ट इंजन ---
def run_backtest(df_ltf, htf_signals, capital, risk_pct, htf_interval, strict_smc=True):
    trades = []
    current_cap = capital
    htf_delta = pd.Timedelta(hours=1 if htf_interval == "1h" else 4)

    # LTF पर स्विंग हाई/लो और FVG कैलकुलेशन
    df_ltf = df_ltf.copy()
    df_ltf['LTF_Swing_High'] = df_ltf['High'].shift(1).rolling(6).max()
    df_ltf['LTF_Swing_Low'] = df_ltf['Low'].shift(1).rolling(6).min()
    df_ltf['Bull_FVG'] = df_ltf['Low'] > df_ltf['High'].shift(2)
    df_ltf['Bear_FVG'] = df_ltf['High'] < df_ltf['Low'].shift(2)

    valid_htf = htf_signals[htf_signals['Bias'].notna()]

    for htf_time, h_row in valid_htf.iterrows():
        # अगले HTF कैंडल विंडो में LTF एंट्री ढूंढें
        window_start = htf_time + htf_delta
        window_end = window_start + htf_delta
        ltf_slice = df_ltf[(df_ltf.index >= window_start) & (df_ltf.index < window_end)]

        if len(ltf_slice) < 5:
            continue

        bias = h_row['Bias']
        crth = h_row['CRTH']
        crtl = h_row['CRTL']
        crt_50 = h_row['CRT_50']

        entry_taken = False
        tbs_swept = False
        sweep_extreme = None

        for j in range(2, len(ltf_slice)):
            c = ltf_slice.iloc[j]
            c_prev = ltf_slice.iloc[j - 1]
            c_time = ltf_slice.index[j]

            # --- BEARISH SETUP (SELL) ---
            if bias == "BEARISH":
                # स्टेप 1: LTF पर TBS Sweep (Turtle Body Soup - लोकल हाई या CRTH का स्वीप)
                if c['High'] > c['LTF_Swing_High']:
                    tbs_swept = True
                    sweep_extreme = max(c['High'], sweep_extreme) if sweep_extreme else c['High']

                # स्टेप 2: Model #1 (Order Block Candle Close) + MSS/CHoCH कन्फर्मेशन
                if tbs_swept:
                    mss_confirmed = c['Close'] < c['LTF_Swing_Low']
                    ob_close_confirmed = (c['Close'] < c['Open']) and (c['Close'] < c_prev['Low'])

                    if (strict_smc and mss_confirmed and ob_close_confirmed) or (not strict_smc and ob_close_confirmed):
                        entry_price = c['Close']
                        sl_price = (sweep_extreme if sweep_extreme else c['High']) * 1.0005
                        tp1_price = crt_50  # 50% CRT Level
                        tp2_price = crtl    # CRTL (Unused Liquidity)

                        if sl_price <= entry_price or tp1_price >= entry_price:
                            continue

                        entry_taken = True
                        entry_idx = j
                        break

            # --- BULLISH SETUP (BUY) ---
            elif bias == "BULLISH":
                # स्टेप 1: LTF पर TBS Sweep (लोकल लो या CRTL का स्वीप)
                if c['Low'] < c['LTF_Swing_Low']:
                    tbs_swept = True
                    sweep_extreme = min(c['Low'], sweep_extreme) if sweep_extreme else c['Low']

                # स्टेप 2: Model #1 (Order Block Candle Close) + MSS/CHoCH कन्फर्मेशन
                if tbs_swept:
                    mss_confirmed = c['Close'] > c['LTF_Swing_High']
                    ob_close_confirmed = (c['Close'] > c['Open']) and (c['Close'] > c_prev['High'])

                    if (strict_smc and mss_confirmed and ob_close_confirmed) or (not strict_smc and ob_close_confirmed):
                        entry_price = c['Close']
                        sl_price = (sweep_extreme if sweep_extreme else c['Low']) * 0.9995
                        tp1_price = crt_50  # 50% CRT Level
                        tp2_price = crth    # CRTH (Unused Liquidity)

                        if sl_price >= entry_price or tp1_price <= entry_price:
                            continue

                        entry_taken = True
                        entry_idx = j
                        break

        if not entry_taken:
            continue

        # --- ट्रेड मैनेजमेंट: TP-1 (50% Partial + Breakeven) और TP-2 ---
        risk_amount = current_cap * (risk_pct / 100.0)
        sl_dist = abs(entry_price - sl_price)
        qty = risk_amount / sl_dist

        tp1_hit = False
        active_sl = sl_price
        realized_pnl = 0.0
        outcome = "OPEN"
        sl_reason_hindi = "कोई SL नहीं लगा"
        exit_time = None

        future_bars = df_ltf[df_ltf.index > ltf_slice.index[entry_idx]].iloc[:60]

        for f_time, f_bar in future_bars.iterrows():
            if bias == "BEARISH":
                # पहले SL चेक करें
                if f_bar['High'] >= active_sl:
                    if not tp1_hit:
                        realized_pnl = -risk_amount
                        outcome = "SL HIT"
                        if f_bar['High'] > sweep_extreme:
                            sl_reason_hindi = "❌ लिक्विडिटी का दूसरा स्वीप (Double Sweep) हुआ और प्राइस OB से ऊपर निकल गया।"
                        else:
                            sl_reason_hindi = "❌ अचानक रिवर्सल (Sudden Reversal): HTF बेयरिश बायस फेल हुआ और LTF पर बुलिश MSS बन गया।"
                    else:
                        outcome = "TP-1 + BREAKEVEN"
                        sl_reason_hindi = "✅ TP-1 (50%) हिट होने के बाद स्टॉप-लॉस Breakeven पर सुरक्षित क्लोज हुआ।"
                    exit_time = f_time
                    break

                # TP-1 (50% CRT) चेक करें -> 50% पार्शियल प्रॉफिट + Breakeven
                if not tp1_hit and f_bar['Low'] <= tp1_price:
                    tp1_hit = True
                    tp1_rr = abs(entry_price - tp1_price) / sl_dist
                    realized_pnl += (risk_amount * 0.5) * tp1_rr
                    active_sl = entry_price  # Breakeven पर शिफ्ट

                # TP-2 (CRTL) चेक करें
                if tp1_hit and f_bar['Low'] <= tp2_price:
                    tp2_rr = abs(entry_price - tp2_price) / sl_dist
                    realized_pnl += (risk_amount * 0.5) * tp2_rr
                    outcome = "FULL TARGET (TP-1 + TP-2)"
                    exit_time = f_time
                    break

            elif bias == "BULLISH":
                if f_bar['Low'] <= active_sl:
                    if not tp1_hit:
                        realized_pnl = -risk_amount
                        outcome = "SL HIT"
                        if f_bar['Low'] < sweep_extreme:
                            sl_reason_hindi = "❌ लिक्विडिटी का दूसरा स्वीप (Double Sweep) हुआ और प्राइस OB से नीचे गिर गया।"
                        else:
                            sl_reason_hindi = "❌ अचानक रिवर्सल (Sudden Reversal): HTF बुलिश बायस फेल हुआ और LTF पर बेयरिश MSS बन गया।"
                    else:
                        outcome = "TP-1 + BREAKEVEN"
                        sl_reason_hindi = "✅ TP-1 (50%) हिट होने के बाद स्टॉप-लॉस Breakeven पर सुरक्षित क्लोज हुआ।"
                    exit_time = f_time
                    break

                if not tp1_hit and f_bar['High'] >= tp1_price:
                    tp1_hit = True
                    tp1_rr = abs(tp1_price - entry_price) / sl_dist
                    realized_pnl += (risk_amount * 0.5) * tp1_rr
                    active_sl = entry_price  # Breakeven पर शिफ्ट

                if tp1_hit and f_bar['High'] >= tp2_price:
                    tp2_rr = abs(tp2_price - entry_price) / sl_dist
                    realized_pnl += (risk_amount * 0.5) * tp2_rr
                    outcome = "FULL TARGET (TP-1 + TP-2)"
                    exit_time = f_time
                    break

        if outcome == "OPEN" and len(future_bars) > 0:
            last_close = future_bars.iloc[-1]['Close']
            rem_weight = 0.5 if tp1_hit else 1.0
            pnl_dir = (entry_price - last_close) if bias == "BEARISH" else (last_close - entry_price)
            realized_pnl += (pnl_dir / sl_dist) * (risk_amount * rem_weight)
            outcome = "TIME EXIT"
            exit_time = future_bars.index[-1]

        current_cap += realized_pnl
        trades.append({
            "एंट्री समय": ltf_slice.index[entry_idx],
            "दिशा": "SELL (Bearish)" if bias == "BEARISH" else "BUY (Bullish)",
            "CRT मॉडल": h_row['CRT_Type'],
            "एंट्री": round(entry_price, 5),
            "SL": round(sl_price, 5),
            "TP-1 (50%)": round(tp1_price, 5),
            "TP-2 (Target)": round(tp2_price, 5),
            "परिणाम": outcome,
            "लाभ / हानि": round(realized_pnl, 2),
            "शेष कैपिटल": round(current_cap, 2),
            "SL / ट्रेड विश्लेषण (हिंदी)": sl_reason_hindi
        })

    return pd.DataFrame(trades), current_cap


# --- मुख्य बटन और डैशबोर्ड डिस्प्ले ---
if st.button("🚀 बैकटेस्ट शुरू करें", use_container_width=True):
    with st.spinner("HTF (CRT) और LTF (TBS + SMC) डेटा का विश्लेषण हो रहा है..."):
        df_ltf = fetch_data(symbol, period_days, ltf_choice)
        df_1h = fetch_data(symbol, period_days, "1h")

        if df_ltf.empty or df_1h.empty:
            st.error("डेटा नहीं मिला। कृपया सही सिंबल (जैसे EURUSD=X या RELIANCE) और अवधि चुनें।")
        else:
            df_htf = df_1h if htf_choice == "1h" else resample_4h(df_1h)
            htf_signals = detect_htf_crt(df_htf, use_c_crt, use_double_purge)
            results_df, final_cap = run_backtest(
                df_ltf, htf_signals, initial_capital, risk_per_trade_pct, htf_choice, require_smc_mss
            )

            if results_df.empty:
                st.warning("चुनी गई अवधि में सभी CRT + TBS + SMC शर्तों के साथ कोई ट्रेड नहीं मिला। 'MSS/CHoCH अनिवार्य' को अनचेक करके या 59d अवधि चुनकर देखें।")
            else:
                total_trades = len(results_df)
                wins = len(results_df[results_df["लाभ / हानि"] > 0])
                sl_hits = len(results_df[results_df["परिणाम"] == "SL HIT"])
                be_hits = len(results_df[results_df["परिणाम"] == "TP-1 + BREAKEVEN"])
                win_rate = (wins / total_trades) * 100
                net_pnl = final_cap - initial_capital

                # टॉप मेट्रिक्स
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("कुल ट्रेड्स", total_trades)
                c2.metric("विन रेट (प्रॉफिटेबल)", f"{win_rate:.1f}%", f"Wins: {wins} | BE: {be_hits}")
                c3.metric("कुल SL हिट", sl_hits)
                c4.metric("अंतिम कैपिटल", f"{final_cap:,.2f}", f"{net_pnl:+,.2f}")

                # इक्विटी कर्व
                st.subheader("📈 कैपिटल ग्रोथ (Equity Curve)")
                st.line_chart(results_df.set_index("एंट्री समय")["शेष कैपिटल"])

                # ट्रेड लॉग और हिंदी SL विश्लेषण
                st.subheader("📋 सभी ट्रेड्स और हिंदी SL कारण")
                st.dataframe(results_df, use_container_width=True)
