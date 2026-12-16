import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

# मोबाइल-फ्रेंडली लेआउट
st.set_page_config(page_title="TBS + Volume Profile + Footprint Backtester", layout="wide")

st.title("📊 TBS + Volume Profile + Footprint & Level 2 बैकटेस्ट")
st.caption("Turtle Body Soup (All Models) • Volume Profile (POC/VAH/VAL) • Footprint Delta • Level 2 Liquidity Walls")

# --- पहले से सेट मार्केट लिस्ट (ताकि मैन्युअली टाइप न करना पड़े) ---
MARKET_SYMBOLS = {
    "🥇 Gold (XAU/USD Futures)": "GC=F",
    "🥈 Silver (XAG/USD Futures)": "SI=F",
    "🛢️ Crude Oil (WTI)": "CL=F",
    "₿ Bitcoin (BTC/USD)": "BTC-USD",
    "Ξ Ethereum (ETH/USD)": "ETH-USD",
    "◎ Solana (SOL/USD)": "SOL-USD",
    "✕ Ripple (XRP/USD)": "XRP-USD",
    "🔶 Binance Coin (BNB/USD)": "BNB-USD",
    "💱 EUR/USD (Forex)": "EURUSD=X",
    "💱 GBP/USD (Forex)": "GBPUSD=X",
    "💱 USD/JPY (Forex)": "USDJPY=X",
    "💱 GBP/AUD (Forex)": "GBPAUD=X",
    "💱 AUD/USD (Forex)": "AUDUSD=X",
    "💱 USD/CAD (Forex)": "USDCAD=X",
    "💱 EUR/JPY (Forex)": "EURJPY=X",
    "📈 NASDAQ 100": "NQ=F",
    "📈 S&P 500": "ES=F"
}

# --- साइडबार कंट्रोल ---
st.sidebar.header("⚙️ मार्केट और टाइमफ्रेम")
selected_label = st.sidebar.selectbox("मार्केट चुनें (Crypto / Forex / Gold / Silver)", list(MARKET_SYMBOLS.keys()), index=0)
symbol = MARKET_SYMBOLS[selected_label]

htf_choice = st.sidebar.selectbox("Higher Timeframe (TBS Range)", ["1h", "4h"], index=0)
ltf_choice = st.sidebar.selectbox("Lower Timeframe (Entry & Footprint)", ["5m", "15m"], index=1)
period_days = st.sidebar.selectbox("बैकटेस्ट अवधि", ["15d", "30d", "59d"], index=2)

initial_capital = st.sidebar.number_input("कुल कैपिटल ($)", min_value=100, value=10000, step=500)
risk_per_trade_pct = st.sidebar.slider("प्रति ट्रेड रिस्क (%)", 0.5, 5.0, 1.0, 0.5)

st.sidebar.subheader("📦 TBS & ऑर्डर-फ्लो फ़िल्टर")
use_classic_tbs = st.sidebar.checkbox("Classic & 2-Candle TBS शामिल करें", value=True)
use_double_purge = st.sidebar.checkbox("Double Purge TBS शामिल करें", value=True)
use_c_tbs = st.sidebar.checkbox("Continuation TBS (C_TBS) शामिल करें", value=True)
use_vp_filter = st.sidebar.checkbox("Volume Profile (VAH/VAL/POC) फ़िल्टर", value=True)
use_footprint_l2 = st.sidebar.checkbox("Footprint Delta + Level 2 वॉल कन्फर्मेशन", value=True)


# --- डेटा डाउनलोड ---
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
    # Forex में कई बार Volume 0 होता है, इसलिए टिक-रेंज प्रॉक्सी जोड़ें
    if (df['Volume'] == 0).all():
        df['Volume'] = ((df['High'] - df['Low']) * 100000).replace(0, 100)
    else:
        df['Volume'] = df['Volume'].replace(0, df['Volume'].median() if df['Volume'].median() > 0 else 100)
    return df


def resample_4h(df_1h):
    agg = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}
    return df_1h.resample('4h').agg(agg).dropna()


# --- Volume Profile (POC, VAH, VAL) कैलकुलेशन ---
def calculate_volume_profile(df_slice, bins=24):
    if len(df_slice) < 3:
        mid = df_slice['Close'].iloc[-1]
        return mid, df_slice['High'].max(), df_slice['Low'].min()

    low_min = df_slice['Low'].min()
    high_max = df_slice['High'].max()
    if high_max == low_min:
        return high_max, high_max, low_min

    price_bins = np.linspace(low_min, high_max, bins + 1)
    vol_profile = np.zeros(bins)

    typical_prices = (df_slice['High'] + df_slice['Low'] + df_slice['Close']) / 3.0
    vols = df_slice['Volume'].values

    bin_indices = np.digitize(typical_prices, price_bins) - 1
    bin_indices = np.clip(bin_indices, 0, bins - 1)

    for idx, v in zip(bin_indices, vols):
        vol_profile[idx] += v

    poc_idx = np.argmax(vol_profile)
    poc_price = (price_bins[poc_idx] + price_bins[poc_idx + 1]) / 2.0

    # 70% Value Area (VAH & VAL)
    total_vol = np.sum(vol_profile)
    target_vol = total_vol * 0.70
    cum_vol = vol_profile[poc_idx]
    low_i, high_i = poc_idx, poc_idx

    while cum_vol < target_vol and (low_i > 0 or high_i < bins - 1):
        vol_down = vol_profile[low_i - 1] if low_i > 0 else -1
        vol_up = vol_profile[high_i + 1] if high_i < bins - 1 else -1
        if vol_up >= vol_down and high_i < bins - 1:
            high_i += 1
            cum_vol += vol_profile[high_i]
        elif low_i > 0:
            low_i -= 1
            cum_vol += vol_profile[low_i]
        else:
            break

    val_price = price_bins[low_i]
    vah_price = price_bins[high_i + 1]
    return poc_price, vah_price, val_price


# --- Footprint Delta & Level 2 Liquidity Wall फीचर्स ---
def add_footprint_and_level2(df):
    d = df.copy()
    candle_range = (d['High'] - d['Low']).replace(0, 1e-9)

    # Footprint Buying vs Selling Volume (कैंडल के अंदर क्लोजिंग पोज़िशन और विक्स के आधार पर)
    buy_ratio = (d['Close'] - d['Low']) / candle_range
    sell_ratio = (d['High'] - d['Close']) / candle_range

    d['FP_Buy_Vol'] = d['Volume'] * buy_ratio
    d['FP_Sell_Vol'] = d['Volume'] * sell_ratio
    d['FP_Delta'] = d['FP_Buy_Vol'] - d['FP_Sell_Vol']
    d['FP_Delta_Pct'] = (d['FP_Delta'] / d['Volume']) * 100.0

    # Footprint Absorption (हाई वॉल्यूम लेकिन छोटी बॉडी = ऑर्डर एब्ज़ॉर्प्शन)
    body_size = abs(d['Close'] - d['Open'])
    vol_ma = d['Volume'].rolling(10).mean()
    d['FP_Absorption'] = (d['Volume'] > vol_ma * 1.2) & (body_size < candle_range * 0.45)

    # Level 2 Order Flow Proxy: भारी वॉल्यूम वाले रिजेक्शन ज़ोन = Buy/Sell Liquidity Walls
    d['L2_Sell_Wall'] = np.where((d['High'] - np.maximum(d['Open'], d['Close'])) > candle_range * 0.45, d['High'], np.nan)
    d['L2_Sell_Wall'] = d['L2_Sell_Wall'].ffill()

    d['L2_Buy_Wall'] = np.where((np.minimum(d['Open'], d['Close']) - d['Low']) > candle_range * 0.45, d['Low'], np.nan)
    d['L2_Buy_Wall'] = d['L2_Buy_Wall'].ffill()

    # Level 2 Book Imbalance Ratio (-1 से +1)
    d['L2_Book_Imbalance'] = (d['FP_Buy_Vol'].rolling(3).sum() - d['FP_Sell_Vol'].rolling(3).sum()) / (
        d['Volume'].rolling(3).sum().replace(0, 1)
    )
    return d


# --- HTF TBS (Turtle Body Soup) डिटेक्शन ---
def detect_htf_tbs(df_htf, allow_classic=True, allow_double_purge=True, allow_c_tbs=True):
    df = df_htf.copy()
    df['TBS_High'] = df['High'].shift(1)
    df['TBS_Low'] = df['Low'].shift(1)
    df['TBS_50'] = (df['TBS_High'] + df['TBS_Low']) / 2.0

    signals = []
    for i in range(4, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        prev2 = df.iloc[i - 2]

        t_high = row['TBS_High']
        t_low = row['TBS_Low']
        t_50 = row['TBS_50']

        bias = None
        tbs_model = ""

        # 1. Double Purge TBS (दोनों तरफ लिक्विडिटी स्वीप)
        if allow_double_purge and (row['High'] > t_high) and (row['Low'] < t_low):
            if row['Close'] < t_50:
                bias = "BEARISH"
                tbs_model = "Double Purge TBS (Bearish)"
            elif row['Close'] > t_50:
                bias = "BULLISH"
                tbs_model = "Double Purge TBS (Bullish)"

        # 2. Classic / 2-Candle TBS Bearish (TBS_High स्वीप करके नीचे क्लोज)
        if bias is None and allow_classic and (row['High'] > t_high) and (row['Close'] < t_high):
            bias = "BEARISH"
            tbs_model = "Classic / 2-Candle TBS (Bearish)"

        # 3. Classic / 2-Candle TBS Bullish (TBS_Low स्वीप करके ऊपर क्लोज)
        if bias is None and allow_classic and (row['Low'] < t_low) and (row['Close'] > t_low):
            bias = "BULLISH"
            tbs_model = "Classic / 2-Candle TBS (Bullish)"

        # 4. Continuation TBS (C_TBS)
        if bias is None and allow_c_tbs:
            if (prev['Close'] < prev['Open']) and (prev2['Close'] < prev2['Open']):
                if (row['High'] > t_high) and (row['Close'] < prev['Close']):
                    bias = "BEARISH"
                    tbs_model = "Continuation TBS (Bearish)"
            elif (prev['Close'] > prev['Open']) and (prev2['Close'] > prev2['Open']):
                if (row['Low'] < t_low) and (row['Close'] > prev['Close']):
                    bias = "BULLISH"
                    tbs_model = "Continuation TBS (Bullish)"

        signals.append({
            'HTF_Time': df.index[i],
            'Bias': bias,
            'TBS_Model': tbs_model,
            'TBS_High': t_high,
            'TBS_Low': t_low,
            'TBS_50': t_50
        })

    return pd.DataFrame(signals).set_index('HTF_Time')


# --- मुख्य बैकटेस्ट इंजन (TBS + Volume Profile + Footprint + Level 2) ---
def run_tbs_orderflow_backtest(df_ltf, htf_signals, capital, risk_pct, htf_interval, vp_filter=True, fp_l2_filter=True):
    trades = []
    current_cap = capital
    htf_delta = pd.Timedelta(hours=1 if htf_interval == "1h" else 4)

    df_ltf = add_footprint_and_level2(df_ltf)
    df_ltf['LTF_Swing_High'] = df_ltf['High'].shift(1).rolling(6).max()
    df_ltf['LTF_Swing_Low'] = df_ltf['Low'].shift(1).rolling(6).min()

    valid_htf = htf_signals[htf_signals['Bias'].notna()]

    for htf_time, h_row in valid_htf.iterrows():
        window_start = htf_time + htf_delta
        window_end = window_start + htf_delta
        ltf_slice = df_ltf[(df_ltf.index >= window_start) & (df_ltf.index < window_end)]

        if len(ltf_slice) < 5:
            continue

        # पिछले 30 LTF कैंडल्स का Volume Profile (POC, VAH, VAL)
        lookback_slice = df_ltf[df_ltf.index < window_start].iloc[-30:]
        poc, vah, val = calculate_volume_profile(lookback_slice)

        bias = h_row['Bias']
        t_high = h_row['TBS_High']
        t_low = h_row['TBS_Low']
        t_50 = h_row['TBS_50']

        entry_taken = False
        tbs_swept = False
        sweep_extreme = None

        for j in range(2, len(ltf_slice)):
            c = ltf_slice.iloc[j]
            c_prev = ltf_slice.iloc[j - 1]

            # --- BEARISH TBS + ORDER FLOW ---
            if bias == "BEARISH":
                if c['High'] > c['LTF_Swing_High']:
                    tbs_swept = True
                    sweep_extreme = max(c['High'], sweep_extreme) if sweep_extreme else c['High']

                if tbs_swept:
                    # 1. TBS Close Confirmation
                    tbs_close = (c['Close'] < c['Open']) and (c['Close'] < c_prev['Low'])
                    # 2. Volume Profile चेक (प्राइस VAH के पास से रिजेक्ट या POC के नीचे)
                    vp_ok = (not vp_filter) or (sweep_extreme >= vah * 0.999 or c['Close'] < poc)
                    # 3. Footprint & Level 2 चेक (नेगेटिव डेल्टा + सेल वॉल के नीचे)
                    fp_l2_ok = (not fp_l2_filter) or (c['FP_Delta'] < 0 and c['L2_Book_Imbalance'] < 0)

                    if tbs_close and vp_ok and fp_l2_ok:
                        entry_price = c['Close']
                        sl_price = (sweep_extreme if sweep_extreme else c['High']) * 1.0005
                        # टारगेट में POC या TBS 50% जो भी नजदीक/उचित हो
                        tp1_price = t_50
                        tp2_price = t_low

                        if sl_price <= entry_price or tp1_price >= entry_price:
                            continue

                        entry_taken = True
                        entry_idx = j
                        entry_delta = round(c['FP_Delta'], 1)
                        entry_imbalance = round(c['L2_Book_Imbalance'] * 100, 1)
                        break

            # --- BULLISH TBS + ORDER FLOW ---
            elif bias == "BULLISH":
                if c['Low'] < c['LTF_Swing_Low']:
                    tbs_swept = True
                    sweep_extreme = min(c['Low'], sweep_extreme) if sweep_extreme else c['Low']

                if tbs_swept:
                    tbs_close = (c['Close'] > c['Open']) and (c['Close'] > c_prev['High'])
                    vp_ok = (not vp_filter) or (sweep_extreme <= val * 1.001 or c['Close'] > poc)
                    fp_l2_ok = (not fp_l2_filter) or (c['FP_Delta'] > 0 and c['L2_Book_Imbalance'] > 0)

                    if tbs_close and vp_ok and fp_l2_ok:
                        entry_price = c['Close']
                        sl_price = (sweep_extreme if sweep_extreme else c['Low']) * 0.9995
                        tp1_price = t_50
                        tp2_price = t_high

                        if sl_price >= entry_price or tp1_price <= entry_price:
                            continue

                        entry_taken = True
                        entry_idx = j
                        entry_delta = round(c['FP_Delta'], 1)
                        entry_imbalance = round(c['L2_Book_Imbalance'] * 100, 1)
                        break

        if not entry_taken:
            continue

        # --- ट्रेड मैनेजमेंट: TP-1 (50% Partial + Breakeven) और TP-2 ---
        risk_amount = current_cap * (risk_pct / 100.0)
        sl_dist = abs(entry_price - sl_price)

        tp1_hit = False
        active_sl = sl_price
        realized_pnl = 0.0
        outcome = "OPEN"
        reason_hindi = "ट्रेड पूरा हुआ"

        future_bars = df_ltf[df_ltf.index > ltf_slice.index[entry_idx]].iloc[:60]

        for f_time, f_bar in future_bars.iterrows():
            if bias == "BEARISH":
                if f_bar['High'] >= active_sl:
                    if not tp1_hit:
                        realized_pnl = -risk_amount
                        outcome = "SL HIT"
                        if f_bar['FP_Delta'] > 0 and f_bar['L2_Book_Imbalance'] > 0.25:
                            reason_hindi = "❌ Level 2 Buy Wall मजबूत हुई और पॉजिटिव Footprint Delta ने Sell Wall तोड़ दी।"
                        else:
                            reason_hindi = "❌ Double Liquidity Sweep: प्राइस ने एक और स्टॉप-हंट स्वीप किया।"
                    else:
                        outcome = "TP-1 + BREAKEVEN"
                        reason_hindi = "✅ TP-1 (50%) बुक होने के बाद Breakeven पर सुरक्षित एग्जिट।"
                    break

                if not tp1_hit and f_bar['Low'] <= tp1_price:
                    tp1_hit = True
                    tp1_rr = abs(entry_price - tp1_price) / sl_dist
                    realized_pnl += (risk_amount * 0.5) * tp1_rr
                    active_sl = entry_price

                if tp1_hit and f_bar['Low'] <= tp2_price:
                    tp2_rr = abs(entry_price - tp2_price) / sl_dist
                    realized_pnl += (risk_amount * 0.5) * tp2_rr
                    outcome = "FULL TARGET (TP-1 + TP-2)"
                    reason_hindi = "🎯 दोनों टारगेट (50% POC/Mid + Full Range) सफलतापूर्वक हिट हुए।"
                    break

            elif bias == "BULLISH":
                if f_bar['Low'] <= active_sl:
                    if not tp1_hit:
                        realized_pnl = -risk_amount
                        outcome = "SL HIT"
                        if f_bar['FP_Delta'] < 0 and f_bar['L2_Book_Imbalance'] < -0.25:
                            reason_hindi = "❌ Level 2 Sell Wall का भारी दबाव आया और नेगेटिव Footprint Delta ने Buy Wall तोड़ दी।"
                        else:
                            reason_hindi = "❌ Double Liquidity Sweep: प्राइस ने नीचे की तरफ एक और स्वीप किया।"
                    else:
                        outcome = "TP-1 + BREAKEVEN"
                        reason_hindi = "✅ TP-1 (50%) बुक होने के बाद Breakeven पर सुरक्षित एग्जिट।"
                    break

                if not tp1_hit and f_bar['High'] >= tp1_price:
                    tp1_hit = True
                    tp1_rr = abs(tp1_price - entry_price) / sl_dist
                    realized_pnl += (risk_amount * 0.5) * tp1_rr
                    active_sl = entry_price

                if tp1_hit and f_bar['High'] >= tp2_price:
                    tp2_rr = abs(tp2_price - entry_price) / sl_dist
                    realized_pnl += (risk_amount * 0.5) * tp2_rr
                    outcome = "FULL TARGET (TP-1 + TP-2)"
                    reason_hindi = "🎯 दोनों टारगेट (50% POC/Mid + Full Range) सफलतापूर्वक हिट हुए।"
                    break

        if outcome == "OPEN" and len(future_bars) > 0:
            last_close = future_bars.iloc[-1]['Close']
            rem_weight = 0.5 if tp1_hit else 1.0
            pnl_dir = (entry_price - last_close) if bias == "BEARISH" else (last_close - entry_price)
            realized_pnl += (pnl_dir / sl_dist) * (risk_amount * rem_weight)
            outcome = "TIME EXIT"
            reason_hindi = "⏳ समय सीमा समाप्त होने पर क्लोज हुआ।"

        current_cap += realized_pnl
        trades.append({
            "समय": ltf_slice.index[entry_idx],
            "दिशा": "SELL" if bias == "BEARISH" else "BUY",
            "TBS पैटर्न": h_row['TBS_Model'],
            "एंट्री": round(entry_price, 4),
            "SL": round(sl_price, 4),
            "TP-1 (50%)": round(tp1_price, 4),
            "TP-2": round(tp2_price, 4),
            "VP POC": round(poc, 4),
            "FP Delta": entry_delta,
            "L2 Imbalance %": f"{entry_imbalance}%",
            "परिणाम": outcome,
            "लाभ/हानि ($)": round(realized_pnl, 2),
            "शेष कैपिटल ($)": round(current_cap, 2),
            "हिंदी ऑर्डर-फ्लो विश्लेषण": reason_hindi
        })

    return pd.DataFrame(trades), current_cap, df_ltf


# --- मुख्य डैशबोर्ड रन ---
if st.button("🚀 TBS + Order Flow बैकटेस्ट चलाएं", use_container_width=True):
    with st.spinner(f"{selected_label} के लिए TBS + Volume Profile + Footprint डेटा प्रोसेस हो रहा है..."):
        df_ltf = fetch_data(symbol, period_days, ltf_choice)
        df_1h = fetch_data(symbol, period_days, "1h")

        if df_ltf.empty or df_1h.empty:
            st.error("इस सिंबल का डेटा उपलब्ध नहीं हो पाया। कृपया दूसरा मार्केट या 30d/59d चुनें।")
        else:
            df_htf = df_1h if htf_choice == "1h" else resample_4h(df_1h)
            htf_signals = detect_htf_tbs(df_htf, use_classic_tbs, use_double_purge, use_c_tbs)
            results_df, final_cap, enriched_ltf = run_tbs_orderflow_backtest(
                df_ltf, htf_signals, initial_capital, risk_per_trade_pct, htf_choice, use_vp_filter, use_footprint_l2
            )

            # वर्तमान Volume Profile और Level 2 स्नैपशॉट दिखाएं
            poc_now, vah_now, val_now = calculate_volume_profile(enriched_ltf.iloc[-50:])
            latest_bar = enriched_ltf.iloc[-1]

            st.subheader(f"📡 लाइव ऑर्डर-फ्लो स्नैपशॉट ({selected_label})")
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("VP POC (Point of Control)", f"{poc_now:,.4f}")
            v2.metric("Value Area (VAH / VAL)", f"{vah_now:,.2f} / {val_now:,.2f}")
            v3.metric("ताज़ा Footprint Delta", f"{latest_bar['FP_Delta']:+,.1f}")
            v4.metric("Level 2 Book Imbalance", f"{latest_bar['L2_Book_Imbalance']*100:+.1f}%")

            st.divider()

            if results_df.empty:
                st.warning("चुनी गई अवधि में सभी फ़िल्टर के साथ कोई ट्रेड नहीं मिला। 'Volume Profile' या 'Footprint/Level 2' फ़िल्टर को अनचेक करके भी टेस्ट करें।")
            else:
                total_trades = len(results_df)
                wins = len(results_df[results_df["लाभ/हानि ($)"] > 0])
                sl_hits = len(results_df[results_df["परिणाम"] == "SL HIT"])
                win_rate = (wins / total_trades) * 100
                net_pnl = final_cap - initial_capital

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("कुल ट्रेड्स", total_trades)
                m2.metric("विन रेट", f"{win_rate:.1f}%", f"प्रॉफिटेबल: {wins}")
                m3.metric("कुल SL हिट", sl_hits)
                m4.metric("अंतिम कैपिटल", f"${final_cap:,.2f}", f"{net_pnl:+,.2f}")

                st.subheader("📈 कैपिटल ग्रोथ (Equity Curve)")
                st.line_chart(results_df.set_index("समय")["शेष कैपिटल ($)"])

                st.subheader("📊 Footprint Delta और Volume Profile हिस्ट्री")
                st.bar_chart(enriched_ltf["FP_Delta"].tail(60))

                st.subheader("📋 ट्रेड लॉग (TBS मॉडल + VP POC + Footprint + Level 2)")
                st.dataframe(results_df, use_container_width=True)
