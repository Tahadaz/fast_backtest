import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# 1. CORE LOGIC (Vectorized & Fast)
# -----------------------------------------------------------------------------

def load_data(uploaded_file):
    """Loads CSV/Excel and standardizes column names."""
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    
    # 1. Clean column names: strip whitespace, title case
    df.columns = df.columns.str.strip()
    
    # 2. Intelligent Column Mapping
    col_map = {}
    for c in df.columns:
        lower_c = c.lower()
        if 'date' in lower_c or 'time' in lower_c:
            col_map[c] = 'Date'
        elif 'close' in lower_c or 'clôture' in lower_c:
            col_map[c] = 'Close'
    
    df = df.rename(columns=col_map)
    
    # 3. Validation
    if 'Date' not in df.columns or 'Close' not in df.columns:
        st.error(f"Could not automatically detect 'Date' or 'Close' columns. Found: {list(df.columns)}")
        return None

    # 4. Numeric conversion & Sorting
    df['Close'] = pd.to_numeric(df['Close'].astype(str).str.replace(',', '').str.replace(' ', ''), errors='coerce')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    df = df.dropna(subset=['Close'])
    
    return df

def run_strategy(df, window, initial_cash=1_000_000, allow_short=False, cost_bps=0.0):
    """
    Runs the 'Price > SMA' strategy using fast vector math.
    """
    # Work on a copy
    res = df.copy()

    # 1. Calculate Indicators
    res['SMA'] = res['Close'].rolling(window=window).mean()

    # 2. Generate Signals (1 = Long, -1 = Short)
    # Rule: Close > SMA -> Buy (+1)
    #       Close < SMA -> Sell (-1)
    res['Signal'] = np.where(res['Close'] > res['SMA'], 1, -1)

    # 3. Position Management (CRITICAL: Shift by 1 to avoid lookahead bias)
    # We decide today (Signal), but we hold the position tomorrow.
    res['Position'] = res['Signal'].shift(1).fillna(0)

    # 4. Calculate Returns
    # Market return (Close-to-Close)
    res['Market_Return'] = res['Close'].pct_change().fillna(0)
    
    # Strategy return = Position * Market Return
    res['Strategy_Return'] = res['Position'] * res['Market_Return']

    # 5. Apply Costs (simplified)
    # We pay costs when Position changes
    res['Trade_Occurred'] = res['Position'].diff().abs().fillna(0) > 0
    # Cost approximation: bps * number of turnover units
    # (Simplified: assumes full portfolio turnover on change)
    res['Cost'] = np.where(res['Trade_Occurred'], cost_bps / 10000, 0)
    res['Strategy_Return'] -= res['Cost']

    # 6. Cumulative PnL
    # (1 + r).cumprod() gives the equity curve multiplier
    res['Equity_Curve'] = (1 + res['Strategy_Return']).cumprod() * initial_cash
    
    # Metrics
    final_equity = res['Equity_Curve'].iloc[-1]
    total_pnl = final_equity - initial_cash
    buy_hold_return = (res['Close'].iloc[-1] / res['Close'].iloc[0]) - 1
    strat_return = (final_equity / initial_cash) - 1
    
    return res, total_pnl, strat_return, buy_hold_return

def run_optimization(df, min_w, max_w, step_w, allow_short):
    """
    Loops through windows and returns a DataFrame of results.
    """
    results = []
    
    # Create a progress bar
    bar = st.progress(0)
    windows = range(min_w, max_w + 1, step_w)
    
    for i, w in enumerate(windows):
        _, pnl, ret, _ = run_strategy(df, w, allow_short=allow_short)
        results.append({
            'Window': w,
            'Total PnL': pnl,
            'Return %': ret * 100
        })
        bar.progress((i + 1) / len(windows))
        
    bar.empty()
    return pd.DataFrame(results).sort_values('Total PnL', ascending=False)

# -----------------------------------------------------------------------------
# 2. STREAMLIT UI
# -----------------------------------------------------------------------------

st.set_page_config(layout="wide", page_title="Fast Backtester")
st.title("⚡ Fast Backtester: Price vs SMA")

# Sidebar: Inputs
st.sidebar.header("1. Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel", type=['csv', 'xlsx'])

st.sidebar.header("2. Strategy Settings")
allow_short = st.sidebar.checkbox("Allow Short Selling", value=False)
initial_cash = st.sidebar.number_input("Initial Cash", value=1_000_000, step=100_000)
cost_bps = st.sidebar.number_input("Transaction Cost (bps)", value=10, help="Basis points per trade (e.g., 10 bps = 0.1%)")

st.sidebar.header("3. Optimization Range")
opt_min = st.sidebar.number_input("Min Window", value=10, step=1)
opt_max = st.sidebar.number_input("Max Window", value=200, step=10)
opt_step = st.sidebar.number_input("Step", value=10, step=1)

# Main Execution
if uploaded_file is not None:
    # Load Data
    df = load_data(uploaded_file)
    
    if df is not None:
        st.success(f"Loaded {len(df)} rows for {uploaded_file.name}")
        
        # Tabs for layout
        tab1, tab2 = st.tabs(["🚀 Backtest & Optimize", "📊 Data Inspector"])
        
        with tab1:
            col1, col2 = st.columns([1, 3])
            
            with col1:
                st.subheader("Optimization")
                if st.button("Run Optimization"):
                    with st.spinner("Optimizing..."):
                        opt_results = run_optimization(df, opt_min, opt_max, opt_step, allow_short)
                        st.session_state['opt_results'] = opt_results
                        st.session_state['best_window'] = int(opt_results.iloc[0]['Window'])

                if 'opt_results' in st.session_state:
                    st.dataframe(st.session_state['opt_results'], height=400, use_container_width=True)
                    best_w = st.session_state['best_window']
                    st.metric("Best Window", best_w)
                else:
                    best_w = 50 # Default if no optimization run yet

            with col2:
                st.subheader("Detailed Results")
                
                # Selector for window (defaults to best found, or user input)
                selected_window = st.number_input("Selected SMA Window", value=best_w, min_value=2)
                
                # Run single backtest
                res, pnl, ret, bh_ret = run_strategy(df, selected_window, initial_cash, allow_short, cost_bps)
                
                # Metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total PnL", f"{pnl:,.2f}")
                m2.metric("Strategy Return", f"{ret:.2%}", delta=f"{ret*100:.2f} pts")
                m3.metric("Buy & Hold Return", f"{bh_ret:.2%}")
                m4.metric("Final Equity", f"{res['Equity_Curve'].iloc[-1]:,.2f}")
                
                # Charting
                fig = go.Figure()
                # Equity Curve
                fig.add_trace(go.Scatter(x=res['Date'], y=res['Equity_Curve'], name="Strategy Equity", line=dict(color='green', width=2)))
                # Buy & Hold (scaled to initial cash)
                res['BH_Equity'] = (1 + res['Market_Return']).cumprod() * initial_cash
                fig.add_trace(go.Scatter(x=res['Date'], y=res['BH_Equity'], name="Buy & Hold", line=dict(color='gray', dash='dot')))
                
                fig.update_layout(title="Equity Curve", xaxis_title="Date", yaxis_title="Cash", template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
                
                # Price Chart with SMA
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=res['Date'], y=res['Close'], name="Close Price", line=dict(color='black')))
                fig2.add_trace(go.Scatter(x=res['Date'], y=res['SMA'], name=f"SMA {selected_window}", line=dict(color='orange')))
                
                # Add Buy/Sell Markers
                # Buy: Signal changed from 0/-1 to 1
                buys = res[res['Signal'].diff() > 0] # Signal increased (Buy)
                sells = res[res['Signal'].diff() < 0] # Signal decreased (Sell)

                fig2.add_trace(go.Scatter(x=buys['Date'], y=buys['Close'], mode='markers', marker_symbol='triangle-up', marker_color='green', marker_size=10, name='Buy'))
                fig2.add_trace(go.Scatter(x=sells['Date'], y=sells['Close'], mode='markers', marker_symbol='triangle-down', marker_color='red', marker_size=10, name='Sell'))
                
                fig2.update_layout(title=f"Price vs SMA {selected_window}", template="plotly_white", height=400)
                st.plotly_chart(fig2, use_container_width=True)

        with tab2:
            st.dataframe(df, use_container_width=True)

else:
    st.info("👈 Please upload a file to begin.")