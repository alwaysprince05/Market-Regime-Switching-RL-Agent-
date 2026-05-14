import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from data import load_data
from features import add_features
from regime import detect_regime
from env import TradingEnv
from agent import get_agent
import datetime

# --- FORCE DARK THEME ---
st.set_page_config(
    page_title="Prince Maurya | Aurora AI",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- ADVANCED STYLING ---
st.markdown("""
    <style>
    /* Force background color */
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    
    /* Clean, visible header */
    .main-title {
        color: #00ffe7;
        font-size: 3.5rem;
        font-weight: 900;
        letter-spacing: -2px;
        margin-bottom: 0px;
        text-shadow: 0 0 20px rgba(0, 255, 231, 0.3);
    }
    
    .sub-title {
        color: #888888;
        font-size: 1.2rem;
        margin-top: -10px;
        margin-bottom: 30px;
    }

    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background: #1a1c24 !important;
        border: 1px solid #333333 !important;
        border-radius: 12px !important;
        padding: 20px !important;
    }
    
    div[data-testid="stMetricValue"] > div {
        color: #00ffe7 !important;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #11131c !important;
    }
    
    /* Analysis Execute Button */
    .stButton > button {
        background: linear-gradient(90deg, #00ffe7, #0089ff) !important;
        color: #000000 !important;
        border: none !important;
        font-weight: 800 !important;
        padding: 15px !important;
        width: 100% !important;
        border-radius: 8px !important;
    }
    
    /* Status Messages */
    .stStatusWidget {
        background-color: #1a1c24 !important;
        border: 1px solid #00ffe7 !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("<h2 style='color:#00ffe7;'>AURORA ENGINE</h2>", unsafe_allow_html=True)
    symbol = st.text_input("Asset Ticker", value="BTC-USD")
    start_date = st.date_input("Start Date", datetime.date(2022, 1, 1))
    end_date = st.date_input("End Date", datetime.date.today())
    n_regimes = st.slider("Clustering Detail", 2, 5, 3)
    algo = st.selectbox("RL Algorithm", ["PPO", "DQN"])
    st.markdown("---")
    run_btn = st.button("EXECUTE ANALYSIS")

# --- INITIAL STATE ---
if 'initialized' not in st.session_state:
    st.session_state.initialized = True
    run_btn = True

# --- MAIN DASHBOARD ---
st.markdown("<h1 class='main-title'>Aurora Intelligence</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>High-Performance Market Regime Reinforcement Learning Agent</p>", unsafe_allow_html=True)

if run_btn:
    try:
        with st.status("🛠️ Synchronizing Intelligence...", expanded=True) as status:
            df = load_data(symbol, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
            df = add_features(df)
            df, model = detect_regime(df, n_regimes=n_regimes)
            
            env_df = df.dropna()
            env = TradingEnv(env_df)
            agent = get_agent(env, algo=algo)
            agent.learn(total_timesteps=3000)
            status.update(label="✨ Intelligence Synchronized", state="complete")

        # Performance Metrics
        current_val = env.equity
        total_pnl = current_val - 10000
        returns_pct = (total_pnl / 10000) * 100
        sharpe = (env_df['returns'].mean() / env_df['returns'].std()) * np.sqrt(252) if env_df['returns'].std() != 0 else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final Equity", f"${current_val:,.0f}", f"{returns_pct:+.2f}%")
        c2.metric("Total Gain/Loss", f"${total_pnl:+,.0f}")
        c3.metric("Annual Volatility", f"{env_df['returns'].std()*np.sqrt(252)*100:.1f}%")
        c4.metric("Sharpe Ratio", f"{sharpe:.2f}")

        # Visualization
        tab1, tab2 = st.tabs(["📊 Market Analysis", "📋 Raw Intelligence"])

        with tab1:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.7, 0.3])
            
            # Regime Colors
            colors = ['#00ffe7', '#ff007a', '#7a00ff', '#00ff7a', '#ff9e00']
            for i in range(n_regimes):
                mask = env_df['regime'] == i
                fig.add_trace(go.Scatter(x=env_df.index[mask], y=env_df['Close'][mask],
                                       mode='markers', marker=dict(size=3, color=colors[i], opacity=0.4),
                                       name=f"Regime {i}"), row=1, col=1)
            
            fig.add_trace(go.Scatter(x=env_df.index, y=env_df['Close'], name="Price", line=dict(color='white', width=1.5)), row=1, col=1)
            
            # Returns
            fig.add_trace(go.Scatter(x=env_df.index, y=(1+env_df['returns']).cumprod(), name="Growth", 
                                   line=dict(color='#00ffe7', width=2), fill='tozeroy'), row=2, col=1)
            
            fig.update_layout(height=700, template="plotly_dark", 
                            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                            margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.dataframe(env_df.tail(100), width='stretch')

    except Exception as e:
        st.error(f"FATAL_ERROR: {str(e)}")

else:
    st.info("System Standby. Click 'EXECUTE ANALYSIS' to start.")
