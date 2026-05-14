import os
import pandas as pd
import matplotlib.pyplot as plt
from data import load_data
from features import add_features
from regime import detect_regime
from env import TradingEnv
from agent import get_agent
from visualize import plot_signals

SYMBOL = 'SPY'
START = '2018-01-01'
END = '2020-01-01'

def run_demo():
    print("🚀 Starting Market Regime Switching RL Agent Demo...")
    
    # 1. Load Data
    print("📥 Loading data...")
    df = load_data(SYMBOL, START, END)
    
    # 2. Add Features
    print("🛠️ Engineering features...")
    df = add_features(df)
    
    # 3. Detect Regimes
    print("🔍 Detecting market regimes...")
    df, model = detect_regime(df)
    
    # 4. Initialize Environment
    print("🌐 Setting up RL environment...")
    env_df = df.dropna()
    env = TradingEnv(env_df)
    
    # 5. Train Agent (Briefly for demo)
    print("🤖 Training RL agent (DQN)...")
    agent = get_agent(env, algo='DQN')
    agent.learn(total_timesteps=1000) # Short training for demo
    
    # 6. Generate Visualization
    print("📊 Generating visualization...")
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Glowing price line
    for lw, alpha in zip([8, 6, 4], [0.1, 0.2, 0.4]):
        ax.plot(env_df.index, env_df['Close'], color='#00ffe7', linewidth=lw, alpha=alpha, zorder=1)
    ax.plot(env_df.index, env_df['Close'], color='#00ffe7', linewidth=2, label='Price', zorder=2)
    
    # Regime color bands
    regimes = env_df['regime'].unique()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for i, regime in enumerate(regimes):
        mask = env_df['regime'] == regime
        ax.fill_between(env_df.index, env_df['Close'].min(), env_df['Close'].max(), 
                        where=mask, color=colors[int(regime) % len(colors)], alpha=0.13, zorder=0)
    
    ax.set_title(f'Market Regime Switching RL Agent - {SYMBOL}', fontsize=20, color='#00ffe7', pad=20)
    ax.set_xlabel('Date', fontsize=14, color='#cccccc')
    ax.set_ylabel('Price', fontsize=14, color='#cccccc')
    ax.grid(visible=True, color='#444444', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.legend(facecolor='#222222', edgecolor='#00ffe7', fontsize=12)
    
    fig.patch.set_facecolor('#181818')
    ax.set_facecolor('#181818')
    plt.tight_layout()
    
    # Save the plot
    output_path = 'demo_result.png'
    plt.savefig(output_path)
    print(f"✅ Demo complete! Visualization saved to {output_path}")

if __name__ == '__main__':
    run_demo()
