# visualize.py
# Visualization of results
import matplotlib.pyplot as plt
import pandas as pd

def plot_signals(df: pd.DataFrame):
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(16, 8))
    # Glowing price line
    for lw, alpha in zip([8, 6, 4], [0.1, 0.2, 0.4]):
        ax.plot(df.index, df['Close'], color='#00ffe7', linewidth=lw, alpha=alpha, zorder=1)
    ax.plot(df.index, df['Close'], color='#00ffe7', linewidth=2, label='Price', zorder=2)
    # Regime color bands
    regimes = df['regime'].unique()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for i, regime in enumerate(regimes):
        mask = df['regime'] == regime
        ax.fill_between(df.index, df['Close'].min(), df['Close'].max(), where=mask, color=colors[i % len(colors)], alpha=0.13, zorder=0)
    # Markers for regime changes
    prev = None
    for idx, row in df.iterrows():
        curr_regime = row['regime'].item() if hasattr(row['regime'], 'item') else row['regime']
        if prev is not None and curr_regime != prev:
            ax.axvline(idx, color=colors[int(curr_regime) % len(colors)], linestyle='--', alpha=0.3, linewidth=1)
        prev = curr_regime
    ax.set_title('Market Regime Switching RL Agent', fontsize=20, color='#00ffe7', pad=20)
    ax.set_xlabel('Date', fontsize=14, color='#cccccc')
    ax.set_ylabel('Price', fontsize=14, color='#cccccc')
    ax.grid(visible=True, color='#444444', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.legend(facecolor='#222222', edgecolor='#00ffe7', fontsize=12)
    fig.patch.set_facecolor('#181818')
    ax.set_facecolor('#181818')
    plt.tight_layout()
    plt.show()
