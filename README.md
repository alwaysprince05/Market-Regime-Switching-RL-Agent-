# 🌌 Aurora AI: Market Regime Intelligence Platform

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

Aurora AI is a sophisticated, high-performance market analysis platform that combines **Unsupervised Learning** for regime detection and **Reinforcement Learning (RL)** for adaptive trading strategies. Developed by **Prince Maurya**, this platform navigates complex financial markets by identifying bull, bear, and sideways regimes in real-time.

---

## 💎 Dashboard Preview
![Aurora Dashboard Preview](dashboard_preview.png)
*Figure: The Aurora Intelligence Engine identifying market regimes and generating optimized trading signals.*

---

## ✨ Key Features

- **🔍 Intelligent Regime Detection**: Uses **Gaussian Mixture Models (GMM)** and **K-Means Clustering** to segment market states based on returns, volatility, and technical indicators.
- **🤖 Adaptive RL Agents**: Integrated with **Proximal Policy Optimization (PPO)** and **Deep Q-Networks (DQN)** from `stable-baselines3` for dynamic decision making.
- **📈 Advanced Feature Engineering**: Custom pipeline for computing Rolling Volatility, RSI, and Moving Averages with high-precision error handling.
- **📊 Premium Analytics Interface**: A professional-grade **Streamlit** dashboard featuring:
  - **Glassmorphism Design**: High-contrast, modern dark-mode aesthetic.
  - **Interactive Plotly Charts**: Multi-layer visualizations of market states and cumulative portfolio growth.
  - **Live Risk Metrics**: Real-time calculation of Sharpe Ratio, Annualized Volatility, and Net Asset Value (NAV).

---

## 🏗️ Project Architecture

| Component | Description |
| :--- | :--- |
| `dashboard.py` | The main AURORA Intelligence interface. |
| `data.py` | Robust market data ingestion via yfinance and local CSV. |
| `regime.py` | Unsupervised learning models for regime classification. |
| `env.py` | Custom Gymnasium-based financial trading environment. |
| `agent.py` | RL agent configurations and hyperparameters. |
| `features.py` | Technical indicator and feature engineering pipeline. |

---

## 🚀 Installation & Usage

### 1. Clone & Initialize
```bash
git clone https://github.com/alwaysprince05/Market-Regime-Switching-RL-Agent.git
cd Market-Regime-Switching-RL-Agent
```

### 2. Setup Environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Launch the Intelligence Engine
```bash
streamlit run dashboard.py
```

---

## 📊 Performance Indicators
The platform focuses on institutional-grade metrics:
- **Sharpe Ratio**: Measure of risk-adjusted return.
- **Max Drawdown**: Evaluation of downside risk.
- **Alpha vs. B&H**: Direct comparison against standard benchmark strategies.

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Developed with 💎 by **Prince Maurya**.
