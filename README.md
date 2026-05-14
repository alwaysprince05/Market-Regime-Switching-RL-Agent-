
# Market Regime Switching RL Agent

## Developer / Creator
**tubakhxn**

## What is this project about?
This project is an adaptive trading bot that combines reinforcement learning (RL) with market regime detection. The agent dynamically switches trading strategies based on detected market regimes (such as bull, bear, sideways, or high volatility). It uses historical price data, engineered features, and unsupervised learning (GMM or KMeans) to classify regimes, then trains an RL agent (DQN or PPO) to optimize trading decisions per regime.

**Relevant Wikipedia links:**
- [Reinforcement learning](https://en.wikipedia.org/wiki/Reinforcement_learning)
- [Market regime](https://en.wikipedia.org/wiki/Market_regime)
- [Gaussian mixture model](https://en.wikipedia.org/wiki/Mixture_model)
- [K-means clustering](https://en.wikipedia.org/wiki/K-means_clustering)
- [Sharpe ratio](https://en.wikipedia.org/wiki/Sharpe_ratio)

## How to fork this project
1. Click the "Fork" button at the top right of the repository page on GitHub.
2. Clone your fork to your local machine:
	```
	git clone https://github.com/your-username/Market-Regime-Switching-RL-Agent.git
	```
3. Install dependencies and follow the usage instructions below.

## Features
- Loads historical price data (yfinance or CSV)
- Feature engineering: returns, rolling volatility, moving averages, RSI
- Regime detection: Gaussian Mixture Model or KMeans (bull, bear, sideways, high vol)
- Custom RL environment: state = [features + regime], actions = buy/sell/hold, reward = PnL adjusted by risk
- RL agent: DQN or PPO (stable-baselines3)
- Strategy switching: agent adapts per regime
- Visualization: price chart with signals, regime background, equity curve

## Project Structure
- data.py: Data loading utilities
- features.py: Feature engineering
- regime.py: Regime detection
- env.py: Custom RL environment
- agent.py: RL agent logic
- train.py: Training loop
- visualize.py: Plotting and metrics

## Requirements
- Python 3.8+
- pandas, numpy, matplotlib, scikit-learn, gymnasium, yfinance, stable-baselines3

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Prepare data in `data.py`
3. Engineer features in `features.py`
4. Detect regimes in `regime.py`
5. Train agent with `train.py`
6. Visualize results with `visualize.py`

## Output
- Trained RL agent
- Performance metrics (Sharpe ratio, drawdown)
- Clean plots
