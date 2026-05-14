# train.py
# Training loop for RL agent
from data import load_data
from features import add_features
from regime import detect_regime
from env import TradingEnv
from agent import get_agent

SYMBOL = 'SPY'
START = '2015-01-01'
END = '2020-01-01'

if __name__ == '__main__':
    df = load_data(SYMBOL, START, END)
    df = add_features(df)
    df, _ = detect_regime(df)
    env = TradingEnv(df.dropna())
    agent = get_agent(env, algo='DQN')
    agent.learn(total_timesteps=10000)
    agent.save('trained_agent.zip')
