# env.py
# Custom RL environment for trading
import gymnasium as gym
import numpy as np

class TradingEnv(gym.Env):
    def __init__(self, data):
        super().__init__()
        self.data = data.reset_index(drop=True)
        self.current_step = 0
        self.action_space = gym.spaces.Discrete(3)  # buy, sell, hold
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        self.position = 0  # 1=long, -1=short, 0=flat
        self.cash = 10000
        self.shares = 0
        self.equity = self.cash

    def reset(self, seed=None, options=None):
        self.current_step = 0
        self.position = 0
        self.cash = 10000
        self.shares = 0
        self.equity = self.cash
        return self._get_obs(), {}

    def _get_obs(self):
        row = self.data.iloc[self.current_step]
        return np.array([
            row['Close'], row['returns'], row['volatility'],
            row['ma50'], row['ma200'], row['regime']
        ], dtype=np.float32)

    def step(self, action):
        done = self.current_step >= len(self.data) - 1
        reward = 0
        price = self.data.iloc[self.current_step]['Close']
        # Buy
        if action == 0 and self.position <= 0:
            self.position = 1
            self.shares = self.equity // price
            self.cash -= self.shares * price
        # Sell
        elif action == 1 and self.position >= 0:
            self.position = -1
            self.cash += self.shares * price
            self.shares = 0
        # Hold: do nothing
        self.equity = self.cash + self.shares * price
        reward = self.equity - 10000  # PnL since reset
        self.current_step += 1
        return self._get_obs(), reward, done, False, {}
