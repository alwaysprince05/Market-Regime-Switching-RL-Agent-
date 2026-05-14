# env.py
# Custom RL environment for trading
import gymnasium as gym
import numpy as np
import pandas as pd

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
        step = min(self.current_step, len(self.data) - 1)
        row = self.data.iloc[step]
        
        def get_val(col):
            val = row[col]
            if isinstance(val, pd.Series):
                return float(val.iloc[0])
            return float(val)

        obs = np.array([
            get_val('Close'), get_val('returns'), get_val('volatility'),
            get_val('ma50'), get_val('ma200'), get_val('regime')
        ], dtype=np.float32).flatten()
        return obs

    def step(self, action):
        done = self.current_step >= len(self.data) - 1
        reward = 0
        
        price = 0
        if not done:
            row = self.data.iloc[self.current_step]
            price_val = row['Close']
            price = float(price_val.iloc[0]) if isinstance(price_val, pd.Series) else float(price_val)
            
            # Buy
            if action == 0 and self.position <= 0:
                self.position = 1
                self.shares = float(self.equity // price)
                self.cash = float(self.cash - self.shares * price)
            # Sell
            elif action == 1 and self.position >= 0:
                self.position = -1
                self.cash = float(self.cash + self.shares * price)
                self.shares = 0
            
            self.equity = float(self.cash + self.shares * price)
            self.current_step += 1
            
        reward = float(self.equity - 10000)
        return self._get_obs(), reward, done, False, {}
