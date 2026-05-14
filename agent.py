# agent.py
# RL agent logic using stable-baselines3
from stable_baselines3 import DQN, PPO

def get_agent(env, algo='DQN'):
    if algo == 'DQN':
        return DQN('MlpPolicy', env, verbose=1)
    else:
        return PPO('MlpPolicy', env, verbose=1)
