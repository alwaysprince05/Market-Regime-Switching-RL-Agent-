# agent.py
# RL agent logic using stable-baselines3
from stable_baselines3 import DQN, PPO

def get_agent(env, algo='DQN'):
    if algo == 'DQN':
        return DQN('MlpPolicy', env, 
                   verbose=1, 
                   learning_rate=1e-3, 
                   buffer_size=50000, 
                   exploration_fraction=0.1,
                   device='cpu')
    else:
        return PPO('MlpPolicy', env, 
                   verbose=1, 
                   learning_rate=3e-4, 
                   n_steps=2048, 
                   batch_size=64, 
                   n_epochs=10,
                   device='cpu')
