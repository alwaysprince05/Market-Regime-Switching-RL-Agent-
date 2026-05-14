# features.py
# Feature engineering: returns, rolling volatility, moving averages, RSI
import pandas as pd
import numpy as np

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['returns'] = df['Close'].pct_change().fillna(0)
    df['volatility'] = df['returns'].rolling(window=20).std().fillna(0)
    df['ma50'] = df['Close'].rolling(window=50).mean().bfill()
    df['ma200'] = df['Close'].rolling(window=200).mean().bfill()
    
    # Robust RSI calculation
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    
    # Avoid division by zero
    rs = gain / loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs.fillna(0)))
    df['rsi'] = df['rsi'].fillna(50) # Neutral RSI for missing values
    
    return df.fillna(0)
