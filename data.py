# data.py
# Utilities for loading historical price data (yfinance or CSV)
import pandas as pd
import yfinance as yf

def load_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end)
    return df
