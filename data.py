# data.py
# Utilities for loading historical price data (yfinance or CSV)
import pandas as pd
import yfinance as yf

def load_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    try:
        df = yf.download(symbol, start=start, end=end, progress=False)
        if df.empty:
            raise ValueError(f"No data found for symbol {symbol}")
        # Ensure simple column names (handle yfinance v0.2.x+ behavior)
        if hasattr(df.columns, 'levels'):
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to fetch data for {symbol}: {str(e)}")
