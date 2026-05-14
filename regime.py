# regime.py
# Regime detection using GMM or KMeans
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

def detect_regime(df: pd.DataFrame, method='gmm', n_regimes=3):
    features = df[['returns', 'volatility', 'ma50', 'ma200', 'rsi']].dropna()
    if method == 'gmm':
        model = GaussianMixture(n_components=n_regimes)
        regimes = model.fit_predict(features)
    else:
        model = KMeans(n_clusters=n_regimes)
        regimes = model.fit_predict(features)
    df.loc[features.index, 'regime'] = regimes
    return df, model
