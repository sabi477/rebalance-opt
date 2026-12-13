"""Data loading, parameter estimation and synthetic instance generation."""
import os
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from .problem import RebalanceProblem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "stock_prices.csv")
TRADING_DAYS = 252
# tickers with a complete price history from 2006-05-25 to 2018-04-11
UNIVERSE = ["AAPL", "PFE", "BBY", "GE", "AMD", "WMT", "BAC", "JPM", "T", "XOM",
            "SBUX", "RRC", "AMZN", "SHLD", "GOOG", "UAA", "MA"]


def load_prices(start="2006-06-01"):
    p = pd.read_csv(DATA, parse_dates=["date"], index_col="date")[UNIVERSE]
    return p.loc[start:].ffill().dropna()


def estimate(returns, mean_shrink=0.5):
    """Annualised Ledoit-Wolf covariance and a shrunk mean (towards the grand mean)."""
    R = returns.values
    Sigma = LedoitWolf().fit(R).covariance_ * TRADING_DAYS
    m = R.mean(0) * TRADING_DAYS
    mu = (1 - mean_shrink) * m + mean_shrink * m.mean()
    return mu, Sigma


def synthetic(n, k=None, seed=0, gamma=5.0, c=0.002, hi=None, K=None, fixed=0.0, lmin=0.0):
    """Factor-model instance: Sigma = B F B' + D, realistic annual magnitudes."""
    rng = np.random.default_rng(seed)
    k = k or max(3, n // 20)
    B = rng.normal(0, 1, (n, k)) * 0.08 + np.r_[1.0, np.zeros(k - 1)] * 0.15
    F = np.diag(rng.uniform(0.5, 1.5, k))
    D = np.diag(rng.uniform(0.15, 0.35, n) ** 2)
    Sigma = B @ F @ B.T + D
    mu = 0.03 + 0.25 * (B @ rng.normal(0.2, 0.2, k)) + rng.normal(0, 0.02, n)
    w0 = rng.dirichlet(np.ones(n))
    hi = hi if hi is not None else min(1.0, max(5.0 / n, 0.1))
    w0 = np.minimum(w0, hi)
    w0 /= w0.sum()
    return RebalanceProblem(mu=mu, Sigma=Sigma, w0=w0, gamma=gamma, c=c, hi=hi,
                            K=K, fixed=fixed, lmin=lmin, Dfac=np.diag(D).copy())
