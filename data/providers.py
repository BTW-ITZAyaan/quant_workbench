"""Market data from Yahoo Finance, plus a clearly separate synthetic generator."""
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


class DataProvider:
    @staticmethod
    def fetch(tickers: List[str], start_date: str = "2020-01-01",
              end_date: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Adjusted close and volume from one download. Failed tickers are dropped."""
        data = yf.download(list(tickers), start=start_date, end=end_date, progress=False,
                           auto_adjust=True, multi_level_index=True)
        if data is None or data.empty:
            return pd.DataFrame(), pd.DataFrame()
        prices = data["Close"].dropna(axis=1, how="all").dropna(how="all")
        volume = data["Volume"].reindex(index=prices.index, columns=prices.columns)
        return prices, volume

    @staticmethod
    def synthetic(tickers: List[str], start_date: str = "2020-01-01", periods: int = 1260,
                  seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Random-walk demo data with a shared market factor. NOT real market data."""
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range(start_date, periods=periods)
        n = len(tickers)
        market = rng.normal(0.0003, 0.008, size=(periods, 1))
        returns = market * rng.uniform(0.6, 1.4, n) + rng.normal(0.0, 0.011, size=(periods, n))
        prices = pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=dates, columns=list(tickers))
        volume = pd.DataFrame(rng.integers(1_000_000, 10_000_000, size=(periods, n)),
                              index=dates, columns=list(tickers))
        return prices, volume
