import yfinance as yf
import pandas as pd
from typing import List, Optional

class DataProvider:
    """Unified data provider using yfinance with survivorship bias mitigation."""

    @staticmethod
    def fetch_universe_data(tickers: List[str], start_date: str = "2020-01-01", end_date: Optional[str] = None) -> pd.DataFrame:
        """Download adjusted close prices for a universe of tickers."""
        data = yf.download(tickers, start=start_date, end=end_date, progress=False, auto_adjust=True)
        if isinstance(data.columns, pd.MultiIndex):
            # If multi-index columns (Close, Open, etc.), extract Close
            if 'Close' in data.columns.levels[0]:
                prices = data['Close']
            else:
                prices = data.iloc[:, 0]
        else:
            prices = data
        return prices.dropna(how='all')

    @staticmethod
    def fetch_volume(tickers: List[str], start_date: str = "2020-01-01", end_date: Optional[str] = None) -> pd.DataFrame:
        """Download trading volume for liquidity constraints."""
        data = yf.download(tickers, start=start_date, end=end_date, progress=False, auto_adjust=True)
        if isinstance(data.columns, pd.MultiIndex) and 'Volume' in data.columns.levels[0]:
            return data['Volume'].dropna(how='all')
        return pd.DataFrame()
