"""
Data Loader Module for Portfolio Optimization

This module handles downloading historical price data from Yahoo Finance,
cleaning the data by removing NAs and outliers.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Tuple, Optional


def download_data(
    tickers: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    years_history: int = 10
) -> pd.DataFrame:
    """
    Download historical adjusted close prices from Yahoo Finance.

    Parameters
    ----------
    tickers : List[str]
        List of ticker symbols to download
    start_date : str, optional
        Start date in 'YYYY-MM-DD' format. If None, uses years_history
    end_date : str, optional
        End date in 'YYYY-MM-DD' format. If None, uses today
    years_history : int
        Number of years of historical data if start_date not specified

    Returns
    -------
    pd.DataFrame
        DataFrame with adjusted close prices, indexed by date
    """
    if end_date is None:
        end_date = datetime.today().strftime('%Y-%m-%d')

    if start_date is None:
        start_dt = datetime.today() - timedelta(days=years_history * 365)
        start_date = start_dt.strftime('%Y-%m-%d')

    print(f"Downloading data from {start_date} to {end_date}...")
    print(f"Tickers: {tickers}")

    # Download data using yfinance
    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=True
    )

    # Extract 'Close' prices (auto_adjust=True means Close is already adjusted)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        # Single ticker case
        prices = data[['Close']]
        prices.columns = tickers

    print(f"Downloaded {len(prices)} trading days of data")
    return prices


def remove_missing_data(
    prices: pd.DataFrame,
    max_na_ratio: float = 0.1
) -> pd.DataFrame:
    """
    Remove missing data from price DataFrame.

    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame with price data
    max_na_ratio : float
        Maximum ratio of NAs allowed per column before dropping the column

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with NAs handled
    """
    initial_cols = prices.columns.tolist()
    initial_rows = len(prices)

    # Calculate NA ratio per column
    na_ratios = prices.isna().sum() / len(prices)

    # Drop columns with too many NAs
    cols_to_keep = na_ratios[na_ratios <= max_na_ratio].index.tolist()
    dropped_cols = [c for c in initial_cols if c not in cols_to_keep]

    if dropped_cols:
        print(f"Dropping columns with >{max_na_ratio*100}% missing data: {dropped_cols}")

    prices = prices[cols_to_keep]

    # Forward fill then backward fill remaining NAs
    prices = prices.ffill().bfill()

    # Drop any remaining rows with NAs (edge cases)
    prices = prices.dropna()

    print(f"After NA removal: {len(prices)} rows, {len(prices.columns)} columns")
    print(f"Removed {initial_rows - len(prices)} rows")

    return prices


def remove_outliers(
    prices: pd.DataFrame,
    returns: pd.DataFrame = None,
    zscore_threshold: float = 5.0,
    method: str = 'winsorize'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove or winsorize outliers in returns data.

    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame with price data
    returns : pd.DataFrame, optional
        Pre-computed returns. If None, computed from prices
    zscore_threshold : float
        Z-score threshold for outlier detection
    method : str
        'winsorize' to cap outliers, 'remove' to drop rows

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Cleaned prices and returns DataFrames
    """
    if returns is None:
        returns = prices.pct_change().dropna()

    initial_rows = len(returns)

    # Calculate z-scores
    mean_returns = returns.mean()
    std_returns = returns.std()
    zscores = (returns - mean_returns) / std_returns

    # Identify outliers
    outlier_mask = (zscores.abs() > zscore_threshold).any(axis=1)
    n_outliers = outlier_mask.sum()

    if method == 'winsorize':
        # Cap outliers at threshold
        for col in returns.columns:
            upper_bound = mean_returns[col] + zscore_threshold * std_returns[col]
            lower_bound = mean_returns[col] - zscore_threshold * std_returns[col]
            returns[col] = returns[col].clip(lower=lower_bound, upper=upper_bound)
        print(f"Winsorized {n_outliers} outlier observations (|z| > {zscore_threshold})")
    else:
        # Remove outlier rows
        returns = returns[~outlier_mask]
        # Align prices with returns
        prices = prices.loc[returns.index]
        print(f"Removed {n_outliers} outlier rows")

    return prices, returns


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily returns from prices.

    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame with price data

    Returns
    -------
    pd.DataFrame
        DataFrame with daily returns
    """
    returns = prices.pct_change().dropna()
    return returns


def load_and_clean_data(
    tickers: List[str],
    years_history: int = 10,
    max_na_ratio: float = 0.1,
    zscore_threshold: float = 5.0,
    outlier_method: str = 'winsorize'
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Complete data loading and cleaning pipeline.

    Parameters
    ----------
    tickers : List[str]
        List of ticker symbols
    years_history : int
        Number of years of historical data
    max_na_ratio : float
        Maximum NA ratio allowed per column
    zscore_threshold : float
        Z-score threshold for outlier detection
    outlier_method : str
        Method for handling outliers

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, List[str]]
        Cleaned prices, returns, and list of valid tickers
    """
    # Download data
    prices = download_data(tickers, years_history=years_history)

    # Remove missing data
    prices = remove_missing_data(prices, max_na_ratio=max_na_ratio)

    # Compute returns
    returns = compute_returns(prices)

    # Remove outliers
    prices_aligned = prices.loc[returns.index]
    prices_clean, returns_clean = remove_outliers(
        prices_aligned,
        returns,
        zscore_threshold=zscore_threshold,
        method=outlier_method
    )

    valid_tickers = prices_clean.columns.tolist()

    print(f"\nFinal dataset:")
    print(f"  Tickers: {valid_tickers}")
    print(f"  Date range: {prices_clean.index[0]} to {prices_clean.index[-1]}")
    print(f"  Trading days: {len(prices_clean)}")

    return prices_clean, returns_clean, valid_tickers


def get_annualized_statistics(returns: pd.DataFrame, trading_days: int = 252) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Compute annualized mean returns and covariance matrix.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns
    trading_days : int
        Number of trading days per year

    Returns
    -------
    Tuple[pd.Series, pd.DataFrame]
        Annualized mean returns and covariance matrix
    """
    mean_returns = returns.mean() * trading_days
    cov_matrix = returns.cov() * trading_days

    return mean_returns, cov_matrix


if __name__ == "__main__":
    # Test the data loader
    tickers = [
        # Thai Export
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        # Thai Domestic
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        # Global
        'WDC', 'THD',
        # Fixed Income
        'LEMB', 'VWOB', 'EMLC',
        # FX
        'THB=X'
    ]

    prices, returns, valid_tickers = load_and_clean_data(tickers, years_history=10)
    mean_ret, cov = get_annualized_statistics(returns)

    print("\nAnnualized Returns:")
    print(mean_ret)
    print("\nAnnualized Covariance Matrix:")
    print(cov)
