"""
Portfolio Optimization Module

This module implements mean-variance portfolio optimization using scipy.
Supports long-only constraint (no short selling).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Tuple, Dict, Optional, List


def portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    """
    Calculate expected portfolio return.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights
    mean_returns : np.ndarray
        Expected returns for each asset

    Returns
    -------
    float
        Expected portfolio return
    """
    return np.dot(weights, mean_returns)


def portfolio_volatility(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """
    Calculate portfolio volatility (standard deviation).

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights
    cov_matrix : np.ndarray
        Covariance matrix of returns

    Returns
    -------
    float
        Portfolio volatility
    """
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))


def negative_sharpe_ratio(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.02
) -> float:
    """
    Calculate negative Sharpe ratio (for minimization).

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights
    mean_returns : np.ndarray
        Expected returns for each asset
    cov_matrix : np.ndarray
        Covariance matrix of returns
    risk_free_rate : float
        Annual risk-free rate

    Returns
    -------
    float
        Negative Sharpe ratio
    """
    p_ret = portfolio_return(weights, mean_returns)
    p_vol = portfolio_volatility(weights, cov_matrix)
    sharpe = (p_ret - risk_free_rate) / p_vol
    return -sharpe


def optimize_max_sharpe(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.02,
    allow_short: bool = False
) -> Tuple[np.ndarray, Dict]:
    """
    Find the portfolio with maximum Sharpe ratio.

    Parameters
    ----------
    mean_returns : np.ndarray
        Expected returns for each asset
    cov_matrix : np.ndarray
        Covariance matrix of returns
    risk_free_rate : float
        Annual risk-free rate
    allow_short : bool
        Whether to allow short selling

    Returns
    -------
    Tuple[np.ndarray, Dict]
        Optimal weights and portfolio metrics
    """
    n_assets = len(mean_returns)
    init_weights = np.ones(n_assets) / n_assets

    # Constraints: weights sum to 1
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]

    # Bounds: no short selling if allow_short is False
    if allow_short:
        bounds = tuple((-1, 1) for _ in range(n_assets))
    else:
        bounds = tuple((0, 1) for _ in range(n_assets))

    result = minimize(
        negative_sharpe_ratio,
        init_weights,
        args=(mean_returns, cov_matrix, risk_free_rate),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-10}
    )

    optimal_weights = result.x

    # Calculate portfolio metrics
    opt_return = portfolio_return(optimal_weights, mean_returns)
    opt_volatility = portfolio_volatility(optimal_weights, cov_matrix)
    opt_sharpe = (opt_return - risk_free_rate) / opt_volatility

    metrics = {
        'return': opt_return,
        'volatility': opt_volatility,
        'sharpe_ratio': opt_sharpe,
        'optimization_success': result.success
    }

    return optimal_weights, metrics


def optimize_min_variance(
    cov_matrix: np.ndarray,
    allow_short: bool = False
) -> Tuple[np.ndarray, Dict]:
    """
    Find the minimum variance portfolio.

    Parameters
    ----------
    cov_matrix : np.ndarray
        Covariance matrix of returns
    allow_short : bool
        Whether to allow short selling

    Returns
    -------
    Tuple[np.ndarray, Dict]
        Optimal weights and portfolio metrics
    """
    n_assets = cov_matrix.shape[0]
    init_weights = np.ones(n_assets) / n_assets

    # Objective: minimize variance
    def portfolio_variance(weights):
        return np.dot(weights.T, np.dot(cov_matrix, weights))

    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]

    if allow_short:
        bounds = tuple((-1, 1) for _ in range(n_assets))
    else:
        bounds = tuple((0, 1) for _ in range(n_assets))

    result = minimize(
        portfolio_variance,
        init_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-10}
    )

    optimal_weights = result.x
    opt_volatility = np.sqrt(portfolio_variance(optimal_weights))

    metrics = {
        'volatility': opt_volatility,
        'optimization_success': result.success
    }

    return optimal_weights, metrics


def optimize_target_return(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    target_return: float,
    allow_short: bool = False
) -> Tuple[np.ndarray, Dict]:
    """
    Find the minimum variance portfolio for a given target return.

    Parameters
    ----------
    mean_returns : np.ndarray
        Expected returns for each asset
    cov_matrix : np.ndarray
        Covariance matrix of returns
    target_return : float
        Target portfolio return
    allow_short : bool
        Whether to allow short selling

    Returns
    -------
    Tuple[np.ndarray, Dict]
        Optimal weights and portfolio metrics
    """
    n_assets = len(mean_returns)
    init_weights = np.ones(n_assets) / n_assets

    def portfolio_variance(weights):
        return np.dot(weights.T, np.dot(cov_matrix, weights))

    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        {'type': 'eq', 'fun': lambda w: portfolio_return(w, mean_returns) - target_return}
    ]

    if allow_short:
        bounds = tuple((-1, 1) for _ in range(n_assets))
    else:
        bounds = tuple((0, 1) for _ in range(n_assets))

    result = minimize(
        portfolio_variance,
        init_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-10}
    )

    optimal_weights = result.x
    opt_volatility = np.sqrt(portfolio_variance(optimal_weights))
    opt_return = portfolio_return(optimal_weights, mean_returns)

    metrics = {
        'return': opt_return,
        'volatility': opt_volatility,
        'target_achieved': abs(opt_return - target_return) < 0.001,
        'optimization_success': result.success
    }

    return optimal_weights, metrics


def compute_efficient_frontier(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    n_points: int = 50,
    allow_short: bool = False
) -> pd.DataFrame:
    """
    Compute the efficient frontier.

    Parameters
    ----------
    mean_returns : np.ndarray
        Expected returns for each asset
    cov_matrix : np.ndarray
        Covariance matrix of returns
    n_points : int
        Number of points on the frontier
    allow_short : bool
        Whether to allow short selling

    Returns
    -------
    pd.DataFrame
        DataFrame with returns, volatilities, and weights for each point
    """
    # Find min variance portfolio to get the minimum return
    min_var_weights, _ = optimize_min_variance(cov_matrix, allow_short)
    min_return = portfolio_return(min_var_weights, mean_returns)

    # Find max return (single asset)
    if allow_short:
        max_return = max(mean_returns) * 1.5
    else:
        max_return = max(mean_returns)

    target_returns = np.linspace(min_return, max_return, n_points)

    frontier_data = []

    for target in target_returns:
        try:
            weights, metrics = optimize_target_return(
                mean_returns, cov_matrix, target, allow_short
            )
            if metrics['optimization_success']:
                frontier_data.append({
                    'return': metrics['return'],
                    'volatility': metrics['volatility'],
                    'weights': weights.tolist()
                })
        except Exception:
            continue

    return pd.DataFrame(frontier_data)


def backtest_portfolio(
    weights: np.ndarray,
    returns: pd.DataFrame,
    initial_value: float = 100.0
) -> pd.DataFrame:
    """
    Backtest a portfolio with given weights.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights
    returns : pd.DataFrame
        Historical returns
    initial_value : float
        Initial portfolio value

    Returns
    -------
    pd.DataFrame
        DataFrame with portfolio values and returns over time
    """
    # Ensure weights align with returns columns
    weights = np.array(weights)

    # Calculate portfolio returns
    portfolio_returns = (returns * weights).sum(axis=1)

    # Calculate cumulative portfolio value
    portfolio_values = initial_value * (1 + portfolio_returns).cumprod()

    # Calculate cumulative returns
    cumulative_returns = (portfolio_values / initial_value) - 1

    backtest_df = pd.DataFrame({
        'portfolio_return': portfolio_returns,
        'portfolio_value': portfolio_values,
        'cumulative_return': cumulative_returns
    })

    return backtest_df


def calculate_backtest_metrics(backtest_df: pd.DataFrame, risk_free_rate: float = 0.02) -> Dict:
    """
    Calculate performance metrics from backtest results.

    Parameters
    ----------
    backtest_df : pd.DataFrame
        Backtest results from backtest_portfolio
    risk_free_rate : float
        Annual risk-free rate

    Returns
    -------
    Dict
        Dictionary of performance metrics
    """
    returns = backtest_df['portfolio_return']
    values = backtest_df['portfolio_value']

    # Annualized return
    total_days = len(returns)
    total_return = values.iloc[-1] / values.iloc[0] - 1
    annualized_return = (1 + total_return) ** (252 / total_days) - 1

    # Annualized volatility
    annualized_vol = returns.std() * np.sqrt(252)

    # Sharpe ratio
    daily_rf = risk_free_rate / 252
    excess_returns = returns - daily_rf
    sharpe = np.sqrt(252) * excess_returns.mean() / returns.std() if returns.std() > 0 else 0

    # Maximum drawdown
    rolling_max = values.expanding().max()
    drawdowns = (values - rolling_max) / rolling_max
    max_drawdown = drawdowns.min()

    # Sortino ratio
    downside_returns = returns[returns < 0]
    downside_std = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
    sortino = (annualized_return - risk_free_rate) / downside_std if downside_std > 0 else 0

    metrics = {
        'total_return': float(total_return),
        'annualized_return': float(annualized_return),
        'annualized_volatility': float(annualized_vol),
        'sharpe_ratio': float(sharpe),
        'sortino_ratio': float(sortino),
        'max_drawdown': float(max_drawdown),
        'trading_days': int(total_days)
    }

    return metrics


def run_optimization(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    returns: pd.DataFrame,
    risk_free_rate: float = 0.02,
    allow_short: bool = False
) -> Dict:
    """
    Run complete portfolio optimization workflow.

    Parameters
    ----------
    mean_returns : pd.Series
        Annualized mean returns
    cov_matrix : pd.DataFrame
        Annualized covariance matrix
    returns : pd.DataFrame
        Historical daily returns for backtesting
    risk_free_rate : float
        Annual risk-free rate
    allow_short : bool
        Whether to allow short selling

    Returns
    -------
    Dict
        Complete optimization results including weights, metrics, and backtest
    """
    tickers = mean_returns.index.tolist()
    mean_returns_arr = mean_returns.values
    cov_matrix_arr = cov_matrix.values

    # Optimize for maximum Sharpe ratio
    optimal_weights, opt_metrics = optimize_max_sharpe(
        mean_returns_arr,
        cov_matrix_arr,
        risk_free_rate,
        allow_short
    )

    # Create weights dictionary
    weights_dict = {ticker: float(w) for ticker, w in zip(tickers, optimal_weights)}

    # Backtest the optimal portfolio
    backtest_df = backtest_portfolio(optimal_weights, returns)
    backtest_metrics = calculate_backtest_metrics(backtest_df, risk_free_rate)

    # Get time series data
    backtest_returns_series = backtest_df['cumulative_return'].tolist()
    backtest_dates = [str(d.date()) for d in backtest_df.index]

    results = {
        'optimal_weights': weights_dict,
        'expected_annual_return': float(opt_metrics['return']),
        'expected_annual_volatility': float(opt_metrics['volatility']),
        'expected_sharpe_ratio': float(opt_metrics['sharpe_ratio']),
        'backtest_metrics': backtest_metrics,
        'backtest_cumulative_returns': backtest_returns_series,
        'backtest_dates': backtest_dates,
        'optimization_success': opt_metrics['optimization_success']
    }

    return results


if __name__ == "__main__":
    # Test with sample data
    np.random.seed(42)

    # Generate sample returns
    n_assets = 5
    n_days = 252 * 10
    tickers = ['A', 'B', 'C', 'D', 'E']

    mean_ret = np.array([0.08, 0.10, 0.12, 0.07, 0.09])
    daily_mean = mean_ret / 252

    # Generate random correlation matrix
    random_cov = np.random.randn(n_assets, n_assets)
    sample_cov = np.dot(random_cov, random_cov.T) / 100

    # Generate returns
    returns = np.random.multivariate_normal(daily_mean, sample_cov / 252, n_days)
    returns_df = pd.DataFrame(returns, columns=tickers)

    # Annualize
    ann_mean = returns_df.mean() * 252
    ann_cov = returns_df.cov() * 252

    print("Testing optimization...")
    results = run_optimization(ann_mean, ann_cov, returns_df, allow_short=False)

    print("\nOptimal Weights:")
    for ticker, weight in results['optimal_weights'].items():
        print(f"  {ticker}: {weight:.4f}")

    print(f"\nExpected Annual Return: {results['expected_annual_return']:.4f}")
    print(f"Expected Annual Volatility: {results['expected_annual_volatility']:.4f}")
    print(f"Expected Sharpe Ratio: {results['expected_sharpe_ratio']:.4f}")

    print("\nBacktest Metrics:")
    for key, val in results['backtest_metrics'].items():
        print(f"  {key}: {val:.4f}")
