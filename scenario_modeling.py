"""
Scenario Modeling Module

This module implements stress testing scenarios with customizable parameters.
Uses Geometric Brownian Motion (GBM) for forward-looking simulations.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta


@dataclass
class StressScenario:
    """
    Configurable stress scenario parameters.

    Attributes
    ----------
    name : str
        Name of the stress scenario
    affected_tickers : List[str]
        List of tickers affected by the stress scenario
    expected_drop_mean : float
        Mean expected drop for affected assets (e.g., 0.10 for 10% drop)
    expected_drop_std : float
        Standard deviation of expected drop (e.g., 0.02 for ±2%)
    volatility_increase : float
        Factor to increase volatility (e.g., 0.10 for 10% increase)
    start_date : Optional[str]
        Start date of stress scenario (YYYY-MM-DD format)
    duration_days : int
        Duration of stress scenario in trading days
    """
    name: str
    affected_tickers: List[str]
    expected_drop_mean: float = 0.10
    expected_drop_std: float = 0.02
    volatility_increase: float = 0.10
    start_date: Optional[str] = None
    duration_days: int = 252  # 1 year by default


def create_trump_tariff_scenario(
    thai_tickers: List[str] = None,
    expected_drop_mean: float = 0.10,
    expected_drop_std: float = 0.02,
    volatility_increase: float = 0.10,
    start_date: Optional[str] = None,
    duration_days: int = 252
) -> StressScenario:
    """
    Create a Trump tariff stress scenario for Thai assets.

    Parameters
    ----------
    thai_tickers : List[str], optional
        List of Thai-related tickers. If None, uses default list
    expected_drop_mean : float
        Mean expected drop (default 10%)
    expected_drop_std : float
        Standard deviation of drop (default 2%)
    volatility_increase : float
        Volatility increase factor (default 10%)
    start_date : str, optional
        Start date (defaults to today)
    duration_days : int
        Duration in trading days (default 252 = 1 year)

    Returns
    -------
    StressScenario
        Configured stress scenario
    """
    if thai_tickers is None:
        # Default Thai-related assets
        thai_tickers = [
            # Thai Export
            'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
            # Thai Domestic
            'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
            # Thai ETF
            'THD',
            # Thai FX
            'THB=X'
        ]

    if start_date is None:
        start_date = datetime.today().strftime('%Y-%m-%d')

    return StressScenario(
        name="Trump Tariff Impact on Thai Assets",
        affected_tickers=thai_tickers,
        expected_drop_mean=expected_drop_mean,
        expected_drop_std=expected_drop_std,
        volatility_increase=volatility_increase,
        start_date=start_date,
        duration_days=duration_days
    )


def simulate_gbm(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    dt: float,
    n_simulations: int = 1000,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Simulate Geometric Brownian Motion paths.

    dS = mu * S * dt + sigma * S * dW

    Parameters
    ----------
    S0 : float
        Initial price
    mu : float
        Drift (annualized expected return)
    sigma : float
        Volatility (annualized)
    T : float
        Time horizon in years
    dt : float
        Time step in years (e.g., 1/252 for daily)
    n_simulations : int
        Number of Monte Carlo simulations
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    np.ndarray
        Array of shape (n_steps, n_simulations) with simulated prices
    """
    if seed is not None:
        np.random.seed(seed)

    n_steps = int(T / dt)

    # Generate random shocks
    dW = np.random.normal(0, np.sqrt(dt), (n_steps, n_simulations))

    # Initialize price array
    S = np.zeros((n_steps + 1, n_simulations))
    S[0] = S0

    # Simulate paths
    for t in range(1, n_steps + 1):
        S[t] = S[t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * dW[t-1])

    return S


def apply_initial_shock(
    initial_prices: pd.Series,
    affected_tickers: List[str],
    drop_mean: float,
    drop_std: float,
    seed: Optional[int] = None
) -> pd.Series:
    """
    Apply initial shock to affected assets.

    Parameters
    ----------
    initial_prices : pd.Series
        Initial prices for all assets
    affected_tickers : List[str]
        Tickers to apply shock to
    drop_mean : float
        Mean drop percentage
    drop_std : float
        Standard deviation of drop
    seed : int, optional
        Random seed

    Returns
    -------
    pd.Series
        Shocked prices
    """
    if seed is not None:
        np.random.seed(seed)

    shocked_prices = initial_prices.copy()

    for ticker in affected_tickers:
        if ticker in shocked_prices.index:
            # Sample drop from normal distribution
            drop = np.random.normal(drop_mean, drop_std)
            drop = max(0, min(drop, 1))  # Clip to [0, 1]
            shocked_prices[ticker] *= (1 - drop)

    return shocked_prices


def simulate_stress_scenario(
    initial_prices: pd.Series,
    mean_returns: pd.Series,
    volatilities: pd.Series,
    scenario: StressScenario,
    n_simulations: int = 1000,
    trading_days_per_year: int = 252,
    seed: Optional[int] = None
) -> Dict:
    """
    Simulate forward-looking stress scenario using GBM.

    Parameters
    ----------
    initial_prices : pd.Series
        Current prices for all assets
    mean_returns : pd.Series
        Annualized mean returns (drift)
    volatilities : pd.Series
        Annualized volatilities
    scenario : StressScenario
        Stress scenario configuration
    n_simulations : int
        Number of Monte Carlo simulations
    trading_days_per_year : int
        Number of trading days per year
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    Dict
        Simulation results including paths and statistics
    """
    if seed is not None:
        np.random.seed(seed)

    tickers = initial_prices.index.tolist()
    n_assets = len(tickers)
    duration_years = scenario.duration_days / trading_days_per_year
    dt = 1 / trading_days_per_year

    # Apply initial shock to affected assets
    shocked_prices = apply_initial_shock(
        initial_prices,
        scenario.affected_tickers,
        scenario.expected_drop_mean,
        scenario.expected_drop_std,
        seed=seed
    )

    # Adjust volatilities for affected assets
    adjusted_volatilities = volatilities.copy()
    for ticker in scenario.affected_tickers:
        if ticker in adjusted_volatilities.index:
            adjusted_volatilities[ticker] *= (1 + scenario.volatility_increase)

    # Simulate GBM paths for each asset
    simulated_paths = {}
    final_prices = {}
    simulation_returns = {}

    for ticker in tickers:
        S0 = shocked_prices[ticker]
        mu = mean_returns[ticker]
        sigma = adjusted_volatilities[ticker]

        paths = simulate_gbm(
            S0=S0,
            mu=mu,
            sigma=sigma,
            T=duration_years,
            dt=dt,
            n_simulations=n_simulations,
            seed=None  # Don't reset seed for each asset
        )

        simulated_paths[ticker] = paths
        final_prices[ticker] = paths[-1, :]  # Final prices across simulations

        # Calculate returns from initial (pre-shock) to final
        initial_price = initial_prices[ticker]
        simulation_returns[ticker] = (paths[-1, :] / initial_price) - 1

    # Calculate summary statistics
    results = {
        'scenario_name': scenario.name,
        'affected_tickers': scenario.affected_tickers,
        'duration_days': scenario.duration_days,
        'n_simulations': n_simulations,
        'initial_prices': initial_prices.to_dict(),
        'shocked_prices': shocked_prices.to_dict(),
        'adjusted_volatilities': adjusted_volatilities.to_dict(),
        'simulated_paths': simulated_paths,
        'final_prices': final_prices,
        'simulation_returns': simulation_returns,
        'statistics': {}
    }

    # Calculate statistics for each asset
    for ticker in tickers:
        returns = simulation_returns[ticker]
        results['statistics'][ticker] = {
            'mean_return': float(np.mean(returns)),
            'median_return': float(np.median(returns)),
            'std_return': float(np.std(returns)),
            'var_5': float(np.percentile(returns, 5)),
            'var_1': float(np.percentile(returns, 1)),
            'cvar_5': float(np.mean(returns[returns <= np.percentile(returns, 5)])),
            'max_return': float(np.max(returns)),
            'min_return': float(np.min(returns)),
            'prob_negative': float(np.mean(returns < 0)),
            'initial_shock': float((shocked_prices[ticker] / initial_prices[ticker]) - 1)
        }

    return results


def simulate_portfolio_stress(
    weights: Dict[str, float],
    initial_prices: pd.Series,
    mean_returns: pd.Series,
    volatilities: pd.Series,
    scenario: StressScenario,
    n_simulations: int = 1000,
    trading_days_per_year: int = 252,
    seed: Optional[int] = None
) -> Dict:
    """
    Simulate portfolio performance under stress scenario.

    Parameters
    ----------
    weights : Dict[str, float]
        Portfolio weights
    initial_prices : pd.Series
        Current prices for all assets
    mean_returns : pd.Series
        Annualized mean returns
    volatilities : pd.Series
        Annualized volatilities
    scenario : StressScenario
        Stress scenario configuration
    n_simulations : int
        Number of Monte Carlo simulations
    trading_days_per_year : int
        Trading days per year
    seed : int, optional
        Random seed

    Returns
    -------
    Dict
        Portfolio simulation results
    """
    # First simulate individual assets
    asset_results = simulate_stress_scenario(
        initial_prices,
        mean_returns,
        volatilities,
        scenario,
        n_simulations,
        trading_days_per_year,
        seed
    )

    tickers = list(weights.keys())
    weights_arr = np.array([weights[t] for t in tickers])

    # Calculate portfolio returns from individual asset returns
    portfolio_returns = np.zeros(n_simulations)

    for i, ticker in enumerate(tickers):
        if ticker in asset_results['simulation_returns']:
            portfolio_returns += weights_arr[i] * asset_results['simulation_returns'][ticker]

    # Calculate portfolio statistics
    portfolio_stats = {
        'mean_return': float(np.mean(portfolio_returns)),
        'median_return': float(np.median(portfolio_returns)),
        'std_return': float(np.std(portfolio_returns)),
        'var_5': float(np.percentile(portfolio_returns, 5)),
        'var_1': float(np.percentile(portfolio_returns, 1)),
        'cvar_5': float(np.mean(portfolio_returns[portfolio_returns <= np.percentile(portfolio_returns, 5)])),
        'max_return': float(np.max(portfolio_returns)),
        'min_return': float(np.min(portfolio_returns)),
        'prob_negative': float(np.mean(portfolio_returns < 0)),
        'prob_loss_10pct': float(np.mean(portfolio_returns < -0.10)),
        'prob_loss_20pct': float(np.mean(portfolio_returns < -0.20))
    }

    # Create path for average portfolio simulation
    n_steps = scenario.duration_days + 1
    portfolio_paths = np.zeros((n_steps, n_simulations))

    for i, ticker in enumerate(tickers):
        if ticker in asset_results['simulated_paths']:
            paths = asset_results['simulated_paths'][ticker]
            # Normalize to returns relative to initial
            initial_price = initial_prices[ticker]
            normalized_paths = paths / initial_price
            portfolio_paths += weights_arr[i] * normalized_paths

    # Convert to returns
    portfolio_paths = portfolio_paths - 1

    # Generate dates for the simulation period
    if scenario.start_date:
        start = datetime.strptime(scenario.start_date, '%Y-%m-%d')
    else:
        start = datetime.today()

    dates = []
    current = start
    for _ in range(n_steps):
        dates.append(current.strftime('%Y-%m-%d'))
        current += timedelta(days=1)
        # Skip weekends
        while current.weekday() >= 5:
            current += timedelta(days=1)

    # Calculate path statistics
    path_mean = np.mean(portfolio_paths, axis=1).tolist()
    path_5th = np.percentile(portfolio_paths, 5, axis=1).tolist()
    path_25th = np.percentile(portfolio_paths, 25, axis=1).tolist()
    path_median = np.percentile(portfolio_paths, 50, axis=1).tolist()
    path_75th = np.percentile(portfolio_paths, 75, axis=1).tolist()
    path_95th = np.percentile(portfolio_paths, 95, axis=1).tolist()

    results = {
        'scenario_name': scenario.name,
        'portfolio_weights': weights,
        'affected_tickers': scenario.affected_tickers,
        'scenario_parameters': {
            'expected_drop_mean': scenario.expected_drop_mean,
            'expected_drop_std': scenario.expected_drop_std,
            'volatility_increase': scenario.volatility_increase,
            'duration_days': scenario.duration_days
        },
        'portfolio_statistics': portfolio_stats,
        'asset_statistics': asset_results['statistics'],
        'simulation_paths': {
            'dates': dates[:len(path_mean)],
            'mean': path_mean,
            'percentile_5': path_5th,
            'percentile_25': path_25th,
            'median': path_median,
            'percentile_75': path_75th,
            'percentile_95': path_95th
        },
        'n_simulations': n_simulations,
        'all_portfolio_returns': portfolio_returns.tolist()
    }

    return results


def create_custom_scenario(
    name: str,
    affected_tickers: List[str],
    expected_drop_mean: float,
    expected_drop_std: float,
    volatility_increase: float,
    start_date: Optional[str] = None,
    duration_days: int = 252
) -> StressScenario:
    """
    Create a custom stress scenario.

    Parameters
    ----------
    name : str
        Name of the scenario
    affected_tickers : List[str]
        Tickers affected by the scenario
    expected_drop_mean : float
        Mean expected drop
    expected_drop_std : float
        Standard deviation of drop
    volatility_increase : float
        Volatility increase factor
    start_date : str, optional
        Start date (YYYY-MM-DD)
    duration_days : int
        Duration in trading days

    Returns
    -------
    StressScenario
        Configured scenario
    """
    if start_date is None:
        start_date = datetime.today().strftime('%Y-%m-%d')

    return StressScenario(
        name=name,
        affected_tickers=affected_tickers,
        expected_drop_mean=expected_drop_mean,
        expected_drop_std=expected_drop_std,
        volatility_increase=volatility_increase,
        start_date=start_date,
        duration_days=duration_days
    )


if __name__ == "__main__":
    # Test the scenario modeling
    np.random.seed(42)

    # Sample data
    tickers = ['DELTA.BK', 'CPALL.BK', 'WDC', 'LEMB']
    initial_prices = pd.Series([100, 80, 50, 25], index=tickers)
    mean_returns = pd.Series([0.08, 0.10, 0.12, 0.04], index=tickers)
    volatilities = pd.Series([0.25, 0.20, 0.30, 0.10], index=tickers)

    # Create Trump tariff scenario
    scenario = create_trump_tariff_scenario(
        thai_tickers=['DELTA.BK', 'CPALL.BK'],
        expected_drop_mean=0.10,
        expected_drop_std=0.02,
        volatility_increase=0.10,
        duration_days=252
    )

    # Sample weights
    weights = {'DELTA.BK': 0.25, 'CPALL.BK': 0.25, 'WDC': 0.30, 'LEMB': 0.20}

    # Run simulation
    results = simulate_portfolio_stress(
        weights,
        initial_prices,
        mean_returns,
        volatilities,
        scenario,
        n_simulations=1000,
        seed=42
    )

    print(f"Scenario: {results['scenario_name']}")
    print(f"\nPortfolio Statistics:")
    for key, val in results['portfolio_statistics'].items():
        print(f"  {key}: {val:.4f}")

    print(f"\nAsset Statistics:")
    for ticker, stats in results['asset_statistics'].items():
        print(f"\n  {ticker}:")
        print(f"    Mean return: {stats['mean_return']:.4f}")
        print(f"    Initial shock: {stats['initial_shock']:.4f}")
        print(f"    VaR 5%: {stats['var_5']:.4f}")
