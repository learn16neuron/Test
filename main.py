"""
Main Runner for Portfolio Optimization with Stress Testing

This module orchestrates the complete workflow:
1. Load and clean historical data from Yahoo Finance
2. Run mean-variance portfolio optimization
3. Backtest optimal portfolio on historical data
4. Simulate stress scenario (Trump tariffs on Thai assets)
5. Output results to JSON
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional

from data_loader import (
    load_and_clean_data,
    get_annualized_statistics
)
from portfolio_optimization import (
    run_optimization,
    backtest_portfolio,
    calculate_backtest_metrics
)
from scenario_modeling import (
    create_trump_tariff_scenario,
    create_custom_scenario,
    simulate_portfolio_stress,
    StressScenario
)


# Default configuration
DEFAULT_TICKERS = [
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

DEFAULT_THAI_TICKERS = [
    # Thai Export
    'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
    # Thai Domestic
    'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
    # Thai ETF
    'THD',
    # Thai FX
    'THB=X'
]


def run_portfolio_analysis(
    tickers: List[str] = None,
    years_history: int = 10,
    forward_horizon_days: int = 252,
    risk_free_rate: float = 0.02,
    allow_short: bool = False,
    stress_scenario: StressScenario = None,
    n_simulations: int = 1000,
    output_file: str = 'portfolio_results.json',
    seed: Optional[int] = 42
) -> Dict:
    """
    Run complete portfolio analysis with optimization and stress testing.

    Parameters
    ----------
    tickers : List[str], optional
        List of ticker symbols (default: DEFAULT_TICKERS)
    years_history : int
        Years of historical data (default: 10)
    forward_horizon_days : int
        Forward-looking simulation horizon in days (default: 252 = 1 year)
    risk_free_rate : float
        Annual risk-free rate (default: 0.02)
    allow_short : bool
        Allow short selling (default: False)
    stress_scenario : StressScenario, optional
        Custom stress scenario (default: Trump tariff scenario)
    n_simulations : int
        Number of Monte Carlo simulations (default: 1000)
    output_file : str
        Output JSON file path
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    Dict
        Complete analysis results
    """
    if tickers is None:
        tickers = DEFAULT_TICKERS

    print("=" * 60)
    print("Portfolio Optimization with Stress Testing")
    print("=" * 60)

    # ===== Step 1: Load and Clean Data =====
    print("\n[Step 1] Loading and cleaning historical data...")

    try:
        prices, returns, valid_tickers = load_and_clean_data(
            tickers,
            years_history=years_history,
            max_na_ratio=0.1,
            zscore_threshold=5.0,
            outlier_method='winsorize'
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        raise

    # Get annualized statistics
    mean_returns, cov_matrix = get_annualized_statistics(returns)
    volatilities = pd.Series(np.sqrt(np.diag(cov_matrix)), index=cov_matrix.index)

    print(f"\nData Summary:")
    print(f"  Valid tickers: {len(valid_tickers)}")
    print(f"  Date range: {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"  Trading days: {len(prices)}")

    # ===== Step 2: Portfolio Optimization =====
    print("\n[Step 2] Running mean-variance optimization...")

    optimization_results = run_optimization(
        mean_returns,
        cov_matrix,
        returns,
        risk_free_rate=risk_free_rate,
        allow_short=allow_short
    )

    print(f"\nOptimization Results:")
    print(f"  Expected Annual Return: {optimization_results['expected_annual_return']:.2%}")
    print(f"  Expected Annual Volatility: {optimization_results['expected_annual_volatility']:.2%}")
    print(f"  Expected Sharpe Ratio: {optimization_results['expected_sharpe_ratio']:.3f}")

    print(f"\nOptimal Weights:")
    weights_sorted = sorted(
        optimization_results['optimal_weights'].items(),
        key=lambda x: x[1],
        reverse=True
    )
    for ticker, weight in weights_sorted:
        if weight > 0.001:  # Only show non-trivial weights
            print(f"  {ticker}: {weight:.2%}")

    # ===== Step 3: Stress Scenario Simulation =====
    print("\n[Step 3] Running stress scenario simulation...")

    # Create default Trump tariff scenario if not provided
    if stress_scenario is None:
        # Filter Thai tickers to only those in valid_tickers
        thai_affected = [t for t in DEFAULT_THAI_TICKERS if t in valid_tickers]
        stress_scenario = create_trump_tariff_scenario(
            thai_tickers=thai_affected,
            expected_drop_mean=0.10,
            expected_drop_std=0.02,
            volatility_increase=0.10,
            duration_days=forward_horizon_days
        )

    # Get latest prices for simulation starting point
    latest_prices = prices.iloc[-1]

    # Simulate stress scenario
    stress_results = simulate_portfolio_stress(
        weights=optimization_results['optimal_weights'],
        initial_prices=latest_prices,
        mean_returns=mean_returns,
        volatilities=volatilities,
        scenario=stress_scenario,
        n_simulations=n_simulations,
        seed=seed
    )

    print(f"\nStress Scenario: {stress_results['scenario_name']}")
    print(f"  Affected assets: {len(stress_results['affected_tickers'])}")
    print(f"  Simulation period: {stress_results['scenario_parameters']['duration_days']} days")
    print(f"  Number of simulations: {stress_results['n_simulations']}")

    print(f"\nPortfolio Stress Statistics:")
    stats = stress_results['portfolio_statistics']
    print(f"  Mean Return: {stats['mean_return']:.2%}")
    print(f"  Median Return: {stats['median_return']:.2%}")
    print(f"  Volatility: {stats['std_return']:.2%}")
    print(f"  VaR (5%): {stats['var_5']:.2%}")
    print(f"  CVaR (5%): {stats['cvar_5']:.2%}")
    print(f"  Prob. Negative Return: {stats['prob_negative']:.1%}")
    print(f"  Prob. Loss > 10%: {stats['prob_loss_10pct']:.1%}")

    # ===== Compile Final Results =====
    print("\n[Step 4] Compiling results...")

    # Prepare final output
    final_results = {
        'metadata': {
            'analysis_date': datetime.now().isoformat(),
            'historical_years': years_history,
            'forward_horizon_days': forward_horizon_days,
            'risk_free_rate': risk_free_rate,
            'allow_short_selling': allow_short,
            'n_simulations': n_simulations,
            'valid_tickers': valid_tickers
        },
        'optimization': {
            'optimal_weights': optimization_results['optimal_weights'],
            'expected_annual_return': optimization_results['expected_annual_return'],
            'expected_annual_volatility': optimization_results['expected_annual_volatility'],
            'expected_sharpe_ratio': optimization_results['expected_sharpe_ratio'],
            'optimization_success': optimization_results['optimization_success']
        },
        'historical_backtest': {
            'metrics': optimization_results['backtest_metrics'],
            'cumulative_returns': optimization_results['backtest_cumulative_returns'],
            'dates': optimization_results['backtest_dates']
        },
        'stress_scenario': {
            'scenario_name': stress_results['scenario_name'],
            'affected_tickers': stress_results['affected_tickers'],
            'parameters': stress_results['scenario_parameters'],
            'portfolio_statistics': stress_results['portfolio_statistics'],
            'asset_statistics': stress_results['asset_statistics'],
            'simulation_paths': stress_results['simulation_paths'],
            'all_returns_distribution': {
                'percentiles': {
                    '1': float(np.percentile(stress_results['all_portfolio_returns'], 1)),
                    '5': float(np.percentile(stress_results['all_portfolio_returns'], 5)),
                    '10': float(np.percentile(stress_results['all_portfolio_returns'], 10)),
                    '25': float(np.percentile(stress_results['all_portfolio_returns'], 25)),
                    '50': float(np.percentile(stress_results['all_portfolio_returns'], 50)),
                    '75': float(np.percentile(stress_results['all_portfolio_returns'], 75)),
                    '90': float(np.percentile(stress_results['all_portfolio_returns'], 90)),
                    '95': float(np.percentile(stress_results['all_portfolio_returns'], 95)),
                    '99': float(np.percentile(stress_results['all_portfolio_returns'], 99))
                }
            }
        },
        'asset_statistics': {
            ticker: {
                'annualized_return': float(mean_returns[ticker]),
                'annualized_volatility': float(volatilities[ticker])
            }
            for ticker in valid_tickers
        }
    }

    # ===== Save to JSON =====
    print(f"\n[Step 5] Saving results to {output_file}...")

    with open(output_file, 'w') as f:
        json.dump(final_results, f, indent=2)

    print(f"\nResults saved successfully!")
    print("=" * 60)

    return final_results


def run_custom_analysis(
    tickers: List[str],
    thai_tickers: List[str],
    years_history: int = 10,
    forward_horizon_days: int = 252,
    stress_drop_mean: float = 0.10,
    stress_drop_std: float = 0.02,
    stress_volatility_increase: float = 0.10,
    stress_start_date: Optional[str] = None,
    n_simulations: int = 1000,
    output_file: str = 'portfolio_results.json',
    seed: Optional[int] = 42
) -> Dict:
    """
    Run portfolio analysis with custom stress scenario parameters.

    Parameters
    ----------
    tickers : List[str]
        Universe of tickers to consider
    thai_tickers : List[str]
        Subset of Thai-related tickers for stress scenario
    years_history : int
        Years of historical data
    forward_horizon_days : int
        Forward-looking horizon in days
    stress_drop_mean : float
        Mean drop for affected assets
    stress_drop_std : float
        Standard deviation of drop
    stress_volatility_increase : float
        Volatility increase factor
    stress_start_date : str, optional
        Start date for stress scenario
    n_simulations : int
        Number of Monte Carlo simulations
    output_file : str
        Output JSON file path
    seed : int, optional
        Random seed

    Returns
    -------
    Dict
        Complete analysis results
    """
    # Create custom stress scenario
    scenario = create_custom_scenario(
        name="Custom Tariff Impact Scenario",
        affected_tickers=thai_tickers,
        expected_drop_mean=stress_drop_mean,
        expected_drop_std=stress_drop_std,
        volatility_increase=stress_volatility_increase,
        start_date=stress_start_date,
        duration_days=forward_horizon_days
    )

    return run_portfolio_analysis(
        tickers=tickers,
        years_history=years_history,
        forward_horizon_days=forward_horizon_days,
        stress_scenario=scenario,
        n_simulations=n_simulations,
        output_file=output_file,
        seed=seed
    )


if __name__ == "__main__":
    # Run default analysis
    results = run_portfolio_analysis(
        tickers=DEFAULT_TICKERS,
        years_history=10,
        forward_horizon_days=252,  # 1 year forward
        risk_free_rate=0.02,
        allow_short=False,
        n_simulations=1000,
        output_file='portfolio_results.json',
        seed=42
    )

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print("\nOptimal Portfolio Weights (>1%):")
    for ticker, weight in sorted(
        results['optimization']['optimal_weights'].items(),
        key=lambda x: x[1],
        reverse=True
    ):
        if weight > 0.01:
            print(f"  {ticker}: {weight:.2%}")

    print(f"\nHistorical Backtest Performance:")
    metrics = results['historical_backtest']['metrics']
    print(f"  Total Return: {metrics['total_return']:.2%}")
    print(f"  Annualized Return: {metrics['annualized_return']:.2%}")
    print(f"  Annualized Volatility: {metrics['annualized_volatility']:.2%}")
    print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
    print(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")

    print(f"\nStress Scenario Forward-Looking Performance:")
    stress_stats = results['stress_scenario']['portfolio_statistics']
    print(f"  Mean Return: {stress_stats['mean_return']:.2%}")
    print(f"  Median Return: {stress_stats['median_return']:.2%}")
    print(f"  VaR (5%): {stress_stats['var_5']:.2%}")
    print(f"  CVaR (5%): {stress_stats['cvar_5']:.2%}")
    print(f"  Probability of Negative Return: {stress_stats['prob_negative']:.1%}")
