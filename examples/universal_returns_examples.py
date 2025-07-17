"""
Universal Returns Examples
=========================

This file demonstrates how to use the new generalized compute_returns functions
for different scenarios. Perfect for theoretical understanding.

Author: Fatima Ezzahra Jabiri
Date: 2025-07-14
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import pandas as pd
import pickle
from shared.data_loader import (
    convert_universal_to_legacy, 
    compute_returns_universal,
    compute_returns  # Original function
)


def example_1_single_asset_conversion():
    """
    Example 1: Convert universal format to legacy format for single asset
    
    This shows how the bridge function works mathematically.
    """
    print("📊 Example 1: Single Asset Conversion")
    print("-" * 40)
    
    # Load universal format data
    with open('../data/raw/fallback_cache/SPY_IWM_EFA_EEM_cache.pkl', 'rb') as f:
        universal_data = pickle.load(f)
    
    # Extract SPY data for 2020-2023
    spy_universal = universal_data[
        (universal_data['Ticker'] == 'SPY') &
        (universal_data.index >= '2020-01-01') &
        (universal_data.index <= '2023-12-31')
    ]
    
    print(f"Universal format (first 3 rows):")
    print(spy_universal.head(3))
    
    # Convert to legacy format
    spy_legacy = convert_universal_to_legacy(spy_universal, ticker='SPY')
    
    print(f"\nLegacy format (first 3 rows):")
    print(spy_legacy.head(3))
    
    print(f"\nData types available: {spy_universal['Data_Type'].unique()}")
    print(f"Legacy columns: {list(spy_legacy.columns)}")


def example_2_returns_comparison():
    """
    Example 2: Compare returns calculation methods
    
    Shows that both old and new methods give identical results.
    """
    print("\n📈 Example 2: Returns Calculation Comparison")
    print("-" * 45)
    
    # Load data
    with open('../data/raw/fallback_cache/SPY_IWM_EFA_EEM_cache.pkl', 'rb') as f:
        universal_data = pickle.load(f)
    
    spy_universal = universal_data[
        (universal_data['Ticker'] == 'SPY') &
        (universal_data.index >= '2020-01-01') &
        (universal_data.index <= '2023-12-31')
    ]
    
    # Method 1: Old workflow (convert first, then compute)
    spy_legacy = convert_universal_to_legacy(spy_universal, ticker='SPY')
    returns_old = compute_returns(spy_legacy, method='arithmetic', auto_adjust=True)
    
    # Method 2: New workflow (direct from universal)
    returns_new = compute_returns_universal(
        spy_universal, 
        method='arithmetic', 
        use_adjusted=True,
        include_dividends=True
    )
    
    print(f"Old method returns shape: {returns_old.shape}")
    print(f"New method returns shape: {returns_new.shape}")
    print(f"Old method mean return: {returns_old['Monthly Return'].mean():.6f}")
    print(f"New method mean return: {returns_new['Monthly Return'].mean():.6f}")
    print(f"Difference: {abs(returns_old['Monthly Return'].mean() - returns_new['Monthly Return'].mean()):.10f}")
    
    # The difference should be essentially zero (floating point precision)
    if abs(returns_old['Monthly Return'].mean() - returns_new['Monthly Return'].mean()) < 1e-10:
        print("✅ Both methods produce identical results!")
    else:
        print("⚠️  Methods produce different results - check implementation")


def example_3_multi_asset_workflow():
    """
    Example 3: Multi-asset returns calculation
    
    Demonstrates the power of the new universal system for multiple assets.
    """
    print("\n🎯 Example 3: Multi-Asset Returns")
    print("-" * 35)
    
    # Load data
    with open('../data/raw/fallback_cache/SPY_IWM_EFA_EEM_cache.pkl', 'rb') as f:
        universal_data = pickle.load(f)
    
    # Filter for 2020-2023 period
    recent_data = universal_data[
        (universal_data.index >= '2020-01-01') &
        (universal_data.index <= '2023-12-31')
    ]
    
    print(f"Available assets: {recent_data['Ticker'].unique()}")
    
    # Convert to legacy multi-asset format
    multi_legacy = convert_universal_to_legacy(recent_data)
    
    print(f"Multi-asset legacy format shape: {multi_legacy.shape}")
    print(f"Columns (tickers): {list(multi_legacy.columns)}")
    
    # Compute returns for all assets simultaneously
    multi_returns = compute_returns(multi_legacy, method='arithmetic')
    
    print(f"Multi-asset returns shape: {multi_returns.shape}")
    print("\nAnnualized returns by asset:")
    for ticker in multi_returns.columns:
        monthly_mean = multi_returns[ticker].mean()
        annual_return = (1 + monthly_mean)**12 - 1
        monthly_vol = multi_returns[ticker].std()
        annual_vol = monthly_vol * (12**0.5)
        print(f"  {ticker}: {annual_return:.2%} return, {annual_vol:.2%} volatility")


def example_4_practical_workflow():
    """
    Example 4: Practical workflow for research
    
    Shows how you would use this in actual quantitative research.
    """
    print("\n🔬 Example 4: Research Workflow")
    print("-" * 32)
    
    # Step 1: Load your data (universal format)
    with open('../data/raw/fallback_cache/SPY_IWM_EFA_EEM_cache.pkl', 'rb') as f:
        universal_data = pickle.load(f)
    
    # Step 2: Filter for your research period
    research_data = universal_data[
        (universal_data.index >= '2020-01-01') &
        (universal_data.index <= '2023-12-31')
    ]
    
    print(f"Research period: {research_data.index.min().date()} to {research_data.index.max().date()}")
    
    # Step 3: Compute returns for individual assets
    individual_returns = {}
    
    for ticker in research_data['Ticker'].unique():
        ticker_data = research_data[research_data['Ticker'] == ticker]
        
        returns = compute_returns_universal(
            ticker_data,
            method='arithmetic',
            use_adjusted=True,
            include_dividends=True,
            asset_label=ticker
        )
        
        individual_returns[ticker] = returns['Monthly Return']
        
        print(f"{ticker}: {len(returns)} months, {returns['Monthly Return'].mean()*12:.2%} annualized")
    
    # Step 4: Create correlation matrix
    returns_df = pd.DataFrame(individual_returns)
    correlation_matrix = returns_df.corr()
    
    print(f"\nCorrelation Matrix:")
    print(correlation_matrix.round(3))
    
    # Step 5: Ready for portfolio optimization, risk analysis, etc.
    print(f"\n✅ Data ready for:")
    print(f"   • Portfolio optimization")
    print(f"   • Risk modeling") 
    print(f"   • Factor analysis")
    print(f"   • Performance attribution")


if __name__ == "__main__":
    print("🧮 Universal Returns System Examples")
    print("=" * 50)
    
    try:
        example_1_single_asset_conversion()
        example_2_returns_comparison()
        example_3_multi_asset_workflow()
        example_4_practical_workflow()
        
        print("\n" + "=" * 50)
        print("🎉 All examples completed successfully!")
        print("💡 You now understand how to use the generalized returns system")
        
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        print("💡 Make sure you have cached data in data/raw/fallback_cache/")
