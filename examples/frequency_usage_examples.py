"""
frequency_usage_examples.py

🛡️  SAFE EXAMPLES: Uses isolated cache directory to protect production cache

Practical examples demonstrating multi-frequency caching capabilities.
These examples can be run when Yahoo Finance API access is available.

SAFETY FEATURES:
- Uses separate examples cache directory (./cache_examples/)
- Production fallback cache remains completely untouched
- Automatic cleanup option after running examples
- Clear warnings and confirmations before execution

Author: Fatima Ezzahra Jabiri
Created: 2025-07-16
Updated: 2025-07-17 (Added safety protections)
"""

import sys
import os
import pandas as pd
import numpy as np
import tempfile
import shutil

# Add src to path BEFORE importing from shared
# Use absolute path to ensure it works regardless of execution context
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(os.path.dirname(current_dir), 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Now import the fetcher
from shared.universal_yahoo_fetcher import UniversalYahooFetcher

# ⚠️  SAFE EXAMPLES SETUP - Uses separate cache directory to avoid production cache issues
EXAMPLES_CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache_examples")

def create_safe_fetcher():
    """Create a fetcher instance that uses a safe examples cache directory."""
    # Ensure examples cache directory exists
    os.makedirs(EXAMPLES_CACHE_DIR, exist_ok=True)
    
    # Create fetcher with custom cache directory
    fetcher = UniversalYahooFetcher()
    
    # Override the fallback directory to use our safe examples cache
    fetcher.fallback_dir = EXAMPLES_CACHE_DIR
    
    print(f"🛡️  Using safe examples cache: {EXAMPLES_CACHE_DIR}")
    print(f"🚨 Production cache remains untouched!")
    
    return fetcher

def example_1_basic_multi_frequency():
    """Example 1: Basic multi-frequency fetching and caching."""
    print("📊 Example 1: Basic Multi-Frequency Fetching")
    print("=" * 50)
    
    fetcher = create_safe_fetcher()
    
    # Fetch monthly data for a few tickers
    # This will automatically cache daily, weekly, and monthly frequencies
    print("🔄 Fetching monthly data for AAPL, MSFT...")
    
    monthly_data = fetcher.fetch_yahoo_universal(
        tickers=["AAPL", "MSFT"],
        frequency="monthly",
        start_date="2023-01-01",
        end_date="2024-01-01",
        data_types=["adj_close", "dividends"]
    )
    
    print(f"✅ Monthly data shape: {monthly_data.shape}")
    print(f"📅 Date range: {monthly_data.index.min()} to {monthly_data.index.max()}")
    
    # Check what frequencies are now available
    for ticker in ["AAPL", "MSFT"]:
        available = fetcher.get_available_frequencies(ticker)
        print(f"📋 {ticker} frequencies: {available}")
    
    print("\n💡 Behind the scenes:")
    print("   - Fetched daily data from Yahoo Finance")
    print("   - Generated weekly (Friday end-of-week) data")
    print("   - Generated monthly (month-end) data")
    print("   - Cached all three frequencies")
    print("   - Returned only monthly data to user")

def example_2_accessing_different_frequencies():
    """Example 2: Accessing different frequencies from cache."""
    print("\n📊 Example 2: Accessing Different Frequencies")
    print("=" * 50)
    
    fetcher = create_safe_fetcher()
    
    # Load different frequencies for the same ticker
    ticker = "AAPL"
    
    print(f"🔄 Loading different frequencies for {ticker}...")
    
    daily_data = fetcher._load_fallback_cache([ticker], frequency="daily")
    weekly_data = fetcher._load_fallback_cache([ticker], frequency="weekly")
    monthly_data = fetcher._load_fallback_cache([ticker], frequency="monthly")
    
    if all(data is not None for data in [daily_data, weekly_data, monthly_data]):
        print(f"✅ Daily data: {daily_data.shape[0]} records")
        print(f"✅ Weekly data: {weekly_data.shape[0]} records")
        print(f"✅ Monthly data: {monthly_data.shape[0]} records")
        
        # Show data samples
        print(f"\n📈 Monthly data sample:")
        print(monthly_data.head())
        
        # Demonstrate frequency relationships
        ratio_daily_monthly = daily_data.shape[0] / monthly_data.shape[0]
        print(f"\n📊 Daily to Monthly ratio: {ratio_daily_monthly:.1f}:1")
        print("   (Should be approximately 21-22 trading days per month)")
    else:
        print("❌ Some frequency data not available. Run example 1 first.")

def example_3_on_demand_resampling():
    """Example 3: On-demand resampling when frequency is missing."""
    print("\n📊 Example 3: On-Demand Resampling")
    print("=" * 50)
    
    fetcher = create_safe_fetcher()
    
    ticker = "AAPL"
    
    # Simulate missing weekly data by removing it
    cache_dir = fetcher.fallback_dir
    weekly_cache_file = os.path.join(cache_dir, f"{ticker}_weekly_cache.pkl")
    
    if os.path.exists(weekly_cache_file):
        os.remove(weekly_cache_file)
        print(f"🗑️  Removed weekly cache file for {ticker}")
    
    # Now request weekly data - should trigger on-demand resampling
    print(f"🔄 Requesting weekly data for {ticker} (should resample from daily)...")
    
    weekly_data = fetcher._load_fallback_cache([ticker], frequency="weekly")
    
    if weekly_data is not None:
        print(f"✅ Weekly data resampled successfully: {weekly_data.shape[0]} records")
        
        # Check if weekly cache file was recreated
        if os.path.exists(weekly_cache_file):
            print("💾 Weekly cache file automatically recreated for future use")
        
        print(f"\n📈 Resampled weekly data sample:")
        print(weekly_data.head())
    else:
        print("❌ On-demand resampling failed")

def example_4_bulk_operations():
    """Example 4: Bulk operations with multiple tickers."""
    print("\n📊 Example 4: Bulk Operations")
    print("=" * 50)
    
    fetcher = create_safe_fetcher()
    
    # Large batch of tickers
    bulk_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "SPY", "QQQ", "IWM"]
    
    print(f"🔄 Bulk fetching {len(bulk_tickers)} tickers...")
    
    import time
    start_time = time.time()
    
    bulk_data = fetcher.fetch_yahoo_universal(
        tickers=bulk_tickers,
        frequency="monthly",
        start_date="2023-01-01",
        end_date="2024-01-01"
    )
    
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"✅ Bulk fetch completed in {duration:.2f} seconds")
    print(f"📊 Result shape: {bulk_data.shape}")
    
    # Check cache coverage
    print(f"\n📋 Cache coverage check:")
    for ticker in bulk_tickers[:3]:  # Check first 3
        available = fetcher.get_available_frequencies(ticker)
        print(f"   {ticker}: {available}")
    
    # Generate frequency coverage report
    print(f"\n📊 Frequency coverage report:")
    fetcher.frequency_coverage_report(bulk_tickers)

def example_5_cache_management():
    """Example 5: Cache management and reporting."""
    print("\n📊 Example 5: Cache Management")
    print("=" * 50)
    
    fetcher = create_safe_fetcher()
    
    # Generate comprehensive cache report
    print("📊 Cache Report:")
    fetcher.cache_report()
    
    # Get tickers by frequency availability
    print(f"\n📋 Tickers by frequency:")
    daily_tickers = fetcher.get_cached_tickers(frequency="daily")
    weekly_tickers = fetcher.get_cached_tickers(frequency="weekly")
    monthly_tickers = fetcher.get_cached_tickers(frequency="monthly")
    
    print(f"   Daily: {len(daily_tickers)} tickers")
    print(f"   Weekly: {len(weekly_tickers)} tickers")
    print(f"   Monthly: {len(monthly_tickers)} tickers")
    
    # Get tickers by asset type AND frequency
    us_equity_daily = fetcher.get_cached_tickers(asset_type="us_equity", frequency="daily")
    print(f"   US Equity with Daily: {len(us_equity_daily)} tickers")
    
    # Demonstrate manual resampling
    if daily_tickers:
        ticker = daily_tickers[0]
        print(f"\n🔄 Manual resampling example with {ticker}:")
        
        # Resample from daily to weekly
        weekly_resampled = fetcher.resample_cached_data(ticker, "daily", "weekly")
        if weekly_resampled is not None:
            print(f"✅ Resampled {ticker} from daily to weekly: {weekly_resampled.shape[0]} records")

def example_6_portfolio_optimization_workflow():
    """Example 6: Portfolio optimization workflow with multi-frequency data."""
    print("\n📊 Example 6: Portfolio Optimization Workflow")
    print("=" * 50)
    
    fetcher = create_safe_fetcher()
    
    # Portfolio tickers
    portfolio_tickers = ["SPY", "IWM", "EFA", "EEM", "AGG", "GLD"]
    
    print(f"🔄 Fetching portfolio data for {len(portfolio_tickers)} assets...")
    
    # Fetch monthly data for portfolio optimization
    monthly_data = fetcher.fetch_yahoo_universal(
        tickers=portfolio_tickers,
        frequency="monthly",
        start_date="2020-01-01",
        end_date="2024-01-01",
        data_types=["adj_close"]
    )
    
    if monthly_data is not None and not monthly_data.empty:
        print(f"✅ Portfolio data fetched: {monthly_data.shape}")
        
        # Convert to returns for MVO
        print(f"\n📈 Converting to returns for MVO analysis...")
        
        # Pivot data to get ticker columns
        adj_close_data = monthly_data[monthly_data['Data_Type'] == 'Adj_Close'].pivot_table(
            values='Value', 
            index=monthly_data.index, 
            columns='Ticker',
            aggfunc='first'
        )
        
        # Calculate returns
        returns = adj_close_data.pct_change().dropna()
        
        print(f"📊 Returns matrix shape: {returns.shape}")
        print(f"📅 Returns date range: {returns.index.min()} to {returns.index.max()}")
        
        # Show correlation matrix
        correlation_matrix = returns.corr()
        print(f"\n📊 Asset correlations:")
        print(correlation_matrix.round(3))
        
        print(f"\n💡 Benefits of multi-frequency caching:")
        print("   - Monthly data readily available for MVO")
        print("   - Daily data cached for VaR calculations")
        print("   - Weekly data available for tactical rebalancing")
        
    else:
        print("❌ Failed to fetch portfolio data")

def example_7_risk_analysis_workflow():
    """Example 7: Risk analysis using different frequencies."""
    print("\n📊 Example 7: Risk Analysis Workflow")
    print("=" * 50)
    
    fetcher = create_safe_fetcher()
    
    ticker = "SPY"
    
    # Load different frequencies for risk analysis
    daily_data = fetcher._load_fallback_cache([ticker], frequency="daily")
    monthly_data = fetcher._load_fallback_cache([ticker], frequency="monthly")
    
    if daily_data is not None and monthly_data is not None:
        # Convert to returns
        daily_returns = daily_data[daily_data['Data_Type'] == 'Adj_Close']['Value'].pct_change().dropna()
        monthly_returns = monthly_data[monthly_data['Data_Type'] == 'Adj_Close']['Value'].pct_change().dropna()
        
        # Calculate different risk metrics
        daily_vol = daily_returns.std() * np.sqrt(252)  # Annualized
        monthly_vol = monthly_returns.std() * np.sqrt(12)  # Annualized
        
        # VaR calculations
        daily_var_95 = daily_returns.quantile(0.05)
        monthly_var_95 = monthly_returns.quantile(0.05)
        
        print(f"📊 Risk Analysis for {ticker}:")
        print(f"   Daily volatility (annualized): {daily_vol:.2%}")
        print(f"   Monthly volatility (annualized): {monthly_vol:.2%}")
        print(f"   Daily VaR (95%): {daily_var_95:.2%}")
        print(f"   Monthly VaR (95%): {monthly_var_95:.2%}")
        
        print(f"\n💡 Multi-frequency benefits:")
        print("   - Daily data: Precise short-term risk metrics")
        print("   - Monthly data: Long-term risk characteristics")
        print("   - Same underlying data, different perspectives")
        
    else:
        print("❌ Risk analysis data not available")

def cleanup_examples_cache():
    """Clean up the examples cache directory."""
    if os.path.exists(EXAMPLES_CACHE_DIR):
        try:
            shutil.rmtree(EXAMPLES_CACHE_DIR)
            print(f"🧹 Cleaned up examples cache: {EXAMPLES_CACHE_DIR}")
        except Exception as e:
            print(f"❌ Error cleaning examples cache: {e}")

def main():
    """Run all examples."""
    print("🚀 Multi-Frequency Caching Examples")
    print("=" * 60)
    print("🛡️  SAFETY: Uses isolated examples cache - production cache untouched")
    print("⚠️  Note: These examples require Yahoo Finance API access")
    print()
    
    # Run examples in sequence
    example_1_basic_multi_frequency()
    example_2_accessing_different_frequencies()
    example_3_on_demand_resampling()
    example_4_bulk_operations()
    example_5_cache_management()
    example_6_portfolio_optimization_workflow()
    example_7_risk_analysis_workflow()
    
    print(f"\n🎉 All examples completed!")
    print(f"💡 Examples cache location: {EXAMPLES_CACHE_DIR}")
    
    # Ask if user wants to clean up
    cleanup = input("\nClean up examples cache? (y/N): ")
    if cleanup.lower() == 'y':
        cleanup_examples_cache()

if __name__ == "__main__":
    print("🚨 SAFE EXAMPLES MODE")
    print("🛡️  This script uses an isolated cache directory")
    print("🚨 Your production fallback cache will NOT be modified")
    print("⚠️  IMPORTANT: Ensure you have Yahoo Finance API access before running.")
    print()
    response = input("Do you want to run the examples? (y/N): ")
    if response.lower() == 'y':
        main()
    else:
        print("Examples cancelled. Run when Yahoo Finance access is available.")
