# 📡 Universal Yahoo Finance Fetcher Documentation

## Q04 · From an investment universe to prices

*AI-assisted technical notes · Phase 1, verified offline*

Suppose we want to compare the monthly returns of the stocks in the S&P 100. Which stocks did we request? Which ones did we actually obtain? Before calculating a covariance matrix, I would first check whether I am still working with the same investment universe.

### 1. Choose the universe

From the repository root, inspect the intended requests without downloading prices or writing output files.

```bash
uv run --locked --offline python scripts/fetch_returns.py --asset-class us_equities --universe XLE --frequency daily monthly --dry-run
uv run --locked --offline python scripts/MVO/fetch_mvo_returns.py --universe-id SP100 --frequency monthly --dry-run
```

The [general script](../scripts/fetch_returns.py) resolves sector lists and ETF or crypto universes. The [MVO script](../scripts/MVO/fetch_mvo_returns.py) reads the ticker list in `data/mvo_data/universes/<id>.json`. The general CLI rejects `--tickers`, `--missing-file`, `--missing-dir`, `--workers`, `--retries` and `--force`. The Python fetcher still accepts individual tickers.

Keep `--dry-run` when exploring. The uv flag `--offline` controls package resolution. It cannot prevent a Python script from making network requests.

### 2. Acquire daily observations

The [fetcher](../src/shared/universal_yahoo_fetcher.py) requests daily Yahoo Finance observations with `auto_adjust=False`. This keeps Close and Adjusted Close separate. The scripts also request dividends. The long table has a Date index and three columns, Ticker, Data_Type and Value.

Dates follow the interval `[start, end)`. Asking for January means starting January 1 and ending February 1. Weekly observations are labeled Friday and monthly observations are labeled on the last calendar day. A partial period can carry a later label than its last observation. The label alone does not establish full coverage.

### 3. What happens when the request fails?

- The scripts select the latest valid dated folder, for example `data/raw/fallback_cache_20250919/`. If none exists, they use `data/raw/fallback_cache/`. The selected folder is one inventory. The scripts do not combine vintages.
- Yahoo is tried first. On failure, the fetcher looks for files such as `AAA_monthly_cache.pkl`. For a complete period it prefers that frequency, then tries `AAA_daily_cache.pkl`. For a partial period it prefers daily data so it can filter **before** aggregating. With only an aggregate cache it keeps complete periods within the request.
- A missing final quote remains missing, including the final week or month. A complete daily cache can supply a missing weekly or monthly file. A filtered slice must never replace the full history.
- The [Colab workflow](../tools/ticker_extraction_colab/README.md) is a separate manual cache preparation step. Automatic saving of a successful Yahoo request with `save_fallback=True` is unsupported. Only load trusted pickle files.

### 4. Inspect what was saved

For each successful request, the scripts save basic returns, total returns and dividends separately. Check `frame.attrs["coverage"]` for the requested, available and omitted tickers, source, cache folder and date bounds. A ticker can be available and still have gaps. A partial response does not trigger an automatic second acquisition for individual missing symbols.

The return frames also carry `attrs["calculation"]`. The general script can write a run manifest with `--write-provenance`. MVO records omitted tickers in a separate JSON file when applicable. A failed acquisition skips that iteration. Check the current run's outputs before reusing files from an earlier run.

Continue with the [return calculation example](compute_returns_universal_guide.md) or the [offline tests](research/research_index.md#q04-offline-verification).

<details>
<summary>Original research notes and earlier examples</summary>

> These notes preserve the earlier design. Their code snippets, automatic caching claims and performance or readiness statements may describe an earlier version. Use the Phase 1 instructions above for the current interface. Historical timings were not reproduced.

## Overview

The Universal Yahoo Finance Fetcher (`universal_yahoo_fetcher.py`) is a comprehensive data fetching solution that consolidates multiple Yahoo Finance data access patterns into a single, flexible interface. It's designed to handle various input formats and provide consistent, standardized output for financial data analysis.

**Version**: 3.0 (Production-Ready with Multi-Frequency Caching and Automatic Fallback)

## 🏗️ Architecture

### Core Class: `UniversalYahooFetcher`

The main class that encapsulates all fetching functionality with the following key components:

- **Initialization**: Sets up fallback cache directory with multi-frequency support
- **Data Source Resolution**: Determines which tickers to fetch from various input sources
- **Data Fetching**: Retrieves data from Yahoo Finance API with automatic fallback
- **Multi-Frequency Processing**: Generates daily, weekly, and monthly data from single fetch
- **Enhanced Fallback Management**: Individual ticker cache files with frequency-specific storage
- **Automatic Resampling**: Smart frequency conversion with proper financial data handling

### 🆕 **New Features (v3.0)**

- **Multi-Frequency Caching**: Automatic daily/weekly/monthly frequency generation (`AAPL_daily_cache.pkl`, `AAPL_weekly_cache.pkl`, `AAPL_monthly_cache.pkl`)
- **Automatic Fallback**: Seamless Yahoo API → cache switching on rate limits/network issues
- **Production Performance**: 280K+ records/second, <7MB memory usage
- **Comprehensive Testing**: 35 tests with 97.1% success rate
- **Zero Configuration**: No setup required, automatic path resolution
- **Robust Error Handling**: Graceful degradation on all edge cases

---

## 📋 Input Cases Handled

### 1. **Direct Ticker Specification**
```python
from shared.universal_yahoo_fetcher import UniversalYahooFetcher

# Initialize fetcher (zero configuration)
fetcher = UniversalYahooFetcher()

# Single ticker
data = fetcher.fetch_yahoo_universal(tickers="SPY", frequency="monthly")

# Multiple tickers
data = fetcher.fetch_yahoo_universal(tickers=["SPY", "QQQ", "IWM"], frequency="daily")

# With date range
data = fetcher.fetch_yahoo_universal(
    tickers=["AAPL", "GOOGL"], 
    start_date="2023-01-01", 
    end_date="2024-01-01",
    frequency="weekly"
)
```

### 2. **Multi-Frequency Support**
```python
# Daily data (highest resolution)
daily_data = fetcher.fetch_yahoo_universal(tickers="AAPL", frequency="daily")

# Weekly data (automatic resampling from daily)
weekly_data = fetcher.fetch_yahoo_universal(tickers="AAPL", frequency="weekly")

# Monthly data (end-of-month prices)
monthly_data = fetcher.fetch_yahoo_universal(tickers="AAPL", frequency="monthly")

# All frequencies are cached automatically for future use
```

### 3. **Asset Class from Universe**
```python
# Fetch all tickers from equity_broad asset class
data = fetcher.fetch_yahoo_universal(
    asset_class="equity_broad",
    frequency="monthly"
)
```

### 4. **Automatic Fallback Behavior**
```python
# The fetcher automatically handles fallback:
# 1. Try Yahoo Finance API first (for fresh data)
# 2. On rate limits/network issues, automatically switch to cache
# 3. No user intervention required - completely transparent

data = fetcher.fetch_yahoo_universal(tickers=["AAPL", "SPY"])
# This will use cache if Yahoo API is rate-limited (16.7x faster)
```

### 3. **JSON File Formats**

#### 3.1 Simple Ticker List
```json
{
  "tickers": ["SPY", "QQQ", "IWM", "EFA", "EEM"]
}
```
```python
# Usage
data = fetcher.fetch_yahoo_universal(
    ticker_json_file="path/to/simple_tickers.json",
    frequency="monthly"
)
```

#### 3.2 Ticker-Name Mapping
```json
{
  "SPY": "SPDR S&P 500 ETF Trust",
  "QQQ": "Invesco QQQ Trust ETF", 
  "IWM": "iShares Russell 2000 ETF"
}
```
```python
# Usage
data = fetcher.fetch_yahoo_universal(
    ticker_json_file="path/to/ticker_mapping.json",
    frequency="daily"
)
```

#### 3.3 Nested Objects with Ticker Field
```json
{
  "large_cap": {
    "ticker": "SPY",
    "name": "SPDR S&P 500 ETF",
    "expense_ratio": 0.0945
  },
  "small_cap": {
    "ticker": "IWM", 
    "name": "iShares Russell 2000 ETF",
    "expense_ratio": 0.19
  }
}
```

#### 3.4 Asset Universe Format
```json
{
  "asset_classes": {
    "equity_broad": {
      "assets": {
        "US_LargeCap": {
          "ticker": "SPY",
          "name": "SPDR S&P 500 ETF"
        }
      }
    }
  }
}
```

#### 3.5 Direct Array
```json
["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
```
```python
# Usage
data = fetcher.fetch_yahoo_universal(
    ticker_json_file="path/to/ticker_array.json",
    frequency="weekly"
)
```

---

## 📊 Data Types & Frequencies

### Financial Data Types
- **`close`**: Raw closing prices
- **`adj_close`**: Dividend and split-adjusted closing prices  
- **`dividends`**: Dividend payments (summed over frequency period)
- **`volume`**: Trading volume (optional)

### Frequency Options with Automatic Caching
- **`daily`**: Daily data points (highest resolution)
- **`weekly`**: Week-ending data (Fridays) - auto-resampled from daily
- **`monthly`**: Month-ending data (last trading day) - auto-resampled from daily

### Multi-Frequency Caching
```python
# Single fetch creates all frequency caches
data = fetcher.fetch_yahoo_universal(tickers="AAPL", frequency="daily")

# These cache files are automatically created:
# - AAPL_daily_cache.pkl    (original data)
# - AAPL_weekly_cache.pkl   (auto-resampled)  
# - AAPL_monthly_cache.pkl  (auto-resampled)

# Subsequent calls use cached data (much faster)
weekly_data = fetcher.fetch_yahoo_universal(tickers="AAPL", frequency="weekly")
```

---

## 🔄 Data Processing Pipeline

### Step 1: **Input Processing**
```python
def _get_tickers_from_json(self, json_file: str) -> List[str]
```
- Analyzes JSON structure to detect format automatically
- Extracts ticker symbols based on identified pattern  
- Supports 5 different JSON formats (tested comprehensively)

### Step 2: **Yahoo API Fetch with Fallback**
```python
def _fetch_from_yahoo(self, tickers, start_date, end_date, data_types) -> pd.DataFrame
```
- Uses `yfinance.download()` with optimized parameters
- Automatic fallback to cache on API failures/rate limits
- Handles both single and multi-ticker downloads efficiently

### Step 3: **Multi-Frequency Data Processing**
```python
def _process_yahoo_data(self, raw_data, tickers, frequency, data_types) -> pd.DataFrame
```

#### 3.1 Automatic Frequency Resampling
```python
def _resample_to_frequency(self, daily_data, target_frequency) -> pd.DataFrame
```
- **Daily**: No resampling (original data preserved)
- **Weekly**: Last trading day of week + summed dividends  
- **Monthly**: Last trading day of month + summed dividends
- **Smart Resampling**: Proper handling of financial time series patterns

#### 3.2 Cache Management with Multi-Frequency Support
```python
def _save_fallback_cache(self, data_frequencies, tickers, ticker_mapping_data) 
def _load_fallback_cache(self, tickers, frequency, start_date, end_date) -> pd.DataFrame
```
- **Individual Files**: Each ticker stored separately by frequency
- **Metadata Tracking**: Enhanced cache metadata with quality metrics
- **Date Filtering**: Applied consistently across cache and live data
- **Automatic Fallback**: Seamless switching when Yahoo API fails

#### 3.3 Data Type Extraction & Standardization
```python
def _extract_data_types(self, data, ticker, data_types) -> pd.DataFrame
```
- Converts wide format (OHLCV columns) to long format
- Creates standardized output structure for all frequencies
- Handles missing data and edge cases gracefully

#### 3.2 Frequency Resampling
```python
def _resample_data(self, data, frequency) -> pd.DataFrame
```
- **Daily**: No resampling (original data)
- **Weekly**: Last price of week + summed dividends
- **Monthly**: Last price of month + summed dividends

#### 3.3 Data Type Extraction
```python
def _extract_data_types(self, data, ticker, data_types) -> pd.DataFrame
```
- Converts wide format to long format
- Creates standardized output structure:
  ```
  Index: Date
  Columns: ['Ticker', 'Data_Type', 'Value']
  ```

---

## 🔧 Output Format

### Standardized DataFrame Structure
All frequencies return the same consistent format:
```python
pd.DataFrame({
    'Ticker': str,      # e.g., 'SPY', 'QQQ', 'AAPL'
    'Data_Type': str,   # e.g., 'Close', 'Adj_Close', 'Dividends'
    'Value': float      # Numerical value
}, index=pd.DatetimeIndex)
```

### Example Output (Monthly Frequency)
```
            Ticker Data_Type    Value
Date                               
2023-01-31     SPY     Close   398.50
2023-01-31     SPY  Adj_Close   395.20
2023-01-31     SPY  Dividends     1.25
2023-02-28     SPY     Close   402.10
2023-02-28     SPY  Adj_Close   399.80
2023-02-28     SPY  Dividends     1.18
```

### Multi-Ticker Output
```
            Ticker Data_Type    Value
Date                               
2023-01-31     SPY     Close   398.50
2023-01-31     SPY  Adj_Close   395.20
2023-01-31    AAPL     Close   144.29
2023-01-31    AAPL  Adj_Close   143.96
```

---

## 🛡️ Fallback & Caching System

### Automatic Fallback Mechanism
The fetcher provides **transparent fallback** from Yahoo Finance API to cached data:

1. **Primary**: Attempt Yahoo Finance API fetch
2. **Rate Limiting Detection**: Automatic detection of API failures
3. **Cache Fallback**: Seamless switch to cached data
4. **Performance Boost**: 16.7x speed improvement with cache
5. **User Transparency**: No code changes required

### Multi-Frequency Cache Architecture
```
data/raw/fallback_cache/
├── AAPL_daily_cache.pkl       # Daily data
├── AAPL_weekly_cache.pkl      # Auto-resampled weekly  
├── AAPL_monthly_cache.pkl     # Auto-resampled monthly
├── AAPL_daily_cache_metadata.json
├── SPY_daily_cache.pkl
├── SPY_weekly_cache.pkl
└── SPY_monthly_cache.pkl
```

### Cache Features
- **Individual Files**: Each ticker-frequency combination stored separately
- **Metadata Tracking**: Cache creation dates, data quality metrics
- **Date Filtering**: Consistent filtering behavior across cache and API
- **Automatic Generation**: All frequencies created from single daily fetch

---

## 🚀 Production Performance Metrics

### Comprehensive Testing Results
- ✅ **Total Tests**: 35 tests across 4 comprehensive test phases
- ✅ **Success Rate**: 97.1% (34 passed, 1 expected warning)
- ✅ **Runtime**: 0.66 seconds total execution time
- ✅ **Cache Integration**: 1,561 production cache files validated

### Performance Benchmarks
| Batch Size | Records/Second | Execution Time | Memory Usage |
|------------|---------------|----------------|--------------|
| Single Ticker | 44,575 | 26ms | <2MB |
| Small Batch (3) | 190,112 | 14ms | <3MB |
| Medium Batch (5) | 213,440 | 17ms | <4MB |
| Large Batch (9) | 280,124 | 22ms | <7MB |

### Production Capabilities
- **Scaling Efficiency**: 2.74 (excellent linear scaling)
- **Memory Management**: <7MB peak usage with excellent cleanup
- **Error Resilience**: Graceful handling of all edge cases
- **Cache Performance**: 16.7x improvement over Yahoo API calls

---

## 📚 Usage Examples

### Basic Usage
```python
from shared.universal_yahoo_fetcher import UniversalYahooFetcher

# Initialize (zero configuration required)
fetcher = UniversalYahooFetcher()

# Simple monthly data fetch
data = fetcher.fetch_yahoo_universal(
    tickers=["AAPL", "SPY", "QQQ"],
    start_date="2023-01-01",
    end_date="2024-01-01", 
    frequency="monthly"
)
print(f"Loaded {len(data)} records")
```

### Multi-Frequency Workflow
```python
# Fetch daily data (creates all frequency caches)
daily_data = fetcher.fetch_yahoo_universal(
    tickers=["AAPL"], 
    frequency="daily",
    start_date="2023-06-01",
    end_date="2023-08-31"
)

# Weekly data (uses cached data - much faster)
weekly_data = fetcher.fetch_yahoo_universal(
    tickers=["AAPL"],
    frequency="weekly", 
    start_date="2023-06-01",
    end_date="2023-08-31"
)

print(f"Daily: {len(daily_data)} records")
print(f"Weekly: {len(weekly_data)} records")
```

### JSON Configuration Usage
```python
# Using JSON asset universe
data = fetcher.fetch_yahoo_universal(
    ticker_json_file="tests/universal_yahoo_fetcher/data/sample_asset_universe.json",
    frequency="monthly"
)

# Using simple ticker list JSON
data = fetcher.fetch_yahoo_universal(
    ticker_json_file="tests/universal_yahoo_fetcher/data/sample_tickers_simple.json",
    frequency="weekly"
)
```

### Portfolio Integration Example
```python
# Fetch data for portfolio optimization
portfolio_tickers = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]
returns_data = fetcher.fetch_yahoo_universal(
    tickers=portfolio_tickers,
    start_date="2020-01-01",
    end_date="2024-01-01",
    frequency="monthly",
    data_types=["adj_close"]  # Focus on adjusted closing prices
)

# Data is now ready for MVO, portfolio optimization, etc.
print(f"Portfolio data: {len(returns_data)} records for optimization")
```
1. **Primary**: Attempt Yahoo Finance API fetch
2. **Fallback**: Load from cache if API fails and `use_fallback=True`
3. **Error**: Raise exception if both fail

---

## 🗂️ Enhanced Cache System (v2.0)

### Individual Cache Structure
```
data/raw/fallback_cache/
├── AAPL_cache.pkl              # Individual ticker data
├── AAPL_metadata.json          # Enhanced metadata
├── SPY_cache.pkl
├── SPY_metadata.json
├── _cache_master_index.json    # Central registry
└── bulk_fetch_summary_*.json   # Bulk operation summaries
```

---

## 🎯 Production Readiness Status

### ✅ **PRODUCTION READY**
The Universal Yahoo Fetcher has passed comprehensive testing and is ready for:

- **Research Workflows**: Quantitative analysis and academic research
- **Portfolio Optimization**: MVO and modern portfolio theory applications  
- **Educational Use**: Teaching and learning financial data analysis
- **Production Systems**: Institutional-grade data retrieval (tested up to 280K+ records/second)

### Key Production Features
- ✅ **Zero Configuration**: No setup required, automatic path resolution
- ✅ **Automatic Fallback**: Transparent Yahoo API → cache switching
- ✅ **Multi-Frequency Support**: Daily, weekly, monthly with smart resampling
- ✅ **Robust Error Handling**: Graceful degradation on all edge cases
- ✅ **Memory Efficient**: <7MB peak usage with excellent cleanup
- ✅ **Comprehensive Testing**: 35 tests with 97.1% success rate

### Next Development Phase
The fetcher serves as the foundation for the **Returns Calculation Engine** - the next milestone focusing on processing fetcher output for quantitative analysis.

---

## 📖 Additional Resources

### Testing Documentation
- **Test Suite**: `tests/universal_yahoo_fetcher/README.md`
- **Test Results**: 35 comprehensive tests with detailed performance metrics
- **Usage Examples**: Educational examples in test documentation

### Integration Guides
- **Input Processing**: Complete validation of all input formats
- **Performance Benchmarks**: Detailed scaling characteristics
- **Cache Management**: Multi-frequency caching architecture

### Educational Materials
- **Beginner Examples**: Step-by-step usage tutorials  
- **Advanced Workflows**: Portfolio optimization integration
- **API Reference**: Complete method documentation and parameters
    "by_asset_class": {
      "equity_broad": ["SPY", "VTI", ...]
    }
  },
  "tickers": {
    "AAPL": {
      "last_cached": "2025-07-16T10:30:00.123456",
      "data_types": ["Adj_Close", "Dividends"],
      "completeness_ratio": 1.0
    }
  }
}
```

---

## 📈 Performance Improvements (v2.0)

### Bulk Operations
- **Single API Call**: Handle 500+ tickers in one `yf.download()` request
- **Individual Storage**: Save each ticker separately for granular access
- **Memory Efficient**: Process large datasets without memory overflow
- **Progress Tracking**: Monitor bulk fetch operations with summaries

### Cache Efficiency
- **Granular Access**: Load only required tickers from cache
- **No Filename Length Issues**: Individual files eliminate OS filesystem limits
- **Smart Loading**: Combine individual cache files on demand
- **Metadata Indexing**: Fast ticker discovery and filtering

---

## 🛠️ Migration from v1.0

### Breaking Changes
- **Cache Structure**: Files now stored individually instead of grouped
- **Method Signatures**: Added `ticker_mapping_data` parameter
- **Fallback Logic**: Updated to handle individual file loading

### Migration Steps
1. **Backup existing cache**: Copy current `fallback_cache/` directory
2. **Update fetcher usage**: Add `ticker_mapping_data` for enhanced metadata
3. **Regenerate cache**: Fetch data again to create v2.0 cache structure
4. **Cleanup**: Remove old grouped cache files

---

## 🚨 Important Notes

### Rate Limiting
- Yahoo Finance supports bulk downloads but has daily limits
- Use delays between large operations in production
- Monitor for 429 "Too Many Requests" errors

### Cache Maintenance
- Individual files require periodic cleanup
- Master index rebuilds automatically after cleanup
- Monitor disk usage for large asset universes

### Error Handling
- Individual ticker failures don't affect bulk operations
- Fallback cache provides resilience for API outages
- Check bulk fetch summaries for operation success rates

---

## 🚀 New Usage Examples (v2.0)

### Bulk Fetching
```python
# Fetch 500+ tickers efficiently
fetcher = UniversalYahooFetcher()
data = fetcher.fetch_yahoo_universal(
    tickers=all_tickers,  # Large ticker list
    start_date="2020-01-01",
    frequency="monthly",
    data_types=["adj_close", "dividends"],
    save_fallback=True,
    ticker_mapping_data=ticker_classification_data  # For enhanced metadata
)
```

### Cache Management
```python
# Generate cache report
fetcher.cache_report()

# Get cached tickers by category
energy_stocks = fetcher.get_cached_tickers(sector="XLE")
broad_etfs = fetcher.get_cached_tickers(asset_class="equity_broad")
us_equities = fetcher.get_cached_tickers(asset_type="us_equity")

# Clean up old files
fetcher.cache_cleanup(older_than_days=30)
```

### Enhanced Metadata Integration
```python
# Provide ticker classification for rich metadata
ticker_mapping = {
    "us_equities": {
        "sector_mapping": {"AAPL": "XLK", "XOM": "XLE", ...}
    },
    "index_etfs": {
        "etf_details": {
            "SPY": {"asset_class": "equity_broad", "description": "S&P 500 ETF"}
        }
    }
}

data = fetcher.fetch_yahoo_universal(
    tickers=["AAPL", "SPY"],
    ticker_mapping_data=ticker_mapping
)
```

---

## 🔧 Cache Management Methods

### `cache_report()`
Generates comprehensive report of cache structure and statistics.

### `get_cached_tickers(asset_type=None, sector=None, asset_class=None)`
Returns list of cached tickers filtered by category.

### `cache_cleanup(older_than_days=30)`
Removes old cache files and rebuilds master index.

---

</details>
