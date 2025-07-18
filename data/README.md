# Data Directory

## 📌 Purpose
This directory stores all datasets used in the project. It is organized to separate raw, processed, and output data for systematic quantitative analysis.

## 📂 Structure
```
data/
├── raw/                    # Unmodified source data files
│   ├── core_assets/       # Fundamental assets for basic calculations
│   ├── equities_fundamentals/ # Corporate financial metrics
│   ├── fallback_cache/    # Cached market data with metadata
│   └── ...               # Other raw datasets
├── processed/             # Cleaned and transformed datasets
│   ├── core_assets/      # Processed fundamental data ready for analysis
│   └── ...              # Other processed datasets
└── outputs/              # Generated outputs from analyses
    └── figures/          # Charts and visualizations
```

## 📊 Data Sources Documentation

### Core Assets (`raw/core_assets/`)
Foundation data for returns calculation, inflation adjustment, and mean variance optimization:

#### **Gold Data**
- **File**: `gold_data_202506_monthly.csv`
- **Source**: [World Bank Commodity Markets](https://www.worldbank.org/en/research/commodity-markets)
- **Description**: Monthly gold price data for inflation hedging analysis
- **Coverage**: Historical to June 2025

#### **Fama-French Factors**
- **Files**: `fama_french_5f_daily.csv`, `fama_french_5f_daily.pkl`, `fama_french_5f_monthly.csv`, `fama_french_5f_monthly.pkl`
- **Source**: [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) (manually downloaded)
- **Description**: 5-factor model data for equity risk analysis
- **Coverage**: Current, updated periodically

#### **Bitcoin Data**
- **File**: `btc_monthly_colab.pkl`
- **Source**: Yahoo Finance (fetched via Google Colab due to local API rate limits)
- **Description**: Monthly Bitcoin price data for alternative asset analysis
- **Coverage**: Historical to present

#### **Shiller Dataset**
- **File**: `shiller_data.xls`
- **Source**: [Robert Shiller's Data](http://www.econ.yale.edu/~shiller/data.htm)
- **Description**: Comprehensive US market data including S&P 500, 10-year Treasury yields, CPI
- **Coverage**: Historical to July 2025
- **Contains**: Stock prices, earnings, dividends, bond yields, inflation data

#### **US Treasury Yields**
- **File**: `us_treasury_yields_daily.xlsx`
- **Source**: Kaggle (original source: FRED - Federal Reserve Economic Data)
- **Description**: Daily treasury yield curve data across multiple maturities
- **Coverage**: Current, comprehensive yield curve

#### **US Economic Data**
- **File**: `US_data_yearly.xlsx`
- **Description**: Annual US economic indicators and metrics
- **Status**: Part of core economic analysis dataset

### Equity Data (`raw/`)

#### **Sector ETF Holdings**
- **Directory**: `us_equities_tickers_20250710/`
- **Files**: Ticker lists for 12 sector ETFs (XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLSR, XLU, XLV, XLY)
- **Description**: Current holdings of major sector ETFs for sector analysis
- **Date**: July 10, 2025

#### **Corporate Fundamentals**
- **Directory**: `equities_fundamentals/`
- **Files**: `CapEx_metrics.csv`, `Cash_metrics.csv`, `Debt_metrics.csv`, `EBIT_metrics.csv`, `NetIncome_metrics.csv`, `Revenue_metrics.csv`, `TotalAssets_metrics.csv`, `TotalEquity_metrics.csv`
- **Description**: Corporate financial metrics by ticker
- **Status**: Ongoing updates as scripts are rebuilt

#### **Asset Universe**
- **File**: `asset_universe.json`
- **Description**: Comprehensive mapping of tickers for systematic analysis
- **Status**: Ongoing updates

### Cache System (`raw/fallback_cache/`)
- **Purpose**: Optimized storage for frequently accessed market data
- **Structure**: Individual ticker files with daily/weekly/monthly frequencies
- **Metadata**: JSON files tracking data sources and update timestamps
- **Coverage**: Extensive US equity and ETF data

### Processed Data (`processed/`)

#### **Core Assets**
- **Directory**: `core_assets/`
- **Content**: Cleaned, standardized versions of core raw data
- **Features**: Consistent formats, calculated returns series, metadata tracking
- **Purpose**: Ready-to-use data for quantitative analysis

#### **Returns Data**
- **Files**: Various `*_returns.pkl` files
- **Description**: Calculated return series (nominal and real) for asset classes
- **Frequency**: Multiple time frequencies available

## 🔄 Data Update Status

| Category | Status | Notes |
|----------|--------|-------|
| Core Assets | 🟢 Current | Gold, Shiller, BTC, Treasury data up to date |
| Fama-French | 🟢 Current | Manually updated from source |
| Equity Fundamentals | 🟡 Ongoing | Updates as processing scripts are rebuilt |
| Sector Data | 🟢 Current | ETF holdings as of July 2025 |
| Cache System | ⚠️ Maintenance | Post-reset script updates in progress |

## ⚠️ Important Notes

- **Raw data preservation**: Original source data maintained in raw/ directory
- **Reproducibility**: All processed data can be regenerated from raw inputs
- **Version control**: Large data files may be excluded from git tracking
- **Documentation**: Sources and methodology documented for transparency
- **Script dependencies**: Some processing workflows being rebuilt post-reset

## 🎯 Usage Guidelines

1. **Raw data**: Use for initial exploration and script development
2. **Processed data**: Use for analysis, modeling, and backtesting
3. **Outputs**: Generated results and visualizations
4. **Cache**: Optimized data for performance-critical operations

## 🧠 For Contributors

When adding new data:
1. Document the source and methodology
2. Place raw data in appropriate raw/ subdirectory
3. Create processing scripts to generate clean processed versions
4. Update this documentation
5. Ensure reproducibility from raw to processed data