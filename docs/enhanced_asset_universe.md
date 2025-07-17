# Enhanced Asset Universe Management

## Proposed Structure

### A. Hierarchical Asset Map (JSON format)
```json
{
  "asset_classes": {
    "equities": {
      "us_large_cap": {
        "primary": "SPY",
        "alternatives": ["IVV", "VOO"],
        "description": "S&P 500 Large Cap"
      },
      "us_small_cap": {
        "primary": "IWM", 
        "alternatives": ["VB", "SLY"],
        "description": "Russell 2000 Small Cap"
      }
    },
    "fixed_income": {
      "us_treasuries": {
        "primary": "IEF",
        "alternatives": ["TLT", "SHY"],
        "description": "7-10 Year Treasury"
      }
    },
    "sectors": {
      "technology": {
        "primary": "XLK",
        "alternatives": ["VGT", "FTEC"],
        "description": "Technology Sector"
      }
    }
  },
  "universes": {
    "core_portfolio": ["us_large_cap", "us_treasuries", "intl_developed"],
    "sector_rotation": ["technology", "financials", "healthcare"],
    "risk_parity": ["us_large_cap", "us_treasuries", "commodities", "reits"]
  }
}
```

### B. Dynamic Ticker Discovery
- **ETF Database Integration:** Use APIs like ETF Database or Morningstar
- **Sector Holdings:** Auto-fetch sector ETF holdings for individual stocks
- **Alternative Tickers:** Backup options if primary ticker fails

### C. Validation & Health Checks
- **Data Availability:** Check if ticker has sufficient history
- **Liquidity Filters:** Ensure minimum trading volume
- **Correlation Analysis:** Avoid redundant similar assets
