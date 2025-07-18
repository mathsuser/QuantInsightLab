# QuantInsight Cache Files

Generated on: 2025-07-14T20:29:53.317199

## Instructions for Local Use:

1. Extract this zip file
2. Copy all .pkl and .json files to your local project directory:
   `data/raw/fallback_cache/`

3. Update your universal fetcher to use fallback mode:
   ```python
   data = fetch_yahoo_universal(
       tickers=["SPY", "QQQ"],
       use_fallback=True,
       save_fallback=False
   )
   ```

## Files included:
- TLT_cache_metadata.json
- IEF_TIP_AGG_cache_metadata.json
- VTI_cache.pkl
- SPY_IWM_EFA_EEM_cache.pkl
- GLD_cache_metadata.json
- VXUS_cache.pkl
- VXUS_cache_metadata.json
- IEF_TIP_AGG_cache.pkl
- GLD_cache.pkl
- TLT_cache.pkl
- IYR_GSG_BIL_cache_metadata.json
- SPY_IWM_EFA_EEM_cache_metadata.json
- BTC-USD_cache.pkl
- VTI_cache_metadata.json
- BTC-USD_cache_metadata.json
- IYR_GSG_BIL_cache.pkl

## Total cache coverage:
- Asset classes: ['equity_broad', 'fixed_income', 'alternatives']
- Date range: 1900-01-01 to current
- Frequency: monthly
- Data types: ['close', 'adj_close', 'dividends']
