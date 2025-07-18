# Core Assets Rebuild Milestone

## 🎯 Objective
Rebuild the `prepare_core_assets.py` script to replicate the processed core assets files from raw data sources after the hard reset data loss.

## 📊 Current State
- ✅ **Raw Data**: Available in `data/raw/core_assets/`
- ✅ **Target Output**: Existing files in `data/processed/core_assets/`
- ✅ **Processing Script**: `scripts/prepare_core_assets.py` updated for BTC integration (UniversalYahooFetcher, fallback cache, pivot utility)
- ✅ **Dependencies**: `src/shared/data_loader.py` and `src/performance/returns.py` verified and updated as needed

---

## 🔄 Workflow with Checkpoints (Progress)

### **CHECKPOINT 1: Dependencies Assessment**
- [x] Audit and document all dependencies and required functions
- [x] BTC modernization strategy defined (UniversalYahooFetcher, fallback cache)
- [x] Legacy cleanup (removed redundant scripts, validated cache structure)
- [x] All core dependencies for Gold, S&P500, CPI are available and working
- [x] BTC modernization deferred (environment setup needed)
- [x] Safe testing environment created

**No longer required:**  
- Legacy BTC scripts (`save_btc_fallback.py`)  
- Direct API calls for BTC (will use cache/fetcher in future)

---

### **CHECKPOINT 2: File Path Mapping & Data Validation**
- [x] All file paths mapped and validated for Gold, S&P500, CPI, BTC, Savings, Treasury
- [x] Data format validated for these assets
- [x] Output structure planned and validated

**No longer required:**  
- Manual mapping/validation for core assets

---

### **CHECKPOINT 3: Single Asset Pipeline Test**
- [x] Gold pipeline rebuilt and tested (CSV/Excel support, end-of-month alignment, metadata)
- [x] S&P500 pipeline rebuilt and tested (Shiller, end-of-month alignment, metadata)
- [x] CPI pipeline rebuilt and tested (Shiller, end-of-month alignment, metadata)
- [x] Output format matches legacy processed files
- [x] Metadata comparison automated

**No longer required:**  
- Manual column fixes (now handled systematically in standardize_asset_df)

---

### **CHECKPOINT 4: All Assets Integration**

### **CHECKPOINT 4: All Assets Integration**
- [x] S&P500, Gold, CPI, BTC, Savings, Treasury integrated and validated
- [ ] ETF integration (pending)

**No longer required:**  
- Manual fallback cache handling for Gold/S&P500/CPI

---

### **CHECKPOINT 5: Full Integration & Validation**
- [x] Integrate all core assets into single script
- [x] Final output validation for Gold, S&P500, CPI, BTC, Savings, Treasury
- [ ] ETF and downstream compatibility testing

---

### **CHECKPOINT 6: Final Documentation & Cleanup**
- [x] Removed obsolete prepare_core_assets_rebuild.py
- [ ] Update documentation and usage instructions
- [ ] Final end-to-end test and cleanup

---

## 📝 Progress Tracking (Summary)
- [x] Gold, S&P500, CPI, BTC, Savings, Treasury: rebuilt, standardized, validated, metadata checked
- [x] Systematic column convention implemented
- [x] End-of-month alignment for all processed assets
- [x] Automated metadata comparison
- [x] Safe testing environment and backup structure
- [x] Legacy scripts and manual fixes removed
- [x] BTC: pipeline rebuilt, fallback cache logic validated, pivot utility added to data_loader, output and metadata comparison successful
- [x] Treasury, Savings: integrated and validated
- [x] Obsolete prepare_core_assets_rebuild.py removed
- [ ] ETF: pending integration and validation
- [ ] Final documentation and production readiness

---

**Next Action:**  
Proceed to Step 2: Update and validate monthly returns calculation for all core assets (see ret calculation comments in prepare_core_assets.py).  
Continue with integration and validation for ETF and any remaining assets.  
Update documentation and finalize the milestone once all assets are processed and validated.
