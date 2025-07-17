# Migration Plan: Universal Data Schema

## Overview
This document outlines the step-by-step migration from the current data structure to the new universal schema defined in `docs/data_schema.md`.

---

## Current State vs. Target State

### Current Issues:
- Inconsistent DataFrame structures across asset types
- Individual files for each ticker (scalability problem)
- Manual data updates taking increasing time
- Redundant code in data loading/processing

### Target Benefits:
- Universal DataFrame schema for all assets
- Group-based files for multi-ticker data
- Automated batch updates
- Scalable and maintainable codebase

---

## Migration Steps

### ✅ Step 1: Define Universal Schema (COMPLETED)
- [x] Created `docs/data_schema.md`
- [x] Updated schema to handle group-based multi-ticker files

### ✅ Step 2: Enhanced Data Loader (COMPLETED)
- [x] Added `standardize_data()` function to `src/shared/data_loader.py`
- [x] Support for both single assets and multi-ticker groups
- [x] Backward compatibility with existing functions
- [x] Created example script `scripts/example_new_workflow.py`

### ✅ Step 3: Update Core Asset Processing (COMPLETED)
- [x] Modified `scripts/prepare_core_assets.py` to use new schema
- [x] Implemented BTC fallback strategy (Yahoo Finance + cached fallback)
- [x] Updated all core assets (S&P500, Gold, BTC, Treasury, Savings, CPI)
- [x] Output files follow new naming convention (`{asset}_monthly.pkl`)
- [x] Generated metadata files for all assets
- [x] Tested and validated all asset processing

### ✅ Step 4: Refactor Multi-Ticker Scripts (COMPLETED)
- [x] Enhanced `src/shared/data_loader.py` with universal schema integration
- [x] Added `convert_universal_to_legacy()` function for format bridging
- [x] Added `compute_returns_universal()` function for direct universal processing
- [x] Created `scripts/fetch_asset_class_data_v2.py` with universal workflow
- [x] Created `examples/universal_returns_examples.py` for theoretical understanding
- [x] Tested universal returns calculation with cached data

### 🔄 Step 5: Update Returns Calculation
- [ ] Modify `src/performance/returns.py` to handle new schema
- [ ] Support both single-asset and multi-ticker DataFrames
- [ ] Test with both legacy and new data formats

### 🔄 Step 6: Batch Update Infrastructure
- [ ] Create automated batch update script
- [ ] Add error handling and logging
- [ ] Implement metadata tracking
- [ ] Schedule regular updates

### 🔄 Step 7: Data Migration
- [ ] Migrate existing processed files to new schema
- [ ] Update folder structure
- [ ] Generate metadata files for existing data
- [ ] Validate migrated data

### 🔄 Step 8: Documentation & Testing
- [ ] Update all module docstrings
- [ ] Create usage examples
- [ ] Add unit tests for new functions
- [ ] Update notebooks to use new functions

---

## Implementation Priority

### ✅ High Priority (COMPLETED):
1. **Step 3**: ✅ Update core asset processing - **DONE**

### ✅ Current Focus (COMPLETED):
2. **Step 4**: ✅ Refactor multi-ticker scripts - **DONE**

### 🔄 Next Priority (Current Focus):
3. **Step 5**: Update returns calculation modules

### Medium Priority:
4. **Step 6**: Batch update infrastructure
5. **Step 7**: Data migration

### Low Priority (Nice to Have):
6. **Step 8**: Documentation & testing improvements

---

## Risk Mitigation

### Backward Compatibility:
- Keep existing functions alongside new ones
- Add deprecation warnings to old functions
- Provide migration utilities

### Data Safety:
- Test new functions thoroughly before migration
- Keep backups of existing processed data
- Validate outputs at each step

### Incremental Rollout:
- Start with core assets (single-asset case)
- Move to simple multi-ticker groups
- Handle complex cases last

---

## Success Metrics

- [x] All core asset types follow universal schema ✅
- [ ] File count reduced by >80% for multi-ticker data (pending Step 4)
- [ ] Data update time reduced by >50% (pending Step 6)
- [x] No breaking changes to existing analysis workflows ✅
- [x] Core asset processing tests passing ✅

### ✅ Achievements So Far:
- **6 core assets** successfully migrated to new schema
- **12 standardized files** created with proper naming convention
- **Metadata tracking** implemented and working
- **BTC fallback strategy** tested and operational
- **Returns calculation** working with new schema

---

## Next Immediate Actions

### ✅ Recently Completed:
1. ✅ **Updated `prepare_core_assets.py`** to use new schema
2. ✅ **Tested new functions** with existing core assets
3. ✅ **Validated output files** follow new naming convention

### 🎯 Next Priority Actions:
1. **Update multi-ticker scripts** (`fetch_daily_returns_us_equities.py`, `fetch_asset_class_data.py`)
2. **Consolidate ticker files** into group-based files
3. **Test returns calculation** with multi-ticker DataFrames
4. **Update existing notebooks** to use new data format

---

**Created:** 2025-07-12  
**Last Updated:** 2025-07-12 (Step 3 completed)  
**Status:** Step 3 Complete - Moving to Step 4  
**Owner:** Fatima Ezzahra Jabiri
