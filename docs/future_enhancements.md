# Returns Module Enhancement Plan

This document outlines recommended enhancements for each function in `returns.py` to improve robustness, correctness, and usability. Each section corresponds to a function in the module.

---

## 1. `compute_total_return`
### Improvements
- **CPI Handling:**
  - Add explicit checks for missing or NaN CPI values.
  - Warn or fill missing CPI (forward-fill or drop rows).
  - Allow user to specify base period for CPI normalization.
- **Dividend Handling:**
  - Add parameter for dividend frequency (monthly, quarterly, annual).
  - Warn if dividend column is missing or all zeros.
- **First Row Return:**
  - Check for valid initial price; warn if missing or zero.
- **Index Alignment:**
  - Check and align asset/CPI indexes before calculation.
  - Warn if index misalignment detected.
- **Extreme Values/Outliers:**
  - Optionally flag or cap extreme values; log warnings.
- **Type Consistency:**
  - Add checks/casts for input columns before calculation.
- **Documentation & Warnings:**
  - Add runtime warnings for all edge cases above.
  - Document all assumptions (CPI normalization, dividend frequency, compounding).

### Risks/Breakdowns
- Missing or misaligned CPI
- Dividend column missing or misnamed
- Non-numeric or NaN values in price/dividend/CPI
- Zero or negative initial price
- Index misalignment
- Extreme outliers

---


## 2. `compute_returns` (**DEPRECATED**)
### ❌ DECOMMISSIONED
> **This function is now deprecated and will be removed in future releases.**
> All new returns calculations should use the new universal returns calculator (`compute_returns_universal`).

**See:** `docs/returns_calculator.md` for the new universal returns workflow and documentation.

---

## 3. `compute_excess_returns`
### Improvements
- Add checks for missing or non-numeric RF column.
- Warn if no overlapping dates between rets_df and factor_df.
- Optionally support excess returns over other factors (not just RF).

---

## 4. `compound`
### Improvements
- Add checks for empty or all-zero input.
- Warn if input contains NaNs or extreme values.
- Optionally support compounding over custom periods.

---

## 5. `compute_cash_return`
### Improvements
- Add explicit checks for missing or NaN CPI values.
- Warn or fill missing CPI (forward-fill or drop rows).
- Add checks for missing or non-numeric rate column.
- Optionally support different compounding conventions (simple vs. compound).
- Add runtime warnings for edge cases (e.g., zero/negative rates).

---

### Improvements
- Add explicit checks for missing or NaN CPI values.
- Warn or fill missing CPI (forward-fill or drop rows).
- Add checks for missing or non-numeric yield column.
- Warn if maturity_years or label_prefix are not set correctly.
- Add runtime warnings for edge cases (e.g., zero/negative yields).
- Optionally support more bond types (inflation-linked, callable, etc.).


### Shiller 10Y Treasury (compute_bond_return for Shiller)
#### Improvements
- Ensure CPI and yield columns are extracted from the same Shiller DataFrame, preserving month-end index alignment.
- Add explicit checks to confirm index is month-end throughout pipeline.
- Warn if any index misalignment is detected between CPI and yield columns.
- Add runtime warnings for missing or NaN CPI/yield values.
- Document that Shiller data extraction guarantees alignment for all downstream calculations.
- No further alignment needed if Shiller DataFrame is used directly for both CPI and yield.

#### Risks/Breakdowns
- Index misalignment between CPI and yield columns (if not extracted from same DataFrame).
- Missing or NaN values in CPI or yield columns.
- Non-numeric or unexpected values in yield or CPI columns.
- Incorrect index frequency (not month-end) due to upstream changes.

---

## General Recommendations
- Add unit tests for all functions, covering edge cases and typical usage.
- Improve documentation for all parameters and assumptions.
- Add logging for warnings and errors.
- Ensure all outputs are standardized and type-consistent.



## Enhancement Note: CSV Asset Universe Support in UniversalYahooFetcher

Currently, UniversalYahooFetcher supports asset universe input via JSON files (using `ticker_json_file`).

For workflows requiring CSV asset universe (e.g., asset_ticker_map.csv), tickers should be manually extracted and passed as a list to the fetcher:

```python
import csv
from src.shared.universal_yahoo_fetcher import fetch_yahoo_universal

with open('data/raw/asset_ticker_map.csv', 'r') as f:
    reader = csv.DictReader(f)
    tickers = [row['ticker'].strip() for row in reader]

df = fetch_yahoo_universal(tickers=tickers, ...)
```

#

## Planned Enhancement: Object-Oriented Returns Workflow

To further streamline batch processing and improve integration with external asset lists, a planned enhancement is to refactor the modular returns workflow into an object-oriented class—similar to `UniversalYahooFetcher`.

**Key Features:**
- Native support for asset universes from CSV, JSON, or list formats (e.g., direct ingestion of `asset_ticker_map.csv`).
- Unified interface for standardization, returns calculation, metadata generation, and saving.
- Consistent, user-friendly API for both single-asset and multi-ticker workflows.
- Improved maintainability and extensibility for future enhancements.

**Benefits:**
- Simplifies batch returns calculation for large or dynamic asset universes.
- Ensures consistency with the data fetching workflow.
- Reduces manual pre-processing steps.
- Makes the returns workflow as robust and user-friendly as the data fetcher.

This enhancement is recommended for future development to ensure flexibility, maintainability, and ease of use across the entire pipeline.
# Enhancement note: CPI Normalization Ambiguity in QuantInsightLab

## Overview

CPI (Consumer Price Index) normalization is a critical step in calculating real returns and inflation-adjusted asset values. However, ambiguity can arise depending on how the last available CPI value is handled, especially for the most recent data points.

## The Issue

- **Forward-Looking Bias:** Including the last CPI value (which may be estimated or not yet published) can introduce forward-looking bias in normalization and real return calculations.
- **Exclusion for Robustness:** Excluding the last CPI value ensures that only known, published data is used, making results more robust and reproducible.
- **Impact on Results:** The choice to include or exclude the last CPI value affects all real/normalized columns for the last date in your dataset. This can lead to differences in test results, even if the calculation methodology remains unchanged.

## Best Practice

- **Document Your Approach:** Always specify in your code and documentation whether the last CPI value is included or excluded in normalization.
- **Consistency:** Use the same approach across all scripts and analyses to ensure comparability.
- **Transparency:** If differences in results are observed, clarify that they are due to CPI data handling, not changes in calculation logic.

## Example

Suppose you have monthly asset data up to July 2025:
- If you include the July 2025 CPI (which may be estimated), your real returns for July 2025 will differ from a version that excludes it.
- This difference is expected and should be documented as a data handling choice.

## Recommendation

- **Do not discard test results** solely due to CPI normalization ambiguity.
- **Clearly document** your CPI normalization methodology in both code comments and project documentation.
- **Note in test results** that any differences are due to CPI data handling, not bugs or logic changes.

## Template Documentation Snippet

> "CPI normalization for real returns excludes the last available CPI value to avoid forward-looking bias. Any differences in results for the last date are due to this data handling choice, not a change in calculation methodology."

# Enhancement: Review and implement the data_quality_checker 

## Overview

The `data_quality_checker` module provides a comprehensive framework for validating and scoring the integrity of cached financial data across multiple frequencies (daily, weekly, monthly). It is designed to support robust data pipelines and ensure reliability for downstream analytics and reporting.

## Current Features
- Data integrity checks across all cached tickers and frequencies
- Price consistency validation between daily, weekly, and monthly data
- Detection and reporting of missing data and date gaps
- Outlier detection using statistical methods
- Price continuity checks (zero/negative prices, extreme moves)
- Frequency relationship validation (record count ratios)
- Quality scoring and summary statistics
- Human-readable and machine-readable reporting (JSON)

## Planned Integration
- Move the module from `tools/drafts/` to a stable location in the codebase (e.g., `src/quality/`)
- Integrate with main data pipeline for automated quality checks after data fetch/caching
- Add hooks for logging and alerting when issues are detected
- Standardize output format for compatibility with analytics and reporting modules

## Future Enhancements
- Add unit tests for all quality check functions, covering edge cases and typical usage
- Improve documentation for all parameters, assumptions, and scoring methodology
- Add support for additional data types and frequencies (e.g., intraday, quarterly)
- Enhance outlier detection with more advanced statistical methods
- Support for remote/cloud execution and path consistency (see related section above)
- Add configuration options for customizable thresholds and reporting formats

---

---

# Future Enhancement: Code Stability and Path Consistency for Non-Local Environments

## Overview

As QuantInsightLab workflows are increasingly run on cloud servers, containers, or remote machines, path and environment consistency becomes critical for code stability and reproducibility.

## Issues
- Hardcoded or relative paths may break when the code is run outside the original local machine.
- Differences in OS, file system structure, and environment variables can cause import errors and data loading failures.
- Manual sys.path hacks are not scalable for production or collaborative use.

## Recommendations
- Standardize all path handling using `os.path.abspath`, `os.path.join`, and project root detection.
- Document and enforce a convention for running scripts from the project root.
- Add environment checks and warnings for missing files, incorrect working directories, or unsupported OS features.
- Consider using configuration files (YAML/JSON) for all paths and environment settings.
- Add automated tests for path resolution and imports in CI/CD pipelines and remote environments.
- Provide clear documentation for setup and usage on non-local machines (cloud, Docker, etc.).

## Planned Actions
- Refactor scripts and modules to use robust, environment-agnostic path resolution.
- Add runtime checks and warnings for path and import issues.
- Create a setup guide for running QuantInsightLab on remote/cloud environments.


# Current Script Limitations and Next Version Workflow

## Limitations in Current Scripts

- Static configuration: input tickers and output paths are hardcoded (limited flexibility).
- Frequency options are limited (mainly monthly and daily; no custom or intraday support).
- Error handling is basic (print statements, some try/except blocks; no robust logging or alerting).
- No portfolio-level analytics (e.g., weighted returns, correlations, multi-asset metrics).
- Metadata is basic (no advanced analytics, reporting, or visualization).
- Scripts are technical and not user-friendly for non-technical PMs (no UI or config files).
- Only Yahoo Finance tickers are supported (no alternative data sources).
- No automated reporting (PDF/Excel, visualizations, or downstream integration).
- No hooks for automated data quality checks or alerts.
- Path handling may break in non-local/cloud environments (see above).

## Next Version Workflow: Addressing Limitations

The next version of the workflow will be designed to address these limitations by:

- Supporting flexible configuration via config files or UI, allowing dynamic input and output paths.
- Enabling multi-frequency support (daily, weekly, monthly, and custom options).
- Implementing robust error handling, logging, and alerting for failures and data issues.
- Adding portfolio-level analytics, including weighted returns, correlations, and risk metrics.
- Generating advanced metadata, automated reporting, and visualizations for PMs and stakeholders.
- Providing a user-friendly interface (UI or CLI) for non-technical users.
- Supporting alternative data sources and custom asset universes.
- Automating reporting and integration with downstream systems (API/connectors).
- Integrating automated data quality checks and alerts after each data fetch/caching step.
- Refactoring path handling for stability in local, cloud, and container environments.

These enhancements will make the workflow more flexible, robust, and suitable for portfolio managers and analysts in real-world scenarios.

---
*This note is part of QuantInsightLab's commitment to transparent and reproducible financial analysis.*
