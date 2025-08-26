
# Scripts Directory Documentation

This README provides an overview of each script in the `scripts/` directory, describing its purpose, data sources, and usage for users and contributors. It also documents references for replication and links to further details in the `docs/` directory.

---

## Script List, Purpose, and Data Sources

### 1. `download_fama_french_data.py`
**Purpose:** Fetches Fama-French factor data from online sources for use in asset pricing and factor analysis. Outputs standardized data files for downstream analysis.
**Data Source:** [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
**Replication:** See `docs/data_schema.md` and `docs/compute_returns_analysis.md` for details on factor data structure and usage.

### 2. `fetch_asset_class_data.py`
**Purpose:** Batch fetches price data and calculates returns for US equities sectors using sector ticker lists. Saves returns and metadata in versioned output directories. Main workflow for US equities sector analysis.
**Data Source:** Sector ETF ticker lists in `data/raw/us_equities_tickers_YYYYMMDD/` (see `data/README.md` for details).
**Replication:** Refer to `docs/compute_returns_analysis.md` and `docs/data_schema.md` for returns calculation and data format.

### 3. `fetch_index_etf_asset_universe.py`
**Purpose:** Batch fetches price data and calculates returns for all index ETF tickers defined in the asset universe JSON file. Uses the universal fetcher for flexible input and robust output management. Main workflow for index ETF analysis.
**Data Source:** Asset universe JSON in `data/raw/asset_universe.json`.
**Replication:** See `docs/universal_fetcher_guide.md` and `docs/universal_fetcher_walkthrough.md` for input format and workflow.

### 4. `fetch_ssga_holdings.py`
**Purpose:** Fetches holdings data for SSGA (State Street Global Advisors) ETFs. Used for portfolio construction, holdings analysis, or ETF research.
**Data Source:** SSGA ETF holdings (see `data/README.md` for location and update status).
**Replication:** Refer to `docs/data_schema.md` for holdings data format.

### 5. `mvo_frameork.py`
**Purpose:** Implements a basic Mean-Variance Optimization (MVO) framework for portfolio construction and risk analysis. Useful for portfolio managers and quantitative researchers.
**Data Source:** Processed returns and asset data in `data/processed/`.
**Replication:** See `docs/compute_returns_analysis.md` for returns and risk metric calculation.

### 6. `prepare_core_assets.py`
**Purpose:** Prepares and processes core asset data for use in analysis and reporting. May include data cleaning, formatting, or aggregation steps.
**Data Source:** Core asset files in `data/raw/core_assets/` and processed outputs in `data/processed/core_assets/`.
**Replication:** Refer to `data/README.md` and `docs/data_schema.md` for asset definitions and processing steps.

### 7. `sector_metrics.py`
**Purpose:** Calculates and reports key metrics for equity sectors, such as performance, volatility, and other summary statistics. Supports sector-level analysis and reporting.
**Data Source:** Processed sector returns in `data/processed/us_equities_returns/`.
**Replication:** See `docs/compute_returns_analysis.md` for metric definitions and calculation methods.

---

## Usage Notes
- All scripts are designed to be run from the project root for correct path resolution.
- Output files are saved in versioned directories for reproducibility.
- For batch workflows, ensure input files (e.g., ticker lists, asset universe JSON) are up to date.
- See each script for specific configuration options and dependencies.

---

## References for Replication and Further Details

- Data directory structure and sources: `data/README.md`
- Returns calculation and schema: `docs/compute_returns_analysis.md`, `docs/data_schema.md`
- Universal fetcher workflow: `docs/universal_fetcher_guide.md`, `docs/universal_fetcher_walkthrough.md`
- Asset universe and input formats: `data/raw/asset_universe.json`, `data/raw/us_equities_tickers_YYYYMMDD/`

For further details, refer to the inline comments in each script or the main project documentation in the `docs/` directory.
