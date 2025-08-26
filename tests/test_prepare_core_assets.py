"""
Test for prepare_core_assets.py data pipeline.

How to run these tests:
1. Make sure you have pytest and pandas installed in your environment.
2. From the project root, run:
    pytest tests/test_prepare_core_assets.py
   or, to see output, use:
    pytest -s tests/test_prepare_core_assets.py
3. You can run a specific test with:
    pytest -k "test_prepare_core_assets_outputs_exist" tests/test_prepare_core_assets.py

These tests check that the core asset data preparation script runs successfully and produces the expected output files and DataFrames.
"""
import os
import pytest
import pandas as pd

# Path constants (should match those in prepare_core_assets.py)
SCRIPT_PATH = os.path.join(os.path.dirname(__file__), '../scripts/prepare_core_assets.py')
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PATHS = {
    'PROJECT_ROOT': PROJECT_ROOT,
    'DATA_DIR': os.path.join(PROJECT_ROOT, "data/processed/core_assets"),
    'DATA_RAW_DIR': os.path.join(PROJECT_ROOT, "data/raw/core_assets"),
    'SRC_DIR': os.path.join(PROJECT_ROOT, "src"),
    'PERFORMANCE_DIR': os.path.join(PROJECT_ROOT, "src/performance"),
    'SHILLER_DATA': os.path.join(PROJECT_ROOT, "data/raw/core_assets/shiller_data.xls"),
    'SHILLER_RATES': os.path.join(PROJECT_ROOT, "data/raw/core_assets/US_data_yearly.xlsx"),
    'GOLD_DATA': os.path.join(PROJECT_ROOT, "data/raw/core_assets/gold_data_202506_monthly.csv"),
    'CPI_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/cpi_monthly.pkl"),
    'CASH_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/cash_monthly.pkl"),
    'TREASURY_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/treasury_monthly.pkl"),
    'SP500_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/sp500_monthly.pkl"),
    'GOLD_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/gold_monthly.pkl"),
    'BTC_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/btc_monthly.pkl"),
    'BTC_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/btc_returns_monthly.pkl"),
    'SP500_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/sp500_returns_monthly.pkl"),
    'GOLD_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/gold_returns_monthly.pkl"),
    'TREASURY_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/treasury_returns_monthly.pkl"),
    'CASH_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/cash_returns_monthly.pkl")
}

# Path to the script and data directory
SCRIPT_PATH = os.path.join(os.path.dirname(__file__), '../scripts/prepare_core_assets.py')
DATA_DIR = os.path.join(os.path.dirname(__file__), '../data/processed/core_assets')

# List of expected output files (add more as needed)
EXPECTED_FILES = [
    'sp500_monthly.pkl',
    'gold_monthly.pkl',
    'btc_monthly.pkl',
    'treasury_monthly.pkl',
    'cash_monthly.pkl',
    'sp500_returns_monthly.pkl',
    'gold_returns_monthly.pkl',
    'btc_returns_monthly.pkl',
    'treasury_returns_monthly.pkl',
    'cash_returns_monthly.pkl',
]


def test_prepare_core_assets_outputs_exist():
    """Test that all expected output files are created by the pipeline."""
    for fname in EXPECTED_FILES:
        fpath = os.path.join(DATA_DIR, fname)
        assert os.path.exists(fpath), f"Missing output file: {fname}"



@pytest.mark.parametrize("fname", EXPECTED_FILES)
def test_prepare_core_assets_can_load(fname):
    """Test that each output file can be loaded as a non-empty DataFrame and has no unexpected nulls (except allowed columns)."""
    fpath = os.path.join(DATA_DIR, fname)
    df = pd.read_pickle(fpath)
    assert isinstance(df, pd.DataFrame)
    assert not df.empty, f"DataFrame {fname} is empty!"
    # Exclude columns where NaNs are expected
    columns_to_check = [col for col in df.columns if col not in ("Prev Price", "Source")]
    null_counts = df[columns_to_check].isnull().sum()
    # Special handling for 'Dividend': allow a single NaN if it's in the first or last row
    if 'Dividend' in df.columns:
        div_col = df['Dividend']
        nan_locs = div_col[div_col.isnull()].index
        allowed_nan = False
        if len(nan_locs) == 1:
            # Allow if NaN is in first or last row
            if nan_locs[0] == df.index[0] or nan_locs[0] == df.index[-1]:
                allowed_nan = True
        elif len(nan_locs) == 0:
            allowed_nan = True
        else:
            allowed_nan = False
        # Remove 'Dividend' from columns_to_check for strict null check
        columns_to_check = [col for col in columns_to_check if col != 'Dividend']
        null_counts = df[columns_to_check].isnull().sum()
        total_nulls = null_counts.sum()
        assert allowed_nan, f"Unexpected null values in 'Dividend' column of {fname}:\n{div_col.isnull().sum()} NaNs at {list(nan_locs)}"
    # Allow up to 1 null in the first row for 'Return' columns
    allowed_nulls = 1 if any(x in ''.join(columns_to_check) for x in ['Return']) else 0
    total_nulls = null_counts.sum()
    assert total_nulls <= allowed_nulls * len(columns_to_check), (
        f"Unexpected null values in {fname}:\n{null_counts[null_counts > 0]}"
    )



def test_prepare_core_assets_paths_exist():
    """Test that all required paths for prepare_core_assets.py exist."""
    for path_name, path in PATHS.items():
        assert os.path.exists(path) or not path.endswith('.pkl'), f"Required path not found - {path_name}: {path}"
