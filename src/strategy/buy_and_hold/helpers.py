"""
buy_and_hold_helpers.py

Helpers for the buy-and-hold backtest engine. This module provides lightweight,
reusable utilities used by `static_buy_and_hold.py` and the legacy `buy_and_hold.py` , including:

- Input validation & alignment: `validate_and_align_single_asset_input`,
    `validate_and_align_multi_asset_inputs` and `validate_and_align_multi_asset_inputs_v1`.
- Frequency inference helper:  `_infer_frequency_v1`.
- Risk-free alignment utilities: `downsample_rf_compound`, `upsample_rf_log_interp`,
    and `align_rf_to_returns`.
- Wealth & yield computation: `_calculate_wealth_path`, `_compute_yields`, and
    `compute_real_wealth_path`.
- Summary helpers and small numerically-stable utilities used by reporting layers.

Keep helpers focused and well-documented; these are intentionally conservative about
resampling/imputation to preserve data provenance.

Upcoming: 
- Decomission: _infer_frequency module

Author: Fatima Ezzahra Jabiri
Created: 2025-06-04
Updated: 2025-09-19
"""

from typing import Optional, Dict, Union
import pandas as pd
pd.set_option('future.no_silent_downcasting', True)
import numpy as np
import re
from typing import Union
from pandas.tseries import offsets


def _infer_frequency_v1(
    df: Union[pd.DataFrame, pd.Series],
    daily_convention: str = "business",
    details: bool = False,
) -> Union[int, tuple]:
    """
    Improved frequency inference wrapper.

  
    - returns median-based fallback (more robust to outliers)
    - explicit handling for 1- and 2-point series
    - optional `details=True` to return (ppy, reason) where reason is a short code
    - normalizes timezone-aware indices to UTC-naive before inference

    Returns:
      int or (int, str)
    """

    # Basic validation and index extraction
    if not hasattr(df, "index") or not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input must have a pandas DatetimeIndex")

    # Normalize index: sort, drop duplicates, convert to UTC and remove tz
    idx = pd.DatetimeIndex(df.index).sort_values().unique()
    if idx.tz is not None:
        idx = idx.tz_convert(None)

    # Too short series
    if idx.size < 2:
        if details:
            return 12, "too_short"
        return 12
    if idx.size == 2:
        # With two points we can compute a single delta; be conservative and return monthly
        if details:
            return 12, "two_points"
        return 12

    # daily helper
    def _daily_ppy() -> int:
        return 365 if daily_convention.lower() == "calendar" else 252

    # 1) Try pandas frequency inference with better alias handling
    freq = pd.infer_freq(idx)
    if freq:
        try:
            off = pd.tseries.frequencies.to_offset(freq)
        except Exception:
            off = None
        if off is not None:
            # Business day vs calendar day
            if isinstance(off, offsets.BusinessDay):
                if details:
                    return 252, "infer_businessday"
                return 252
            if isinstance(off, offsets.Day):
                if details:
                    return _daily_ppy(), "infer_day"
                return _daily_ppy()
            if isinstance(off, offsets.Week):
                if details:
                    return 52, "infer_week"
                return 52
            if isinstance(off, (offsets.MonthBegin, offsets.MonthEnd, offsets.BMonthBegin, offsets.BMonthEnd)):
                if details:
                    return 12, "infer_month"
                return 12
            if isinstance(off, (offsets.QuarterBegin, offsets.QuarterEnd)):
                if details:
                    return 4, "infer_quarter"
                return 4
            if isinstance(off, (offsets.YearBegin, offsets.YearEnd)):
                if details:
                    return 1, "infer_year"
                return 1

    # 2) Fallback: use median delta (robust) and MAD to detect multimodal/irregular series
    deltas_days = pd.Series(idx).diff().iloc[1:].dt.total_seconds().div(24 * 3600)
    med_days = float(deltas_days.median())
    mad = float((deltas_days - med_days).abs().median())

    # If the series is noisy but median near daily/weekly thresholds, still pick nearest
    # Map thresholds → PPY
    if med_days <= 3.5:
        if details:
            return _daily_ppy(), "median_daily"
        return _daily_ppy()
    if med_days <= 7.5:
        if details:
            return 52, "median_week"
        return 52
    if med_days <= 31.5:
        if details:
            return 12, "median_month"
        return 12
    if med_days <= 95.0:
        if details:
            return 4, "median_quarter"
        return 4
    if details:
        return 1, "median_year"
    return 1



# === Single-Asset Helper: Validate and Align Input ===  (TESTED)
def validate_and_align_single_asset_input(
    df,
    asset_type=None,
    start_date=None,
    end_date=None,
    real_returns=False,
    cpi_series=None,
    main_return_candidates=None
):
    """
    Validate and align single-asset input for buy-and-hold backtesting.
    - Converts Series to DataFrame with correct column name based on asset_type.
    - Ensures DatetimeIndex, month-end, non-empty, and correct columns.
    - Applies date filters.
    - Checks for NaNs (single leading NaN in main return, none elsewhere).
    - Checks for CPI if real_returns=True.
    Returns a cleaned, validated DataFrame.
    """

    # Normalize Series to DataFrame
    if isinstance(df, pd.Series):
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("Series index must be a DatetimeIndex")
        col_name = "Price Monthly Return"
        if asset_type == "fixed_income" or asset_type == "cash":
            col_name = "Principal Monthly Return"
        df = pd.DataFrame({col_name: df})
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame or Series convertible to DataFrame")
    # Must not be empty
    if df.empty or len(df.columns) == 0:
        raise ValueError("Unsupported input format: DataFrame is empty or missing required columns.")
    # Must have DatetimeIndex and all month-end
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Input DataFrame index must be a DatetimeIndex with month-end labels.")
    if not all(df.index.is_month_end):
        raise ValueError("All index values must be month-end (ME) dates.")
    # Apply date filters
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]
    # Main return column logic
    float_cols = df.select_dtypes(include=[float]).columns
    if main_return_candidates is None:
        main_return_candidates = ["Total Monthly Return", "Price Monthly Return", "Principal Monthly Return"]
    main_ret_col = None
    for candidate in main_return_candidates:
        if candidate in df.columns:
            main_ret_col = candidate
            break
    if main_ret_col:
        col = df[main_ret_col]
        if col.isnull().sum() > 1 or (col.isnull().sum() == 1 and not col.isnull().iloc[0]):
            raise ValueError(f"NaN detected in {main_ret_col} column (only a single leading NaN is allowed).")
        for c in float_cols:
            if c == main_ret_col:
                continue
            if df[c].isnull().any():
                raise ValueError(f"Input DataFrame contains NaN values in column: {c}")
    else:
        if df[float_cols].isnull().any().any():
            raise ValueError("Input DataFrame contains NaN values in returns or CPI columns.")
    # CPI validation if real_returns
    if real_returns:
        cpi_available = (cpi_series is not None) or (isinstance(df, pd.DataFrame) and "CPI" in df.columns)
        if not cpi_available:
            raise ValueError("real_returns=True requires either cpi_series or 'CPI' column in df")
    return df.copy()

# === Multi-Asset Helper: Validate and Align Inputs === # (TESTED)
def validate_and_align_multi_asset_inputs(
    returns_df: pd.DataFrame,
    weights,
    cashflows_df: pd.DataFrame = None,
    cpi_series: pd.Series = None,
    start_date=None,
    end_date=None
) -> tuple:
    """
    Validate and align returns_df, cashflows_df (if present), weights, and cpi_series for multi-asset backtesting.

    - Ensures all indices are DatetimeIndex, strictly month-end, and identical.
    - Ensures all columns match and are in the same order as weights.
    - Ensures no NaNs except possibly a single leading NaN per asset in returns_df.
    - Ensures weights sum to 1 and are aligned to columns.
    - Ensures cashflows_df (if present) matches returns_df in index/columns.
    - Ensures cpi_series (if present) matches index and has no NaNs.

    Returns:
        (returns_df_aligned, weights_aligned, cashflows_df_aligned, cpi_series_aligned)
    """

    # Apply date filters to all relevant DataFrames/Series
    if start_date:
        returns_df = returns_df[returns_df.index >= pd.to_datetime(start_date)]
        if cashflows_df is not None:
            cashflows_df = cashflows_df[cashflows_df.index >= pd.to_datetime(start_date)]
        if cpi_series is not None:
            cpi_series = cpi_series[cpi_series.index >= pd.to_datetime(start_date)]
    if end_date:
        returns_df = returns_df[returns_df.index <= pd.to_datetime(end_date)]
        if cashflows_df is not None:
            cashflows_df = cashflows_df[cashflows_df.index <= pd.to_datetime(end_date)]
        if cpi_series is not None:
            cpi_series = cpi_series[cpi_series.index <= pd.to_datetime(end_date)]

    # Validate returns_df
    if not isinstance(returns_df, pd.DataFrame):
        raise TypeError("returns_df must be a pandas DataFrame")
    if returns_df.empty:
        raise ValueError("returns_df must not be empty.")
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        raise TypeError("returns_df index must be a pandas DatetimeIndex")
    if not all(returns_df.index.is_month_end):
        raise ValueError("All index values in returns_df must be month-end (ME) dates.")
    if returns_df.columns.duplicated().any():
        raise ValueError("returns_df columns must be unique.")
    # No missing values except possibly a single leading NaN per column
    for col in returns_df.columns:
        s = returns_df[col]
        n_nan = s.isnull().sum()
        if n_nan > 1 or (n_nan == 1 and not s.isnull().iloc[0]):
            raise ValueError(f"NaN detected in returns_df column '{col}' (only a single leading NaN is allowed).")

    # Validate weights
    if isinstance(weights, np.ndarray):
        weights = pd.Series(weights, index=returns_df.columns)
    elif isinstance(weights, pd.Series):
        weights = weights.reindex(returns_df.columns)
    else:
        raise TypeError("weights must be a numpy array or pandas Series")
    if weights.isnull().any():
        raise ValueError("weights must have a value for every asset in returns_df columns")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"weights must sum to 1.0 (got {weights.sum()})")

    # Validate cashflows_df if present
    if cashflows_df is not None:
        if not isinstance(cashflows_df, pd.DataFrame):
            raise TypeError("cashflows_df must be a pandas DataFrame")
        if not cashflows_df.index.equals(returns_df.index):
            raise ValueError("cashflows_df index must match returns_df index")
        if not all(cashflows_df.columns == returns_df.columns):
            raise ValueError("cashflows_df columns must match returns_df columns and order")
        if cashflows_df.isnull().any().any():
            raise ValueError("cashflows_df must not contain NaNs")

    # Validate cpi_series if present
    if cpi_series is not None:
        if not isinstance(cpi_series, pd.Series):
            raise TypeError("cpi_series must be a pandas Series")
        if not cpi_series.index.equals(returns_df.index):
            raise ValueError("cpi_series index must match returns_df index")
        if cpi_series.isnull().any():
            raise ValueError("cpi_series must not contain NaNs")
        if (cpi_series <= 0).any():
            raise ValueError("cpi_series must be positive")
        
    return returns_df, weights, cashflows_df, cpi_series


# === Multi-Asset Helper: Validate and Align Inputs v1 === # (TESTED)
def validate_and_align_multi_asset_inputs_v1(
    returns_df: pd.DataFrame,
    weights,
    cashflows_df: pd.DataFrame = None,
    cpi_series: pd.Series = None,
    rf_series: pd.Series = None,
    start_date=None,
    end_date=None,
    cpi_resample_method: str = 'native',
    allow_cpi_impute: bool = False,
    rf_allow_impute: bool = False,
    rf_impute_method: str = 'log_interp',
    return_diagnostics: bool = False,
) -> tuple:
    """Validate and align multi-asset inputs for buy-and-hold backtests.

        Contract (short):
        - Primary timeline is taken from ``returns_df``. All other inputs (``cashflows_df``,
            ``cpi_series``, ``rf_series``) are validated and (optionally) resampled to match
            the returns timeline.

        Inputs:
        - returns_df (pd.DataFrame): periods x assets returns DataFrame. Index must be
            a pandas DatetimeIndex; frequency is inferred and must be one of supported
            periodicities (daily/weekly/monthly/quarterly/yearly).
        - weights (np.ndarray or pd.Series): weights aligned to returns_df.columns; must
            have no missing values and sum to 1.0.
        - cashflows_df (optional, pd.DataFrame): per-asset cashflows at arbitrary
            timestamps; when finer than returns_df, events are summed within each returns
            period; when coarser, events are assigned to the containing returns period.
        - cpi_series (optional, pd.Series): price-level CPI series used for real returns.
            Default behaviour is conservative: ``cpi_resample_method='native'`` leaves CPI
            unchanged. Upsampling/resampling is available via the ``cpi_resample_method``
            parameter (see below). Imputation must be explicitly allowed via
            ``allow_cpi_impute``.
        - rf_series (optional, pd.Series): risk-free rate series. If its frequency differs
            from returns_df the function will align it automatically using the geometric
            aligner:
                - Downsample (higher-frequency -> lower-frequency): geometric compounding
                    across the target period (prod(1+r_t)-1). Method reported as
                    ``'compound_down'`` in diagnostics.
                - Upsample (lower-frequency -> higher-frequency): log-linear interpolation
                    on (1+r) values, producing intermediate effective rates (no simple ffill).
                    Method reported as ``'log_interp_up'`` or similar in diagnostics.

        Parameters (notable):
        - cpi_resample_method (str): 'native' (default) or other supported methods passed
            to the CPI resampler. The default conservative policy is to NOT upsample CPI.
        - allow_cpi_impute (bool): when True, allows controlled imputation/extrapolation
            during CPI resampling.
        - return_diagnostics (bool): when True the function returns a diagnostics dict
            as an extra return value containing inferred frequencies, resampling methods,
            and imputation flags.

        Return values (two forms):
        - If ``return_diagnostics=False`` (default): returns
                (returns_df_aligned, weights_aligned, cashflows_df_aligned, cpi_series_aligned, rf_series_aligned)
        - If ``return_diagnostics=True``: returns the five items above plus a diagnostics
            dict as the final value:
                (returns_df_aligned, weights_aligned, cashflows_df_aligned, cpi_series_aligned, rf_series_aligned, diagnostics)

        Diagnostics keys (present when ``return_diagnostics=True``):
        - 'returns_freq_inferred' : inferred periods-per-year for returns_df (int)
        - 'cpi_freq_inferred' : inferred periods-per-year for cpi_series (int or None)
        - 'rf_freq_inferred' : inferred periods-per-year for rf_series (int or None)
        - 'cpi_resampling_method' : method used for CPI resampling (str)
        - 'cpi_imputed' : whether CPI was imputed (bool)
        - 'cpi_imputed_details' : dict with extra info if imputed
        - 'rf_resampling_method' : method used for rf alignment ('native', 'compound_down', 'log_interp_up')
        - 'rf_imputed' : whether rf was imputed/upsampled (bool)
        - 'rf_imputed_details' : dict with extra info if imputed

        Notes and error modes:
        - The function is conservative by default: CPI is left unchanged unless an
            explicit resampling method is requested and imputation is allowed.
        - RF alignment uses geometric methods (no naive arithmetic averaging) to be
            future-proof and consistent with period-to-period compounding semantics.
        - If required resampling cannot be performed without imputation and imputation
            is not allowed, a ValueError is raised.

    """

    # Apply date filters to all relevant DataFrames/Series
    if start_date:
        returns_df = returns_df[returns_df.index >= pd.to_datetime(start_date)]
        if cashflows_df is not None:
            cashflows_df = cashflows_df[cashflows_df.index >= pd.to_datetime(start_date)]
        if cpi_series is not None:
            cpi_series = cpi_series[cpi_series.index >= pd.to_datetime(start_date)]
    if end_date:
        returns_df = returns_df[returns_df.index <= pd.to_datetime(end_date)]
        if cashflows_df is not None:
            cashflows_df = cashflows_df[cashflows_df.index <= pd.to_datetime(end_date)]
        if cpi_series is not None:
            cpi_series = cpi_series[cpi_series.index <= pd.to_datetime(end_date)]

    # Validate returns_df
    if not isinstance(returns_df, pd.DataFrame):
        raise TypeError("returns_df must be a pandas DataFrame")
    if returns_df.empty:
        raise ValueError("returns_df must not be empty.")
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        raise TypeError("returns_df index must be a pandas DatetimeIndex")
    # Frequency-flexible validation: infer periodicity and accept daily/weekly/monthly/quarterly/yearly
    ppy = _infer_frequency_v1(returns_df)
    allowed_ppy = {1, 4, 12, 52, 252, 365}
    if ppy not in allowed_ppy:
        raise ValueError(f"Inferred frequency ({ppy} periods/year) is not supported; expected one of {sorted(allowed_ppy)}")
    if returns_df.columns.duplicated().any():
        raise ValueError("returns_df columns must be unique.")
    # No missing values except possibly a single leading NaN per column
    for col in returns_df.columns:
        s = returns_df[col]
        n_nan = s.isnull().sum()
        if n_nan > 1 or (n_nan == 1 and not s.isnull().iloc[0]):
            raise ValueError(f"NaN detected in returns_df column '{col}' (only a single leading NaN is allowed).")

    # Validate weights
    if isinstance(weights, np.ndarray):
        weights = pd.Series(weights, index=returns_df.columns)
    elif isinstance(weights, pd.Series):
        weights = weights.reindex(returns_df.columns)
    else:
        raise TypeError("weights must be a numpy array or pandas Series")
    if weights.isnull().any():
        raise ValueError("weights must have a value for every asset in returns_df columns")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"weights must sum to 1.0 (got {weights.sum()})")

    # Validate and align cashflows_df if present
    if cashflows_df is not None:
        if not isinstance(cashflows_df, pd.DataFrame):
            raise TypeError("cashflows_df must be a pandas DataFrame")

        # Allow cashflows at a different periodicity than returns_df.
        # Strategy: use returns_df as the canonical timeline. If cashflows are finer than
        # returns (e.g. daily CF vs monthly returns) -> sum CFs within each return period.
        # If cashflows are coarser than returns (e.g. quarterly CF vs monthly returns) ->
        # assign the cashflow to the return-period that contains the cashflow date (no prorating).

        # Ensure DatetimeIndex
        if not isinstance(cashflows_df.index, pd.DatetimeIndex):
            raise TypeError("cashflows_df index must be a pandas DatetimeIndex")

        # Ensure columns alignable to returns_df columns
        if not set(cashflows_df.columns).issubset(set(returns_df.columns)):
            raise ValueError("cashflows_df columns must be a subset of returns_df columns")

        # Reorder/add missing columns with zeros so final DF matches exactly returns_df.columns
        missing_cols = [c for c in returns_df.columns if c not in cashflows_df.columns]
        if missing_cols:
            # add missing columns as zeros
            for c in missing_cols:
                cashflows_df[c] = 0.0
        # Keep only columns present in returns_df and reorder
        cashflows_df = cashflows_df[returns_df.columns]

        # Treat NaNs in cashflows as zeros (sparse events)
        if cashflows_df.isnull().any().any():
            cashflows_df = cashflows_df.fillna(0.0)

        # If cashflows already share the same index, keep as-is but ensure types
        if cashflows_df.index.equals(returns_df.index):
            # Ensure numeric dtype
            cashflows_df = cashflows_df.astype(float)
        else:
            # Map cashflows into returns_df periods using grouping by the returns frequency
            ppy = _infer_frequency_v1(returns_df)
            # Map ppy -> pandas freq alias (simple mapping consistent with _infer_frequency)
            # Map ppy -> pandas freq alias (use standard aliases; prefer business-day 'B' for 252)
            def _ppy_to_offset(ppy_val: int):
                """Return a pandas offset object appropriate for the inferred periods-per-year.

                Always return an offsets.BaseOffset (or similar) so it can be used
                directly with pd.Grouper(freq=offset, ...).
                """
                if ppy_val == 252:
                    return offsets.BusinessDay()
                if ppy_val == 365:
                    return offsets.Day()
                if ppy_val == 52:
                    return offsets.Week()
                if ppy_val == 12:
                    return offsets.MonthEnd()
                if ppy_val == 4:
                    return offsets.QuarterEnd()
                if ppy_val == 1:
                    return offsets.YearEnd()
                # default fallback: month-end
                return offsets.MonthEnd()

            target_freq = _ppy_to_offset(ppy)

            # Sort and coalesce duplicate timestamps in cashflows (sum duplicates)
            cashflows_df = cashflows_df.sort_index()
            if cashflows_df.index.has_duplicates:
                cashflows_df = cashflows_df.groupby(cashflows_df.index).sum()

            # Frequency-aware buffer (smaller than 1 year for higher-frequency data)
            if ppy in (252, 365):
                buffer_days = 14
            elif ppy == 52:
                buffer_days = 21
            elif ppy == 12:
                buffer_days = 92
            elif ppy == 4:
                buffer_days = 180
            else:
                buffer_days = 366

            # Drop cashflow rows that are completely outside the returns range (with buffer)
            start_ret, end_ret = returns_df.index[0], returns_df.index[-1]
            mask_in_range = (cashflows_df.index >= start_ret - pd.Timedelta(days=buffer_days)) & (cashflows_df.index <= end_ret + pd.Timedelta(days=buffer_days))
            if not mask_in_range.all():
                cashflows_df = cashflows_df.loc[mask_in_range]

            # Group by target periods (label at period end) and sum events in each bucket
            grouped = cashflows_df.groupby(pd.Grouper(freq=target_freq, label='right', closed='right')).sum()

            # Reindex grouped result to returns_df.index and fill zeros
            cashflows_df = grouped.reindex(returns_df.index).fillna(0.0).astype(float)

    # Validate cpi_series if present
    diagnostics = {}
    if cpi_series is not None:
        # Basic type checks
        if not isinstance(cpi_series, pd.Series):
            raise TypeError("cpi_series must be a pandas Series")
        if not isinstance(cpi_series.index, pd.DatetimeIndex):
            raise TypeError("cpi_series must have a DatetimeIndex")
        if (cpi_series <= 0).any():
            raise ValueError("cpi_series must be positive")

        # Infer frequency for diagnostics
        try:
            cpi_ppy = _infer_frequency_v1(cpi_series)
        except Exception:
            cpi_ppy = None
        diagnostics['cpi_freq_inferred'] = cpi_ppy
        diagnostics['cpi_original_index'] = cpi_series.index

        # Conservative default: do not upsample. Use resampling only if requested.
        from src.shared.standardize_data import resample_cpi_to_target

        if cpi_resample_method is None:
            cpi_resample_method = 'native'

        diagnostics['cpi_resampling_method'] = cpi_resample_method
        diagnostics['cpi_imputed'] = False
        diagnostics['cpi_imputed_details'] = None

        # If caller left method as 'native' but explicitly allowed imputation,
        # attempt a conservative upsample (log-linear interpolation) when indexes differ.
        if cpi_resample_method == 'native':
            if allow_cpi_impute and not cpi_series.index.equals(returns_df.index):
                # choose a conservative default upsampling method
                chosen_method = 'log_interp'
                try:
                    aligned_cpi = resample_cpi_to_target(cpi_series, returns_df.index, method=chosen_method, allow_impute=True)
                    diagnostics['cpi_resampling_method'] = chosen_method
                    diagnostics['cpi_imputed'] = True
                    diagnostics['cpi_imputed_details'] = {'method': chosen_method}
                except Exception as e:
                    raise ValueError(f"Failed to resample CPI with default method={chosen_method}: {e}")
            else:
                # leave cpi_series unchanged; caller may handle mismatched indexes when computing real returns
                aligned_cpi = cpi_series
        else:
            # Request an aligned CPI series at returns_df.index or at least compatible frequency
            try:
                aligned_cpi = resample_cpi_to_target(cpi_series, returns_df.index, method=cpi_resample_method, allow_impute=allow_cpi_impute)
                diagnostics['cpi_imputed'] = (cpi_resample_method in {'ffill', 'log_interp'})
                diagnostics['cpi_imputed_details'] = {'method': cpi_resample_method}
            except Exception as e:
                raise ValueError(f"Failed to resample CPI with method={cpi_resample_method}: {e}")

        # Final checks on aligned CPI
        if aligned_cpi is not None and aligned_cpi.isnull().any():
            # If imputed, allow NaNs only if imputation requested; otherwise raise
            if not diagnostics.get('cpi_imputed', False):
                raise ValueError("Aligned cpi_series contains NaNs; review CPI input or choose resampling method")

        # Replace cpi_series with aligned version for downstream processing
        cpi_series = aligned_cpi

        # Backwards-compatible diagnostic alias for older callers/tests that expect
        # the short key 'resampling_method' rather than the newer
        # 'cpi_resampling_method'. Keep explicit check to avoid overwriting any
        # preexisting user-provided diagnostics.
        if 'cpi_resampling_method' in diagnostics and 'resampling_method' not in diagnostics:
            diagnostics['resampling_method'] = diagnostics['cpi_resampling_method']

    # === Validate & align rf_series (risk-free) if present ===
    # Use the geometric aligner (downsample by compounding or upsample via log-linear interpolation).
    if rf_series is not None:
        try:
            rf_aligned, rf_diag = align_rf_to_returns(
                rf_series,
                returns_df.index,
                allow_impute=bool(rf_allow_impute or allow_cpi_impute),
                impute_method=rf_impute_method,
            )
        except Exception as e:
            raise ValueError(f"Failed to align rf_series to returns index: {e}") from e

        # Merge diagnostics
        if isinstance(rf_diag, dict):
            diagnostics.update(rf_diag)

        rf_series = rf_aligned

    if return_diagnostics:
        return returns_df, weights, cashflows_df, cpi_series, rf_series, diagnostics
    

    return returns_df, weights, cashflows_df, cpi_series, rf_series



# === Multi-Asset Helper: Validate and Align Inputs v2 === # (NOT TESTED)
def validate_and_align_multi_asset_inputs_v2(
    returns_df: pd.DataFrame,
    weights,
    cashflows_df: pd.DataFrame = None,
    cpi_series: pd.Series = None,
    rf_series: pd.Series = None,
    start_date=None,
    end_date=None,
    cpi_resample_method: str = 'native',
    allow_cpi_impute: bool = False,
    rf_allow_impute: bool = False,
    rf_impute_method: str = 'log_interp',
    return_diagnostics: bool = False,
) -> tuple:
    """Relaxed validate and align multi-asset inputs, single column or Series support included,  for buy-and-hold backtests.

        Contract (short):
        - Primary timeline is taken from ``returns_df``. All other inputs (``cashflows_df``,
            ``cpi_series``, ``rf_series``) are validated and (optionally) resampled to match
            the returns timeline.

        Inputs:
        - returns_df (pd.DataFrame): periods x assets returns DataFrame. Index must be
            a pandas DatetimeIndex; frequency is inferred and must be one of supported
            periodicities (daily/weekly/monthly/quarterly/yearly).
        - weights (np.ndarray or pd.Series): weights aligned to returns_df.columns; must
            have no missing values and sum to 1.0.
        - cashflows_df (optional, pd.DataFrame): per-asset cashflows at arbitrary
            timestamps; when finer than returns_df, events are summed within each returns
            period; when coarser, events are assigned to the containing returns period.
        - cpi_series (optional, pd.Series): price-level CPI series used for real returns.
            Default behaviour is conservative: ``cpi_resample_method='native'`` leaves CPI
            unchanged. Upsampling/resampling is available via the ``cpi_resample_method``
            parameter (see below). Imputation must be explicitly allowed via
            ``allow_cpi_impute``.
        - rf_series (optional, pd.Series): risk-free rate series. If its frequency differs
            from returns_df the function will align it automatically using the geometric
            aligner:
                - Downsample (higher-frequency -> lower-frequency): geometric compounding
                    across the target period (prod(1+r_t)-1). Method reported as
                    ``'compound_down'`` in diagnostics.
                - Upsample (lower-frequency -> higher-frequency): log-linear interpolation
                    on (1+r) values, producing intermediate effective rates (no simple ffill).
                    Method reported as ``'log_interp_up'`` or similar in diagnostics.

        Parameters (notable):
        - cpi_resample_method (str): 'native' (default) or other supported methods passed
            to the CPI resampler. The default conservative policy is to NOT upsample CPI.
        - allow_cpi_impute (bool): when True, allows controlled imputation/extrapolation
            during CPI resampling.
        - return_diagnostics (bool): when True the function returns a diagnostics dict
            as an extra return value containing inferred frequencies, resampling methods,
            and imputation flags.

        Return values (two forms):
        - If ``return_diagnostics=False`` (default): returns
                (returns_df_aligned, weights_aligned, cashflows_df_aligned, cpi_series_aligned, rf_series_aligned)
        - If ``return_diagnostics=True``: returns the five items above plus a diagnostics
            dict as the final value:
                (returns_df_aligned, weights_aligned, cashflows_df_aligned, cpi_series_aligned, rf_series_aligned, diagnostics)

        Diagnostics keys (present when ``return_diagnostics=True``):
        - 'returns_freq_inferred' : inferred periods-per-year for returns_df (int)
        - 'cpi_freq_inferred' : inferred periods-per-year for cpi_series (int or None)
        - 'rf_freq_inferred' : inferred periods-per-year for rf_series (int or None)
        - 'cpi_resampling_method' : method used for CPI resampling (str)
        - 'cpi_imputed' : whether CPI was imputed (bool)
        - 'cpi_imputed_details' : dict with extra info if imputed
        - 'rf_resampling_method' : method used for rf alignment ('native', 'compound_down', 'log_interp_up')
        - 'rf_imputed' : whether rf was imputed/upsampled (bool)
        - 'rf_imputed_details' : dict with extra info if imputed

        Notes and error modes:
        - The function is conservative by default: CPI is left unchanged unless an
            explicit resampling method is requested and imputation is allowed.
        - RF alignment uses geometric methods (no naive arithmetic averaging) to be
            future-proof and consistent with period-to-period compounding semantics.
        - If required resampling cannot be performed without imputation and imputation
            is not allowed, a ValueError is raised.

    """

    # Apply date filters to all relevant DataFrames/Series
    if start_date:
        returns_df = returns_df[returns_df.index >= pd.to_datetime(start_date)]
        if cashflows_df is not None:
            cashflows_df = cashflows_df[cashflows_df.index >= pd.to_datetime(start_date)]
        if cpi_series is not None:
            #cpi_series = cpi_series[cpi_series.index >= pd.to_datetime(start_date)]
            #if cpi_series is not None:
            sd = pd.to_datetime(start_date)
            # Include the last CPI observation on/BEFORE start_date so mid-period days can be filled.
            if len(cpi_series) > 0:
                # If there is any CPI history before/at start_date, keep from that prior anchor.
                if sd >= cpi_series.index.min():
                    prior_anchor = cpi_series.loc[:sd].index.max()
                    # If prior_anchor exists, slice from there; else fall back to sd
                    if pd.notna(prior_anchor):
                        cpi_series = cpi_series[cpi_series.index >= prior_anchor]
                    else:
                        cpi_series = cpi_series[cpi_series.index >= sd]
    if end_date:
        returns_df = returns_df[returns_df.index <= pd.to_datetime(end_date)]
        if cashflows_df is not None:
            cashflows_df = cashflows_df[cashflows_df.index <= pd.to_datetime(end_date)]
        if cpi_series is not None:
            cpi_series = cpi_series[cpi_series.index <= pd.to_datetime(end_date)]

    
    
    # Validate returns_df

    # Raise error if returns_df not pd.Series or not pd.DataFrame
    if not isinstance(returns_df, (pd.DataFrame, pd.Series)):
        raise TypeError("returns_df must be a pandas DataFrame or Series")

    if returns_df.empty:
        raise ValueError("returns_df must not be empty.")
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        raise TypeError("returns_df index must be a pandas DatetimeIndex")

    if isinstance(returns_df, pd.Series) or (isinstance(returns_df, pd.DataFrame) and len(returns_df.columns) == 1):
        
        # Convert single-column DataFrame or Series to DataFrame with one column
        if isinstance(returns_df, pd.Series):
            returns_df = returns_df.to_frame(name='Returns')
        else:
            # dot not change original column name if DataFrame has a single column
            returns_df.columns = returns_df.columns
        

        # treat weights as a single weight of 1.0
        weights = pd.Series([1.0], index=returns_df.columns)    

    # Frequency-flexible validation: infer periodicity and accept daily/weekly/monthly/quarterly/yearly
    ppy = _infer_frequency_v1(returns_df)
    allowed_ppy = {1, 4, 12, 52, 252, 365}
    if ppy not in allowed_ppy:
        raise ValueError(f"Inferred frequency ({ppy} periods/year) is not supported; expected one of {sorted(allowed_ppy)}")
    if returns_df.columns.duplicated().any():
        raise ValueError("returns_df columns must be unique.")
    # No missing values except possibly a single leading NaN per column
    for col in returns_df.columns:
        s = returns_df[col]
        n_nan = s.isnull().sum()
        if n_nan > 1 or (n_nan == 1 and not s.isnull().iloc[0]):
            raise ValueError(f"NaN detected in returns_df column '{col}' (only a single leading NaN is allowed).")

    # Validate weights
    if isinstance(weights, np.ndarray):
        weights = pd.Series(weights, index=returns_df.columns)
    elif isinstance(weights, pd.Series):
        weights = weights.reindex(returns_df.columns)
    else:
        raise TypeError("weights must be a numpy array or pandas Series")
    if weights.isnull().any():
        raise ValueError("weights must have a value for every asset in returns_df columns")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"weights must sum to 1.0 (got {weights.sum()})")

    # Validate and align cashflows_df if present
    if cashflows_df is not None:

        # Validate cashflows_df
        if not isinstance(cashflows_df, (pd.DataFrame, pd.Series)):
            raise TypeError("cashflows_df must be a pandas DataFrame or Series")

        # Ensure DatetimeIndex
        if not isinstance(cashflows_df.index, pd.DatetimeIndex):
            raise TypeError("cashflows_df index must be a pandas DatetimeIndex")
        
        if len(returns_df.columns) == 1:
            # treat the single-column DataFrame or Series case
            if isinstance(cashflows_df, pd.Series):
                cashflows_df = cashflows_df.to_frame(name='Cashflows')
            elif isinstance(cashflows_df, pd.DataFrame) and len(cashflows_df.columns) == 1:
                # dot not change original column name if DataFrame has a single column
                cashflows_df.columns = cashflows_df.columns
            else:
                raise ValueError("When returns_df has a single column, cashflows_df must be a single-column DataFrame or Series")

        
        # Allow cashflows at a different periodicity than returns_df.
        # Strategy: use returns_df as the canonical timeline. If cashflows are finer than
        # returns (e.g. daily CF vs monthly returns) -> sum CFs within each return period.
        # If cashflows are coarser than returns (e.g. quarterly CF vs monthly returns) ->
        # assign the cashflow to the return-period that contains the cashflow date (no prorating).

        
        else: 

            # Reorder/add missing columns with zeros so final DF matches exactly returns_df.columns
            missing_cols = [c for c in returns_df.columns if c not in cashflows_df.columns]
            if missing_cols:
                # add missing columns as zeros
                for c in missing_cols:
                    cashflows_df[c] = 0.0
            # Keep only columns present in returns_df and reorder
            cashflows_df = cashflows_df[returns_df.columns]

        # Treat NaNs in cashflows as zeros (sparse events)
        if cashflows_df.isnull().any().any():
            cashflows_df = cashflows_df.fillna(0.0)

        # If cashflows already share the same index, keep as-is but ensure types
        if cashflows_df.index.equals(returns_df.index):
            # Ensure numeric dtype
            cashflows_df = cashflows_df.astype(float)
        else:
            # Map cashflows into returns_df periods using grouping by the returns frequency
            ppy = _infer_frequency_v1(returns_df)
            # Map ppy -> pandas freq alias (simple mapping consistent with _infer_frequency)
            # Map ppy -> pandas freq alias (use standard aliases; prefer business-day 'B' for 252)
            def _ppy_to_offset(ppy_val: int):
                """Return a pandas offset object appropriate for the inferred periods-per-year.

                Always return an offsets.BaseOffset (or similar) so it can be used
                directly with pd.Grouper(freq=offset, ...).
                """
                if ppy_val == 252:
                    return offsets.BusinessDay()
                if ppy_val == 365:
                    return offsets.Day()
                if ppy_val == 52:
                    return offsets.Week()
                if ppy_val == 12:
                    return offsets.MonthEnd()
                if ppy_val == 4:
                    return offsets.QuarterEnd()
                if ppy_val == 1:
                    return offsets.YearEnd()
                # default fallback: month-end
                return offsets.MonthEnd()

            target_freq = _ppy_to_offset(ppy)

            # Sort and coalesce duplicate timestamps in cashflows (sum duplicates)
            cashflows_df = cashflows_df.sort_index()
            if cashflows_df.index.has_duplicates:
                cashflows_df = cashflows_df.groupby(cashflows_df.index).sum()

            # Frequency-aware buffer (smaller than 1 year for higher-frequency data)
            if ppy in (252, 365):
                buffer_days = 14
            elif ppy == 52:
                buffer_days = 21
            elif ppy == 12:
                buffer_days = 92
            elif ppy == 4:
                buffer_days = 180
            else:
                buffer_days = 366

            # Drop cashflow rows that are completely outside the returns range (with buffer)
            start_ret, end_ret = returns_df.index[0], returns_df.index[-1]
            mask_in_range = (cashflows_df.index >= start_ret - pd.Timedelta(days=buffer_days)) & (cashflows_df.index <= end_ret + pd.Timedelta(days=buffer_days))
            if not mask_in_range.all():
                cashflows_df = cashflows_df.loc[mask_in_range]

            # Group by target periods (label at period end) and sum events in each bucket
            grouped = cashflows_df.groupby(pd.Grouper(freq=target_freq, label='right', closed='right')).sum()

            # Reindex grouped result to returns_df.index and fill zeros
            cashflows_df = grouped.reindex(returns_df.index).fillna(0.0).astype(float)

    # Validate cpi_series if present
    diagnostics = {}
    if cpi_series is not None:
        # Basic type checks
        if not isinstance(cpi_series, pd.Series):
            raise TypeError("cpi_series must be a pandas Series")
        if not isinstance(cpi_series.index, pd.DatetimeIndex):
            raise TypeError("cpi_series must have a DatetimeIndex")
        if (cpi_series <= 0).any():
            raise ValueError("cpi_series must be positive")

        # Infer frequency for diagnostics
        try:
            cpi_ppy = _infer_frequency_v1(cpi_series)
        except Exception:
            cpi_ppy = None
        diagnostics['cpi_freq_inferred'] = cpi_ppy
        diagnostics['cpi_original_index'] = cpi_series.index

        # Conservative default: do not upsample. Use resampling only if requested.
        from src.shared.standardize_data import resample_cpi_to_target

        if cpi_resample_method is None:
            cpi_resample_method = 'native'

        diagnostics['cpi_resampling_method'] = cpi_resample_method
        diagnostics['cpi_imputed'] = False
        diagnostics['cpi_imputed_details'] = None

        # If caller left method as 'native' but explicitly allowed imputation,
        # attempt a conservative upsample when indexes differ. Make failures
        # non-fatal: record diagnostics, warn, and drop CPI (set to None).
        import warnings

        # If caller left method as 'native' but explicitly allowed imputation,
        # attempt a conservative upsample (log-linear interpolation) when indexes differ.
        if cpi_resample_method == 'native':
            if allow_cpi_impute and not cpi_series.index.equals(returns_df.index):
                # choose a conservative default upsampling method
                chosen_method = 'last'
                try:
                    aligned_cpi = resample_cpi_to_target(cpi_series, returns_df.index, method=chosen_method, allow_impute=True)
                    diagnostics['cpi_resampling_method'] = chosen_method
                    diagnostics['cpi_imputed'] = True
                    diagnostics['cpi_imputed_details'] = {'method': chosen_method}
                except Exception as e:
                    # Treat this failure as fatal for CPI handling: raise with CPI in message
                    raise ValueError(f"CPI resampling failed with default method={chosen_method}: {e}")
            else:
                # leave cpi_series unchanged; caller may handle mismatched indexes when computing real returns
                aligned_cpi = cpi_series
        else:
            # Request an aligned CPI series at returns_df.index or at least compatible frequency
            try:
                aligned_cpi = resample_cpi_to_target(cpi_series, returns_df.index, method=cpi_resample_method, allow_impute=allow_cpi_impute)
                diagnostics['cpi_imputed'] = (cpi_resample_method in {'ffill', 'log_interp'})
                diagnostics['cpi_imputed_details'] = {'method': cpi_resample_method}
            except Exception as e:
                # Bubble up as an explicit CPI-related error to make failures clear to callers
                raise ValueError(f"CPI resampling failed with method={cpi_resample_method}: {e}")

        # Fill from the start date to the first CPI observation using ffill if needed
        if aligned_cpi is not None and allow_cpi_impute and pd.isna(aligned_cpi.iloc[0]):
            first_valid = aligned_cpi.first_valid_index()
            if first_valid is not None:
                # Only fill leading NaNs up to the first valid point with that first valid value
                aligned_cpi.loc[:first_valid] = aligned_cpi.loc[first_valid]

        # Final checks on aligned CPI: if NaNs remain, warn and drop CPI (make it unavailable)
        if aligned_cpi is not None and aligned_cpi.isnull().any():
            # Remaining NaNs after resampling/imputation are considered fatal for CPI use
            raise ValueError("CPI aligned series contains NaNs after resampling/imputation; cannot compute real returns without complete CPI data.")

        # Replace cpi_series with aligned version for downstream processing (may be None)
        cpi_series = aligned_cpi

        # Backwards-compatible diagnostic alias for older callers/tests that expect
        # the short key 'resampling_method' rather than the newer
        # 'cpi_resampling_method'. Keep explicit check to avoid overwriting any
        # preexisting user-provided diagnostics.
        if 'cpi_resampling_method' in diagnostics and 'resampling_method' not in diagnostics:
            diagnostics['resampling_method'] = diagnostics['cpi_resampling_method']

    # === Validate & align rf_series (risk-free) if present ===
    # Use the geometric aligner (downsample by compounding or upsample via log-linear interpolation).
    if rf_series is not None:
        try:
            rf_aligned, rf_diag = align_rf_to_returns(
                rf_series,
                returns_df.index,
                allow_impute=bool(rf_allow_impute or allow_cpi_impute),
                impute_method=rf_impute_method,
            )
        except Exception as e:
            raise ValueError(f"Failed to align rf_series to returns index: {e}") from e

        # Merge diagnostics
        if isinstance(rf_diag, dict):
            diagnostics.update(rf_diag)

        rf_series = rf_aligned

    if return_diagnostics:
        return returns_df, weights, cashflows_df, cpi_series, rf_series, diagnostics
    

    return returns_df, weights, cashflows_df, cpi_series, rf_series





def downsample_rf_compound(rf_series: pd.Series, target_index: pd.DatetimeIndex) -> pd.Series:
    """
    Downsample a higher-frequency rf_series to the target periods by geometric compounding.

    For each target period P (previous_target, target], compute:
      f_P = prod_{t in P} (1 + r_t)
      r_P = f_P - 1

    Behavior: if no rf observations fall inside a target period, the result for that period is NaN.
    """
    if not isinstance(rf_series, pd.Series):
        raise TypeError("rf_series must be a pandas Series")
    if not isinstance(rf_series.index, pd.DatetimeIndex):
        raise TypeError("rf_series must have a DatetimeIndex")

    rf = rf_series.sort_index()
    if rf.empty:
        return pd.Series(index=target_index, dtype=float)

    out = []
    prev = None
    for tgt in pd.DatetimeIndex(target_index):
        if prev is None:
            # include rf timestamps <= first target
            mask = (rf.index <= tgt)
        else:
            mask = (rf.index > prev) & (rf.index <= tgt)

        if not mask.any():
            out.append(np.nan)
        else:
            factors = 1.0 + rf.loc[mask].astype(float)
            if (factors <= 0).any():
                raise ValueError("rf_series contains non-positive factors (1+rf) in a downsampling bucket; cannot compound")
            prod = float(factors.prod())
            out.append(prod - 1.0)

        prev = tgt

    return pd.Series(out, index=target_index, dtype=float)


def upsample_rf_log_interp(rf_series: pd.Series, target_index: pd.DatetimeIndex, allow_extrapolate: bool = False) -> pd.Series:
    """
    Upsample a lower-frequency rf_series to target_index using log-linear interpolation on cumulative factors.

    Steps:
    - Build cumulative log-factor series L_s = cumsum(log1p(r_s)) at rf timestamps.
    - Reindex L_s to the union of rf timestamps and target_index, interpolate L by time.
    - Extract L at target_index and compute per-period rates via differences:
         r_t = exp(L_t - L_{t-1}) - 1

    Requirements/guards:
    - All (1 + rf) must be positive (log defined).
    - By default does not extrapolate beyond rf_series range; if target_index lies outside rf range and
      allow_extrapolate=False an error is raised.
    """
    if not isinstance(rf_series, pd.Series):
        raise TypeError("rf_series must be a pandas Series")
    if not isinstance(rf_series.index, pd.DatetimeIndex):
        raise TypeError("rf_series must have a DatetimeIndex")

    rf = rf_series.sort_index().astype(float)
    if rf.empty:
        return pd.Series(index=target_index, dtype=float)

    if (1.0 + rf <= 0).any():
        raise ValueError("rf_series has values <= -1 (non-positive factors); cannot perform log interpolation")

    # cumulative log-factor at source timestamps
    log1p = np.log1p(rf)
    cum_log = log1p.cumsum()

    # union index for interpolation
    union_index = pd.DatetimeIndex(sorted(set(cum_log.index).union(set(target_index))))
    cum_log_union = cum_log.reindex(union_index)

    # time-based linear interpolation (works on DatetimeIndex)
    cum_log_interp = cum_log_union.interpolate(method='time')

    # guard: ensure target range is within source unless extrapolate allowed
    src_start, src_end = cum_log.index[0], cum_log.index[-1]
    if not allow_extrapolate:
        if target_index[0] < src_start or target_index[-1] > src_end:
            raise ValueError("target_index falls outside rf_series coverage; enable extrapolation explicitly to proceed")

    # extract cumulative log at target timestamps
    L_target = cum_log_interp.reindex(target_index)

    # compute per-period rates via differences of cumulative log
    L_prev = L_target.shift(1)
    delta = L_target - L_prev
    # first period uses L_target[0] - 0 (anchor at zero)
    if pd.isna(L_prev.iloc[0]):
        L_prev.iloc[0] = 0.0
        delta.iloc[0] = L_target.iloc[0]

    rates = np.exp(delta) - 1.0
    return pd.Series(rates.values, index=target_index, dtype=float)


def align_rf_to_returns(rf_series: pd.Series, returns_index: pd.DatetimeIndex, allow_impute: bool = False, impute_method: str = 'log_interp') -> tuple:
    """
    Align rf_series to returns_index following the agreed policy.

    Returns (rf_aligned, diagnostics)
    diagnostics contains: rf_freq_inferred, rf_original_index, rf_resampling_method, rf_imputed (bool)
    """
    diagnostics = {}
    if rf_series is None:
        return None, diagnostics

    if not isinstance(returns_index, pd.DatetimeIndex):
        raise TypeError("returns_index must be a pandas DatetimeIndex")

    # exact match -> pass-through
    if rf_series.index.equals(returns_index):
        diagnostics['rf_resampling_method'] = 'native'
        diagnostics['rf_imputed'] = False
        diagnostics['rf_original_index'] = rf_series.index
        try:
            diagnostics['rf_freq_inferred'] = _infer_frequency_v1(rf_series)
        except Exception:
            diagnostics['rf_freq_inferred'] = None
        return rf_series.astype(float), diagnostics

    # infer frequencies (ppy) to decide up/down
    try:
        rf_ppy = _infer_frequency_v1(rf_series)
    except Exception:
        rf_ppy = None
    try:
        rets_ppy = _infer_frequency_v1(returns_index.to_series() if hasattr(returns_index, 'to_series') else pd.Series(index=returns_index))
    except Exception:
        rets_ppy = None

    diagnostics['rf_freq_inferred'] = rf_ppy
    diagnostics['rf_original_index'] = rf_series.index

    # If either inference missing, fallback to length comparison
    if rf_ppy is None or rets_ppy is None:
        # crude check: more source timestamps => downsample; fewer => upsample
        if len(rf_series) > len(returns_index):
            method = 'compound_down'
        else:
            method = 'log_interp_up'
    else:
        if rf_ppy > rets_ppy:
            method = 'compound_down'
        elif rf_ppy < rets_ppy:
            method = 'log_interp_up'
        else:
            # same periodicity but different anchors -> attempt log_interp_up as safe route
            method = 'log_interp_up'

    diagnostics['rf_resampling_method'] = method
    diagnostics['rf_imputed'] = False

    if method == 'compound_down':
        aligned = downsample_rf_compound(rf_series, returns_index)
        return aligned, diagnostics

    # upsample
    if not allow_impute:
        raise ValueError("rf_series index does not match returns index and imputation is disabled")
    if impute_method != 'log_interp':
        raise ValueError("unsupported impute_method; only 'log_interp' is allowed")

    # When imputation/extrapolation is explicitly allowed by the caller, permit
    # the log-linear upsampler to extrapolate beyond the RF source range. This
    # is a controlled behaviour gated by the `allow_impute` flag and should be
    # used with caution (documented in the public API).
    aligned = upsample_rf_log_interp(rf_series, returns_index, allow_extrapolate=bool(allow_impute))
    diagnostics['rf_imputed'] = True
    diagnostics['rf_imputed_details'] = {'method': 'log_interp'}
    return aligned, diagnostics


# === Wealth & Yield Computation ===

# (TESTED)
def _calculate_wealth_path(returns: pd.Series, initial_wealth: float = 1.0, include_anchor: bool = True) -> pd.Series:
    """
    Calculate a wealth path under Month-End (ME) convention using a numerically stable schema.

    ME convention:
      - A return labeled YYYY-MM-31 (or month-end) is the return earned during that month.
      - The initial investment occurs at the prior month-end (the 'anchor' point).
      - Therefore, wealth at the first labeled date already includes one month of compounding.

    Args:
        returns         : pd.Series of period returns (decimal), indexed by month-end Timestamps (ME labels).
        initial_wealth  : Starting capital placed at the anchor date (default: 1.0).
        include_anchor  : If True, prepend the anchor date (prev month-end) with value = initial_wealth.

    Returns:
        pd.Series: Wealth path where:
                   - If include_anchor=True, index begins at the anchor (prev month-end) with value = initial_wealth,
                     followed by month-end labels with compounded wealth.
                   - If include_anchor=False, index equals returns.index and the first value equals
                     initial_wealth * (1 + first_return).
    """
    # QIL-STABILITY: Use exp(sum(log1p(r))) for compounding; never naive cumprod
    if returns.empty:
        raise ValueError("returns is empty.")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("returns.index must be a DatetimeIndex.")
    if not returns.index.is_monotonic_increasing:
        returns = returns.sort_index()

    # Stable compounding on ME labels: wealth_me[t] = W0 * exp(sum_{τ<=t} log(1+r_τ))
    log_acc = np.log1p(returns.astype(float)).cumsum()
    wealth_me = np.exp(log_acc) * float(initial_wealth)
    wealth_me.name = f"Wealth (${initial_wealth:,.0f})"

    if not include_anchor:
        # First point is already after applying the first month's return.
        return wealth_me

    # Anchor = previous month-end before the first ME label
    first_label = wealth_me.index[0]
    anchor_date = first_label - pd.offsets.MonthEnd(1)

    anchor = pd.Series([float(initial_wealth)],
                       index=pd.DatetimeIndex([anchor_date]),
                       name=wealth_me.name)

    wealth = pd.concat([anchor, wealth_me])
    return wealth


# === Multi-Asset Helper: Compute Portfolio Returns === (NOT USED - NO NEED TO TEST)
def compute_portfolio_returns(returns_df: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """
    Compute the portfolio return series from asset returns and weights.
    Assumes returns_df and weights are already aligned (columns/order).
    Returns a pd.Series indexed by date.
    """
    return returns_df @ weights

# === Multi-Asset Helper: Compute Portfolio Wealth Path === (NOT USED - NO NEED TO TEST)
def compute_portfolio_wealth_path(portfolio_returns: pd.Series, initial_wealth: float = 1.0) -> pd.Series:
    """
    Compound the portfolio return series into a wealth path using the ME convention.
    Returns a pd.Series indexed by date.
    """
    return _calculate_wealth_path(portfolio_returns, initial_wealth=initial_wealth, include_anchor=False)



# (TESTED)
def compute_real_wealth_path(
    nominal_wealth,
    cpi_series,
    real_base="start",
    principal_path=None,
    accumulated_component=None,
    strategy=None,
    asset_type=None
):
    """
    Universal helper to compute real wealth path by deflating nominal wealth using CPI.
    Handles both single-asset and multi-asset (portfolio) cases.
    Optionally handles accumulated strategies with principal and cashflow components.

    Parameters:
        nominal_wealth: pd.Series (or DataFrame for per-asset, but usually Series)
        cpi_series: pd.Series, aligned to nominal_wealth index
        real_base: str, 'start', 'end', or date string
        principal_path: pd.Series, for accumulated strategies (optional)
        accumulated_component: pd.Series, for accumulated strategies (optional)
        strategy: str, 'total_return', 'accumulated', 'basic' (optional, for logic)
        asset_type: str, 'equity', 'fixed_income', 'cash' (optional, for logic)

    Returns:
        real_wealth: pd.Series (or DataFrame)
        base_date: pd.Timestamp (resolved base date)
        cpi_source: str ("External Series" or "DataFrame Column")
    """
    # Validate CPI
    if cpi_series is None:
        raise ValueError("CPI series must be provided for real returns calculation.")
    if cpi_series.isnull().any():
        raise ValueError("CPI series has missing values for some dates in the wealth path. Cannot calculate real returns without complete CPI data.")
    if (cpi_series <= 0).any():
        raise ValueError("CPI values must be positive")

    # Resolve base CPI
    if real_base == "start":
        base_cpi = cpi_series.iloc[0]
        base_date = cpi_series.index[0]
    elif real_base == "end":
        base_cpi = cpi_series.iloc[-1]
        base_date = cpi_series.index[-1]
    elif isinstance(real_base, str):
        try:
            base_date = pd.to_datetime(real_base)
            if base_date in cpi_series.index:
                base_cpi = cpi_series.loc[base_date]
            else:
                raise ValueError(f"real_base date {real_base} not found in CPI index")
        except Exception as e:
            raise ValueError(f"Invalid real_base: {real_base}") from e
    else:
        raise ValueError(f"Invalid real_base: {real_base}")

    # Compute real wealth
    cpi_factor = cpi_series / base_cpi
    if strategy == 'accumulated' and principal_path is not None and accumulated_component is not None:
        # Deflate both components using same CPI base
        real_principal = principal_path / cpi_factor
        real_accumulated = accumulated_component / cpi_factor
        real_wealth = real_principal + real_accumulated
    else:
        # If nominal_wealth is a DataFrame (per-asset), broadcast cpi_factor along index
        if isinstance(nominal_wealth, pd.DataFrame):
            real_wealth = nominal_wealth.div(cpi_factor, axis=0)
        else:
            real_wealth = nominal_wealth / cpi_factor

    # Keep the returned Series name unset for provenance-free comparisons in tests.
    # Legacy behaviour set a human-friendly name here; keep it None to avoid
    # brittle string differences across callers.
    try:
        real_wealth.name = None
    except Exception:
        pass

    # Guess CPI source (external or DataFrame column)
    cpi_source = None
    if hasattr(cpi_series, 'name') and cpi_series.name == 'CPI':
        cpi_source = "DataFrame Column"
    else:
        cpi_source = "External Series"

    return real_wealth, base_date, cpi_source

# (TESTED)
def _compute_yields(principal_df, sleeves_df, cashflows_df, drifted_weights, weights_aligned, yield_basis="sleeve"):
    """
    Compute per-asset and portfolio yield for the accumulated strategy.
    yield_basis: "sleeve" (default, conservative) or "principal" (risk capital only).
    Handles both single-asset and multi-asset cases.
    Returns:
        per_asset_yield: DataFrame (period yields per asset)
        portfolio_yield: Series (weighted by w_{t-1})
    """
    if yield_basis not in {"sleeve", "principal"}:
        raise ValueError("yield_basis must be 'sleeve' or 'principal'.")


    # Ensure all inputs are DataFrames for consistent handling
    # For single-asset case, standardize column name to 'Asset' to avoid misalignment
    single_asset = False
    if isinstance(principal_df, pd.Series):
        principal_df = principal_df.to_frame(name="Asset")
        single_asset = True
    if isinstance(sleeves_df, pd.Series):
        sleeves_df = sleeves_df.to_frame(name="Asset")
        single_asset = True
    if isinstance(cashflows_df, pd.Series):
        cashflows_df = cashflows_df.to_frame(name="Asset")
        single_asset = True
    # If all are DataFrames but single-asset, also standardize column names
    if not single_asset and principal_df.shape[1] == 1:
        principal_df.columns = ["Asset"]
        sleeves_df.columns = ["Asset"]
        cashflows_df.columns = ["Asset"]

    denom = sleeves_df.shift(1) if yield_basis == "sleeve" else principal_df.shift(1)
    per_asset_yield = cashflows_df.divide(denom).replace([np.inf, -np.inf], np.nan).fillna(0.0).infer_objects(copy=False)

    # Handle single-asset case: weights/drifted_weights may be None or scalars
    if drifted_weights is None:
        prev_w = pd.DataFrame(1.0, index=per_asset_yield.index, columns=per_asset_yield.columns)
    elif isinstance(drifted_weights, (float, int)):
        prev_w = pd.DataFrame(float(drifted_weights), index=per_asset_yield.index, columns=per_asset_yield.columns)
    else:
        # DataFrame or Series
        if isinstance(drifted_weights, pd.Series):
            prev_w = drifted_weights.shift(1).fillna(weights_aligned)
            prev_w = prev_w.to_frame().T if prev_w.ndim == 1 else prev_w
        else:
            prev_w = drifted_weights.shift(1).fillna(weights_aligned)

    # For single-asset, portfolio yield is just the per-asset yield
    if per_asset_yield.shape[1] == 1:
        portfolio_yield = per_asset_yield.iloc[:, 0].copy()
        portfolio_yield.name = "Portfolio Yield"
    else:
        portfolio_yield = (per_asset_yield * prev_w).sum(axis=1)
        portfolio_yield.name = "Portfolio Yield"

    return per_asset_yield, portfolio_yield

# === Detection & Extraction ===

# Dictionary of required columns per strategy and asset type
STRATEGY_COLUMNS = {
    'equity': {
        'basic': {
            'required': ['Price Monthly Return', 'Price Index'],
            'optional': ['Price-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Price Monthly Return', 'Price Index', 'Dividend'],
            'optional': ['Price+Div Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    },
    'fixed_income': {
        'basic': {
            'required': ['Principal Monthly Return', 'Principal Index'],
            'optional': ['Principal-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Principal Monthly Return', 'Monthly Coupon Income ($)', 'Principal Index'],
            'optional': ['Principal+Cpn Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    },
    'cash': {
        'basic': {
            'required': ['Principal Monthly Return', 'Principal Index'],
            'optional': ['Principal-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Principal Monthly Return', 'Monthly Interest Income ($)', 'Principal Index'],
            'optional': ['Principal+Int Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    }
}


# (TESTED)
def detect_return_strategy(df: pd.DataFrame) -> str:
    """
    Detect which return strategy is available in the DataFrame.
    Returns the most complete strategy found (total_return > accumulated > basic).
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        str: Strategy name ('total_return', 'accumulated', 'basic')
        
    Raises:
        ValueError: If no valid strategy columns are found
    """
    asset_type = detect_asset_type(df)
    available_cols = set(df.columns)
    
    # Check strategies in order of completeness
    for strategy in ['total_return', 'accumulated', 'basic']:
        required_cols = set(STRATEGY_COLUMNS[asset_type][strategy]['required'])
        if required_cols.issubset(available_cols):
            return strategy
            
    raise ValueError(
        f"No valid return strategy detected for {asset_type} asset type.\n"
        f"Available columns: {sorted(available_cols)}\n"
        f"Need one of:\n" + "\n".join(
            f"- {strategy}: {STRATEGY_COLUMNS[asset_type][strategy]['required']}"
            for strategy in STRATEGY_COLUMNS[asset_type]
        )
    )
# (TESTED)
def detect_asset_type(df: pd.DataFrame) -> str:
    """
    Detect the asset type based on column presence.
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        str: Asset type ('equity', 'fixed_income', 'cash')
    """
    columns = set(df.columns)

    # Check for equity specific columns
    if 'Dividend' in columns or 'Price+Div' in str(columns):
        return 'equity'

    # Check for cash specific columns (most specific, check first)
    if (
        'Principal Monthly Return' in columns
        and 'Principal Index' in columns
        and 'Monthly Interest Income ($)' in columns
    ):
        return 'cash'

    # Check for fixed income specific columns (less specific, check after cash)
    if (
        'Principal Monthly Return' in columns
        and 'Principal Index' in columns
        and (
            'Monthly Coupon Income ($)' in columns
            or 'Principal-Only Real Wealth ($)' in columns
            or 'Coupon' in str(columns)
            or 'Principal+Cpn' in str(columns)
        )
    ):
        return 'fixed_income'

    # Default to equity if no specific markers found
    return 'equity'
# (TESTED)
def validate_single_asset_columns(
    df: pd.DataFrame,
    strategy: str,
    asset_type: str = None,
    require_real: bool = False
) -> tuple[bool, list[str]]:
    """
    Validate that all required columns for the strategy exist.
    
    Args:
        df: DataFrame to validate
        strategy: Strategy to validate for ('total_return', 'accumulated', 'basic')
        asset_type: Asset type to validate for ('equity', 'fixed_income', 'cash')
                   If None, will be auto-detected
        require_real: If True, requires real return columns to be present
        
    Returns:
        tuple[bool, list[str]]: (is_valid, missing_columns)
    """
    # Auto-detect asset type if not provided
    if asset_type is None:
        asset_type = detect_asset_type(df)
        
    if asset_type not in STRATEGY_COLUMNS:
        raise ValueError(f"Unknown asset type: {asset_type}")
        
    if strategy not in STRATEGY_COLUMNS[asset_type]:
        raise ValueError(f"Unknown strategy: {strategy}")
        
    required = set(STRATEGY_COLUMNS[asset_type][strategy]['required'])
    if require_real:
        # Add real columns if needed
        real_cols = [col for col in STRATEGY_COLUMNS[asset_type][strategy]['optional'] 
                    if 'Real' in col]
        required.update(real_cols)
    
    available = set(df.columns)
    missing = sorted(required - available)

    return len(missing) == 0, missing
# (TESTED)
def extract_return_series(
    df: pd.DataFrame,
    strategy: str = None,
    real_returns: bool = False
) -> pd.Series:
    """
    Extract the appropriate return series for the strategy.
    
    Args:
        df: Input DataFrame or Series
        strategy: Strategy to use (if None, will auto-detect)
        real_returns: If True, adjust returns for inflation
        
    Returns:
        pd.Series: Return series for the strategy
        
    Raises:
        ValueError: If required columns are missing or invalid input
    """
    # Handle Series input
    if isinstance(df, pd.Series):
        if df.name is None:
            df.name = 'Monthly Return'
        return df
        
    # Detect strategy if not provided
    if strategy is None:
        strategy = detect_return_strategy(df)
        
    # Validate columns
    is_valid, missing = validate_single_asset_columns(df, strategy)
    if not is_valid:
        raise ValueError(
            f"Missing required columns for {strategy} strategy: {missing}"
        )
    
    # Get asset type
    asset_type = detect_asset_type(df)
    
    # Extract correct return series based on strategy and asset type
    if strategy == 'total_return':
        return_col = 'Total Monthly Return'
    elif strategy == 'accumulated':
        if asset_type == 'equity':
            # For equities in accumulated strategy:
            # 1. Return price returns only (no reinvestment of dividends)
            # 2. Dividends will be accumulated separately like cash interest/bond coupons
            return df['Price Monthly Return']
        elif asset_type == 'fixed_income':
            # For bonds in accumulated strategy:
            # 1. Return principal returns only (no compounding of coupons)
            # 2. Coupons will be accumulated separately like cash interest
            return df['Principal Monthly Return']
        elif asset_type == 'cash':
            # For cash in accumulated strategy:
            # Principal stays constant (returns are 0)
            # Interest accumulates separately in 'Accumulated Interest ($)'
            return df['Principal Monthly Return']
        else:
            raise ValueError(f"Unsupported asset type {asset_type} for accumulated strategy")
    else:  # basic
        if asset_type == 'equity':
            return_col = 'Price Monthly Return'
        elif asset_type == 'cash':
            # For cash in basic strategy, principal is constant
            return pd.Series(0, index=df.index, name='Principal Monthly Return')
        elif asset_type == 'fixed_income':
            return_col = 'Principal Monthly Return'
        else:
            raise ValueError(f"Unsupported asset type {asset_type} for basic strategy")
        
    # Get nominal returns
    if 'return_col' in locals():
        returns = df[return_col].copy()
    
    # Apply CPI adjustment if requested and available
    if real_returns and 'CPI' in df.columns:
        cpi = df['CPI'].copy()
        
        # Calculate month-over-month CPI changes
        cpi_factor = cpi / cpi.shift(1)
        
        # For the first month, use the actual CPI ratio instead of NaN
        if pd.isna(cpi_factor.iloc[0]) and len(cpi) >= 2:
            cpi_factor.iloc[0] = cpi.iloc[1] / cpi.iloc[0]
        
        # Calculate real returns
        returns = (1 + returns) / cpi_factor - 1
        
        # For cash-like instruments with constant principal:
        # Real return = -inflation_rate
        if asset_type in ['cash', 'fixed_income'] and strategy in ['basic', 'accumulated']:
            returns = -1 * (cpi_factor - 1)
            
            # Replace any remaining NaNs with 0 for constant principal case
            returns = returns.fillna(0)
        
    return returns


# --- Summary enrichment helpers ---------------------------------------------

def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """Elementwise division with inf/0 guards."""
    out = a.astype(float) / b.astype(float)
    return out.replace([np.inf, -np.inf], np.nan)

def _nominal_yield_col(asset_type: Optional[str]) -> str:
    mapping = {
        "equity": "Nominal Dividend Yield",
        "fixed_income": "Nominal Coupon Yield",
        "cash": "Nominal Interest Rate",
    }
    return mapping.get((asset_type or "").lower(), "Nominal Income Yield")

def _real_yield_col(asset_type: Optional[str]) -> str:
    mapping = {
        "equity": "Real Dividend Yield",
        "fixed_income": "Real Coupon Yield",
        "cash": "Real Interest Rate",
    }
    return mapping.get((asset_type or "").lower(), "Real Income Yield")

def _deflate_wealth_via_helper(
    wealth: pd.Series,
    cpi_used: Optional[pd.Series],
    real_base: str,
) -> Optional[pd.Series]:
    """Use your canonical helper to compute real wealth when CPI is available."""
    if cpi_used is None:
        return None
    # Import here to avoid circulars if helpers is imported broadly
    from src.strategy.buy_and_hold.helpers import compute_real_wealth_path
    return compute_real_wealth_path(
        nominal_wealth=wealth,
        cpi_series=cpi_used,
        real_base=real_base,
    )

# (TESTED)
def compute_summary_layers_single(
    wealth: pd.Series,
    rets: pd.Series,
    real_returns: bool,
    real_base: str,
    cpi_used: Optional[pd.Series],
    strategy: str,
    asset_type: str,
    principal_path: Optional[pd.Series] = None,
    acc_cashflow: Optional[pd.Series] = None,
) -> Dict[str, pd.Series]:
    """
    Build optional real layers + (for accumulated) nominal/real yields & period cashflow.
    Returns a dict of name -> Series ready to .update() a summary_dict.
    """
    layers: Dict[str, pd.Series] = {}

    # 1) Real layers
    if real_returns and cpi_used is not None:
        real_wealth_tuple = _deflate_wealth_via_helper(wealth, cpi_used, real_base)
        if real_wealth_tuple is not None:
            real_wealth = real_wealth_tuple[0] if isinstance(real_wealth_tuple, tuple) else real_wealth_tuple
            layers["Real Wealth ($)"] = real_wealth
            layers["Real Monthly Return"] = real_wealth.pct_change().fillna(0.0)

    # 2) Accumulated-specific diagnostics
    if (strategy or "").lower() == "accumulated" and principal_path is not None and acc_cashflow is not None:
        period_cf = acc_cashflow.diff().fillna(0.0).infer_objects(copy=False)
        layers["Period Cashflow ($)"] = period_cf
        layers[_nominal_yield_col(asset_type)] = safe_div(period_cf, principal_path)

        if real_returns and cpi_used is not None:
            # Period CPI deflation for yields
            real_cf = safe_div(period_cf, cpi_used)
            real_pr = safe_div(principal_path, cpi_used)
            layers[_real_yield_col(asset_type)] = safe_div(real_cf, real_pr)
            layers["Period Cashflow (real $)"] = real_cf

    return layers

# (TESTED)
def compute_summary_layers_multi(
    result_dict: dict,
    cpi_used: Optional[pd.Series],
    real_returns: bool,
    real_base: str,
) -> Dict[str, pd.Series]:
    """
    Same idea as single but reads from result dict produced by multi-asset engines.
    Expected keys:
      - "Wealth Path" (required)
      - Optional: "Principal Path", "Accumulated Cashflow"
      - Strategy & Asset Type pulled from metadata if present
    """
    layers: Dict[str, pd.Series] = {}

    wealth = result_dict.get("Wealth Path", None)
    if wealth is None or not isinstance(wealth, pd.Series):
        return layers

    md = result_dict.get("Metadata", {})
    strategy = (md.get("Strategy") or md.get("strategy") or "").lower()
    asset_type = (md.get("Asset Type") or md.get("asset_type") or "multi_asset").lower()

    # 1) Real layers
    if real_returns and cpi_used is not None:
        real_wealth_tuple = _deflate_wealth_via_helper(wealth, cpi_used, real_base)
        if real_wealth_tuple is not None:
            real_wealth = real_wealth_tuple[0] if isinstance(real_wealth_tuple, tuple) else real_wealth_tuple
            layers["Real Wealth ($)"] = real_wealth
            layers["Real Monthly Return"] = real_wealth.pct_change().fillna(0.0)

    # 2) Accumulated portfolio yields (if the engine exposes them)
    if strategy == "accumulated":
        principal_path = result_dict.get("Principal Path", None)
        acc_cashflow = result_dict.get("Accumulated Cashflow", None)
        if isinstance(principal_path, pd.Series) and isinstance(acc_cashflow, pd.Series):
            period_cf = acc_cashflow.diff().fillna(0.0)
            layers["Period Cashflow ($)"] = period_cf
            layers["Nominal Income Yield"] = safe_div(period_cf, principal_path)

            if real_returns and cpi_used is not None:
                real_cf = safe_div(period_cf, cpi_used)
                real_pr = safe_div(principal_path, cpi_used)
                layers["Real Income Yield"] = safe_div(real_cf, real_pr)
                layers["Period Cashflow (real $)"] = real_cf

    return layers


