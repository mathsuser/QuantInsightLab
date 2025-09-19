"""Module providing the BnHVecResult dataclass used as a stable adapter
for buy-and-hold engine outputs.

BnHVecResult is a conservative, explicit container for portfolio-level
time-series produced by the static buy-and-hold engine. It provides a
lightweight adapter `from_legacy_dict` that maps legacy engine result
dict keys into the typed dataclass fields, recording any missing keys in
metadata under the `_adapter_missing` key.

Fields are intentionally typed to accept pandas objects (Series/DataFrame)
so callers can pass the dataclass directly into downstream plotting,
summary, or serialization utilities.

Author: Fatima Ezzahra Jabiri
Created: 2025-09-07
Updated: 2025-09-19

"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import pandas as pd


@dataclass
class BnHVecResult:
    """Typed container for buy-and-hold vector results.

    Attributes:
        wealth: pd.Series
            Portfolio wealth path (W_p,t).
        returns: pd.Series
            Portfolio returns series (r_p,t).
        weights: Optional[pd.DataFrame]
            Time series of portfolio weights (w_{i,t}), if tracked.
        contrib: Optional[pd.DataFrame]
            Per-asset contributions (c_{i,t}).
        per_asset_wealth: Optional[pd.DataFrame]
            Per-asset wealth paths (W_{i,t}).
        summary: Optional[pd.DataFrame]
            Aggregated summary statistics.
        metadata: Dict[str, Any]
            Free-form metadata; used by the adapter to record missing keys
            and provenance (e.g., CPI resampling diagnostics).

    Notes
    -----
    Use `from_legacy_dict` when adapting older engine outputs (dicts) to
    this dataclass; the adapter is conservative and will populate missing
    fields with None while recording diagnostics in `metadata`.
    """
    wealth: pd.Series                        # Portfolio wealth path (W_p,t)
    returns: pd.Series                       # Portfolio returns (r_p,t)
    weights: Optional[pd.DataFrame] = None   # Portfolio weights over time (w_{i,t})
    contrib: Optional[pd.DataFrame] = None   # Per-asset contributions (c_{i,t})
    per_asset_wealth: Optional[pd.DataFrame] = None  # Per-asset wealth paths (W_{i,t})
    summary: Optional[pd.DataFrame] = None   # Summary statistics
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Optional fields for accumulated/multi-asset strategies:
    portfolio_yield: Optional[pd.Series] = None
    per_asset_yield: Optional[pd.DataFrame] = None
    period_cashflow: Optional[pd.Series] = None
    cumulative_cash: Optional[pd.Series] = None
    portfolio_capital: Optional[pd.Series] = None
    portfolio_income: Optional[pd.Series] = None
    per_asset_capital: Optional[pd.DataFrame] = None
    per_asset_income: Optional[pd.DataFrame] = None
    real_wealth: Optional[pd.Series] = None  # Real (inflation-adjusted) wealth path

    def to_dict(self):
        return self.__dict__

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

    @classmethod
    def from_legacy_dict(cls, d: Dict[str, any]):
        """
        Build a BnHVecResult from the legacy engine result dict.
        This adapter is conservative: missing keys are set to None and a note
        is appended to metadata under '_adapter_missing'.
        """
        # Common keys
        # Safely select possible keys without triggering pandas truth-value errors
        wealth = d.get('Wealth Path') if 'Wealth Path' in d else d.get('Wealth') if 'Wealth' in d else d.get('Nominal Wealth ($)')
        if wealth is None:
            wealth = None

        returns = d.get('Portfolio Returns') if 'Portfolio Returns' in d else d.get('Portfolio Return') if 'Portfolio Return' in d else d.get('Monthly Return') if 'Monthly Return' in d else None
        weights = d.get('Weights')
        contrib = d.get('Contributions') if 'Contributions' in d else d.get('Contrib') if 'Contrib' in d else None
        # per-asset wealth / levels
        per_asset_wealth = d.get('Per Asset Capital') if 'Per Asset Capital' in d else d.get('Per Asset Wealth') if 'Per Asset Wealth' in d else d.get('Per Asset') if 'Per Asset' in d else None
        summary = d.get('Summary')
        metadata = dict(d.get('Metadata') or {})

        # yields: keys may use a suffix like 'Portfolio Yield (sleeve-basis)'
        portfolio_yield = None
        per_asset_yield = None
        for k, v in d.items():
            if isinstance(k, str) and k.startswith('Portfolio Yield'):
                portfolio_yield = v
            if isinstance(k, str) and k.startswith('Per Asset Yield'):
                per_asset_yield = v

        period_cashflow = d.get('Period Cashflow')
        cumulative_cash = d.get('Cumulative Cash')
        portfolio_capital = d.get('Portfolio Capital')
        portfolio_income = d.get('Portfolio Income')
        per_asset_capital = d.get('Per Asset Capital')
        per_asset_income = d.get('Per Asset Income')
        real_wealth = d.get('Real Wealth Path') or d.get('Real Wealth')

        # Record missing expected keys for diagnostics
        expected = ['Wealth Path', 'Portfolio Returns']
        missing = [k for k in expected if k not in d]
        if missing:
            metadata.setdefault('_adapter_missing', missing)

        metadata.setdefault('_adapter_converted', True)

        return cls(
            wealth=wealth,
            returns=returns,
            weights=weights,
            contrib=contrib,
            per_asset_wealth=per_asset_wealth,
            summary=summary,
            metadata=metadata,
            portfolio_yield=portfolio_yield,
            per_asset_yield=per_asset_yield,
            period_cashflow=period_cashflow,
            cumulative_cash=cumulative_cash,
            portfolio_capital=portfolio_capital,
            portfolio_income=portfolio_income,
            per_asset_capital=per_asset_capital,
            per_asset_income=per_asset_income,
            real_wealth=real_wealth,
        )
