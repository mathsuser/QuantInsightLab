from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import pandas as pd

@dataclass
class BnHVecResult:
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
