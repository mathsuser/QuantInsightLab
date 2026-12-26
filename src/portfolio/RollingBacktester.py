
"""
RollingBacktester: Class for rolling window portfolio backtesting with multiple covariance estimators.

Encapsulates logic for training, testing, optimization, and drift-aware turnover calculation.

Upcoming Enhancements:
- Implement additional performance metrics
- Enhance visualization of backtest results
- Support for more complex portfolio strategies
- Add returns estimators and non agnostic a prior MVO
- Add rebalance or not logic
- Add cost models



Author: Fatima Ezzahra Jabiri
Date: 2025-11-01
"""



import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
from src.estimators.AgnosticOptimizer import AgnosticOptimizer
from copy import deepcopy
import logging
from src.estimators.CovarianceEstimator import _covariance_array
from src.estimators.MVO_inputs_utils import estimation_covariance
from src.portfolio import weights_schemes as rules
from src.portfolio.core import compute_enc, compute_enbc

@dataclass
class BacktestResult:
    """
    Container for backtest results for a single estimator.
    """
    weights: pd.DataFrame   # rows=rebalance_date, cols=assets
    returns: pd.Series      # index=pnl_date
    turnover: pd.Series     # index=rebalance_date
    vol: pd.Series          # index=pnl_date
    enc: pd.Series          # index=rebalance_date
    enbc: pd.Series         # index=rebalance_date
    covariances: dict       # {rebalance_date: pd.DataFrame}
    betas: dict            # {rebalance_date: pd.DataFrame}
    meta: dict              # config snapshot
    monthly_returns: Optional[pd.Series] = None
    ex_ante_vol: Optional[pd.Series] = None
    realised_vol: float = np.nan  # monthly sample standard deviation
    wealth: Optional[pd.Series] = None  # per unit invested


class RollingBacktester:
    """
    Rolling window backtester for portfolio optimization using multiple covariance estimators.

    Parameters
    ----------
    MVO_er : pd.DataFrame
        Monthly estimation returns. With one input these also fund the investment.
    investment_returns : pd.DataFrame, optional
        Supply total returns here when MVO_er contains excess returns.
    covariance_dict : dict, optional
        Keys are first holding months. Matrices must be known before that month.
        Supply attrs["as_of"] to check timing. Otherwise availability is caller attested.
        Missing dates raise unless covariance_fallback=True.
    factors_monthly : pd.DataFrame
        Monthly factor data (index: dates, columns: factors).
    factor_names : list
        List of factor names to use.
    estimator : str
        One estimator per run. The _CV aliases use configured penalties.
    rolling_window : int
        Number of periods in training window.
    step_size : int
        Number of periods in test window.
    oos_start_date : str or pd.Timestamp
        Out-of-sample start date.
    tiny_weight_atol : float, optional
        Threshold for zeroing tiny weights.
    enforce_sum_to_one : bool, optional
        Whether to normalize weights to sum to one.
    """

    def __init__(self, MVO_er, factors_monthly, factor_names, estimator, rolling_window, step_size,
                 oos_start_date,
                 tiny_weight_atol=1e-6, enforce_sum_to_one=True, aprior: Optional[str] = None,
                 custom_overrides: Optional[dict] = None,
                 weight_scheme: Optional[callable] = None,
                 weight_scheme_kwargs: Optional[dict] = None,
                 covariance_dict: Optional[dict] = None,
                 shrinkage_intensity: float = 0.2,
                 shrink_target: str = 'Constant_Correlation',
                 n_components: int = 5, *, investment_returns=None,
                 covariance_fallback=False, market_factor="Mkt-RF"):
        self.MVO_er = MVO_er
        self.factors_monthly = factors_monthly
        self.factor_names = list(factor_names)
        self.estimator = estimator
        self.rolling_window = rolling_window
        self.step_size = step_size
        self.oos_start_date = oos_start_date
        self.tiny_weight_atol = tiny_weight_atol
        self.enforce_sum_to_one = enforce_sum_to_one
        self.aprior = aprior
        self.custom_overrides = custom_overrides
        self.weight_scheme = weight_scheme
        self.weight_scheme_kwargs = weight_scheme_kwargs or {}
        self.covariance_dict = covariance_dict
        self.shrinkage_intensity = shrinkage_intensity
        self.shrink_target = shrink_target
        self.n_components = n_components

        self.investment_returns = investment_returns
        self.covariance_fallback = covariance_fallback
        self.market_factor = market_factor
        self._result = self._empty_result()

    _aliases = {"Ridge": "Ridge_CV", "LASSO": "LASSO_CV", "ElasticNet": "ElasticNet_CV"}
    _objectives = {"gmv": "global_min_variance",
                   "diversification_ratio": "maximize_diversification_ratio",
                   "equal_risk_contributions": "equal_risk_contributions",
                   "beta_risk_ratio": "maximize_beta_risk_ratio"}

    def _empty_result(self):
        meta = dict(oos_start=self.oos_start_date, rolling_window=self.rolling_window,
                    step_size=self.step_size, estimator=self.estimator,
                    factor_names=list(self.factor_names), tiny_weight_atol=self.tiny_weight_atol,
                    enforce_sum_to_one=self.enforce_sum_to_one, aprior=self.aprior,
                    weight_scheme=getattr(self.weight_scheme, "__name__", None),
                    weight_scheme_kwargs=deepcopy(self.weight_scheme_kwargs),
                    custom_overrides=deepcopy(self.custom_overrides),
                    n_components=self.n_components, shrinkage_intensity=self.shrinkage_intensity,
                    shrink_target=self.shrink_target, market_factor=self.market_factor,
                    investment_source="separate" if self.investment_returns is not None else "MVO_er",
                    covariance_fallback=self.covariance_fallback, sources={}, excluded_dates=[])
        return BacktestResult(
            weights=pd.DataFrame(), returns=pd.Series(dtype=float), turnover=pd.Series(dtype=float),
            vol=pd.Series(dtype=float), enc=pd.Series(dtype=float), enbc=pd.Series(dtype=float),
            covariances={}, betas={}, meta=meta, monthly_returns=pd.Series(dtype=float),
            ex_ante_vol=pd.Series(dtype=float), wealth=pd.Series(dtype=float))

    def _inputs(self):
        r = self.MVO_er
        if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) or i < m
               for i, m in [(self.rolling_window, 2), (self.step_size, 1)]):
            raise ValueError("Expected a training window of at least two and a positive step")
        if not np.isfinite(self.tiny_weight_atol) or self.tiny_weight_atol < 0:
            raise ValueError("Invalid weight tolerance")
        if self.weight_scheme is not None and not callable(self.weight_scheme):
            raise ValueError("Weight scheme must be callable")
        if self.weight_scheme is None and self.weight_scheme_kwargs:
            raise ValueError("Weight scheme arguments require an explicit rule")
        if self.aprior is not None and (self.weight_scheme is not None or self.aprior not in self._objectives):
            raise ValueError("Choose a single supported objective or weight scheme")
        if self.estimator not in {"Sample", "OLS", "PCA", "Scaled_Identity",
                                   "Constant_Correlation", "Shrinkage", *self._aliases,
                                   *self._aliases.values()}:
            raise ValueError("Unknown covariance estimator")
        if not isinstance(r.index, pd.DatetimeIndex) or not r.columns.is_unique or r.index.hasnans:
            raise ValueError("Expected dated returns with unique assets")
        months = r.index.to_period("M")
        if not months.equals(pd.period_range(months[0], months[-1], freq="M")):
            raise ValueError("Expected consecutive monthly returns in chronological order")
        date = pd.Timestamp(self.oos_start_date)
        if date not in r.index or r.index.get_loc(date) < self.rolling_window:
            raise ValueError("Start date must be present and follow a complete training window")
        start = r.index.get_loc(date)
        stop = start + ((len(r) - start) // self.step_size) * self.step_size
        if stop == start:
            raise ValueError("No complete holding period")
        actual = r if self.investment_returns is None else self.investment_returns
        if (not actual.index.is_unique or not actual.columns.is_unique
                or set(actual.columns) != set(r.columns)):
            raise ValueError("Investment returns must cover the estimation assets")
        actual = actual.reindex(index=r.index[start:stop], columns=r.columns)
        if not np.isfinite(actual.values).all() or (actual < -1).any().any():
            raise ValueError("Missing or invalid total returns")
        if len(self.factor_names):
            factors = self.factors_monthly
            if (factors is None or not factors.index.is_unique or not factors.columns.is_unique
                    or len(set(self.factor_names)) != len(self.factor_names)
                    or not set(self.factor_names).issubset(factors.columns)):
                raise ValueError("Expected unique and available factors")
            factors = factors.reindex(index=r.index, columns=self.factor_names)
        else:
            factors = pd.DataFrame(index=r.index)
        return start, stop, actual, factors

    def _estimate(self, date, train, factors):
        if self.covariance_dict is not None and date in self.covariance_dict:
            cov = self.covariance_dict[date]
            if not isinstance(cov, pd.DataFrame) or not cov.index.isin(train.columns).all():
                raise ValueError("Expected labelled covariance for known assets")
            as_of = cov.attrs.get("as_of")
            if as_of is not None and not pd.Timestamp(as_of) <= train.index[-1]:
                raise ValueError("Covariance was unavailable at training end")
            _covariance_array(cov)
            return cov.loc[cov.index, cov.index], None, ("supplied", as_of)
        if self.covariance_dict is not None and not self.covariance_fallback:
            raise ValueError(f"No supplied covariance for {date}")
        name = self._aliases.get(self.estimator, self.estimator)
        matrices, coefficients = estimation_covariance(
            train_df=train, train_factor_df=factors, estimators=[name], get_coeffs=True,
            custom_overrides=self.custom_overrides, n_components=self.n_components,
            shrinkage_intensity=self.shrinkage_intensity, shrink_target=self.shrink_target)
        return matrices[name], coefficients.get(name), ("estimated", train.index[-1])

    def _allocate(self, train, factors, cov, betas):
        assets = cov.index
        train = train.loc[:, assets]
        scheme = self.weight_scheme
        kwargs = self.weight_scheme_kwargs.copy()
        if scheme is rules.weight_cap and kwargs.get("cap_weights") is None:
            raise ValueError("Capitalisation weights required")
        if scheme in (rules.weight_cap, rules.weight_ew) and kwargs.get("cap_weights") is not None:
            kwargs["cap_weights"] = kwargs["cap_weights"].loc[lambda x: x.index <= train.index[-1]]
        if scheme in (rules.weight_inverse_vol, rules.weight_inverse_variance):
            kwargs["cov"] = cov
        if scheme is rules.weight_beta_parity or self.aprior == "beta_risk_ratio":
            market = self.market_factor
            if "betas" in kwargs:
                b = kwargs.pop("betas")
                if isinstance(b, pd.DataFrame):
                    if not b.index.is_unique or train.index[-1] not in b.index:
                        raise ValueError("Missing pre-trade betas")
                    b = b.loc[train.index[-1]]
            elif betas is not None and market in betas:
                b = betas.loc[assets, market]
            else:
                b = AgnosticOptimizer(cov, returns_df=train, factors_df=factors,
                                      market_factor_name=market).betas
        if scheme is rules.weight_beta_parity:
            w = scheme(b, columns=assets, **kwargs)
        elif scheme is not None:
            w = scheme(train, **kwargs)
        else:
            opt = AgnosticOptimizer(cov, betas=b if self.aprior == "beta_risk_ratio" else None)
            w = pd.Series(getattr(opt, self._objectives[self.aprior or "gmv"])(), index=assets)
        if not isinstance(w, pd.Series) or not w.index.is_unique or set(w.index) != set(assets):
            raise ValueError("Expected one weight per eligible asset")
        w = w.reindex(assets).astype(float)
        if not np.isfinite(w).all() or (w < -1e-10).any():
            raise ValueError("Expected finite long-only weights")
        w = w.clip(lower=0.)
        if scheme is None:
            w[w.abs() <= self.tiny_weight_atol] = 0.
        if self.enforce_sum_to_one and w.sum() > 0:
            w /= w.sum()
        if not np.isclose(w.sum(), 1., rtol=0, atol=1e-9):
            raise ValueError("Portfolio must be fully invested")
        return w

    def run_backtest(self, log_path: Optional[str] = None, verbose: bool = False):
        """Start independently. Publish a result only after all complete blocks succeed."""
        self._result = self._empty_result()
        r = self.MVO_er
        if r.empty:
            return
        start, stop, actual, factors = self._inputs()
        result = self._empty_result()
        result.meta["excluded_dates"] = list(r.index[stop:])
        weights, monthly, previous = {}, {}, None
        for t in range(start, stop, self.step_size):
            date = r.index[t]
            train = r.iloc[t-self.rolling_window:t].copy()
            x = factors.loc[train.index].copy()
            if not np.isfinite(train.values).all() or not np.isfinite(x.values).all():
                raise ValueError("Missing calibration observations")
            cov, betas, source = self._estimate(date, train, x)
            w = self._allocate(train, x, cov, betas)
            result.meta["sources"][date] = source
            result.covariances[date] = cov.copy()
            if betas is not None:
                result.betas[date] = betas.copy()
            result.enc.loc[date] = compute_enc(w)
            result.enbc.loc[date] = compute_enbc(w, cov)
            result.ex_ante_vol.loc[date] = np.sqrt(max(0., w @ cov @ w))
            target = w.reindex(r.columns, fill_value=0.)
            weights[date] = target
            result.turnover.loc[date] = np.nan if previous is None else (target - previous).abs().sum()/2

            # One unit invested at rebalance. Quantities stay fixed until the next trade.
            block = actual.loc[r.index[t:t+self.step_size]]
            holdings = (1 + block).cumprod().mul(target, axis=1)
            values = holdings.sum(axis=1)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError("Cannot continue with nonpositive or nonfinite portfolio wealth")
            path = values / values.shift(1, fill_value=1.) - 1
            monthly.update(path.to_dict())
            end = block.index[-1]
            result.returns.loc[end] = values.iloc[-1] - 1
            result.vol.loc[end] = path.std(ddof=1) if len(path) > 1 else np.nan
            previous = holdings.iloc[-1] / values.iloc[-1]
            if verbose:
                message = f"{date}: {self.estimator}, return through {end}: {values.iloc[-1]-1:.6f}"
                if log_path:
                    with open(log_path, "a") as log:
                        print(message, file=log)
                else:
                    logging.getLogger(__name__).info(message)
        result.weights = pd.DataFrame.from_dict(weights, orient="index")
        result.monthly_returns = pd.Series(monthly)
        result.wealth = (1 + result.monthly_returns).cumprod()
        result.realised_vol = result.monthly_returns.std(ddof=1)
        self._result = result

    def get_results(self):
        """Return block results and the underlying monthly wealth path."""
        return deepcopy(self._result)
