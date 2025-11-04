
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
from src.estimators.CovarianceEstimator import CovarianceEstimator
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


class RollingBacktester:
	"""
	Rolling window backtester for portfolio optimization using multiple covariance estimators.

	Parameters
	----------
	MVO_er : pd.DataFrame
		Realized returns (index: dates, columns: assets) used for backtesting.
	factors_monthly : pd.DataFrame
		Monthly factor data (index: dates, columns: factors).
	factor_names : list
		List of factor names to use.
	estimators : list
		List of covariance estimator names.
	rolling_window : int
		Number of periods in training window.
	step_size : int
		Number of periods in test window.
	oos_start_date : str or pd.Timestamp
		Out-of-sample start date.
	estimation_covariance : callable
		Function to estimate covariance matrices.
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
				 covariance_dict: Optional[dict] = None):
		self.MVO_er = MVO_er
		self.factors_monthly = factors_monthly
		self.factor_names = factor_names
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
		self.covariance_dict = covariance_dict or {}

		# Stores: single estimator only
		self.weights_store = {}       # {estimator: {rebalance_date: pd.Series(weights)}}
		self.rets_store = {}          # {estimator: {pnl_date: float}}
		self.turnover_store = {}      # {estimator: {rebalance_date: float}}
		self.block_path_store = {}    # {estimator: {pnl_date: float}}
		self.vol_store = {}           # {estimator: {pnl_date: float}}
		self.enc_store = {}           # {estimator: {rebalance_date: float}}
		self.enbc_store = {}          # {estimator: {rebalance_date: float}}
		self.cov_store = {}           # {estimator: {rebalance_date: pd.DataFrame}}
		self.betas_store = {}         # {estimator: {rebalance_date: pd.DataFrame}}

		# Drift-aware turnover
		self.last_block_asset_ret = {self.estimator: None}
		self.prev_rebalance_date = {self.estimator: None}


	def run_backtest(self, log_path: Optional[str] = None, verbose: bool = False):
		"""
		Run the rolling window backtest and populate result stores.
		If log_path is provided, logs progress to the specified file.
		If verbose is False, suppress logging output.
		"""
		import logging
		allowed_estimators = [
			'Sample', 'OLS', 'Ridge', 'Ridge_CV', 'LASSO', 'LASSO_CV', 'ElasticNet', 'ElasticNet_CV',
			'PCA', 'Scaled_Identity', 'Constant_Correlation', 'Shrinkage_Constant_Correlation'
		]
		if self.estimator not in allowed_estimators:
			raise ValueError(f"Estimator '{self.estimator}' not implemented. Allowed: {allowed_estimators}")

		# Set up logging
		logger = logging.getLogger("RollingBacktester")
		if verbose:
			logger.setLevel(logging.INFO)
			if log_path:
				handler = logging.FileHandler(log_path)
				handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
				if not logger.hasHandlers():
					logger.addHandler(handler)
			else:
				handler = logging.StreamHandler()
				handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
				if not logger.hasHandlers():
					logger.addHandler(handler)
		else:
			logger.setLevel(logging.WARNING)

		# Guard for empty input
		if self.MVO_er.empty or self.MVO_er.index.empty:
			logger.warning("Input returns DataFrame is empty. Exiting backtest.")
			return

		start_idx = self.MVO_er.index.get_loc(pd.to_datetime(self.oos_start_date))
		start_t = max(start_idx, self.rolling_window)

		for t in range(start_t, len(self.MVO_er) - self.step_size + 1):
			# Dates
			train_start = self.MVO_er.index[t - self.rolling_window]
			train_end = self.MVO_er.index[t - 1]
			rebalance_date = self.MVO_er.index[t]
			test_window_ix = slice(t, t + self.step_size)
			test_window_idx = self.MVO_er.index[test_window_ix]
			pnl_date = test_window_idx[-1]

			# Progress logging
			progress = t + 1 - start_t
			total = len(self.MVO_er) - self.step_size + 1 - start_t
			logger.info(f"Rebalancing at {rebalance_date} ({progress}/{total})")

			# Slices
			train_er = self.MVO_er.iloc[t - self.rolling_window : t].copy()
			test_er = self.MVO_er.iloc[test_window_ix].copy()
			if len(self.factor_names):
				train_factors = self.factors_monthly.iloc[t - self.rolling_window : t][self.factor_names]
				test_factors = self.factors_monthly.iloc[test_window_ix][self.factor_names]
			else:
				train_factors = pd.DataFrame(index=train_er.index)
				test_factors = pd.DataFrame(index=test_er.index)

			# --- Inline Covariance Estimation ---
			
			if rebalance_date in self.covariance_dict:
				cov_matrix = self.covariance_dict[rebalance_date]
				betas = None  # Assume no betas provided in this case
			
			else: 
				covest = CovarianceEstimator(train_er.values)
				if self.estimator == 'Sample':
					cov_matrix = covest.sample_covariance()
					cov_matrix = pd.DataFrame(cov_matrix, index=train_er.columns, columns=train_er.columns)
					betas = None
				elif self.estimator in ['OLS', 'Ridge', 'Ridge_CV', 'LASSO', 'LASSO_CV', 'ElasticNet', 'ElasticNet_CV']:
					# Map non-CV names to their _CV equivalents for model_type
					model_type_map = {
						'Ridge': 'Ridge_CV',
						'LASSO': 'LASSO_CV',
						'ElasticNet': 'ElasticNet_CV'
					}
					model_type = model_type_map.get(self.estimator, self.estimator)
					covest.fit_factor_model_via_reg(
						factor_returns=train_factors,
						model_type=model_type,
						custom_overrides=self.custom_overrides
					)
					cov_matrix = covest.factor_model_covariance()
					cov_matrix = pd.DataFrame(cov_matrix, index=train_er.columns, columns=train_er.columns)
					betas = pd.DataFrame(
						covest.factor_loadings,
						index=train_er.columns,
						columns=train_factors.columns
					)
				elif self.estimator == 'PCA':
					cov_matrix = covest.pca_covariance(n_components=5)
					cov_matrix = pd.DataFrame(cov_matrix, index=train_er.columns, columns=train_er.columns)
					betas = None
				elif self.estimator == 'Scaled_Identity':
					cov_matrix = covest.scaled_identity_covariance()
					cov_matrix = pd.DataFrame(cov_matrix, index=train_er.columns, columns=train_er.columns)
					betas = None
				elif self.estimator == 'Constant_Correlation':
					cov_matrix = covest.constant_correlation_covariance()
					cov_matrix = pd.DataFrame(cov_matrix, index=train_er.columns, columns=train_er.columns)
					betas = None
				elif self.estimator == 'Shrinkage_Constant_Correlation':
					const_corr_cov = covest.constant_correlation_covariance()
					cov_matrix = covest.shrinkage_covariance(shrink_target=const_corr_cov, shrink_intensity=0.2)
					cov_matrix = pd.DataFrame(cov_matrix, index=train_er.columns, columns=train_er.columns)
					betas = None
				else:
					raise ValueError(f"Unknown estimator '{self.estimator}'.")

			# Store covariance and betas if applicable

			# Alignment: intersect assets
			assets = (
				train_er.columns
				.intersection(test_er.columns)
				.intersection(cov_matrix.index)
				.intersection(cov_matrix.columns)
			)
			if len(assets) == 0:
				self.rets_store[self.estimator][pnl_date] = np.nan
				self.block_path_store[self.estimator][pnl_date] = np.nan
				self.vol_store[self.estimator][pnl_date] = np.nan
				self.turnover_store[self.estimator][rebalance_date] = np.nan
				continue

			train_er_a = train_er[assets]
			test_er_a = test_er[assets]
			cov_matrix_a = cov_matrix.loc[assets, assets]

			assert cov_matrix_a.index.equals(cov_matrix_a.columns), "Covariance matrix must be square with matching index and columns."

			# --- Weight Scheme or MVO Step ---
			if self.weight_scheme is not None:
				# Use explicit weight scheme callable
				w = self.weight_scheme(train_er_a, **self.weight_scheme_kwargs)
				# Ensure weights are aligned and normalized
				w = w.reindex(assets).fillna(0.0)
				if self.enforce_sum_to_one:
					s = w.sum()
					if not np.isclose(s, 0.0):
						w = w / s
					assert np.isclose(w.sum(), 1.0, atol=1e-6), "Weights do not sum to 1 after normalization."
			else:
				optimizer_args = {}
				if self.aprior == 'beta_risk_ratio':
					if betas is not None:
						# if betas is a DataFrame (factor model), select the market column
						if isinstance(betas, pd.DataFrame):
							market_col = 'Mkt-RF'  # or your market factor name
							optimizer_args['betas'] = betas.loc[assets, market_col].values
						else:
							optimizer_args['betas'] = betas.loc[assets].values
					else:
						optimizer_args['returns_df'] = train_er_a
						optimizer_args['factors_df'] = train_factors
						optimizer_args['market_factor_name'] = self.factor_names[0] if self.factor_names else None	
				optimizer = AgnosticOptimizer(cov_matrix_a, **optimizer_args)
				if self.aprior is None or self.aprior == 'gmv':
					w_vec = optimizer.global_min_variance()
				elif self.aprior == 'diversification_ratio':
					w_vec = optimizer.maximize_diversification_ratio()
				elif self.aprior == 'equal_risk_contributions':
					w_vec = optimizer.equal_risk_contributions()
				elif self.aprior == 'beta_risk_ratio':
					try:
						w_vec = optimizer.maximize_beta_risk_ratio()
					except Exception as e:
						raise RuntimeError(f"AgnosticOptimizer requires betas or factors for beta_risk_ratio: {e}")
				else:
					raise ValueError(f"Unknown aprior '{self.aprior}'. Allowed: None, 'gmv', 'diversification_ratio', 'equal_risk_contributions', 'beta_risk_ratio'.")
				w = pd.Series(np.asarray(w_vec).reshape(-1), index=assets)

				w[np.isclose(w.values, 0.0, atol=self.tiny_weight_atol)] = 0.0
				if self.enforce_sum_to_one:
					s = w.sum()
					if not np.isclose(s, 0.0):
						w = w / s
					assert np.isclose(w.sum(), 1.0, atol=1e-6), "Weights do not sum to 1 after normalization."

			# Store weights and diagnostics
			if self.estimator not in self.weights_store:
				self.weights_store[self.estimator] = {}
				self.rets_store[self.estimator] = {}
				self.turnover_store[self.estimator] = {}
				self.block_path_store[self.estimator] = {}
				self.vol_store[self.estimator] = {}
				self.enc_store[self.estimator] = {}
				self.enbc_store[self.estimator] = {}
				self.cov_store[self.estimator] = {}
				self.betas_store[self.estimator] = {}

			self.weights_store[self.estimator][rebalance_date] = w
			self.cov_store[self.estimator][rebalance_date] = cov_matrix_a.copy()
			if betas is not None:
				self.betas_store[self.estimator][rebalance_date] = betas.loc[assets].copy()

			# Calculate ENC and ENBC
			
			enc_val = compute_enc(w)
			enbc_val = compute_enbc(w, cov_matrix_a)
			self.enc_store[self.estimator][rebalance_date] = enc_val
			self.enbc_store[self.estimator][rebalance_date] = enbc_val

			assert test_er_a.columns.equals(w.index), "Test returns columns must match weight index."

			port_step_ret = (test_er_a @ w).astype(float)
			port_step_ret_vals = port_step_ret.to_numpy()

			block_total = float(np.prod(1.0 + port_step_ret_vals) - 1.0)

			self.rets_store[self.estimator][pnl_date] = block_total
			self.block_path_store[self.estimator][pnl_date] = block_total

			if len(port_step_ret_vals) > 1:
				vol_val = float(np.std(port_step_ret_vals, ddof=1))
			else:
				vol_val = np.nan
			self.vol_store[self.estimator][pnl_date] = vol_val

			prev_date = self.prev_rebalance_date[self.estimator]
			if prev_date is None or self.last_block_asset_ret[self.estimator] is None:
				turnover_val = np.nan
			else:
				r_prev_block = self.last_block_asset_ret[self.estimator].reindex(assets).fillna(0.0).to_numpy()
				w_prev = self.weights_store[self.estimator][prev_date].reindex(assets).fillna(0.0).to_numpy()
				numer = w_prev * (1.0 + r_prev_block)
				denom = float(numer.sum()) if not np.isclose(numer.sum(), 0.0) else 1.0
				w_tilde = numer / denom
				turnover_val = 0.5 * float(np.abs(w.values - w_tilde).sum())

			self.turnover_store[self.estimator][rebalance_date] = turnover_val

			if self.step_size == 1:
				block_asset_ret = test_er_a.iloc[-1]
			else:
				block_asset_ret = test_er_a.add(1.0).prod(axis=0) - 1.0
			self.last_block_asset_ret[self.estimator] = block_asset_ret.astype(float)

			self.prev_rebalance_date[self.estimator] = rebalance_date


	def get_results(self):
		"""
		Return a BacktestResult object for the single estimator.
		"""
		config_snapshot = {
			'oos_start': self.oos_start_date,
			'rolling_window': self.rolling_window,
			'step_size': self.step_size,
			'estimator': self.estimator,
			'factor_names': self.factor_names,
			'tiny_weight_atol': self.tiny_weight_atol,
			'enforce_sum_to_one': self.enforce_sum_to_one
		}
		weights = pd.DataFrame(self.weights_store.get(self.estimator, {})).T.sort_index()
		returns = pd.Series(self.rets_store.get(self.estimator, {})).sort_index()
		turnover = pd.Series(self.turnover_store.get(self.estimator, {})).sort_index()
		vol = pd.Series(self.vol_store.get(self.estimator, {})).sort_index()
		enc = pd.Series(self.enc_store.get(self.estimator, {})).sort_index()
		enbc = pd.Series(self.enbc_store.get(self.estimator, {})).sort_index()
		covariances = self.cov_store.get(self.estimator, {}).copy()
		betas = self.betas_store.get(self.estimator, {}).copy()
		meta = config_snapshot.copy()
		return BacktestResult(weights, returns, turnover, vol, enc, enbc, covariances, betas, meta)
