"""
MVO.py

Unified, extensible mean-variance optimization module.

Future enhancements roadmap:
    - Support for short-selling (custom bounds, leverage constraints)
    - Transaction cost and turnover-aware objectives
    - Flexible constraint registration (sector, ESG, custom groups)
    - Plug-in risk/return objectives (e.g., CVaR, drawdown, custom risk parity)
    - Multi-period and path-dependent optimization
    - Scenario and robust optimization extensions
    - Integration with external data sources and live portfolio APIs

This module is the recommended interface for all new MVO research and production workflows.
"""
 
import numpy as np
from typing import Callable, Dict, Optional, Tuple
from scipy.optimize import minimize
from src.portfolio.core import _check_mvo_inputs, _check_solution

# ============================================================
# Core helpers
# ============================================================

def _portfolio_return(w: np.ndarray, mu: np.ndarray) -> float:
    return float(np.dot(w, mu))

def _portfolio_vol(w: np.ndarray, Sigma: np.ndarray) -> float:
    return float(np.sqrt(w @ Sigma @ w))

def _risk_contrib(w: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    # RC_i = w_i * (Σ w)_i
    Sw = Sigma @ w
    return w * Sw

def _sum_to_one_constraint():
    return {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

def _target_return_constraint(mu: np.ndarray, target_return: float):
    return {'type': 'eq',
            'fun': lambda w, mu=mu, R=target_return: _portfolio_return(w, mu) - R}

def _solve_slsqp(objective: Callable[[np.ndarray], float],
                 w0: np.ndarray,
                 bounds: Tuple[Tuple[float, float], ...],
                 constraints: Tuple[dict, ...],
                 options: Optional[dict] = None) -> np.ndarray:
    options = {'disp': False, 'maxiter': 10_000, 'ftol': 1e-11, **(options or {})}
    res = minimize(objective, w0, method='SLSQP',
                   bounds=bounds, constraints=constraints, options=options)
    return _check_solution(res, bounds)


# ============================================================
# Objective factories (return a function f(w) to minimize)
# ============================================================

def _obj_gmv(Sigma: np.ndarray) -> Callable[[np.ndarray], float]:
    # Return-free: minimize variance
    return lambda w: w @ Sigma @ w

def _obj_erc_dispersion(Sigma: np.ndarray) -> Callable[[np.ndarray], float]:
    # Return-free: equalize risk contributions by minimizing RC dispersion
    def f(w):
        rc = _risk_contrib(w, Sigma)                     # shape (N,)
        total_var = float(w @ Sigma @ w) + 1e-16
        target = total_var / rc.size
        return float(np.sum((rc - target) ** 2))
    return f

def _obj_neg_sharpe(mu: np.ndarray, Sigma: np.ndarray, rf: float) -> Callable[[np.ndarray], float]:
    # Ratio: max Sharpe ⇒ minimize its negative
    def f(w):
        r = _portfolio_return(w, mu)
        vol = _portfolio_vol(w, Sigma)
        return -(r - rf) / (vol + 1e-16)
    return f

def _obj_neg_sharpe_excess(mu_excess: np.ndarray, Sigma: np.ndarray) -> Callable[[np.ndarray], float]:
    # Ratio: Sharpe with excess returns
    def f(w):
        r = _portfolio_return(w, mu_excess)
        vol = _portfolio_vol(w, Sigma)
        return -r / (vol + 1e-16)
    return f


# ============================================================
# Registries (private), plus a public registration hook
# ============================================================

_OBJECTIVES_RETURN_FREE: Dict[str, Callable[..., Callable[[np.ndarray], float]]] = {
    'gmv': _obj_gmv,
    'erc': _obj_erc_dispersion,
}

_OBJECTIVES_RATIO: Dict[str, Callable[..., Callable[[np.ndarray], float]]] = {
    'msr': _obj_neg_sharpe,
    'msr_excess': _obj_neg_sharpe_excess,
}

_OBJECTIVES_TARGET: Dict[str, Callable[..., Callable[[np.ndarray], float]]] = {
    # We reuse GMV objective and add a target-return constraint
    'min_variance_target': _obj_gmv,
}

def register_objective(name: str,
                       factory: Callable[..., Callable[[np.ndarray], float]],
                       family: str = 'return_free') -> None:
    """
    Add a new objective factory to the registry.

    Args:
        name: unique objective name (e.g., 'sortino', 'starr', 'min_cvar_target')
        factory: a callable that returns f(w) given required data, e.g. factory(Sigma, mu, ...)
        family: one of {'return_free', 'ratio', 'target'}
    """
    family = family.lower()
    if family == 'return_free':
        _OBJECTIVES_RETURN_FREE[name] = factory
    elif family == 'ratio':
        _OBJECTIVES_RATIO[name] = factory
    elif family == 'target':
        _OBJECTIVES_TARGET[name] = factory
    else:
        raise ValueError("family must be one of {'return_free','ratio','target'}")


# ============================================================
# Dispatcher
# ============================================================

def optimize(objective_name: str,
             cov: np.ndarray,
             mu: Optional[np.ndarray] = None,
             rf: float = 0.0,
             target_return: Optional[float] = None,
             bounds: Optional[Tuple[Tuple[float, float], ...]] = None,
             options: Optional[dict] = None,
             init: str = 'equal',
             extra_constraints: Tuple[dict, ...] = (),
             # objective-specific kwargs routed to the factory:
             **objective_kwargs) -> np.ndarray:
    """
    Unified optimizer.

    Args:
        objective_name: one of the registered objectives.
        cov: covariance matrix Σ.
        mu: expected returns (if required by the objective).
        rf: risk-free (if required).
        target_return: for 'target' family (e.g., min_variance_target).
        bounds: weight bounds (default (0,1)).
        options: scipy minimize options.
        init: 'equal' or 'inv_vol' initialization.
        extra_constraints: additional scipy-style constraints.
        **objective_kwargs: forwarded to the objective factory (e.g., use_excess=True, etc.)

    Returns:
        Optimal weight vector (np.ndarray).
    """
    _check_mvo_inputs(cov, mu, target_return, rf, bounds)
    cov = np.asarray(cov, dtype=float)
    if mu is not None:
        mu = np.asarray(mu, dtype=float)
    n = cov.shape[0]
    if bounds is None:
        bounds = ((0.0, 1.0),) * n

    # Build initial guess
    if init == 'inv_vol':
        vol = np.sqrt(np.clip(np.diag(cov), 1e-16, None))
        w0 = (1.0 / vol) / np.sum(1.0 / vol)
    else:
        w0 = np.repeat(1.0 / n, n)

    base_constraints = [_sum_to_one_constraint()]
    constraints = tuple(base_constraints) + tuple(extra_constraints)

    # Select the objective family and build the objective function f(w)
    if objective_name in _OBJECTIVES_RETURN_FREE:
        factory = _OBJECTIVES_RETURN_FREE[objective_name]
        # Constant scaling preserves the minimizer across covariance units.
        sigma = cov / np.max(np.diag(cov)) if objective_name in ("gmv", "erc", "min_variance_target") else cov
        obj = factory(sigma, **objective_kwargs)

    elif objective_name in _OBJECTIVES_RATIO:
        factory = _OBJECTIVES_RATIO[objective_name]
        # msr vs msr_excess
        if objective_name == 'msr':
            if mu is None:
                raise ValueError("Objective 'msr' requires mu.")
            obj = factory(mu, cov, rf, **objective_kwargs)
        else:
            if mu is None:
                raise ValueError("Objective 'msr_excess' requires mu as EXCESS returns.")
            obj = factory(mu, cov, **objective_kwargs)

    elif objective_name in _OBJECTIVES_TARGET:
        if mu is None or target_return is None:
            raise ValueError(f"Objective '{objective_name}' requires mu and target_return.")
        factory = _OBJECTIVES_TARGET[objective_name]
        # Constant scaling preserves the minimizer across covariance units.
        sigma = cov / np.max(np.diag(cov)) if objective_name in ("gmv", "erc", "min_variance_target") else cov
        obj = factory(sigma, **objective_kwargs)
        # add target-return constraint
        if mu.min() != mu.max():
            constraints = constraints + (_target_return_constraint(mu, target_return),)
        elif target_return != mu[0]:
            raise ValueError("Infeasible target return")

    else:
        raise ValueError(f"Unknown objective '{objective_name}'.")

    w = _solve_slsqp(obj, w0, bounds, constraints, options)
    if objective_name in _OBJECTIVES_TARGET and abs(w @ mu - target_return) > 1e-8:
        raise RuntimeError("Target return was not achieved")
    if objective_name == "erc":
        variance = w @ cov @ w
        if variance <= 0 or np.max(np.abs(_risk_contrib(w, cov) / variance - 1/n)) > 1e-4:
            raise RuntimeError("Equal risk contributions were not achieved")
    return w


# ============================================================
# Public thin wrappers (call the dispatcher)
# ============================================================

def gmv(cov: np.ndarray, **kwargs) -> np.ndarray:
    return optimize('gmv', cov=cov, **kwargs)

def erc(cov: np.ndarray, **kwargs) -> np.ndarray:
    # good default init for ERC
    kwargs.setdefault('init', 'inv_vol')
    return optimize('erc', cov=cov, **kwargs)

def msr(riskfree_rate: float, er: np.ndarray, cov: np.ndarray, **kwargs) -> np.ndarray:
    return optimize('msr', cov=cov, mu=er, rf=riskfree_rate, **kwargs)

def msr_timevarying_rf(er_excess: np.ndarray, cov: np.ndarray, **kwargs) -> np.ndarray:
    return optimize('msr_excess', cov=cov, mu=er_excess, **kwargs)

def minimize_vol(target_return: float, er: np.ndarray, cov: np.ndarray, **kwargs) -> np.ndarray:
    return optimize('min_variance_target', cov=cov, mu=er, target_return=target_return, **kwargs)

def optimal_weights(n_points: int, er: np.ndarray, cov: np.ndarray, **kwargs) -> np.ndarray:
    target_rs = np.linspace(float(er.min()), float(er.max()), int(n_points))
    W = []
    for R in target_rs:
        W.append(minimize_vol(R, er, cov, **kwargs))
    return np.vstack(W)
