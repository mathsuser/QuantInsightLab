import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.estimators.AgnosticOptimizer import AgnosticOptimizer

@pytest.fixture
def toy_data():
    np.random.seed(42)
    N = 4
    Sigma = np.array([
        [0.04, 0.01, 0.01, 0.01],
        [0.01, 0.09, 0.01, 0.01],
        [0.01, 0.01, 0.16, 0.01],
        [0.01, 0.01, 0.01, 0.25],
    ])
    volatilities = np.sqrt(np.diag(Sigma))
    betas = np.array([1.0, 0.8, 1.2, 1.1])
    return Sigma, volatilities, betas

def test_global_min_variance(toy_data):
    Sigma, volatilities, betas = toy_data
    opt = AgnosticOptimizer(Sigma, volatilities=volatilities, betas=betas)
    w = opt.global_min_variance()
    assert np.isclose(np.sum(w), 1), "Weights must sum to 1"
    assert np.all(w >= -1e-8), "Weights must be non-negative"
    assert np.all(w <= 1+1e-8), "Weights must be <= 1"


def test_maximize_diversification_ratio(toy_data):
    Sigma, volatilities, betas = toy_data
    opt = AgnosticOptimizer(Sigma, volatilities=volatilities, betas=betas)
    w = opt.maximize_diversification_ratio()
    assert np.isclose(np.sum(w), 1), "Weights must sum to 1"
    assert np.all(w >= -1e-8), "Weights must be non-negative"
    assert np.all(w <= 1+1e-8), "Weights must be <= 1"


def test_maximize_beta_risk_ratio(toy_data):
    Sigma, volatilities, betas = toy_data
    opt = AgnosticOptimizer(Sigma, volatilities=volatilities, betas=betas)
    w = opt.maximize_beta_risk_ratio()
    assert np.isclose(np.sum(w), 1), "Weights must sum to 1"
    assert np.all(w >= -1e-8), "Weights must be non-negative"
    assert np.all(w <= 1+1e-8), "Weights must be <= 1"


def test_equal_risk_contributions(toy_data):
    Sigma, volatilities, betas = toy_data
    opt = AgnosticOptimizer(Sigma, volatilities=volatilities, betas=betas)
    w = opt.equal_risk_contributions()
    assert np.isclose(np.sum(w), 1), "Weights must sum to 1"
    assert np.all(w >= -1e-8), "Weights must be non-negative"
    assert np.all(w <= 1+1e-8), "Weights must be <= 1"
    rc = opt._risk_contribution(w)
    assert np.allclose(rc, np.ones_like(rc)/len(rc), atol=1e-2), "Risk contributions should be nearly equal"
