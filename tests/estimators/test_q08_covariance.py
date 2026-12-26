"""AI-generated Q08 checks of estimators, historical references and validation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso, ElasticNet

from src.estimators.CovarianceEstimator import CovarianceEstimator
from src.estimators import MVO_inputs_utils as m
from src.estimators.AgnosticOptimizer import AgnosticOptimizer
from src.portfolio import MVO

DATA = Path(__file__).resolve().parents[2] / "data/mvo_data"


@pytest.fixture(autouse=True)
def serial(monkeypatch):
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")


def study(name):
    sp = name == 'SP100'
    snapshot = '20251106' if sp else '20251029'

    def read(freq, file):
        return pd.read_csv(DATA / f'{name}_{freq}_{snapshot}' / f'{file}.csv',
                           index_col='Date', parse_dates=True)

    r = read('monthly', 'returns').drop(columns=['OEF'], errors='ignore')
    r = r.loc[:, r.iloc[:12].ne(0).any()]
    daily = read('daily', 'returns')[r.columns]
    f = read('monthly', 'factors' if sp else 'fama_french_factors')
    start, end = (198, 248) if sp else (60, 72)
    x = r.iloc[:start].sub(f.RF.iloc[:start], axis=0)
    t = r.iloc[start:end]
    d = daily[daily.index.to_period('M').isin(t.index.to_period('M'))]
    assert x.index.max() < t.index.min()
    return x, f.iloc[:start], t, d


@pytest.mark.parametrize('name,n,months,days,cond', [
    ('SP100', 81, 50, 1049, 697.136065), ('XLK', 44, 12, 252, 127.760267)])
def test_reference_and_rank(name, n, months, days, cond):
    _, _, t, d = study(name)
    realised = m.calculate_realised_covariance(t, d[d.columns[::-1]])
    assert len(realised) == months and d.shape == (days, n)
    for date, matrix in realised.items():
        r = d[d.index.to_period('M') == date.to_period('M')].values
        centered = r - r.mean(axis=0)
        expected = centered.T @ centered * len(r)/(len(r)-1)
        np.testing.assert_allclose(matrix, expected, atol=1e-14)
        # Reconcile with the standalone project's uncentred reference.
        np.testing.assert_allclose(r.T@r, expected*(len(r)-1)/len(r)
                                   + len(r)*np.outer(r.mean(0), r.mean(0)), atol=1e-14)
        assert np.linalg.matrix_rank(matrix) == len(r)-1 < n
        assert np.isinf(m.condition_number(matrix))
    avg = np.mean(list(realised.values()), axis=0)
    assert np.linalg.matrix_rank(avg) == n and np.linalg.eigvalsh(avg).min() > 0
    assert m.condition_number(avg) == pytest.approx(cond)


@pytest.fixture
def toy():
    t = pd.DataFrame(0., index=pd.to_datetime(['2024-01-31','2024-02-29']), columns=['A','B'])
    d = pd.DataFrame([[1.,0.],[-1.,0.],[0.,2.],[0.,-2.]], columns=t.columns,
                     index=pd.to_datetime(['2024-01-02','2024-01-03','2024-02-01','2024-02-02']))
    return t, d


@pytest.mark.parametrize('problem', ['missing', 'single', 'nan', 'duplicate', 'order', 'asset'])
def test_daily_coverage(toy, problem):
    t, d = toy
    if problem == 'missing':
        d = d.iloc[2:]
    elif problem == 'single':
        d = d.iloc[1:]
    elif problem == 'nan':
        d.iloc[1, 0] = np.nan
    elif problem == 'duplicate':
        d = pd.concat([d,d.iloc[-1:]])
    elif problem == 'order':
        d = d.iloc[::-1]
    else:
        d = d[['A']]
    with pytest.raises(ValueError):
        m.calculate_realised_covariance(t, d)


def test_metrics_and_labels(toy):
    t, d = toy
    # Monthly diagonals [4,0] and [0,16] give an average of [2,8].
    estimate = pd.DataFrame(np.diag([8.,2.]), index=t.columns, columns=t.columns)
    result = m.validation_covariance({'a':estimate,'b':estimate.iloc[::-1,::-1]},t,d)
    np.testing.assert_allclose(result.loc['a'], [np.sqrt(72),36,1.25,.75,-1,4])
    np.testing.assert_allclose(result.loc['a'], result.loc['b'])
    with pytest.raises(ValueError):
        m.validation_covariance({'a':estimate.rename(columns={'B':'C'})},t,d)
    with pytest.raises(ValueError):
        m.validation_covariance({'a':estimate},t,d,metrics=['unknown'])


def test_metric_eligibility():
    with np.errstate(all='raise'):
        assert np.isnan(m.spearman_rank_corr([1,1],[1,2]))
        assert np.isnan(m.ratio_test([1],[0])[0])
        assert m.condition_number(np.zeros((2,2))) == np.inf
    with pytest.raises(ValueError):
        m.condition_number(np.diag([1.,-1.]))


def test_structured():
    x, _, _, _ = study('SP100')
    obj = CovarianceEstimator(x)
    s = x.cov().values
    np.testing.assert_allclose(obj.sample_covariance(), s)
    np.testing.assert_allclose(obj.scaled_identity_covariance(), np.eye(81)*np.trace(s)/81)
    rho = x.corr().values[np.triu_indices(81, 1)].mean()
    vol = x.std().values
    expected = rho*np.outer(vol,vol)+(1-rho)*np.diag(vol**2)
    np.testing.assert_allclose(obj.constant_correlation_covariance(), expected)
    np.testing.assert_allclose(obj.pca_covariance(81), s+1e-8*np.eye(81), atol=1e-14)
    eig, vectors = np.linalg.eigh(s)
    common = (vectors[:,-5:]*eig[-5:]) @ vectors[:,-5:].T
    np.fill_diagonal(common, np.diag(s))
    np.testing.assert_allclose(obj.pca_covariance(5), common, atol=1e-13)


@pytest.mark.parametrize('method', ['OLS','Ridge_CV','LASSO_CV','ElasticNet_CV'])
def test_factor_covariance(method):
    y, factors, _, _ = study('XLK')
    y = y.iloc[:,:4]
    f = factors[['Mkt-RF','SMB','HML','RMW','CMA']]
    params = json.loads((DATA/'XLK_hyperparams_2000-01-31_2004-12-31.json').read_text())
    ridge, lasso, elastic = [params[k]['best_params'] for k in ['ridge','lasso','elastic_net']]
    overrides = {'model_params': {'ridge': {'lambda': ridge['alpha']},
                                  'lasso': {'lambda_hat': lasso['alpha']},
                                  'elastic_net': {'lambda_hat': elastic['alpha'], 'l1_ratio':elastic['l1_ratio']}}}
    matrices, betas = m.estimation_covariance(y, f.iloc[::-1], method, True, overrides)
    z = f.values
    if method == 'OLS':
        coef = np.linalg.lstsq(z, y.values, rcond=None)[0]
    elif method == 'Ridge_CV':
        coef = np.linalg.solve(z.T@z + ridge['alpha']*np.eye(5), z.T@y.values)
    else:
        model = Lasso(**lasso, fit_intercept=False) if method=='LASSO_CV' else ElasticNet(**elastic, fit_intercept=False)
        coef = np.stack([model.fit(z, y[col]).coef_.copy() for col in y], axis=1)
    np.testing.assert_allclose(betas[method], coef.T, atol=1e-11)
    expected = coef.T @ f.cov().values @ coef + np.diag((y.values-z@coef).var(axis=0,ddof=1))
    np.testing.assert_allclose(matrices[method], expected, atol=1e-13)
    with pytest.raises(ValueError):
        m.estimation_covariance(y,f.iloc[1:],method)


@pytest.mark.parametrize('value', [-.01,1.1,np.nan])
def test_invalid_shrinkage(value):
    with pytest.raises(ValueError):
        CovarianceEstimator(np.eye(3)).shrinkage_covariance(np.eye(3),value)


def test_target_and_intensity_labels(toy):
    t, d = toy
    obj = CovarianceEstimator(d)
    target = pd.DataFrame(np.diag([2.,3.]), index=t.columns, columns=t.columns)
    np.testing.assert_allclose(obj.shrinkage_covariance(target.iloc[::-1,::-1],1),target)
    with pytest.raises(ValueError):
        obj.shrinkage_covariance(np.eye(3))
    results = m.shrinkage_sensitivity_analysis(d,None,t,d,['Scaled_Identity'],[.201,.202])
    assert len(results['Scaled_Identity']) == 2


def test_consolidated_grid_and_portfolio():
    x,f,t,d = study('SP100')
    targets = ['Constant_Correlation','Scaled_Identity','OLS','PCA']
    estimates = m.estimation_covariance(x,f,['Sample','Shrinkage']+targets,
                                        shrink_target='Scaled_Identity')
    scores = m.validation_covariance(estimates,t,d)
    np.testing.assert_allclose(scores.frobenius, [.181149,.191022,.187319,.306020,.174125,.183832],atol=6e-7)
    assert np.isnan(scores.loc['Scaled_Identity','spearman_rank'])
    avg = np.mean(list(m.calculate_realised_covariance(t,d).values()),axis=0)
    grid = m.shrinkage_sensitivity_analysis(x,f,t,d,targets,np.linspace(0,1,11))
    losses = {}
    for key, rows in grid.items():
        for intensity, row in rows.items():
            expected = (1-intensity)*x.cov()+intensity*estimates[key]
            np.testing.assert_allclose(row['cov_matrix'],expected,atol=1e-13)
            assert np.linalg.eigvalsh(expected).min() >= -1e-12
            losses[key,intensity] = row['metrics']['frobenius']
            assert losses[key,intensity] == pytest.approx(np.linalg.norm(expected-avg))
    assert len(losses)==44 and min(losses,key=losses.get)==('OLS',1.)
    for matrix in estimates.values():
        c = matrix.values
        w, v = AgnosticOptimizer(c).global_min_variance(), MVO.gmv(c)
        assert w@c@w == pytest.approx(v@c@v,abs=1e-9)
