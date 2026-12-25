"""AI-assisted Q04 regression tests. All observations are synthetic."""
import numpy as np
import pandas as pd
import pytest

from src.performance.compute_returns_universal import compute_returns_universal as calculate


def prices(values, **extra):
    dates = pd.date_range('2025-01-01', periods=len(values), name='Date')
    return pd.DataFrame({'Close': values, **extra}, index=dates)


@pytest.mark.parametrize('method', ['arithmetic', 'log'])
@pytest.mark.parametrize('kind, fields, expected, cash', [
    ('basic', {'Dividends': [0, 2, 0]}, [0, .1, .1], False),
    ('total_return', {}, [0, .1, .1], False),
    ('total_return', {'Dividends': [None, 2, None]}, [0, .12, .1], True),
    ('total_return', {'Adj_Close': [100, 112, 123.2], 'Dividends': [0, 2, 0]}, [0, .12, .1], False),
])
def test_return_benchmark(method, kind, fields, expected, cash):
    data = prices([100, 110, 121], **fields)
    frame, div, meta = calculate(data, return_type=kind, method=method, freq='D',
                                 return_meta=True, round_decimals=None)
    actual = frame.Return
    np.testing.assert_allclose(actual, np.log1p(expected) if method == 'log' else expected)
    wealth = np.exp(actual.sum()) if method == 'log' else (1 + actual).prod()
    assert wealth == pytest.approx(1.232 if cash or 'Adj_Close' in fields else 1.21)
    assert meta['dividends_included_in_returns'] is cash
    assert meta['adjusted_price_used'] == ('Adj_Close' in fields)
    if not fields:
        assert not meta['dividend_observations_available']
        assert div.eq(0).all() and all(meta['dividends_missing_mask'].values())


@pytest.mark.parametrize('kind', ['basic', 'total_return'])
@pytest.mark.parametrize('method', ['arithmetic', 'log'])
def test_gap_and_first_valuation(kind, method):
    data = prices([np.nan, 100, np.nan, 121, 125])
    data['Adj_Close'] = data.Close
    result = calculate(data, freq='D', return_type=kind, method=method,
                       include_dividends=False, round_decimals=None)
    last = 125 / 121 - 1 if method == 'arithmetic' else np.log(125 / 121)
    np.testing.assert_allclose(result.Return, [np.nan, 0, np.nan, np.nan, last])


def test_multi_asset_gaps_are_independent():
    data = prices([100, np.nan, 121, 125]).rename(columns={'Close': 'Value'})
    data['Data_Type'] = 'Close'
    group = pd.concat([data.assign(Ticker='A'), data.assign(Ticker='B', Value=[10, 11, 12, 13])])
    returns, _ = calculate(group, freq='D', return_type='basic')
    assert returns.A.isna().tolist() == [False, True, True, False]
    assert returns.B.iloc[1] == pytest.approx(.1)
    single = calculate(group[group.Ticker == 'A'], freq='D', return_type='basic')[0]
    np.testing.assert_allclose(single.Return, returns.A)


def test_irregular_periods_and_dividends():
    data = prices([100, 104, 108, 110], Dividends=[0, 1, 2, 0])
    data.index = pd.to_datetime(['2024-12-31', '2025-01-06', '2025-01-17', '2025-01-28'])
    monthly, dividends = calculate(data, freq='M')
    assert list(monthly.index) == list(pd.to_datetime(['2024-12-31', '2025-01-31']))
    assert dividends.tolist() == [0, 3]
    assert monthly.Return.iloc[1] == pytest.approx(.13)
    weekly, _ = calculate(data, freq='W')
    assert (weekly.index.weekday == 4).all()
    assert weekly.Return.iloc[1] == pytest.approx(.05)
    assert weekly.Return.iloc[-2:].isna().all()


def test_no_daily_expansion_or_implicit_adjusted_basic():
    data = prices([100, 110, 121]).rename(columns={'Close': 'Adj_Close'})
    data.index = pd.date_range('2025-01-31', periods=3, freq='ME')
    result, _ = calculate(data, freq='D', return_type='basic')
    assert len(result) == 3 and result.Return.isna().all()
    result, _, meta = calculate(data, freq='M', return_type='basic',
                                allow_adj_for_basic=True, return_meta=True)
    assert meta['adjusted_price_used'] and meta['warnings']
    assert result.Return.iloc[-1] == pytest.approx(.1)
