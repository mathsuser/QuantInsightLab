"""AI-generated checks for dividend payments, yields and purchasing power."""
import numpy as np
import pandas as pd
import pytest

from src.performance import dividend_metrics as dm

DATES = pd.date_range("2020-01-31", periods=24, freq="ME")


def test_flows_and_cash_balances():
    cpi = pd.Series([100, 105, 110], index=DATES[:3])
    payments = pd.Series(10., index=cpi.index)
    res = dm.calculate_cumulative_income(payments, cpi)
    np.testing.assert_allclose(res.iloc[-1], [30, 11+1100/105+10, 10+1000/105+1000/110])
    assert res.iloc[-1, 2] != pytest.approx(30/1.1)
    avg = dm.calculate_real_dividend_income(payments, cpi, base_period="average")
    np.testing.assert_allclose(avg.Real_Dividend, 1050/cpi)
    for bad in [cpi.drop(cpi.index[1]), cpi*0, cpi*np.nan]:
        with pytest.raises(ValueError):
            dm.calculate_cumulative_income(payments, bad)


@pytest.mark.parametrize("freq,step", [("ME", 1), ("M", 1), ("Q", 3), ("QE", 3), ("A", 12), ("YE", 12)])
def test_annualization_and_units(freq, step):
    dates = DATES[::step]
    payments = pd.Series(.5*step, index=dates)
    nominal = dm.calculate_yield_metrics(payments*0+100, payments, freq, payments*0+7)
    np.testing.assert_allclose(nominal.iloc[-1], [6, 6, 7])
    assert nominal.TTM_Dividend_Yield.isna().sum() == 12//step - 1
    real = dm.calculate_real_yield_metrics(nominal, payments*0+(1.01**step-1), freq)
    assert real.iloc[-1, 1] == pytest.approx(100*(1.06/1.01**12-1))


def test_missing_period_and_invalid_inputs():
    x = pd.Series(1., index=DATES)
    with pytest.raises(ValueError):
        dm.calculate_yield_metrics(x, x.drop(DATES[4]))
    with pytest.raises(ValueError):
        dm.calculate_yield_metrics(x*0, x)
    with pytest.raises(ValueError):
        dm.calculate_real_yield_metrics(x.to_frame(), x, freq="W")
    with pytest.raises(ValueError):
        dm.calculate_real_yield_metrics(x.to_frame(), -x)
    with pytest.raises(ValueError):
        dm.calculate_income_stability_metrics(x.drop(DATES[12]))


@pytest.mark.parametrize("first", [0, 1])
def test_valid_growth_comparisons_only(first):
    x = pd.Series([first]*12+[2]*12, index=DATES)
    metrics = dm.calculate_income_stability_metrics(x)
    if first:
        assert metrics["Positive_Growth_Periods"] == metrics["Mean_Growth_Rate"] == 100
        assert metrics["Growth_Volatility"] == 0
    else:
        assert metrics["Payment_Consistency"] == 50
        for key in ("Positive_Growth_Periods", "Mean_Growth_Rate", "Recent_Growth_Trend"):
            assert np.isnan(metrics[key])
