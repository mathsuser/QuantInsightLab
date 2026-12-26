"""AI-generated Q05 regression and independent numerical checks."""
import numpy as np
import pandas as pd
import pytest
from pytest import approx

from src.fixed_income import math as fi
from src.fixed_income.structs import BondInput


@pytest.fixture
def bond():
    return BondInput("5Y", "2000-05-15", "2005-05-15", "2000-07-06",
                     .0675, 102.640625, 1_000_000)


def test_schedule_and_reset():
    b = BondInput("2Y", "2023-01-01", "2025-01-01", "2023-07-01", .05, 100, 100,
                  coupon_days=["07-01", "01-01"])
    assert fi.compute_accrued_interest(b) == 0
    assert fi.generate_cash_flows(b).tolist() == [2.5, 2.5, 102.5]
    b.settlement_date = pd.Timestamp("2024-04-01")
    assert fi.compute_accrued_interest(b, "30/360") == approx(1.25)
    assert fi.get_year_fraction(pd.Timestamp("2024-01-30"), pd.Timestamp("2024-02-15"), "30/360") == 15/360


def test_leap_month_end():
    b = BondInput("1Y", "2023-08-31", "2024-08-31", "2023-08-31", .05, 100, 100,
                  coupon_days=["02-28", "08-31"])
    assert fi.generate_coupon_dates(b)[0] == pd.Timestamp("2024-02-29")


@pytest.mark.parametrize("days", [[], ["05-15"], ["05-15", "05-15"], ["01-01", "07-01"], ["05-15", "12-15"]])
def test_invalid_schedule(bond, days):
    bond.coupon_days = days
    with pytest.raises(ValueError):
        fi.generate_cash_flows(bond)


@pytest.mark.parametrize("mode", ["semiannual", "annual", "quarterly", "continuous"])
def test_conversion(mode):
    df = fi.spot_to_discount_factor(.04, 3, mode)
    assert fi.discount_factor_to_spot(df, 3, mode) == approx(.04)
    assert fi.inst_to_ann(fi.ann_to_inst(.04)) == approx(.04)
    assert fi.ann_to_disc(.04, 2) == approx(1/1.04**2)


def test_flat_par_and_interpolation():
    curve = fi.bootstrap_spot_curve({"US6M": 5, "US2Y": 5})
    np.testing.assert_allclose(curve, .05)
    flows = pd.Series([2.5, 2.5, 2.5, 102.5], index=pd.date_range("2023-07-01", periods=4, freq="6MS"))
    assert fi.price_bond_from_spot_curve(flows, pd.Timestamp("2023-01-01"), curve,
                                         convention="30/360") == approx(100)
    assert fi.bond_price(2, 100, .05, 2, .05).iloc[0] == approx(100)
    assert fi.compute_ytm(100, flows, pd.Timestamp("2023-01-01"), convention="30/360") == approx(.05)


@pytest.mark.parametrize("quotes", [{}, {"US1Y": 5}, {"US6M": 5, "US1Y": np.nan},
                                     {"US6M": 5, "US2Y": 200}, {"US6M": 5, "US9M": 6}])
def test_invalid_curve(quotes):
    with pytest.raises(ValueError):
        fi.bootstrap_spot_curve(quotes)


def test_curve_limits(bond):
    with pytest.raises(ValueError):
        fi.bootstrap_spot_curve({"US6M": 5}, "invalid")
    with pytest.raises(ValueError):
        fi.price_bond_from_spot_curve(fi.generate_cash_flows(bond), bond.settlement_date,
                                      pd.Series([.05], index=[1]))


def test_workbook_and_calendar_ytm(bond):
    from pathlib import Path
    from src.shared.data_loader import load_yield_curve_data, get_yields_on_date
    data = load_yield_curve_data(Path(__file__).resolve().parents[1] /
                                 "data/raw/core_assets/us_treasury_yields_daily.xlsx")
    flows = fi.generate_cash_flows(bond)
    for date, target in [("2000-05-15", 1010072.93), ("2000-07-06", 1033573.16)]:
        quotes, _, used = get_yields_on_date(data, date)
        assert used == pd.Timestamp(date)
        curve = fi.bootstrap_spot_curve(quotes)
        dirty = fi.price_bond_from_spot_curve(flows, bond.settlement_date, curve)
        assert dirty == approx(target, abs=.005)
        if date == "2000-05-15":
            assert dirty - fi.compute_accrued_interest(bond) == approx(1000534.88, abs=.005)
    paid = 1026406.25 + 33750 * 52/184
    y = fi.compute_ytm(paid, flows, bond.settlement_date)
    assert sum(cf / (1+y/2)**(2*(dt-bond.settlement_date).days/365.25)
               for dt, cf in flows.items()) == approx(paid, abs=1e-5)


@pytest.mark.parametrize("reinvest", [True, False])
def test_redemption(bond, reinvest):
    flows = fi.generate_cash_flows(bond)
    result = fi.calculate_holding_return(bond, flows, reinvest, .06111)
    assert fi.calculate_partial_holding_return(bond, flows, bond.maturity_date, 100,
                                               reinvest, .06111) == result
    expected = 1e6 + sum(33750*(1+.06111/2)**(k if reinvest else 0) for k in range(10))
    assert result["Total Cash"] == approx(expected, abs=.001)
    assert sum(result["PnL Attribution"].values()) == approx(expected-result["Dirty Price Paid"])


@pytest.mark.parametrize("date,price,interest", [("2000-09-06", 100, 0), ("2000-11-15", 100, 0),
                                                 ("2002-07-06", 105, 7508.24), ("2003-07-06", 95, 17955.39)])
def test_sale(bond, date, price, interest):
    r = fi.calculate_partial_holding_return(bond, fi.generate_cash_flows(bond), date, price, True, .06111)
    assert r["Reinvestment Interest"] == approx(interest, abs=.005)
    assert r["Total Cash"] - r["Dirty Price Paid"] == approx(sum(r["PnL Attribution"].values()))
    if date == "2000-09-06":
        assert r["Sale Accrued Interest"] == approx(33750 * 114/184)
    if date == "2000-11-15":
        assert r["Total Cash"] == 1033750


@pytest.mark.parametrize("date", ["2000-07-06", "2005-05-16"])
def test_sale_bounds(bond, date):
    with pytest.raises(ValueError):
        fi.calculate_partial_holding_return(bond, fi.generate_cash_flows(bond), date, 100)


def test_monthly():
    r = fi.bond_total_return(pd.DataFrame({"price": [100]*15}), 100, .05, 2)
    assert r.index[r.price > 0].tolist() == [6, 12]
    np.testing.assert_allclose(r.price[r.price > 0], .025)


def test_risk():
    flows = fi.bond_cash_flows(5, 100, .06, 2).rename("coupon")
    mac = fi.macaulay_duration(flows, .03)
    annual = fi.modified_duration(mac, .06, 2)/2
    assert annual == approx(4.265101, abs=1e-6)

    def price(y):
        return sum(3/(1+y/2)**k for k in range(1, 11)) + 100/(1+y/2)**10

    h = .0001
    low, high = price(.06-h), price(.06+h)
    assert fi.effective_duration(low, high, 100, h) == approx(annual)
    convexity = fi.effective_convexity(low, 100, high, h)
    exact = sum(k*(k+1)*v/1.03**(k+2) for k, v in flows.items()) / 400
    assert convexity == approx(exact)
    assert fi.price_change_approx(annual, convexity, h) == approx(high/100-1, abs=1e-10)


def test_matching():
    short, target, long = [pd.Series([100], index=[t]) for t in [2, 5, 10]]
    w = fi.match_durations(target, short, long, .03)
    assert 2*w + 10*(1-w) == approx(5)
    with pytest.raises(ValueError):
        fi.match_durations(target, short, short, .03)


def test_cir(monkeypatch):
    monkeypatch.setattr(np.random, "normal", lambda loc, scale, size: np.zeros(size))
    rates, prices = fi.cir(1, 2, b=.03)
    np.testing.assert_allclose(rates, .03)
    np.testing.assert_allclose(prices.iloc[-1], 1)
    assert (prices > 0).all().all()
    with pytest.raises(ValueError):
        fi.cir(sigma=0)
