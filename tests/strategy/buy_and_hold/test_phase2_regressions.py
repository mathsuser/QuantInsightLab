"""AI-generated offline regression tests for historical wealth and buy-and-hold."""
import numpy as np
import pandas as pd
import pytest

from interactive.wealth_tracker.wealth_plot_engine import _percent
from interactive.wealth_tracker.wealth_plot_engine_multi import align_sp500_to_target_index
from src.performance import backtest, returns, statistics
from src.strategy.buy_and_hold.buy_and_hold import run_static_backtest as monthly
from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1 as flexible

DATES = pd.date_range("2020-01-31", periods=3, freq="ME")
WEIGHTS = pd.Series({"A": .5, "B": .5})
MARKET = pd.DataFrame({"A": [.2, -.1, 0], "B": [-.1, .2, 0]}, index=DATES)


@pytest.fixture(params=[monthly, flexible])
def engine(request):
    return request.param


def test_initial_loss_and_tail_units():
    loss = statistics.calculate_drawdown(pd.Series([-.2, .1]))
    np.testing.assert_allclose(loss.drawdown, [-.2, -.12])
    r = pd.Series(np.linspace(-.2, .2, 101), index=pd.date_range("2000-01-31", periods=101, freq="ME"))
    df = pd.DataFrame({"Monthly Return": r, "Nominal Wealth ($)": (1 + r).cumprod()})
    row = statistics.single_asset_backtest_summary(df, asset_label="Stock", wealth_col="Nominal Wealth ($)").iloc[0]
    assert _percent(row["VaR_5%"]) == pytest.approx(18)
    assert _percent(row["CVaR_5%"]) == pytest.approx(19)


@pytest.mark.parametrize("asset,expected", [
    ("sp500", [1210, 1230, 1232]),
    ("treasury", [1000, 1008, 1000 * 1.004**2]),
    ("cash", [1000, 1012, 1000 * 1.004**3]),
])
@pytest.mark.parametrize("i,strategy", enumerate(["basic", "accumulated", "total_return"]))
def test_asset_paths(engine, asset, expected, i, strategy):
    raw = pd.DataFrame({"CPI": [100, 105, 110]}, index=DATES)
    if asset == "sp500":
        table = returns.compute_total_return(raw.assign(P=[100, 110, 121], D=[24, 24, 0]),
                                             "P", "CPI", "D", initial_investment=700, strategy=strategy)
    else:
        fn = returns.compute_cash_return if asset == "cash" else returns.compute_bond_return
        table = fn(raw.assign(Y=.004), "Y", "CPI", initial_investment=700, strategy=strategy)
    assert table.filter(like="Nominal Wealth").iloc[-1, 0] == pytest.approx(expected[i] * .7)
    z = engine(table, strategy=strategy, initial_wealth=1000, real_returns=True, return_summary=True)
    assert z["Wealth Path"].iloc[-1] == pytest.approx(expected[i])
    assert z["Real Wealth Path"].iloc[-1] == pytest.approx(expected[i] / 1.1)
    assert (1 + z["Portfolio Returns"]).prod() == pytest.approx(expected[i] / 1000)
    assert z["Summary"]["Years Invested"].iloc[0] == (.25 if asset == "cash" else .17)


def test_bond_sale_and_coupon():
    raw = pd.DataFrame({"y": [.003, .004, .005], "CPI": 100}, index=DATES)
    # Discount each remaining payment separately.
    def sale(c, y):
        return sum(c / (1+y)**t for t in range(1, 120)) + (1+y)**-119
    p, q = sale(.003, .004), sale(.004, .005)
    tr = returns.compute_bond_return(raw, "y", "CPI")
    np.testing.assert_allclose(tr["Total Monthly Return"], [0, p+.003-1, q+.004-1])
    acc = returns.compute_bond_return(raw, "y", "CPI", 10000, strategy="accumulated")
    np.testing.assert_allclose(acc["Monthly Coupon Income ($)"], [0, 30, 40*p])


def test_slice_uses_purchase_price_and_previous_cpi(engine):
    raw = pd.DataFrame({"P": [100, 110, 121], "D": [0, 24, 24], "CPI": [100, 105, 110]}, index=DATES)
    df = returns.compute_total_return(raw, "P", "CPI", "D", strategy="accumulated")
    z = engine(df, start_date=DATES[-1], strategy="accumulated", initial_wealth=1100,
               real_returns=True, return_summary=True)
    assert z["Wealth Path"].iloc[-1] == pytest.approx(1230)
    assert z["Real Wealth Path"].iloc[-1] == pytest.approx(1230*105/110)
    with pytest.raises(ValueError, match="Price"):
        engine(df.drop(columns="Price"), strategy="accumulated")


def test_drift_contributions_and_missing_sleeve(engine):
    z = engine(MARKET, weights=WEIGHTS, initial_wealth=1000, track_weights=True)
    np.testing.assert_allclose(z["Wealth Path"], [1000, 1050, 1080, 1080])
    assert z["Weights"]["A"].iloc[1] == pytest.approx(600/1050)
    np.testing.assert_allclose(z["Contributions"].sum(axis=1), z["Portfolio Returns"], atol=1e-14)
    with pytest.raises(ValueError):
        engine(MARKET.assign(A=[np.nan, 0, 0]), weights=WEIGHTS)


def test_period_cashflow_and_opening_cpi(engine):
    options = {"unit": "per portfolio"} if engine is flexible else {}
    cpi = pd.Series([100, 101, 102, 105], index=DATES.insert(0, pd.Timestamp("2019-12-31")))
    z = engine(MARKET*0, weights=WEIGHTS, initial_wealth=1000, strategy="accumulated",
               cashflows_df=MARKET*0+2.5, cpi_series=cpi, real_returns=True, return_summary=True, **options)
    np.testing.assert_allclose(z["Wealth Path"], [1000, 1005, 1010, 1015])
    np.testing.assert_allclose(z["Contributions"].sum(axis=1), z["Portfolio Returns"], atol=1e-14)
    np.testing.assert_allclose(z["Real Wealth Path"], z["Wealth Path"]*100/cpi)
    assert z["Summary (Real)"]["Final Real Wealth"].iloc[0] == round(1015/1.05, 2)


def test_period_count_and_summary_units(engine):
    r = pd.DataFrame(.01, index=pd.date_range("2020-01-31", periods=12, freq="ME"), columns=WEIGHTS.index)
    row = engine(r, weights=WEIGHTS, initial_wealth=1000, return_summary=True)["Summary"].iloc[0]
    assert row["Annualized Return"] == round(1.01**12 - 1, 4)
    assert row["Annualized Vol"] == 0 and pd.isna(row["Annualised Sharpe Ratio"])
    assert row["Final Nominal Wealth"] == 1126.83 and row["Years Invested"] == 1


def test_cumulative_balance_slice_and_share_count():
    kw = dict(weights=WEIGHTS, initial_wealth=1000, strategy="accumulated",
              cashflows_df=MARKET.assign(A=[10, 11, 13], B=0), cashflows_cumulative=True,
              start_date=DATES[1])
    with pytest.raises(ValueError, match="acquisition_prices"):
        flexible(MARKET*0, **kw)
    z = flexible(MARKET*0, acquisition_prices={"A": 50, "B": 25}, **kw)
    np.testing.assert_allclose(z["Period Cashflow"], [0, 10, 20])
    with pytest.raises(ValueError, match="total returns"):
        flexible(MARKET, isreturn_toal=True, **kw)


@pytest.mark.parametrize("freq,ppy,opening", [("B", 252, "2024-01-05"), ("W-MON", 52, "2024-01-01")])
def test_close_dates_and_income(freq, ppy, opening):
    idx = pd.date_range("2024-01-08", periods=4, freq=freq)
    payments = pd.Series([5.], index=pd.to_datetime(["2024-01-07"]))
    z = flexible(pd.Series(.01, index=idx), strategy="accumulated", unit="per portfolio",
                 cashflows_df=payments, return_summary=True, initial_wealth=1000)
    assert z["Wealth Path"].index[0] == pd.Timestamp(opening)
    assert z["Summary"].attrs["periods_per_year"] == ppy
    np.testing.assert_allclose(z["Period Cashflow"], [0, 5, 0, 0, 0])


def test_full_windows_and_cohort_selection():
    idx = pd.date_range("2000-01-31", periods=242, freq="ME")
    raw = pd.DataFrame({"P": 100*1.01**np.arange(len(idx)), "CPI": 100}, index=idx)
    df = returns.compute_total_return(raw, "P", "CPI")
    rolling = backtest.rolling_horizon_backtest(df, strategy="total_return")
    assert len(rolling) == 2
    np.testing.assert_allclose(rolling["Final Nominal Wealth"], 1.01**240)
    with pytest.raises(ValueError, match="consecutive"):
        backtest.rolling_horizon_backtest(df.drop(idx[2]))
    cohorts = backtest.multi_start_backtest(raw.assign(R=.01), [2000, 2001], idx[23], return_col="R")
    np.testing.assert_allclose(cohorts["Final Nominal Wealth"], [1.01**24, 1.01**12])


def test_benchmark_levels_and_returns():
    tr = pd.DataFrame({"CPI": 100, "Total Return Index": [100, 110, 121]}, index=DATES)
    np.testing.assert_allclose(align_sp500_to_target_index(tr, DATES).iloc[:, 0], [0, .1, .1])
    np.testing.assert_allclose(align_sp500_to_target_index(MARKET.A, DATES).iloc[:, 0], MARKET.A)


def test_in_memory_notebook_tables_leave_archives_untouched():
    price = pd.DataFrame({"Price": [100, 110, 121], "Dividend": [0, 24, 0], "CPI": 100}, index=DATES)
    rate = pd.DataFrame({"Monthly Rate (decimal)": .004, "CPI": 100}, index=DATES)
    inputs = dict(sp500=price, btc=price, gold=price, treasury=rate, cash=rate, sp500_returns=None)
    snapshot = price.copy()
    tables = returns.historical_return_tables(inputs)
    assert inputs["sp500_returns"] is None
    pd.testing.assert_frame_equal(price, snapshot)
    for name in ("sp500", "btc", "gold", "treasury", "cash"):
        df = tables[name + "_returns"]
        assert df.columns.is_unique
        for strategy in ("basic", "accumulated", "total_return"):
            paths = [fn(df, strategy=strategy, initial_wealth=1000)["Wealth Path"]
                     for fn in (monthly, flexible)]
            pd.testing.assert_series_equal(*paths)
    assert tables["sp500_returns"]["Price+Div Nominal Wealth ($)"].iloc[-1] == pytest.approx(1.23)


def test_empty_cohort_is_reported():
    with pytest.raises(ValueError, match="cohort 2020"):
        backtest.multi_start_backtest(MARKET, [2020], DATES[0] - pd.Timedelta(days=1), return_col="A")
