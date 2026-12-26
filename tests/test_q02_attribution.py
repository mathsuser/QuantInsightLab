"""AI-generated Q02 regressions using synthetic observations only."""
import numpy as np
import pandas as pd
import pytest

from interactive.wealth_decomposition import decomp_plot_engine as ui
from src.performance.backtest import run_decomposition_from_backtests as run
from src.performance.decompose_returns import decompose_dividend_compounding as combined
from src.performance.decompose_returns import decompose_wealth_components as separate
from src.performance.returns import historical_return_tables
from src.shared import wealth_decomp_plots as plots
from src.strategy.buy_and_hold.buy_and_hold import STRATEGY_COLUMNS

DATES = pd.date_range("2020-01-31", periods=3, freq="ME")
STRATEGIES = {k: k for k in ("total_return", "basic", "accumulated")}


@pytest.fixture
def tables():
    stock = pd.DataFrame({"Price": [100, 110, 121], "Dividend": [0, 24, 0],
                          "CPI": [100, 105, 110]}, index=DATES)
    rate = pd.DataFrame({"Monthly Rate (decimal)": .004, "CPI": 100}, index=DATES)
    return historical_return_tables(dict(sp500=stock, gold=stock, btc=stock, treasury=rate, cash=rate))


def paths(tr=88, po=80, acc=90):
    return pd.DataFrame({"Total Return": [100, 110, tr], "Price Only": [100, 100, po],
                         "Accumulated": [100, 110, acc]}, index=DATES)


def frames(data):
    return [data[[col]].set_axis(["Nominal Wealth ($)"], axis=1) for col in data]


@pytest.mark.parametrize("tr,po,acc,expected", [
    (88, 80, 90, [-20, 10, -2]), (121, 110, 120, [10, 10, 1]),
    (100, 90, 100, [-10, 10, 0]), (0, 0, 10, [-100, 10, -10]),
])
def test_both_interfaces_and_signed_shares(tr, po, acc, expected):
    data = paths(tr, po, acc)
    a = separate(*frames(data))
    b = combined(data, verbose=False)
    np.testing.assert_allclose(a["components_df"].iloc[-1], [100, *expected])
    np.testing.assert_allclose(b["summary_df"]["Amount ($)"], expected)
    np.testing.assert_allclose(a["components_df"].sum(axis=1), data["Total Return"])
    for key, label in zip(("price_ts", "principal_ts", "interest_ts"), a["components_df"].columns[1:]):
        np.testing.assert_allclose(b["series"][key], a["components_df"][label])
    for column, divisor in [("% of total gain", tr - 100), ("% of final TR", tr)]:
        if divisor:
            np.testing.assert_allclose(b["summary_df"][column], 100*np.array(expected)/divisor)
        else:
            assert b["summary_df"][column].isna().all()
    assert a["percent_df"].iloc[-1].isna().all() == (tr == 0)


@pytest.mark.parametrize("asset", ["sp500", "cash", "treasury"])
@pytest.mark.parametrize("real", [False, True])
def test_q01_column_resolution(tables, asset, real):
    data = tables[asset + "_returns"]
    opening = 1.1 if real and asset == "sp500" else 1.
    z = combined(data, prefer_real=real, initial_wealth=opening, verbose=False)
    assert all(("Real Wealth" if real else "Nominal Wealth") in c for c in z["cols"].values())
    np.testing.assert_allclose(z["series"]["tr_ts"], data[z["cols"]["tr"]])


@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("real,base,expected", [
    (False, "start", [1000, 210, 20, 2]),
    (True, "start", [1000, 100, 20/1.1, 2/1.1]),
    (True, "end", [1100, 110, 20, 2]),
])
def test_earned_month_and_purchasing_power(tables, start, real, base, expected):
    z = run(tables["sp500_returns"], DATES[start], DATES[-1], STRATEGIES,
            initial_wealth=1000, real_returns=real, real_base=base)
    assert z["basis"] == ("real" if real else "nominal")
    out = z["decomposition"]["components_df"]
    np.testing.assert_allclose(out.iloc[-1], expected)
    assert out.index.equals(DATES[start:])


@pytest.mark.parametrize("asset,start,n", [("cash", 0, 3), ("treasury", 1, 2)])
def test_first_income_is_not_capital(tables, asset, start, n):
    z = run(tables[asset+"_returns"], DATES[start], DATES[-1], STRATEGIES, initial_wealth=1000)
    c = z["decomposition"]["components_df"]
    np.testing.assert_allclose(c.iloc[0], [1000, 0, 4, 0], atol=1e-9)
    np.testing.assert_allclose(c.iloc[-1], [1000, 0, 4*n, 1000*1.004**n-1000-4*n], atol=1e-9)


def test_normalization_requires_opt_in():
    data = paths()
    data["Price Only"] *= 2
    with pytest.raises(ValueError):
        combined(data)
    assert combined(data, normalize_start=True, verbose=False)["finals"]["price_gain"] == -20
    with pytest.raises(ValueError):
        separate(*frames(data), initial_wealth=100, normalize_start=True)


def test_invalid_dates_and_levels():
    tr, po, acc = frames(paths())
    for bad in (po.iloc[1:], po.iloc[::-1], po*float("nan"), po*float("inf")):
        with pytest.raises(ValueError):
            separate(tr, bad, acc)
    with pytest.raises(ValueError):
        combined(paths().iloc[[0, 0, 2]])
    with pytest.raises(ValueError):
        combined(paths().assign(TR=100))
    with pytest.raises(ValueError):
        combined(paths().rename(columns={"Total Return": "Real Total Return"}), prefer_real=True)


def test_signed_plots_and_units(monkeypatch):
    monkeypatch.setattr(plots.go.Figure, "show", lambda self: None)
    monkeypatch.setattr(plots.plt, "show", lambda: None)
    c = separate(*frames(paths()))["components_df"]
    c.iloc[1, 1] = 5  # sign changes within the series
    plots.plot_components_area(c)
    plots.plot_percent_area(c)
    plots.plot_final_decomposition_bar(c)
    fig = plots.plot_final_decomposition_bar(c, logy=True, use_plotly=True)
    assert fig.layout.yaxis.type == "linear"
    assert fig.data[0].y[-1] == -2
    calls = []
    monkeypatch.setattr(ui, "plot_components_area", lambda *a, **k: calls.append("amount"))
    monkeypatch.setattr(ui, "plot_percent_area", lambda *a, **k: calls.append("percent"))
    for view in ("absolute", "percent"):
        ui.render_decomposition({"components": c, "view": view})
    assert calls == ["amount", "percent"]


def test_widget_includes_price_and_final_month(tables, monkeypatch):
    rendered = []
    monkeypatch.setattr(ui, "render_decomposition", rendered.append)
    ui.run_decomp_engine({"S&P 500": {"returns": tables["sp500_returns"]}}, run,
                         {"S&P 500": "equity"}, strategy_columns=STRATEGY_COLUMNS, display_ui=False)
    out = rendered[0]["components"]
    assert out.index.equals(DATES)
    assert out.iloc[-1].sum() == pytest.approx(out.iloc[0].sum()*1.232)


@pytest.mark.parametrize("middle", [109, 114])
def test_break_even_after_compounding(middle):
    stock = pd.DataFrame({"Price": [100, middle, 99], "Dividend": [0, 0, 12],
                          "CPI": 100}, index=DATES)
    rate = pd.DataFrame({"Monthly Rate (decimal)": .004, "CPI": 100}, index=DATES)
    data = historical_return_tables(dict(sp500=stock, gold=stock, btc=stock, treasury=rate, cash=rate))
    result = run(data["sp500_returns"], DATES[0], DATES[-1], STRATEGIES, initial_wealth=1000)
    values = result["decomposition"]["scalars"]
    assert values["final_TR"] == pytest.approx(1000, abs=1e-10)
    assert np.isnan(values["pct_price_of_gain"])
    assert values["pct_price_of_TR"] == pytest.approx(-1)


@pytest.mark.parametrize("gain", [-1e-12, 1e-12, -1e-6, 1e-6])
def test_gain_tolerance_preserves_signed_gains(gain):
    data = paths(100 + gain, 90, 100)
    shares = combined(data, verbose=False)["summary_df"]["% of total gain"]
    if abs(gain) < 1e-8:
        assert shares.isna().all()
    else:
        assert shares.iloc[0] == pytest.approx(-1000 / gain)


def test_near_zero_final_wealth_and_custom_tolerance():
    data = paths(1e-10, 0, 10)
    result = separate(*frames(data))
    assert result["percent_df"].iloc[-1].isna().all()
    assert np.isnan(result["scalars"]["pct_price_of_TR"])
    assert np.isfinite(combined(data, tol=1e-12, verbose=False)["summary_df"]["% of final TR"]).all()
