# Where did the increase in my wealth come from?

*Q02 · Wealth attribution and return decomposition*

*AI-generated methodology guide and worked examples, based on the author's original research question, three investment strategies and two decomposition functions. The examples use synthetic observations.*

I invest &#36;1,000 and end up with &#36;1,232. I received &#36;20 in dividends. If I compare my investment with the value of the original shares, however, I find a difference of &#36;22. Where did the additional &#36;2 come from?

Let us follow the number of shares first. We can then derive the decomposition by comparing the three wealth paths.

[Three strategies](#1-what-do-i-do-with-the-dividend) · [Purchasing power](#5-what-does-the-amount-buy) · [Dividend metrics](#6-how-much-income-does-one-share-generate) · [Python examples](#7-how-do-i-reproduce-the-calculation)

## 1. What do I do with the dividend?

I buy ten shares at &#36;100 each. At the end of February, each share is worth &#36;110 and pays a dividend of &#36;2. In March, the price increases to &#36;121. No further dividend is paid.

| Month-end | Price per share | Dividend per share | Price only (PO) | Accumulated (ACC) | Total return (TR) |
|---|---:|---:|---:|---:|---:|
| January, purchase | &#36;100 | &#36;0 | &#36;1,000 | &#36;1,000 | &#36;1,000 |
| February | &#36;110 | &#36;2 | &#36;1,100 | &#36;1,120 | &#36;1,120 |
| March | &#36;121 | &#36;0 | &#36;1,210 | &#36;1,230 | &#36;1,232 |

- **Price only** (`basic`). I follow the value of the original ten shares. Any income I take out is outside the reported wealth.
- **Accumulated** (`accumulated`). I keep the ten shares and set aside the &#36;20. The cash earns no interest.
- **Total return** (`total_return`). I use the &#36;20 to buy another $20/110$ of a share. That fraction is worth $(20/110)\times121=22$ dollars in March.

In February, the two income strategies have exactly the same wealth. The difference appears **after** the reinvestment, when the additional shares change in value.

Let $S_t$ denote the price, $d_t$ the payment per share, and $q_0=W_0/S_0$ the original number of shares. Assuming fractional shares and reinvestment at the closing price, we obtain

$$
\begin{aligned}
W_t^{PO}  &= q_0 S_t,\\
W_t^{ACC} &= q_0 S_t + q_0\sum_{j=1}^{t}d_j,\\
W_t^{TR}  &= W_{t-1}^{TR}\frac{S_t+d_t}{S_{t-1}}.
\end{aligned}
$$

The last equation allows the number of shares to increase. The next dividend is paid on all shares held at the beginning of that period. Use a price series that excludes reinvested distributions when adding payments separately. The worked example uses actual monthly payments. The [Q01 equity calculator](../src/performance/returns.py) divides an annual dividend input by 12 by default. Pass `dividend_freq="monthly"` for payments already expressed per month.

## 2. How do I separate the sources of wealth?

Start with the three amounts at the **same date**. Subtract one strategy from the next.

| Component | Calculation in March | Amount |
|---|---|---:|
| Opening capital | $W_0$ | &#36;1,000 |
| Price appreciation | $P_t=W_t^{PO}-W_0$ | &#36;210 |
| Dividends kept in cash | $D_t=W_t^{ACC}-W_t^{PO}$ | &#36;20 |
| Reinvestment effect | $R_t=W_t^{TR}-W_t^{ACC}$ | &#36;2 |

$$
W_t^{TR}=W_0+P_t+D_t+R_t=1{,}000+210+20+2=1{,}232.
$$

**How much did dividends contribute?** If I compare reinvestment with price only, the answer is &#36;22. If I ask how much cash the original ten shares paid me, the answer is &#36;20. The first amount already contains the second. Adding both would count the payment twice.

In the code, `div_gain_TR` is $D_t+R_t$. The original label `Interest-on-Interest` refers to $R_t$. For equities it includes changes in the value of the additional shares and any further income they generate.

### Can reinvestment reduce my wealth?

Suppose I buy one share for &#36;100. It pays &#36;10 when its price is still &#36;100. I can keep the &#36;10 or purchase 0.1 additional share. The price then falls to &#36;80.

| Strategy | Final calculation | Wealth |
|---|---|---:|
| PO | One share at &#36;80 | &#36;80 |
| ACC | One share plus &#36;10 | &#36;90 |
| TR | 1.1 shares at &#36;80 | &#36;88 |

The reinvested dividend is now worth &#36;8. Relative to holding cash, I lost &#36;2. Relative to holding only the original share, I still have &#36;8 more.

$$
88=100-20+10-2.
$$

Both comparisons are useful. They answer different questions.

## 3. What percentage am I calculating?

For the same loss example, the final wealth is &#36;88 and the change in wealth is &#36;88 − &#36;100 = −&#36;12.

| Component | Amount | Share of final wealth, divide by 88 | Share of net gain, divide by −12 |
|---|---:|---:|---:|
| Initial capital | &#36;100 | 113.64% | Excluded |
| Price change | −&#36;20 | −22.73% | 166.67% |
| Cash income | &#36;10 | 11.36% | −83.33% |
| Reinvestment effect | −&#36;2 | −2.27% | 16.67% |
| Total before rounding | | 100% | 100% |

Why is the dividend's share of the loss negative? The &#36;10 **offsets** part of the loss. A contribution larger than 100% is possible when other contributions act in the opposite direction.

The return on the initial investment is a third quantity. Here it is $-12/100=-12\%$. Dividing the three changes by opening capital gives contributions of −20, +10 and −2 percentage points to that return.

**What if I break even?** Ten shares bought for &#36;100 each end at &#36;99 and pay &#36;1 each at the last date. The price loss of &#36;10 and the dividend of &#36;10 cancel. I can describe both amounts, but I cannot divide them by a net gain of zero. The functions return `NaN` for those percentages. They apply the same rule to shares of final wealth if final wealth is zero. The default absolute tolerance is `1e-8` in the units of the wealth paths. It absorbs small rounding residuals and leaves the reported amounts unchanged.

## 4. Where does the investment start?

The first row of a table may be a purchase valuation or the result of a month already invested.

- In the equity example, January records the original &#36;1,000. February is the first earned month.
- If the first return I select is February's, I still invest at the January close. The first TR observation is already &#36;1,120. Using it as opening capital would absorb both the gain and the dividend.
- For a cash account, the first monthly rate already earns interest. On &#36;1,000 at 0.4% each month for three months, I receive &#36;4 each month if I set the interest aside.

$$
W_3^{PO}=1{,}000,\quad W_3^{ACC}=1{,}012,\quad
W_3^{TR}=1{,}000(1.004)^3=1{,}012.048064.
$$

The reinvestment effect is &#36;0.048064. Starting at &#36;1,004 would leave only &#36;8 of accumulated interest in the attribution. The components could still add up. This is why checking the opening capital matters as much as checking the sum.

For the rolling Treasury example, PO follows sale proceeds rolled into the next bond. ACC also retains coupons as cash. TR reinvests them. At a constant monthly yield of 0.4%, the purchase row earns nothing and the following two months produce &#36;8 in coupons on &#36;1,000. The general price calculation is in the [wealth and buy-and-hold guide](bhn_backtest/wealth_and_buy_and_hold.md).

## 5. What does the amount buy?

### A wealth balance at a given date

Let $I_t$ be the CPI at the valuation date and $I_b$ the CPI at the chosen base date. Express all three wealth paths in the same purchasing power before taking differences.

$$
W_t^{(b)}=W_t\frac{I_b}{I_t}.
$$

Return to the first example. CPI increases from 100 to 110. The &#36;1,232 in March buys what &#36;1,120 bought in January. How much of the &#36;120 real gain came from the price?

| Component | Nominal dollars | January purchasing power | March purchasing power |
|---|---:|---:|---:|
| Opening capital | 1,000 | 1,000 | 1,100 |
| Price change | 210 | 100 | 110 |
| Cash | 20 | 18.18 | 20 |
| Reinvestment | 2 | 1.82 | 2 |
| Final wealth | 1,232 | 1,120 | 1,232 |

In January dollars the original shares finish at &#36;1,210 / 1.10 = &#36;1,100. Deduct the original &#36;1,000 to obtain &#36;100 of real price appreciation. Simply dividing the nominal gain of &#36;210 by 1.10 would overlook the change in purchasing power of the original capital.

In March dollars, the opening amount is &#36;1,100. The real gain is &#36;132. Either base gives the same real return of 12%. The nominal return was 23.2%.

### A series of payments received on different dates

Suppose I receive &#36;10 on each of three dates. CPI is 100, 105 and 110. How much income did I receive in terms of the purchasing power available **when I received each payment**?

| Receipt | Nominal | First-date dollars | Last-date dollars |
|---|---:|---:|---:|
| First | 10 | 10.0000 | 11.0000 |
| Second | 10 | 9.5238 | 10.4762 |
| Third | 10 | 9.0909 | 10.0000 |
| Total | 30 | 28.6147 | 31.4762 |

The [dividend metrics module](../src/performance/dividend_metrics.py) answers this question in two steps.

1. `calculate_real_dividend_income` multiplies each payment by its own CPI ratio. For the second payment in first-date dollars, we get $10\times100/105=9.5238$. Use `first`, `latest` (default) or `average`. The average level is 105 here, so the second payment is worth exactly &#36;10 on that basis.
2. `calculate_cumulative_income` adds the payments through each date in nominal, first-date and last-date dollars. “Today” in `Cumulative_Real_Income_Today` means the last aligned payment date in the sample.

What if I had kept all three payments in a drawer? At the last date I would have &#36;30. In first-date dollars that balance is worth $30\times100/110=27.2727$. The earlier &#36;28.6147 measures the purchasing power of the receipts as they arrived. The difference arises while the cash is sitting in the drawer. Use the **balance** for the ACC wealth path.

Both calculations require positive CPI for each payment date. A missing CPI observation leaves the adjustment unknown. The functions reject incomplete coverage.

## 6. How much income does one share generate?

### Indicated, trailing and forward yields

Assume a current price of &#36;100. The last twelve monthly payments are &#36;0.50 each. I expect &#36;7 in total over the next year.

| Output of `calculate_yield_metrics` | Calculation | Yield |
|---|---|---:|
| Simple or indicated | Multiply the latest payment by 12 and divide by 100 | 6% |
| Trailing twelve months (TTM) | Sum the last 12 payments and divide by 100 | 6% |
| Forward | Divide the supplied annual expectation of 7 by 100 | 7% |

The first two coincide because the dividend is constant. If only the last payment doubles to &#36;1, the indicated yield becomes 12%. The trailing yield becomes $(11\times0.50+1)/100=6.5\%$. A single unusually large payment can therefore change the indicated yield considerably.

Use per-share payments with per-share prices. With ten shares, divide the &#36;60 annual income by the &#36;1,000 position value to get the same 6%. Supply `forward_dividends` as an annual amount per share. The function does not forecast dividends.

### How do I compare the yield with inflation?

`calculate_real_yield_metrics` expects yields in **percentage points** (`6` for 6%) and periodic inflation in **decimals** (`0.01` for 1% per month). For monthly observations, annual inflation is compounded over twelve months.

$$
1+\pi_{12}=\prod_{j=1}^{12}(1+\pi_j),\qquad
y_{\mathrm{real}}=\frac{1+y_{\mathrm{nominal}}}{1+\pi_{12}}-1.
$$

At 1% inflation per month, annual inflation is approximately 12.68%. For a 6% nominal yield, the calculation gives $100(1.06/1.01^{12}-1)=-5.9304\%$. This measures the yield relative to inflation under the chosen convention. A shareholder's total return also depends on the share price. Applying historical inflation to a forward yield assumes that inflation rate for the comparison.

### How stable are the payments?

`calculate_income_stability_metrics` compares each payment with the corresponding payment a year earlier. For $m$ observations per year, growth is $g_t=d_t/d_{t-m}-1$ when the earlier payment is nonzero.

Suppose a share paid &#36;1 every month in year one and &#36;2 every month in year two. There are 24 payments and **12 valid growth comparisons**.

| Measure | Result | How to read it |
|---|---:|---|
| Mean growth | 100% | Each comparable payment doubled |
| Growth volatility | 0% | Sample standard deviation of the twelve identical growth rates |
| Positive growth periods | 100% | 12 positive comparisons out of 12 |
| Payment consistency | 100% | 24 positive payments out of 24 observations |
| Recent growth trend | 100% | Mean valid growth within the last 12 observations by default |

Now replace the first year's payments with zeros. Payment consistency is 50%. Growth relative to zero is undefined, so there are no valid growth comparisons. A first dividend is an initiation of payments. It cannot be expressed as a finite percentage increase over zero.

**Frequency and coverage.** Use `M` or `ME` for monthly, `Q` or `QE` for quarterly, and `A`, `Y` or `YE` for annual observations. The annual factors are 12, 4 and 1. For rolling yields, inflation and growth, provide consecutive periods. The first eleven monthly TTM yields are unavailable without earlier history. Record a confirmed month with no payment as zero. Investigate missing observations before computing yields or growth. For payment-by-payment CPI calculations the dates themselves determine the adjustment.

## 7. How do I reproduce the calculation?

After [setting up uv](../README.md#running-the-examples), run the following from the repository root in the project environment. No historical files are needed.

```python
import pandas as pd
from src.performance.decompose_returns import (
    decompose_wealth_components, decompose_dividend_compounding,
)

dates = pd.date_range("2020-01-31", periods=3, freq="ME")
wealth = pd.DataFrame({
    "TR": [1000, 1120, 1232],
    "PO": [1000, 1100, 1210],
    "ACC": [1000, 1120, 1230],
}, index=dates)

# One table containing all three strategies
combined = decompose_dividend_compounding(wealth, initial_wealth=1000, verbose=False)
print(combined["summary_df"])

# Three tables, each with the same wealth column
tr, po, acc = [wealth[key].to_frame("Nominal Wealth ($)") for key in ("TR", "PO", "ACC")]
result = decompose_wealth_components(tr, po, acc, initial_wealth=1000)
print(result["components_df"])
print(result["checks"])
```

The first table reports the three changes of &#36;210, &#36;20 and &#36;2. The second shows the evolution of all four components, including the &#36;1,000 invested. The [two functions](../src/performance/decompose_returns.py) share the same calculation.

| Starting point | What to use | What to check |
|---|---|---|
| Three wealth tables | `decompose_wealth_components` | Pass TR, PO and ACC in that order. Use `column` to select the same monetary basis in each table. `percent_df` includes opening capital. `scalars` contains the terminal amounts and both percentage conventions. |
| One combined table | `decompose_dividend_compounding` | Inspect `cols`. For custom labels use `column_map={"tr": "A", "po": "B", "acc": "C"}` with your wealth column names. Use `prefer_real=True` for three real paths in the same base. `series` and `finals` retain the paths and terminal values. |
| Q01 monthly asset data | [`run_decomposition_from_backtests`](../src/performance/backtest.py) | Run the same amount and dates through `total_return`, `basic` and `accumulated`. Inspect `basis`, `base_date`, `raw_series` and `decomposition`. |

Supply finite **wealth levels** on the same unique chronological dates. A normalized index and a cumulative dividend ledger cannot substitute for the corresponding investment balances. If you supply your own columns, verify the units and CPI base yourself.

If you omit `initial_wealth`, both functions assume the first common level is the opening valuation. Equal first observations alone cannot establish this. Supply capital explicitly for earned periods, in the same units as the paths. The optional `normalize_start=True` rescales PO and ACC to the first TR valuation. Use it only for rebasing actual opening valuations, without explicit capital.

### From monthly prices to real attribution

```python
from src.performance.returns import compute_total_return
from src.performance.backtest import run_decomposition_from_backtests

observations = pd.DataFrame({
    "Price": [100, 110, 121], "Dividend": [0, 2, 0], "CPI": [100, 105, 110],
}, index=dates)
strategies = {s: s for s in ("basic", "accumulated", "total_return")}
parts = [
    compute_total_return(observations, "Price", "CPI", "Dividend",
                         dividend_freq="monthly", strategy=s, initial_investment=1000)
    for s in strategies
]
data = pd.concat(parts, axis=1)
data = data.loc[:, ~data.columns.duplicated()].copy()
data.attrs["valuation_date"] = dates[0]
out = run_decomposition_from_backtests(
    data, dates[0], dates[-1], strategies, initial_wealth=1000,
    asset_type="equity", real_returns=True, real_base="start",
)
print(out["decomposition"]["components_df"].iloc[-1].round(2))
```

This short example can produce precision warnings for skewness and kurtosis because the two price returns are nearly identical. Use it to check the wealth amounts only.

The four amounts are 1,000.00, 100.00, 18.18 and 1.82 in January dollars. Use `real_returns=False` for nominal attribution or `real_returns=True, real_base="end"` for March dollars. When selecting a later start, retain the previous month-end CPI so that the opening purchasing power is observable.

## 8. Reading the figures

In the [technical notebook](../notebooks/performance/WealthJourney_2025_technical.ipynb), follow cells 16–23 for the paths, 24–29 for comparisons and 31–34 for the decomposition, counting Markdown cells. In the [interactive notebook](../notebooks/performance/Wealth_Journey_2025_Interactive.ipynb), cells 7 and 10–11 connect the asset inputs to the [decomposition widget](../interactive/wealth_decomposition/decomp_plot_engine.py).

- **Absolute view.** The [area chart](../src/shared/wealth_decomp_plots.py) draws the changes excluding opening capital. Their signed sum is the gain. Add the initial amount to compare with an overlaid total wealth line.
- **Percentage view.** The denominator is wealth on each date. The initial component is included. Negative shares can occur. Use the underlying table to read their signs and verify the sum.
- **Final bar chart.** Read the last date only. Use a linear scale to show losses and zeros. A log scale requires strictly positive amounts.

The widget compares one asset at a time in nominal terms. Use the backtest function above to select a real basis. For asset-by-asset contributions to a portfolio, see [Q03](bhn_backtest/wealth_and_buy_and_hold.md).

## 9. What can I conclude?

The comparison holds the asset, investment date, horizon and initial amount fixed. It isolates the effect of changing what happens to income under the stated assumptions. There are no taxes, transaction costs or reinvestment delays. The terminal checks assume nonnegative accumulated payments and a nonnegative total income contribution relative to PO. The reinvestment effect relative to ACC can be negative.

Reconciliation confirms that the components add up. It cannot establish that the correct opening capital, dividend units or purchasing-power base were supplied. Check these independently. Inflation is handled through the unit of measurement. A separate inflation contribution remains a research question.

The [offline evidence](research/research_index.md#q02-offline-verification) covers synthetic examples and selected notebook cells. The archived figures have not been independently reproduced. These examples establish no historical ranking of the three strategies.
