# What happens to the income from my investment?

*Q01 and Q03 · Phase 2 · AI-assisted implementation notes and worked examples*

Suppose I invest $1,000 in a share worth $100. I buy ten shares. A month later, the price is $110 and I receive a dividend of $2 per share. My investment is worth $1,100 and I have $20 in cash. What do I do with the $20?

## Q01 · Following one investment

Let us assume that the price increases to $121 the following month and no further dividend is paid.

| Strategy | At purchase | First month | Second month |
|---|---:|---:|---:|
| `basic` · Follow the value of the shares alone | $1,000 | $1,100 | $1,210 |
| `accumulated` · Keep the dividends in cash | $1,000 | $1,120 | $1,230 |
| `total_return` · Reinvest the dividends | $1,000 | $1,120 | $1,232 |

Why the extra $2? At $110, I can buy another 20/110 of a share. At $121, that fraction is worth $22. In the second strategy, the $20 simply stays in cash. In the first, the dividend is left outside the reported wealth.

The [return calculations](../../src/performance/returns.py) use the following conventions.

- **Equities.** Supply the actual price and the dividend per share. The default annual dividend is divided by 12. Use `dividend_freq="monthly"` for monthly amounts. A price index starting at 1 describes growth. It cannot tell us how many shares $1,000 will buy.
- **Rolling Treasury bond.** Start at par. After one month, value the remaining 119 monthly payments of the ten-year bond at the new monthly yield, including principal at maturity. The previous monthly yield determines the coupon on opening principal. At 0.4% per month, $10,000 earns $40. For accumulated income, roll the sale proceeds and set the coupon aside. For total return, reinvest both.
- **Cash.** Each quoted monthly decimal rate represents an earned period, including the first. Principal stays constant under `basic`. Interest is set aside under `accumulated` and compounded under `total_return`.

For equities and bonds, the first quote is a valuation. The generated tables mark it with `attrs["valuation_date"]`. A return dated at month-end is earned over the period ending on that date. Selecting that month includes its return. A 20-year rolling window requires 240 consecutive earned months. Compare [different starting years and fixed horizons](../../src/performance/backtest.py) separately.

### How much can I buy with the final amount?

Real wealth at date t is nominal wealth multiplied by CPI at the chosen base date and divided by CPI at t. If CPI rises from 100 to 110, the $1,232 buys what $1,120 bought initially.

The preparation tables express real amounts in the last observation's dollars. Both engines default to `real_base="start"`. For a sliced monthly investment, the preceding month-end CPI is used when available. Choose `"end"` or a date in the CPI series to change the reference. For portfolios, supply CPI at the opening valuation too. If missing, the monthly engine uses the first available period CPI. The flexible engine permits this by default. Check `Opening CPI Imputed` in the metadata. This approximation assumes no inflation over that first interval.

## Q03 · What if I buy two assets?

I invest $500 in A and $500 in B. A gains 20% and B loses 10%. I now hold $600 and $450. A represents 600/1,050 of the portfolio, or 57.14%. What happens next if A loses 10% and B gains 20%?

Run this example from the repository root after [setting up uv](../../README.md#running-the-examples).

```python
import pandas as pd
from src.strategy.buy_and_hold.buy_and_hold import run_static_backtest
from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1

dates = pd.date_range("2020-01-31", periods=3, freq="ME")
returns = pd.DataFrame({"A": [.20, -.10, 0], "B": [-.10, .20, 0]}, index=dates)
weights = pd.Series({"A": .5, "B": .5})

for engine in (run_static_backtest, run_static_backtest_v1):
    result = engine(returns, weights=weights, initial_wealth=1000,
                    strategy="basic", track_weights=True, return_summary=True)
    print(result["Wealth Path"].round(2).tolist())
    print(result["Weights"].round(4))
```

Both paths are **$1,000 → $1,050 → $1,080 → $1,080**. The second month's gain is $90 less $60, or $30 on $1,050. Reapplying the original 50/50 weights each month would imply rebalancing.

### Which engine am I using?

| | [Monthly engine](../../src/strategy/buy_and_hold/buy_and_hold.py) | [Frequency-flexible engine](../../src/strategy/buy_and_hold/static_buy_and_hold.py) |
|---|---|---|
| Entry point | `run_static_backtest` | `run_static_backtest_v1` |
| Inputs | Monthly asset table or month-end portfolio returns with weights | Same monthly asset tables. Portfolio dates can also be daily or weekly. A single return series can form a one-asset portfolio. |
| Income for an accumulated portfolio | Period payments in portfolio currency with matching dates and columns | Specify `unit="per portfolio"` for currency amounts. The default `"per share"` requires positive `acquisition_prices` by asset at entry. |
| Timing | One payment row per period, including the first | Events are summed up to each observed close. With `cashflows_cumulative=True`, the earliest balance is the opening level. Differences are calculated before slicing. |
| Annualization | 12 periods per year by default | Inferred unless supplied. Specify 252 for business days, 52 for weeks or 12 for months when the sample is ambiguous. |

Use decimal simple returns and initial weights summing to one. Check that every asset has a finite return throughout the selected window. A missing return is different from an observed zero. Feed price or principal returns to `accumulated`. Adding payments to total returns would count income twice. The flexible engine retains the original spelling `isreturn_toal=True` to identify total-return inputs.

For each holding, the change in its value including retained cash, divided by the preceding portfolio value, gives its contribution. Contributions sum to the portfolio return. The portfolio path includes opening capital. Its initial zero return is a display convention and is excluded from [performance statistics](../../src/performance/statistics.py).

### Reading the results

- `Wealth Path` and `Real Wealth Path` are amounts. `Annualized Return`, `Annualized Vol` and `Max Drawdown` are decimals. The interactive display converts these to percentages. Drawdown includes the opening investment as a possible peak.
- `var_alpha=0.05` selects the fifth percentile. Historical VaR reports the negative of that return. CVaR reports the negative mean of observations at or below it.
- The scalar risk-free rate is annual. A risk-free series contains periodic returns. Check alignment, CPI imputation and fallback metadata before interpreting Sharpe ratios or real wealth. The flexible engine can use the scalar rate or omit real results if alignment fails. A constant excess return has no defined Sharpe ratio.

Follow the [technical example](../../notebooks/performance/WealthJourney_2025_technical.ipynb), [single-asset explorer](../../notebooks/performance/Wealth_Journey_2025_Interactive.ipynb) and [portfolio explorer](../../notebooks/performance/Wealth_Journey_2025_multi_interactive.ipynb). The first two rebuild returns in memory from local monthly inputs. Saved outputs are historical. See the [offline checks and limitations](../research/research_index.md#q01-and-q03-offline-verification) before interpreting them.
