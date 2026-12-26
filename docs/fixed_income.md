# How much would I pay for a bond? What would I earn?

*AI-generated methodology guide based on the original Q05 calculations and educational examples.*

Suppose I buy a bond on July 6. The last coupon was paid on May 15 and I will receive the full coupon on November 15. Who earned the interest between May 15 and July 6?

## 1. From the coupon to the price

In the [notebook](../notebooks/fixed_income/bond_math_tester.ipynb), the bond was issued on May 15, 2000 and matures on May 15, 2005. The face value is $1,000,000 and the annual coupon rate is 6.75%. Interest is paid twice a year.

- Each coupon amounts to $1,000,000 × 6.75% / 2 = **$33,750**.
- On July 6, 52 days have elapsed out of 184. The seller earned $33,750 × 52 / 184 = **$9,538.04**.
- The buyer receives ten coupons. The last payment includes the principal and amounts to **$1,033,750**.

The [bond inputs](../src/fixed_income/structs.py) describe a regular schedule. Issue and maturity must fall on the schedule. Month-end schedules follow the calendar, including February in leap years. A coupon on the settlement date is excluded and accrued interest resets to zero.

The [dated calculations](../src/fixed_income/math.py) default to actual days divided by 365.25. For accrual we divide the elapsed year fraction by the full coupon period's year fraction. The denominator 365.25 cancels. Pass the convention explicitly to change it. The day_count field on BondInput does not override the functions' defaults. The simplified 30/360 calculation caps both days at 30. January 30 to February 15 counts as 15 days.

## 2. Which price am I calculating?

I use the [Treasury workbook](../data/raw/core_assets/us_treasury_yields_daily.xlsx) as a source of illustrative numbers. In this exercise the quotes through one year are treated as annualized spot rates. This is an educational convention, not a reconstruction of the Treasury's curve.

1. Supply percentage quotes, e.g. 5 for 5%. The first coupon tenor is required. Interpolate the intermediate par yields linearly on the coupon grid. The last tenor must fall on that grid.
2. For longer maturities, discount the previous coupons and solve for the remaining discount factor. At par 100 and coupon C, the last factor is (100 − present value of earlier coupons) / (100 + C).
3. Convert the factors to decimal spot rates. The example uses semiannual compounding. The annual and quarterly settings use their respective coupon frequencies. Continuous discounting uses an annual coupon grid.
4. Interpolate spot rates at the cash flow dates. Use the first rate for a shorter stub. Cash flows beyond the curve are rejected. Discount each payment once. For a semiannual rate s and time t in years, the factor is (1 + s/2) raised to −2t.

The present value of those payments is the **dirty price**. Deduct accrued interest to obtain the clean price.

| Curve used for July 6 settlement | Dirty value |
|---|---:|
| May 15, 2000, original illustration | $1,010,072.93 |
| July 6, 2000, same-day comparison | $1,033,573.16 |

Using the May curve, the clean value is **$1,000,534.88**. The two valuations use the same payment dates and amounts. Only the curve changed. The difference is not an investment return.

## 3. What did I actually pay and earn?

For the return example, I start with a separate purchase quote of 102.640625 per 100 of face value. I paid $1,026,406.25 plus $9,538.04, or **$1,035,944.29**. Solving for the single nominal annual yield that discounts the dated payments to this amount gives **6.1130%**, compounded semiannually. Q05 uses calendar year fractions for this calculation. BondPricer's coupon-period timing can give a different answer between payment dates.

If I hold to maturity without reinvesting, I receive $1,000,000 + 10 × $33,750 = $1,337,500. Reinvesting at the example's assumed 6.111% adds **$50,396.30**. The reinvestment rate is an input. It need not equal the YTM.

If I sell on July 6, 2002 at 105, I have received four coupons. The buyer also pays me accrued interest. In this example the purchase and sale accruals cancel.

| Source of profit | Amount |
|---|---:|
| Change in clean value | $23,593.75 |
| Coupons plus sale accrual less purchase accrual | $135,000.00 |
| Interest earned on coupons | $7,508.24 |
| **Total profit** | **$166,101.99** |

At maturity, coupons compound for whole coupon periods. For an earlier sale, each received coupon compounds for the remaining year fraction times the frequency, including fractional periods. A sale on a coupon date includes that coupon. At maturity the bond is redeemed once and the sale quote is ignored.

Divide profit by the dirty purchase cost for the holding period return. Annualize by raising the ratio of total proceeds to cost to the power 1/T, then subtract one. This gives an effective annual return. The holding functions report percentages. The separate monthly total return function returns decimals and assumes consecutive months starting at zero, with semiannual coupons in months 6, 12, etc.

## 4. If yields rise, how much will the price fall?

Take a different bond. It has five years to maturity, a face value of 100, a 6% coupon and a 6% yield. Every six months I receive 3. The last payment is 103. Today the bond is worth 100.

**Macaulay duration.** When do I receive my money on average? Discount each payment at 3% per period and divide it by the price to obtain its weight. Multiply each payment number by its weight and add the results. I obtain **8.7861 half-years**, or **4.3931 years**. The coupons explain why the average is below five years.

**Modified duration.** Divide 8.7861 by 1.03. The function returns **8.5302 periods**. For a change in the annual nominal yield, divide by two again to obtain **4.2651 years**. Using 8.5302 directly with an annual yield change would double the first-order effect.

**Effective duration and convexity.** Reprice at 5.99% and 6.01%. Call these prices P− and P+, the original price P and the one-sided yield change h = 0.0001.

- Effective duration = (P− − P+) / (2Ph).
- Effective convexity = (P− + P+ − 2P) / (Ph²).

The first calculation measures the slope with its sign reversed. The second measures the curvature. For this bond the results are approximately 4.2651 years and 21.7665 years². Pay attention to the argument order in the two functions.

What if the yield rises by **10 basis points** to 6.10%? Here the change in yield is 0.001.

- Duration alone gives a relative change of −4.2651 × 0.001.
- Convexity adds ½ × 21.7665 × 0.001².
- The resulting change is approximately −0.0042542, or **−0.42542%**. The estimated price is **99.57458**. Directly discounting the ten payments at 3.05% per period gives **99.57458** to five decimals.

The approximation function returns a decimal. Use the same yield units throughout. Agreement at this precision for a small shift does not guarantee the same accuracy for larger shifts.

**Duration matching.** Can I match a five-year zero-coupon liability using two- and ten-year zero-coupon bonds? Invest (10 − 5) / (10 − 2) = 62.5% of market value in the shorter bond and 37.5% in the longer one. Their weighted Macaulay duration is five years. Matching duration alone leaves convexity and changes in the shape of the curve unaddressed.

## 5. What else does the notebook illustrate?

The CIR example converts the starting and long-run effective annual rates to instantaneous rates. It uses reflected Euler steps, taking the absolute value after each step, and displays effective annual rates and zero-coupon prices. The parameters are illustrative. The final bond versus ETF plot assumes a declining zero-coupon duration and a constant ETF duration. It is a sketch of exposures, not a historical ETF backtest.

## Repeating the checks

From the repository root with dependencies cached, run

```bash
uv sync --locked --offline --python 3.13
uv run --locked --offline pytest -q tests/test_q05_fixed_income.py
```

Open the notebook with the project's Python kernel and run all cells in order. The [AI-generated regression suite](../tests/test_q05_fixed_income.py) uses synthetic examples and the local workbook. All 31 tests passed. All 23 code cells executed offline and reproduced the saved text outputs. The checks cover the stated conventions. They do not establish market calibration or data redistribution rights.
