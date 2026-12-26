"""
Module: math.py

Core fixed income math utilities for pricing, cash flows, and rate models.

Currently supported:
- Discounting and compounding conventions
- Present value and discount factor calculations
- Yield curve bootstrapping and spot/discount conversions
- Bond cash flow and price generation
- Duration, convexity, and scenario tools
- Holding period and total return calculations

Parameters allow:
- Flexible compounding conventions (annual, semiannual, quarterly, continuous)
- Day count conventions for year fraction calculations
- Support for both clean and dirty price analytics

---------------------------
Future Roadmap (Phase 2+):
---------------------------
- 🧩 Add support for callable/putable bonds and amortizing structures
- 🪄 Extend to multi-currency and inflation-linked bonds
- 📦 Integrate with scenario generators for stress testing
- 🧪 Add unit tests for all pricing and risk functions

Usage:
Import and call the relevant bond math or rate model functions for fixed income analytics.

Author: Fatima-Ezzahra Jabiri
Date: 2025-06-04
"""

import numpy as np
import pandas as pd
import math
from .structs import BondInput
import matplotlib.pyplot as plt
from scipy.optimize import newton
from datetime import datetime



# --- Discounting & Compounding & Conventions ---

def discount(t, r):
    """
    Compute the price of a pure discount bond that pays a dollar at time period t
    and r is the per-period interest rate
    returns a |t| x |r| Series or DataFrame
    r can be a float, Series or DataFrame
    returns a DataFrame indexed by t
    """
    discounts = pd.DataFrame([(r+1)**-i for i in t])
    discounts.index = t
    return discounts

def pv(flows, r):
    """
    Compute the present value of a sequence of cash flows given by the time (as an index) and amounts
    r can be a scalar, or a Series or DataFrame with the number of rows matching the num of rows in flows
    """
    dates = flows.index
    discounts = discount(dates, r)
    return discounts.multiply(flows, axis='rows').sum()

def inst_to_ann(r):
    """
    Convert an instantaneous interest rate to an annual interest rate
    """
    return np.expm1(r)

def ann_to_inst(r):
    """
    Convert an instantaneous interest rate to an annual interest rate
    """
    return np.log1p(r)

def ann_to_disc(r, n=1):
    """
    Converts annualized rate to discount factor over n periods.
    """
    return 1 / (1 + r)**n

def tenor_to_years(tenor_str):
    """
    Converts tenor strings like 'US3M', 'US2Y' to number of years.
    """
    if 'M' in tenor_str:
        return int(tenor_str.strip('USM')) / 12
    elif 'Y' in tenor_str:
        return int(tenor_str.strip('USY'))
    else:
        raise ValueError(f"Unknown tenor format: {tenor_str}")


def get_year_fraction(start: datetime, end: datetime, convention: str = "actual/365.25") -> float:
    """
    Computes the year fraction between two dates using specified day count convention.
    Supported conventions:
    - "actual/365": Actual days divided by 365
    - "actual/365.25": Actual days divided by 365.25 (accounts for leap years)
    - "actual/360": Actual days divided by 360
    - "30/360": Simplified capped-day 30/360 day count convention
    """
    days = (end - start).days

    if convention == "actual/365":
        return days / 365
    elif convention == "actual/365.25":
        return days / 365.25
    elif convention == "actual/360":
        return days / 360
    elif convention == "30/360":
        # Simplified capped-day 30/360 day count convention
        d1, d2 = start.day, end.day
        m1, m2 = start.month, end.month
        y1, y2 = start.year, end.year

        d1 = min(d1, 30)
        d2 = min(d2, 30)

        days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return days_360 / 360
    else:
        raise ValueError(f"Unsupported day count convention: {convention}")
 
    
def spot_to_discount_factor(r, T, compounding="semiannual"):
    """
    Converts annualized spot rate to discount factor for a given maturity T (in years).
    """
    if compounding == "annual":
        return 1 / (1 + r)**T
    elif compounding == "semiannual":
        return 1 / (1 + r / 2)**(2 * T)
    elif compounding == "quarterly":
        return 1 / (1 + r / 4)**(4 * T)
    elif compounding == "continuous":
        return np.exp(-r * T)
    else:
        raise ValueError(f"Unsupported compounding: {compounding}")

def discount_factor_to_spot(D, T, compounding="semiannual"):
    """
    Converts discount factor to annualized spot rate using specified compounding.
    """
    if compounding == "annual":
        return (1 / D)**(1 / T) - 1
    elif compounding == "semiannual":
        return 2 * ((1 / D)**(1 / (2 * T)) - 1)
    elif compounding == "quarterly":
        return 4 * ((1 / D)**(1 / (4 * T)) - 1)
    elif compounding == "continuous":
        return -np.log(D) / T
    else:
        raise ValueError(f"Unsupported compounding: {compounding}")

# --- Yield Curve & Models ---

def cir(n_years = 10, n_scenarios=1, a=0.05, b=0.03, sigma=0.05, steps_per_year=12, r_0=None):
    """
    Generate random interest rate evolution over time using the CIR model
    b and r_0 are assumed to be the annualized rates, not the short rate
    and the returned values are the annualized rates as well
    """
    if r_0 is None:
        r_0 = b
    if (not np.isfinite([a, b, sigma, r_0, n_years, steps_per_year]).all()
            or min(b, r_0, a) < 0 or min(sigma, n_years, steps_per_year, n_scenarios) <= 0
            or not float(n_years * steps_per_year).is_integer()):
        raise ValueError("Use nonnegative CIR rates and speed, positive volatility and a whole number of steps")
    b = ann_to_inst(b)
    r_0 = ann_to_inst(r_0)
    dt = 1/steps_per_year
    num_steps = int(n_years*steps_per_year) + 1 # because n_years might be a float
    
    shock = np.random.normal(0, scale=np.sqrt(dt), size=(num_steps, n_scenarios))
    rates = np.empty_like(shock)
    rates[0] = r_0

    ## For Price Generation
    h = math.sqrt(a**2 + 2*sigma**2)
    prices = np.empty_like(shock)
    ####

    def price(ttm, r):
        _A = ((2*h*math.exp((h+a)*ttm/2))/(2*h+(h+a)*(math.exp(h*ttm)-1)))**(2*a*b/sigma**2)
        _B = (2*(math.exp(h*ttm)-1))/(2*h + (h+a)*(math.exp(h*ttm)-1))
        _P = _A*np.exp(-_B*r)
        return _P
    prices[0] = price(n_years, r_0)
    ####
    
    for step in range(1, num_steps):
        r_t = rates[step-1]
        d_r_t = a*(b-r_t)*dt + sigma*np.sqrt(r_t)*shock[step]
        rates[step] = abs(r_t + d_r_t)
        # generate prices at time t as well ...
        prices[step] = price(n_years-step*dt, rates[step])

    rates = pd.DataFrame(data=inst_to_ann(rates), index=range(num_steps))
    ### for prices
    prices = pd.DataFrame(data=prices, index=range(num_steps))
    ###
    return rates, prices


def bootstrap_spot_curve(par_yields, compounding="semiannual"):
    """
    Bootstraps a spot rate curve from given par yields.
    Parameters:
        par_yields (dict): {tenor: par yield} where tenor is like 'US2Y', 'US3M'
        compounding (str): Compounding convention ('annual', 'semiannual', 'quarterly', 'continuous')
    Returns:
        pd.Series: Spot rates indexed by maturity in years
    """
    freq_map = {"annual": 1, "semiannual": 2, "quarterly": 4, "continuous": 1}
    if compounding not in freq_map or not len(par_yields):
        raise ValueError("Expected a supported compounding convention and nonempty yields")
    freq = freq_map[compounding]

    # Convert par yields from % to decimal and parse tenors to year floats
    raw_yields = {tenor_to_years(k): v / 100 for k, v in par_yields.items()}
    raw_series = pd.Series(raw_yields).sort_index()
    if (len(raw_series) != len(par_yields) or raw_series.index.min() <= 0
            or not np.isfinite(raw_series).all() or (raw_series <= -freq).any()):
        raise ValueError("Expected unique positive maturities and finite, admissible yields")

    # Build full maturity timeline based on max tenor
    max_T = max(raw_series.index)
    step = 1 / freq
    if step not in raw_series.index or not (max_T * freq).is_integer():
        raise ValueError("Supply the first coupon tenor and end on a coupon date")
    full_index = np.arange(step, max_T + step, step)
    full_yields = raw_series.reindex(raw_series.index.union(full_index)).interpolate(
        method="index").loc[full_index]

    spot_rates = {}

    for T in full_index:
        y = full_yields.loc[T]
        if T <= 1.0:
            # For zero-coupon T-Bills, spot rate = par yield (already annualized)
            # Need to tackle the case 9m T-Bill in case of quarterly compounding
            spot_rates[T] = y
        else:
            N = int(T * freq) 
            C = y * 100 / freq # Here,  100 is used as Par value?
            coupon_sum = 0
            for i in range(1, N):
                t = i / freq
                r_i = spot_rates[t]
                df_i = spot_to_discount_factor(r_i, t, compounding)
                coupon_sum += C * df_i
            D_T = (100 - coupon_sum) / (100 + C) # What is D_T?
            if not np.isfinite(D_T) or D_T <= 0:
                raise ValueError("Nonpositive or invalid implied discount factor")
            r_T = discount_factor_to_spot(D_T, T, compounding)
            spot_rates[T] = r_T

    return pd.Series(spot_rates).sort_index()



# --- Bond Tools ---

# For a generic bond: 
def _coupon_schedule(bond):
    """Regular coupons, including the issue date as the first accrual boundary."""
    m = bond.coupon_freq
    if (not isinstance(m, (int, np.integer)) or m <= 0 or 12 % m
            or len(bond.coupon_days) != m
            or not bond.issue_date <= bond.settlement_date < bond.maturity_date
            or not np.isfinite([bond.notional, bond.coupon_rate]).all()
            or bond.notional <= 0 or bond.coupon_rate < 0):
        raise ValueError("Invalid regular bond terms or settlement")
    dates = sorted(pd.Timestamp(f"2000-{day}") for day in bond.coupon_days)
    months = [date.month for date in dates]
    if any(b - a != 12 // m for a, b in zip(months, months[1:])):
        raise ValueError("Coupon months must be regularly spaced")
    month_end = all(d.is_month_end or (d.month, d.day) == (2, 28) for d in dates)
    if not month_end and len({d.day for d in dates}) != 1:
        raise ValueError("Expected a common coupon day or month ends")
    schedule = []
    for year in range(bond.issue_date.year, bond.maturity_date.year + 1):
        for date in dates:
            payment = pd.Timestamp(year=year, month=date.month, day=1)
            payment = payment.replace(day=payment.days_in_month if month_end else date.day)
            if bond.issue_date <= payment <= bond.maturity_date:
                schedule.append(payment)
    if not schedule or schedule[0] != bond.issue_date or schedule[-1] != bond.maturity_date:
        raise ValueError("Issue and maturity must align with the regular coupon schedule")
    return pd.DatetimeIndex(schedule)


def generate_coupon_dates(bond: BondInput):
    """Return only coupons owned after settlement."""
    dates = _coupon_schedule(bond)
    return dates[dates > bond.settlement_date]


def generate_cash_flows(bond: BondInput):
    coupon_dates = generate_coupon_dates(bond)
    flows = pd.Series(bond.notional * bond.coupon_rate / bond.coupon_freq, index=coupon_dates)
    flows.iloc[-1] += bond.notional  # Add principal to final payment
    return flows

# Poor's man bond pricing
def bond_cash_flows(maturity, principal=100, coupon_rate=0.03, coupons_per_year=12):
    """
    Returns the series of cash flows generated by a bond,
    indexed by the payment/coupon number
    """
    n_coupons = round(maturity*coupons_per_year)
    coupon_amt = principal*coupon_rate/coupons_per_year
    coupons = np.repeat(coupon_amt, n_coupons)
    coupon_times = np.arange(1, n_coupons+1)
    cash_flows = pd.Series(data=coupon_amt, index=coupon_times)
    cash_flows.iloc[-1] += principal
    return cash_flows
    
def bond_price(maturity, principal=100, coupon_rate=0.03, coupons_per_year=12, discount_rate=0.03):
    """
    Computes the price of a bond that pays regular coupons until maturity
    at which time the principal and the final coupon is returned
    This is not designed to be efficient, rather,
    it is to illustrate the underlying principle behind bond pricing!
    If discount_rate is a DataFrame, then this is assumed to be the rate on each coupon date
    and the bond value is computed over time.
    i.e. The index of the discount_rate DataFrame is assumed to be the coupon number
    """
    if isinstance(discount_rate, pd.DataFrame):
        pricing_dates = discount_rate.index
        prices = pd.DataFrame(index=pricing_dates, columns=discount_rate.columns)
        for t in pricing_dates:
            prices.loc[t] = bond_price(maturity-t/coupons_per_year, principal, coupon_rate, coupons_per_year,
                                      discount_rate.loc[t])
        return prices
    else: # base case ... single time period
        if maturity <= 0: return principal+principal*coupon_rate/coupons_per_year
        cash_flows = bond_cash_flows(maturity, principal, coupon_rate, coupons_per_year)
        return pv(cash_flows, discount_rate/coupons_per_year)


#bond_price_from_curve()
def price_bond_from_spot_curve(cash_flows, valuation_date, spot_curve, compounding="semiannual", convention="actual/365.25"):
    """
    Computes dirty present value using interpolated spot rates from a given curve.

    Parameters:
        cash_flows (pd.Series): index = cash flow dates (datetime), values = cash amounts
        valuation_date (datetime): pricing date (settlement date)
        spot_curve (pd.Series): index = maturities in years, values = annualized spot rates
        compounding (str): compounding convention ('annual', 'semiannual', etc.)

    Returns:
        float: present value of bond
    """
    if (spot_curve.empty or not spot_curve.index.is_monotonic_increasing
            or not spot_curve.index.is_unique or not np.isfinite(spot_curve.index).all()
            or spot_curve.index.min() <= 0 or not np.isfinite(spot_curve).all()
            or not np.isfinite(cash_flows).all()):
        raise ValueError("Expected finite flows and a strictly increasing positive tenor grid")
    pv = 0.0
    for date, amount in cash_flows.items():
        #T = (date - valuation_date).days / 365.25 # Adjust for leap years
        T = get_year_fraction(valuation_date, date, convention)
        if T <= 0:
            continue  # skip already-passed flows

        # Hold the first rate flat for short stubs only.
        if T > spot_curve.index[-1] and not math.isclose(T, spot_curve.index[-1]):
            raise ValueError("Cash flow beyond the end of the spot curve")
        r = np.interp(T, spot_curve.index, spot_curve.values)

        # Compute discount factor
        if r <= -{"annual": 1, "semiannual": 2, "quarterly": 4}.get(compounding, np.inf):
            raise ValueError("Invalid periodic spot rate")
        df = spot_to_discount_factor(r, T, compounding)

        # Discount cash flow
        pv += amount * df

    return pv


def compute_accrued_interest(bond: BondInput, convention="actual/365.25") -> float:
    """
    Computes accrued interest as of the settlement date using specified day count convention.
    """
    return _accrued_at(bond, bond.settlement_date, convention)


def _accrued_at(bond, date, convention):
    dates = _coupon_schedule(bond)
    i = dates.searchsorted(date, side="right")
    if date == dates[i - 1]:
        return 0.0
    elapsed = get_year_fraction(dates[i - 1], date, convention)
    period = get_year_fraction(dates[i - 1], dates[i], convention)
    return bond.coupon_rate * bond.notional / bond.coupon_freq * elapsed / period


def compute_ytm(price_dirty, cash_flows, valuation_date, freq=2, guess=0.05, convention="actual/365.25"):
    """
    Computes the YTM (annualized) using the provided day count convention.
    """
    def year_frac(start, end):
        return get_year_fraction(start, end, convention)

    if (not np.isfinite(price_dirty) or price_dirty <= 0 or freq <= 0
            or not (cash_flows.index > valuation_date).any() or not np.isfinite(cash_flows).all()):
        raise ValueError("Invalid dirty price, frequency or future cash flows")

    def npv(y):
        return sum([
            cf / (1 + y / freq)**(year_frac(valuation_date, dt) * freq)
            for dt, cf in cash_flows.items()
            if dt > valuation_date
        ]) - price_dirty

    y = newton(npv, guess)
    if not np.isfinite(y) or y <= -freq or abs(npv(y)) > 1e-8 * price_dirty:
        raise ValueError("YTM does not reproduce the dirty price")
    return y




# --- Optional (real-world modeling) ---
#build_cash_flow_schedule()   # TBD


# --- Risk & Scenario Tools (TBD) ---

#price_change_due_to_rate_shift()

# Implementing functions for effective duration and convexity under constant yield assumption

def effective_duration(price_minus, price_plus, price_0, delta_y=0.01):
    """
    Computes effective duration using finite difference.
    """
    return (price_minus - price_plus) / (2 * price_0 * delta_y)

def effective_convexity(price_minus, price_0, price_plus, delta_y=0.01):
    """
    Computes effective convexity using finite difference.
    """
    return (price_minus + price_plus - 2 * price_0) / (price_0 * delta_y**2)


def macaulay_duration(flows, discount_rate):
    """
    Computes the Macaulay Duration of a sequence of cash flows, given a per-period discount rate (e.g., 3% is 6% for semiannual).
    """
    discounted_flows = pd.DataFrame(flows).mul(discount(flows.index, discount_rate).iloc[:, 0], axis=0)
    weights = discounted_flows/discounted_flows.sum()
    return np.average(flows.index, weights=weights.iloc[:,0])


def modified_duration(macaulay_duration, discount_rate, coupons_per_year):
    """
    Computes modified duration in periods. Divide by coupons_per_year for annual yield changes.
    
    Parameters:
    - macaulay_duration: duration in periods
    - discount_rate: annual yield (e.g., 0.07 for 7%)
    - coupons_per_year: number of coupon payments per year (e.g., 2)
    """
    # Result in periods. Divide by coupons_per_year for annual yield shocks.
    if coupons_per_year <= 0 or discount_rate <= -coupons_per_year:
        raise ValueError("Invalid frequency or yield")
    per_period_rate = discount_rate / coupons_per_year
    return macaulay_duration / (1 + per_period_rate)

# Function to compute price change using duration and convexity approximation
def price_change_approx(duration, convexity, delta_y):
    """
    Estimates percentage price change using duration and convexity adjustment.

    Parameters:
    - duration: Modified or effective duration
    - convexity: Effective convexity
    - delta_y: Yield change (as decimal, e.g., 0.01 for 1%)

    Returns:
    - Fractional price change, using the same yield units for both sensitivities and the shock
    """
    return -duration * delta_y + 0.5 * convexity * delta_y ** 2




def match_durations(cf_t, cf_s, cf_l, discount_rate):
    """
    Returns the weight W in cf_s that, along with (1-W) in cf_l will have a Macaulay
    duration that matches cf_t
    """
    d_t = macaulay_duration(cf_t, discount_rate)
    d_s = macaulay_duration(cf_s, discount_rate)
    d_l = macaulay_duration(cf_l, discount_rate)
    if math.isclose(d_l, d_s):
        raise ValueError("Matching requires distinct durations")
    return (d_l - d_t)/(d_l - d_s)

def bond_total_return(monthly_prices, principal, coupon_rate, coupons_per_year):
    """
    Computes the total return of a Bond based on monthly bond prices and coupon payments
    Assumes that dividends (coupons) are paid out at the end of the period (e.g. end of 3 months for quarterly div)
    and that dividends are reinvested in the bond
    """
    if (coupons_per_year <= 0 or 12 % coupons_per_year
            or not monthly_prices.index.equals(pd.RangeIndex(len(monthly_prices)))):
        raise ValueError("Expected consecutive month numbers from zero and a frequency dividing 12")
    coupons = pd.DataFrame(0.0, index=monthly_prices.index, columns=monthly_prices.columns)
    pay_date = np.arange(int(12 / coupons_per_year), len(monthly_prices), int(12 / coupons_per_year))
    coupons.iloc[pay_date] = principal*coupon_rate/coupons_per_year
    total_returns = (monthly_prices + coupons)/monthly_prices.shift()-1
    return total_returns.dropna()


def calculate_holding_return(
    bond,
    flows,
    reinvest_coupons=False,
    reinvest_rate=None,
    convention="actual/365.25"
):
    """
    Computes the holding period return for a bond with optional reinvestment of coupons.

    Parameters:
        bond (BondInput): Bond object with metadata
        flows (pd.Series): Future cash flows (datetime index)
        reinvest_coupons (bool): Whether coupons are reinvested
        reinvest_rate (float or None): Annual reinvestment rate. If None, defaults to bond's coupon rate.
        convention (str): Day count basis

    Returns:
        dict: PnL breakdown and return metrics
    """
    def year_frac(start, end):
        return get_year_fraction(start, end, convention)

    # Filter only future flows
    flows = flows[flows.index > bond.settlement_date]

    # Use bond coupon rate as default reinvestment rate
    reinvest_rate = reinvest_rate if reinvest_rate is not None else bond.coupon_rate
    m = bond.coupon_freq
    if (bond.price_clean is None or not np.isfinite(bond.price_clean) or bond.price_clean <= 0
            or not flows.index.equals(generate_coupon_dates(bond)) or not np.isfinite(flows).all()
            or (reinvest_coupons and (not np.isfinite(reinvest_rate) or reinvest_rate <= -m))):
        raise ValueError("Check purchase price, future coupon schedule and reinvestment rate")
    i = reinvest_rate / m

    # Track return components
    total_coupon = 0.0
    reinvested_interest = 0.0
    reinvestment_value = 0.0

    final_cf_date = flows.index[-1]
    final_payment = flows.iloc[-1]

    # Reinvest all but final coupon
    for dt, amt in flows.iloc[:-1].items():
        t_remaining = year_frac(dt, final_cf_date)
        n = int(round(t_remaining * m))
        if reinvest_coupons:
            fv = amt * ((1 + i)**n)
            reinvestment_value += fv
            reinvested_interest += fv - amt
        else:
            reinvestment_value += amt    
        total_coupon += amt

    # Handle final coupon (no reinvestment) - Rmk: generate_cash_flows() already adds principal to final payment
    #final_coupon = bond.notional * bond.coupon_rate / m
    expected_coupon = bond.notional * bond.coupon_rate / m
    final_coupon = min(final_payment, expected_coupon)
    final_principal = final_payment - final_coupon   

    total_coupon += final_coupon
    reinvestment_value += final_coupon
    final_principal = final_payment - final_coupon

    # Clean price paid
    clean_price_paid = bond.price_clean * bond.notional / 100


    # Dirty price paid (clean + accrued interest)
    accrued_interest_paid = compute_accrued_interest(bond, convention)

    dirty_price = clean_price_paid + accrued_interest_paid

    total_cash = final_principal + reinvestment_value
    T = year_frac(bond.settlement_date, final_cf_date)
    if T <= 0:
        raise ValueError("Holding period must be positive under the chosen day count")
    annualized_return = (total_cash / dirty_price)**(1 / T) - 1



    # Accrued interest paid
    accrued_interest_paid = dirty_price - clean_price_paid

    # Attribution components
    capital_gain = final_principal - clean_price_paid
    net_coupon_income = total_coupon - accrued_interest_paid
    pnl = capital_gain + net_coupon_income + reinvested_interest

    return {
        "Total Cash": total_cash,
        "Dirty Price Paid": dirty_price,
        "Clean Price Paid": clean_price_paid,
        "Accrued Interest Paid": accrued_interest_paid,
        "Capital Gain": capital_gain,
        "Net Coupon Income": net_coupon_income,
        "Reinvestment Interest": reinvested_interest,
        "Reinvestment FV": reinvestment_value,
        "PnL": pnl,
        "PnL Attribution": {
            "Capital Gain": capital_gain,
            "Net Income (Coupons - Accrual)": net_coupon_income,
            "Reinvestment Interest": reinvested_interest
        },
        "Holding Period Return (%)": (total_cash / dirty_price - 1) * 100,
        "Annualized Return (%/year)": annualized_return * 100,
        "Holding Period (Years)": T
    }


def calculate_partial_holding_return(
    bond,
    flows,
    sale_date,
    sale_clean_price,
    reinvest_coupons=False,
    reinvest_rate=None,
    convention="actual/365.25"
):
    """
    Computes holding period return for a sale. At maturity redemption replaces the sale quote.

    Parameters:
        bond (BondInput): Bond metadata object
        flows (pd.Series): Cash flows (datetime index)
        sale_date (datetime): Exit date
        sale_clean_price (float): Exit clean price
        reinvest_coupons (bool): Whether to reinvest received coupons
        reinvest_rate (float or None): Annual reinvestment rate (defaults to bond coupon rate)
        convention (str): Day count convention

    Returns:
        dict: PnL components and return metrics
    """
    def year_frac(start, end):
        return get_year_fraction(start, end, convention)

    reinvest_rate = reinvest_rate if reinvest_rate is not None else bond.coupon_rate
    m = bond.coupon_freq
    if (bond.price_clean is None or not np.isfinite(bond.price_clean) or bond.price_clean <= 0
            or not flows.index.equals(generate_coupon_dates(bond)) or not np.isfinite(flows).all()
            or (reinvest_coupons and (not np.isfinite(reinvest_rate) or reinvest_rate <= -m))):
        raise ValueError("Check purchase price, future coupon schedule and reinvestment rate")
    i = reinvest_rate / m

    sale_date = pd.Timestamp(sale_date)
    if not bond.settlement_date < sale_date <= bond.maturity_date:
        raise ValueError("Exit must be after settlement and no later than maturity")
    if sale_date == bond.maturity_date:
        return calculate_holding_return(bond, flows, reinvest_coupons, reinvest_rate, convention)
    if not np.isfinite(sale_clean_price) or sale_clean_price <= 0:
        raise ValueError("Expected a positive sale price")
    # Include the coupon on the sale date
    received_flows = flows[(flows.index > bond.settlement_date) & (flows.index <= sale_date)]

    reinvestment_value = 0.0
    reinvested_interest = 0.0
    total_coupon = 0.0

    for dt, amt in received_flows.items():
        n = year_frac(dt, sale_date) * m
        if reinvest_coupons:
            fv = amt * ((1 + i) ** n)
            reinvestment_value += fv
            reinvested_interest += fv - amt
        else:
            reinvestment_value += amt
        total_coupon += amt

    # Sale proceeds (clean + accrued)
    sale_clean = sale_clean_price * bond.notional / 100
    accrued_interest_sale = _accrued_at(bond, sale_date, convention)
    dirty_sale_price = sale_clean + accrued_interest_sale

    total_cash = dirty_sale_price + (reinvestment_value if reinvest_coupons else total_coupon)
    T = year_frac(bond.settlement_date, sale_date)
    if T <= 0:
        raise ValueError("Holding period must be positive under the chosen day count")

    # Purchase price components
    clean_price_paid = bond.price_clean * bond.notional / 100

    # Dirty price paid (clean + accrued interest)

    accrued_interest_paid = compute_accrued_interest(bond, convention)
    dirty_price = clean_price_paid + accrued_interest_paid

    #accrued_interest_paid = dirty_price - clean_price_paid

    capital_gain = sale_clean - clean_price_paid

    net_coupon_income = total_coupon - accrued_interest_paid + accrued_interest_sale

    pnl = capital_gain + net_coupon_income + reinvested_interest

    return {
        "Total Cash": total_cash,
        "Sale Clean Price": sale_clean,
        "Sale Accrued Interest": accrued_interest_sale,
        "Dirty Sale Price": dirty_sale_price,
        "Clean Price Paid": clean_price_paid,
        "Dirty Price Paid": dirty_price,
        "Accrued Interest Paid": accrued_interest_paid,
        "Capital Gain": capital_gain,
        "Net Coupon Income": net_coupon_income,
        "Reinvestment Interest": reinvested_interest,
        "Reinvestment FV": reinvestment_value,
        "PnL": pnl,
        "PnL Attribution": {
            "Capital Gain": capital_gain,
            "Net Income (Coupons - Accrual)": net_coupon_income,
            "Reinvestment Interest": reinvested_interest
        },
        "Holding Period Return (%)": (total_cash / dirty_price - 1) * 100,
        "Annualized Return (%/year)": ((total_cash / dirty_price) ** (1 / T) - 1) * 100,
        "Holding Period (Years)": T
    }


### --- utility functions ---

def print_bond_summary(bond, results):
    """
    Prints a structured summary of bond characteristics and return analysis.
    Supports both H2M and early sale scenarios.
    """
    sold_before_maturity = 'Sale Clean Price' in results

    print(f"\nBond Summary - {bond.identifier}")
    print("-" * 31)
    print(f"Issue Date:        {bond.issue_date.date()}")
    print(f"Settlement Date:   {bond.settlement_date.date()}")

    if not sold_before_maturity:
        print(f"Maturity Date:     {bond.maturity_date.date()}")

    print(f"Coupon:            {bond.coupon_rate*100:.2f}% (paid {bond.coupon_freq}x per year)")
    print(f"Clean Price Paid:  ${results['Clean Price Paid']:,.6f}")
    print(f"Accrued Interest:  ${results['Accrued Interest Paid']:,.6f}")
    print(f"Dirty Price Paid:  ${results['Dirty Price Paid']:,.6f}")
    print(f"Notional:          ${bond.notional:,.0f}")

    print("\n----- Performance -----")
    print(f"Holding Period:         {results['Holding Period (Years)']:.2f} years")
    
    if sold_before_maturity:
        print(f"Sale Clean Price:       ${results['Sale Clean Price']:,.2f}")
        print(f"Sale Accrued Interest:  ${results['Sale Accrued Interest']:,.2f}")
        print(f"Dirty Sale Price:       ${results['Dirty Sale Price']:,.2f}")
        print(f"Total Proceeds:         ${results['Total Cash']:,.2f}")
    else:
        print(f"Total Cash Received:    ${results['Total Cash']:,.2f}")

    print(f"Total PnL:              ${results['PnL']:,.2f}")
    print(f"Holding Period Return:  {results['Holding Period Return (%)']:.2f}%")
    print(f"Annualized Return:      {results['Annualized Return (%/year)']:.2f}%")

    print("\n----- PnL Attribution -----")
    print(f"Capital Gain/Loss:      ${results['PnL Attribution']['Capital Gain']:,.2f}")
    print(f"Net Coupon Income:      ${results['PnL Attribution']['Net Income (Coupons - Accrual)']:,.2f}")
    print(f"Reinvestment Interest:  ${results['PnL Attribution']['Reinvestment Interest']:,.2f}")




