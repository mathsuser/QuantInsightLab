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
from fixed_income.structs import BondInput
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
    - "30/360": U.S. 30/360 day count convention
    """
    days = (end - start).days

    if convention == "actual/365":
        return days / 365
    elif convention == "actual/365.25":
        return days / 365.25
    elif convention == "actual/360":
        return days / 360
    elif convention == "30/360":
        # U.S. 30/360 day count convention
        d1, d2 = start.day, end.day
        m1, m2 = start.month, end.month
        y1, y2 = start.year, end.year

        d1 = min(d1, 30)
        d2 = 30 if d1 == 30 else min(d2, 30)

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
    if r_0 is None: r_0 = b 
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
    freq = freq_map.get(compounding, 2)

    # Convert par yields from % to decimal and parse tenors to year floats
    raw_yields = {tenor_to_years(k): v / 100 for k, v in par_yields.items()}
    raw_series = pd.Series(raw_yields)

    # Build full maturity timeline based on max tenor
    max_T = max(raw_series.index)
    step = 1 / freq
    full_index = np.arange(step, max_T + step, step).round(6)  # avoid float precision error
    full_yields = raw_series.reindex(full_index).interpolate() # linear interpolation 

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
            r_T = discount_factor_to_spot(D_T, T, compounding)
            spot_rates[T] = r_T

    return pd.Series(spot_rates).sort_index()



# --- Bond Tools ---

# For a generic bond: 
def generate_coupon_dates(bond: BondInput):
    """
    Generates coupon payment dates for a bond based on its settlement date, maturity date, and coupon schedule.
    Returns a Series of coupon dates.
    """
    coupon_dates = []
    for year in range(bond.settlement_date.year, bond.maturity_date.year + 1):
        for mmdd in bond.coupon_days:
            coupon_date = pd.to_datetime(f"{year}-{mmdd}")
            if bond.settlement_date < coupon_date <= bond.maturity_date:
                coupon_dates.append(coupon_date)
    return pd.to_datetime(coupon_dates)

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
    Computes present value of a bond using interpolated spot rates from a given curve.

    Parameters:
        cash_flows (pd.Series): index = cash flow dates (datetime), values = cash amounts
        valuation_date (datetime): pricing date (settlement date)
        spot_curve (pd.Series): index = maturities in years, values = annualized spot rates
        compounding (str): compounding convention ('annual', 'semiannual', etc.)

    Returns:
        float: present value of bond
    """
    pv = 0.0
    for date, amount in cash_flows.items():
        #T = (date - valuation_date).days / 365.25 # Adjust for leap years
        T = get_year_fraction(valuation_date, date, convention)
        if T <= 0:
            continue  # skip already-passed flows

        # Interpolate spot rate
        r = np.interp(T, spot_curve.index, spot_curve.values)

        # Compute discount factor
        df = spot_to_discount_factor(r, T, compounding)

        # Discount cash flow
        pv += amount * df

    return pv


def compute_accrued_interest(bond: BondInput, convention="actual/365.25") -> float:
    """
    Computes accrued interest as of the settlement date using specified day count convention.
    """
    coupon_dates = generate_coupon_dates(bond)
    first_coupon = min(coupon_dates)

    if bond.settlement_date < first_coupon:
        last_coupon = bond.issue_date
    else:
        last_coupon = max([d for d in coupon_dates if d <= bond.settlement_date])

    accrual_fraction = get_year_fraction(last_coupon, bond.settlement_date, convention)
    accrued_interest = bond.coupon_rate * bond.notional * accrual_fraction

    return accrued_interest


def compute_ytm(price_dirty, cash_flows, valuation_date, freq=2, guess=0.05, convention="actual/365.25"):
    """
    Computes the YTM (annualized) using the provided day count convention.
    """
    def year_frac(start, end):
        return get_year_fraction(start, end, convention)

    def npv(y):
        return sum([
            cf / (1 + y / freq)**(year_frac(valuation_date, dt) * freq)
            for dt, cf in cash_flows.items()
            if dt > valuation_date
        ]) - price_dirty

    return newton(npv, guess)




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
    discounted_flows = discount(flows.index, discount_rate)*pd.DataFrame(flows)
    weights = discounted_flows/discounted_flows.sum()
    return np.average(flows.index, weights=weights.iloc[:,0])


def modified_duration(macaulay_duration, discount_rate, coupons_per_year):
    """
    Computes the Modified Duration from the Macaulay Duration.
    
    Parameters:
    - macaulay_duration: duration in periods
    - discount_rate: annual yield (e.g., 0.07 for 7%)
    - coupons_per_year: number of coupon payments per year (e.g., 2)
    """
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
    - Estimated percentage price change (in %)
    """
    return -duration * delta_y + 0.5 * convexity * delta_y ** 2




def match_durations(cf_t, cf_s, cf_l, discount_rate):
    """
    Returns the weight W in cf_s that, along with (1-W) in cf_l will have an effective
    duration that matches cf_t
    """
    d_t = macaulay_duration(cf_t, discount_rate)
    d_s = macaulay_duration(cf_s, discount_rate)
    d_l = macaulay_duration(cf_l, discount_rate)
    return (d_l - d_t)/(d_l - d_s)

def bond_total_return(monthly_prices, principal, coupon_rate, coupons_per_year):
    """
    Computes the total return of a Bond based on monthly bond prices and coupon payments
    Assumes that dividends (coupons) are paid out at the end of the period (e.g. end of 3 months for quarterly div)
    and that dividends are reinvested in the bond
    """
    coupons = pd.DataFrame(data = 0, index=monthly_prices.index, columns=monthly_prices.columns)
    t_max = monthly_prices.index.max()
    pay_date = np.linspace(12/coupons_per_year, t_max, int(coupons_per_year*t_max/12), dtype=int)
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
        dirty_price (float): Purchase price (clean + accrued)
        reinvest_coupons (bool): Whether coupons are reinvested
        reinvest_rate (float or None): Annual reinvestment rate. If None, defaults to bond's coupon rate.
        convention (str): Day count basis (only 'actual/365.25' supported for now)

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
    Computes holding period return when bond is sold before maturity.

    Parameters:
        bond (BondInput): Bond metadata object
        flows (pd.Series): Cash flows (datetime index)
        dirty_price (float): Purchase price (clean + accrued)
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
    i = reinvest_rate / m

    # Filter flows strictly between settlement and sale date
    received_flows = flows[(flows.index > bond.settlement_date) & (flows.index <= sale_date)]

    reinvestment_value = 0.0
    reinvested_interest = 0.0
    total_coupon = 0.0

    for dt, amt in received_flows.items():
        t_remaining = year_frac(dt, sale_date)
        n = int(round(t_remaining * m))
        if reinvest_coupons:
            fv = amt * ((1 + i) ** n)
            reinvestment_value += fv
            reinvested_interest += fv - amt
        else:
            reinvestment_value += amt
        total_coupon += amt

    # Sale proceeds (clean + accrued)
    sale_clean = sale_clean_price * bond.notional / 100
    last_cf_before_sale = flows[flows.index <= sale_date].index.max()
    accrued_days = (sale_date - last_cf_before_sale).days
    days_in_period = 365.25 / m
    accrued_interest_sale = bond.notional * bond.coupon_rate / m * accrued_days / days_in_period
    dirty_sale_price = sale_clean + accrued_interest_sale

    total_cash = dirty_sale_price + (reinvestment_value if reinvest_coupons else total_coupon)
    T = year_frac(bond.settlement_date, sale_date)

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




