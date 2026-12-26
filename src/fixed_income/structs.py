"""
structs.py

Bond-related data structures for fixed income analytics.

Defines:
    - BondInput: Class for storing bond contract details and providing a display method.

Typical use cases:
    - Standardizing bond input data for pricing, risk, and return calculations.
    - Displaying bond characteristics and optional pricing/return results in a readable format.

Author: Fatima Ezzahra Jabiri
Date: 2025-06-06
"""


import pandas as pd

class BondInput:
    def __init__(self, 
                 identifier: str,
                 issue_date: str,
                 maturity_date: str,
                 settlement_date: str,
                 coupon_rate: float,
                 price_clean: float,
                 notional: float,
                 coupon_freq: int = 2,
                 day_count: str = "30/360",
                 coupon_days: list = None):
        self.identifier = identifier
        self.issue_date = pd.to_datetime(issue_date)
        self.maturity_date = pd.to_datetime(maturity_date)
        self.settlement_date = pd.to_datetime(settlement_date)
        self.coupon_rate = coupon_rate
        self.price_clean = price_clean
        self.notional = notional
        self.coupon_freq = coupon_freq
        self.day_count = day_count
        self.coupon_days = ["05-15", "11-15"] if coupon_days is None else coupon_days

    def display_bond(self, accrued_interest=None, dirty_price=None, results=None):
        """
        Prints a summary of the bond with optional pricing and return details.

        Parameters:
            accrued_interest (float or None): If provided, shown in summary
            dirty_price (float or None): If provided, shown in summary
            results (dict or None): H2M return analysis output
        """
        print(f"\nBond Summary - {self.identifier}")
        print("-------------------------------")
        print(f"Issue Date:        {self.issue_date.date()}")
        print(f"Settlement Date:   {self.settlement_date.date()}")
        print(f"Maturity Date:     {self.maturity_date.date()}")
        print(f"Coupon:            {self.coupon_rate * 100:.2f}% (paid {self.coupon_freq}x per year)")
        print(f"Clean Price:       ${self.price_clean:,.6f}" if self.price_clean is not None else "Clean Price:       -")
        if accrued_interest is not None:
            print(f"Accrued Interest:  ${accrued_interest:,.6f}")
        if dirty_price is not None:
            print(f"Dirty Price:       ${dirty_price:,.6f}")
        print(f"Notional:          ${self.notional:,.0f}")

        if results:
            print(f"\nTotal Cash at Maturity: ${results['Total Cash']:,.2f}")
            print(f"PnL (H2M):              ${results['PnL']:,.2f}")
            print(f"Annualized Return:      {results['Annualized Return (%/year)']:.2f}%")
        
