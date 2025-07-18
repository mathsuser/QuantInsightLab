import json

# Load asset universe
with open("../data/raw/asset_universe.json", 'r') as f:
    universe = json.load(f)

index_etf_tickers = []
etf_details = {}

# Extract all tickers from asset classes
for asset_class, class_info in universe["asset_classes"].items():
    if "assets" in class_info:
        for asset_name, asset_info in class_info["assets"].items():
            if "ticker" in asset_info:
                ticker = asset_info["ticker"]
                index_etf_tickers.append(ticker)
                etf_details[ticker] = {
                    "asset_class": asset_class,
                    "asset_name": asset_name,
                    "description": asset_info.get("description", "")
                }

print(f"Index ETF tickers: {len(index_etf_tickers)}")
print(f"ETFs by asset class:")

by_asset_class = {}
for ticker, details in etf_details.items():
    asset_class = details["asset_class"]
    if asset_class not in by_asset_class:
        by_asset_class[asset_class] = []
    by_asset_class[asset_class].append(ticker)

for asset_class, tickers in by_asset_class.items():
    print(f"  {asset_class}: {tickers}")

# Save results
etf_results = {
    "index_etf_tickers": index_etf_tickers,
    "etf_details": etf_details,
    "by_asset_class": by_asset_class
}

with open("index_etfs_extraction.json", 'w') as f:
    json.dump(etf_results, f, indent=2)

print("\n✅ ETFs saved to index_etfs_extraction.json")
