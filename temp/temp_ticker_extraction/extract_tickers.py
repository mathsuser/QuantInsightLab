import os
import glob
import json

# Get all ticker files
ticker_dir = "../data/processed/us_equities_tickers_20250710"
ticker_files = glob.glob(f"{ticker_dir}/*.txt")

all_us_tickers = []
sector_mapping = {}
by_sector = {}

for file_path in ticker_files:
    filename = os.path.basename(file_path)
    sector = filename.replace("20250710_", "").replace("_tickers.txt", "")
    
    with open(file_path, 'r') as f:
        tickers = [line.strip() for line in f if line.strip()]
    
    all_us_tickers.extend(tickers)
    by_sector[sector] = tickers
    
    for ticker in tickers:
        sector_mapping[ticker] = sector

print(f"Sectors found: {list(by_sector.keys())}")
print(f"Total tickers: {len(all_us_tickers)}")
print(f"Unique tickers: {len(set(all_us_tickers))}")

# Save sector breakdown
for sector, tickers in by_sector.items():
    print(f"{sector}: {len(tickers)} tickers")

# Save results
results = {
    "all_us_tickers": list(set(all_us_tickers)),
    "by_sector": by_sector,
    "sector_mapping": sector_mapping
}

with open("us_equities_extraction.json", 'w') as f:
    json.dump(results, f, indent=2)

print("\n✅ US equities saved to us_equities_extraction.json")
