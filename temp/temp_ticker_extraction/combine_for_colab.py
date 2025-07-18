import json

# Load previously extracted data
with open("us_equities_extraction.json", 'r') as f:
    us_data = json.load(f)

with open("index_etfs_extraction.json", 'r') as f:
    etf_data = json.load(f)

# Combine all tickers
all_tickers = list(set(us_data["all_us_tickers"] + etf_data["index_etf_tickers"]))

# Create batches for Colab (50 tickers per batch to avoid rate limits)
def create_batches(tickers, batch_size=50):
    return [tickers[i:i+batch_size] for i in range(0, len(tickers), batch_size)]

batches = create_batches(all_tickers, 50)

# Final structure for Colab
colab_data = {
    "summary": {
        "total_tickers": len(all_tickers),
        "us_equities_count": len(us_data["all_us_tickers"]),
        "index_etfs_count": len(etf_data["index_etf_tickers"]),
        "num_batches": len(batches),
        "batch_size": 50
    },
    "all_tickers": all_tickers,
    "batches": batches,
    "us_equities": us_data,
    "index_etfs": etf_data
}

# Save for Colab upload
with open("colab_ticker_data.json", 'w') as f:
    json.dump(colab_data, f, indent=2)

print(f"📊 SUMMARY:")
print(f"  Total unique tickers: {len(all_tickers)}")
print(f"  US equities: {len(us_data['all_us_tickers'])}")
print(f"  Index ETFs: {len(etf_data['index_etf_tickers'])}")
print(f"  Batches for Colab: {len(batches)}")
print(f"\n✅ Final data saved to colab_ticker_data.json")
print(f"📁 Upload this file to your Colab notebook")
