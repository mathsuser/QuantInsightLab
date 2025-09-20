import json
import os
import argparse

# Resolve script directory and sensible input paths
script_dir = os.path.dirname(os.path.abspath(__file__))
def script_path(name: str) -> str:
    return os.path.join(script_dir, name)

parser = argparse.ArgumentParser(description="Combine extracted tickers into colab input manifest")
parser.add_argument("--batch-size", type=int, default=50, help="Tickers per batch")
args = parser.parse_args()

# Load previously extracted data (script-dir paths)
with open(script_path("us_equities_extraction.json"), 'r') as f:
    us_data = json.load(f)

with open(script_path("index_etfs_extraction.json"), 'r') as f:
    etf_data = json.load(f)

# try to load crypto extraction if present
crypto_data = {"all_crypto_tickers": []}
crypto_path = script_path("crypto_extraction.json")
if os.path.exists(crypto_path):
    try:
        with open(crypto_path, 'r') as f:
            crypto_data = json.load(f)
    except Exception:
        # fallback to empty if file malformed
        crypto_data = {"all_crypto_tickers": []}

# Combine all tickers
# Combine and deduplicate tickers (preserve deterministic order via sorting)
combined_set = set()
for t in us_data.get("all_us_tickers", []):
    combined_set.add(t)
for t in etf_data.get("index_etf_tickers", []):
    combined_set.add(t)
for t in crypto_data.get("all_crypto_tickers", []):
    combined_set.add(t)

all_tickers = sorted(combined_set)

# Create batches for Colab (configurable batch size to avoid rate limits)
def create_batches(tickers, batch_size=args.batch_size):
    return [tickers[i:i+batch_size] for i in range(0, len(tickers), batch_size)]

batches = create_batches(all_tickers)

# Final structure for Colab
colab_data = {
    "summary": {
        "total_tickers": len(all_tickers),
        "us_equities_count": len(us_data.get("all_us_tickers", [])),
        "index_etfs_count": len(etf_data.get("index_etf_tickers", [])),
        "crypto_count": len(crypto_data.get("all_crypto_tickers", [])),
        "num_batches": len(batches),
        "batch_size": args.batch_size
    },
    "all_tickers": all_tickers,
    "batches": batches,
    "us_equities": us_data,
    "index_etfs": etf_data
}

# Save for Colab upload into script-dir
out_path = script_path("colab_ticker_data.json")
with open(out_path, 'w') as f:
    json.dump(colab_data, f, indent=2)

print(f"📊 SUMMARY:")
print(f"  Total unique tickers: {len(all_tickers)}")
print(f"  US equities: {len(us_data.get('all_us_tickers', []))}")
print(f"  Index ETFs: {len(etf_data.get('index_etf_tickers', []))}")
print(f"  Crypto: {len(crypto_data.get('all_crypto_tickers', []))}")
print(f"  Batches for Colab: {len(batches)}")
print(f"\n✅ Final data saved to {out_path}")
print(f"📁 Upload this file to your Colab notebook")
