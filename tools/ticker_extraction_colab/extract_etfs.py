"""
extract_etfs.py
--------------------------------
Purpose:
Extract index/ETF tickers from the repository's `data/raw/asset_universe.json` and
emit a small JSON manifest consumed by the Colab fetcher.

Dependencies & requirements:
- Python 3.8+
- `data/raw/asset_universe.json` must exist in the repository (path is resolved
    using several fallbacks so the script can be executed from different CWDs).

Outputs:
- `index_etfs_extraction.json` written into `tools/ticker_extraction_colab/`.

Usage:
Run from repo root: `python tools/ticker_extraction_colab/extract_etfs.py`
"""
import json
import os


def resolve_source(path: str) -> str:
    """Resolve path using sensible fallbacks: absolute, cwd-relative, script-relative, parent-relative."""
    tried = []
    candidate = os.path.abspath(path)
    tried.append(candidate)
    if os.path.exists(candidate):
        return candidate

    candidate = os.path.abspath(os.path.join(os.getcwd(), path))
    tried.append(candidate)
    if os.path.exists(candidate):
        return candidate

    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.abspath(os.path.join(script_dir, path))
    tried.append(candidate)
    if os.path.exists(candidate):
        return candidate

    candidate = os.path.abspath(os.path.join(script_dir, '..', path))
    tried.append(candidate)
    if os.path.exists(candidate):
        return candidate

    raise FileNotFoundError(f"Asset universe file not found. Tried: {tried}")


# Load asset universe
source_path = resolve_source(os.path.join('..', '..', 'data', 'raw', 'asset_universe.json'))
with open(source_path, 'r') as f:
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

script_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(script_dir, "index_etfs_extraction.json")
with open(out_path, 'w') as f:
    json.dump(etf_results, f, indent=2)

print(f"\n✅ ETFs saved to {out_path}")
