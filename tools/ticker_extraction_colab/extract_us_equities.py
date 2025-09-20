"""
extract_us_equities.py
--------------------------------
Purpose:
Extract dated US equities ticker lists from the repository's processed ticker folders
(`data/processed/us_equities_tickers_YYYYMMDD/`), build sector mappings, and write
dated and undated JSON manifests used by the Colab fetcher.

Dependencies & requirements:
- Python 3.8+ (typing used in filename parsing)
- The repo's processed ticker directories must exist (default: `../data/processed`).
- Runs from the repository root or the `tools/ticker_extraction_colab/` folder; the
    script resolves several sensible path fallbacks.

Outputs:
- `us_equities_extraction_YYYYMMDD.json` and `us_equities_extraction.json` in the
    `tools/ticker_extraction_colab/` directory.

Usage:
Run from repo root: `python tools/ticker_extraction_colab/extract_us_equities.py [--date YYYYMMDD]`
"""
import os
import glob
import json
import argparse
from datetime import datetime


def find_dated_ticker_dir(base_dir: str, date_str: str | None = None) -> str:
    """Return the path to the dated ticker dir. If date_str is None, pick the latest dated directory.

    Expected directory pattern: us_equities_tickers_YYYYMMDD
    """
    candidates = glob.glob(os.path.join(base_dir, "us_equities_tickers_*/")) + glob.glob(os.path.join(base_dir, "us_equities_tickers_*"))
    candidates = [c.rstrip("/\\") for c in candidates]
    if date_str:
        target = os.path.join(base_dir, f"us_equities_tickers_{date_str}")
        if os.path.isdir(target):
            return target
        raise FileNotFoundError(f"No dated ticker directory found for date {date_str} at {target}")

    # pick latest by date token
    dated = []
    
    for c in candidates:
        basename = os.path.basename(c)
        parts = basename.split("us_equities_tickers_")
        if len(parts) == 2 and parts[1].isdigit():
            dated.append((parts[1], c))
    if not dated:
        raise FileNotFoundError(f"No dated ticker directories found under {base_dir}")
    latest = max(dated, key=lambda x: x[0])[1]
    return latest


# Get all ticker files
parser = argparse.ArgumentParser(description="Extract tickers from processed dated folders")
parser.add_argument("--date", help="Date in YYYYMMDD format to pick specific dated folder. If omitted, uses the latest available.")
parser.add_argument("--base", default="../data/processed", help="Base processed data directory (checked as absolute, cwd-relative, and script-relative)")
args = parser.parse_args()


def resolve_base_dir(base: str) -> str:
    """Resolve base directory using several sensible fallbacks and return the first existing path.

    Order checked:
    - absolute path as given
    - path relative to current working directory
    - path relative to this script's directory
    - path relative to this script's parent (for common ../data/processed)
    """
    tried = []
    # absolute or exact
    candidate = os.path.abspath(base)
    tried.append(candidate)
    if os.path.isdir(candidate):
        return candidate

    # cwd-relative
    candidate = os.path.abspath(os.path.join(os.getcwd(), base))
    tried.append(candidate)
    if os.path.isdir(candidate):
        return candidate

    # script-relative
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.abspath(os.path.join(script_dir, base))
    tried.append(candidate)
    if os.path.isdir(candidate):
        return candidate

    # script-parent-relative (helpful when base is ../data/processed from temp folder)
    candidate = os.path.abspath(os.path.join(script_dir, "..", base))
    tried.append(candidate)
    if os.path.isdir(candidate):
        return candidate

    raise FileNotFoundError(f"Base processed directory not found. Tried: {tried}")


resolved_base = resolve_base_dir(args.base)
ticker_dir = find_dated_ticker_dir(resolved_base, args.date)
ticker_files = glob.glob(f"{ticker_dir}/*.txt")

all_us_tickers = []
sector_mapping = {}
by_sector = {}

import re

for file_path in ticker_files:
    filename = os.path.basename(file_path)
    # Match optional leading date token YYYYMMDD_ and trailing _tickers.txt
    m = re.match(r"^(?:([0-9]{8})_)?(.+?)_tickers\.txt$", filename)
    if not m:
        # fallback: strip suffix if present
        sector = filename.replace("_tickers.txt", "")
    else:
        sector = m.group(2)
    
    with open(file_path, 'r') as f:
        tickers = [line.strip() for line in f if line.strip()]
    
    all_us_tickers.extend(tickers)
    by_sector[sector] = tickers
    
    for ticker in tickers:
        sector_mapping[ticker] = sector

print(f"Using ticker directory: {ticker_dir}")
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

date_token = os.path.basename(ticker_dir).replace("us_equities_tickers_", "")
script_dir = os.path.dirname(os.path.abspath(__file__))
out_name = os.path.join(script_dir, f"us_equities_extraction_{date_token}.json")
with open(out_name, 'w') as f:
    json.dump(results, f, indent=2)
# Also write a backwards-compatible undated file so older tools can read a fixed path
undated_name = os.path.join(script_dir, "us_equities_extraction.json")
with open(undated_name, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✅ US equities saved to {out_name} and {undated_name}")
