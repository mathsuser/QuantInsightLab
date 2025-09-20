"""
extract_crypto.py
--------------------------------
Purpose:
Create a small, repo-local manifest of crypto tickers (Yahoo Finance symbols)
to be included in the Colab fetcher input. The script reads a controlled
`data/raw/crypto_list.json` source and writes dated and undated JSON outputs
under `tools/ticker_extraction_colab/`.

Dependencies & requirements:
- Python 3.8+
- `data/raw/crypto_list.json` should list canonical tickers available on Yahoo
    (the script includes path-resolution fallbacks to locate this file).

Outputs:
- `crypto_extraction_YYYYMMDD.json` and `crypto_extraction.json` in the
    `tools/ticker_extraction_colab/` folder.

Usage:
Run from repo root: `python tools/ticker_extraction_colab/extract_crypto.py`
"""
import os
import json
import argparse
from datetime import datetime

# Mirror behavior of extract_etfs.py and extract_tickers.py
parser = argparse.ArgumentParser(description="Extract crypto tickers for Colab fetcher")
parser.add_argument("--source", default="../data/raw/crypto_list.json", help="Path to crypto list JSON (repo-local)")
args = parser.parse_args()

def resolve_source(path: str) -> str:
    """Resolve the provided path using sensible fallbacks (absolute, cwd-relative, script-relative, parent-relative)."""
    tried = []
    # absolute or exact
    candidate = os.path.abspath(path)
    tried.append(candidate)
    if os.path.exists(candidate):
        return candidate

    # cwd-relative
    candidate = os.path.abspath(os.path.join(os.getcwd(), path))
    tried.append(candidate)
    if os.path.exists(candidate):
        return candidate

    # script-relative
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.abspath(os.path.join(script_dir, path))
    tried.append(candidate)
    if os.path.exists(candidate):
        return candidate

    # script-parent-relative
    candidate = os.path.abspath(os.path.join(script_dir, '..', path))
    tried.append(candidate)
    if os.path.exists(candidate):
        return candidate

    raise FileNotFoundError(f"Crypto source file not found. Tried: {tried}")


source_path = resolve_source(args.source)
with open(source_path, 'r') as f:
    data = json.load(f)

tickers = data.get('tickers', [])
# Normalise tickers: strip, uppercase
clean = sorted(list({t.strip().upper() for t in tickers if t and t.strip()}))

# Build details map
asset_details = {}
for t in clean:
    asset_details[t] = {
        "source": data.get('source', 'manual'),
        "note": data.get('description', ''),
    }

results = {
    "all_crypto_tickers": clean,
    "by_asset": {"crypto": clean},
    "asset_details": asset_details,
    "metadata": {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "source_file": source_path,
        "row_count": len(clean)
    }
}

# Save dated and undated outputs
date_token = datetime.utcnow().strftime("%Y%m%d")
script_dir = os.path.dirname(os.path.abspath(__file__))
out_name = os.path.join(script_dir, f"crypto_extraction_{date_token}.json")
with open(out_name, 'w') as f:
    json.dump(results, f, indent=2)

# undated fallback
undated = os.path.join(script_dir, "crypto_extraction.json")
with open(undated, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✅ Crypto extraction saved to {out_name} and {undated} (count={len(clean)})")
