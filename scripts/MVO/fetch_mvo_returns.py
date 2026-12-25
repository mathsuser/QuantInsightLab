"""
scripts/MVO/fetch_mvo_returns.py

Fetch returns for a specified MVO universe.

Usage:
  python scripts/MVO/fetch_mvo_returns.py --universe-id SP100 --start-date 1995-01-01 --frequency daily monthly

Arguments:
  --universe-id ID         Universe name (must exist in data/mvo_data/universes/)
  --start-date DATE        Start date (YYYY-MM-DD)
  --end-date DATE          End date (YYYY-MM-DD, optional)
  --frequency FREQ [...]   Frequency(s): daily, weekly, monthly
  --output-dir PATH        Output directory (default: data/mvo_data/returns/)
  --dry-run                Only print what would be done

Contract:
- Universe JSON must have a 'tickers' key with a list of strings.
- Outputs are written to output-dir (default: data/mvo_data/returns/).

Author: Fatima-Ezzahra Jabiri
Created: 2025-11-05
"""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import logging
import sys


# Add src directory to sys.path for module imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR,  "../.."))

# get current working directory
sys.path.append(os.getcwd())  


from src.shared.universal_yahoo_fetcher import UniversalYahooFetcher, latest_fallback
from src.performance.compute_returns_universal import compute_returns_universal

LOG = logging.getLogger("fetch_mvo_returns")

DEFAULT_OUTPUT_DIR = Path("data/mvo_data/returns/")
UNIVERSES_DIR = Path("data/mvo_data/universes/")
FREQUENCY_MAP = {"daily": "D", "weekly": "W", "monthly": "M"}



REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = REPO_ROOT / 'data' / 'raw'
FALLBACK_GLOB_PREFIX = DATA_RAW / 'fallback_cache'

def parse_args():
    p = argparse.ArgumentParser(prog="fetch_mvo_returns")
    p.add_argument("--universe-id", required=True, help="Universe ID (must exist in universes repo)")
    p.add_argument("--start-date", default="1995-01-01", help="Start date (YYYY-MM-DD)")
    p.add_argument("--end-date", default=None, help="End date (YYYY-MM-DD, optional)")
    p.add_argument("--frequency", nargs="+", choices=["daily", "weekly", "monthly"], default=["monthly"], help="Frequency(s): daily weekly monthly")
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory")
    p.add_argument("--dry-run", action="store_true", help="Print actions without running fetch")
    return p.parse_args()


def validate_universe(universe_id: str) -> Path:
    json_path = UNIVERSES_DIR / f"{universe_id}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Universe JSON not found: {json_path}")
    return json_path


def get_tickers_from_json(json_path: Path) -> list:
    with open(json_path, "r") as f:
        data = json.load(f)
    tickers = data.get("tickers", [])
    if not isinstance(tickers, list) or not all(isinstance(t, str) for t in tickers):
        raise ValueError("JSON file must contain a 'tickers' key with a list of strings.")
    return tickers


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Validate universe
    try:
        universe_json = validate_universe(args.universe_id)
    except Exception as e:
        LOG.error(str(e))
        return
    LOG.info(f"Universe JSON: {universe_json}")

    # Get tickers
    try:
        tickers = get_tickers_from_json(universe_json)
    except Exception as e:
        LOG.error(f"Failed to load tickers: {e}")
        return
    LOG.info(f"Loaded {len(tickers)} tickers from {universe_json}")

    # Prepare output directory
    output_dir = Path(args.output_dir)
    fallback = latest_fallback(DATA_RAW) or FALLBACK_GLOB_PREFIX
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        fetcher = UniversalYahooFetcher(str(fallback))

    for frequency in args.frequency:
        freq_code = FREQUENCY_MAP.get(frequency, "D")
        LOG.info(f"Processing frequency: {frequency}")
        if args.dry_run:
            LOG.info(f"Dry-run: would fetch {len(tickers)} tickers for {frequency} from {args.start_date} to {args.end_date}")
            continue
        try:
            # print the full repo address for fallback cache
            LOG.info(f"Using fallback cache: {fallback}")
            data = fetcher.fetch_yahoo_universal(
                tickers=tickers,
                start_date=args.start_date,
                end_date=args.end_date,
                frequency=frequency,
                data_types=["close", "adj_close", "dividends"],
                use_fallback=True,
                save_fallback=False
            )
            LOG.info(f"Fetched {len(data)} entries for {frequency}")
            # Drop tickers with no price data before returns calculation
            missing_tickers = [t for t in tickers if t not in data['Ticker'].unique()]
            print(f"Tickers with no data and will be excluded: {missing_tickers}")
            data = data[~data['Ticker'].isin(missing_tickers)]
            # generate the metadata json info for missing tickers
            if missing_tickers:
                LOG.warning(f"Tickers with no data: {missing_tickers}")
                drop_meta = {
                    "universe": args.universe_id,
                    "frequency": frequency,
                    "dropped_tickers": missing_tickers,
                    "reason": "No cache or price data found",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "coverage": data.attrs.get("coverage", {})
                }
                drop_meta_path = output_dir / f"{args.universe_id}_{frequency}_dropped_tickers.json"
                with open(drop_meta_path, "w") as f:
                    json.dump(drop_meta, f, indent=2)
                LOG.info(f"Saved dropped tickers metadata to {drop_meta_path}")
                
        except Exception as e:
            LOG.error(f"Error fetching data: {e}")
            continue
        try:
            rets_df, div_df, meta = compute_returns_universal(
                data,
                method="arithmetic",
                include_dividends=True,
                asset_label=args.universe_id,
                return_type="total_return",
                freq=freq_code,
                return_meta=True
            )
            rets_basic_df, _, meta_basic = compute_returns_universal(
                data,
                method="arithmetic",
                include_dividends=False,
                asset_label=args.universe_id,
                return_type="basic",
                allow_adj_for_basic=True,
                freq=freq_code,
                return_meta=True
            )
            LOG.info(f"Computed returns for {args.universe_id} ({frequency})")
        except Exception as e:
            LOG.error(f"Error computing returns: {e}")
            continue
        # Preserve coverage and calculation conventions with the saved series.
        rets_df.attrs['calculation'] = meta
        rets_basic_df.attrs['calculation'] = meta_basic
        # Save outputs
        total_path = output_dir / f"{args.universe_id}_{frequency}_total_returns.pkl"
        basic_path = output_dir / f"{args.universe_id}_{frequency}_basic_returns.pkl"
        div_path = output_dir / f"{args.universe_id}_{frequency}_dividends.pkl"
        rets_df.to_pickle(total_path)
        rets_basic_df.to_pickle(basic_path)
        div_df.to_pickle(div_path)
        LOG.info(f"Saved total returns to {total_path}")
        LOG.info(f"Saved basic returns to {basic_path}")
        LOG.info(f"Saved dividends to {div_path}")

if __name__ == "__main__":
    main()
