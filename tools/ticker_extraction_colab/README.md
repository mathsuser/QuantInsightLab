Ticker extraction for Colab fetcher
===================================

Why this exists
---------------
This small toolkit centralizes the steps needed to build a reproducible, Colab-friendly manifest of tickers to fetch from Yahoo Finance. The repository-run extraction scripts produce canonical, dated inventories (US equities, index ETFs, and crypto). These are combined into a single JSON that the Colab notebook uploads and uses to run large, rate-limited downloads. Note: individual users often face stricter Yahoo API rate limits when running locally; this workflow is designed so heavy downloads can be executed on Colab where higher limits are available.

High-level workflow
-------------------
1. Extraction (automated via scripts)
   - Run the extractors to produce per-universe JSON manifests in this folder:
     - `extract_us_equities.py` -> `us_equities_extraction_YYYYMMDD.json` + `us_equities_extraction.json`
     - `extract_etfs.py`        -> `index_etfs_extraction.json`
     - `extract_crypto.py`      -> `crypto_extraction_YYYYMMDD.json` + `crypto_extraction.json`
   - Purpose: create small, deterministic manifests (deduped and normalized) that are safe to upload to Colab.

2. Combine (single manifest for Colab)
   - `combine_for_colab.py` merges the extractor outputs into `colab_ticker_data.json` inside this folder.
   - It deduplicates tickers, sorts them for deterministic batches, and creates batches to avoid Yahoo rate limits.
   - Usage example (from repo root):

```bash
/opt/anaconda3/envs/quantenv/bin/python tools/ticker_extraction_colab/combine_for_colab.py --batch-size 50
```

3. Fetching on Colab (manual/upload)
   - Open `colab_universal_fetcher_test.ipynb` on Colab.
   - Upload `colab_ticker_data.json` to the notebook (or point the notebook to a cloud path).
   - Run the notebook. The notebook uses the batches in the manifest to download tickers via Yahoo with Colab's higher rate limits.

4. Manual fallback cache update (periodic, typically monthly)
   - After a Colab fetch you may want the latest cached files back in the repo for local testing.
   - Download or copy the Colab-generated `fallback_cache` folder and place it under `data/raw/` with the date token, e.g.:

```text
data/raw/fallback_cache_20250919/
```

   - This stamped folder becomes the authoritative "as-of" inventory for that run and lets you compare which tickers were fetched or delisted.

Notes & tips
------------
- Scripts resolve input paths using sensible fallbacks so they can be run from different CWDs.
- The crypto list is kept in `data/raw/crypto_list.json` to avoid repeatedly hitting external list APIs.
- Keep a dated fallback cache for provenance: store the `_cache_master_index.json` and the per-ticker cache files in the date-stamped folder.
- If you have limited local API access, do the heavy fetch on Colab and then import the dated `fallback_cache_YYYYMMDD/` into `data/raw/` for local development.

Troubleshooting
---------------
- If a script fails to find its inputs, check the path resolution messages and verify the expected files exist under `data/raw/` or `data/processed/`.
- To regenerate everything quickly: run extractors -> combine -> upload `colab_ticker_data.json` to Colab -> fetch -> copy dated fallback back to `data/raw/`.

Contact
-------
If anything in the process needs adjustment (different tickers, batch size tuning, or adding new asset classes), update the extractor script(s) and re-run `combine_for_colab.py`.
