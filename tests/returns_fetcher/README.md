# returns_fetcher tests

This folder contains unit and small integration tests for the `scripts/fetch_returns.py` pipeline. Tests are designed to run quickly and focus on resolver logic, cache-aware decisions, provenance atomicity, and end-to-end flow skeletons using small fixtures.

Files and intent

- `test_fetch_returns_main.py`
  - Purpose: exercise `main()` in dry-run and small non-dry runs. Verifies CLI parsing integration, resolver calls, and that the fetcher is invoked when `dry_run=False`.
  - Key assertions: `main()` completes without raising in dry-run, and non-dry run calls the fetcher (`UniversalYahooFetcher` replacement records calls).

- `test_fetcher_flows.py`
  - Purpose: validate that an ETF flow writes outputs and a provenance JSON when the compute step and fetcher are mocked.
  - Key assertions: `provenance_{DATE}.json` exists and contains `generated_files`.

- `test_provenance_atomic.py`
  - Purpose: ensure provenance files are written atomically and no `.json.tmp` artifacts remain after a successful run. Uses monkeypatching for fetcher & compute.
  - Key assertions: no `_metadata.json` files left unexpectedly and no `.json.tmp` files remain.

- `test_resolver.py`
  - Purpose: unit-test resolver behavior for equities (per-sector ticker file discovery) and ETF/crypto canonical file resolution.
  - Approach: copies small fixtures into a temporary workspace and monkeypatches `find_latest_file` to point at fixtures.
  - Key assertions: equities resolver returns sector mappings; ETF resolver returns a `ticker_json_file` path.

- `test_should_fetch.py`
  - Purpose: unit-test `should_fetch()` behavior against a temporary fallback cache directory.
  - Key assertions: tickers with cache files return `False` for `should_fetch()`, missing ones return `True`, and passing `None` fallback forces fetch.

Fixtures

- `fixtures/inputs/` includes small test files used by the resolver tests and smoke runs:
  - `20250101_XLK_tickers.txt` (per-sector tickers)
  - `index_etfs.json` (ETF universe)
  - `crypto_list.json` (crypto universe)

How to run

From repo root:

```bash
python -m pytest tests/returns_fetcher -q
```

Notes

- Tests monkeypatch internal fetcher and compute functions to avoid network calls and to keep runs fast and deterministic.
- Tests assume `scripts/fetch_returns.py` exports helper functions (`should_fetch`, `resolve_asset_class_to_tickers`) and that `main()` uses `parse_args()` which can be monkeypatched.


## Q04 — Before and after the corrections

AI-assisted corrections and regression tests. The examples below use synthetic observations.

| Example | Before | After |
|---|---|---|
| A second universe fails to download | The preceding prices could be saved under its name | The failed request produces no new return files |
| Prices 100, 110, 121 with no adjusted prices or distributions | 0%, 0%, 0% | 0%, 10%, 10% |
| Same prices with a distribution of 2 on the second date only | 0%, 12%, 0% | 0%, 12%, 10% |
| Prices 100, missing, 121 | Arithmetic and log returns disagreed | Both changes requiring the missing price remain unavailable |
| Monthly total return from the same daily observations | 23.4694% directly, 23% from cache | 23.4694% through both paths |
| Frequency and coverage | Weekly labels could differ and incomplete universes were difficult to identify | Friday weeks, month-end labels and recorded ticker coverage |

Yahoo remains the first source. The latest dated Colab cache is the fallback, followed by the original folder when no dated inventory exists. The start date is inclusive and the end date exclusive. Daily observations are filtered before aggregation. Period labels can extend past the last observation. With only a pre-aggregated cache, partial boundary periods are excluded. Local automatic cache generation and disconnected CLI options are explicitly unsupported.

The offline regressions in `test_q04_pipeline.py`, `../compute_returns_universal/test_q04_conventions.py` and `../universal_yahoo_fetcher/test_cache_date_filtering.py` use temporary files. Five historical live-data cases and one legacy BTC pickle comparison remain separate from the offline checks.
