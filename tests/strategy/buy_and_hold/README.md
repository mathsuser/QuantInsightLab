## Running the Tests

To run the test suite for the buy-and-hold engine, make sure you are in the project root directory (the one containing the `src/` folder). This ensures that the `src` package is discoverable by Python.

```bash
cd /path/to/QuantInsightLab
pytest
```

If you run tests from a subdirectory (e.g., `tests/`), you may encounter `ModuleNotFoundError: No module named 'src'`. Always run `pytest` from the project root, or set the `PYTHONPATH`:

```bash
PYTHONPATH=src pytest
```
# Buy-and-Hold Backtest: Strategy Test Suite

This directory contains comprehensive, contract-driven tests for the buy-and-hold backtest engine and all supporting helpers. The suite is organized as follows:

- `test_buy_and_hold_helpers.py`: Direct, granular unit tests for all helper functions, including:
    - Strategy detection (`detect_return_strategy`)
    - Required column validation (`validate_single_asset_columns`)
    - Return series extraction (`extract_return_series`)
    - Input alignment and error handling for single- and multi-asset cases
    - Edge cases and error paths for all helper logic

- `test_buy_and_hold_single.py`: Explicit, independent tests for all single-asset engine logic, covering:
    - Accumulated, basic, and total return strategies
    - Wealth, principal, accumulated cashflow, and yield calculations
    - Real returns, CPI deflation, and summary/metadata contracts
    - Walkthroughs and error handling for all core engine paths

- `test_buy_and_hold_multi.py`: Explicit, independent tests for all multi-asset engine logic, covering:
    - Multi-asset sleeve and accumulated strategies
    - Portfolio-level wealth, weights, contributions, and yield decomposition
    - Real returns, CPI deflation, and summary/metadata contracts
    - Walkthroughs and decomposition checks for all core engine paths

**Legacy integration tests have been removed.** All tests now target the unified `run_static_backtest` engine, which returns a `BnHVecResult` dataclass object. All result fields should be accessed as attributes (e.g., `result.wealth`, `result.summary`).

All tests pass as of **2025-09-19**.

## Running the Tests

To run all tests in this directory:

```bash
pytest -s
```

To run a specific test file:

```bash
pytest -s test_buy_and_hold_helpers.py
pytest -s test_buy_and_hold_single.py
pytest -s test_buy_and_hold_multi.py
```

### Test Output Options

- `-v` or `--verbose`: Show more detailed test output
- `-s`: Show print statements during test execution
- `-k "pattern"`: Only run tests matching the pattern
- `--pdb`: Drop into debugger on test failures
- `--cov`: Show test coverage (requires pytest-cov)

## Writing New Tests

When adding new tests:
1. Follow the existing pattern in the relevant test file.
2. Use descriptive test names that indicate what's being tested.
3. Add appropriate docstrings explaining the test purpose.
4. Use fixtures for reusable test data.
5. Include assertions that clearly validate the expected behavior.
6. Access all result fields as attributes of the `BnHVecResult` object.

## Recent Changes

- Legacy engine and tests removed; only the unified engine remains.
- All tests now use attribute access for results (`BnHVecResult`).
- Full coverage for single-asset, multi-asset, real returns, and summary/metadata contracts.
- Docstrings and structure modernized for clarity and maintainability.

## Future Enhancements

- Additional edge cases for portfolio construction and performance
- Performance benchmarking tests
- Further expansion of multi-asset and real-returns scenarios