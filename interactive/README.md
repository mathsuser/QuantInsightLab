# interactive — notebook-driven UI and plotting helpers

This package contains small, focused modules used by the project to
produce interactive, notebook-friendly visualisations and light-weight
dashboard components for wealth decomposition and portfolio tracking.

Layout
------
- `wealth_decomposition/`
	- `decomp_plot_engine.py` — plotting helpers and small UI wiring used to
		visualise wealth decomposition outputs produced by
		`src.performance.decompose_returns`.

- `wealth_tracker/`
	- `wealth_plot_engine.py` — single-notebook helper utilities for running
		backtests and rendering standard plots.
	- `wealth_plot_engine_multi.py` — richer, widget-driven notebook UI used
		for interactive multi-strategy comparisons, contribution plots and
		backtest orchestration.

Purpose
-------
The interactive package is intentionally lightweight and designed for use
inside Jupyter/Colab notebooks. It provides:

- Reusable plotting functions that accept the decomposition/backtest
	outputs (DataFrames/dicts) and return Plotly/Matplotlib figures.
- Small widget wiring (ipywidgets) to make it easy to show a default
	visualization and then accept user selections (top-k, contribution
	type, tickers) without rewriting the plotting logic.
- Convenience helpers for running and normalising backtest outputs used by
	the higher-level UI.

Quick start
-----------

1. In a notebook, install the project's requirements and import the helpers:

```python
import pandas as pd
from interactive.wealth_tracker import wealth_plot_engine_multi as engine
from src.performance.backtest import run_decomposition_from_backtests

```
2. Run a backtest / decomposition (example sketch):

- Prepare `rets` (pd.DataFrame of periodic returns) and `strategies` dict.
- Call `run_decomposition_from_backtests(...)` to obtain decomposition and
	wealth DataFrames.
- Pass the decomposition results to the plotting helpers in
	`interactive.wealth_decomposition.decomp_plot_engine` or use the
	notebook UI in `wealth_plot_engine_multi` to render an interactive view.

When to use which module
------------------------
- Use `decomp_plot_engine` when you only need to render figures from an
	already-computed decomposition (deterministic, script-friendly).
- Use `wealth_plot_engine_multi` inside a notebook when you want a
	widget-driven, exploratory session (select tickers, change top-k,
	switch contribution plot types interactively).

Development notes
-----------------
- The interactive modules rely on standard data types (pandas DataFrames,
	Series, dict outputs from backtest/decomposition). Keep inputs aligned
	to avoid silent misalignment in plots.
- Primary dependencies: `pandas`, `numpy`, `plotly`, `matplotlib`,
	`ipywidgets`. See top-level `requirements.txt` for pinned versions.
- Tests: visual outputs are not unit-tested here — prefer small smoke
	tests in notebooks or headless rendering snapshots when refactoring.

Contributing
------------
- Keep plotting helpers pure (accept data and return figures) and put
	widget wiring in the notebook-oriented modules. This keeps plotting
	code easy to reuse in non-interactive contexts.

Contact / Notes
---------------
If you need an example notebook demonstrating the typical workflow (run
backtest -> decompose -> interactive UI), I can add a small demo under
`interactive/notebooks/` and a short usage snippet.
```
