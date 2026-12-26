"""Partition an explicit pair of offline snapshots. Indices count months, end exclusive."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[2] / "data/mvo_data"


def check_frame(frame):
    if (not isinstance(frame.index, pd.DatetimeIndex) or frame.empty or frame.index.hasnans
            or not frame.index.is_unique or not frame.index.is_monotonic_increasing
            or not frame.columns.is_unique or not np.isfinite(frame.to_numpy()).all()):
        raise ValueError("Expected finite data with distinct columns and unique ordered dates")


def load_snapshot(root, universe, vintage, freq):
    if not re.fullmatch(r"[\w-]+", universe) or not re.fullmatch(r"\d{8}", vintage):
        raise ValueError("Specify a universe and YYYYMMDD snapshot")
    folder = Path(root) / f"{universe}_{freq}_{vintage}"
    meta = json.loads((folder / "metadata.json").read_text())
    if (meta["universe"], meta["rebalancing_frequency"], meta["created_date"]) != (universe, freq, vintage):
        raise ValueError(f"Snapshot metadata mismatch in {folder}")
    files = [folder / name for name in ("factors.pkl", "fama_french_factors.pkl")
             if (folder / name).is_file()]
    if len(files) != 1:
        raise ValueError(f"Expected one factor file in {folder}")
    returns, factors = pd.read_pickle(folder / "returns.pkl"), pd.read_pickle(files[0])
    check_frame(returns)
    check_frame(factors)
    if not returns.index.equals(factors.index) or "RF" not in factors:
        raise ValueError(f"Unmatched return and factor dates or missing RF in {folder}")
    return returns, factors


def partition(monthly, daily, *, start=0, train_end=60, val_end=72, min_window=60,
              date_min=None, date_max=None, benchmark=None):
    r, f = monthly
    d, df = daily
    for frame in (r, f, d, df):
        check_frame(frame)
    if not r.index.equals(f.index) or not d.index.equals(df.index):
        raise ValueError("Unmatched returns and factors")
    if set(r) != set(d) or set(f) != set(df) or "RF" not in f:
        raise ValueError("Frequency schemas differ or RF missing")
    # Select whole economic months using monthly labels, never daily row offsets.
    r = r.loc[date_min:date_max]
    months = r.index.to_period("M")
    if r.empty or not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Expected consecutive unique monthly observations")
    if not (0 <= start < train_end < val_end < len(r) and min_window > 0
            and train_end - start >= max(12, min_window)):
        raise ValueError("Invalid calibration, validation or OOS boundaries")
    if benchmark:
        r = r.drop(columns=benchmark)
    selected = r.iloc[start:start+12].ne(0).any()
    r = r.loc[:, selected]
    if r.empty:
        raise ValueError("No active assets")
    f = f.loc[r.index]
    periods = d.index.to_period("M")
    groups = {"full_history": slice(None), "train": slice(start, train_end),
              "validation": slice(train_end, val_end), "oos": slice(val_end, None)}
    frames = {}
    for name, rows in groups.items():
        target = months[rows]
        days = d.loc[periods.isin(target), r.columns]
        if not days.index.to_period("M").unique().equals(target):
            raise ValueError(f"Missing daily coverage for {name}")
        for suffix, returns, factors in [
            ("", r.iloc[rows], f.iloc[rows]),
            ("_daily", days, df.loc[days.index, f.columns]),
        ]:
            frames[name + "_returns" + suffix] = returns
            frames[name + "_factors" + suffix] = factors
            frames[name + "_excess_returns" + suffix] = returns.sub(factors.RF, axis=0)
    return frames


def split_snapshot(universe, vintage, *, root=DATA, **options):
    pair = [load_snapshot(root, universe, vintage, freq) for freq in ("monthly", "daily")]
    return partition(*pair, **options)


def save_splits(frames, output, universe, vintage):
    # Only a completed export has a metadata file. Never reuse an output directory.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"universe": universe, "vintage": vintage, "frames": {},
                "split_indices": {}, "date_ranges": {}, "columns": {}, "n_periods": {}}
    monthly_dates = frames["full_history_returns"].index
    for group in ("train", "validation", "oos"):
        panel = frames[group + "_returns"]
        first = int(monthly_dates.get_loc(panel.index[0]))
        metadata["split_indices"][group] = {"start": first, "end": first + len(panel)}
        metadata["date_ranges"][group] = [str(panel.index[0]), str(panel.index[-1])]
        metadata["columns"][group] = list(panel)
        metadata["n_periods"][group] = len(panel)
    for name, frame in frames.items():
        frame.to_pickle(output / (name + ".pkl"))
        metadata["frames"][name] = {"start": str(frame.index[0]), "end": str(frame.index[-1]),
                                    "rows": len(frame), "columns": list(frame)}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", required=True)
    parser.add_argument("--snapshot", required=True, help="YYYYMMDD of both snapshots")
    parser.add_argument("--input-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory")
    parser.add_argument("--date-min")
    parser.add_argument("--date-max")
    parser.add_argument("--benchmark")
    parser.add_argument("--train-start", type=int, default=0)
    parser.add_argument("--train-months", type=int)
    parser.add_argument("--train-end", type=int)
    parser.add_argument("--validation-months", type=int)
    parser.add_argument("--val-start", type=int)
    parser.add_argument("--val-end", type=int)
    parser.add_argument("--oos-start", type=int)
    parser.add_argument("--min-rolling-window", type=int, default=60)
    args = parser.parse_args()
    def boundary(start, end, length, default):
        if end is None:
            return start + (default if length is None else length)
        if length is not None and end != start + length:
            parser.error("Duration and boundary disagree")
        return end
    train_end = boundary(args.train_start, args.train_end, args.train_months, 60)
    val_end = boundary(train_end, args.val_end, args.validation_months, 12)
    if args.val_start not in (None, train_end) or args.oos_start not in (None, val_end):
        parser.error("Partitions must be consecutive and disjoint")
    frames = split_snapshot(args.universe, args.snapshot, root=args.input_dir,
                            start=args.train_start, train_end=train_end, val_end=val_end,
                            min_window=args.min_rolling_window, date_min=args.date_min,
                            date_max=args.date_max, benchmark=args.benchmark)
    save_splits(frames, args.output_dir, args.universe, args.snapshot)


if __name__ == "__main__":
    main()
