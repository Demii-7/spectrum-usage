#!/usr/bin/env python3
"""Per-bin lag-96 autocorrelation (24 h at 15 minutes) and daily-profile R^2 on the October 15-minute TRAINING run
(data/powder15/<node>/20261015T1434Z/<band>/power_15min.csv) of the four core receivers, both bands.

``daily_profile_r2`` is the cross-validated,
leave-one-day-out share of variance explained by the time-of-day profile; 96 steps per day. Output: one row per band, receiver, bin
(columns ``acf_lag96``, ``daily_profile_r2``, ``n_valid``) and a summary per band and receiver.

    python paper/tables/forecastability_oct15_train.py --out paper/results/forecastability_oct15_train.csv [--upload]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


NODES = ("humanities-nuc1", "madsen-nuc1", "moran-nuc1", "sagepoint-nuc1")
RUN = "20261015T1434Z"
BANDS = ("600_800", "2400_2600")
STEPS_PER_DAY = 96


def read_trace(path: Path, step_minutes: int = 1, time_format: str | None = None) -> pd.DataFrame:
    """CSV (first column = time) -> frame indexed by a regular grid of ``step_minutes`` with NaN for missing steps."""
    frame = pd.read_csv(path)
    stamps = pd.to_datetime(frame.iloc[:, 0], utc=True, format=time_format).dt.floor(f"{step_minutes}min")
    data = frame.iloc[:, 1:].astype(float)
    data.index = stamps
    data = data[~data.index.duplicated(keep="first")].sort_index()
    return data.reindex(pd.date_range(data.index[0], data.index[-1], freq=f"{step_minutes}min"))


def autocorrelation(values: np.ndarray, lag: int) -> np.ndarray:
    """Per-bin Pearson correlation between x[t] and x[t+lag] over steps where both are finite."""
    if lag >= len(values) - 10:
        return np.full(values.shape[1], np.nan)
    a, b = values[:-lag], values[lag:]
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(mask, a, np.nan), np.where(mask, b, np.nan)
    with np.errstate(all="ignore"):
        da, db = a - np.nanmean(a, axis=0), b - np.nanmean(b, axis=0)
        return np.nansum(da * db, axis=0) / np.sqrt(np.nansum(da ** 2, axis=0) * np.nansum(db ** 2, axis=0))


def daily_profile_r2(blocks: pd.DataFrame, steps_per_day: int) -> np.ndarray:
    """Cross-validated share of each bin's variance explained by its mean time-of-day profile.

    Each sample is predicted from the same time of day on the OTHER days (leave-one-day-out), so noise scores about 0
    (or slightly negative) instead of the overfit value a profile fitted on few days would give.
    """
    slot = np.asarray((blocks.index.hour * 60 + blocks.index.minute) // (1440 // steps_per_day))
    values = blocks.to_numpy(dtype=float)
    frame = pd.DataFrame(values)
    total = frame.groupby(slot).transform("sum").to_numpy()
    count = frame.notna().groupby(slot).transform("sum").to_numpy()
    with np.errstate(all="ignore"):
        loo = (total - np.nan_to_num(values)) / (count - 1)
        loo = np.where(count > 1, loo, np.nan)
        variance = np.nanvar(values, axis=0)
        return np.where(variance > 0, 1.0 - np.nanmean((values - loo) ** 2, axis=0) / variance, np.nan)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--out", default="paper/results/forecastability_oct15_train.csv")
    p.add_argument("--upload", action="store_true")
    a = p.parse_args()
    rows = []
    for band in BANDS:
        for node in NODES:
            path = Path(a.root) / "data/powder15" / node / RUN / band / "power_15min.csv"
            frame = read_trace(path, step_minutes=15)
            values = frame.to_numpy(dtype=float)
            acf = autocorrelation(values, STEPS_PER_DAY)
            r2 = daily_profile_r2(frame, STEPS_PER_DAY)
            valid = np.isfinite(values).sum(axis=0)
            for i, column in enumerate(frame.columns):
                rows.append({"band": band, "receiver": node.split("-")[0], "bin": i, "bin_label": column, "acf_lag96": float(acf[i]),
                             "daily_profile_r2": float(r2[i]), "n_valid": int(valid[i]), "n_steps": len(frame),
                             "first_time": str(frame.index[0]), "last_time": str(frame.index[-1])})
    table = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    summary = table.groupby(["band", "receiver"]).agg(acf_mean=("acf_lag96", "mean"), acf_median=("acf_lag96", "median"),
                                                      r2_mean=("daily_profile_r2", "mean"), r2_median=("daily_profile_r2", "median"),
                                                      n_bins=("bin", "count"), n_steps=("n_steps", "first"),
                                                      first_time=("first_time", "first"), last_time=("last_time", "first")).reset_index()
    pooled = table.groupby("band").agg(acf_mean=("acf_lag96", "mean"), acf_median=("acf_lag96", "median"),
                                       r2_mean=("daily_profile_r2", "mean"), r2_median=("daily_profile_r2", "median")).reset_index()
    summary_path = str(Path(a.out).with_name(Path(a.out).stem + "_summary.csv"))
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(pooled.to_string(index=False))
    if a.upload:
        sys.path.insert(0, ".")
        from benchmark.storage import spectrum_s3_client
        c = spectrum_s3_client()
        for f in (a.out, summary_path):
            c.put_object(Bucket="spectrum", Key="analysis-outputs/" + Path(f).name, Body=open(f, "rb").read())
            print("uploaded", f)


if __name__ == "__main__":
    main()
