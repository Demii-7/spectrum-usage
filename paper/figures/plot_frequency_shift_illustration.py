#!/usr/bin/env python3
"""Illustrate the frozen-input frequency ablation of Section 5.3: one week at one receiver, real and with the
bins outside one region replaced by the same bins 24 or 36 hours earlier (experiments/src/frequency_shift.py).

Raw power spectrograms in the style of plot_spectral_context_ablation.py. Plotting only: no model is run.

    python paper/figures/plot_frequency_shift_illustration.py \
        --input data/powder15/madsen-nuc1/20261025T1355Z/600_800/power_15min.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "collection")]

from spectrogram_colormap import ensure_minimum_db_span
from experiments.src.frequency_shift import band_frequencies, region_mask, shift_other_bins

FS = 7  # as in the other figures of the paper (plot_horizon_mae_october.py)
PANELS = (("Real", 0), ("Other bins shifted 24h earlier", 96), ("Other bins shifted 36h earlier", 144))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="15-minute power CSV of one receiver and band")
    parser.add_argument("--band", default="600_800")
    parser.add_argument("--regions", type=Path, default=ROOT / "paper" / "results" / "plan_regions_600_800.csv")
    parser.add_argument("--region", default="R3")
    parser.add_argument("--origin", default="2026-11-03T20:00Z", help="forecast origin (end of the input window)")
    parser.add_argument("--hours", type=int, default=168, help="hours shown before the origin (the model input is the last 24)")
    parser.add_argument("--output", type=Path, default=ROOT / "paper" / "results" / "figures" / "frequency_shift_illustration.pdf")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = pd.read_csv(args.input)
    times = pd.to_datetime(frame.pop(frame.columns[0]), utc=True)
    values = frame.to_numpy(dtype=np.float64)
    frequencies = band_frequencies(args.band, values.shape[1])
    regions = pd.read_csv(args.regions).set_index("band_id")
    low, high = float(regions.loc[args.region, "start_mhz"]), float(regions.loc[args.region, "end_mhz"])
    in_region = region_mask(frequencies, low, high)

    end = int(np.argmin(np.abs((times - pd.Timestamp(args.origin)).dt.total_seconds().to_numpy())))
    start = end - args.hours * 4
    if start < max(shift for _, shift in PANELS):
        raise ValueError("the origin is too early: the shifted window would wrap around the series")
    shown = {shift: shift_other_bins(values, in_region, shift)[start:end] for _, shift in PANELS}
    vmin, vmax = ensure_minimum_db_span(*np.percentile(shown[0], [1, 99]))
    window_times = pd.DatetimeIndex(times.iloc[start:end])
    extent = [mdates.date2num(window_times[0].to_pydatetime()), mdates.date2num(window_times[-1].to_pydatetime()),
              frequencies[0] - 0.5, frequencies[-1] + 0.5]

    plt.rcParams.update({"font.size": FS})
    figure, axes = plt.subplots(1, 3, figsize=(4.8, 1.45), sharex=True, sharey=True, constrained_layout=True)
    image = None
    for axis, (title, shift) in zip(axes, PANELS):
        image = axis.imshow(shown[shift].T, origin="lower", aspect="auto", extent=extent, interpolation="nearest",
                            cmap="viridis", vmin=vmin, vmax=vmax)
        for edge in (low - 0.5, high + 0.5):
            axis.axhline(edge, color="white", linewidth=0.5, linestyle=(0, (3, 2)))
        axis.set_title(title, fontsize=FS - 2)
        axis.set_xticks([])
        axis.tick_params(length=2, labelsize=FS - 1)
    axes[0].set_ylabel("Frequency (MHz)", fontsize=FS - 1)
    colorbar = figure.colorbar(image, ax=axes, pad=0.02, shrink=0.92)
    colorbar.set_label("Power (dB)", fontsize=FS - 1)
    colorbar.ax.tick_params(length=2, labelsize=FS - 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output)
    figure.savefig(args.output.with_suffix(".png"), dpi=300)
    plt.close(figure)
    print(f"wrote {args.output} (window {times.iloc[start]} to {times.iloc[end]}, region {low:g}-{high:g} MHz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
