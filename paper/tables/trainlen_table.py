"""Training-length study and STS-PredNet daily-branch study (15-minute POWDER): tables from the stored final records.

Training length (``trainlen-2026-11/d<N>/``): every model retrained at its tuned hyperparameters on the LAST N days of the training
week (N = 2..6); N = 7 is the existing tuned final of the same runner, read from the prefix the study copied its winner from, so the
scoring path and the test range are the same within a model:
  * direct models (``tune_direct``): ``<root>/15min/<band>/<model>/finals/h<h>/seed-N.json``; 7 days = ``direct-tuning/...``; test range
    2026-10-27 20:00 to 11-03 20:00 UTC (the paper's range).
  * rolled-out LSTMs (``tune_fixed``): ``<root>/powder15/<band>/<rep>/<model>/final/seed-N.json``; 7 days = ``tuning/...``; these finals
    are scored on the PRELIMINARY range (to 2026-10-30 18:00 UTC), so they compare across N but not with the paper's rescored numbers
    or with the heuristic rows (which are on the full week, from ``baselines_all_horizons.csv``).
MAE in dB, mean over t+4/12/24 (1, 3, 6 h); mean and sd over seeds; the 7-day row uses the seeds the study ran; ``delta_vs_7d`` is the
per-seed paired difference (N days minus 7 days).

Daily branch (``sts-daily-2026-11/lp<k>/``): map MAE by number of previous days in the period branch, per band and horizon, with the
per-seed paired difference to lp = 0.

    python paper/tables/trainlen_table.py --out-dir paper/results [--baselines paper/results/baselines_all_horizons.csv]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import os
import statistics as st
from pathlib import Path

import pandas as pd

HORIZONS = (4, 12, 24)
DAYS = (2, 3, 4, 5, 6)
BANDS = ("600_800", "2400_2600")
HEURISTICS = (("persistence", "per_horizon", "persistence"), ("mean", "full_lookback", "lookback mean (24 h)"),
              ("mean", "per_horizon", "lookback mean (tuned window)"), ("median", "full_lookback", "lookback median (24 h)"),
              ("median", "per_horizon", "lookback median (tuned window)"))


def s3():
    try:
        from benchmark.storage import spectrum_s3_client

        return spectrum_s3_client()
    except Exception:
        from benchmark.storage import spectrum_s3_client

        return spectrum_s3_client()


def records(client, bucket: str, prefix: str):
    """(key, record) for every JSON record under ``prefix`` that is a final (not weights metadata, winners or summaries)."""
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json") and "/weights/" not in key and ("/finals/" in key or "/final/" in key):
                yield key, json.loads(client.get_object(Bucket=bucket, Key=key)["Body"].read())


def collect_direct(client, bucket, root):
    """{(band, model, seed): {horizon: record}} from a ``tune_direct`` prefix."""
    out: dict[tuple, dict[int, dict]] = {}
    for key, record in records(client, bucket, f"{root}/15min/"):
        parts = key[len(root) + 1:].split("/")                         # 15min/<band>/<model>/finals/h<h>/seed-N.json
        if len(parts) != 6 or parts[3] != "finals" or not record.get("ok"):
            continue
        horizon = int(parts[4][1:])
        if horizon in HORIZONS and f"test_mae_db_t{horizon}" in record:
            out.setdefault((parts[1], parts[2], int(record["seed"])), {})[horizon] = record
    return out


def collect_rolled(client, bucket, root):
    """{(band, model, seed): record} from a ``tune_fixed`` powder15 prefix."""
    out = {}
    for key, record in records(client, bucket, f"{root}/powder15/"):
        parts = key[len(root) + 1:].split("/")                         # powder15/<band>/<rep>/<model>/final/seed-N.json
        if len(parts) == 6 and parts[4] == "final" and record.get("ok") and all(f"test_mae_db_t{h}" in record for h in HORIZONS):
            out[(parts[1], parts[3], int(record["seed"]))] = record
    return out


def cell_direct(by_horizon: dict[int, dict]):
    if set(by_horizon) < set(HORIZONS):
        return None
    costs = [by_horizon[h].get("run_costs") or {} for h in HORIZONS]
    return {**{f"mae_t{h}": by_horizon[h][f"test_mae_db_t{h}"] for h in HORIZONS},
            "epochs": st.mean([c.get("cost_epochs_completed", float("nan")) for c in costs]),
            "objective": st.mean([by_horizon[h].get("objective", float("nan")) for h in HORIZONS]),
            "train_start": by_horizon[HORIZONS[0]].get("train_start")}


def cell_rolled(record: dict):
    return {**{f"mae_t{h}": record[f"test_mae_db_t{h}"] for h in HORIZONS},
            "epochs": (record.get("run_costs") or {}).get("cost_epochs_completed", float("nan")),
            "objective": record.get("objective", float("nan")), "train_start": record.get("train_start")}


def sd(values):
    return st.stdev(values) if len(values) > 1 else float("nan")


def trainlen(client, bucket, root, baselines: Path | None):
    cells: dict[tuple, dict] = {}                                      # (kind, band, model, days, seed) -> cell
    for days in (*DAYS, 7):
        direct_root = f"{root}/d{days}" if days < 7 else "direct-tuning"
        rolled_root = f"{root}/d{days}" if days < 7 else "tuning"
        for (band, model, seed), by_horizon in collect_direct(client, bucket, direct_root).items():
            cell = cell_direct(by_horizon)
            if cell:
                cells[("direct", band, model, days, seed)] = cell
        for (band, model, seed), record in collect_rolled(client, bucket, rolled_root).items():
            cells[("rolled-out", band, model, days, seed)] = cell_rolled(record)
    for cell in cells.values():
        cell["mae_h3"] = st.mean(cell[f"mae_t{h}"] for h in HORIZONS)
    studied = sorted({(kind, band, model) for (kind, band, model, days, _) in cells if days < 7})
    rows = []
    for kind, band, model in studied:
        study_seeds = sorted({seed for (k, b, m, days, seed) in cells if (k, b, m) == (kind, band, model) and days < 7})
        for days in (*DAYS, 7):
            seeds = [s for s in study_seeds if (kind, band, model, days, s) in cells]
            if not seeds:
                continue
            got = [cells[(kind, band, model, days, s)] for s in seeds]
            paired = [cells[(kind, band, model, days, s)]["mae_h3"] - cells[(kind, band, model, 7, s)]["mae_h3"]
                      for s in seeds if (kind, band, model, 7, s) in cells]
            rows.append({"band": band, "kind": kind, "model": model, "train_days": days, "n_seeds": len(seeds),
                         "seeds": " ".join(map(str, seeds)), "mae_h3": st.mean(c["mae_h3"] for c in got),
                         "mae_h3_sd": sd([c["mae_h3"] for c in got]),
                         **{f"mae_t{h}": st.mean(c[f"mae_t{h}"] for c in got) for h in HORIZONS},
                         "delta_vs_7d": st.mean(paired) if paired and days < 7 else (0.0 if days == 7 else float("nan")),
                         "delta_vs_7d_sd": sd(paired) if days < 7 else float("nan"), "n_paired": len(paired) if days < 7 else 0,
                         "epochs_mean": st.mean(c["epochs"] for c in got), "val_objective_mean": st.mean(c["objective"] for c in got),
                         "train_start": got[0]["train_start"] or "2026-10-15T14:34:00Z (full week)",
                         "test_range": "2026-10-27T20:00Z to 2026-11-03T20:00Z" if kind == "direct"
                         else "2026-10-27T20:00Z to 2026-10-30T18:00Z (preliminary)"})
    if baselines and baselines.exists():
        table = pd.read_csv(baselines)
        table = table[(table.resolution == "15min") & table.horizon.isin(HORIZONS)]
        for band in BANDS:
            for family, selection, label in HEURISTICS:
                part = table[(table.band == band) & (table.family == family) & (table.selection == selection)]
                if len(part) == len(HORIZONS):
                    by_h = part.set_index("horizon").mae_db
                    rows.append({"band": band, "kind": "heuristic", "model": label, "train_days": 0, "n_seeds": 0,
                                 "mae_h3": float(by_h.mean()), **{f"mae_t{h}": float(by_h[h]) for h in HORIZONS},
                                 "test_range": "2026-10-27T20:00Z to 2026-11-03T20:00Z"})
    return pd.DataFrame(rows)


def trainlen_text(frame: pd.DataFrame) -> str:
    lines = ["Training-length study, 15-minute POWDER: MAE (dB), mean over t+4/12/24 (1, 3, 6 h), seed mean (sd); N = training days",
             "(the last N days of the training week; 7 = the existing tuned finals, same seeds). Direct models: full test week;",
             "rolled-out LSTMs: preliminary range (to 10-30 18:00), so not comparable with the heuristic rows.", ""]
    for band in BANDS:
        part = frame[frame.band == band]
        lines.append(f"== {band} MHz")
        lines.append(f"{'model':30s} {'seeds':>5s} " + " ".join(f"{'N=' + str(d):>15s}" for d in (*DAYS, 7)) + "   epochs N=2 / 7")
        for (kind, model), group in part[part.kind != "heuristic"].groupby(["kind", "model"], sort=True):
            by_days = group.set_index("train_days")
            texts = []
            for days in (*DAYS, 7):
                if days in by_days.index:
                    row = by_days.loc[days]
                    texts.append(f"{row.mae_h3:.4f} ({row.mae_h3_sd:.4f})" if row.n_seeds > 1 else f"{row.mae_h3:.4f}")
                else:
                    texts.append("-")
            epochs = " / ".join(f"{by_days.loc[d].epochs_mean:.1f}" if d in by_days.index else "-" for d in (2, 7))
            lines.append(f"{model + ' [' + kind + ']':30s} {int(by_days.n_seeds.max()):>5d} " + " ".join(f"{t:>15s}" for t in texts)
                         + f"   {epochs}")
        for _, row in part[part.kind == "heuristic"].iterrows():
            lines.append(f"{row.model:30s} {'':>5s} {row.mae_h3:>15.4f}   (t+4/12/24: {row.mae_t4:.3f} / {row.mae_t12:.3f} / {row.mae_t24:.3f})")
        lines.append("")
    return "\n".join(lines) + "\n"


def sts_daily(client, bucket, root):
    cells, failed = {}, []
    for key, record in records(client, bucket, f"{root}/"):
        parts = key[len(root) + 1:].split("/")                         # lp<k>/powder15_4d/<band>/4d/stsprednet/final/seed-N.json
        if len(parts) != 7 or not parts[0].startswith("lp"):
            continue
        if not record.get("ok"):
            failed.append((parts[0], parts[2], record.get("seed"), (record.get("error") or "")[:120]))
            continue
        cells[(parts[2], int(parts[0][2:]), int(record["seed"]))] = record
    rows = []
    horizons = (4, 12, 24, 48)
    for band in BANDS:
        for lp in sorted({k[1] for k in cells if k[0] == band}):
            seeds = sorted(s for (b, k, s) in cells if (b, k) == (band, lp))
            got = [cells[(band, lp, s)] for s in seeds]
            h3 = [st.mean(r[f"test_mae_db_t{h}"] for h in HORIZONS) for r in got]
            paired = [st.mean(cells[(band, lp, s)][f"test_mae_db_t{h}"] for h in HORIZONS)
                      - st.mean(cells[(band, 0, s)][f"test_mae_db_t{h}"] for h in HORIZONS) for s in seeds if (band, 0, s) in cells]
            rows.append({"band": band, "lp_days": lp, "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds)),
                         "map_mae_h3": st.mean(h3), "map_mae_h3_sd": sd(h3),
                         **{f"map_mae_t{h}": st.mean(r[f"test_mae_db_t{h}"] for r in got) for h in horizons if f"test_mae_db_t{h}" in got[0]},
                         "delta_vs_lp0": st.mean(paired) if paired else float("nan"), "delta_vs_lp0_sd": sd(paired),
                         "n_paired": len(paired), "val_objective_mean": st.mean(r.get("objective", float("nan")) for r in got)})
    return pd.DataFrame(rows), failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", default=os.environ.get("SPECTRUM_S3_BUCKET", "spectrum"))
    parser.add_argument("--trainlen-prefix", default="trainlen-2026-11")
    parser.add_argument("--sts-prefix", default="sts-daily-2026-11")
    parser.add_argument("--baselines", type=Path, default=Path("paper/results/baselines_all_horizons.csv"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    client = s3()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frame = trainlen(client, args.bucket, args.trainlen_prefix, args.baselines)
    frame.to_csv(args.out_dir / "trainlen_15min.csv", index=False)
    text = trainlen_text(frame)
    (args.out_dir / "trainlen_15min.txt").write_text(text)
    print(text)

    sts, failed = sts_daily(client, args.bucket, args.sts_prefix)
    sts.to_csv(args.out_dir / "sts_daily_15min.csv", index=False)
    lines = ["STS-PredNet daily (period) branch, 15-minute 4D, default map: map MAE (dB) by days supplied (lp), seed mean (sd);",
             "h3 = mean over t+4/12/24; delta = per-seed paired difference to lp = 0.", ""]
    if len(sts):
        lines.append(sts.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    else:
        lines.append("no ok records")
    if failed:
        lines += ["", f"failed records: {len(failed)}"] + [f"  {lp} {band} seed {seed}: {error}" for lp, band, seed, error in sorted(failed, key=str)]
    (args.out_dir / "sts_daily_15min.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
