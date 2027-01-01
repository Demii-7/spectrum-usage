"""Forecast live spectrum with several models, and show the forecasts next to what the radio then measured on a web page.

    python demo/forecast.py --csv RECORDING/600_800/power_1mhz_avg_per_minute.csv

Follows the CSV that collection/collect_spectrum.py is writing. See demo/README.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO.parent))
from benchmark.checkpoints import load_checkpoint  # noqa: E402
from benchmark.data_sources import impute_array  # noqa: E402
from benchmark.forecasting import autoregressive_rollout  # noqa: E402

MINUTE = timedelta(minutes=1)


@dataclass(frozen=True)
class Task:
    """One of the forecasting tasks of the paper. The lengths are in time steps."""
    name: str                                                            # also the folder of its weights
    minutes: int                                                         # length of a time step
    lookback: int
    horizon: int
    max_gap: int                                                         # longest gap to fill in the model input
    median_steps: dict[int, int]                                         # steps ahead: steps in the lookback median, chosen on the validation data

    @property
    def step(self) -> timedelta:
        return MINUTE * self.minutes


TASKS = [Task("1min", 1, 60, 15, 9, {1: 20, 15: 30}), Task("15min", 15, 96, 12, 16, {1: 3, 4: 3, 12: 2})]
MIN_VALID = 12                                                           # minutes needed for a 15-minute average, as in the training data
MEDIAN = "Lookback median"
MODELS = {                                                               # weights/TASK/<this>.pt
    "1D models": {
        "Linear AR 1D": "1d/linear-ar", "Residual linear AR 1D": "1d/residual-linear-ar",
        "LSTM 1D": "1d/lstm", "Residual LSTM 1D": "1d/residual-lstm"},
    "2D models": {
        "RevIN-MLP": "2d-direct/revin-mlp", "PatchTST": "2d-direct/patchtst", "OFA (GPT-2)": "2d-direct/ofa",
        "Time-LLM (GPT-2)": "2d-direct/time-llm", "TimeRAN": "2d-direct/timeran", "3D-SwinSTB": "2d-direct/3d-swinstb",
        "Autoformer-CSA": "2d/autoformer-csa",
        "Linear AR": "2d/linear-ar", "Residual linear AR": "2d/residual-linear-ar", "LSTM": "2d/lstm", "Residual LSTM": "2d/residual-lstm",
        "LSTM + attention": "2d/lstm-attn", "TCN": "2d/tcn"}}
SLOW = ["TimeRAN", "Time-LLM (GPT-2)"]                                   # seconds per forecast: these skip minutes if they cannot keep up


class Forecaster:
    """The methods to compare for one task. Input: the lookback in dB, (steps, bins). Output: the horizon in dB."""

    def __init__(self, task: Task) -> None:
        self.task = task
        self.models = {}
        for name, file in [pair for group in MODELS.values() for pair in group.items()]:
            path = DEMO / "weights" / task.name / f"{file}.pt"
            if not path.exists():
                print(f"{name}: no weights in {path}, leaving it out")
                continue
            model, saved = load_checkpoint(path, timeran_weights=DEMO / "weights" / "TimeRAN_small.pth")
            mean, std = (np.asarray(saved["normalization"][k], dtype=np.float32) for k in ("mean_dbm", "std_dbm"))
            self.models[name] = (model, mean, std)
            self.frequencies = np.asarray(saved["frequencies_mhz"], dtype=float)
        self.methods = [MEDIAN, *self.models]

    def __call__(self, method: str, window: np.ndarray) -> np.ndarray:
        if method == MEDIAN:
            return self._median(window)
        model, mean, std = self.models[method]
        x = torch.from_numpy((window - mean) / std)[None]                # (1, steps, bins)
        if mean.ndim == 2:                                               # a 1D model: every bin is a sample of its own
            x = x.permute(2, 1, 0)
        with torch.inference_mode():
            y = model(x)
            if y.shape[1] == 1:                                          # a recursive model: feed each step back in
                y = autoregressive_rollout(model, x, self.task.horizon)
            if mean.ndim == 2:
                y = y.permute(2, 1, 0)
        return y[0, :self.task.horizon].numpy() * std + mean

    def _median(self, window: np.ndarray) -> np.ndarray:
        """The tuned lookback median of the paper: each step ahead uses the length chosen for the nearest tuned step, and feeds its forecasts back in."""
        tuned, rolled = self.task.median_steps, {}
        for steps in set(tuned.values()):
            values = torch.from_numpy(window)
            for _ in range(self.task.horizon):
                values = torch.cat([values, values[-steps:].median(dim=0).values[None]])
            rolled[steps] = values[-self.task.horizon:].numpy()
        return np.stack([rolled[tuned[min(tuned, key=lambda t: abs(t - ahead))]][ahead - 1] for ahead in range(1, self.task.horizon + 1)])


class CsvFollower:
    """Returns the rows added to a CSV since the last call. Leaves a half-written last line for the next call."""

    def __init__(self, path: Path, frequencies: np.ndarray) -> None:
        self.path, self.frequencies, self.offset = path, frequencies, 0

    def new_rows(self) -> list[tuple[datetime, np.ndarray]]:
        if not self.path.exists():
            return []
        if self.path.stat().st_size < self.offset:
            raise SystemExit(f"{self.path} was replaced by a shorter file. Restart the demo.")
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        data = data[:data.rfind(b"\n") + 1]
        lines = data.decode().splitlines()
        if self.offset == 0 and lines:
            header = np.asarray([float(x) for x in lines.pop(0).split(",")[1:]])
            if header.shape != self.frequencies.shape or not np.allclose(header, self.frequencies):
                raise SystemExit(f"{self.path} has different frequencies from the models "
                                 f"({self.frequencies[0]:.1f} to {self.frequencies[-1]:.1f} MHz).")
        self.offset += len(data)
        rows = []
        for line in lines:
            stamp, *cells = line.split(",")
            minute = datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(timezone.utc).replace(second=0, microsecond=0)
            rows.append((minute, np.asarray([float(c) if c else np.nan for c in cells], dtype=np.float32)))
        return rows


class BlockAverage:
    """Turns minutes into 15-minute averages the way the training data was made: the mean of the linear power, blank if minutes are missing."""

    def __init__(self, minutes: int) -> None:
        self.minutes, self.start, self.rows, self.done = minutes, None, {}, None

    def add(self, minute: datetime, row: np.ndarray) -> list[tuple[datetime, np.ndarray]]:
        """Returns the blocks that are complete now: at the last minute of a block, or later if that minute is missing."""
        start = minute - MINUTE * (minute.minute % self.minutes)
        blocks = []
        if self.rows and start != self.start:
            blocks.append(self._finish())
        if start != self.done:
            self.start, self.rows[minute] = start, row
            if minute == start + MINUTE * (self.minutes - 1):
                blocks.append(self._finish())
        return blocks

    def _finish(self) -> tuple[datetime, np.ndarray]:
        power = 10 ** (np.stack(list(self.rows.values())).astype(np.float64) / 10)
        valid = np.isfinite(power).sum(axis=0)
        mean = np.nansum(power, axis=0) / np.maximum(valid, 1)
        self.rows, self.done = {}, self.start
        return self.start, np.where(valid >= MIN_VALID, 10 * np.log10(np.where(valid > 0, mean, 1)), np.nan).astype(np.float32)


SLOW_TURN = threading.Lock()                                             # one slow model at a time, to leave the CPU to the radio


class LiveForecast:
    """The measured time steps of one task, and the forecasts made after each one. Forecasts are also saved, so that a restart does not repeat them."""

    def __init__(self, forecaster: Forecaster, site: str, folder: Path) -> None:
        self.forecaster, self.task, self.site, self.folder = forecaster, forecaster.task, site, folder
        self.measured: dict[datetime, np.ndarray] = {}
        self.forecasts: dict[datetime, dict[str, np.ndarray]] = {}       # by the last time step that the forecast saw
        self.latest: datetime | None = None
        self.arrived = time.time()
        self.fast = [m for m in forecaster.methods if m not in SLOW]
        self.slow = [m for m in forecaster.methods if m in SLOW]
        self.lock = threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)
        if self.slow:
            threading.Thread(target=self._run_slow, daemon=True).start()

    def add(self, minute: datetime, row: np.ndarray) -> None:
        if self.latest is None and not np.isfinite(row).any():           # the recording started late in a 15-minute block
            return
        if self.latest is not None and minute <= self.latest:
            return
        self.measured[minute] = row
        window = self._window(minute)
        if window is not None:
            self.forecasts[minute] = self._load(minute)
            self._forecast(minute, window, self.fast)
        self.latest, self.arrived = minute, time.time()                  # last: the page asks for data when this changes

    def _window(self, last: datetime) -> np.ndarray | None:
        """The model input ending at `last`, or None if there are too few time steps or a gap is too long to fill."""
        if last - self.task.step * (self.task.lookback - 1) < min(self.measured):
            return None
        blank = np.full(len(self.forecaster.frequencies), np.nan, dtype=np.float32)
        window = np.stack([self.measured.get(last - self.task.step * back, blank) for back in range(self.task.lookback - 1, -1, -1)])
        window = impute_array(window, self.task.max_gap)                 # the same gap filling as in training
        return window if np.isfinite(window).all() else None

    def _path(self, minute: datetime) -> Path:
        return self.folder / f"{minute:%Y%m%dT%H%MZ}.npz"

    def _load(self, minute: datetime) -> dict[str, np.ndarray]:
        path = self._path(minute)
        saved = dict(np.load(path)) if path.exists() else {}
        return {m: saved[m] for m in self.forecaster.models if m in saved}     # the median is quick to repeat

    def _forecast(self, minute: datetime, window: np.ndarray, methods: list[str]) -> None:
        """Add the forecasts of `methods` that are missing for this minute, and save them."""
        missing = [m for m in methods if m not in self.forecasts[minute]]
        made = {m: self.forecaster(m, window).astype(np.float32) for m in missing}
        if not made:
            return
        with self.lock:                                                  # the slow methods run in their own thread
            self.forecasts[minute] = {**self.forecasts[minute], **made}
            partial = self._path(minute).with_suffix(".tmp")
            with open(partial, "wb") as f:
                np.savez(f, **self.forecasts[minute])
            partial.replace(self._path(minute))

    def _run_slow(self) -> None:
        """Run each slow method on the newest time step, over and over."""
        while True:
            for method in self.slow:
                with SLOW_TURN:
                    minute = self.latest
                    if minute in self.forecasts and time.time() - self.arrived < 60 * self.task.minutes:
                        self._forecast(minute, self._window(minute), [method])
            time.sleep(1)

    def status(self) -> dict:
        latest = self.latest
        status = {"site": self.site, "methods": self.forecaster.methods,
                  "groups": {g: [m for m in names if m in self.forecaster.models] for g, names in MODELS.items()},
                  "frequencies": self.forecaster.frequencies.tolist(),
                  "lookback": self.task.lookback, "horizon": self.task.horizon, "step": self.task.minutes, "latest": latest and latest.isoformat()}
        if latest is not None:
            first = min(list(self.measured))
            status.update(seconds_since_row=time.time() - self.arrived, steps=int((latest - first) / self.task.step) + 1,
                          spectrum=_numbers(self.measured[latest]), forecasting=latest in self.forecasts)
        return status

    def waterfall(self, steps: int) -> bytes:
        """The last `steps` in every bin, oldest first, as little-endian int16 in units of 0.01 dB. -32768 means missing."""
        latest = self.latest
        blank = np.full(len(self.forecaster.frequencies), np.nan, dtype=np.float32)
        rows = np.stack([self.measured.get(latest - self.task.step * back, blank) for back in range(steps - 1, -1, -1)])
        return np.where(np.isfinite(rows), np.round(np.nan_to_num(rows) * 100), -32768).astype("<i2").tobytes()

    def series(self, first: int, last: int, lead: int, steps: int) -> dict:
        """The average in dB over bins `first` to `last`: the last `steps` measured, what each method forecast for them `lead` steps
        earlier, and the newest forecast."""
        latest, band = self.latest, slice(first, last + 1)
        step = self.task.step
        times = [latest - step * back for back in range(steps - 1, -1, -1)]
        measured = [self.measured[t][band].mean() if t in self.measured else np.nan for t in times]
        earlier, newest = {}, {}
        for method in self.forecaster.methods:
            made = [self.forecasts.get(t - step * lead, {}).get(method) for t in times]
            earlier[method] = [np.nan if f is None else f[lead - 1, band].mean() for f in made]
            for age in range(self.task.horizon):                         # the newest forecast of a slow method can be some steps old
                forecast = self.forecasts.get(latest - step * age, {}).get(method)
                if forecast is not None:
                    newest[method] = np.append(forecast[age:, band].mean(axis=1), [np.nan] * age)
                    break
        return {"latest": latest.isoformat(), "measured": _numbers(measured), "earlier": {m: _numbers(v) for m, v in earlier.items()},
                "next": {m: _numbers(v) for m, v in newest.items()}}


def _numbers(values) -> list[float | None]:
    return [round(float(v), 2) if np.isfinite(v) else None for v in values]


def serve(tasks: dict[str, LiveForecast], host: str, port: int) -> None:
    def respond(url) -> tuple[bytes, str] | None:
        if url.path == "/":
            return (DEMO / "page.html").read_bytes(), "text/html; charset=utf-8"
        text = {k: v[0] for k, v in parse_qs(url.query).items()}
        live = tasks[text.pop("task", TASKS[0].name)]
        if url.path == "/status":
            return json.dumps(live.status()).encode(), "application/json"
        if url.path in ("/series", "/waterfall") and live.latest is not None:
            query = {k: int(v) for k, v in text.items()}
            steps = query["steps"]
            if not 1 <= steps <= 31 * 24 * 60:
                return None
            if url.path == "/waterfall":
                return live.waterfall(steps), "application/octet-stream"
            first, last, lead = query["first"], query["last"], query["lead"]
            if 0 <= first <= last < len(live.forecaster.frequencies) and 1 <= lead <= live.task.horizon:
                return json.dumps(live.series(first, last, lead, steps)).encode(), "application/json"
        return None

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            try:
                answer = respond(urlparse(self.path))
            except (KeyError, ValueError):
                answer = None
            if answer is None:
                self.send_error(404)
                return
            body, kind = answer
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    threading.Thread(target=ThreadingHTTPServer((host, port), Handler).serve_forever, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True, help="the per-minute CSV to follow; it does not have to exist yet")
    parser.add_argument("--site", default="", help="name to show on the page")
    parser.add_argument("--host", default="127.0.0.1", help="the default accepts connections from this machine only")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    torch.set_num_threads(2)                                             # leave the other cores to the radio
    tasks = {t.name: LiveForecast(Forecaster(t), args.site, args.csv.parent / f"forecasts-{t.name}") for t in TASKS}
    follower = CsvFollower(args.csv, tasks["1min"].forecaster.frequencies)
    average = BlockAverage(tasks["15min"].task.minutes)
    serve(tasks, args.host, args.port)
    print(f"Following {args.csv}\nOpen http://localhost:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            for minute, row in follower.new_rows():
                tasks["1min"].add(minute, row)
                for block in average.add(minute, row):
                    tasks["15min"].add(*block)
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
