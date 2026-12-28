"""What the search programs share: run Ray jobs with a limit, read finished records, and pick the winner."""
from __future__ import annotations

import json
import math
from typing import Any, Callable, Iterable

Call = tuple[Callable, dict[str, Any], tuple]     # (function, Ray options, arguments)


def run_calls(ray, calls: Iterable[Call], limit: int = 0, report: Callable[[dict[str, Any], int], None] | None = None) -> list[dict[str, Any]]:
    """Run the calls with at most ``limit`` in flight (0: all at once). ``report(row, jobs left)`` is called as each one finishes."""
    queue, pending, results = list(calls), [], []
    while queue or pending:
        while queue and (limit <= 0 or len(pending) < limit):
            function, options, arguments = queue.pop(0)
            pending.append(ray.remote(**options)(function).remote(*arguments))
        done, pending = ray.wait(pending, num_returns=1)
        results.append(ray.get(done[0]))
        if report:
            report(results[-1], len(queue) + len(pending))
    return results


def finished_record(client, bucket: str, key: str) -> dict[str, Any] | None:
    """The JSON record at ``key`` if that run finished without an error, otherwise None."""
    try:
        record = json.loads(client.get_object(Bucket=bucket, Key=key)["Body"].read())
    except Exception:
        return None
    return record if record.get("ok") else None


def read_records(client, bucket: str, prefix: str) -> list[dict[str, Any]]:
    """Every JSON record whose key starts with ``prefix``."""
    return [json.loads(client.get_object(Bucket=bucket, Key=entry["Key"])["Body"].read())
            for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for entry in page.get("Contents", []) if entry["Key"].endswith(".json")]


def best_trial(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Lowest validation objective among completed trials (ties broken by candidate id)."""
    done = [r for r in records if r.get("ok") and r.get("objective") is not None and r["objective"] == r["objective"]]
    if not done:
        raise ValueError("no completed trials to choose a winner from")
    return min(done, key=lambda r: (r["objective"], r["candidate_id"]))


def best_by_mean(scores: dict[int, dict[int, float]], horizons) -> tuple[int, float] | None:
    """scores[candidate][horizon] -> (candidate, mean validation objective) of the best candidate scored at every tuning horizon."""
    complete = {c: sum(v[h] for h in horizons) / len(horizons)
                for c, v in scores.items() if all(h in v and math.isfinite(v[h]) for h in horizons)}
    if not complete:
        return None
    best = min(complete, key=lambda c: (complete[c], c))
    return best, complete[best]
