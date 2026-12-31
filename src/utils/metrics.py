# Copyright 2026 The StageVLN Authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Aggregate the per-episode records written by ``evaluation.py``.

``result.json`` holds one JSON object per line and per episode. Reported metrics:
NE (navigation error, m), OS (oracle success, %), SR (success rate, %),
SPL (success weighted by path length, %) and, for RxR-CE, nDTW (%).

Unscorable episodes. Habitat reports NE = inf and SPL = NaN when the goal cannot be
reached from the start position on the scene navmesh (infinite geodesic distance). In
RxR-CE val-unseen this happens for 99 of the 3,669 English episodes (all in scene
oLBMNvg9in8), for every agent. Following the protocol used for the paper, these
episodes are excluded by default and the number excluded is reported. With
``count_unscorable_as_failure=True`` they are kept as failures instead (SR = OS = 0,
SPL = 0); NE is then averaged over the episodes with a finite NE.
"""

import json
import math
from collections import defaultdict
from typing import Dict, List, Tuple

PERCENT_METRICS = (("os", "OS"), ("success", "SR"), ("spl", "SPL"), ("ndtw", "nDTW"))


def load_episode_results(path: str) -> Tuple[List[dict], int]:
    """Read episode records; later duplicates of an episode and aggregate lines are ignored."""
    rows, seen, duplicates = [], set(), 0
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            if "scene_id" not in record or "episode_id" not in record:
                continue  # e.g. aggregate lines written by older evaluation scripts
            key = (record["scene_id"], str(record["episode_id"]))
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append(record)
    return rows, duplicates


def is_scorable(row: dict) -> bool:
    return all(
        isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) for key in ("ne", "spl")
    )


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


def summarize(rows: List[dict], count_unscorable_as_failure: bool = False) -> Dict:
    unscorable = [row for row in rows if not is_scorable(row)]
    used = rows if count_unscorable_as_failure else [row for row in rows if is_scorable(row)]
    summary = {
        "episodes_in_file": len(rows),
        "episodes_scored": len(used),
        "unscorable_episodes": len(unscorable),
        "unscorable_handling": "counted as failures" if count_unscorable_as_failure else "excluded",
        "NE": _mean([row["ne"] for row in used if math.isfinite(row["ne"])]),
    }
    for key, name in PERCENT_METRICS:
        values = []
        for row in used:
            if key not in row:
                continue
            value = float(row[key])
            if not math.isfinite(value):
                value = 0.0  # only reachable for SPL of an unscorable episode counted as failure
            values.append(value)
        if values:
            summary[name] = 100.0 * _mean(values)
    summary["mean_steps"] = _mean([row["steps"] for row in used if "steps" in row])
    step_ms = [row["mean_step_ms"] for row in used if "mean_step_ms" in row]
    if step_ms:
        summary["mean_step_ms"] = _mean(step_ms)
    peak = [row["peak_alloc_mb"] for row in used if "peak_alloc_mb" in row]
    if peak:
        summary["max_peak_alloc_gib"] = max(peak) / 1024.0
    return summary


def format_summary(summary: Dict, title: str = "Metrics") -> str:
    lines = [title]
    lines.append(
        f"  episodes: {summary['episodes_scored']} scored / {summary['episodes_in_file']} in file"
        + (f" ({summary['unscorable_episodes']} unscorable, {summary['unscorable_handling']})"
           if summary["unscorable_episodes"] else "")
    )
    cells = [f"NE {summary['NE']:.2f}"]
    for _, name in PERCENT_METRICS:
        if name in summary:
            cells.append(f"{name} {summary[name]:.2f}")
    lines.append("  " + " | ".join(cells))
    extra = [f"mean steps {summary['mean_steps']:.1f}"]
    if "mean_step_ms" in summary:
        extra.append(f"mean step time {summary['mean_step_ms']:.1f} ms")
    if "max_peak_alloc_gib" in summary:
        extra.append(f"peak allocated {summary['max_peak_alloc_gib']:.2f} GiB")
    lines.append("  " + ", ".join(extra))
    return "\n".join(lines)


def group_rows(rows: List[dict], key: str) -> Dict[str, List[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get(key, "unknown"))].append(row)
    return dict(sorted(groups.items()))
