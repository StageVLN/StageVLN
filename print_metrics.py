#!/usr/bin/env python3
# Copyright 2026 The StageVLN Authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Print R2R-CE / RxR-CE metrics from one or more evaluation result.json files.

Example:
    python print_metrics.py results/stagevln_rxr_val_unseen/result.json --by-language
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from utils.metrics import format_summary, group_rows, load_episode_results, summarize  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_paths", nargs="+", help="result.json file(s); several files are merged.")
    parser.add_argument("--by-scene", action="store_true", help="Also print metrics per scene.")
    parser.add_argument("--by-language", action="store_true", help="Also print metrics per RxR language.")
    parser.add_argument(
        "--count-unscorable-as-failure",
        action="store_true",
        help="Keep episodes with an unreachable goal (NE=inf, SPL=NaN) as failures instead of excluding them.",
    )
    parser.add_argument("--json", action="store_true", help="Print the overall summary as JSON.")
    args = parser.parse_args()

    rows, duplicates = [], 0
    seen = set()
    for path in args.result_paths:
        file_rows, file_duplicates = load_episode_results(path)
        duplicates += file_duplicates
        for row in file_rows:
            key = (row["scene_id"], str(row["episode_id"]))
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append(row)
    if not rows:
        sys.exit("No episode records found.")
    if duplicates:
        print(f"Note: ignored {duplicates} duplicate episode record(s).", file=sys.stderr)

    summary = summarize(rows, args.count_unscorable_as_failure)
    if args.json:
        print(json.dumps(summary, indent=2))
        return
    print(format_summary(summary, title="Overall"))
    for flag, key, label in ((args.by_language, "language", "Language"), (args.by_scene, "scene_id", "Scene")):
        if not flag:
            continue
        for name, group in group_rows(rows, key).items():
            print(format_summary(summarize(group, args.count_unscorable_as_failure), title=f"{label} {name}"))


if __name__ == "__main__":
    main()
