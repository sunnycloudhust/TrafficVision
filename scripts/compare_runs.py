"""Collect actual evaluation reports into a flat comparison CSV."""

import argparse
import csv
import json
from pathlib import Path
import sys


def read_pairs(path):
    with open(path, newline="") as handle:
        for pair in csv.DictReader(handle):
            key = (pair["video_id"], pair["frame_id"], pair["track_id"])
            yield key, float(pair["reference_kmh"]), float(pair["predicted_kmh"])


def compare_speed(rows):
    # Limit error comparison to the same GT observations. Keep coverage and
    # per-model errors as well, so missed detections are visible.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from trafficvision.evaluation.speed_metrics import speed_metrics

    common = None
    for row in rows:
        pairs = {key: reference for key, reference, _ in read_pairs(row["speed_pairs"])}
        if common is None:
            common = pairs
        else:
            common = {k: v for k, v in common.items() if k in pairs and pairs[k] == v}
    for row in rows:
        row["common_speed_observations"] = len(common)
        if common:
            aligned = [(ref, pred) for key, ref, pred in read_pairs(row["speed_pairs"]) if key in common]
            stats = speed_metrics(*zip(*aligned))
            row.update({f"common_speed_{k}": v for k, v in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--output", default="outputs/comparison.csv")
    args = parser.parse_args()
    rows = []
    cohort = None
    for filename in args.reports:
        report = json.loads(Path(filename).read_text())
        signature = tuple(
            report.get(k)
            for k in (
                "split",
                "frames",
                "frame_digest",
                "fps",
                "speed_reference",
                "speed_gt",
                "speed_references",
                "camera_dir",
                "confidence_threshold",
                "ignore_policy",
            )
        )
        if cohort is not None and signature != cohort:
            parser.error(f"Incompatible evaluation cohort or protocol in {filename}")
        cohort = signature
        rows.append(
            {"report": filename, **{k: v for k, v in report.items() if not isinstance(v, (dict, list))}}
        )
    if all(row.get("speed_pairs") for row in rows):
        compare_speed(rows)
    columns = sorted(set().union(*(row.keys() for row in rows)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(output)
