"""Evaluate measured km/h or, separately, a proxy derived from annotated trajectories."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import load_config
from ..geometry.calibration import load_calibration
from ..geometry.coordinates import bottom_center
from ..tracking.sort import iou_matrix
from .speed_metrics import speed_metrics


def camera_settings(directory, video, fps, size=None):
    path = Path(directory) / f"{video}.yaml"
    if not path.is_file():
        return None, {}
    config = load_config(path)
    if config.get("camera_id", video) != video or config.get("fps", fps) != fps:
        raise ValueError(f"Camera ID or FPS mismatch in {path}")
    if size and config.get("frame_size", list(size)) != list(size):
        raise ValueError(f"Frame size mismatch in {path}")
    return load_calibration(config), config.get("speed", {})


def trajectory_reference(rows, homography, fps):
    """Centered displacement over ~0.8 s. Never bridge missing annotated frames."""
    points = {}
    half = max(1, round(0.4 * fps))
    reference = {}
    for row in rows:
        frame = row["frame_id"]
        for tid, box in zip(row["track_ids"], row["boxes"]):
            try:
                end = homography.project(bottom_center(box))
            except ValueError:
                continue
            prev, first, history = points.get(tid, (None, frame, {}))
            if prev != frame - 1:
                first, history = frame, {}
            history[frame] = end
            points[tid] = frame, first, history
            if frame - first >= 2 * half:
                start = history.pop(frame - 2 * half)
                reference[frame - half, tid] = np.linalg.norm(end - start) * 3.6 * fps / (2 * half)
    return reference


class SequenceSpeed:
    def __init__(self, camera_dir, fps, truth_csv=None):
        self.camera_dir, self.fps = camera_dir, fps
        self.truth = {} if truth_csv else None
        if truth_csv:
            with open(truth_csv, newline="") as handle:
                for row in csv.DictReader(handle):
                    key = (int(row["frame_id"]), int(row["track_id"]))
                    records = self.truth.setdefault(row["video_id"], {})
                    value = float(row["gt_kmh"])
                    if key in records or not np.isfinite(value) or value < 0:
                        raise ValueError(f"Duplicate or invalid speed observation {row}")
                    records[key] = value
            if not self.truth:
                raise ValueError("No speed measurements in CSV")
        self.expected, self.predicted, self.keys = [], [], []
        self.available = self.estimates = self.tracks = self.calibrated = 0

    def update(self, video, rows, predictions):
        homography, _ = camera_settings(self.camera_dir, video, self.fps)
        self.calibrated += int(homography is not None)
        if self.truth is not None:
            reference = self.truth.get(video, {})
        else:
            reference = trajectory_reference(rows, homography, self.fps) if homography else {}
        for row in rows:
            frame = row["frame_id"]
            records = predictions.get(frame, [])
            self.tracks += len(records)
            self.estimates += sum(r["speed_kmh"] is not None for r in records)
            self.available += sum((frame, tid) in reference for tid in row["track_ids"])
            if not records or not row["boxes"]:
                continue
            iou = iou_matrix(row["boxes"], [r["box"] for r in records])
            same = np.asarray(row["labels"])[:, None] == np.asarray([r["label"] for r in records])[None]
            valid = same & (iou >= 0.5)
            # Match all boxes before looking at speed availability or ID numbers.
            a, b = linear_sum_assignment(np.where(valid, 1 - iou, 1e6))
            for i, j in zip(a, b):
                expected = reference.get((frame, row["track_ids"][i]))
                predicted = records[j]["speed_kmh"]
                if valid[i, j] and expected is not None and predicted is not None:
                    self.keys.append((video, frame, row["track_ids"][i]))
                    self.expected.append(expected)
                    self.predicted.append(predicted)

    def write_pairs(self, path):
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["video_id", "frame_id", "track_id", "reference_kmh", "predicted_kmh"])
            for key, reference, estimate in zip(self.keys, self.expected, self.predicted):
                writer.writerow([*key, reference, estimate])

    def compute(self):
        stats = (
            speed_metrics(self.expected, self.predicted)
            if self.expected
            else dict(mae=None, rmse=None, mape=None, observations=0, mape_observations=0)
        )
        source = "measured_csv" if self.truth is not None else "trajectory_proxy"
        return dict(
            speed_reference=source,
            calibrated_sequences=self.calibrated,
            speed_estimates=self.estimates,
            tracked_boxes=self.tracks,
            speed_references=self.available,
            speed_coverage=len(self.expected) / self.available if self.available else None,
            **{f"speed_{k}": v for k, v in stats.items()},
        )
