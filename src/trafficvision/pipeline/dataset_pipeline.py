"""Ordered evaluation on local frames or sequential shards."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm
from torchvision.ops import batched_nms

from ..data.datasets.ua_detrac import build_dataset, convert_sample
from ..evaluation.detection_metrics import DetectionMeter
from ..evaluation.sequence_speed import camera_settings
from ..speed.kalman_speed import KalmanSpeedEstimator
from ..visualization.result_exporter import ResultExporter


def track_dataset(
    config,
    split,
    pipeline,
    output,
    fps=25,
    *,
    camera_dir=None,
    frames_per_video=None,
    evaluate_detection=False,
):
    if fps <= 0 or (frames_per_video is not None and frames_per_video < 1):
        raise ValueError("FPS and frame limit must be positive")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source = build_dataset(config["data"], split).source
    meter = DetectionMeter(pipeline.detector) if evaluate_detection else None
    if frames_per_video and hasattr(source, "iter_prefixes"):
        source = source.iter_prefixes(frames_per_video)
    exporter = ResultExporter(output)
    gt_path = output.with_suffix(".gt.jsonl")
    previous_video, previous_frame, seen = None, 0, set()
    frames = missing = 0
    digest = hashlib.sha256()
    empty = dict(boxes=np.empty((0, 4)), scores=np.empty(0), labels=np.empty(0, dtype=int))
    try:
        with gt_path.open("w") as ground_truth:
            for image, record in tqdm(source, desc=f"Tracking {split}", unit="frame"):
                video, frame_id = record["video_id"], record["frame_id"]
                if frames_per_video and frame_id > frames_per_video:
                    continue
                if video != previous_video:
                    if video in seen:
                        raise ValueError("Streaming shards must group each sequence contiguously")
                    seen.add(video)
                    pipeline.tracker.reset()
                    if camera_dir:
                        pipeline.homography, params = camera_settings(camera_dir, video, fps, image.size)
                        pipeline.speed = KalmanSpeedEstimator(**params)
                    pipeline.speed.reset()
                    previous_video, previous_frame = video, 0
                if frame_id <= previous_frame:
                    raise ValueError(f"Unordered frames in {video}")
                # UA-DETRAC omits some spans. Age the tracker without inventing observations.
                for _ in range(previous_frame + 1, frame_id):
                    pipeline.tracker.update(empty)
                    missing += 1
                previous_frame = frame_id
                timestamp = (frame_id - 1) / fps
                tensor, target = convert_sample(image, record)
                bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                if meter is None:
                    results = pipeline.process(tensor, timestamp, bgr)
                else:
                    raw = meter.update(tensor, target)
                    keep = batched_nms(raw["boxes"], raw["scores"], raw["labels"], 0.5)
                    detections = {k: v[keep] for k, v in raw.items()}
                    results = pipeline.process_detections(detections, timestamp, bgr)
                exporter.write(video, frame_id, timestamp, results)
                # Use exactly the same clipped boxes and retained labels as AP.
                row = {k: record[k] for k in ("video_id", "frame_id", "split", "image_id")}
                row.update(
                    {k: target[k].tolist() for k in ("boxes", "labels", "track_ids", "ignored_regions")}
                )
                line = json.dumps(row, sort_keys=True) + "\n"
                digest.update(line.encode())
                ground_truth.write(line)
                frames += 1
    finally:
        exporter.close()
    if not frames:
        raise ValueError("Empty evaluation split")
    return dict(
        **(meter.compute() if meter is not None else {"frames": frames}),
        frame_digest=digest.hexdigest(),
        missing_frames=missing,
        sequences=len(seen),
        predictions=str(output.with_suffix(".csv")),
        ground_truth=str(gt_path),
    )
