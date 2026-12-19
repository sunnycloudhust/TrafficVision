"""Compare best checkpoints on the same annotated frames. Always recompute reports."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trafficvision.config import load_config
from trafficvision.registry import TRACKERS

from trafficvision.experiments import COCO_RUNS, EVAL_RUNS, TRAIN_RUNS, expand_runs, weight_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", help="Override device selection (default: CUDA if available, else CPU)")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[*EVAL_RUNS, "yolo", "yolo_coco"],
        help="Default: all available trained runs",
    )
    parser.add_argument("--tracker", choices=TRACKERS, default="bytetrack")
    parser.add_argument("--frames-per-video", type=int, help="Common frame prefix per video, for quick runs")
    parser.add_argument("--speed-gt", type=Path, help="CSV video_id,frame_id,track_id,gt_kmh")
    parser.add_argument("--camera-dir", type=Path, default=ROOT / "configs/cameras")
    parser.add_argument("--dataset-config", type=Path, default=ROOT / "configs/evaluation/ua_detrac.yaml")
    parser.add_argument("--force", action="store_true", help="Compatibility option. Reports always refresh.")
    args = parser.parse_args()
    if args.frames_per_video is not None and args.frames_per_video < 1:
        parser.error("--frames-per-video must be positive")
    cohort = f"first_{args.frames_per_video}" if args.frames_per_video else "full"
    source = "measured" if args.speed_gt else "proxy"
    folder = ROOT / "outputs/evaluation" / args.split / args.tracker / cohort / source
    if args.models and all(n in COCO_RUNS for n in expand_runs(args.models)):
        folder = folder / "coco"
    plans = []
    for name in expand_runs(args.models or TRAIN_RUNS):
        config = ROOT / "configs/experiments" / f"{EVAL_RUNS[name]}.yaml"
        settings = load_config(config)
        model = settings["model"]["name"]
        if name in COCO_RUNS:
            model = COCO_RUNS[name]
            checkpoint = Path(f"{model}.pt" if model != "yolov8" else "yolov8n.pt")
        else:
            checkpoint = weight_dir(ROOT, settings) / "best.pt"
        if name not in COCO_RUNS and not checkpoint.is_file():
            if args.models:
                parser.error(f"Missing checkpoint: {checkpoint}")
            print(f"Skipping {name}: {checkpoint} unavailable", flush=True)
            continue
        plans.append((name, config, model, checkpoint))
    if not plans:
        parser.error("No trained checkpoints found")
    reports = []
    for name, config, model, checkpoint in plans:
        output = folder / f"{name}.csv"
        cmd = [
            sys.executable,
            ROOT / "scripts/run_trafficvision.py",
            "track-dataset",
            "--model",
            model,
            "--config",
            config,
            "--checkpoint",
            checkpoint,
            "--dataset-config",
            args.dataset_config.resolve(),
            "--tracker",
            args.tracker,
            "--split",
            args.split,
            "--camera-dir",
            args.camera_dir.resolve(),
            "--output",
            output,
        ]
        if args.device:
            cmd.extend(["--device", args.device])
        if args.frames_per_video:
            cmd.extend(["--frames-per-video", str(args.frames_per_video)])
        if args.speed_gt:
            cmd.extend(["--speed-gt", args.speed_gt.resolve()])
        subprocess.run(cmd, cwd=ROOT, check=True)
        reports.append(output.with_suffix(".metrics.json"))
    subprocess.run(
        [sys.executable, ROOT / "scripts/compare_runs.py", *reports, "--output", folder / "comparison.csv"],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
