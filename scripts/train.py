"""Train selected detectors and save loss and validation curves after each run."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trafficvision.config import load_config
from trafficvision.experiments import TRAIN_RUNS, YOLO_MODELS, expand_runs, weight_dir


def checkpoint_progress(weights, yolo):
    """Return completed epochs and the checkpoint usable for the next epoch."""
    import torch

    for filename in (("last.pt", "resume.pt") if yolo else ("last.pt",)):
        path = weights / filename
        if not path.is_file():
            continue
        # Ultralytics stores model objects in checkpoints from local runs.
        state = torch.load(path, map_location="cpu", weights_only=not yolo)
        epoch = int(state["epoch"])
        if epoch >= 0:
            resumable = not yolo or state.get("optimizer") is not None
            return epoch + 1, path if resumable else None

    if yolo and (weights / "last.pt").is_file():
        # Older Ultralytics final checkpoints have epoch=-1. Their completed
        # epoch numbers are one-based in the adjacent training log.
        history = weights.parent / "results.csv"
        if history.is_file():
            with history.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                reader.fieldnames = [key.strip() for key in reader.fieldnames or []]
                return max((int(float(row["epoch"])) for row in reader), default=0), None
    return 0, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, choices=[*TRAIN_RUNS, "yolo", "all"])
    parser.add_argument("--dry-run", action="store_true", help="Show progress without launching training")
    parser.add_argument("--device", help="Override device selection (default: CUDA if available, else CPU)")
    parser.add_argument("--epochs", type=int, help="Total target epochs, including completed epochs")
    parser.add_argument("--dataset-config", type=Path, help="Override the data source for every run")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    models = expand_runs(TRAIN_RUNS if "all" in args.models else args.models)
    skipped = trained = 0
    for index, name in enumerate(models, 1):
        config = ROOT / "configs/experiments" / f"{TRAIN_RUNS[name]}.yaml"
        settings = load_config(config)
        weights = weight_dir(ROOT, settings)
        target = args.epochs or settings["training"]["epochs"]
        done, checkpoint = checkpoint_progress(weights, settings["model"]["name"] in YOLO_MODELS)
        status = f"[{index}/{len(models)}] {name} ({done}/{target} epoch)"
        if done >= target and (weights / "best.pt").is_file():
            print(f"[SKIP] {status} — đã đủ epoch.", flush=True)
            skipped += 1
            continue
        if done >= target or (checkpoint is None and any(weights.glob("*.pt"))):
            raise SystemExit(f"[ERROR] {status} — thiếu best.pt hoặc checkpoint để resume trong {weights}.")
        cmd = [
            sys.executable,
            ROOT / "scripts/run_trafficvision.py",
            "train",
            "--config",
            config,
        ]
        if args.device:
            cmd.extend(["--device", args.device])
        if checkpoint is not None:
            cmd.extend(["--resume", str(checkpoint)])
            print(f"[RESUME] {status} — {checkpoint.name}", flush=True)
        else:
            print(f"[START] {status}", flush=True)
        if args.epochs:
            cmd.extend(["--epochs", str(args.epochs)])
        if args.dataset_config:
            cmd.extend(["--dataset-config", args.dataset_config.resolve()])
        if not args.dry_run:
            result = subprocess.run(cmd, cwd=ROOT)
            if result.returncode:
                raise SystemExit(f"[ERROR] {name} — train dừng với mã {result.returncode}.")
            print(f"[DONE] {name} — {weights}", flush=True)
            trained += 1
    print(f"[SUMMARY] {len(models)} model, {skipped} bỏ qua, {trained} đã chạy train.", flush=True)


if __name__ == "__main__":
    main()
