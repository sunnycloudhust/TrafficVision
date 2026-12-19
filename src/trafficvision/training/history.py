"""Save epoch history and figures beside each detector's training logs."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def _custom_history(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            metrics = record["metrics"]
            yield {
                "epoch": int(record["epoch"]) + 1,
                "train_loss": record["loss"],
                "lr": record["lr"],
                **{
                    key: json.dumps(value) if isinstance(value, (dict, list)) else value
                    for key, value in metrics.items()
                },
            }


def _yolo_history(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for raw in csv.DictReader(handle):
            row = {key.strip(): value.strip() for key, value in raw.items()}
            row["epoch"] = int(float(row["epoch"]))
            for split in ("train", "val"):
                parts = [
                    float(v) for k, v in row.items() if k.startswith(split + "/") and k.endswith("_loss")
                ]
                if parts:
                    row[f"{split}_loss"] = sum(parts)
            yield row


def _save_chart(path, rows, series, title, ylabel, *, metric=False):
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axis = figure.subplots()
    epochs = [row["epoch"] for row in rows]
    for key, label in series.items():
        if not any(key in row for row in rows):
            continue
        values = [float(row[key]) if row.get(key) not in (None, "") else float("nan") for row in rows]
        if metric:
            values = [value if value >= 0 else float("nan") for value in values]
        axis.plot(epochs, values, marker=".", label=label)
    axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    if metric:
        axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(path, dpi=150)


def save_training_history(output, model_name, *, yolo):
    folder = Path(output) / "train" if yolo else Path(output)
    source = folder / ("results.csv" if yolo else "metrics.jsonl")
    if not source.is_file():
        print(f"No epoch history at {source}. Training plots require the original log.")
        return
    history = _yolo_history(source) if yolo else _custom_history(source)
    # A retry may repeat the last logged epoch after an interrupted checkpoint write.
    by_epoch = {row["epoch"]: row for row in history}
    rows = [by_epoch[epoch] for epoch in sorted(by_epoch)]
    if not rows:
        print(f"No epochs recorded in {source}.")
        return
    metric_keys = (
        ["metrics/mAP50-95(B)", "metrics/mAP50(B)", "metrics/precision(B)", "metrics/recall(B)"]
        if yolo
        else ["map", "map_50", "precision", "recall"]
    )
    metrics = dict(zip(metric_keys, ["mAP50–95", "mAP50", "Precision", "Recall"]))
    with TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)
        with (staging / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = dict.fromkeys(key for row in rows for key in row)
            writer = csv.DictWriter(handle, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        _save_chart(
            staging / "loss.png",
            rows,
            {"train_loss": "Train", "val_loss": "Validation"},
            f"{model_name} · Loss",
            "Loss",
        )
        _save_chart(
            staging / "validation_metrics.png",
            rows,
            metrics,
            f"{model_name} · Validation",
            "Score",
            metric=True,
        )
        for path in staging.iterdir():
            path.replace(folder / path.name)
    print(f"Saved training_history.csv, loss.png and validation_metrics.png in {folder}")
