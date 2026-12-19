"""YOLO baseline mapping is explicit: COCO has no UA-DETRAC van class."""

from pathlib import Path
import numpy as np
import torch
from tqdm.auto import tqdm


class YOLODetector:
    def __init__(
        self, weights="yolov8n.pt", device="cpu", confidence=0.05, label_space="auto", image_size=640
    ):
        from ultralytics import YOLO

        if label_space not in ("auto", "coco", "ua_detrac"):
            raise ValueError("YOLO label_space must be auto, coco or ua_detrac")
        self.model = YOLO(str(weights))
        names = self.model.names
        canonical = ["car", "bus", "van", "others"]
        is_ua_detrac = len(names) == 4 and [names.get(i) for i in range(4)] == canonical
        is_coco = all(names.get(i) == name for i, name in {2: "car", 5: "bus", 7: "truck"}.items())
        if label_space == "auto":
            label_space = "ua_detrac" if is_ua_detrac else "coco" if is_coco else "unknown"
        if (
            (label_space == "ua_detrac" and not is_ua_detrac)
            or (label_space == "coco" and not is_coco)
            or label_space == "unknown"
        ):
            raise ValueError(
                "Checkpoint class names differ from configured label_space; verify class mapping"
            )
        self.label_space = label_space
        self.device, self.confidence, self.image_size = device, confidence, image_size
        self.mapping = {2: 1, 5: 2, 7: 4} if label_space == "coco" else {0: 1, 1: 2, 2: 3, 3: 4}

    def predict(self, image):
        rgb = (image.permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
        result = self.model.predict(
            rgb[:, :, ::-1].copy(),
            device=self.device,
            conf=self.confidence,
            imgsz=self.image_size,
            verbose=False,
        )[0].boxes.cpu()
        labels = result.cls.long()
        keep = torch.tensor([int(v) in self.mapping for v in labels], dtype=torch.bool)
        return dict(
            boxes=result.xyxy[keep],
            scores=result.conf[keep],
            labels=torch.tensor([self.mapping[int(v)] for v in labels[keep]], dtype=torch.int64),
        )


YOLOv8Detector = YOLODetector  # Legacy import for existing clients.


def export_yolo_dataset(data_config, destination):
    """Materialize the same canonical splits to runtime, including streamed shards."""
    from ...data.datasets.ua_detrac import build_dataset
    from torchvision.transforms.functional import to_pil_image
    from ...data.transforms import mask_ignored_pixels
    import yaml

    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("YOLO export requires an empty destination to avoid mixing old dataset splits")
    splits = data_config.get("yolo_splits", ["train", "val", "test"])
    if not {"train", "val"} <= set(splits) <= {"train", "val", "test"}:
        raise ValueError("YOLO requires train and val, with optional test")
    for split in splits:
        images_dir, labels_dir = destination / "images" / split, destination / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        stride = {
            "train": data_config.get("yolo_stride", 1),
            "val": data_config.get("validation_stride", 1),
        }.get(split, 1)
        dataset = build_dataset(data_config, split, stride=stride)
        try:
            total = len(dataset)
        except (TypeError, NotImplementedError):
            total = None
        for image, target in tqdm(dataset, total=total, desc=f"Exporting YOLO {split}", unit="image"):
            key = f"{int(target['image_id']):09d}"
            to_pil_image(mask_ignored_pixels(image, target)).save(images_dir / f"{key}.jpg")
            height, width = image.shape[-2:]
            lines = []
            for box, label in zip(target["boxes"], target["labels"]):
                x1, y1, x2, y2 = box.tolist()
                lines.append(
                    f"{int(label)-1} {(x1+x2)/2/width} {(y1+y2)/2/height} {(x2-x1)/width} {(y2-y1)/height}"
                )
            (labels_dir / f"{key}.txt").write_text("\n".join(lines))
    path = destination / "dataset.yaml"
    path.write_text(
        yaml.safe_dump(
            dict(
                path=str(destination),
                train="images/train",
                val="images/val",
                **({"test": "images/test"} if "test" in splits else {}),
                names={0: "car", 1: "bus", 2: "van", 3: "others"},
            )
        )
    )
    return path


def shared_yolo_dataset(data_config, root):
    """Reuse a complete export for every variant with the same manifest and frame selection."""
    import hashlib
    import json
    import tempfile
    import yaml

    manifest = Path(data_config["manifest"]).resolve()
    selection = {
        key: data_config.get(key) for key in ("source", "yolo_stride", "validation_stride", "yolo_splits")
    }
    fingerprint = hashlib.sha256(json.dumps(selection, sort_keys=True).encode())
    with manifest.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            fingerprint.update(block)
    root = Path(root).resolve()
    destination = root / fingerprint.hexdigest()[:20]
    path = destination / "dataset.yaml"
    if path.exists():
        if Path(yaml.safe_load(path.read_text())["path"]) != destination:
            raise ValueError(f"YOLO export moved. Update path in {path} or regenerate it.")
        return path
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        staging = Path(work) / "dataset"
        staged = export_yolo_dataset(data_config, staging)
        metadata = yaml.safe_load(staged.read_text())
        metadata["path"] = str(destination)
        staged.write_text(yaml.safe_dump(metadata))
        staging.rename(destination)
    return path
