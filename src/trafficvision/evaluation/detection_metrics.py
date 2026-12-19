"""COCO-style AP and score-thresholded class-aware precision/recall at IoU .5."""

import time
import torch
from tqdm.auto import tqdm
from torchvision.ops import box_iou
from ..data.ignore import centers_in_regions


def filter_ignored(prediction, target):
    ignored = centers_in_regions(prediction["boxes"], target.get("ignored_regions", torch.empty((0, 4))))
    # A prediction matching a labeled positive takes precedence over ignore regions.
    if len(target["boxes"]) and len(prediction["boxes"]):
        same_class = prediction["labels"][:, None] == target["labels"][None]
        positive = ((box_iou(prediction["boxes"], target["boxes"]) >= 0.5) & same_class).any(1)
        ignored &= ~positive
    return {k: v[~ignored] for k, v in prediction.items()}


def precision_counts(pred, target, threshold=0.25):
    used, tp, fp = set(), 0, 0
    for index in pred["scores"].argsort(descending=True).tolist():
        if pred["scores"][index] < threshold:
            continue
        candidates = [
            j
            for j in range(len(target["boxes"]))
            if j not in used and target["labels"][j] == pred["labels"][index]
        ]
        if candidates:
            ious = box_iou(pred["boxes"][index : index + 1], target["boxes"][candidates])[0]
            best = int(ious.argmax())
            if ious[best] >= 0.5:
                used.add(candidates[best])
                tp += 1
                continue
        fp += 1
    return tp, fp, len(target["boxes"]) - tp


class DetectionMeter:
    """One inference per frame, shared by standalone AP and the tracking benchmark."""

    def __init__(self, detector, confidence=0.25):
        from torchmetrics.detection.mean_ap import MeanAveragePrecision

        self.detector = detector
        self.confidence = confidence
        self.metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
        self.tp = self.fp = self.fn = self.frames = 0
        self.duration = 0.0
        device = torch.device(getattr(detector, "device", "cpu"))
        self.cuda = device if device.type == "cuda" else None
        if self.cuda is not None:
            torch.cuda.reset_peak_memory_stats(self.cuda)

    @torch.inference_mode()
    def update(self, image, target):
        if self.cuda is not None:
            torch.cuda.synchronize(self.cuda)
        start = time.perf_counter()
        raw = self.detector.predict(image)
        if self.cuda is not None:
            torch.cuda.synchronize(self.cuda)
        self.duration += time.perf_counter() - start
        prediction = filter_ignored(raw, target)
        truth = {k: target[k] for k in ("boxes", "labels", "area", "iscrowd")}
        self.metric.update([prediction], [truth])
        a, b, c = precision_counts(prediction, target, self.confidence)
        self.tp += a
        self.fp += b
        self.fn += c
        self.frames += 1
        # Tracking must not see the evaluator's ground-truth-dependent ignore filter.
        return raw

    def compute(self):
        frames, duration, detector = self.frames, self.duration, self.detector
        tp, fp, fn = self.tp, self.fp, self.fn
        if not frames:
            raise ValueError("Cannot evaluate an empty dataset")
        result = {k: v.tolist() for k, v in self.metric.compute().items()}
        result.update(
            precision=tp / max(tp + fp, 1),
            recall=tp / max(tp + fn, 1),
            frames=frames,
            prediction_fps=frames / max(duration, 1e-9),
            latency_ms=duration / frames * 1000,
            confidence_threshold=self.confidence,
            ignore_policy="bbox center; labeled positives take precedence",
        )
        module = getattr(detector, "model", None)
        if not isinstance(module, torch.nn.Module):
            module = getattr(module, "model", None)
        if isinstance(module, torch.nn.Module):
            result["parameter_count"] = sum(p.numel() for p in module.parameters())
            result["parameter_bytes"] = sum(p.numel() * p.element_size() for p in module.parameters())
        result["gpu_peak_memory_bytes"] = (
            torch.cuda.max_memory_allocated(self.cuda) if self.cuda is not None else None
        )
        if hasattr(detector, "label_space"):
            result["label_space"] = detector.label_space
            if detector.label_space == "coco":
                result["mapping_note"] = "COCO car->car, bus->bus, truck->others; no pretrained van category"
        return result


def evaluate_detector(detector, loader, max_batches=None, confidence=0.25):
    from itertools import islice

    meter = DetectionMeter(detector, confidence)
    if max_batches is not None:
        loader = islice(loader, max_batches)
    for images, targets in tqdm(loader, desc="Evaluating", unit="batch", leave=False):
        for image, target in zip(images, targets):
            meter.update(image, target)
    return meter.compute()
