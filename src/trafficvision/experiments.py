"""Run names shared by the training, evaluation and plotting commands."""

YOLO_VARIANTS = ("yolov5nu", "yolov8n", "yolov8s", "yolov9t", "yolov10n", "yolo11n")
YOLO_MODELS = ("yolov8", *YOLO_VARIANTS)  # yolov8 is the original v8n run.
TRAIN_RUNS = {
    f"{name}_scratch": f"{name}_scratch"
    for name in ("faster_rcnn", "rtdetr", "retinanet", "fcos", "ssd", "fast_rcnn", "rcnn")
}
TRAIN_RUNS.update(
    faster_rcnn_imagenet="faster_rcnn_imagenet",
    yolov8_finetuned="yolov8_baseline",
    **{name: name for name in YOLO_VARIANTS},
)
COCO_RUNS = {f"{name}_coco": name for name in YOLO_MODELS}
EVAL_RUNS = {**TRAIN_RUNS, **dict.fromkeys(COCO_RUNS, "yolov8_coco")}


def expand_runs(names):
    groups = {"yolo": YOLO_VARIANTS, "yolo_coco": [f"{name}_coco" for name in YOLO_VARIANTS]}
    return list(dict.fromkeys(run for name in names for run in groups.get(name, [name])))


def weight_dir(root, config):
    output = root / config["training"]["output"]
    return output / "train/weights" if config["model"]["name"] in YOLO_MODELS else output
