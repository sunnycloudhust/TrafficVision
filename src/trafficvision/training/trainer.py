"""Reproducible training, validation AP, atomic last/best checkpoints and resume."""

import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset
from tqdm.auto import tqdm
import yaml
from ..data.datasets.ua_detrac import build_dataset, collate_detection
from ..models.base import TorchDetector
from ..registry import build_model
from ..config import resolve_device
from ..experiments import YOLO_MODELS
from ..evaluation.detection_metrics import evaluate_detector


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def data_loader(config, split, generator=None, *, stride=1):
    dataset = build_dataset(config["data"], split, stride=stride)
    train = split == "train"
    return DataLoader(
        dataset,
        batch_size=config.get("training", {}).get("batch_size", 2),
        shuffle=train and not isinstance(dataset, IterableDataset),
        num_workers=config.get("training", {}).get("workers", 0),
        collate_fn=collate_detection,
        generator=generator,
    )


def save_checkpoint(path, data):
    temporary = str(path) + ".tmp"
    torch.save(data, temporary)
    os.replace(temporary, path)


def train(config, model_name=None, init=None, resume=None):
    train_config = dict(config.get("training", {}))
    device = resolve_device(train_config.get("device"))
    train_config["device"] = device
    config = {**config, "training": train_config}
    print(f"Training device: {device}")
    seed = config.get("seed", 42)
    seed_everything(seed)
    model_config = config["model"]
    name = model_name or model_config["name"]
    if name != model_config["name"] and (name in YOLO_MODELS or model_config["name"] in YOLO_MODELS):
        raise ValueError("Select the matching experiment YAML for this YOLO variant")
    initialization = init or model_config.get("init", "random")
    output = Path(train_config.get("output", f"outputs/{name}"))
    output.mkdir(parents=True, exist_ok=True)
    if resume == "auto":
        resume = output / "last.pt"
        if name in YOLO_MODELS:
            resume = output / "train/weights/last.pt"
            if not resume.exists() and resume.with_name("resume.pt").exists():
                resume = resume.with_name("resume.pt")
    if resume and not Path(resume).is_file():
        raise FileNotFoundError(f"Cannot resume from {resume}")
    if not resume and any(
        (output / rel).is_file()
        for rel in (
            "last.pt",
            "best.pt",
            "train/weights/last.pt",
            "train/weights/best.pt",
            "train/weights/resume.pt",
        )
    ):
        raise FileExistsError("Output already contains a run; choose a new output directory or --resume")
    if name in YOLO_MODELS:
        return train_yolo(config, initialization, output, resume)
    params = model_config.get("params", {})
    model = build_model(name, "random" if resume else initialization, **params).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.get("lr", 1e-4),
        weight_decay=train_config.get("weight_decay", 1e-4),
    )
    epochs = train_config.get("epochs", 30)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=train_config.get("lr_step", 10), gamma=0.1
    )
    generator = torch.Generator().manual_seed(seed)
    start, best = 0, float("-inf")
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        initialization = saved.get("init", initialization)
        if saved["model_name"] != name or saved["model_params"] != params:
            raise ValueError("Resume checkpoint architecture differs from config")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start, best = saved["epoch"] + 1, saved["best_map"]
        if start >= epochs:
            print(f"Already trained for {start} epochs. Increase --epochs to continue.")
            return output
        torch.set_rng_state(saved["torch_rng"].cpu())
        random.setstate(saved["python_rng"])
        if "numpy_rng" in saved:
            state = saved["numpy_rng"]
            np.random.set_state(
                (
                    state["algorithm"],
                    np.array(state["keys"], dtype=np.uint32),
                    state["position"],
                    state["has_gauss"],
                    state["cached_gaussian"],
                )
            )
        generator.set_state(saved["loader_rng"].cpu())
        if torch.cuda.is_available() and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
    resolved = {**config, "model": {**model_config, "name": name, "init": initialization}}
    (output / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    training = data_loader(config, "train", generator)
    stride = config["data"].get("validation_stride", 1)
    validation = data_loader(config, "val", stride=stride)
    if resume:
        previous = saved.get("config", {})
        old_stride = previous.get("data", {}).get("validation_stride", 1)
        old_limit = previous.get("training", {}).get("validation_batches")
        previous_best = Path(resume).with_name("best.pt")
        if not previous_best.exists():
            previous_best = Path(resume)
        if old_stride != stride or old_limit or previous_best == Path(resume):
            # Re-score legacy checkpoints before comparing against the new validation cohort.
            candidate = torch.load(previous_best, map_location="cpu", weights_only=True)
            model.load_state_dict(candidate["model_state"])
            best = evaluate_detector(TorchDetector(model, device, confidence=0.01), validation)["map"]
            model.load_state_dict(saved["model_state"])
            candidate["best_map"] = best
            save_checkpoint(output / "best.pt", candidate)
            del candidate
        elif previous_best.resolve() != (output / "best.pt").resolve():
            save_checkpoint(
                output / "best.pt", torch.load(previous_best, map_location="cpu", weights_only=True)
            )
        del saved
        print(f"Resuming at epoch {start + 1} of {epochs}, best mAP={best:.4f}")
    with tqdm(range(start, epochs), desc="Training", unit="epoch") as epoch_progress:
        for epoch in epoch_progress:
            if hasattr(training.dataset, "set_epoch"):
                training.dataset.set_epoch(epoch)
            model.train()
            losses, steps = 0.0, 0
            try:
                batch_total = len(training)
            except (TypeError, NotImplementedError):
                batch_total = None
            max_steps = train_config.get("max_steps")
            if max_steps is not None:
                batch_total = min(batch_total, max_steps) if batch_total is not None else max_steps
            with tqdm(
                training,
                total=batch_total,
                desc=f"Epoch {epoch + 1}/{epochs}",
                unit="batch",
                leave=False,
            ) as batches:
                for images, targets in batches:
                    if max_steps and steps >= max_steps:
                        break
                    images = [image.to(device) for image in images]
                    targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
                    optimizer.zero_grad(set_to_none=True)
                    components = model(images, targets)
                    loss = sum(components.values())
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {components}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), train_config.get("gradient_clip", 10.0)
                    )
                    optimizer.step()
                    losses += loss.item()
                    steps += 1
                    batches.set_postfix(
                        loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}"
                    )
            if not steps:
                raise ValueError("Training dataset produced zero batches")
            scheduler.step()
            metrics = evaluate_detector(
                TorchDetector(model, device, confidence=0.01),
                validation,
            )
            current = metrics["map"]
            improved = current > best
            best = max(current, best)
            record = dict(
                epoch=epoch, loss=losses / steps, lr=optimizer.param_groups[0]["lr"], metrics=metrics
            )
            epoch_progress.set_postfix(loss=f"{record['loss']:.4f}", val_map=f"{current:.4f}")
            with (output / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            numpy_rng = np.random.get_state()
            saved = dict(
                model_name=name,
                model_params=params,
                model_state=model.state_dict(),
                init=initialization,
                config=resolved,
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict(),
                epoch=epoch,
                best_map=best,
                torch_rng=torch.get_rng_state(),
                python_rng=random.getstate(),
                loader_rng=generator.get_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                class_map={"car": 1, "bus": 2, "van": 3, "others": 4},
                torch_version=str(torch.__version__),
                numpy_rng=dict(
                    algorithm=numpy_rng[0],
                    keys=numpy_rng[1].tolist(),
                    position=numpy_rng[2],
                    has_gauss=numpy_rng[3],
                    cached_gaussian=numpy_rng[4],
                ),
            )
            if improved:
                save_checkpoint(output / "best.pt", saved)
            save_checkpoint(output / "last.pt", saved)
            tqdm.write(json.dumps(record))
    return output


def train_yolo(config, init, output, resume=None):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ..models.baselines.yolov8 import shared_yolo_dataset

    if init != "pretrained":
        raise ValueError("YOLO baseline expects --init pretrained")
    tc = config.get("training", {})
    output = output.resolve()
    if resume and (Path(resume).parent.parent.parent / "config.yaml").is_file():
        previous = yaml.safe_load((Path(resume).parent.parent.parent / "config.yaml").read_text())
        if previous["model"]["name"] != config["model"]["name"]:
            raise ValueError("Resume checkpoint belongs to a different YOLO variant")

    class CourseTrainer(DetectionTrainer):
        def check_resume(self, overrides):
            super().check_resume(overrides)
            if self.resume:
                self.args.epochs = overrides["epochs"]
                self.args.data = overrides["data"]
                self.args.project = overrides["project"]
                self.args.name = "train"
                self.args.exist_ok = True
                self.args.save_dir = str(output / "train")

        def validate(self):
            metrics = self.validator(self)
            metrics.pop("fitness", None)
            fitness = metrics["metrics/mAP50-95(B)"]
            if self.best_fitness is None or fitness > self.best_fitness:
                self.best_fitness = fitness
            return metrics, fitness

        def final_eval(self):
            # Native final_eval strips the optimizer from last.pt and best.pt.
            import shutil

            if self.last.exists():
                temporary = self.last.with_name("resume.tmp")
                shutil.copyfile(self.last, temporary)
                os.replace(temporary, self.last.with_name("resume.pt"))
            super().final_eval()

    weights = config["model"].get("weights", "yolov8n.pt")
    if not resume and Path(weights).parent != Path(".") and not Path(weights).is_file():
        raise FileNotFoundError(f"Missing initial weights: {weights}")
    model = YOLO(str(resume or weights))
    if resume and model.ckpt.get("optimizer") is None and Path(resume).with_name("resume.pt").is_file():
        resume = Path(resume).with_name("resume.pt")
        model = YOLO(str(resume))
    if resume and model.ckpt.get("optimizer") is None:
        raise ValueError("Stripped YOLO weights cannot resume. Use resume.pt or an unstripped last.pt.")
    if resume and model.ckpt["epoch"] + 1 >= tc.get("epochs", 30):
        print("YOLO already reached target epochs.")
        return output
    path = shared_yolo_dataset(config["data"], output.parent / "yolo_datasets")
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return model.train(
        trainer=CourseTrainer,
        data=str(path),
        epochs=tc.get("epochs", 30),
        batch=tc.get("batch_size", 8),
        imgsz=config["model"].get("image_size", 640),
        device=tc["device"],
        seed=config.get("seed", 42),
        workers=tc.get("workers", 0),
        project=str(output),
        name="train",
        exist_ok=True,
        resume=bool(resume),
        lr0=tc.get("lr", 1e-3),
        optimizer="AdamW",
    )
