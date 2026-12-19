"""Small course models built from torchvision detection heads and a shared CNN."""

from collections import OrderedDict

from torch import nn
from torchvision.models.detection.fcos import FCOS
from torchvision.models.detection.retinanet import RetinaNet
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.anchor_utils import AnchorGenerator, DefaultBoxGenerator
from torchvision.ops import FeaturePyramidNetwork

from ..backbones.convnet import block
from ...data.transforms import mask_ignored_pixels


class MultiScaleCNN(nn.Module):
    """C3/C4/C5 at strides 8/16/32, with top-down fusion for RetinaNet and FCOS."""

    def __init__(self, channels, fpn):
        super().__init__()
        self.stem = nn.Sequential(block(3, 32, 2), block(32, channels, 2))
        self.stages = nn.ModuleList(block(channels, channels, 2) for _ in range(3))
        widths = [channels] * 3
        self.pyramid = FeaturePyramidNetwork(widths, channels) if fpn else None
        self.out_channels = channels if fpn else widths

    def forward(self, images):
        x = self.stem(images)
        features = OrderedDict()
        for i, stage in enumerate(self.stages):
            x = stage(x)
            features[str(i)] = x
        return self.pyramid(features) if self.pyramid is not None else features


class OneStage(nn.Module):
    def __init__(
        self,
        kind,
        init="random",
        num_classes=4,
        channels=64,
        min_size=512,
        max_size=960,
        score_threshold=0.01,
        detections_per_image=100,
    ):
        super().__init__()
        if init != "random" or channels < 64 or channels % 32:
            raise ValueError("Use random init and channels >=64 divisible by 32")
        self.ssd = kind == "ssd"
        backbone = MultiScaleCNN(channels, fpn=not self.ssd)
        opts = dict(score_thresh=score_threshold, detections_per_img=detections_per_image)
        if self.ssd:
            anchors = DefaultBoxGenerator([[2, 3]] * 3, scales=[0.04, 0.12, 0.35, 0.8])
            self.net = SSD(backbone, anchors, (min_size, min_size), num_classes + 1, **opts)
        elif kind in ("fcos", "retinanet"):
            if kind == "fcos":
                anchors = AnchorGenerator(((8,), (16,), (32,)), ((1.0,),) * 3)
                constructor = FCOS
            else:
                sizes = tuple(tuple(int(s * 2 ** (i / 3)) for i in range(3)) for s in (16, 32, 64))
                anchors = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * 3)
                constructor = RetinaNet
            self.net = constructor(
                backbone, num_classes, min_size=min_size, max_size=max_size, anchor_generator=anchors, **opts
            )
        else:
            raise ValueError(f"Unknown one-stage detector {kind}")

    def forward(self, images, targets=None):
        if self.training:
            if targets is None:
                raise ValueError("Training requires targets")
            # Stock heads lack ignore rectangles. Use the YOLO masking policy, retaining positives.
            images = [mask_ignored_pixels(im, t) for im, t in zip(images, targets)]
            # SSD softmax reserves 0. Focal heads use one sigmoid per foreground class.
            targets = [
                dict(boxes=t["boxes"], labels=t["labels"] if self.ssd else t["labels"] - 1) for t in targets
            ]
            return self.net(images, targets)
        predictions = self.net(images)
        if not self.ssd:
            for prediction in predictions:
                prediction["labels"] += 1
        return predictions
