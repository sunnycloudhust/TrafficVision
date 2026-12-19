"""Small scratch CNN for classroom experiments; no implicit weight downloads."""

from collections import OrderedDict
import torch.nn as nn


def block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.SiLU(),
    )


class ConvBackbone(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        if channels % 8:
            raise ValueError("channels must be a multiple of 8")
        self.body = nn.Sequential(block(3, 32, 2), block(32, channels, 2), block(channels, channels, 2))
        self.out_channels = channels

    def forward(self, images):
        return OrderedDict([("0", self.body(images))])


def build_backbone(name="conv", init="random", channels=64):
    if init != "random":
        raise ValueError("Custom detector backbones require random initialization")
    if name == "conv":
        return ConvBackbone(channels)
    if name == "resnet18":
        from torchvision.models import resnet18

        model = resnet18(weights=None)
        backbone = nn.Sequential(*list(model.children())[:-2])
        backbone.out_channels = 512
        return backbone
    raise ValueError(f"Unknown backbone {name}")
