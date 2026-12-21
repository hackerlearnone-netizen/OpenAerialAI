import torch
from hl.seg import block
from torch import nn
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

from .data import HEIGHT, LAND, OBJECTS, WEIGHTS, WIDTH


class Segmenter(nn.Module):
    def __init__(self, base, burn):
        super().__init__()
        self.encoder = base
        self.encoder.fc = nn.Identity()
        if burn:
            # Learn a projection of HLS reflectance into three channels.
            self.project = nn.Conv2d(6, 3, 1)
            with torch.no_grad():
                self.project.weight.zero_()
                self.project.bias.zero_()
                for c in range(3):
                    self.project.weight[c, 2 - c, 0, 0] = 3.0
        else:
            self.project = nn.Identity()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.scale = 1 if burn else 255
        self.up = nn.ModuleList(
            [block(512 + 256, 128), block(128 + 128, 96), block(96 + 64, 64), block(64 + 64, 32)]
        )
        self.head = nn.Conv2d(32, 2 if burn else len(LAND), 1)

    def forward(self, x):
        z = (self.project(x.float() / self.scale) - self.mean) / self.std
        b = self.encoder
        a = b.relu(b.bn1(b.conv1(z)))
        c = b.layer1(b.maxpool(a))
        d = b.layer2(c)
        e = b.layer3(d)
        z = b.layer4(e)
        for up, skip in zip(self.up, (e, d, c, a)):
            z = up(
                torch.cat(
                    [F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip],
                    1,
                )
            )
        return F.interpolate(self.head(z), size=x.shape[-2:], mode="bilinear", align_corners=False)


def build(task, bank):
    from torchvision.models import resnet18
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    filename, sha = WEIGHTS["det" if task == "drone" else "seg"]
    path = bank / filename
    if digest(path) != sha:
        raise ValueError("Bad weights " + filename)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if task != "drone":
        net = resnet18(weights=None)
        net.load_state_dict(state, strict=True)
        return Segmenter(net, task == "burn").eval()
    anchors = AnchorGenerator(((8,), (16,), (32,), (64,), (128,)), ((0.5, 1.0, 2.0),) * 5)
    net = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=HEIGHT,
        max_size=WIDTH,
        rpn_anchor_generator=anchors,
        box_score_thresh=0.01,
        box_detections_per_img=100,
    )
    net.load_state_dict(state, strict=True)
    net.roi_heads.box_predictor = FastRCNNPredictor(
        net.roi_heads.box_predictor.cls_score.in_features, len(OBJECTS) + 1
    )
    from torchvision.ops import FrozenBatchNorm2d

    for parent in list(net.modules()):
        for name, m in list(parent.named_children()):
            if isinstance(m, nn.BatchNorm2d):
                frozen = FrozenBatchNorm2d(m.num_features, eps=0.0)
                frozen.load_state_dict(m.state_dict())
                setattr(parent, name, frozen)
    for part in ("conv1", "layer1", "layer2"):
        getattr(net.backbone.body, part).requires_grad_(False)
    return net.eval()


def training(model):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def target(row, device, flip=False):
    a = torch.tensor(row[1], device=device, dtype=torch.float32).reshape(-1, 5)
    boxes = a[:, 1:].contiguous()
    if flip:
        boxes[:, [0, 2]] = WIDTH - boxes[:, [2, 0]]
    return dict(boxes=boxes, labels=a[:, 0].long())
