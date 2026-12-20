"""Frozen visual encoders and parameter-efficient adaptation."""

from pathlib import PurePosixPath

import torch
from dg.spatial import base
from torch import nn
from torch.nn import functional as F

from openaerialai.adaptation.models import LowRank, _blocks, adapt
from openaerialai.landcover_suite import EXPERTS

from .data import WEIGHTS


class Visual(nn.Module):
    def __init__(self, net, clip):
        super().__init__()
        self.net = net
        self.clip = clip
        mean, std = (
            ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
            if clip
            else ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        )
        self.register_buffer("mean", torch.tensor(mean)[None, :, None, None])
        self.register_buffer("std", torch.tensor(std)[None, :, None, None])

    def forward(self, x):
        x = x.float() / 255
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, 224, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        z = self.net(x) if self.clip else self.net(pixel_values=x).last_hidden_state[:, 0]
        return F.normalize(z.float(), dim=1)


def vision(key, folder, device, deadline):
    clip = key in ("geo", "remote")
    if key == "small":
        net = EXPERTS["dino"]._load_encoder(folder, torch.device(device), deadline)
        width = 384
    elif clip:
        import open_clip

        net = open_clip.create_model("ViT-B-32", pretrained=None).visual
        raw = torch.load(
            folder / PurePosixPath(WEIGHTS[key][2]).name, map_location="cpu", weights_only=True
        )
        state = raw.get("state_dict", raw)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        net.load_state_dict({k[7:]: v for k, v in state.items() if k.startswith("visual.")}, strict=True)
        width = 512
    else:
        from transformers import Dinov2Config, Dinov2Model

        width, layers, heads = {"base": (768, 12, 12), "large": (1024, 24, 16)}[key]
        config = Dinov2Config(
            image_size=518,
            patch_size=14,
            hidden_size=width,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            mlp_ratio=4,
            layer_norm_eps=1e-6,
            drop_path_rate=0.0,
        )
        net, info = Dinov2Model.from_pretrained(
            str(folder),
            config=config,
            use_safetensors=True,
            local_files_only=True,
            output_loading_info=True,
        )
        if any(
            info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise ValueError("DINO architecture mismatch.")
    return Visual(net, clip).requires_grad_(False).eval().to(device), width


def unfreeze(net, count):
    net.requires_grad_(False)
    _, blocks = _blocks(net)
    if not 0 < count <= len(blocks):
        raise ValueError("Invalid tuning depth.")
    for layer in list(blocks)[-count:]:
        layer.requires_grad_(True)


class Scene(nn.Module):
    def __init__(self, encoder, width, n):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(width, n)

    def forward(self, x):
        return self.head(self.encoder(x))


def scene(local, name, n, seed, deadline):
    key, method = name.split("-")
    encoder, width = vision(key, local / key, "cuda:0", deadline)
    torch.manual_seed(seed)
    if method == "partial":
        unfreeze(encoder.net, 2)
    elif method == "lora":
        for target in adapt(encoder.net, "dino", "lora"):
            layer = encoder.net.get_submodule(target)
            update = LowRank(layer.parametrizations.weight.original, 16)
            update.scale = 2.0
            layer.parametrizations.weight[0] = update
    elif method != "frozen":
        raise ValueError("Unknown method.")
    torch.manual_seed(seed)
    return Scene(encoder, width, n).eval().cuda()


def terra(local, depth, size, seed):
    model = base(local, 0 if depth else 8, seed)
    if depth:
        unfreeze(model.features.encoder, depth)
    model.features.pixels = size
    return model
