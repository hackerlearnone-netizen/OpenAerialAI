"""Offline CPU inference. Only --fetch-bases contacts the network."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import load_file

from models import FrozenChronos, Normalize, architecture, radar, t5

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["models"]
CACHE = Path(os.environ.get("OPENAERIALAI_BASES", ROOT / "bases"))
BASES = {
    "moco": (
        "moco.pth",
        "https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco/resolve/"
        "78659dc90b7b27c97bd381380f8dcbb834c64359/resnet50_sentinel1_all_moco.pth",
        "906e4356da0ff06ce0388cba50dd4f310ba6abbee706c5303c129d8aead98082",
    ),
    "tiny": (
        "model.safetensors",
        "https://huggingface.co/amazon/chronos-t5-tiny/resolve/"
        "66d386d445a0bec4ac959388767900d8157f72f7/model.safetensors",
        "eed458758bd8165d80f496a90bcd2cfed9f1bf7d7b08677acd64e0f7d72bdcf2",
    ),
    "small": (
        "small-model.safetensors",
        "https://huggingface.co/amazon/chronos-t5-small/resolve/"
        "9f3b5a35068afff053d560264a07c79f8f777a53/model.safetensors",
        "9c8b6fde5300f72b01c173153bf9288fa0a200614275bf0585071ad71a6a3d43",
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def base_file(kind, fetch=False):
    name, url, expected = BASES[kind]
    path = CACHE / name
    if not path.exists() and fetch:
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            temp = Path(folder) / name
            with urllib.request.urlopen(url, timeout=120) as src, temp.open("wb") as dst:
                if not src.url.startswith("https://"):
                    raise ValueError("Unexpected redirect")
                shutil.copyfileobj(src, dst)
            if digest(temp) != expected:
                raise ValueError(f"Base checksum mismatch for {kind}")
            temp.replace(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {name}. Run python inference.py --fetch-bases")
    if digest(path) != expected:
        raise ValueError(f"Base checksum mismatch for {kind}")
    return path


def add_encoder(kind, head):
    path = base_file(kind)
    if kind == "moco":
        net = radar()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return torch.nn.Sequential(net, Normalize(), head)
    net = t5(kind)
    state = load_file(str(path))
    state["encoder.embed_tokens.weight"] = state["shared.weight"]
    net.load_state_dict({k: state[k] for k in net.state_dict()})
    return FrozenChronos(net, head)


def load_model(reference, *, head_only=False):
    r = CATALOG[reference]
    path = ROOT / r["file"]
    if digest(path) != r["sha256"]:
        raise ValueError(f"Checksum mismatch for {reference}")
    net = architecture(r)
    state = load_file(str(path))
    for key, expected in net.state_dict().items():
        if state[key].dtype != expected.dtype or not torch.isfinite(state[key]).all():
            raise ValueError(f"Invalid parameter {key}")
    net.load_state_dict(state, strict=True)
    if r["head_only"] and not head_only:
        net = add_encoder(r["kind"], net)
    return net.eval()


@torch.inference_mode()
def predict(reference, batch, net=None):
    r = CATALOG[reference]
    x = torch.as_tensor(batch, dtype=torch.float32, device="cpu")
    if list(x.shape[1:]) != r["shape"] or x.size(0) == 0 or not torch.isfinite(x).all():
        raise ValueError(f"Expected finite nonempty batch [N, {r['shape']}]")
    if r["task"] == "thermal" and (x.min() < 0 or x.max() > 255):
        raise ValueError("Expected grayscale values in [0,255]")
    shape = (1, -1) + (1,) * (x.ndim - 2)
    mean = torch.tensor(r["mean"]).view(shape)
    std = torch.tensor(r["std"]).view(shape)
    if net is None:
        net = load_model(reference)
    logits = net((x - mean) / std)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite output")
    return logits.sigmoid() if r["task"] == "thermal" else logits.softmax(1)


def check_all():
    torch.set_num_threads(1)
    if len(CATALOG) != 100 or len({r["sha256"] for r in CATALOG.values()}) != 100:
        raise ValueError("Unexpected release manifest")
    partial = 0
    for key, r in CATALOG.items():
        if r["head_only"] and not (CACHE / BASES[r["kind"]][0]).exists():
            head = load_model(key, head_only=True)
            y = head(torch.zeros(1, r["embedding_size"])).softmax(1)
            expected = r["zero_embedding_scores"]
            partial += 1
        else:
            y = predict(key, torch.zeros(1, *r["shape"]))
            expected = r["zero_input_scores"]
        if list(y.shape) != [1, len(r["labels"])] or not torch.allclose(
            y[0], torch.tensor(expected), rtol=2e-4, atol=2e-5
        ):
            raise ValueError(f"Reference output mismatch for {key}")
    print(f"100 files verified. {100-partial} end-to-end checks, {partial} head-only checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fetch-bases", action="store_true")
    parser.add_argument("--model", choices=sorted(CATALOG))
    parser.add_argument("--input", type=Path, help="Batched .npy file")
    args = parser.parse_args()
    if args.fetch_bases:
        for kind in BASES:
            print("Verified", base_file(kind, fetch=True))
    if args.check:
        check_all()
    elif args.model and args.input:
        import numpy as np

        scores = predict(args.model, np.load(args.input, allow_pickle=False))
        print(json.dumps([dict(zip(CATALOG[args.model]["labels"], row)) for row in scores.tolist()]))
    elif args.model or args.input:
        parser.error("Supply both --model and --input")
    elif not args.fetch_bases:
        print(*sorted(CATALOG), sep="\n")
