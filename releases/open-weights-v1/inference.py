"""CPU inference for the extracted OpenAerialAI Open Weights v1 release."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from models import model

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["models"]


def load_model(reference):
    record = CATALOG[reference]
    path = ROOT / record["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Checksum mismatch for {reference}")
    net = model(record["task"], record["kind"], len(record["labels"]))
    state = load_file(str(path), device="cpu")
    for key, expected in net.state_dict().items():
        if state[key].dtype != expected.dtype or not torch.isfinite(state[key]).all():
            raise ValueError(f"Invalid parameter {key}")
    net.load_state_dict(state, strict=True)
    return net.eval()


@torch.inference_mode()
def predict(reference, batch, net=None):
    """Return an N by classes CPU tensor in manifest label order."""
    record = CATALOG[reference]
    x = torch.as_tensor(batch, dtype=torch.float32, device="cpu")
    if list(x.shape[1:]) != record["shape"] or x.size(0) == 0 or not torch.isfinite(x).all():
        raise ValueError(f"Expected finite nonempty batch [N, {record['shape']}]")
    if record["task"] == "thermal" and (x.min() < 0 or x.max() > 255):
        raise ValueError("Expected grayscale values in [0,255]")
    shape = (1, -1) + (1,) * (x.ndim - 2)
    mean = torch.tensor(record["mean"]).view(shape)
    std = torch.tensor(record["std"]).view(shape)
    if net is None:
        net = load_model(reference)
    logits = net((x - mean) / std)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite output")
    return logits.sigmoid() if record["task"] == "thermal" else logits.softmax(1)


def check_all():
    torch.set_num_threads(1)
    if len(CATALOG) != 42 or len({r["sha256"] for r in CATALOG.values()}) != 42:
        raise ValueError("Unexpected release manifest")
    for key, r in CATALOG.items():
        y = predict(key, torch.zeros(1, *r["shape"]))
        if list(y.shape) != [1, len(r["labels"])] or not torch.allclose(
            y[0], torch.tensor(r["zero_input_scores"]), rtol=1e-4, atol=1e-5
        ):
            raise ValueError(f"Reference output mismatch for {key}")
    print("42 checksums, state dictionaries and CPU inference checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--model", choices=sorted(CATALOG))
    parser.add_argument("--input", type=Path, help="Batched .npy file")
    args = parser.parse_args()
    if args.check:
        check_all()
    elif args.model and args.input:
        import numpy as np

        scores = predict(args.model, np.load(args.input, allow_pickle=False))
        print(json.dumps([dict(zip(CATALOG[args.model]["labels"], row)) for row in scores.tolist()]))
    elif not args.model and not args.input:
        print(*sorted(CATALOG), sep="\n")
    else:
        parser.error("Supply both --model and --input")
