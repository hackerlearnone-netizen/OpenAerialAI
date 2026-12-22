"""Private registry of restorable models. Never deserialize arbitrary Python classes."""

import torch
from hl.data import load, write
from safetensors.torch import load_file

from openaerialai.tracks.prepare import digest

from .models import build
from .router import apply_policy


def publish(bank, out, summary):
    models = {}
    policies = {}
    selected = {}
    for task, study in summary.items():
        for seed, rows in study["runs"].items():
            prefix = f"{seed}/{task}"
            policies[prefix] = rows["router_v5"]["policy"]
            for kind, row in rows.items():
                if kind == "router_v5":
                    continue
                key = f"{prefix}/{kind}"
                fit = load(out / key / "fit.json")
                if fit["sha256"] != row["sha256"]:
                    raise ValueError("Registry hash mismatch")
                models[key] = dict(
                    task=task,
                    kind=kind,
                    seed=int(seed),
                    path=key + "/best.safetensors",
                    sha256=row["sha256"],
                    epoch=row["epoch"],
                    normalization=fit["normalization"],
                    labels=fit["labels"],
                    config=fit["config"],
                    validation=row["validation"],
                    metric=study["metric"],
                    test=row["test"],
                    status="experimental",
                )
                if task not in selected or row["validation"] > models[selected[task]]["validation"]:
                    selected[task] = key
    write(
        out / "registry.json",
        dict(
            schema=1,
            study="sensors1822",
            cpu_sha=digest(bank / "ready.json"),
            source=load(bank / "ready.json")["source"],
            models=models,
            validation_leaders=selected,
            policies=policies,
        ),
    )


class Prepared(torch.nn.Module):
    def __init__(self, net, norm):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(norm["mean"]))
        self.register_buffer("std", torch.tensor(norm["std"]))

    def forward(self, x):
        if x.shape[1] != self.mean.numel():
            raise ValueError("Unexpected channel count")
        shape = (1, -1) + ((1,) * (x.ndim - 2))
        return self.net((x.float() - self.mean.view(shape)) / self.std.view(shape))


def restore(out, key, device="cpu"):
    """Load a private Sensors18-22 expert for CPU-prepared tensors before normalization."""
    manifest = load(out / "registry.json")
    if manifest["schema"] != 1 or manifest["study"] != "sensors1822":
        raise ValueError("Unknown registry")
    row = manifest["models"][key]
    path = (out / row["path"]).resolve()
    if not path.is_relative_to(out.resolve()) or digest(path) != row["sha256"]:
        raise ValueError("Unverified checkpoint")
    net = build(row["task"], row["kind"], len(row["labels"]))
    net.load_state_dict(load_file(str(path)))
    return Prepared(net, row["normalization"]).to(device).eval()


@torch.no_grad()
def predict_router(out, prefix, x, sources, device="cpu"):
    """Run a saved policy on a small batch of CPU-prepared examples."""
    policy = load(out / "registry.json")["policies"][prefix]
    if len(x) != len(sources) or not len(x) or not torch.isfinite(x).all():
        raise ValueError("Supply one source per finite example")
    names = policy["domain_names"]
    ids = torch.tensor([names.index(k) if k in names else -1 for k in sources])
    outputs = {}
    for kind in policy["experts"]:
        z = restore(out, prefix + "/" + kind, device)(x.to(device)).cpu()
        outputs[kind] = z.movedim(1, -1).reshape(-1, z.shape[1])
    spatial = (len(x), *z.shape[2:])
    ids = ids.repeat_interleave(outputs[kind].shape[0] // len(x))
    _, prob, keep = apply_policy(outputs, policy, ids)
    a = x.float().cpu().flatten(2)
    desc = a.flatten(1) if prefix.endswith("/hyper") else torch.cat([a.mean(2), a.std(2)], 1)
    cfg = policy["shift"]
    shift = ((desc - torch.tensor(cfg["center"])) / torch.tensor(cfg["scale"])).abs().amax(1)
    keep = keep.reshape(spatial) & (shift <= cfg["limit"]).reshape(len(x), *([1] * (z.ndim - 2)))
    return prob.reshape(*spatial, z.shape[1]).movedim(-1, 1), keep
