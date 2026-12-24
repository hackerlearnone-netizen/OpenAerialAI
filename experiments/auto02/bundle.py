"""Private folder export. Only named model assets, frozen runtime and inference metadata."""

import gc
import shutil
from importlib.metadata import version
from pathlib import Path

from arena.models import TIMM
from flagship.runner import freeze_json
from hl.checkpoint import check
from hl.data import WEIGHTS

from openaerialai.landcover_suite import EXPERTS
from openaerialai.tracks.prepare import digest
from openaerialai_studies.large import FILES

from . import BASE, RUN, SOURCE, OpenAerialAI, read_json, verify


def dependency(arch):
    if arch in TIMM:
        return f"arena-v1/{arch}.safetensors", TIMM[arch][2]
    if arch in WEIGHTS:
        return f"hl-v1/data/{arch}/" + Path(WEIGHTS[arch][2]).name, WEIGHTS[arch][3]
    if arch in FILES:
        name, sha = FILES[arch]
        return "studies-v2/weights/" + name, sha
    key = "dino" if arch == "small" else arch
    cfg = EXPERTS[key].cfg
    return "cache/" + key + "/" + cfg.MODEL_FILENAME, cfg.MODEL_SHA256


def assets(root):
    base = root / BASE
    out = root / RUN
    plan = read_json(base / "plan.json")
    lock = read_json(base / "locked.json")
    gate = read_json(base / "gate.json")
    policy = read_json(out / "policy.json")
    if plan["source"] != SOURCE or policy["locked"] != digest(base / "locked.json"):
        raise ValueError("Package not built against this Auto01")
    files = {
        BASE + "/plan.json": lock["plan"],
        BASE + "/locked.json": policy["locked"],
        BASE + "/gate.json": lock["gate"],
        BASE + "/neighbors.safetensors": gate["sha"],
        RUN + "/policy.json": digest(out / "policy.json"),
        RUN + "/ridge.safetensors": policy["sha256"],
    }
    arches = {"large"}
    for panel in plan["panels"].values():
        for name, entry in panel["models"].items():
            rel = entry["file"]
            if (
                not rel.startswith(
                    ("atlas-v1/runs/atlas/", "champions-v1/runs/champions01/")
                )
                or not rel.endswith("/best.safetensors")
                or ".." in Path(rel).parts
            ):
                raise ValueError("Unexpected expert path")
            files[rel] = entry["sha"]
            arches.add(name.rsplit("-", 1)[0])
    files.update(dependency(k) for k in sorted(arches))
    return files


def export(root, archive, out, end):
    receipt = read_json(root / RUN / "summary.json")
    if receipt["policy"] != digest(root / RUN / "policy.json") or receipt[
        "runtime"
    ] != digest(archive):
        raise ValueError("Changed candidate or runtime")
    out.mkdir(parents=True, exist_ok=True)
    files = assets(root)
    files["runtime.zip"] = digest(archive)
    record = {
        "format": "OpenAerialAI-private-rc1",
        "files": files,
        "environment": {
            k: version(k)
            for k in (
                "torch",
                "torchvision",
                "numpy",
                "pillow",
                "safetensors",
                "timm",
                "transformers",
                "terratorch",
                "open-clip-torch",
                "scikit-learn",
            )
        },
        "public": False,
        "source": SOURCE,
    }
    freeze_json(out / "build.json", record)
    for rel, sha in files.items():
        check(end)
        dest = out / rel
        if dest.exists() and digest(dest) == sha:
            continue
        source = archive if rel == "runtime.zip" else root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        shutil.copyfile(source, tmp)
        if digest(tmp) != sha:
            raise ValueError("Changed input " + rel)
        tmp.replace(dest)
        print("Bundled", rel, flush=True)
    freeze_json(out / "manifest.json", record)
    sha = digest(out / "manifest.json")
    verify(out, sha)
    print("Verified private bundle manifest SHA256", sha, flush=True)
    return sha


def smoke(root, out, sha, device, end):
    import torch
    from auto_e2e import RGB

    from openaerialai.tracks.prepare import read

    from . import install, load_candidate

    plan = read_json(root / BASE / "plan.json")
    samples = [
        read(root / BASE, "reference-" + k, plan["panels"][k]["references"])[0][0]
        for k in RGB
    ]
    samples.append(torch.zeros(6, 224, 224))
    original = install(load_candidate(root, SOURCE, device), root / RUN)
    expected = original.predict(samples)
    del original
    gc.collect()
    torch.cuda.empty_cache()
    check(end)
    model = OpenAerialAI.from_pretrained(out, sha256=sha, device=device)
    for a, b in zip(expected, model.predict(samples), strict=True):
        if (a.family, a.calls) != (b.family, b.calls) or not (
            torch.equal(a.value, b.value)
            if isinstance(a.value, torch.Tensor)
            else a.value == b.value
        ):
            raise ValueError("Bundle predictions differ")
    freeze_json(
        out / "parity.json",
        {"manifest": sha, "samples": len(samples), "published": False},
    )
    print("Private parity check passed", flush=True)
