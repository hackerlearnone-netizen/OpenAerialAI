import torch
from dg.data import prepare as dg_prepare
from dg.data import verify
from hl.checkpoint import check
from hl.data import fetch, load, write
from hl.data import prepare as hl_prepare

from openaerialai.adaptation.cache import local_cache
from openaerialai.landcover_data import LABELS
from openaerialai.tracks.prepare import _publish, read, weight
from openaerialai.tracks.spectral import spectral_data
from openaerialai_studies.public import SPLITS

from .models import HLS, RGB, S2, TIMM, encoder, tune


def prepare(root, local, deadline, source):
    old = root / "dg-v1" / "data"
    if not (old / "ready.json").exists():
        dg_prepare(root, local / "dg", deadline)
    hl_prepare(root, local / "hl", deadline)
    manifest = load(root / "hl-v1" / "data" / "ready.json")
    for key in ("eurosat", "ucmerced"):
        manifest[key] = verify(old, key)
    manifest["spatial"] = load(old / "ready.json")["spatial"]
    bank = root / "arena-v1"
    bank.mkdir(exist_ok=True)
    weight(root / "tracks-v1" / "data", local, "tiny", deadline)
    weight(root / "studies-v2" / "weights", local, "large", deadline)
    for key in (*RGB, *S2, *HLS):
        check(deadline)
        if key in TIMM:
            name, rev, sha = TIMM[key]
            dest = bank / (key + ".safetensors")
            if not dest.exists():
                fetch(
                    f"https://huggingface.co/timm/{name}/resolve/{rev}/model.safetensors",
                    local / key,
                    sha,
                    deadline,
                )
                _publish(local / key, dest)
        net, width = encoder(root, key, deadline)
        tune(net, "lora")
        with torch.no_grad():
            out = net(torch.zeros(1, 3, 224, 224) if key in RGB else torch.zeros(1, 13, 64, 64))
            if out.shape != (1, width) or not torch.isfinite(out).all():
                raise ValueError(key)
        del net, out
        print("Validated", key, flush=True)
    write(bank / "ready.json", dict(source=source, inputs=manifest))
    print("Ready for Arena", flush=True)


def dataset(root, local, manifest, task, deadline):
    if task in ("spatial", "spatial_ms"):
        rgb = local_cache(root / "cache", local / task, [], deadline)
        data = (
            rgb
            if task == "spatial"
            else spectral_data(root / "tracks-v1" / "data", manifest["spatial"], rgb)
        )
        return {s: data[s] for s in SPLITS}, LABELS
    src = "dg-v1" if task in ("eurosat", "ucmerced", "ms", "resisc45") else "hl-v1"
    info = manifest[task]
    return {s: read(root / src / "data", task + "_" + s, info["files"][s]) for s in SPLITS}, info[
        "labels"
    ]
