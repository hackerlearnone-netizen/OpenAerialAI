"""Supervised public-split evaluation. Never initialize from a previous EuroSAT run."""

import json
from functools import partial
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import torch
from PIL import Image
from torch.nn import functional as F

from openaerialai import environment_gpu_plan as rgb
from openaerialai import environment_spatial_plan as spatial
from openaerialai.adaptation import Expert, Families
from openaerialai.adaptation.cache import _fetch
from openaerialai.adaptation.models import FAMILY, Classifier, registry
from openaerialai.environment_gpu import _deadline_guard, _write_json_atomic
from openaerialai.landcover_data import EXTERNAL, LABELS
from openaerialai.landcover_suite import EXPERTS
from openaerialai.tracks.prepare import _save, read
from openaerialai.tracks.rgb import ranked

from .engine import DEVICE, SEEDS, fit, resident, save, scores, statistics

UC = (
    "https://huggingface.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/"
)
PUBLIC = {
    "eurosat": (
        spatial.SPLIT_SOURCE + "eurosat-",
        (16200, 5400, 5400),
        (
            "1c1d2e855f95deee605a3d992f914d113fddbecf422ec61648057d029a37d695",
            "b385741f31daa9f1250cf1e1fe03adfab394e1172e0693df40141af004f60330",
            "cf37948894c12bd953930ff54ee9b7abf0b31478abb8d25fd2c6c721db74c592",
        ),
    ),
    "ucmerced": (
        UC + "uc_merced-",
        (1260, 420, 420),
        (
            "d625ea884cb2870e007774c1d64e904e9ae71ba3e7b4b92a9e8aa6065e2cd8cc",
            "4459da518e2c1486471b4ea57734950c9c7c449611fe3468c0d1ca34a4bd3a56",
            "0d3b64706fd2a9f9faaa1d7dade934ec8b4fd258a9853f037983b1f2db239220",
        ),
    ),
}
SPLITS = ("train", "validation", "test")


def validate(groups, counts):
    seen = set()
    for part, expected in zip(SPLITS, counts, strict=True):
        items = groups[part]
        names = set(items)
        if len(items) != expected or len(names) != expected or names & seen:
            raise ValueError("Invalid public partition sizes or overlap.")
        seen.update(names)
    return seen


def prepare_public(root, local, deadline):
    output = root / "studies-v2" / "public"
    output.mkdir(exist_ok=True, parents=True)
    for name, (prefix, counts, hashes) in PUBLIC.items():
        groups = {}
        for part, file_id, sha in zip(SPLITS, ("train", "val", "test"), hashes, strict=True):
            file = local / f"{name}-{part}.txt"
            _fetch(prefix + file_id + ".txt", file, 512 * 1024, sha, deadline)
            groups[part] = [s.strip() for s in file.read_text().splitlines() if s.strip()]
        names = validate(groups, counts)
        source = local / (name + ".zip")
        aerial = name == "ucmerced"
        if aerial:
            _fetch(UC + "UCMerced_LandUse.zip", source, 600 * 1024**2, EXTERNAL, deadline)
        else:
            _fetch(
                "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
                source,
                rgb.MAX_ARCHIVE_BYTES,
                rgb.ARCHIVE_MD5,
                deadline,
            )
        with ZipFile(source) as z:
            files = {}
            for f in z.infolist():
                path = PurePosixPath(f.filename)
                if path.name not in names:
                    continue
                if path.name in files or f.file_size > 2**21:
                    raise ValueError("Duplicate or oversized scene.")
                files[path.name] = f
            labels = sorted({PurePosixPath(f.filename).parent.name for f in files.values()})
            if set(files) != names or (len(labels) != 21 if aerial else tuple(labels) != LABELS):
                raise ValueError("Public archive membership does not match.")
            info = dict(labels=labels, counts=counts, manifests=hashes, files={})
            size = 224 if aerial else 64
            for part, keys in groups.items():
                tiles = torch.empty(len(keys), 3, size, size, dtype=torch.uint8)
                y = []
                for i, key in enumerate(keys):
                    _deadline_guard(deadline)
                    f = files[key]
                    y.append(labels.index(PurePosixPath(f.filename).parent.name))
                    with Image.open(BytesIO(z.read(f))) as im:
                        if max(im.size) > 512 or min(im.size) < 64:
                            raise ValueError("Unexpected image size.")
                        tile = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                        tiles[i].copy_(
                            torch.frombuffer(bytearray(tile.tobytes()), dtype=torch.uint8)
                            .reshape(size, size, 3)
                            .permute(2, 0, 1)
                        )
                if set(y) != set(range(len(labels))):
                    raise ValueError("Missing class.")
                info["files"][part] = _save(output, name + "_" + part, tiles, torch.tensor(y))
        _write_json_atomic(output / (name + ".json"), info)
        print(name, counts, flush=True)


def aerial_features(key, enc, x):
    if x.shape[1:] != (3, 224, 224):
        raise ValueError("Use high-resolution RGB tiles at 224 square.")
    x = x.float()
    if key == "terra":
        mu, sd = (87.271, 80.931, 66.667), (58.767, 47.663, 42.631)
    else:
        x = x / 255.0
        mu, sd = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    x = (x - x.new_tensor(mu)[None, :, None, None]) / x.new_tensor(sd)[None, :, None, None]
    if key == "terra":
        z = enc({"RGB": x})[-1].mean(1)
    elif key == "dino":
        z = enc(pixel_values=x).last_hidden_state[:, 0]
    else:
        z = enc(x)
    return F.normalize(z.float(), dim=1)


def aerial_family():
    db = Families()
    for original in registry().select(FAMILY):
        db.register(
            "aerial_rgb", Expert(original.name, original.loader, partial(aerial_features, original.name))
        )
    return db


def classification(p, y, labels):
    n = len(labels)
    cm = torch.bincount(y * n + p.argmax(1), minlength=n * n).reshape(n, n)
    f1 = 2 * cm.diag() / (cm.sum(1) + cm.sum(0)).clamp_min(1)
    return dict(
        n=len(y),
        accuracy=float(cm.diag().sum()) / len(y),
        macro_f1=float(f1.mean()),
        confusion=cm.tolist(),
        f1=dict(zip(labels, f1.tolist())),
        nll=float(F.nll_loss(p.clamp_min(1e-30).log(), y)),
    )


def benchmark(root, local, out, deadline, task):
    if task not in PUBLIC:
        raise ValueError("Choose a public split.")
    bank = root / "studies-v2" / "public"
    info = json.loads((bank / (task + ".json")).read_text())
    if info["manifests"] != list(PUBLIC[task][2]):
        raise ValueError("Wrong public manifests.")
    data = resident({k: read(bank, task + "_" + k, info["files"][k]) for k in SPLITS})
    aerial = task == "ucmerced"
    labels = info["labels"]
    if len(labels) != (21 if aerial else 10):
        raise ValueError("Wrong label count.")
    choices = aerial_family().select("aerial_rgb") if aerial else registry().select(FAMILY, ["dino"])
    report = dict(
        task=task,
        public=info,
        groups={},
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0),
    )
    batch = 16 if aerial else 64
    for e in choices:
        module = EXPERTS[e.name]
        folder = local / e.name
        folder.mkdir()
        import shutil

        filename = module.cfg.MODEL_FILENAME
        shutil.copyfile(root / "cache" / e.name / filename, folder / filename)
        for mode in ("frozen", "lora16") if e.name == "dino" else ("frozen",):
            rows = []
            name = e.name + "-" + mode
            report["groups"][name] = dict(trials=rows)
            for seed in SEEDS[:3]:
                torch.manual_seed(seed)
                enc = e.loader(folder, torch.device(DEVICE), deadline)
                if mode == "frozen":
                    model = Classifier(e, enc, "frozen", len(labels))
                else:
                    model = ranked(e, enc, 16, seed)
                    torch.manual_seed(seed)
                    model.head = torch.nn.Linear(module.cfg.FEATURE_SIZE, len(labels))
                model.to(DEVICE)
                meta = fit(
                    model,
                    data,
                    out / f"{task}-{name}-{seed}",
                    deadline,
                    seed=seed,
                    lr=0.0005,
                    epochs=12,
                    batch=batch,
                    calibrate=False,
                )
                p = scores(model, data, 1.0, deadline, batch)["test"]
                rows.append(
                    dict(seed=seed, fit=meta, test=classification(p, data["test"][1].cpu(), labels))
                )
                save(out, report)
                del model, enc
            report["groups"][name]["accuracy"] = statistics([{"test": r["test"]} for r in rows])["test"]
    save(out, report, True)
