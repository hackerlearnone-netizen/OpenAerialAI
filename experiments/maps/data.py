"""CPU staging of full-resolution source archives into split-specific uint8 tensors."""

import io
from pathlib import PurePosixPath
from zipfile import ZipFile

import torch
from hl.checkpoint import check
from hl.data import LAND, fetch, load, write
from PIL import Image, ImageDraw

from openaerialai.tracks.prepare import _publish, _save, digest
from openaerialai_studies.public import SPLITS

LAND_URL = "https://huggingface.co/datasets/isp-uv-es/landcover-ai-taco/resolve/cfacfca68c01022f2a9404e9321daaca0a10e3d0/landcover-ai.zip"
VIS = "https://huggingface.co/datasets/myn0908/Visdrone2019DET/resolve/ee2dea283ac551936c2d356c7e74373b56e61152/VisDrone2019-DET-"
SOURCE = {
    "land": (LAND_URL, "554806825d20078c3eb2cf7be56e5746e96e51b1fb8f1762c1afbe80fca6ea8e"),
    "train": (VIS + "train.zip", "86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84"),
    "validation": (VIS + "val.zip", "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9"),
    "test": (VIS + "test-dev.zip", "78b0c5078a14ee43d0b803a354e76016d7260d1704cfd1c2dc821858d839e261"),
}
WEIGHTS = {
    "seg": ("resnet18-f37072fd.pth", "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    "det": (
        "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
        "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384",
    ),
}
OBJECTS = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
HEIGHT, WIDTH = 448, 768
SIDE = 320


def pixels(im):
    return (
        torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
        .reshape(im.height, im.width, 3)
        .permute(2, 0, 1)
    )


def land_pair(image, mask):
    from rasterio.io import MemoryFile

    with Image.open(io.BytesIO(image)) as im, MemoryFile(mask) as mem, mem.open() as ds:
        if im.size != (ds.width, ds.height) or ds.count != 1:
            raise ValueError("Land image/mask mismatch")
        x = pixels(im.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))
        a = ds.read(1)
        if a.min() < 0 or a.max() >= len(LAND):
            raise ValueError("Unknown land code")
        y = Image.fromarray(a.astype("uint8")).resize((SIDE, SIDE), Image.Resampling.NEAREST)
        return x, torch.frombuffer(bytearray(y.tobytes()), dtype=torch.uint8).reshape(SIDE, SIDE)


def land_rows(z):
    import pyarrow.parquet as pq

    rows = pq.read_table(io.BytesIO(z.read("METADATA/sample.parquet"))).to_pylist()
    if (
        len({r["ml:tile_id"] for r in rows}) != 10674
        or len({r["internal:relative_path"] for r in rows}) != 10674
    ):
        raise ValueError("Duplicate or missing land tiles")
    return rows


def land(z, rows, split, deadline):
    subset = [r for r in rows if r["ml:split"] == split]
    n = len(subset)
    if n != dict(train=7470, validation=1602, test=1602)[split]:
        raise ValueError("Land split changed")
    x = torch.empty(n, 3, SIDE, SIDE, dtype=torch.uint8)
    y = torch.empty(n, SIDE, SIDE, dtype=torch.uint8)
    for i, row in enumerate(subset):
        check(deadline)
        base = "DATA/" + str(row["internal:relative_path"]) + "/"
        x[i], y[i] = land_pair(z.read(base + "image.jpg"), z.read(base + "label.tif"))
        if i % 500 == 0:
            print("Land", split, i, n, flush=True)
    return x, y, [r["ml:tile_id"] for r in subset]


def letterbox(im, text):
    w, h = im.size
    scale = min(WIDTH / w, HEIGHT / h)
    nw, nh = round(w * scale), round(h * scale)
    left, top = (WIDTH - nw) // 2, (HEIGHT - nh) // 2
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (114, 114, 114))
    canvas.paste(im.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    boxes = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        a, b, c, d, valid, cls = map(int, line.strip().split(",")[:6])
        if not 0 <= cls <= 11:
            raise ValueError("Unknown VisDrone category")
        x1, y1, x2, y2 = max(0, a), max(0, b), min(w, a + c), min(h, b + d)
        if x2 <= x1 or y2 <= y1:
            continue
        box = [left + x1 * nw / w, top + y1 * nh / h, left + x2 * nw / w, top + y2 * nh / h]
        if not valid or cls in (0, 11):
            ImageDraw.Draw(canvas).rectangle(box, fill=(114, 114, 114))
        else:
            boxes.append([cls, *box])
    return pixels(canvas), boxes, [w, h, nw, nh, left, top]


def drone(z, split, deadline):
    paths = [p for p in z.namelist() if p.endswith(".jpg") and PurePosixPath(p).parent.name == "images"]
    n = len(paths)
    if n != dict(train=6471, validation=548, test=1610)[split]:
        raise ValueError("VisDrone split changed")
    for i, path in enumerate(sorted(paths)):
        check(deadline)
        p = PurePosixPath(path)
        annotation = str(p.parent.parent / "annotations" / (p.stem + ".txt"))
        with Image.open(io.BytesIO(z.read(path))) as im:
            x, boxes, shape = letterbox(im, z.read(annotation).decode("utf-8-sig"))
        if i % 500 == 0:
            print("Drone", split, i, n, flush=True)
        yield x, (p.stem, boxes, shape)


def pack_drone(z, split, bank, deadline):
    # Write a bounded stream, without holding the entire training set in CPU RAM.
    path = bank / f"drone_{split}.bin"
    tmp = path.with_suffix(".pending")
    rows = []
    with tmp.open("wb") as f:
        for x, row in drone(z, split, deadline):
            f.write(x.contiguous().numpy().tobytes())
            rows.append(row)
    tmp.replace(path)
    return dict(file=path.name, sha=digest(path), rows=rows)


def prepare(root, local, deadline, source):
    from .models import build

    bank = root / "maps-v1" / "data"
    bank.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True)
    torch.set_num_threads(2)
    ready = dict(source=source, land={}, drone={})
    burn = root / "hl-v1" / "data"
    if (burn / "burn.json").is_file():
        ready["burn"] = load(burn / "burn.json")
        for s, sha in ready["burn"]["files"].items():
            if digest(burn / f"burn_{s}.safetensors") != sha:
                raise ValueError("Damaged H-L burn data")
    for key, (name, sha) in WEIGHTS.items():
        file = bank / name
        if not file.exists():
            fetch("https://download.pytorch.org/models/" + name, local / name, sha, deadline)
            _publish(local / name, file)
        model = build("drone" if key == "det" else "land", bank)
        with torch.no_grad():
            model.eval()
            model(torch.zeros(1, 3, HEIGHT, WIDTH) if key == "det" else torch.zeros(1, 3, SIDE, SIDE))
        del model
        print("Verified", name, flush=True)
    for task in ("land", "drone"):
        seen = set()
        for s in SPLITS:
            check(deadline)
            key = "land" if task == "land" else s
            url, sha = SOURCE[key]
            manifest = bank / f"{task}_{s}.json"
            if not manifest.exists():
                archive = local / (key + ".zip")
                if not archive.exists():
                    fetch(url, archive, sha, deadline)
                with ZipFile(archive) as z:
                    if task == "land":
                        x, y, ids = land(z, land_rows(z), s, deadline)
                        info = dict(
                            file=f"land_{s}.safetensors", sha=_save(bank, "land_" + s, x, y), rows=ids
                        )
                        del x, y
                    else:
                        info = pack_drone(z, s, bank, deadline)
                write(manifest, dict(info, archive=sha))
            info = load(manifest)
            if info["archive"] != sha or digest(bank / info["file"]) != info["sha"]:
                raise ValueError("Damaged " + task + " " + s)
            ids = [row if task == "land" else row[0] for row in info["rows"]]
            if seen.intersection(ids) or len(ids) != len(set(ids)):
                raise ValueError("Overlapping image IDs")
            seen.update(ids)
            ready[task][s] = dict(count=len(ids), manifest=digest(manifest))
    write(bank / "ready.json", ready)
    print("Ready for Maps", flush=True)
