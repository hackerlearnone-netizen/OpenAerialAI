"""2021 ESA WorldCover and aligned Sentinel-2 RGBNIR. Geographically held-out regions."""

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import load, write
from sensors02.training import atomic
from torch import nn

from openaerialai.tracks.prepare import digest

CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
CLASSES = [
    "trees",
    "shrubland",
    "grassland",
    "cropland",
    "built_up",
    "bare",
    "snow_ice",
    "water",
    "wetland",
    "mangroves",
    "moss_lichen",
]
TILES = {
    "train": [(48, 2), (50, 4), (45, 9), (52, 13)],
    "validation": [(48, 11)],
    "test": [(45, 4)],
}


def paths(lat, lon):
    path = "https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/rgbnir/2021/"
    path += f"N{lat:02d}/ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_S2RGBNIR.tif"
    target = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    target += (
        f"ESA_WorldCover_10m_2021_v200_N{lat // 3 * 3:02d}E{lon // 3 * 3:03d}_Map.tif"
    )
    return path, target


def prepare_world(bank, deadline):
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    assets = {}
    lut = np.full(256, 255, dtype=np.uint8)
    lut[CODES] = np.arange(11)
    for part, tiles in TILES.items():
        dst = bank / f"worldcover-{part}.safetensors"
        info = dst.with_suffix(".json")
        if not (info.exists() and dst.exists() and load(info)["sha"] == digest(dst)):
            xs = []
            ys = []
            rows = []
            for lat, lon in tiles:
                src, gt = paths(lat, lon)
                with (
                    rasterio.Env(
                        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                        GDAL_HTTP_MAX_RETRY="4",
                    ),
                    rasterio.open(src) as image,
                    rasterio.open(gt) as labels,
                    WarpedVRT(
                        labels,
                        crs=image.crs,
                        transform=image.transform,
                        width=image.width,
                        height=image.height,
                        resampling=rasterio.enums.Resampling.nearest,
                    ) as truth,
                ):
                    if image.count != 4 or not image.crs:
                        raise ValueError("Expected RGBNIR")
                    for x in range(1024, 11000, 1536):
                        for y in range(1024, 11000, 1536):
                            check(deadline)
                            window = Window(x, y, 256, 256)
                            a = image.read(window=window)
                            b = lut[truth.read(1, window=window)]
                            b[(a == 0).any(0)] = 255
                            if (b != 255).mean() < 0.9:
                                continue
                            xs.append(np.clip(a / 10000.0, 0, 1).astype(np.float16))
                            ys.append(b)
                            rows.append({"image": src, "map": gt, "xy": [x, y]})
                print("WorldCover", part, lat, lon, len(rows), flush=True)
            if not rows:
                raise ValueError("No valid pixels")
            atomic(
                {
                    "x": torch.from_numpy(np.stack(xs)),
                    "y": torch.from_numpy(np.stack(ys)),
                },
                dst,
            )
            write(info, {"rows": rows, "sha": digest(dst)})
        assets[dst.name] = digest(dst)
        assets[info.name] = digest(info)
    return assets


class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()

        def block(c, k):
            return nn.Sequential(
                nn.Conv2d(c, k, 3, padding=1),
                nn.GroupNorm(8, k),
                nn.SiLU(),
                nn.Conv2d(k, k, 3, padding=1),
                nn.GroupNorm(8, k),
                nn.SiLU(),
            )

        self.first = block(4, 32)
        self.mid = block(32, 64)
        self.last = nn.Sequential(block(96, 32), nn.Conv2d(32, 11, 1))

    def forward(self, x):
        a = self.first(x)
        b = self.mid(nn.functional.avg_pool2d(a, 2))
        return self.last(
            torch.cat(
                [
                    a,
                    nn.functional.interpolate(
                        b, size=a.shape[-2:], mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )
        )


@torch.no_grad()
def evaluate_world(net, data, device, deadline):
    cm = torch.zeros(11, 11, dtype=torch.int64)
    for x, y in zip(data[0].split(4), data[1].split(4), strict=True):
        check(deadline)
        p = net(x.to(device).float()).argmax(1).cpu()
        m = y != 255
        cm += torch.bincount(11 * y[m].long() + p[m], minlength=121).view(11, 11)
    union = cm.sum(0) + cm.sum(1) - cm.diag()
    iou = cm.diag() / union.clamp_min(1)
    return {
        "mean_iou": float(iou[union > 0].mean()),
        "iou": {
            name: float(iou[i]) if union[i] else None for i, name in enumerate(CLASSES)
        },
        "support": cm.sum(1).tolist(),
    }
