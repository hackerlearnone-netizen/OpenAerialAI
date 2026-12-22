import numpy as np
import requests
from hl.checkpoint import check
from PIL import Image

from openaerialai.tracks.prepare import digest

UAV = "https://huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M/resolve/ad1cfbe161c183cfdee26f6c42c6fff6552a54dc/"
IMAGES = ("UAV-benchmark-M.zip", "e82675c938e4e6bd65b4533dba2fb6a028e3e60bd3577cc2f3031504bd585b08")
PARTS = ("train", "validation", "test")


def fetch(path, url, sha, deadline):
    if path.exists() and digest(path) == sha:
        return path
    tmp = path.with_suffix(".partial")
    print("Fetching", path.name, flush=True)
    for attempt in range(4):
        check(deadline)
        start = tmp.stat().st_size if tmp.exists() else 0
        if start and digest(tmp) == sha:
            tmp.replace(path)
            return path
        try:
            with requests.get(
                url, headers={"Range": f"bytes={start}-"} if start else {}, stream=True, timeout=90
            ) as r:
                if r.status_code == 416:
                    tmp.unlink(missing_ok=True)
                    continue
                r.raise_for_status()
                if not r.url.startswith("https://"):
                    raise ValueError("Unexpected redirect")
                if r.status_code == 206 and not r.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-"
                ):
                    raise ValueError("Wrong byte range")
                with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(2**20):
                        check(deadline)
                        if f.tell() + len(chunk) > 7 * 1024**3:
                            raise ValueError("Oversized source")
                        f.write(chunk)
            if digest(tmp) != sha:
                tmp.unlink()
                raise ValueError("SHA mismatch " + path.name)
            tmp.replace(path)
            return path
        except requests.RequestException:
            if attempt == 3:
                raise
    raise ValueError("Incomplete download " + path.name)


def rgb(im, side):
    return np.asarray(im.convert("RGB").resize((side, side), Image.Resampling.BILINEAR)).transpose(
        2, 0, 1
    )
