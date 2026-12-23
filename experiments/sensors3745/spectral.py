"""GENLIB material classification with measured airborne band centers."""

import re

import numpy as np
from frontier.data import save
from hl.data import write
from renew.data import fetch

LIBRARIES = {
    "Munich": (
        11193356,
        "e6cfc0878bf702033389f9203c81217c",
        "3cf073b46c64168877465df1ce25c0ca",
    ),
    "Brussels": (
        11181008,
        "995b805b0acdcd31e1d22fa39ebad739",
        "b975929b73806517238b1b84b21cac12",
    ),
}
# Fixed intervals exclude major atmospheric absorption gaps.
GRID = np.concatenate(
    [
        np.linspace(480, 1290, 36),
        np.linspace(1530, 1740, 10),
        np.linspace(2060, 2280, 18),
    ]
)


def parse(header, data):
    text = header.read_text(encoding="latin1")

    def field(key):
        m = re.search(r"(?ms)^" + key + r"\s*=\s*\{(.*?)\}", text)
        if m is None:
            raise ValueError(key)
        return [s.strip() for s in m[1].strip().rstrip(",").split(",")]

    def scalar(key):
        return re.search(r"(?m)^" + key + r"\s*=\s*(.+)$", text)[1].strip()

    if [
        scalar(k)
        for k in (
            "data type",
            "byte order",
            "header offset",
            "bands",
            "wavelength units",
        )
    ] != ["4", "0", "0", "1", "Micrometers"]:
        raise ValueError("Unexpected ENVI metadata")
    nm = np.array(field("wavelength"), float) * 1000
    labels = np.asarray(field("GENLIB_LCH_BuC_MG"))
    a = np.fromfile(data, dtype="<f4").reshape(
        int(scalar("lines")), int(scalar("samples"))
    )
    if (
        a.shape != (len(labels), len(nm))
        or not np.all(np.diff(nm) > 0)
        or nm.min() > GRID.min()
        or nm.max() < GRID.max()
    ):
        raise ValueError("Invalid spectral grid")
    return a, nm, labels


def features(a, nm):
    from scipy.interpolate import interp1d

    physical = interp1d(nm, a, axis=1, bounds_error=True)(GRID)
    indexed = interp1d(np.linspace(0, 1, len(nm)), a, axis=1)(np.linspace(0, 1, 64))

    def norm(x):
        return (x - x.mean(1, keepdims=True)) / np.maximum(
            x.std(1, keepdims=True), 1e-6
        )

    return np.hstack([norm(indexed), norm(physical)])


def spectra(bank, cache, deadline):
    arrays = {}
    for city, (record, h, s) in LIBRARIES.items():
        paths = [
            fetch(
                cache,
                "genlib",
                f"{city}_GT.{ext}",
                deadline,
                record=record,
                expected=expected,
            )
            for ext, expected in [("hdr", h), ("sli", s)]
        ]
        arrays[city] = parse(*paths)
    labels = sorted(
        set(arrays["Munich"][2])
        & set(arrays["Brussels"][2])
        & {"Metal", "Mineral", "Plastic", "Vegetation", "Ceramic"}
    )
    if len(labels) < 2:
        raise ValueError("No common material vocabulary")
    write(bank / "classes.json", {"labels": labels, "nm": GRID.tolist()})
    for city, (a, nm, y) in arrays.items():
        keep = np.isin(y, labels) & np.isfinite(a).all(1)
        x = features(a[keep], nm)
        target = np.array([labels.index(v) for v in y[keep]])
        _, unique = np.unique(a[keep], axis=0, return_index=True)
        x, target = x[unique], target[unique]
        if len(set(target)) != len(labels):
            raise ValueError("Missing material")
        if city == "Munich":
            rng = np.random.default_rng(41)
            valid = np.zeros(len(target), bool)
            for c in range(len(labels)):
                ids = rng.permutation(np.flatnonzero(target == c))
                if len(ids) < 2:
                    raise ValueError("Too few examples")
                valid[ids[: max(1, len(ids) // 5)]] = True
            splits = {"train": ~valid, "validation": valid}
        else:
            splits = {"test": np.ones(len(target), bool)}
        for part, mask in splits.items():
            save(
                bank, "spectra-" + part, x[mask], target[mask], [city] * int(mask.sum())
            )
