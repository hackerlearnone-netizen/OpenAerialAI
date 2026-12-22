import numpy as np
import pytest

from tools import router_v9 as router


def test_multitask():
    index = {
        "schema": 2,
        "private": True,
        "models": {
            "maps23/land": {"task": "land"},
            "13-fcos": {"task": "detection", "validation": 0.2},
            "13-context": {"task": "detection", "validation": 0.21},
            "fusion/gated": {"task": "fusion"},
            "change/difference": {"task": "change"},
        },
    }

    def stream(layout, n, dtype):
        return {
            "channels": layout,
            "ids": ["A"],
            "aligned": True,
            "x": np.zeros((1, n, 512, 512), dtype=dtype),
        }

    rgb = stream("R,G,B", 3, np.uint8)
    flood = stream("VV,VH,B4,B3,B2,B8", 6, np.float32)
    change = stream("R1,G1,B1,R2,G2,B2", 6, np.uint8)
    scenes = router.run([rgb, change, flood], index, vision=lambda k, x: {})
    assert set(scenes["A"]) == {"land", "detection", "fusion", "change"}
    assert scenes["A"]["detection"]["expert"] == "13-context"
    for bad in [
        dict(flood, aligned=False),
        dict(rgb, tasks=["fusion"]),
        dict(flood, x=flood["x"] + 2),
        dict(rgb, channels="unknown"),
    ]:
        with pytest.raises(ValueError):
            router.plan([bad], index)
    with pytest.raises(ValueError):
        router.plan([rgb, rgb], index)


def test_sensor_declarations():
    rp = router.registry.rp
    index = {"schema": 2, "private": True, "models": {}}
    catalog = rp.read(rp.RELEASE / "manifest.json")["models"]
    inputs = []
    for task, (_, _, channels) in rp.PROTOCOLS.items():
        for c in rp.shortlist(task, catalog):
            key = c["reference"]
            index["models"][key] = catalog[key]
        row = catalog[key]
        inputs.append(
            {
                "x": np.zeros((1, *row["shape"])),
                "channels": channels,
                "source": row["source"],
                "ids": ["A"],
            }
        )

    def predict(ref, x):
        return np.ones((len(x), len(catalog[ref]["labels"]))) / len(
            catalog[ref]["labels"]
        )

    assert set(router.run(inputs, index, predict=predict)["A"]) == set(rp.PROTOCOLS)
