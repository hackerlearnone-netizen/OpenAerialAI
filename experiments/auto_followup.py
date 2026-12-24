"""Private parallel evaluation, kept outside the frozen Auto01 snapshot."""

import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from auto_e2e import SEED, expert, load_candidate
from dg.data import CLASSES, PARQUET, RESISC
from flagship.runner import freeze_json
from hl.checkpoint import Pause, check
from hl.data import fetch, load, write
from safetensors import safe_open

from openaerialai.adaptation import gpu_matches
from openaerialai.landcover_data import LABELS
from openaerialai.tracks.prepare import digest, read
from openaerialai_studies.public import PUBLIC, SPLITS, validate

REMOTE = "https://huggingface.co/datasets/isaaccorley/resisc45/resolve/883edc0eee77b2c84225472f10f126e3ed83fa6e/resisc45-"
HASHES = (
    "ecfa963be4d85eac83665f8be8634abcb4fe6f3546472cc0e87999e2cab4449b",
    "08d81f642526bec240589000af7f49a47e8d071a6e7925b0f36246a78ab64342",
    "e0927e80130b47317a2f18520d98382b6fc56f0d3edd3345140f7d02267c3805",
)
LANES = ("ms", "resisc45")


def cached(out, url, name, sha, end):
    check(end)
    path = out / name
    if not path.exists() or digest(path) != sha:
        print("Checking source", name, flush=True)
        try:
            fetch(url, path, sha, end)
        except TimeoutError:
            check(end)
            raise
    check(end)
    return path


def match(groups, ids, counts):
    validate(groups, counts)
    validate(ids, counts)
    matrix = [[len(set(ids[k]) & set(groups[j])) for j in SPLITS] for k in SPLITS]
    if any(matrix[i][i] != n for i, n in enumerate(counts)):
        raise ValueError(
            f"Different split memberships (cache rows vs public columns): {matrix}"
        )
    return matrix


def audit(root, out, key, info, end):
    if key == "resisc45":
        if info["revision"] != RESISC or info["labels"] != CLASSES:
            raise ValueError("Unexpected RESISC cache")
        prefix, counts, hashes = REMOTE, tuple(v[0] for v in PARQUET.values()), HASHES
    else:
        prefix, counts, hashes = PUBLIC["eurosat"]
        if info["manifests"] != list(hashes) or info["labels"] != list(LABELS):
            raise ValueError("Unexpected EuroSAT MS cache")
    groups, ids = {}, {}
    for part, suffix, sha in zip(SPLITS, ("train", "val", "test"), hashes, strict=True):
        path = cached(out, prefix + suffix + ".txt", part + ".txt", sha, end)
        groups[part] = [Path(s).stem for s in path.read_text().splitlines()]
        data = root / "dg-v1/data" / f"{key}_{part}.safetensors"
        if digest(data) != info["files"][part]:
            raise ValueError("Cache differs from Champions01")
        with safe_open(str(data), framework="pt") as f:
            y = f.get_tensor("y").tolist()
        if key == "resisc45":
            import pyarrow.parquet as pq

            path = cached(
                out,
                RESISC + part + "-00000-of-00001.parquet",
                part + ".parquet",
                PARQUET[part][1],
                end,
            )
            rows = pq.read_table(path, columns=["image_id", "label"]).to_pydict()
            ids[part] = [Path(s).stem for s in rows["image_id"]]
            if rows["label"] != y:
                raise ValueError("Changed RESISC row order")
        else:
            # dg.spectral built the checksummed cache in public manifest order.
            ids[part] = groups[part]
        if [s.rsplit("_", 1)[0] for s in ids[part]] != [info["labels"][i] for i in y]:
            raise ValueError("Label map mismatch")
    validate(groups, counts)
    report = {
        "sha256": list(hashes),
        "counts": list(counts),
        "verification": "pinned manifests, cache checksums and label sequence",
    }
    if key == "resisc45":
        report["membership"] = match(groups, ids, counts)
    return report


def spectral(root, ready, end):
    folder = root / "champions-v1/runs/champions01"
    weights = load(folder / "weights.json")
    policies = load(folder / "router_v2.json")
    panels = {}
    for k in ("ms13", "ms6"):
        labels = ready["inputs"]["ms"]["labels"]
        p = policies[k]["policy"]
        if (
            ready["panels"][k]["labels"] != labels
            or not 1 <= len(p["order"]) <= 3
            or len(p["thresholds"]) != len(p["order"]) - 1
        ):
            raise ValueError("Invalid spectral policy")
        files = {}
        for name in sorted({p["baseline"], *p["order"]}):
            check(end)
            rel = f"{k}-champions-{SEED}/{name}/best.safetensors"
            row = weights[rel]
            if (row["task"], row["seed"], row["expert"], row["labels"]) != (
                "ms",
                SEED,
                name,
                labels,
            ):
                raise ValueError("Unexpected expert")
            record = {
                "labels": labels,
                "file": (folder / rel).relative_to(root).as_posix(),
                "sha": row["sha256"],
            }
            model = expert(root, k, name, record, end)
            with torch.inference_mode():
                z = model(torch.ones(1, 13, 64, 64, dtype=torch.int16))
                if z.shape != (1, len(labels)) or not torch.isfinite(z).all():
                    raise ValueError("Invalid spectral logits")
            del model
            files[name] = record
        panels[k] = {"labels": labels, "policy": p, "models": files}
    return panels


def prepare(root, out, key, identity, end):
    base = root / "champions-v1"
    path = base / "data/ready.json"
    if digest(path) != load(base / "runs/champions01/identity.json")["manifest"]:
        raise ValueError("Different Champions data")
    ready = load(path)
    info = ready["inputs"][key]
    report = audit(root, out, key, info, end)
    plan = {
        "identity": identity,
        "audit": report,
        "test": info["files"]["test"],
        "labels": info["labels"],
    }
    if key == "ms":
        plan["spectral"] = spectral(root, ready, end)
    else:
        plan["train"] = info["files"]["train"]
    freeze_json(out / "ready.json", plan)
    print("CPU verified", key, report, flush=True)


class Extended:
    """Route raw EuroSAT MS tensors by input contract, preserve Auto01 for all other inputs."""

    def __init__(self, base):
        self.base = base

    @torch.inference_mode()
    def predict(self, images):
        output = [None] * len(images)
        ms = [
            i
            for i, x in enumerate(images)
            if isinstance(x, torch.Tensor)
            and x.shape == (13, 64, 64)
            and x.dtype == torch.int16
        ]
        other = [i for i in range(len(images)) if i not in ms]
        if other:
            for i, a in zip(
                other, self.base.predict([images[i] for i in other]), strict=True
            ):
                output[i] = a
        if ms:
            x = torch.stack([images[i] for i in ms]).to(self.base.device)
            for i, a in zip(ms, self.base._family("ms13", x, False), strict=True):
                output[i] = a
        return output


@torch.inference_mode()
def panel(model, key, x, y, labels, out, end, lock):
    from geo_eval_harness.results import bootstrap_accuracy

    family = "ms13" if key == "ms" else key
    modes = ["auto", "family", "single"] + (["ms6"] if key == "ms" else [])
    rows = []
    for start in range(0, len(x), 256):
        file = out / f"block-{start}.json"
        if not file.exists():
            block = []
            for i in range(start, min(start + 256, len(x)), 16):
                check(end)
                images = list(x[i : i + 16])
                answers = {"auto": model.predict(images)}
                for mode in modes[1:]:
                    if key == "ms":
                        answers[mode] = model.base._family(
                            "ms6" if mode == "ms6" else family,
                            x[i : i + 16].to(model.base.device),
                            mode == "single",
                        )
                    else:
                        answers[mode] = model.known(
                            key, images, single=mode == "single"
                        )
                for j in range(len(images)):
                    row = {"route": answers["auto"][j].family}
                    for m in modes:
                        value = answers[m][j].value
                        row[m] = (
                            labels.index(value)
                            if isinstance(value, str) and value in labels
                            else -1
                        )
                    block.append(row)
            write(file, {"lock": lock, "start": start, "rows": block})
        saved = load(file)
        if (
            saved["lock"] != lock
            or saved["start"] != start
            or len(saved["rows"]) != min(256, len(x) - start)
        ):
            raise ValueError("Invalid resume block")
        rows.extend(saved["rows"])
        print(key, len(rows), "/", len(x), flush=True)
    results = {}
    for m in modes:
        pred = np.array([r[m] for r in rows])
        score, lo, hi = bootstrap_accuracy(y.numpy(), pred, n_boot=200, seed=0)
        results[m] = {
            "accuracy": float(score),
            "ci95": [float(lo), float(hi)],
            "missing": int((pred == -1).sum()),
        }
    return {
        "n": len(rows),
        "metrics": results,
        "routes": dict(Counter(r["route"] or "abstain" for r in rows)),
        "auto_losses_vs_family": sum(
            r["auto"] != t == r["family"] for r, t in zip(rows, y.tolist(), strict=True)
        ),
        "auto_wins_vs_family": sum(
            r["auto"] == t != r["family"] for r, t in zip(rows, y.tolist(), strict=True)
        ),
    }


def verify_candidate(root, key, ready):
    base = root / "auto-v1/runs/auto01"
    path = base / "plan.json"
    plan = load(path)
    if plan["source"] != ready["identity"]["source"] or load(base / "locked.json")[
        "plan"
    ] != digest(path):
        raise ValueError("Use the matching locked Auto01 candidate")
    if key == "resisc45" and any(
        plan["panels"][key][k] != ready[k] for k in ("train", "test", "labels")
    ):
        raise ValueError("Different Auto01 data")


PREVIOUS_DRIVER = "5466c4af7f26c334f36cf28c95dfc4b093015d6f79f1d2b06ada8b90a3278cfb"


def preflight(device, evaluator):
    print(f"GPU={device!r}, geo-eval-harness={evaluator!r}", flush=True)
    if not any(gpu_matches(k, device) for k in ("L4", "A100", "G4", "H100", "B200")):
        raise ValueError(f"Unsupported GPU {device!r}. Select L4 or A100.")
    if evaluator != "0.5.0":
        raise ValueError(f"Expected geo-eval-harness 0.5.0, got {evaluator!r}")


def evaluate(root, out, key, identity, end):
    preflight(torch.cuda.get_device_name(), version("geo-eval-harness"))
    ready = load(out / "ready.json")
    if ready["identity"] != identity:
        raise ValueError("Repeat CPU checks with matching version")
    verify_candidate(root, key, ready)
    freeze_json(
        out / "run.json",
        {
            "ready": digest(out / "ready.json"),
            "auto": digest(root / "auto-v1/runs/auto01/locked.json"),
        },
    )
    lock = digest(out / "run.json")
    if (out / "summary.json").exists():
        if load(out / "summary.json")["lock"] != lock:
            raise ValueError("Different summary")
        print("Already complete", key, flush=True)
        return
    x, y = read(root / "dg-v1/data", key + "_test", ready["test"])
    if (
        len(x) != ready["audit"]["counts"][-1]
        or y.shape != (len(x),)
        or set(y.tolist()) != set(range(len(ready["labels"])))
    ):
        raise ValueError("Incomplete test")
    base = load_candidate(root, identity["source"], "cuda:0")
    model = base
    if key == "ms":
        if x.shape[1:] != (13, 64, 64) or x.dtype != torch.int16:
            raise ValueError("Expected native EuroSAT MS")
        for k, p in ready["spectral"].items():
            base.labels[k] = p["labels"]
            base.policies[k] = p["policy"]
            for name, record in p["models"].items():
                check(end)
                base.experts[k, name] = expert(root, k, name, record, end).to(
                    base.device
                )
        model = Extended(base)
    result = panel(model, key, x, y, ready["labels"], out, end, lock)
    write(
        out / "summary.json",
        dict(
            result,
            lock=lock,
            audit=ready["audit"],
            candidate="Auto01+MS13" if key == "ms" else "Auto01",
            official_rank=False,
            release_eligible=False,
        ),
    )
    print("Complete", out / "summary.json", result, flush=True)


def main(stage, folder, source, minutes, driver, lane):
    root = Path(folder)
    if (
        stage not in ("prepare", "evaluate")
        or lane not in (*LANES, "both")
        or not 5 <= int(minutes) <= 360
    ):
        raise ValueError("Invalid settings")
    torch.set_num_threads(2)
    end = monotonic() + 60 * int(minutes)
    identity = {"source": source, "driver": driver}
    for key in LANES if lane == "both" else [lane]:
        out = root / "auto-v1/runs/followup01" / key
        out.mkdir(parents=True, exist_ok=True)
        check(end)
        # The previous driver differs only in device preflight. Preserve its existing run lock.
        previous = dict(identity, driver=PREVIOUS_DRIVER)
        existing = out / "ready.json"
        compatible = (
            previous
            if existing.exists() and load(existing)["identity"] == previous
            else identity
        )
        (prepare if stage == "prepare" else evaluate)(root, out, key, compatible, end)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Pause:
        print("Paused. Resume the same lane and revision.", flush=True)
        raise SystemExit(75) from None
