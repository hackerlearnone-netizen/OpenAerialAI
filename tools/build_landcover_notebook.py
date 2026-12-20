"""Build a self-contained Colab notebook from the reviewed v0.15 setup and local sources."""
import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
SETTINGS = '''# @title 1. Choose stages and confirm the actual review in a private copy
MODE = "core" # @param ["core","all","rgb","cascade","external","spectral","extensions"]
APPROVAL_REFERENCE = "" # @param {type:"string"}
APPROVED_MODE = "" # @param {type:"string"}
RIGHTS_DEPENDENCIES_AND_UNITS_REVIEWED = False # @param {type:"boolean"}
AVAILABLE_COMPUTE_UNITS = 0.0 # @param {type:"number"}
APPROVED_ESTIMATE_UNITS = 0.0 # @param {type:"number"}
UNITS_PER_HOUR = 0.0 # @param {type:"number"}
'''
GATE = '''# @title 2. Verify, prepare and run the selected stages once
from math import isfinite
groups = {"core": ["rgb", "cascade"], "extensions": ["external", "spectral"]}
groups["all"] = groups["core"] + groups["extensions"]
groups.update({name: [name] for name in groups["all"]})
if (MODE not in groups or APPROVED_MODE != MODE
        or not isinstance(APPROVAL_REFERENCE, str) or not 0 < len(APPROVAL_REFERENCE.strip()) <= 160
        or len(APPROVAL_REFERENCE) > 160 or RIGHTS_DEPENDENCIES_AND_UNITS_REVIEWED is not True):
    raise PermissionError("Review and approve this exact mode before any setup.")
stages = groups[MODE]
if (any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in
        (AVAILABLE_COMPUTE_UNITS, APPROVED_ESTIMATE_UNITS, UNITS_PER_HOUR))
        or APPROVED_ESTIMATE_UNITS > AVAILABLE_COMPUTE_UNITS):
    raise ValueError("Review actual rate, balance and total estimate.")
spatial = True
import base64
'''
PREFLIGHT = '''    preflight = """
import sys
from pathlib import Path
import torch
from PIL import Image
from openaerialai.environment_gpu import _archive_identity
from openaerialai.environment_spatial_data import read_spatial_manifests
from openaerialai.landcover_data import read_rgb
archive, folder = map(Path, sys.argv[1:3])
deadline = float(sys.argv[3])
regions, _ = read_spatial_manifests(folder, deadline)
_archive_identity(archive, deadline)
splits, _, _ = read_rgb(archive, regions, torch, Image, deadline)
print("Verified distinct RGB samples before large downloads", {k: len(v[1]) for k, v in splits.items()})
"""
    task([python, "-c", preflight, str(archive_path), str(spatial_folder), str(setup_deadline)])
    state["rgb_preflight"] = "passed"
    save_state()
'''
OPTIONAL = '''    if "external" in stages:
        fetch_fixed("https://huggingface.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip",
                    work / "UCMerced_LandUse.zip", 600*1024**2,
                    "06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb")
    if "spectral" in stages:
        fetch_fixed("https://zenodo.org/records/7711810/files/EuroSAT_MS.zip?download=1",
                    work / "EuroSAT_MS.zip", 2400*1024**2, "091174add3c8e680a49244acf185b9f0", "md5")
'''
RUN = '''    selected = "+".join(stages)
    inputs = dict(work=str(work), stages=stages, approval="APPROVE_LANDCOVER_" + selected,
                  review="REVIEWED_SOURCES_WEIGHTS_TERMS_AND_UNITS_" + selected,
                  reference=APPROVAL_REFERENCE, rate=UNITS_PER_HOUR)
    script = """
import json, sys
from openaerialai.landcover_suite import run
run(**json.load(sys.stdin))
"""
    subprocess.run([python, "-c", script], input=json.dumps(inputs), text=True, check=True,
                   env=child_env, timeout=960+600*len(stages))
    state["state"] = "complete"
except BaseException:
    state["state"] = "stopped_without_retry"
    raise
finally:
    save_state()
    completed = sorted((work / "reports").glob("*.json"))
    if completed:
        bundle = work / ("landcover-" + MODE + "-" + work.name[-8:] + ".zip")
        with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED) as out:
            for report in completed:
                out.write(report, report.name)
        print("Completed reports:", [p.name for p in completed])
        print("Save this ZIP before disconnecting:", bundle)
        for report in completed:
            result = json.loads(report.read_text())
            print(report.stem, "| accuracy | supported macro F1 | median pass (s)")
            for name, row in result["methods"].items():
                print(f"{name:10} {row['accuracy']:.2%} {row['macro_f1_supported']:.4f}",
                      row.get("median_seconds", "untimed"))
            if report.stem == "cascade":
                row = result["methods"]["cascade"]
                print("Threshold", result["threshold"], "calls", row["calls"],
                      "savings (%)", round(row["savings_vs_pair_pct"], 2), "targets met", result["targets_met"])
'''
INTRO = """# OpenAerialAI | Land cover 1
Read docs/LANDCOVER_SUITE.md before authorizing a run. Start with **core** for ten classes and conditional inference. **all** adds two optional datasets. For parallel work use separate runtimes with non-overlapping modes. One L4 or A100 per session.

After actual approval, type the selected mode again in APPROVED_MODE, enter a private approval reference, confirm review and enter the reviewed balance, estimate and rate. Run the two cells in order. The source snapshot is embedded. Setup downloads the selected archives and reviewed dependencies. Save the printed reports ZIP in Files, record billing and disconnect. No automatic retry.
"""


def snapshot():
    buf = io.BytesIO()
    hashes = {}
    with zipfile.ZipFile(buf, "w") as z:
        for path in [ROOT / "pyproject.toml", *sorted((ROOT / "src/openaerialai").glob("*.py"))]:
            name = path.relative_to(ROOT).as_posix()
            data = path.read_text(encoding="utf-8").encode()
            hashes[name] = hashlib.sha256(data).hexdigest()
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    return hashes, base64.b64encode(buf.getvalue()).decode()


def build():
    nb = json.loads((NB / "colab_efficiency_v015.ipynb").read_text(encoding="utf-8"))
    template = "".join(nb["cells"][2]["source"])
    hashes, payload = snapshot()
    s = GATE + template[template.index("from pathlib import Path"):template.index("SOURCE_HASHES =")]
    s += "SOURCE_HASHES = " + json.dumps(hashes, indent=4) + "\n"
    s += 'PAYLOAD = (\n' + ''.join(f'    "{line}"\n' for line in textwrap.wrap(payload, 120)) + ')\n'
    s += template[template.index("SETUP_SECONDS ="):template.index("    repo_zip =")].replace(
        "SETUP_SECONDS = 900", 'SETUP_SECONDS = 900 + 600*len(set(stages) & {"external","spectral"})'
    ).replace("openaerialai-v015-", "landcover-")
    s += '    repo_zip = work / "source.zip"\n    repo_zip.write_bytes(base64.b64decode(PAYLOAD, validate=True))\n'
    first = template.index('    fetch_fixed("https://huggingface.co/facebook')
    end = template.index("    spatial_folder =")
    s += template[template.index("    verified ="):first]
    ready = template.index("    remaining()", end)
    s += template[end:ready] + PREFLIGHT
    s += '    if stages != ["spectral"]:\n' + textwrap.indent(template[first:end], "    ")
    s += OPTIONAL + template[ready:template.index("    inputs =")] + RUN
    for i, (cell, value) in enumerate(zip(nb["cells"], (INTRO, SETTINGS, s), strict=True)):
        cell["id"] = f"landcover-{i}"
        cell["source"] = value.splitlines(True)
        if i:
            compile(value, "landcover", "exec")
    return nb


if __name__ == "__main__":
    (NB / "colab_landcover.ipynb").write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
