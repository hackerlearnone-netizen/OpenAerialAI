import json

from build_kaggle_renew2 import ROOT, build

if __name__ == "__main__":
    for train, mode in [(False, "prepare"), (True, "queue")]:
        (ROOT / "notebooks" / f"kaggle_vehicle_e2e_{mode}.ipynb").write_text(
            json.dumps(build(train, "vehicle_e2e"), indent=1) + "\n", encoding="utf8"
        )
