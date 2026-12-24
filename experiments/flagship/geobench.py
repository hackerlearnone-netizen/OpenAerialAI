"""GEO-Bench-2 Burn Scars: official loading, tiled metric, HPO and five repeats."""

import gc
from math import isfinite, isqrt
from random import Random
from statistics import mean, stdev

import kornia.augmentation as K
import torch
from geobench_v2.datamodules.burn_scars import GeoBenchBurnScarsDataModule
from hl.checkpoint import Pause, check
from hl.data import load, write
from lightning import Callback, Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from terratorch.models.backbones import prithvi_vit as pv
from terratorch.models.model import ModelOutput
from terratorch.tasks import SemanticSegmentationTask
from torch import nn
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

from .data import base_path
from .runner import freeze_json

EPOCHS = 50
PATIENCE = 10
HPO_TRIALS = 16
REPEAT_SEEDS = (205, 913, 1829, 2007, 2254)
PHYSICAL_BATCH = 4
MONITOR = "val/mIoU"


def search_plan():
    """Predeclare a reproducible search in the published LR and batch space."""
    rng = Random(0)
    batches = [8, 16, 32] * 5 + [8]
    rng.shuffle(batches)
    return [{"lr": 10 ** rng.uniform(-6, -3), "batch_size": batch} for batch in batches]


class BurnData(GeoBenchBurnScarsDataModule):
    def setup_image_size_transforms(self):
        # GEO-Bench-2: crop only during training; score the full validation/test grid.
        return (
            K.AugmentationSequential(
                K.RandomCrop((224, 224), keepdim=True), data_keys=None
            ),
            nn.Identity(),
            nn.Identity(),
        )

    def setup(self, stage=None):
        super().setup(stage)
        for split, expected in {"train": 524, "val": 160, "test": 120}.items():
            dataset = getattr(self, f"{split}_dataset", None)
            if dataset is not None and len(dataset) != expected:
                raise ValueError(
                    f"Unexpected GEO-Bench-2 split {split}: {len(dataset)}"
                )


class FlagshipBurn(nn.Module):
    """The project's Prithvi encoder and normalized patch-wise burn head."""

    def __init__(self, weights):
        super().__init__()
        self.encoder = pv.prithvi_eo_v2_300(pretrained=False, num_frames=1)
        raw = torch.load(weights, map_location="cpu", weights_only=True)
        filtered = pv.checkpoint_filter_fn_vit(
            raw, self.encoder, self.encoder.pretrained_bands, self.encoder.model_bands
        )
        self.encoder.load_state_dict(filtered, strict=True)
        self.head = nn.Conv2d(1024, 2, 1)

    def forward(self, image, **_):
        # The official datamodule already applied per-band Z-score normalization.
        tokens = self.encoder(image)[-1][:, 1:]
        size = isqrt(tokens.shape[1])
        features = tokens.transpose(1, 2).float().reshape(len(image), 1024, size, size)
        logits = self.head(F.normalize(features, dim=1))
        return ModelOutput(
            output=F.interpolate(
                logits, image.shape[-2:], mode="bilinear", align_corners=False
            )
        )


class PauseAfterBatch(Callback):
    def __init__(self, deadline):
        self.deadline = deadline
        self.paused = False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        try:
            check(self.deadline)
        except Pause:
            self.paused = True
            trainer.should_stop = True

    def on_test_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        check(self.deadline)


def fit_one(data_root, weights, folder, config, seed, deadline, *, include_test):
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "result.json"
    freeze_json(
        folder / "fit-config.json",
        {"seed": seed, "include_test": include_test, **config},
    )
    if done.exists():
        result = load(done)
        if include_test and digest(folder / "best.ckpt") != result["checkpoint_sha256"]:
            raise ValueError(f"Changed candidate weights: {folder}")
        return result
    check(deadline)
    seed_everything(seed, workers=True)
    dm = BurnData(
        root=str(data_root),
        img_size=512,
        batch_size=PHYSICAL_BATCH,
        eval_batch_size=1,
        num_workers=2,
        train_augmentations="default",
        eval_augmentations="default",
        download=False,
    )
    task = SemanticSegmentationTask(
        model=FlagshipBurn(weights),
        model_args={"num_classes": 2},
        ignore_index=2,
        loss=["ce", "dice"],
        lr=config["lr"],
        optimizer="AdamW",
        optimizer_hparams={"weight_decay": 0.01},
        plot_on_val=False,
        tiled_inference_on_testing=True,
        tiled_inference_on_validation=True,
        tiled_inference_parameters={"crop": 224, "stride": 192, "batch_size": 4},
    )
    best = ModelCheckpoint(
        dirpath=folder,
        filename="best",
        monitor=MONITOR,
        mode="max",
        save_top_k=1,
        save_weights_only=True,
        enable_version_counter=False,
        auto_insert_metric_name=False,
    )
    latest = ModelCheckpoint(
        dirpath=folder,
        save_last=True,
        save_top_k=0,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
        enable_version_counter=False,
    )
    early = EarlyStopping(monitor=MONITOR, mode="max", patience=PATIENCE)
    pause = PauseAfterBatch(deadline)
    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        max_epochs=EPOCHS,
        accumulate_grad_batches=config["batch_size"] // PHYSICAL_BATCH,
        callbacks=[early, best, latest, pause],
        logger=False,
        num_sanity_val_steps=0,
        default_root_dir=folder,
        enable_model_summary=False,
    )
    previous = folder / "last.ckpt"
    trained = folder / "trained.json"
    if not trained.exists():
        trainer.fit(
            task, datamodule=dm, ckpt_path=str(previous) if previous.is_file() else None
        )
        if pause.paused or (trainer.current_epoch < EPOCHS and not early.stopped_epoch):
            raise Pause(
                f"Training paused at {folder.name}; resume to finish this trial"
            )
        if best.best_model_score is None or not (folder / "best.ckpt").is_file():
            raise ValueError(f"Missing validation winner: {folder}")
        value = float(best.best_model_score)
        if not isfinite(value):
            raise ValueError(f"Non-finite validation score: {folder}")
        write(
            trained,
            {
                "validation_miou": value,
                "checkpoint_sha256": digest(folder / "best.ckpt"),
            },
        )
    result = load(trained)
    if digest(folder / "best.ckpt") != result["checkpoint_sha256"]:
        raise ValueError(f"Changed validation winner: {folder}")
    if include_test:
        check(deadline)
        metrics = trainer.test(
            task, datamodule=dm, ckpt_path=str(folder / "best.ckpt"), weights_only=True
        )
        result["test_miou"] = float(metrics[0]["test/mIoU"])
        if not isfinite(result["test_miou"]):
            raise ValueError(f"Non-finite test score: {folder}")
    write(done, dict(result, seed=seed, **config))
    previous.unlink(missing_ok=True)
    if not include_test:
        (folder / "best.ckpt").unlink(missing_ok=True)
    return load(done)


def evaluate_burn(root, out, deadline):
    data_root = root / "data/geobenchv2/burn_scars"
    ready = load(root / "geobench2-burn-ready.json")
    weights, sha = base_path(root, "prithvi_300")
    if sha != ready["base_sha256"] or digest(weights) != sha:
        raise ValueError("Changed Prithvi base checkpoint")
    freeze_json(out / "data.json", ready)
    configs = search_plan()
    freeze_json(
        out / "burn-protocol.json",
        {
            "trials": configs,
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "seeds": list(REPEAT_SEEDS),
            "physical_batch": PHYSICAL_BATCH,
        },
    )
    trials = []
    for i, config in enumerate(configs):
        check(deadline)
        print(f"Burn Scars validation trial {i + 1}/{HPO_TRIALS}", flush=True)
        trials.append(
            fit_one(
                data_root,
                weights,
                out / f"hpo-{i:02}",
                config,
                0,
                deadline,
                include_test=False,
            )
        )
        gc.collect()
        torch.cuda.empty_cache()
    chosen = max(range(HPO_TRIALS), key=lambda index: trials[index]["validation_miou"])
    selection = {
        "trial": chosen,
        "config": configs[chosen],
        "validation_miou": trials[chosen]["validation_miou"],
    }
    freeze_json(out / "selection.json", selection)
    runs = []
    for seed in REPEAT_SEEDS:
        check(deadline)
        print(f"Burn Scars full fine-tuning and test, seed {seed}", flush=True)
        runs.append(
            fit_one(
                data_root,
                weights,
                out / f"seed-{seed}",
                configs[chosen],
                seed,
                deadline,
                include_test=True,
            )
        )
        gc.collect()
        torch.cuda.empty_cache()
    scores = [run["test_miou"] for run in runs]
    return {
        "metric": "Multiclass_Jaccard_Index",
        "score": mean(scores),
        "std": stdev(scores),
        "selection": selection,
        "runs": runs,
        "test_samples": 120,
        "model": "Prithvi-300M with OpenAerialAI linear segmentation head; full fine-tuning",
    }
