"""Private sensor and detection experiments. All selection uses validation only."""

import torch
from hl.checkpoint import check, train
from hl.data import load, write
from renew import verify
from safetensors.torch import load_file
from sensors913 import snapshot

from openaerialai.tracks.prepare import digest


def fit(folder, cfg, model, device, deadline, count, loss, evaluate):
    check(deadline)
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "fit.json"
    resume = folder / "resume.pt"
    best = folder / "best.safetensors"
    net = model().to(device)
    if not meta.exists():
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.001)
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"]
            if resume.exists()
            else 0
        )

        def step(ids):
            net.train()
            return loss(net, ids.cpu())

        @torch.no_grad()
        def validate():
            nonlocal epoch
            metrics = evaluate(net.eval(), "validation")
            epoch += 1
            file = folder / f"epoch-{epoch:02d}.safetensors"
            snapshot(net, file)
            write(
                file.with_suffix(".json"), {"sha": digest(file), "validation": metrics}
            )
            print(folder.name, epoch, metrics["score"], flush=True)
            return metrics["score"]

        result = train(
            net,
            opt,
            folder,
            deadline,
            config=cfg,
            count=count,
            device=device,
            loss_fn=step,
            validate=validate,
            maximize=True,
        )
        snapshot(net, best)
        write(meta, {**result, "config": cfg, "sha": digest(best)})
        resume.unlink(missing_ok=True)
    state = load(meta)
    if state["config"] != cfg or state["sha"] != digest(best):
        raise ValueError("Changed model or config")
    if not (folder / "result.json").exists():
        net.load_state_dict(load_file(str(best)))
        with torch.no_grad():
            write(folder / "result.json", evaluate(net.eval(), "test"))
    return verify(folder)
