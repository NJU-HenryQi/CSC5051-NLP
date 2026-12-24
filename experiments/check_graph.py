import argparse
import gc
import json
from pathlib import Path
import numpy as np
import torch

from train import batch, build_model, build_optimizer, digest, finish_update, write_json
from experiments.execution import Execution
from experiments.dispatch import settings


def fingerprint(tensors):
    return digest(t.detach().cpu().numpy() for t in tensors)


def trajectory(study, micro, mode):
    c = settings(study, 42, micro, mode)
    c.steps, c.warmup = 3, 2
    folder = Path(c.data_dir)
    tokens = np.load(folder / "train.npy", mmap_mode="r")
    starts = np.random.default_rng(c.seed).integers(
        0, len(tokens) - c.seq_len, size=(c.steps, c.batch_size))
    model = build_model(c, json.loads((folder / "meta.json").read_text())["vocab_size"]).cuda()
    optimizer = build_optimizer(model, c)
    engine = Execution(mode)
    initial = fingerprint(model.parameters())
    engine.prepare(model, *batch(tokens, starts[0], c), c)
    assert initial == fingerprint(model.parameters())
    assert not optimizer.state
    rows = []
    for step, offsets in enumerate(starts, 1):
        x, y = batch(tokens, offsets, c)
        if mode == "graph":
            for p, g in zip(model.parameters(), engine.grads):
                assert p.grad is g
                g.fill_(float("nan"))
        loss = engine.gradients(model, optimizer, x, y, c)
        before_clip = fingerprint(p.grad for p in model.parameters())
        loss, norm, lr = finish_update(model, optimizer, loss, c, step)
        assert np.isfinite(loss.item()) and np.isfinite(norm.item())
        assert all(optimizer.state[p]["step"] == step for p in model.parameters())
        rows.append(dict(step=step, loss=loss.item(), norm=norm.item(), lr=lr,
                         raw_grad=before_clip, weights=fingerprint(model.parameters())))
    return dict(initial=initial, rows=rows, moments=fingerprint(
        optimizer.state[p][k] for p in model.parameters() for k in ("m", "v")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/checks"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for study, m in [("dispatch", 8), ("dispatch", 32), ("big", 8)]:
        path = args.out / f"{study}_m{m}.json"
        if path.exists() and json.loads(path.read_text())["exact"]:
            continue
        runs = {}
        for mode in ("eager", "graph"):
            gc.collect()
            torch.cuda.empty_cache()
            print(study, m, mode, flush=True)
            runs[mode] = trajectory(study, m, mode)
        runs["exact"] = runs["eager"] == runs["graph"]
        write_json(path, runs)
        assert runs["exact"], f"Inspect difference in {path}"
        print("All three updates identical, including pre-clip gradients and moments", flush=True)
