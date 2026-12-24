import argparse
import gc
import time
from pathlib import Path
import torch
from train import train
from main import config

GRIDS = {"confirm120": (16, 32), "confirm487": (16, 8)}


def run(root, study, seed, micro):
    c = config(f"configs/{study}.json", seed=seed, micro_batch_size=micro)
    folder = root / study / f"s{seed}_m{micro}"
    if (folder / "summary.json").exists():
        return
    gc.collect()
    torch.cuda.empty_cache()
    checkpoint = root / "rolling.pt"
    resume = False
    if (folder / "log.jsonl").exists():
        if checkpoint.exists():
            s = torch.load(checkpoint, weights_only=True, map_location="meta")
            resume = s["info"]["config"] == vars(c)
            del s
        if not resume:
            (folder / "log.jsonl").rename(folder / f"partial-{time.time_ns()}.jsonl")
    weights = None
    if seed == 42 and micro == min(GRIDS[study]):
        weights = root / f"{study}_s{seed}_m{micro}.pt"
    print(time.strftime("%F %T"), "starting", folder, flush=True)
    train(c, folder, checkpoint, resume, weights)
    print(time.strftime("%F %T"), "finished", folder, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--studies", nargs="+", choices=GRIDS, default=list(GRIDS))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for study in args.studies:
        for seed in (42, 137):
            order = GRIDS[study]
            for m in order if seed == 42 else reversed(order):
                run(args.root, study, seed, m)
