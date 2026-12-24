from argparse import ArgumentParser
import gc
from pathlib import Path
import time
import subprocess
import sys
import torch

from main import config
from train import train, write_json
from experiments.execution import Execution


def settings(batch_size, seed, tile, mode):
    return config(batch_size=batch_size, eval_batches=256 // batch_size,
                  seed=seed, micro_batch_size=batch_size, steps=128,
                  warmup=16, timing_warmup=16, eval_interval=64, save_interval=0,
                  attention_tile=tile or None, execution=mode)


def run(root, batch_size, seed, tile, mode):
    folder = root / f"b{batch_size}_s{seed}_{mode}_t{tile}"
    c = settings(batch_size, seed, tile, mode)
    if (folder / "summary.json").exists():
        return
    if (folder / "log.jsonl").exists():
        (folder / "log.jsonl").rename(folder / f"partial-{time.time_ns()}.jsonl")
    gc.collect()
    torch.cuda.empty_cache()
    print(time.strftime("%F %T"), "starting", folder, flush=True)
    train(c, folder, executor=Execution(mode))
    print(time.strftime("%F %T"), "finished", folder, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/tiles"))
    parser.add_argument("--one", nargs=4)
    args = parser.parse_args()
    if args.one:
        b, seed, tile, mode = args.one
        try:
            run(args.root, int(b), int(seed), int(tile), mode)
        except torch.cuda.OutOfMemoryError as exc:
            path = args.root / f"b{b}_s{seed}_{mode}_t{tile}"
            write_json(path / "oom.json", dict(error=str(exc)))
    else:
        order = [(32, "eager"), (64, "graph"), (32, "graph"), (64, "eager")]
        for i, seed in enumerate((42, 137)):
            for b, mode in order[::1 if i == 0 else -1]:
                for tile in [0, 16][::1 if (order.index((b, mode)) + i) % 2 == 0 else -1]:
                    folder = args.root / f"b{b}_s{seed}_{mode}_t{tile}"
                    if not (folder/"summary.json").exists() and not (folder/"oom.json").exists():
                        subprocess.run([sys.executable,"-u","-m","experiments.tiles","--root",str(args.root),
                                        "--one",str(b),str(seed),str(tile),mode],check=True)
