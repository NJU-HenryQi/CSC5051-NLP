import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from main import config
from train import train, write_json
from experiments.execution import Execution

PLAN = json.loads(Path("configs/experiment.json").read_text())


def settings(study, seed, m, mode):
    p = PLAN[study]
    c = config('configs/' + p['model'] + '.json', micro_batch_size=m, seed=seed)
    for field in ('steps', 'warmup', 'timing_warmup', 'eval_interval', 'layers', 'batch_size', 'eval_sequences'):
        if field in p:
            setattr(c, field, p[field])
    if study in ("wide", "deep", "big", "wide96", "deep96"):
        c.max_lr, c.min_lr = 2e-4, 2e-5
    c.save_interval = {"small": 128, "holdout": 512}.get(study, 0)
    c.execution = mode
    return c


def orders(study):
    plan = PLAN[study]
    grid = plan["micros"]
    for i, seed in enumerate(plan["seeds"]):
        offset = len(grid) // 2 if i >= 2 else 0
        order = grid[offset:] + grid[:offset]
        if i % 2:
            order = order[::-1]
        for m in order:
            modes = plan["modes"]
            if (grid.index(m) + i + i // 2) % 2:
                modes = modes[::-1]
            yield seed, m, modes


def run(root, study, seed, m, mode):
    out = root / study / f"s{seed}_m{m}_{mode}"
    c = settings(study, seed, m, mode)
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())
    gc.collect()
    torch.cuda.empty_cache()
    ckpt = root / "dispatch.pt"
    resume = False
    if (out / "log.jsonl").exists():
        if c.save_interval and ckpt.exists():
            state = torch.load(ckpt, map_location="meta", weights_only=True)
            resume = state["info"]["config"] == vars(c)
            del state
        if not resume:
            (out / "log.jsonl").rename(out / f"partial-{time.time_ns()}.jsonl")
    print(datetime.now().isoformat(), "starting", out, flush=True)
    result = train(c, out, ckpt, resume, executor=Execution(mode))
    print(datetime.now().isoformat(), "finished", out, flush=True)
    return result


def compare(root, study, seed, m, results):
    path = root / study
    def read_log(mode):
        log = path / f"s{seed}_m{m}_{mode}" / "log.jsonl"
        return list(map(json.loads, log.read_text().splitlines()))

    a, b = read_log("eager"), read_log("graph")
    stats = {"weights_equal": results["eager"]["weights_sha256"] == results["graph"]["weights_sha256"]}
    for metric in ("train_loss", "grad_norm", "lr", "val_loss"):
        stats[metric + "_max_abs"] = max(abs(r[metric] - s[metric]) for r, s in zip(a, b) if metric in r)
    write_json(path / f"s{seed}_m{m}_check.json", stats)
    print("paired verification", study, seed, m, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("studies", nargs="+", choices=PLAN)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--one", nargs=3, metavar=("SEED","MICRO","MODE"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.one:
        seed, m, mode = args.one
        study = args.studies[0]
        try:
            run(args.root, study, int(seed), int(m), mode)
        except torch.cuda.OutOfMemoryError as exc:
            dest = args.root / study / f"s{seed}_m{m}_{mode}"
            dest.mkdir(exist_ok=True, parents=True)
            write_json(dest / "oom.json", {"error": str(exc)})
            print("capacity failure", dest, exc, flush=True)
    else:
        for study in args.studies:
            for seed, m, modes in orders(study):
                results = {}
                for mode in modes:
                    dest = args.root / study / f"s{seed}_m{m}_{mode}"
                    if not (dest/"summary.json").exists() and not (dest/"oom.json").exists():
                        subprocess.run([sys.executable, "-u", "-m", "experiments.dispatch", study,
                            "--root", str(args.root), "--one", str(seed), str(m), mode], check=True)
                    if (dest/"summary.json").exists():
                        results[mode] = run(args.root, study, seed, m, mode)
                if len(results) == 2:
                    compare(args.root, study, seed, m, results)
