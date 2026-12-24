import argparse
from collections import defaultdict
import csv
import gc
import gzip
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity

from main import config
from experiments.profiling import group_kernel
from train import batch, build_model, build_optimizer, update, write_json

DEVICE = {"confirm120": [16, 32, 8, 4, 2, 1], "confirm487": [8, 16, 4, 2, 1],
          "extended": [32, 64], "tile120": [32], "tile64": [64]}
SHAPES = {"confirm120": [16, 32], "confirm487": [8, 16], "extended": [32, 64],
          "tile120": [32], "tile64": [64]}
STEPS = (5, 9, 13, 16)


def probe_config(study, seed, m):
    base = {"tile120": "confirm120", "tile64": "extended"}.get(study, study)
    path = "configs/extended.json" if base == "extended" else f"configs/{base}.json"
    c = config(path, seed=seed, micro_batch_size=m)
    if study.startswith("tile"):
        c.attention_tile = 16
    return c


def collect(prof, shapes, out, meta):
    device, linked = defaultdict(lambda: [0, 0.]), defaultdict(lambda: [0, 0.])
    events = prof.events()
    for e in events:
        if e.device_type == torch.autograd.DeviceType.CUDA:
            row = device[(group_kernel(e.name), e.name)]
            row[0] += 1
            row[1] += e.time_range.elapsed_us() / 1000
        elif shapes:
            for kernel in e.kernels:
                key = (group_kernel(kernel.name), e.name, json.dumps(e.input_shapes), kernel.name)
                linked[key][0] += 1
                linked[key][1] += kernel.duration / 1000
    assert device, "Missing device events"

    def save_stats(label, data, columns):
        with gzip.open(out / (label + ".csv.gz"), "wt") as f:
            w = csv.writer(f)
            w.writerow(columns + ["calls", "ms"])
            for key, (count, duration) in sorted(data.items(), key=lambda p: -p[1][1]):
                w.writerow([*key, count, duration])

    save_stats("kernels", device, ["family", "kernel"])
    if shapes:
        save_stats("operators", linked, ["family", "op", "shapes", "kernel"])
    ms, counts = defaultdict(float), defaultdict(int)
    for (label, _), (n, t) in device.items():
        ms[label] += t
        counts[label] += n
    el_ms = sum(t for k, (_, t) in linked.items() if k[0] == "elementwise")
    assert not shapes or .98 < el_ms / ms["elementwise"] < 1.02, f"Check ATen attribution for {out}: {el_ms} vs {ms['elementwise']}"
    write_json(out / "sample.json", dict(**meta, ms=ms, counts=counts,
               kernel_ms=sum(t for k, t in ms.items() if k != "memory"),
               kernels=sum(n for k, n in counts.items() if k != "memory"),
               linked_elementwise_ms=el_ms))


def run(folder, kind, study, seed, micro):
    dest = folder / kind / study / f"s{seed}_m{micro}"
    if all((dest / str(i) / "sample.json").exists() for i in STEPS):
        return
    print(time.strftime("%F %T"), "profiling", dest, flush=True)
    c = probe_config(study, seed, micro)
    path = Path(c.data_dir)
    tokens = np.load(path / "train.npy", mmap_mode="r")
    starts = np.random.default_rng(seed).integers(
        0, len(tokens) - c.seq_len, size=(max(STEPS), c.batch_size))
    model = build_model(c, json.loads((path / "meta.json").read_text())["vocab_size"]).cuda()
    optimizer = build_optimizer(model, c)
    activities = [ProfilerActivity.CUDA]
    shapes = kind == "shapes"
    if shapes:
        activities.append(ProfilerActivity.CPU)
    for i, offsets in enumerate(starts, 1):
        out = dest / str(i)
        if i not in STEPS or (out / "sample.json").exists():
            update(model, optimizer, *batch(tokens, offsets, c), c, i)
            continue
        out.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        with profile(activities=activities, record_shapes=shapes) as prof:
            loss, norm, lr = update(model, optimizer, *batch(tokens, offsets, c), c, i)
            torch.cuda.synchronize()
        meta = dict(study=study, config=vars(c), step=i, train_loss=loss.item(),
                    grad_norm=norm.item(), lr=lr)
        collect(prof, shapes, out, meta)
        del prof
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["device", "shapes"])
    parser.add_argument("--root", type=Path, default=Path("runs/profiles"))
    parser.add_argument("--studies", nargs="+", choices=DEVICE, default=list(DEVICE))
    args = parser.parse_args()
    grids = SHAPES if args.kind == "shapes" else DEVICE
    for study in args.studies:
        for seed in (42, 137):
            for m in grids[study][::1 if seed == 42 else -1]:
                gc.collect()
                torch.cuda.empty_cache()
                run(args.root, args.kind, study, seed, m)
