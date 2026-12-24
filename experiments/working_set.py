import argparse
import csv
from math import ceil
import statistics
from pathlib import Path

import torch


def benchmark(op, m, trial, calls=64):
    elements = 12 * 256 * 256 if op.startswith("copy") else 256 * 2048
    half, full = torch.bfloat16, torch.float32
    types = {"copy_down": [full, half], "copy_up": [half, full], "mul": [half, half, half]}[op]
    n = m * elements
    size = n * sum(t.itemsize for t in types)
    slots = max(2, ceil(512 * 2**20 / size))
    torch.manual_seed(5051 + trial)
    tensors = [torch.randn((slots, n), dtype=t, device="cuda") for t in types]

    def apply(i):
        if op == "mul":
            torch.mul(tensors[0][i], tensors[1][i], out=tensors[2][i])
        else:
            tensors[1][i].copy_(tensors[0][i])

    graphs = {}
    for label, stride in (("reuse", 0), ("rotate", 1)):
        for j in range(3):
            apply(j % slots)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for j in range(calls):
                apply((j * stride) % slots)
        graphs[label] = graph
    rows = []
    for i in range(14):
        for label in list(graphs)[::1 if (i + trial) % 2 == 0 else -1]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[label].replay()
            end.record()
            end.synchronize()
            if i >= 2:
                ms = start.elapsed_time(end)
                rows.append(dict(operator=op, m=m, trial=trial, order=i - 2, strategy=label,
                                 footprint_mib=size / 2**20, slots=slots, calls=calls, elapsed_ms=ms,
                                 ms_per_32=ms / calls * 32 / m, logical_gbs=calls * size / ms / 1e6))
    print(op, m, trial, [round(statistics.median(r["ms_per_32"] for r in rows
          if r["strategy"] == k), 4) for k in graphs], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/reuse.csv"))
    args = parser.parse_args()
    sizes = [4, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48, 64]
    with args.out.with_suffix(".tmp").open("w") as f:
        writer = None
        for op in ["copy_down", "copy_up", "mul"]:
            for trial in range(2):
                for m in sizes[::1 if trial == 0 else -1]:
                    rows = benchmark(op, m, trial)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
    args.out.with_suffix(".tmp").replace(args.out)
