import argparse
import csv
import gc
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity
from main import config
from train import batch, build_model, build_optimizer, forward_loss, update, write_json


def inputs(c):
    data = Path(c.data_dir)
    meta = json.loads((data / "meta.json").read_text())
    train_tokens = np.load(data / "train.npy", mmap_mode="r")
    starts = np.random.default_rng(c.seed).integers(
        0, len(train_tokens) - c.seq_len, size=(5, c.batch_size))
    model = build_model(c, meta["vocab_size"]).to(c.device)
    return model, train_tokens, starts


def group_kernel(name):
    s = name.lower()
    if "memcpy" in s or "memset" in s:
        return "memory"
    if "gemm" in s or "cutlass" in s or "xmma" in s:
        return "gemm"
    if "multi_tensor_apply" in s:
        return "multi_tensor"
    if "softmax" in s:
        return "softmax"
    if "elementwise" in s:
        return "elementwise"
    if "reduce" in s or "reduction" in s:
        return "reduce"
    return "other"


def device_probe(c, path):
    model, tokens, starts = inputs(c)
    opt = build_optimizer(model, c)
    for i in range(4):
        update(model, opt, *batch(tokens, starts[i], c), c, i + 1)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        loss, norm, lr = update(model, opt, *batch(tokens, starts[4], c), c, 5)
        torch.cuda.synchronize()
    stats = defaultdict(lambda: [0, 0.])
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            stats[e.name][0] += 1
            stats[e.name][1] += e.time_range.elapsed_us() / 1000
    assert stats, "No CUDA activities captured. Check CUPTI."
    ms, counts = defaultdict(float), defaultdict(int)
    with path.with_suffix(".csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["group", "calls", "total_ms", "name"])
        for name, (n, duration) in sorted(stats.items(), key=lambda item: -item[1][1]):
            key = group_kernel(name)
            ms[key] += duration
            counts[key] += n
            w.writerow([key, n, duration, name])
    result = dict(config=vars(c), step=5, train_loss=loss.item(), grad_norm=norm.item(), lr=lr,
                  counts=counts, ms=ms, kernel_count=sum(counts.values()) - counts["memory"],
                  kernel_ms=sum(ms.values()) - ms["memory"])
    write_json(path, result)
    print(path, result["kernel_count"], result["kernel_ms"], dict(ms), flush=True)


def op_probe(c, path):
    model, tokens, starts = inputs(c)
    x, y = batch(tokens, starts[0][:c.micro_batch_size], c)
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        forward_loss(model, x, y, c).backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True) as prof:
        with torch.profiler.record_function("decoder_and_loss"):
            loss = forward_loss(model, x, y, c)
        with torch.profiler.record_function("backward"):
            loss.backward()
        torch.cuda.synchronize()
    rows = sorted(prof.key_averages(group_by_input_shape=True),
                  key=lambda e: -e.self_device_time_total)
    with path.with_suffix(".csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["operator", "calls", "self_cpu_us", "self_device_us", "shapes"])
        for e in rows:
            if e.key.startswith("aten::"):
                w.writerow([e.key, e.count, e.self_cpu_time_total, e.self_device_time_total, e.input_shapes])
    result = {k: sum(e.self_device_time_total for e in rows if e.key == k) / 1000
              for k in ("aten::mm", "aten::bmm", "aten::addmm", "aten::mul", "aten::copy_")}
    write_json(path, dict(config=vars(c), self_ms=result))
    print(path, result, flush=True)


def graph_probe(c, path):
    model, tokens, starts = inputs(c)
    x, y = batch(tokens, starts[0][:c.micro_batch_size], c)

    def eager():
        loss = forward_loss(model, x, y, c)
        loss.backward()
        return loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            eager()
        model.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static_loss = eager()
        captured = [p.grad for p in model.parameters()]
        graph.replay()
        reference = static_loss.clone()
        model.zero_grad(set_to_none=True)
        eager_loss = eager()
        torch.testing.assert_close(reference, eager_loss, rtol=1e-4, atol=1e-6)
        diffs = torch.stack([(p.grad - g).square().sum() for p, g in zip(model.parameters(), captured)])
        norms = torch.stack([p.grad.square().sum() for p in model.parameters()])
        rel = (diffs.sum() / norms.sum()).sqrt().item()
        assert rel < 1e-3, f"Graph gradient error {rel}"
        times = {"eager": [], "graph": []}
        for i in range(14):
            for name in (("graph", "eager") if i % 2 else ("eager", "graph")):
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                start = time.perf_counter()
                if name == "graph":
                    graph.replay()
                else:
                    eager()
                torch.cuda.synchronize()
                if i >= 2:
                    times[name].append((time.perf_counter() - start) * 1000)
        torch.testing.assert_close(reference, static_loss, rtol=1e-4, atol=1e-6)
    torch.cuda.synchronize()
    med = {key: statistics.median(t) for key, t in times.items()}
    result = dict(config=vars(c), gradient_relative_l2=rel, median_ms=med, samples_ms=times,
                  speedup=med["eager"] / med["graph"])
    write_json(path, result)
    print(path, med, result["speedup"], rel, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["device", "ops", "graph"])
    parser.add_argument("--size", choices=["base", "large", "extended"], default="base")
    parser.add_argument("--micros", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument("--out", type=Path, default=Path("runs/profiles"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    probe = {"device": device_probe, "ops": op_probe, "graph": graph_probe}[args.mode]
    for m in args.micros:
        dest = args.out / f"{args.mode}_{args.size}_m{m}.json"
        if dest.exists():
            continue
        gc.collect()
        torch.cuda.empty_cache()
        probe(config(f"configs/{args.size}.json", micro_batch_size=m), dest)
