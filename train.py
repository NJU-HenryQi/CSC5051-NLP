import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from data import get_batch
from model import Model
from optim import AdamW, get_lr, clip_grad_norm


def CrossEntropy(logits, targets):
    logits = logits - logits.max(dim=-1, keepdim=True).values
    correct = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (logits.exp().sum(-1).log() - correct).mean()


def build_model(c, vocab_size):
    torch.manual_seed(c.seed)
    model = Model(c.layers, c.hidden, c.heads, "cpu", c.rope_base, c.eps, c.d_ffn, vocab_size)
    model.checkpoint_blocks = c.checkpoint_blocks
    for block in model.transformer_blocks:
        block.mha.attention_tile = getattr(c, "attention_tile", None)
    return model


def build_optimizer(model, c):
    return AdamW(model.parameters(), c.max_lr, c.betas, c.adam_eps, c.weight_decay)


def batch(tokens, starts, c):
    x, y = get_batch(tokens, starts, c.seq_len)
    return x.to(c.device), y.to(c.device)


def forward_loss(model, x, y, c):
    with torch.autocast(c.device, dtype=torch.bfloat16, enabled=c.precision == "bf16"):
        logits = model(x)
    return CrossEntropy(logits.float(), y)


def accumulate(model, x, y, c):
    micro = c.micro_batch_size
    loss = 0.
    for xi, yi in zip(x.split(micro), y.split(micro)):
        part = forward_loss(model, xi, yi, c) / (len(x) / len(xi))
        part.backward()
        loss = loss + part.detach()
    return loss


def update(model, optimizer, x, y, c, step):
    optimizer.zero_grad(set_to_none=True)
    loss = accumulate(model, x, y, c)
    return finish_update(model, optimizer, loss, c, step)


def finish_update(model, optimizer, loss, c, step):
    norm = clip_grad_norm(model.parameters(), c.max_norm)
    lr = get_lr(step, c.steps, c.warmup, c.max_lr, c.min_lr)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    return loss, norm, lr


@torch.no_grad()
def evaluate(model, tokens, starts, c):
    model.eval()
    total = 0.
    for i in range(0, len(starts), c.eval_micro):
        x, y = batch(tokens, starts[i:i + c.eval_micro], c)
        total = total + forward_loss(model, x, y, c) * len(x)
    model.train()
    return (total / len(starts)).item()


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a)
    return h.hexdigest()


def save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_data(c):
    path = Path(c.data_dir)
    meta = json.loads((path / "meta.json").read_text())
    train_tokens = np.load(path / "train.npy", mmap_mode="r")
    val_tokens = np.load(path / "val.npy", mmap_mode="r")
    rng = np.random.default_rng(c.seed)
    starts = rng.integers(0, len(train_tokens) - c.seq_len, size=(c.steps, c.batch_size))
    val_starts = np.random.default_rng(c.val_seed).integers(
        0, len(val_tokens) - c.seq_len, size=getattr(c, "eval_sequences", c.eval_batches * c.batch_size)
    )
    if c.overfit:
        starts[:] = starts[0]
        val_tokens, val_starts = train_tokens, starts[0]

    return meta["vocab_size"], train_tokens, val_tokens, starts, val_starts


def train(c, out, checkpoint=None, resume=False, weights=None, executor=None):
    start_time = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint or out / "latest.pt")
    cuda = c.device == "cuda"
    vocab_size, train_tokens, val_tokens, starts, val_starts = load_data(c)
    model = build_model(c, vocab_size)
    info = dict(config=vars(c), vocab_size=vocab_size,
                parameters=sum(p.numel() for p in model.parameters()),
                init_sha256=digest(p.detach().numpy() for p in model.parameters()),
                train_sha256=digest([starts]), eval_sha256=digest([val_starts]),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                hardware=torch.cuda.get_device_name() if cuda else "cpu")
    model.to(c.device)
    optimizer = build_optimizer(model, c)
    log = out / "log.jsonl"
    metric = "same_batch_loss" if c.overfit else "val_loss"
    elapsed, done = 0., 0
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        done, elapsed = state["step"], state["wall_s"]
        log.write_text(state["log"])
        del state
    else:
        with log.open("x") as f:
            write_json(out / "config.json", info)
            initial = evaluate(model, val_tokens, val_starts, c)
            print(json.dumps({"step": 0, metric: initial}), file=f)
        print(out, info["parameters"], metric, initial, flush=True)

    if executor is not None:
        executor.prepare(model, *batch(train_tokens, starts[done], c), c)

    run_step = executor if executor is not None else update
    with log.open("a") as f:
        for step in range(done + 1, c.steps + 1):
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            x, y = batch(train_tokens, starts[step - 1], c)
            loss, norm, lr = run_step(model, optimizer, x, y, c, step)
            if cuda:
                torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            row = dict(step=step, train_loss=loss.item(), grad_norm=norm.item(), lr=lr,
                       seconds=seconds, measured=step > c.timing_warmup,
                       peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                       reserved_bytes=torch.cuda.max_memory_reserved() if cuda else 0)
            if step % c.eval_interval == 0 or step == c.steps:
                row[metric] = evaluate(model, val_tokens, val_starts, c)
                print(out, step, row[metric], seconds, row["peak_bytes"] / 2**30, flush=True)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if c.save_interval and step % c.save_interval == 0 and step < c.steps:
                save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                          info=info, step=step, log=log.read_text(),
                          wall_s=elapsed + time.perf_counter() - start_time), checkpoint)
    if weights:
        save(dict(model=model.state_dict(), info=info), weights)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    measured = [r for r in rows[1:] if r["measured"]]
    seconds = sum(r["seconds"] for r in measured)
    tokens = c.batch_size * c.seq_len
    result = dict(tokens=c.steps * tokens, measured_steps=len(measured),
                  train_s=sum(r["seconds"] for r in rows[1:]), measured_s=seconds,
                  tokens_s=tokens * len(measured) / seconds,
                  peak_gib=max(r["peak_bytes"] for r in measured) / 2**30,
                  reserved_gib=max(r["reserved_bytes"] for r in measured) / 2**30,
                  wall_s=elapsed + time.perf_counter() - start_time,
                  **{metric: rows[-1][metric]})
    if executor is not None:
        result.update(executor.metrics)
        result["weights_sha256"] = digest(p.detach().cpu().numpy() for p in model.parameters())
    write_json(out / "summary.json", result)
    print(out, result, flush=True)
    return result
