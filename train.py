import json
import numpy as np
from prepare_data import prepare
from data import get_batch
import torch

def CrossEntropy(logits, targets):
    m = logits.max(dim=-1, keepdim=True).values
    logits = logits - m
    correct_logits = logits.gather(
        dim=-1,
        index=targets.unsqueeze(-1)
    ).squeeze(-1)
    return (torch.log(logits.exp().sum(dim=-1)) - correct_logits).mean()

def train(model, optimizer, steps, batch_size, seq_len, device, eval_interval, eval_batches, rng):
    train_tokens = np.load("data/tinystories/train.npy", mmap_mode='r')
    val_tokens = np.load("data/tinystories/val.npy", mmap_mode='r')
    val_starts = rng.integers(
                0,
                len(val_tokens) - seq_len,
                size=(eval_batches, batch_size)
            )

    for step in range(steps):
        starts = rng.integers(
            0,
            len(train_tokens) - seq_len,
            size=batch_size,
        )
        x, y = get_batch(train_tokens, starts, seq_len)
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = CrossEntropy(logits, y)
        loss.backward()
        optimizer.step()

        if (step + 1) % eval_interval == 0:
            model.eval()
            losses = 0
            for val_start in val_starts:
                x, y = get_batch(val_tokens, val_start, seq_len)
                x = x.to(device)
                y = y.to(device)

                with torch.no_grad():
                    logits = model(x)
                    loss = CrossEntropy(logits, y)
                    losses += loss
            print(f'{step+1} rounds, loss={losses/eval_batches} for {eval_batches} batches')
            model.train()