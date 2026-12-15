import os
import argparse
from prepare_data import prepare
from train import train
from model import Model
from optim import Optimizer
import torch
import numpy as np

def main(mode, steps, seed, batch_size, seq_len, device, eval_interval, eval_batches):
    if not os.path.isfile('data/tinystories/train.npy'):
        meta = prepare(
            train_text="TinyStoriesV2-GPT4-train.txt",
            val_text="TinyStoriesV2-GPT4-valid.txt",
            out_dir="data/tinystories",
            vocab_size=4096
        )
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = Model().to(device)
    optimizer = Optimizer()

    if mode == "train":
        train(model, optimizer, steps, batch_size, seq_len, device, eval_interval, eval_batches, rng)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", type=str, choices=['train', 'test'], default='train')
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--device", type=str, choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--eval_batches", type=int, default=20)
    
    args = parser.parse_args()

    main(args.mode, args.steps, args.seed, args.batch_size, args.seq_len, args.device, args.eval_interval, args.eval_batches)