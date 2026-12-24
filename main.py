import argparse
import json
import sys
import unittest
from pathlib import Path

from train import train


def config(path=None, **overrides):
    defaults = json.loads(Path("configs/base.json").read_text())
    if path:
        defaults.update(json.loads(Path(path).read_text()))
    return argparse.Namespace(**(defaults | overrides))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--config")
    parser.add_argument("--out", default="runs/train")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--weights")
    defaults = vars(config())
    for key, value in defaults.items():
        if isinstance(value, bool):
            parser.add_argument("--" + key, action=argparse.BooleanOptionalAction)
        elif isinstance(value, list):
            parser.add_argument("--" + key, type=float, nargs=2)
        else:
            parser.add_argument("--" + key, type=type(value))

    args = parser.parse_args()
    if args.mode == "test":
        tests = unittest.defaultTestLoader.discover("tests")
        result = unittest.TextTestRunner(verbosity=2).run(tests)
        sys.exit(not result.wasSuccessful())

    overrides = {k: v for k, v in vars(args).items() if k in defaults and v is not None}
    train(config(args.config, **overrides), args.out, args.checkpoint, args.resume, args.weights)


if __name__ == "__main__":
    main()
