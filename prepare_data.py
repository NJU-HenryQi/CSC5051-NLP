#!/usr/bin/env python3
"""Prepare TinyStories token arrays for the B2 language-model experiments.

Usage
-----
::

    python prepare_data.py \
        --train-text TinyStoriesV2-GPT4-train.txt \
        --val-text TinyStoriesV2-GPT4-valid.txt \
        --out-dir data/tinystories

The script trains a byte-level BPE vocabulary on ``--train-text`` only, then
encodes both splits with that same vocabulary.  One ``[EOS]`` token is appended
to every story.  Outputs in ``--out-dir``:

``train.npy``
    1-D ``int32`` token ids for the training split.
``val.npy``
    1-D ``int32`` token ids for the validation split.
``meta.json``
    Actual vocabulary size, special-token information, token/story counts,
    and the learned merges (enough to reconstruct the tokenizer).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from b2_data.bpe import (
    EOS_ID,
    EOS_TOKEN,
    ByteLevelBPE,
    iter_pretokens,
)
from b2_data.stories import STORY_SEPARATOR, iter_stories

# Flush a million Python ints at a time rather than touching the memmap for
# every 200-token story (TinyStories has ~2.7M stories).
_WRITE_BUFFER_TOKENS = 1_000_000


def _log(quiet: bool, message: str) -> None:
    if not quiet:
        print(message, file=sys.stderr, flush=True)


def _count_file(
    path: Path,
    chunk_size: int,
    separator: str,
) -> Tuple[Counter, int]:
    """Count pre-tokens and stories in one split."""
    counts: Counter = Counter()
    stories = 0
    for story in iter_stories(path, separator=separator, chunk_size=chunk_size):
        counts.update(iter_pretokens(story))
        stories += 1
    return counts, stories


def _count_encoded_tokens(
    tokenizer: ByteLevelBPE,
    counts: Mapping[bytes, int],
) -> int:
    """Exact number of non-EOS tokens represented by *counts*."""
    total = 0
    for pretoken, frequency in counts.items():
        total += len(tokenizer.encode_pretoken(pretoken)) * int(frequency)
    return total


class _NpyWriter:
    """Buffered writer for a flat ``.npy`` file."""

    def __init__(self, path: Path, length: int) -> None:
        self.path = path
        self.array = np.lib.format.open_memmap(
            str(path),
            mode="w+",
            dtype=np.int32,
            shape=(length,),
        )
        self.position = 0
        self.buffer = []

    def extend(self, token_ids: Iterable[int]) -> None:
        self.buffer.extend(token_ids)
        if len(self.buffer) >= _WRITE_BUFFER_TOKENS:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        chunk = np.asarray(self.buffer, dtype=np.int32)
        end = self.position + len(chunk)
        if end > len(self.array):
            raise RuntimeError(
                f"internal error: tried to write token {end}, but {self.path} "
                f"only has room for {len(self.array)}"
            )
        self.array[self.position:end] = chunk
        self.position = end
        self.buffer.clear()

    def close(self) -> None:
        self.flush()
        self.array.flush()
        if self.position != len(self.array):
            raise RuntimeError(
                f"internal error: wrote {self.position} tokens, expected "
                f"{len(self.array)}"
            )
        del self.array


def _encode_file(
    tokenizer: ByteLevelBPE,
    path: Path,
    writer: _NpyWriter,
    chunk_size: int,
    separator: str,
) -> int:
    """Encode one split into *writer*; return the number of stories written."""
    stories = 0
    for story in iter_stories(path, separator=separator, chunk_size=chunk_size):
        for pretoken in iter_pretokens(story):
            writer.extend(tokenizer.encode_pretoken(pretoken))
        writer.extend((EOS_ID,))
        stories += 1
    writer.close()
    return stories


def prepare(
    train_text: Path,
    val_text: Path,
    out_dir: Path,
    vocab_size: int = 4096,
    chunk_size: int = 1 << 20,
    separator: str = STORY_SEPARATOR,
    quiet: bool = False,
) -> dict:
    """Run the complete data-preparation pipeline and return ``meta``."""
    train_text = Path(train_text)
    val_text = Path(val_text)
    out_dir = Path(out_dir)

    for path in (train_text, val_text):
        if not path.is_file():
            raise FileNotFoundError(f"text file not found: {path}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    started = time.time()
    _log(quiet, f"[1/4] Counting pre-tokens in {train_text}")
    train_counts, train_stories = _count_file(train_text, chunk_size, separator)
    _log(
        quiet,
        f"      {sum(train_counts.values()):,} pre-tokens, "
        f"{len(train_counts):,} unique, {train_stories:,} stories",
    )

    _log(quiet, f"[2/4] Counting pre-tokens in {val_text}")
    val_counts, val_stories = _count_file(val_text, chunk_size, separator)
    _log(
        quiet,
        f"      {sum(val_counts.values()):,} pre-tokens, "
        f"{len(val_counts):,} unique, {val_stories:,} stories",
    )

    if train_stories == 0:
        raise ValueError("training split contains no stories")
    if val_stories == 0:
        raise ValueError("validation split contains no stories")

    _log(quiet, f"[3/4] Training byte-level BPE (target vocab={vocab_size})")
    tokenizer = ByteLevelBPE(vocab_size=vocab_size).train(train_counts)
    _log(
        quiet,
        f"      vocabulary={tokenizer.vocab_size:,} "
        f"({tokenizer.num_merges:,} merges)",
    )

    train_tokens = _count_encoded_tokens(tokenizer, train_counts) + train_stories
    val_tokens = _count_encoded_tokens(tokenizer, val_counts) + val_stories
    _log(
        quiet,
        f"      expected token counts: train={train_tokens:,}, "
        f"val={val_tokens:,}",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.npy"
    val_path = out_dir / "val.npy"
    meta_path = out_dir / "meta.json"

    _log(quiet, f"[4/4] Encoding {train_text} -> {train_path}")
    train_writer = _NpyWriter(train_path, train_tokens)
    written_train_stories = _encode_file(
        tokenizer, train_text, train_writer, chunk_size, separator
    )
    if written_train_stories != train_stories:
        raise RuntimeError(
            "training file changed between passes: "
            f"{written_train_stories} stories vs {train_stories}"
        )

    _log(quiet, f"      Encoding {val_text} -> {val_path}")
    val_writer = _NpyWriter(val_path, val_tokens)
    written_val_stories = _encode_file(
        tokenizer, val_text, val_writer, chunk_size, separator
    )
    if written_val_stories != val_stories:
        raise RuntimeError(
            "validation file changed between passes: "
            f"{written_val_stories} stories vs {val_stories}"
        )

    meta = {
        "vocab_size": tokenizer.vocab_size,
        "target_vocab_size": vocab_size,
        "eos_token": EOS_TOKEN,
        "eos_token_id": EOS_ID,
        "special_tokens": {EOS_TOKEN: EOS_ID},
        "dtype": "int32",
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_stories": train_stories,
        "val_stories": val_stories,
        "separator": separator,
        "tokenizer": tokenizer.to_dict(),
    }
    temporary_meta = out_dir / "meta.json.tmp"
    with temporary_meta.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(str(temporary_meta), str(meta_path))

    elapsed = time.time() - started
    _log(
        quiet,
        f"Done in {elapsed / 60:.1f} min: "
        f"{train_path} ({train_tokens:,} tokens), "
        f"{val_path} ({val_tokens:,} tokens), {meta_path}",
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a byte-level BPE tokenizer on TinyStories and encode the "
            "train/validation splits as flat int32 .npy arrays."
        )
    )
    parser.add_argument(
        "--train-text",
        required=True,
        type=Path,
        help="TinyStoriesV2-GPT4-train.txt",
    )
    parser.add_argument(
        "--val-text",
        required=True,
        type=Path,
        help="TinyStoriesV2-GPT4-valid.txt",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="output directory for train.npy, val.npy, and meta.json",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=4096,
        help="target vocabulary size, including [EOS] (default: 4096)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1 << 20,
        help="characters read per I/O call while streaming text (default: 1 MiB)",
    )
    parser.add_argument(
        "--story-separator",
        default=STORY_SEPARATOR,
        help="story separator in the text files (default: <|endoftext|>)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress progress messages",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    prepare(
        train_text=args.train_text,
        val_text=args.val_text,
        out_dir=args.out_dir,
        vocab_size=args.vocab_size,
        chunk_size=args.chunk_size,
        separator=args.story_separator,
        quiet=args.quiet,
    )
    return 0


def __getattr__(name: str):
    """Lazily expose ``get_batch`` without making data prep import PyTorch."""
    if name == "get_batch":
        from b2_data.batch import get_batch

        return get_batch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
