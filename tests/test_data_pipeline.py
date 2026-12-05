"""Unit and end-to-end tests for the B2 data pipeline.

Run with either of::

    python -m unittest discover -s tests -v
    python -m pytest tests -q
"""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import prepare_data
from b2_data.batch import get_batch
from b2_data.bpe import (
    BYTE_OFFSET,
    EOS_ID,
    FIRST_MERGE_ID,
    ByteLevelBPE,
    count_pretokens,
)
from b2_data.stories import iter_stories


class TestGetBatch(unittest.TestCase):
    def test_documented_example(self):
        tokens = np.asarray([10, 11, 12, 13, 14], dtype=np.int32)
        x, y = get_batch(tokens, [0, 1], 3)

        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(y.dtype, torch.long)
        self.assertEqual(x.device.type, "cpu")
        self.assertEqual(y.device.type, "cpu")
        self.assertEqual(
            x.tolist(),
            [[10, 11, 12], [11, 12, 13]],
        )
        self.assertEqual(
            y.tolist(),
            [[11, 12, 13], [12, 13, 14]],
        )

    def test_tensor_inputs_and_single_row(self):
        tokens = torch.arange(20, dtype=torch.int32)
        x, y = get_batch(tokens, torch.tensor([4]), 5)
        self.assertEqual(x.tolist(), [[4, 5, 6, 7, 8]])
        self.assertEqual(y.tolist(), [[5, 6, 7, 8, 9]])

    def test_empty_starts(self):
        tokens = np.arange(10, dtype=np.int32)
        x, y = get_batch(tokens, [], 4)
        self.assertEqual(tuple(x.shape), (0, 4))
        self.assertEqual(tuple(y.shape), (0, 4))
        self.assertEqual(x.dtype, torch.long)

    def test_numpy_integer_seq_len(self):
        tokens = np.arange(10, dtype=np.int32)
        x, y = get_batch(tokens, [0], np.int64(3))
        self.assertEqual(x.tolist(), [[0, 1, 2]])
        self.assertEqual(y.tolist(), [[1, 2, 3]])

    def test_validation_errors(self):
        tokens = np.arange(10, dtype=np.int32)
        with self.assertRaises(ValueError):
            get_batch(tokens, [0], 0)
        with self.assertRaises(TypeError):
            get_batch(tokens, [0], 2.0)
        with self.assertRaises(ValueError):
            get_batch(tokens, [-1], 2)
        with self.assertRaises(ValueError):
            get_batch(tokens, [9], 2)
        with self.assertRaises(ValueError):
            get_batch(np.zeros((2, 3), dtype=np.int32), [0], 2)
        with self.assertRaises(TypeError):
            get_batch(np.zeros(10, dtype=np.float32), [0], 2)
        with self.assertRaises(TypeError):
            get_batch(tokens, [0.0], 2)


class TestStoryReader(unittest.TestCase):
    def test_separator_split_across_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stories.txt"
            path.write_text(
                "First story.\n<|endoftext|>\nSecond story.\n<|endoftext|>",
                encoding="utf-8",
            )
            stories = list(iter_stories(path, chunk_size=3))
            self.assertEqual(stories, ["First story.", "Second story."])

    def test_blank_line_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stories.txt"
            path.write_text("Story A.\n\nStory B.\n", encoding="utf-8")
            self.assertEqual(list(iter_stories(path, chunk_size=4)), ["Story A.", "Story B."])

    def test_utf8_bom_is_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stories.txt"
            path.write_text("Once upon a time.", encoding="utf-8-sig")
            self.assertEqual(list(iter_stories(path)), ["Once upon a time."])


class TestByteLevelBPE(unittest.TestCase):
    @staticmethod
    def _corpus() -> str:
        return (
            "Once upon a time, there was a little cat. The cat was happy. "
            "The dog ran fast. The dog was happy too. "
            "aaaaab ababab abcabc hello world 12345 3.14159 !!!\n"
        ) * 5

    def test_roundtrip_unicode_and_eos(self):
        tokenizer = ByteLevelBPE(400).train(count_pretokens(self._corpus()))
        text = "Hello 世界 😀 café — naïve\nsecond line"
        ids = tokenizer.encode(text, add_eos=True)
        self.assertEqual(ids[-1], EOS_ID)
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertEqual(
            tokenizer.decode(ids, include_special=True),
            text + "[EOS]",
        )

    def test_vocab_size_and_special_token(self):
        tokenizer = ByteLevelBPE(300).train(count_pretokens(self._corpus()))
        self.assertGreaterEqual(tokenizer.vocab_size, 300)
        self.assertEqual(tokenizer.vocab_size, len(tokenizer.to_dict()["merges"]) + 257)
        self.assertEqual(tokenizer.decode([EOS_ID]), "")
        self.assertEqual(tokenizer.decode([EOS_ID], include_special=True), "[EOS]")

    def test_merges_match_naive_reference(self):
        counts = count_pretokens(self._corpus())
        target = 500
        learned = ByteLevelBPE(target).train(counts).merges
        expected = _naive_merges(counts, target)

        self.assertEqual(len(learned), len(expected))
        self.assertEqual(learned, expected)

    def test_deterministic(self):
        counts = count_pretokens(self._corpus())
        first = ByteLevelBPE(350).train(counts)
        second = ByteLevelBPE(350).train(counts)
        self.assertEqual(first.merges, second.merges)
        self.assertEqual(first.encode(self._corpus()), second.encode(self._corpus()))

    def test_serialization_roundtrip(self):
        tokenizer = ByteLevelBPE(320).train(count_pretokens(self._corpus()))
        restored = ByteLevelBPE.from_dict(tokenizer.to_dict())
        text = "The cat was happy. 世界"
        self.assertEqual(tokenizer.encode(text), restored.encode(text))
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), restored.decode(restored.encode(text)))

    def test_minimum_vocab_and_empty_corpus(self):
        tokenizer = ByteLevelBPE(257).train({b"abc": 1})
        self.assertEqual(tokenizer.vocab_size, 257)
        self.assertEqual(tokenizer.merges, [])

        empty = ByteLevelBPE(300).train({})
        self.assertEqual(empty.vocab_size, 257)
        self.assertEqual(empty.encode("abc"), [98, 99, 100])


class TestPrepareData(unittest.TestCase):
    TRAIN_STORIES = [
        "Once upon a time, there was a little cat. The cat was happy.\n"
        "It lived in a small house.",
        "The dog ran fast. The dog was happy too.",
        "A bird sang a song. The bird was happy.",
    ]
    VAL_STORIES = [
        "A small bird sang. The bird was happy.",
        "The cat and the dog played together.",
    ]

    def _write_fixture(self, directory: Path) -> tuple:
        train = directory / "train.txt"
        val = directory / "val.txt"
        train.write_text(
            "\n<|endoftext|>\n".join(self.TRAIN_STORIES) + "\n<|endoftext|>\n",
            encoding="utf-8",
        )
        val.write_text(
            "\n<|endoftext|>\n".join(self.VAL_STORIES) + "\n<|endoftext|>\n",
            encoding="utf-8",
        )
        return train, val

    def test_end_to_end_cli_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_text, val_text = self._write_fixture(root)
            out_dir = root / "data"

            exit_code = prepare_data.main(
                [
                    "--train-text",
                    str(train_text),
                    "--val-text",
                    str(val_text),
                    "--out-dir",
                    str(out_dir),
                    "--vocab-size",
                    "300",
                    "--chunk-size",
                    "5",
                    "--quiet",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertEqual(
                {path.name for path in out_dir.iterdir()},
                {"train.npy", "val.npy", "meta.json"},
            )

            train = np.load(out_dir / "train.npy")
            val = np.load(out_dir / "val.npy")
            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))

            self.assertEqual(train.dtype, np.int32)
            self.assertEqual(val.dtype, np.int32)
            self.assertEqual(train.ndim, 1)
            self.assertEqual(val.ndim, 1)
            self.assertEqual(len(train), meta["train_tokens"])
            self.assertEqual(len(val), meta["val_tokens"])
            self.assertEqual(meta["train_stories"], len(self.TRAIN_STORIES))
            self.assertEqual(meta["val_stories"], len(self.VAL_STORIES))
            self.assertEqual(meta["eos_token_id"], EOS_ID)
            self.assertEqual(meta["special_tokens"]["[EOS]"], EOS_ID)
            self.assertEqual(meta["vocab_size"], meta["tokenizer"]["vocab_size"])
            self.assertGreaterEqual(meta["vocab_size"], 257)
            self.assertLessEqual(meta["vocab_size"], 300)

            self.assertEqual(int(np.count_nonzero(train == EOS_ID)), len(self.TRAIN_STORIES))
            self.assertEqual(int(np.count_nonzero(val == EOS_ID)), len(self.VAL_STORIES))

            tokenizer = ByteLevelBPE.from_dict(meta["tokenizer"])
            decoded_train = _split_and_decode(train, tokenizer)
            decoded_val = _split_and_decode(val, tokenizer)
            self.assertEqual([story.strip() for story in decoded_train], self.TRAIN_STORIES)
            self.assertEqual([story.strip() for story in decoded_val], self.VAL_STORIES)

            x, y = get_batch(train, [0, 1, 2], 8)
            self.assertEqual(tuple(x.shape), (3, 8))
            self.assertEqual(tuple(y.shape), (3, 8))
            self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))


def _naive_merges(counts: Counter, target_vocab_size: int):
    """Slow BPE learner used as a test oracle."""
    items = sorted(counts.items())
    words = [[BYTE_OFFSET + byte for byte in word] for word, _ in items]
    frequencies = [frequency for _, frequency in items]
    merges = []

    for step in range(target_vocab_size - FIRST_MERGE_ID):
        pair_counts = Counter()
        for sequence, frequency in zip(words, frequencies):
            for pair in zip(sequence, sequence[1:]):
                pair_counts[pair] += frequency
        if not pair_counts:
            break

        best = min(pair_counts, key=lambda pair: (-pair_counts[pair], pair))
        merges.append(best)
        new_id = FIRST_MERGE_ID + step

        for index, sequence in enumerate(words):
            merged = []
            position = 0
            while position < len(sequence):
                if (
                    position + 1 < len(sequence)
                    and sequence[position] == best[0]
                    and sequence[position + 1] == best[1]
                ):
                    merged.append(new_id)
                    position += 2
                else:
                    merged.append(sequence[position])
                    position += 1
            words[index] = merged

    return merges


def _split_and_decode(ids: np.ndarray, tokenizer: ByteLevelBPE):
    stories = []
    current = []
    for token_id in ids.tolist():
        if token_id == EOS_ID:
            stories.append(tokenizer.decode(current))
            current = []
        else:
            current.append(token_id)
    if current:
        stories.append(tokenizer.decode(current))
    return stories


if __name__ == "__main__":
    unittest.main()
