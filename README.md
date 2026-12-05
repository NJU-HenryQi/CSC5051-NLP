# CSC5051-NLP Final Project

final project of CS5051-NLP of 2026 Fall

## Data pipeline (B2)

The TinyStories text → token → batch pipeline lives in:

- `prepare_data.py` — train byte-level BPE and produce `train.npy`, `val.npy`, `meta.json`
- `b2_data/batch.py` — `get_batch(tokens, starts, seq_len)`
- `tests/test_data_pipeline.py` — unit and end-to-end tests
- `README_DATA.md` — usage, output schema, and interface notes

Quick start:

```bash
python prepare_data.py \
  --train-text TinyStoriesV2-GPT4-train.txt \
  --val-text TinyStoriesV2-GPT4-valid.txt \
  --out-dir data/tinystories
```

Tests:

```bash
python -m unittest discover -s tests -v
```
