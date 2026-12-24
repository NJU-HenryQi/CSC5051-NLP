# Micro-batch size and language model training

CSC5051 · Team 198 · Project B2 · Jinghang Qi and Ziqi Ma

How does micro-batch size affect training speed when each optimizer update covers 32 sequences? We trained a 120M-parameter decoder on TinyStories using a single RTX 4090. At 8 sequences per pass, CUDA Graph replay increased throughput from 26,177 to 57,321 tokens/s **(2.19×)** compared with eager PyTorch.

To inspect existing runs without installing PyTorch, jump to [Analyze saved runs](#analyze-saved-runs).

## Set up

Use Python 3.12 and Bash. Run all commands from the repository root.

```bash
git clone https://github.com/NJU-HenryQi/CSC5051-NLP.git
cd CSC5051-NLP
python3.12 -m venv .venv
source .venv/bin/activate
```

Choose **one** installation command.

| Environment | Command |
| --- | --- |
| Linux with a BF16-capable NVIDIA GPU and a CUDA 12.4 compatible driver | `python -m pip install -r requirements.txt` |
| CPU tests and demo on Linux or macOS | `python -m pip install -r requirements-data.txt` |

Run the tests before downloading any data. The BF16 test skips automatically on CPU.

```bash
python -m unittest discover -s tests -v
```

## Try a small training run on CPU

This optional demo trains a two-layer model on one repeated batch. It uses the same toy text for both splits to check that the training loop works. Skip to [Prepare TinyStories](#prepare-tinystories) for the actual experiments.

```bash
mkdir -p runs/demo
python -c 'print("A fox found a red ball by the river. " * 100)' > runs/demo/story.txt
python prepare_data.py --train-text runs/demo/story.txt --val-text runs/demo/story.txt \
  --vocab-size 300 --out-dir runs/demo/data
python main.py --config configs/overfit.json --device cpu --precision fp32 \
  --data_dir runs/demo/data --steps 10 --out runs/demo/model
cat runs/demo/model/summary.json
```

Look for `same_batch_loss` and `tokens_s` in the summary. Use a new `--out` directory for each fresh training run. The trainer refuses to overwrite an existing log.

## Prepare TinyStories

Download the GPT-4 splits from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main). The [preparation script](prepare_data.py) trains a byte-level BPE tokenizer on the training split and encodes both splits under `data/tinystories/`.

```bash
mkdir -p data/raw
base=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main
for split in train valid; do
  file="TinyStoriesV2-GPT4-${split}.txt"
  curl -fL --retry 3 "$base/$file" -o "data/raw/$file"
done
python prepare_data.py \
  --train-text data/raw/TinyStoriesV2-GPT4-train.txt \
  --val-text data/raw/TinyStoriesV2-GPT4-valid.txt \
  --out-dir data/tinystories
sha256sum -c results/data.sha256
```

On macOS, use `shasum -a 256 -c results/data.sha256`. All three files should match the archived checksums before you compare runs.

## Train once on GPU

Start with 64 optimizer updates in eager mode. The [base configuration](configs/base.json) uses 32 sequences per update and 256 tokens per sequence. With `--micro_batch_size 8`, the trainer accumulates gradients over four passes per update.

```bash
export OMP_NUM_THREADS=4
python main.py --micro_batch_size 8 --out runs/m8 --weights runs/m8/final.pt
```

| File under `runs/m8/` | Contents |
| --- | --- |
| `config.json` | Resolved settings and hardware |
| `log.jsonl` | Step times, losses and memory use |
| `summary.json` | Throughput, peak allocation and final validation loss |
| `latest.pt` | Model and optimizer checkpoint saved at step 32 |
| `final.pt` | Final model weights saved by `--weights` |

If training stops after the checkpoint is saved, repeat the same command with `--resume`. Keep the data, settings and output directory unchanged.

## Reproduce the experiments

Use one GPU. The original runs used an RTX 4090 with 24 GB of memory. The [experiment plan](configs/experiment.json) specifies the micro-batch sizes, seeds and execution modes.

To try a single CUDA Graph run first, pass the seed, micro-batch size and mode to `--one`.

```bash
python -m experiments.dispatch dispatch --root runs/try --one 42 8 graph
cat runs/try/dispatch/s42_m8_graph/summary.json
```

For the full comparison, run the two sweeps below. Budget about 2.4 GPU-hours on the original hardware, excluding data preparation and profiling.

```bash
export OMP_NUM_THREADS=4

# 32 runs, 256 updates each
python -m experiments.dispatch dispatch --root runs/reproduction
python analyze.py dispatch --root runs/reproduction

# 8 runs, 4,096 updates each
python -m experiments.dispatch holdout --root runs/reproduction
python analyze.py holdout --root runs/reproduction
```

The runner skips completed runs. Reuse the same `--root` to continue a sweep or choose a fresh one after changing the code or settings. Each study writes per-run logs and paired `*_check.json` files comparing eager and replay weights and training metrics.

<details>
<summary>Optional CUDA profiling commands</summary>

Run these separately from the timed experiments. The profiler requires CUPTI. The full set includes additional model sizes.

```bash
python -m experiments.check_graph
bash experiments/launch.sh
python -m experiments.probes device
python -m experiments.probes shapes
python -m experiments.profile_tables
python -m experiments.working_set
python -m experiments.tiles
```

Find the generated tables in `runs/analysis/`, the buffer reuse measurements in `runs/reuse.csv` and the tiling runs in `runs/tiles/`.

</details>

## Analyze saved runs

These commands read the original [archived logs](results/) with the Python standard library. They require no GPU or dataset.

```bash
python3 analyze.py dispatch
python3 analyze.py holdout
```

The archived GPU measurements predate the code refactor. We checked the refactored training code against the original on CPU. OpenAI Codex assisted with training and experiment code, testing, analysis and refactoring.
