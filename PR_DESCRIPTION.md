# PR: B2 TinyStories 数据准备（BPE + get_batch）

## 概述

实现 B2 选题的数据侧两个接口：

1. `prepare_data.py`：在训练集上训练 byte-level BPE，编码 TinyStories train/valid，生成一维 `int32` 的 `train.npy` / `val.npy` 与 `meta.json`。
2. `get_batch(tokens, starts, seq_len) -> (x, y)`：从扁平 token 数组构造 CPU `torch.long` 的 next-token batch。

## 主要改动

- `b2_data/bpe.py`：从零实现的 byte-level BPE（不依赖 HuggingFace `tokenizers` / SentencePiece），支持训练、编码、解码、`to_dict` / `from_dict`。
- `b2_data/stories.py`：流式读取 `<|endoftext|>` 分隔的 TinyStories，兼容跨 chunk 分隔符和 UTF-8 BOM。
- `b2_data/batch.py`：`get_batch` 实现；`data.py`、`prepare_data.py` 提供兼容导入。
- `prepare_data.py`：CLI、两遍流式扫描、精确预分配 `.npy`、缓冲写入、`meta.json`。
- `tests/test_data_pipeline.py`：15 个测试，包括 BPE 与朴素参考实现逐 merge 对比、Unicode 往返、CLI 端到端、batch 边界。
- `README_DATA.md`：使用说明、输出格式、接口约定、性能说明。

## 输出约定

- `train.npy` / `val.npy`：一维 `np.int32`。
- `meta.json["vocab_size"]`：实际词表大小，包含 `[EOS]`。
- `[EOS]` id = 0；byte 1..256；merge 257..。
- 默认目标词表 4096；语料不足时 `meta.json` 记录实际更小的值。

## 测试命令

```bash
python -m unittest discover -s tests -v
```

## 已验证

- 全部 15 个测试通过。
- 在 22.5 MB TinyStoriesV2-GPT4 valid 上（同时作为 train/val，vocab 4096）全流程约 12 秒；27,630 stories，5,574,235 tokens；逐篇 decode 与原文完全一致。
- 在 50 MB train 子集 + valid 上（vocab 4096）全流程约 48 秒；13,002,479 train tokens。
- 仅数据准备阶段不需要 GPU；`prepare_data.py` 不导入 PyTorch，`get_batch` / 测试需要 PyTorch。
