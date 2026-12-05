# B2 数据准备模块

这个目录实现了 B2 选题中「文本 → token → batch」的完整数据侧接口，供后续训练/实验同学直接调用。

- `prepare_data.py`：训练 byte-level BPE，编码 TinyStories，生成 `train.npy` / `val.npy` / `meta.json`。
- `b2_data/bpe.py`：从零实现的 BPE（训练 merge、编码、解码、序列化），不依赖 HuggingFace `tokenizers`。
- `b2_data/stories.py`：流式读取 `<|endoftext|>` 分隔的 TinyStories，避免把 2.2 GB 文件整体读入内存。
- `b2_data/batch.py`：`get_batch(tokens, starts, seq_len) -> (x, y)` 的实现。
- `data.py`：`from data import get_batch` 的便捷入口（也可用 `from prepare_data import get_batch`）。
- `tests/test_data_pipeline.py`：15 个单元/端到端测试。
- `requirements-data.txt`：NumPy / PyTorch 依赖。

## 1. 生成数据

```bash
python prepare_data.py \
  --train-text TinyStoriesV2-GPT4-train.txt \
  --val-text TinyStoriesV2-GPT4-valid.txt \
  --out-dir data/tinystories
```

Windows PowerShell 用单行：

```powershell
python prepare_data.py --train-text TinyStoriesV2-GPT4-train.txt --val-text TinyStoriesV2-GPT4-valid.txt --out-dir data/tinystories
```

默认词表大小是 4096（包含特殊 token `[EOS]`），可在测试时用 `--vocab-size 300` 缩小。脚本只依赖 NumPy；`get_batch` 和测试需要 PyTorch（CPU 即可）。依赖见 `requirements-data.txt`。

输出：

| 文件 | 内容 |
| --- | --- |
| `data/tinystories/train.npy` | 一维 `int32`，训练集 token IDs |
| `data/tinystories/val.npy` | 一维 `int32`，验证集 token IDs |
| `data/tinystories/meta.json` | 实际词表大小、特殊 token、token/story 数量、BPE merges |

每篇故事末尾追加 `[EOS]`，其 id 固定为 `0`。`meta.json` 的关键字段：

```json
{
  "vocab_size": 4096,
  "eos_token": "[EOS]",
  "eos_token_id": 0,
  "train_tokens": 123456789,
  "val_tokens": 1234567,
  "train_stories": 2717699,
  "tokenizer": {
    "type": "byte_level_bpe",
    "merges": [[...], ...]
  }
}
```

`vocab_size` 是**实际**词表大小。语料太小、pair 用尽时可能小于 `--vocab-size`；TinyStories 上会正好等于 4096。

### 词表布局

| ID | 含义 |
| --- | --- |
| `0` | `[EOS]` |
| `1..256` | 256 个 UTF-8 byte |
| `257..` | 按学习顺序排列的 BPE merge token |

byte-level 保证任意 UTF-8 文本（包括中文、emoji）都能无损编码。解码可直接从 `meta.json` 重建 tokenizer：

```python
import json
from b2_data.bpe import ByteLevelBPE

meta = json.load(open("data/tinystories/meta.json", encoding="utf-8"))
tokenizer = ByteLevelBPE.from_dict(meta["tokenizer"])
text = tokenizer.decode(ids)                 # 自动跳过 [EOS]
text_with_eos = tokenizer.decode(ids, include_special=True)
```

## 2. 取 batch

```python
import numpy as np
from b2_data.batch import get_batch

tokens = np.load("data/tinystories/train.npy")
x, y = get_batch(tokens, starts=[0, 1, 2], seq_len=256)
# x, y: CPU torch.long, shape (3, 256)
```

也可以在训练脚本里用任一便捷入口：

```python
from data import get_batch
# 或：from prepare_data import get_batch
```


语义与题目示例完全一致：

```text
tokens = [10, 11, 12, 13, 14]
starts = [0, 1]
seq_len = 3

x = [[10, 11, 12],     y = [[11, 12, 13],
     [11, 12, 13]]          [12, 13, 14]]
```

训练循环里可以这样采样起点（注意上限是 `len(tokens) - seq_len`，不包含）：

```python
import numpy as np

batch_size, seq_len = 32, 256
starts = np.random.randint(0, len(tokens) - seq_len, size=batch_size)
x, y = get_batch(tokens, starts, seq_len)
```

边界条件：

- `starts` 中每个 `s` 必须满足 `0 <= s <= len(tokens) - seq_len - 1`（因为 `y` 要再往后取一个 token）。
- `x` / `y` 始终在 CPU 上，dtype 为 `torch.long`。
- `starts` 为空时返回 `(0, seq_len)` 的空张量。

## 3. 测试命令

在仓库根目录执行：

```bash
python -m unittest discover -s tests -v
```

如果环境里有 pytest，也可以：

```bash
python -m pytest tests -q
```

测试覆盖：BPE 与朴素参考实现逐 merge 对比、Unicode 往返、EOS、`meta.json`、CLI 端到端、`get_batch` 示例/边界。

## 4. 实现与性能说明

- **流式读取**：`iter_stories` 按约 1 MiB 字符块读取，保留跨块未完成的 `<|endoftext|>` 尾部；内存中最多只有一篇故事和少量块缓冲，不会把 2.2 GB 文本读成一个 Python 字符串。
- **两遍扫描**：第一遍统计 unique pre-token 及词频，用于训练 BPE；第二遍编码并写入 `.npy`。训练集和验证集都用训练集学到的同一套 merges。
- **BPE 训练**：把语料压缩成 `unique pre-token -> frequency`，增量维护 pair count / pair→word 索引，用 lazy max-heap 选最高频 pair；tie-break 固定为 `(count, pair)` 的字典序，因此同一语料多次训练结果完全一致。堆过大时重建，避免 stale entry 占内存。
- **编码**：对每个 unique pre-token 只编码一次并缓存；用 merge rank 的最小堆 + 双向链表完成 BPE，复杂度与 pre-token 长度近似线性对数，避免“每个 merge 重扫整篇文档”。
- **精确预分配**：写 `.npy` 前先用编码缓存算出准确 token 数，再用 `numpy.lib.format.open_memmap` 预分配 `int32` 数组；按 100 万 token 缓冲写入，避免 2.7M 篇故事逐篇写盘。
- **CPU**：BPE 训练/编码和 `get_batch` 均不需要 GPU。
- **实测**：用 22.5 MB 的 TinyStoriesV2-GPT4 valid 文件同时充当 train/val、`--vocab-size 4096`，本机全流程约 12 秒，得到 5,574,235 tokens / 27,630 stories；BPE 词表恰好 4096。完整 2.2 GB 训练集未在本机跑完（需要约 4.4 GB 顺序读写），但 BPE 训练的成本主要随 unique pre-token 数量增长，编码阶段按 token 数线性扫描。

## 5. 给训练同学 / PR 的接口清单

```python
from b2_data.batch import get_batch
from b2_data.bpe import ByteLevelBPE, EOS_ID
# 兼容入口：from data import get_batch
```

- `EOS_ID == 0`，但训练代码最好从 `meta.json` 读取 `eos_token_id`，不要硬编码。
- `train.npy` / `val.npy` 是**扁平**数组，需自己按 `seq_len` 切样本（用 `get_batch`）。
- 训练时不要把 `[EOS]` 当普通 byte token 处理；它已经是一个独立 token id。
- 词表实际大小以 `meta["vocab_size"]` 为准，模型 `vocab_size` 必须与它一致。
- `get_batch` 返回的是 view 的副本（`ascontiguousarray`），不会修改原始 `.npy`。
