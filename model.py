import torch
import torch.nn as nn
import math
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x / torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + self.eps) * self.beta


class MHA(nn.Module):
    def __init__(self, hidden, heads, device, rope_base):
        super().__init__()
        self.h = heads
        self.wq = nn.Linear(hidden, hidden, device=device, dtype=torch.float)
        self.wk = nn.Linear(hidden, hidden, device=device, dtype=torch.float)
        self.wv = nn.Linear(hidden, hidden, device=device, dtype=torch.float)
        self.wo = nn.Linear(hidden, hidden, device=device, dtype=torch.float)
        self.rope_base = rope_base
        self.attention_tile = None

    def RoPE(self, x):
        T, d = x.shape[-2:]
        x0 = x[..., ::2]
        x1 = x[..., 1::2]
        i = torch.arange(d // 2, device=x.device) * 2
        ang = self.rope_base ** (-i / d)
        ang = torch.arange(T, device=x.device)[:, None] * ang
        y0 = torch.cos(ang) * x0 - torch.sin(ang) * x1
        y1 = torch.sin(ang) * x0 + torch.cos(ang) * x1
        return torch.stack((y0, y1), dim=-1).flatten(-2, -1).to(x.dtype)

    def forward(self, x):
        B, T, d = x.shape

        def project(layer):
            return layer(x).reshape(B, T, self.h, -1).transpose(1, 2)

        Q = self.RoPE(project(self.wq))
        K = self.RoPE(project(self.wk))
        V = project(self.wv)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool))
        tile = self.attention_tile
        if tile and B > tile:
            tiles = zip(Q.split(tile), K.split(tile), V.split(tile))
            A = torch.cat([self.attend(q, k, v, mask) for q, k, v in tiles], dim=0)
        else:
            A = self.attend(Q, K, V, mask)
        return self.wo(A.transpose(1, 2).reshape(B, T, d))

    def attend(self, Q, K, V, mask):
        scores = (Q @ K.transpose(-1, -2) / math.sqrt(Q.shape[-1])).masked_fill(~mask, float("-inf"))
        P = scores.softmax(dim=-1)
        return P @ V


class FFN(nn.Module):
    def __init__(self, in_features, out_features, d_ffn):
        super().__init__()
        self.w_gate = nn.Linear(in_features, d_ffn)
        self.w_up = nn.Linear(in_features, d_ffn)
        self.w_down = nn.Linear(d_ffn, out_features)

    def SiLU(self, x):
        return x * torch.sigmoid(x)

    def forward(self, x):
        return self.w_down(self.SiLU(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, hidden, heads, device, rope_base, eps, d_ffn):
        super().__init__()
        self.mha = MHA(hidden, heads, device, rope_base)
        self.ffn = FFN(hidden, hidden, d_ffn)
        self.rms_norm_1 = RMSNorm(hidden, eps)
        self.rms_norm_2 = RMSNorm(hidden, eps)

    def forward(self, x):
        a = x + self.mha(self.rms_norm_1(x))
        return a + self.ffn(self.rms_norm_2(a))


class Model(nn.Module):
    def __init__(self, layers, hidden, heads, device, rope_base, eps, d_ffn, vocab_size):
        super().__init__()
        self.checkpoint_blocks = False
        self.layers = layers
        self.embedding = nn.Embedding(vocab_size, hidden)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(hidden, heads, device, rope_base, eps, d_ffn)
            for _ in range(layers)
        ])
        self.rms_norm = RMSNorm(hidden, eps)
        self.lm_head = nn.Linear(hidden, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        for transformer_block in self.transformer_blocks:
            if self.checkpoint_blocks and self.training:
                x = checkpoint(transformer_block, x, use_reentrant=False)
            else:
                x = transformer_block(x)
        return self.lm_head(self.rms_norm(x))
