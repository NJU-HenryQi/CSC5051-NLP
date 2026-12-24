import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F
from main import config
from optim import AdamW, get_lr, clip_grad_norm
from train import CrossEntropy, build_model, accumulate, forward_loss, train, update


class TrainingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.c = config(layers=2, heads=2, hidden=16, d_ffn=32, device="cpu",
                        precision="fp32", batch_size=4, seq_len=8, micro_batch_size=2,
                        steps=4, warmup=1, timing_warmup=1, eval_batches=1,
                        save_interval=2, eval_interval=2)
        self.x, self.y = torch.randint(32, (2, 4, 8))

    def test_cross_entropy(self):
        x = (torch.randn(4, 8, 32, dtype=torch.double) * 1000).requires_grad_()
        x.data[0, 0] = 0
        a = CrossEntropy(x, self.y)
        b = F.cross_entropy(x.flatten(0, 1), self.y.flatten())
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a, x)[0], torch.autograd.grad(b, x)[0])

    def test_causality_and_rope(self):
        model = build_model(self.c, 32)
        z = self.x.clone()
        z[:, 4:] = (z[:, 4:] + 1) % 32
        torch.testing.assert_close(model(z)[:, :4], model(self.x)[:, :4])
        q = torch.randn(4, 2, 8, 8)
        r = model.transformer_blocks[0].mha.RoPE(q)
        torch.testing.assert_close(q.norm(dim=-1), r.norm(dim=-1))
        torch.testing.assert_close(q[:, :, 0], r[:, :, 0])

    def test_adamw(self):
        a = [torch.randn(3, 5, dtype=torch.double) for _ in range(2)]
        b = [p.clone() for p in a]
        args = dict(lr=0.01, betas=(0.9, 0.95), weight_decay=0.11, eps=0.0001)
        ours, ref = AdamW(a, **args), torch.optim.AdamW(b, **args)
        for step in range(8):
            for i in range(2):
                a[i].grad = b[i].grad = None if i and step % 3 == 0 else torch.randn_like(a[i])
            ours.step()
            ref.step()
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)

    def test_clip(self):
        for limit in (1., 100.):
            p = [torch.zeros(3), torch.zeros(5), torch.zeros(2)]
            q = [x.clone() for x in p]
            for x, y in zip(p[:2], q[:2]):
                x.grad = torch.randn_like(x)
                y.grad = x.grad.clone()
            torch.testing.assert_close(clip_grad_norm(p, limit), torch.nn.utils.clip_grad_norm_(q, limit))
            torch.testing.assert_close([x.grad for x in p], [x.grad for x in q])

    def test_schedule(self):
        rates = [get_lr(i, 6, 2, 1, 0.1) for i in range(1, 7)]
        for i, lr in zip([0, 1, 3, 5], [0.5, 1., 0.55, 0.1]):
            self.assertAlmostEqual(rates[i], lr)
        self.assertEqual(get_lr(1, 6, 0, 1, 0), 1.)
        self.assertEqual(get_lr(6, 6, 0, 1, 0), 0.)

    def test_accumulation_and_recomputation(self):
        a = build_model(self.c, 32)
        ref = forward_loss(a, self.x, self.y, self.c)
        ref.backward()
        for micro in (1, 2, 4):
            self.c.micro_batch_size = micro
            self.c.checkpoint_blocks = micro == 2
            b = build_model(self.c, 32)
            loss = accumulate(b, self.x, self.y, self.c)
            torch.testing.assert_close(ref, loss)
            for p, q in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-7)

    @unittest.skipUnless(torch.cuda.is_available(), "needs GPU")
    def test_bf16_gpu(self):
        self.c.precision, self.c.device = "bf16", "cuda"
        a = build_model(self.c, 32).cuda()
        loss, norm, _ = update(a, AdamW(a.parameters()), self.x.cuda(), self.y.cuda(), self.c, 1)
        self.assertTrue(math.isfinite(norm) and math.isfinite(loss))
        self.assertTrue(all(p.dtype == p.grad.dtype == torch.float32 for p in a.parameters()))

    def test_partial_micro_matches_full_batch(self):
        self.c.micro_batch_size = 3
        full = build_model(self.c, 32)
        split = build_model(self.c, 32)
        expected = forward_loss(full, self.x, self.y, self.c)
        expected.backward()
        actual = accumulate(split, self.x, self.y, self.c)
        torch.testing.assert_close(actual, expected)
        for p, q in zip(split.parameters(), full.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-7)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.c.save_interval = 3
            import numpy as np
            self.c.data_dir = tmp
            (path / "meta.json").write_text('{"vocab_size":32}')
            for split in ("train", "val"):
                np.save(path / split, np.arange(1000) % 32)
            train(self.c, tmp, weights=path / "one.pt")
            train(self.c, tmp, resume=True, weights=path / "two.pt")
            a, b = [torch.load(path / name, weights_only=True) for name in ("one.pt", "two.pt")]
            torch.testing.assert_close(a["model"], b["model"], rtol=0, atol=0)
            self.assertEqual(len((path / "log.jsonl").read_text().splitlines()), 5)
