import unittest

import torch

from main import config
from train import build_model, forward_loss


class FollowupTest(unittest.TestCase):
    def test_attention_tiles_are_independent_by_sequence(self):
        c = config(layers=2, heads=4, hidden=32, d_ffn=64, device="cpu", precision="fp32")
        full = build_model(c, 100)
        c.attention_tile = 2
        split = build_model(c, 100)
        x, y = torch.randint(100, (2, 5, 16))
        a = forward_loss(full, x, y, c)
        b = forward_loss(split, x, y, c)
        torch.testing.assert_close(a, b)
        a.backward()
        b.backward()
        for p, q in zip(full.parameters(), split.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-7, rtol=1e-5)

    def test_counterbalance(self):
        from experiments.dispatch import orders, PLAN
        for study in PLAN:
            schedule = list(orders(study))
            n = len(PLAN[study]["micros"])
            for i in range(0, len(schedule), 2*n):
                a, b = schedule[i:i+n], schedule[i+n:i+2*n]
                for (_, m1, modes1), (_, m2, modes2) in zip(a, reversed(b)):
                    self.assertEqual(m1, m2)
                    self.assertEqual(modes1, list(reversed(modes2)))

    def test_graph_and_eager_share_the_training_config(self):
        from experiments.dispatch import orders, PLAN, settings
        for study in PLAN:
            for seed, m, modes in orders(study):
                a, b = [vars(settings(study, seed, m, mode)) for mode in modes]
                self.assertNotEqual(a.pop("execution"), b.pop("execution"))
                self.assertEqual(a, b)
                self.assertEqual(a["batch_size"] % m, 0)
                self.assertEqual(a.get("eval_sequences", a["eval_batches"] * a["batch_size"]) * a["seq_len"], 65536)
