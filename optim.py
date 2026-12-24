import math
from collections import defaultdict

import torch


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def _batches(self, params):
        batches = defaultdict(list)
        for p in params:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state.update(step=0, m=torch.zeros_like(p), v=torch.zeros_like(p))
            state["step"] += 1
            batches[state["step"]].append((p, p.grad, state["m"], state["v"]))

        for step, batch in batches.items():
            yield step, zip(*batch)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            for t, (params, grads, m, v) in self._batches(group["params"]):
                torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
                torch._foreach_lerp_(m, grads, 1 - b1)
                torch._foreach_mul_(v, b2)
                torch._foreach_addcmul_(v, grads, grads, value=1 - b2)

                denom = torch._foreach_sqrt(v)
                torch._foreach_div_(denom, math.sqrt(1 - b2 ** t))
                torch._foreach_add_(denom, group["eps"])
                torch._foreach_addcdiv_(params, m, denom, value=-lr / (1 - b1 ** t))


def get_lr(step, steps, warmup, max_lr, min_lr):
    if step <= warmup:
        return max_lr * step / warmup
    start = max(1, warmup)
    progress = (step - start) / max(1, steps - start)
    return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def clip_grad_norm(params, max_norm):
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.tensor(0.)
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2)))
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.)
    torch._foreach_mul_(grads, scale)
    return norm
