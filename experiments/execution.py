import time
import torch

from train import accumulate, finish_update


class Execution:
    def __init__(self, mode):
        self.mode = mode
        self.metrics = {}

    def prepare(self, model, x, y, c):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        self.x, self.y = x.clone(), y.clone()
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                accumulate(model, self.x, self.y, c)
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        self.metrics["prepare_s"] = time.perf_counter() - start
        self.metrics["capture_s"] = 0.
        if self.mode == "graph":
            start = time.perf_counter()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.loss = accumulate(model, self.x, self.y, c)
            self.grads = [p.grad for p in model.parameters()]
            torch.cuda.synchronize()
            self.metrics["capture_s"] = time.perf_counter() - start

        self.metrics["setup_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        self.metrics["setup_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30

    def gradients(self, model, optimizer, x, y, c):
        self.x.copy_(x)
        self.y.copy_(y)
        if self.mode == "eager":
            optimizer.zero_grad(set_to_none=True)
            return accumulate(model, self.x, self.y, c)
        self.graph.replay()
        return self.loss

    def __call__(self, model, optimizer, x, y, c, step):
        loss = self.gradients(model, optimizer, x, y, c)
        return finish_update(model, optimizer, loss, c, step)
