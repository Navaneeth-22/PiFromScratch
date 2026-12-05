"""LoRA in numpy (lesson 25): why fine-tuning a 7B model fits on one GPU.

Full fine-tuning updates every weight matrix W (d_out x d_in). LoRA freezes W
and learns a low-rank update instead:

    W' = W + (alpha / r) * B @ A      A: (r x d_in), B: (d_out x r), r << d

For a 4096 x 4096 projection with r = 16 that's 131k trainable parameters
instead of 16.8M (0.8%). B starts at zero, so training starts exactly from
the base model. After training, B @ A can be merged into W: zero inference
overhead. Or kept separate, so one base model can serve many adapters.

QLoRA = the same, with the frozen base stored in 4-bit, so a 7B model's
weights take ~4 GB instead of ~14 GB.

Run:  uv run python -m hermes_lite.internals.lora
"""

from __future__ import annotations

import numpy as np


class LoRALinear:
    def __init__(self, W: np.ndarray, r: int = 8, alpha: float = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = W  # frozen
        d_out, d_in = W.shape
        self.A = rng.normal(0, 1 / np.sqrt(d_in), (r, d_in))  # trainable
        self.B = np.zeros((d_out, r))  # trainable, zero-init -> starts identical to the base model
        self.scale = alpha / r

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.W.T + self.scale * (x @ self.A.T) @ self.B.T

    def merged(self) -> np.ndarray:
        return self.W + self.scale * self.B @ self.A

    @property
    def trainable(self) -> int:
        return self.A.size + self.B.size


def lora_params(d_in: int, d_out: int, r: int) -> int:
    return r * (d_in + d_out)


def train_demo(steps: int = 500, lr: float = 0.5, r: int = 4, alpha: float | None = None) -> tuple[float, float]:
    """Fit a rank-r LoRA adapter so the layer imitates a target layer that differs by a rank-4 change."""
    rng = np.random.default_rng(0)
    d = 64
    W = rng.normal(0, 0.1, (d, d))
    delta = rng.normal(0, 0.1, (d, 4)) @ rng.normal(0, 0.1, (4, d))  # the "new behaviour" to learn
    target = W + delta
    layer = LoRALinear(W, r=r, alpha=r if alpha is None else alpha)  # alpha = r: scale 1
    x = rng.normal(size=(256, d))
    y = x @ target.T
    loss0 = float(np.mean((layer(x) - y) ** 2))
    for _ in range(steps):  # plain gradient descent on mean squared error; only A and B change
        h = x @ layer.A.T  # (n, r)
        err = 2 * (layer(x) - y) / y.size  # dLoss/dOutput
        grad_B = layer.scale * err.T @ h
        grad_A = layer.scale * (err @ layer.B).T @ x
        layer.B -= lr * grad_B * d
        layer.A -= lr * grad_A * d
    return loss0, float(np.mean((layer(x) - y) ** 2))


if __name__ == "__main__":
    for name, d_in, d_out in [("4096x4096 attention proj", 4096, 4096), ("4096x14336 MLP proj", 4096, 14336)]:
        for r in (8, 16, 64):
            print(f"{name:26} r={r:<3} LoRA params {lora_params(d_in, d_out, r):>10,} vs full {d_in * d_out:>12,} "
                  f"({lora_params(d_in, d_out, r) / (d_in * d_out):.2%})")
    before, after = train_demo()
    print(f"LoRA training demo: loss {before:.5f} -> {after:.6f} while the base weights stayed frozen")
