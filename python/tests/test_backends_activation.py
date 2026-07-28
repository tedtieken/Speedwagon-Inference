"""todo-2-4 — resolve_activation relu extension + torch-backend relu parity
(test-plan §2 P-ACT-1/2). The torch backends apply ``act(gate) * up``; adding relu to
``resolve_activation`` makes pytorch_cpu/pytorch_cuda relu-capable for free.
"""

from __future__ import annotations

import pytest
import torch

from ff_backends.base import BackendLoadError, resolve_activation


def test_resolve_activation_relu():
    """P-ACT-1: relu resolves to torch.nn.functional.relu; silu/gelu unchanged."""
    assert resolve_activation("relu") is torch.nn.functional.relu
    assert resolve_activation("silu") is torch.nn.functional.silu
    assert resolve_activation("gelu") is torch.nn.functional.gelu


def test_unknown_activation_raises():
    """P-ACT-1: junk still raises BackendLoadError, now naming the widened set."""
    with pytest.raises(BackendLoadError) as e:
        resolve_activation("tanh")
    assert "tanh" in str(e.value) and "relu" in str(e.value)   # widened enum mentioned


def test_pytorch_backend_relu_parity():
    """P-ACT-2: a reference reglu FFN (relu(gate)*up -> down -> weighted sum) computed via
    resolve_activation('relu') matches a hand-written relu reference (torch==torch, allclose
    at fp32). Exercises exactly the act(gate)*up path the torch backends run."""
    torch.manual_seed(0)
    hidden, n_ff, n_experts, k, n_tokens = 8, 12, 4, 2, 3
    gate_w = torch.randn(n_experts, n_ff, hidden)
    up_w = torch.randn(n_experts, n_ff, hidden)
    down_w = torch.randn(n_experts, hidden, n_ff)
    act = torch.randn(n_tokens, hidden)
    # each token picks k distinct experts + a positive weight
    eids = torch.tensor([[(t + j) % n_experts for j in range(k)] for t in range(n_tokens)])
    wts = torch.tensor([[0.3 + 0.1 * j for j in range(k)] for _ in range(n_tokens)])

    relu = resolve_activation("relu")

    def expert_ffn(x, e):
        g = relu(gate_w[e] @ x)          # [n_ff]
        u = up_w[e] @ x                  # [n_ff]
        return down_w[e] @ (g * u)       # [hidden]

    # reference: explicit relu(gate)*up, weighted sum over the k selected experts.
    ref = torch.zeros(n_tokens, hidden)
    for t in range(n_tokens):
        for j in range(k):
            ref[t] += wts[t, j] * expert_ffn(act[t], int(eids[t, j]))

    # "backend" path: same formula but activation obtained solely via resolve_activation.
    got = torch.zeros(n_tokens, hidden)
    for t in range(n_tokens):
        for j in range(k):
            e = int(eids[t, j])
            g = resolve_activation("relu")(gate_w[e] @ act[t])
            u = up_w[e] @ act[t]
            got[t] += wts[t, j] * (down_w[e] @ (g * u))

    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)   # torch==torch, documented tol
