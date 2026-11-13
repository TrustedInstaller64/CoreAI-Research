#!/usr/bin/env python3
"""Reference implementation: exact, head-vectorized blocked attention for ANE.

Why this exists
---------------
`coreai_models.primitives.ios.sdpa.BlockedSDPA` unrolls a Python loop per head
and per key block. On the current Core AI runtime (macOS 27 / M1) that graph
pattern makes `ANECCompile()` fail with "Couldn't do topological sort", so the
whole layer falls back to MPSGraph. Moving the head loop into the batch axis of
`bmm` (i.e. computing all 16 heads at once) removes the pattern and the exact
online-softmax algorithm is fully placed on ANE at full 8192.

Contract
--------
- q:    (1, num_heads*head_dim, 1, q_len)  BC1S, fp16
- k/v:  (1, num_heads*head_dim, 1, key_len) BC1S, fp16
- mask: (1, key_len, 1, 1) additive f16 key-only padding mask, 0 / -40000
        (the same layout `BlockedSDPA` takes; no layout change needed)
- out:  (1, num_heads*head_dim, 1, q_len) BC1S, fp16

Exactness: standard online softmax over key blocks; algebraically identical to
a full softmax over all keys. Only fp16 rounding differs.

ANE notes (measured 2026-11-11, M1/macOS 27):
- q=8192, B=1024 -> 274 nodes, liveness ~606.6 MB, fullyPlacedOnANE
- q=8192, B=512  -> 530 nodes, liveness ~337.1 MB, fullyPlacedOnANE
- q=8192, B=256  -> 1042 nodes, liveness ~202.4 MB, fullyPlacedOnANE
- full layer (LN+QKV+this+O+MLP, B=256) -> 1094 nodes, ~238.1 MB, fullyPlacedOnANE
- NOTE: a tiny q=8/ctx=16/B=8 graph (82 nodes) was NOT placed on ANE. The ANE
  result is only established for the full-size graphs above; do not infer it
  from a tiny smoke test.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class VectorizedBlockedSDPA(nn.Module):
    """Exact multi-head blocked attention with heads on the bmm batch axis."""

    def __init__(self, num_heads: int = 16, head_dim: int = 64, block_size: int = 256) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        # fp16 buffer so the graph contains no fp32 constant.
        self.register_buffer("_scale", torch.tensor(head_dim**-0.5, dtype=torch.float16))

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        heads, dim, block = self.num_heads, self.head_dim, self.block_size
        q_len, key_len = query.shape[-1], key.shape[-1]
        # (1, H*D, 1, S) -> (1, H, S, D), bmm batch = H
        qh = query.reshape(1, heads, dim, q_len).permute(0, 1, 3, 2)
        kh = key.reshape(1, heads, dim, key_len).permute(0, 1, 3, 2)
        vh = value.reshape(1, heads, dim, key_len).permute(0, 1, 3, 2)

        m = torch.full((1, heads, q_len, 1), -40000.0, dtype=query.dtype)
        den = torch.zeros((1, heads, q_len, 1), dtype=query.dtype)
        acc = torch.zeros((1, heads, q_len, dim), dtype=query.dtype)

        for lo in range(0, key_len, block):
            hi = min(lo + block, key_len)
            scores = (qh @ kh[:, :, lo:hi, :].transpose(-1, -2)) * self._scale  # (1,H,Q,B)
            scores = scores + attention_mask[:, lo:hi].permute(0, 2, 3, 1)  # (1,1,1,B)
            m_new = torch.maximum(m, scores.max(dim=-1, keepdim=True).values)
            corr = torch.exp(m - m_new)
            p = torch.exp(scores - m_new)
            prev = den * corr
            den = prev + p.sum(dim=-1, keepdim=True)
            acc = (acc * prev + p @ vh[:, :, lo:hi, :]) / den
            m = m_new

        return acc.permute(0, 1, 3, 2).reshape(1, heads * dim, 1, q_len)


# ---------------------------------------------------------------------------
# Self-test: compare with a plain full-softmax reference (fp32 and fp16).
# ---------------------------------------------------------------------------


def _reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor,
               heads: int = 16, dim: int = 64) -> torch.Tensor:
    qh = q.reshape(1, heads, dim, q.shape[-1]).permute(0, 1, 3, 2)
    kh = k.reshape(1, heads, dim, k.shape[-1]).permute(0, 1, 3, 2)
    vh = v.reshape(1, heads, dim, v.shape[-1]).permute(0, 1, 3, 2)
    scores = (qh @ kh.transpose(-1, -2)) * (dim ** -0.5)
    # mask is (1,K,1,1) -> (1,1,1,K)
    scores = scores + mask.permute(0, 2, 3, 1)
    p = torch.softmax(scores, dim=-1)
    out = p @ vh
    return out.permute(0, 1, 3, 2).reshape(1, heads * dim, 1, q.shape[-1])


def selftest() -> None:
    torch.manual_seed(0)
    heads, dim = 16, 64
    for qn, kn, block, dtype in ((8, 16, 8, torch.float32), (64, 128, 32, torch.float32),
                                 (8, 16, 8, torch.float16), (64, 128, 32, torch.float16)):
        q = torch.randn(1, heads * dim, 1, qn, dtype=dtype)
        k = torch.randn(1, heads * dim, 1, kn, dtype=dtype)
        v = torch.randn(1, heads * dim, 1, kn, dtype=dtype)
        mask = torch.zeros(1, kn, 1, 1, dtype=dtype)
        mask[..., kn // 2:, :, :] = -40000.0
        model = VectorizedBlockedSDPA(heads, dim, block).eval().to(dtype)
        with torch.no_grad():
            got = model(q, k, v, mask)
            ref = _reference(q.float(), k.float(), v.float(), mask.float(), heads, dim)
        d = (got.float() - ref).abs()
        print(f"q={qn} k={kn} B={block} {str(dtype).split('.')[-1]}: "
              f"max_abs_err={d.max().item():.3e} rmse={d.pow(2).mean().sqrt().item():.3e}")


if __name__ == "__main__":
    selftest()
