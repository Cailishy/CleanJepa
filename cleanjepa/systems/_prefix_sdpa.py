"""Pure-PyTorch branch attention over a shared prefix used by SDPA dispatch and Triton fallback."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _branch_prefix_attention_pytorch(
    q_b: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
    *,
    causal_branches: bool = False,
) -> torch.Tensor:
    """Exact pure-PyTorch branch attention over shared prefix `(k_p, v_p)` + branch `(k_b, v_b)`.

    Expects validated shapes:
        - `q_b, k_b, v_b`: `(B, K, H, M, Dh)`
        - `k_p, v_p`: `(B, H, C, Dh)`
    Returns `(B, K, H, M, Dh)`.
    """
    B, K, H, M, Dh = q_b.shape
    C = k_p.size(2)
    if B == 0 or K == 0 or M == 0:
        return torch.empty_like(q_b)

    q_flat = q_b.reshape(B * K, H, M, Dh)
    if C == 0:
        k_flat = k_b.reshape(B * K, H, M, Dh)
        v_flat = v_b.reshape(B * K, H, M, Dh)
        out = F.scaled_dot_product_attention(q_flat, k_flat, v_flat, is_causal=causal_branches)
        return out.reshape(B, K, H, M, Dh)

    # Expand prefix as a broadcast view until cat; folds B * K with zero cross-branch compute.
    k_p_exp = k_p.unsqueeze(1).expand(B, K, H, C, Dh)
    v_p_exp = v_p.unsqueeze(1).expand(B, K, H, C, Dh)
    k_flat = torch.cat([k_p_exp, k_b], dim=3).reshape(B * K, H, C + M, Dh)
    v_flat = torch.cat([v_p_exp, v_b], dim=3).reshape(B * K, H, C + M, Dh)

    attn_mask: torch.Tensor | None = None
    if causal_branches:
        # Tiny (M, C + M) mask: all C prefix keys visible, branch keys lower-triangular.
        prefix_ok = torch.ones((M, C), dtype=torch.bool, device=q_b.device)
        branch_ok = torch.tril(torch.ones((M, M), dtype=torch.bool, device=q_b.device))
        attn_mask = torch.cat([prefix_ok, branch_ok], dim=1)

    out = F.scaled_dot_product_attention(q_flat, k_flat, v_flat, attn_mask=attn_mask)
    return out.reshape(B, K, H, M, Dh)
