"""Token fusion gates, ported from bistate_spfsplat's streaming refine v1
(MergeNet.compute_fuse_gate / compute_means_gate) and adapted to C3G's 2048-d
decoded gaussian tokens. The 2D MergeNet conv is a dense per-pixel mechanism and
is intentionally not ported; matching is sparse 3D here.
"""
from typing import Literal

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

FuseMode = Literal["learned", "fixed", "old_only"]

FIXED_FUSE_GATE = 0.5
FIXED_MEANS_GATE = 0.05


def grad_scale(x: Tensor, scale: float) -> Tensor:
    """Identity in forward; scales gradient by `scale` in backward."""
    return x * scale + (x * (1.0 - scale)).detach()


class TokenFuseNet(nn.Module):
    """Learnable gates for cross-window token fusion.

    Each time a global GS is re-observed by a new window, its token is fused as
        fused = (1-g)·accumulated + g·new_observation
    a bounded convex combination -> the retained token encodes ALL windows that
    saw the GS and cannot drift out of the convex hull (v1 core property).
    """

    def __init__(self, d_token: int = 2048, hidden: int = 256) -> None:
        super().__init__()
        # Shared LayerNorm keeps gate inputs on a stationary scale across the
        # recurrent feedback loop (tokens are overwritten then re-fed next window).
        self.token_norm = nn.LayerNorm(d_token)

        # Bias = -1 -> sigmoid ~= 0.27 (lean on accumulated token early).
        self.fuse_gate = nn.Sequential(
            nn.Linear(d_token * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        nn.init.constant_(self.fuse_gate[-2].bias, -1.0)

        # Bias = -3 -> sigmoid ~= 0.05: small step of the global mean toward the
        # aligned new observation.
        self.means_gate = nn.Sequential(
            nn.Linear(d_token * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        nn.init.constant_(self.means_gate[-2].bias, -3.0)

    def compute_fuse_gate(
        self,
        old_tokens: Float[Tensor, "n d"],
        obs_tokens: Float[Tensor, "n d"],
        mode: FuseMode = "learned",
    ) -> Float[Tensor, "n 1"]:
        if mode == "fixed":
            return torch.full(
                (old_tokens.shape[0], 1), FIXED_FUSE_GATE, device=old_tokens.device
            )
        if mode == "old_only":
            return torch.zeros((old_tokens.shape[0], 1), device=old_tokens.device)
        old_n = self.token_norm(old_tokens)
        obs_n = self.token_norm(obs_tokens)
        return self.fuse_gate(torch.cat([old_n, obs_n], dim=-1))

    def compute_means_gate(
        self,
        old_tokens: Float[Tensor, "n d"],
        obs_tokens: Float[Tensor, "n d"],
        mode: FuseMode = "learned",
    ) -> Float[Tensor, "n 1"]:
        if mode == "fixed":
            return torch.full(
                (old_tokens.shape[0], 1), FIXED_MEANS_GATE, device=old_tokens.device
            )
        if mode == "old_only":
            return torch.zeros((old_tokens.shape[0], 1), device=old_tokens.device)
        old_n = self.token_norm(old_tokens)
        obs_n = self.token_norm(obs_tokens)
        return self.means_gate(torch.cat([old_n, obs_n], dim=-1))
