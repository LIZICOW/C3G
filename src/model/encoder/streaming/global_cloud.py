"""Mutable global GS cloud for streaming C3G. One instance per batch element.

Index updates go through ``update_matched`` which clones before ``index_copy``:
in-place writes on tensors that already participate in the autograd graph would
otherwise fail or corrupt gradients (v1 lesson, encoder_spfsplat.py:583).
"""
from dataclasses import dataclass, field

import torch
from jaxtyping import Float, Int64
from torch import Tensor


@dataclass
class GlobalCloud:
    means: Float[Tensor, "n 3"]
    covariances: Float[Tensor, "n 3 3"]
    harmonics: Float[Tensor, "n 3 d_sh"]
    opacities: Float[Tensor, " n"]
    scales: Float[Tensor, "n 3"]
    rotations: Float[Tensor, "n 4"]
    token_feature: Float[Tensor, "n d"]
    birth_window: Int64[Tensor, " n"] = field(default=None)  # type: ignore[assignment]
    n_obs: Int64[Tensor, " n"] = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        n = self.means.shape[0]
        device = self.means.device
        if self.birth_window is None:
            self.birth_window = torch.zeros(n, dtype=torch.long, device=device)
        if self.n_obs is None:
            self.n_obs = torch.ones(n, dtype=torch.long, device=device)

    def __len__(self) -> int:
        return self.means.shape[0]

    _UPDATABLE = ("means", "covariances", "harmonics", "opacities", "scales", "rotations")

    def update_matched(self, idx: Int64[Tensor, " m"], **fields: Tensor) -> None:
        """Overwrite the given global indices; clone-before-write for autograd."""
        for name, value in fields.items():
            assert name in self._UPDATABLE, name
            current = getattr(self, name)
            setattr(self, name, current.clone().index_copy(0, idx, value))
        self.n_obs = self.n_obs.clone()
        self.n_obs[idx] += 1

    def set_token_feature(self, idx: Int64[Tensor, " m"], tokens: Tensor) -> None:
        # Recurrent state: always stored detached (v1 lesson).
        self.token_feature = self.token_feature.clone().index_copy(
            0, idx, tokens.detach()
        )

    def concat(
        self,
        window_index: int,
        means: Tensor,
        covariances: Tensor,
        harmonics: Tensor,
        opacities: Tensor,
        scales: Tensor,
        rotations: Tensor,
        token_feature: Tensor,
    ) -> None:
        n_new = means.shape[0]
        device = means.device
        self.means = torch.cat([self.means, means])
        self.covariances = torch.cat([self.covariances, covariances])
        self.harmonics = torch.cat([self.harmonics, harmonics])
        self.opacities = torch.cat([self.opacities, opacities])
        self.scales = torch.cat([self.scales, scales])
        self.rotations = torch.cat([self.rotations, rotations])
        self.token_feature = torch.cat([self.token_feature, token_feature.detach()])
        self.birth_window = torch.cat(
            [
                self.birth_window,
                torch.full((n_new,), window_index, dtype=torch.long, device=device),
            ]
        )
        self.n_obs = torch.cat(
            [self.n_obs, torch.ones(n_new, dtype=torch.long, device=device)]
        )
