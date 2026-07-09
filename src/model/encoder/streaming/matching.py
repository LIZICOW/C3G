"""Sparse local<->global GS matching for streaming C3G (refine/spawn channels).

Replaces v1's dense pixel_to_gs scatter with 3D nearest-neighbour matching.
All functions operate on a single batch element. Extrinsics are camera-to-world
(pixelSplat/C3G convention, OpenCV axes); intrinsics are normalized to [0, 1].
"""
from typing import NamedTuple

import torch
from jaxtyping import Bool, Float, Int64
from torch import Tensor


def project_points(
    means: Float[Tensor, "n 3"],
    c2w: Float[Tensor, "v 4 4"],
    intrinsics: Float[Tensor, "v 3 3"],
) -> tuple[
    Float[Tensor, "v n 2"],  # uv in [0, 1]
    Float[Tensor, "v n"],  # camera-space z
    Bool[Tensor, "v n"],  # in front of camera and inside image bounds
]:
    w2c = c2w.inverse()
    pts_h = torch.cat([means, torch.ones_like(means[:, :1])], dim=-1)  # n 4
    cam = torch.einsum("vij,nj->vni", w2c, pts_h)[..., :3]  # v n 3
    z = cam[..., 2]
    uv = torch.einsum("vij,vnj->vni", intrinsics, cam / z.unsqueeze(-1).clamp_min(1e-8))
    uv = uv[..., :2]
    valid = (
        (z > 1e-6)
        & (uv[..., 0] >= 0.0)
        & (uv[..., 0] <= 1.0)
        & (uv[..., 1] >= 0.0)
        & (uv[..., 1] <= 1.0)
    )
    return uv, z, valid


def sample_maps(
    maps: Float[Tensor, "v h w"],
    uv: Float[Tensor, "v n 2"],
) -> Float[Tensor, "v n"]:
    """Nearest-neighbour sampling of per-view maps at normalized uv."""
    v, h, w = maps.shape
    x = (uv[..., 0] * w).long().clamp(0, w - 1)
    y = (uv[..., 1] * h).long().clamp(0, h - 1)
    flat = maps.reshape(v, h * w)
    return flat.gather(1, y * w + x)


def nn_spacing(means: Float[Tensor, "n 3"]) -> Float[Tensor, " n"]:
    """Distance of each point to its nearest sibling — the cloud's own spacing,
    used as the self-calibrating match radius scale."""
    d = torch.cdist(means, means)
    d.fill_diagonal_(float("inf"))
    return d.min(dim=1).values


def visibility_mask(
    alpha_maps: Float[Tensor, "v h w"],
    uv: Float[Tensor, "v n 2"],
    valid: Bool[Tensor, "v n"],
    alpha_threshold: float = 0.05,
) -> Bool[Tensor, " n"]:
    """A global GS counts as visible in the window if, in any window view, it
    projects inside the image where the rendered cloud has alpha above the
    threshold (v1 visibility gate)."""
    alpha = sample_maps(alpha_maps, uv)
    return (valid & (alpha > alpha_threshold)).any(dim=0)


class MatchResult(NamedTuple):
    matched_local: Int64[Tensor, " m"]
    matched_global: Int64[Tensor, " m"]
    unmatched_local: Int64[Tensor, " u"]


def match_local_to_global(
    local_means: Float[Tensor, "nl 3"],
    global_means: Float[Tensor, "ng 3"],
    visible_global: Bool[Tensor, " ng"],
    radius: Float[Tensor, " nl"],
) -> MatchResult:
    """Greedy one-to-one nearest-neighbour matching within a per-local radius,
    restricted to global GS visible in the current window."""
    device = local_means.device
    nl = local_means.shape[0]
    all_local = torch.arange(nl, device=device)
    vis_idx = visible_global.nonzero(as_tuple=True)[0]
    if vis_idx.numel() == 0:
        return MatchResult(
            matched_local=all_local[:0],
            matched_global=vis_idx[:0],
            unmatched_local=all_local,
        )

    d = torch.cdist(local_means, global_means[vis_idx])  # nl x nv
    best_d, best_j = d.min(dim=1)
    cand = (best_d < radius).nonzero(as_tuple=True)[0]
    if cand.numel() == 0:
        return MatchResult(
            matched_local=all_local[:0],
            matched_global=vis_idx[:0],
            unmatched_local=all_local,
        )

    # Greedy one-to-one by ascending distance on each local's best candidate.
    order = cand[torch.argsort(best_d[cand])]
    taken: set[int] = set()
    matched_l, matched_g = [], []
    for i, j in zip(order.tolist(), best_j[order].tolist()):
        if j not in taken:
            taken.add(j)
            matched_l.append(i)
            matched_g.append(j)
    matched_local = torch.tensor(matched_l, dtype=torch.long, device=device)
    matched_global = vis_idx[torch.tensor(matched_g, dtype=torch.long, device=device)]
    unmatched_mask = torch.ones(nl, dtype=torch.bool, device=device)
    unmatched_mask[matched_local] = False
    return MatchResult(
        matched_local=matched_local,
        matched_global=matched_global,
        unmatched_local=unmatched_mask.nonzero(as_tuple=True)[0],
    )


def spawn_veto_mask(
    cand_means: Float[Tensor, "n 3"],
    alpha_maps: Float[Tensor, "v h w"],
    depth_maps: Float[Tensor, "v h w"],
    c2w: Float[Tensor, "v 4 4"],
    intrinsics: Float[Tensor, "v 3 3"],
    alpha_threshold: float = 0.3,
    depth_rel_threshold: float = 0.1,
) -> Bool[Tensor, " n"]:
    """Duplicate veto for spawn candidates (v1 spawn channel, scale-robust).

    Veto if in any window view the already-rendered global cloud is solid at the
    candidate's pixel AND agrees with the candidate's depth (relative test).
    ``depth_maps`` is the rasterizer's unnormalized alpha-blend depth and is
    normalized by alpha here (same-cloud comparison only).
    """
    uv, z, valid = project_points(cand_means, c2w, intrinsics)
    alpha = sample_maps(alpha_maps, uv)
    depth = sample_maps(depth_maps, uv) / alpha.clamp_min(1e-6)
    solid = valid & (alpha > alpha_threshold)
    agrees = (depth - z).abs() < depth_rel_threshold * z.clamp_min(1e-6)
    return (solid & agrees).any(dim=0)
