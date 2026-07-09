"""Cross-window Sim(3) alignment for streaming C3G.

All functions operate on a single batch element (no batch dim). Two spaces per
window: GS space (model output, window's first-camera frame at dataset-normalized
scale) and PM space (frozen VGGT point-head output, same frame, VGGT-canonical
scale). They differ by the scalar ``r_w`` estimated per window.
"""
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor


@dataclass
class Sim3:
    """x -> s * R @ x + t"""

    s: Tensor  # scalar
    R: Float[Tensor, "3 3"]
    t: Float[Tensor, " 3"]

    @staticmethod
    def identity(device, dtype=torch.float32) -> "Sim3":
        return Sim3(
            s=torch.ones((), device=device, dtype=dtype),
            R=torch.eye(3, device=device, dtype=dtype),
            t=torch.zeros(3, device=device, dtype=dtype),
        )

    @staticmethod
    def from_scale(s: Tensor) -> "Sim3":
        return Sim3(
            s=s,
            R=torch.eye(3, device=s.device, dtype=s.dtype),
            t=torch.zeros(3, device=s.device, dtype=s.dtype),
        )

    def compose(self, other: "Sim3") -> "Sim3":
        """Returns T such that T(x) = self(other(x))."""
        return Sim3(
            s=self.s * other.s,
            R=self.R @ other.R,
            t=self.s * (self.R @ other.t) + self.t,
        )

    def apply_points(self, x: Float[Tensor, "n 3"]) -> Float[Tensor, "n 3"]:
        return self.s * (x @ self.R.transpose(-1, -2)) + self.t


def quat_multiply(
    q1: Float[Tensor, "n 4"], q2: Float[Tensor, "n 4"]
) -> Float[Tensor, "n 4"]:
    """Hamilton product, xyzw order (rasterizer/adapter convention)."""
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dim=-1,
    )


def mat_to_quat_xyzw(R: Float[Tensor, "3 3"]) -> Float[Tensor, " 4"]:
    """Rotation matrix -> quaternion in xyzw order (robust Shepperd's method)."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = torch.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = torch.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = torch.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = torch.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return torch.stack([x, y, z, w])


def weighted_umeyama(
    x: Float[Tensor, "n 3"],
    y: Float[Tensor, "n 3"],
    w: Float[Tensor, " n"],
) -> Sim3:
    """Closed-form weighted Sim(3) with x -> y correspondences (Umeyama 1991)."""
    w = w / w.sum().clamp_min(1e-12)
    mu_x = (w[:, None] * x).sum(dim=0)
    mu_y = (w[:, None] * y).sum(dim=0)
    xc = x - mu_x
    yc = y - mu_y
    var_x = (w * (xc**2).sum(dim=-1)).sum()
    cov = (w[:, None, None] * yc[:, :, None] * xc[:, None, :]).sum(dim=0)  # 3x3
    U, D, Vh = torch.linalg.svd(cov.double())
    S = torch.eye(3, device=cov.device, dtype=torch.float64)
    if torch.det(U @ Vh) < 0:
        S[2, 2] = -1.0
    R = (U @ S @ Vh).to(x.dtype)
    s = ((D * S.diagonal()).sum() / var_x.double().clamp_min(1e-12)).to(x.dtype)
    t = mu_y - s * (R @ mu_x)
    return Sim3(s=s, R=R, t=t)


def estimate_window_scale_ratio(
    gs_depth: Float[Tensor, "h w"],
    gs_alpha: Float[Tensor, "h w"],
    pm_z: Float[Tensor, "h w"],
    pm_conf: Float[Tensor, "h w"],
    alpha_threshold: float = 0.5,
) -> Tensor:
    """r_w = GS units per PM unit, from the window's first view.

    Median of PIXEL-ALIGNED depth ratios (not a ratio of medians computed over
    different pixel sets, which is biased when the sparse GS render covers only
    part of the image). ``gs_depth`` is the rasterizer's unnormalized
    alpha-blend depth; normalized by alpha before the ratio.
    """
    valid = (gs_alpha > alpha_threshold) & (pm_conf >= pm_conf.median()) & (pm_z > 1e-6)
    if valid.sum() < 32:
        valid = (gs_alpha > 0.5 * gs_alpha.max()) & (pm_z > 1e-6)
    ratio = (gs_depth[valid] / gs_alpha[valid].clamp_min(1e-6)) / pm_z[valid]
    return ratio.median()


def estimate_scale_to_global(
    pm_prev_glob: Float[Tensor, "n 3"],
    pm_cur: Float[Tensor, "n 3"],
    t_anchor: Float[Tensor, " 3"],
) -> Tensor:
    """1-D scale of the current window's PM space w.r.t. global space, given
    known rotation/translation (GT-assisted alignment).

    With X_glob = R·(s·x) + t and pixel-aligned correspondences, rotation
    invariance gives s = ||X_glob − t|| / ||x|| per pixel; robust median.
    """
    num = (pm_prev_glob - t_anchor).norm(dim=-1)
    den = pm_cur.norm(dim=-1).clamp_min(1e-9)
    return (num / den).median()


def align_from_overlap(
    pm_prev: Float[Tensor, "o h w 3"],
    conf_prev: Float[Tensor, "o h w"],
    pm_cur: Float[Tensor, "o h w 3"],
    conf_cur: Float[Tensor, "o h w"],
    top_m: int = 8192,
) -> Sim3:
    """Sim(3) mapping current-window PM space -> previous-window PM space, from
    pixel-aligned pointmaps of the shared overlap frames."""
    o = pm_prev.shape[0]
    xs, ys, ws = [], [], []
    for f in range(o):
        c = (conf_cur[f] * conf_prev[f]).reshape(-1)
        m = min(top_m, c.shape[0])
        w_f, idx = torch.topk(c, m)
        xs.append(pm_cur[f].reshape(-1, 3)[idx])
        ys.append(pm_prev[f].reshape(-1, 3)[idx])
        ws.append(w_f)
    return weighted_umeyama(torch.cat(xs), torch.cat(ys), torch.cat(ws))


def align_from_cameras(
    c2w_prev: Float[Tensor, "o 4 4"],
    c2w_cur: Float[Tensor, "o 4 4"],
    z_prev_median: Tensor,
    z_cur_median: Tensor,
) -> Sim3:
    """Fallback Sim(3) (cur -> prev) from per-window camera-head poses of the
    overlap frames. Scale from camera-baseline ratio when >= 2 overlap frames,
    else from point-head depth medians of the single overlap frame."""
    o = c2w_prev.shape[0]
    # Chordal L2 mean of the per-frame relative rotations.
    M = torch.zeros(3, 3, device=c2w_prev.device, dtype=c2w_prev.dtype)
    for f in range(o):
        M = M + c2w_prev[f, :3, :3] @ c2w_cur[f, :3, :3].transpose(-1, -2)
    U, _, Vh = torch.linalg.svd(M.double())
    S = torch.eye(3, device=M.device, dtype=torch.float64)
    if torch.det(U @ Vh) < 0:
        S[2, 2] = -1.0
    R = (U @ S @ Vh).to(c2w_prev.dtype)

    if o >= 2:
        d_prev = (c2w_prev[1:, :3, 3] - c2w_prev[:-1, :3, 3]).norm(dim=-1).sum()
        d_cur = (c2w_cur[1:, :3, 3] - c2w_cur[:-1, :3, 3]).norm(dim=-1).sum()
        s = (d_prev / d_cur.clamp_min(1e-12)).clamp(1e-3, 1e3)
    else:
        s = (z_prev_median / z_cur_median.clamp_min(1e-12)).clamp(1e-3, 1e3)

    t = (c2w_prev[:, :3, 3] - s * (c2w_cur[:, :3, 3] @ R.transpose(-1, -2))).mean(dim=0)
    return Sim3(s=s, R=R, t=t)
