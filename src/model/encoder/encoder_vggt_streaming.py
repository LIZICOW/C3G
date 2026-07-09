"""Streaming C3G encoder.

Splits the context views into overlapping windows. Each window runs the frozen
C3G forward (VGGT + gaussian tokens + gmae decoder) under no_grad and yields
2048 local token-GS in the window's own frame. Window 0 initializes the global
cloud; every later window is Sim(3)-aligned into the global frame via the frozen
point-head pointmaps of the overlap frames, then fused with the v1-style
geometric matching + fuse-gate mechanism ported from bistate_spfsplat:
matched local GS update the token feature (bounded convex blend) and re-decode
the matched global GS; unmatched local GS spawn after a duplicate veto.

Trainable parameters: TokenFuseNet gates + stream_gmae_to_gaussians (a copy of
the frozen gmae_to_gaussians head). Everything else stays frozen.
"""
from dataclasses import dataclass, field
from typing import Literal, Optional

import torch
from einops import rearrange
from torch import Tensor, nn

from ..types import Gaussians
from .backbone.croco.misc import freeze_all_params
from .backbone.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from .encoder_vggt import EncoderVGGT, EncoderVGGTCfg
from .streaming.alignment import (
    Sim3,
    align_from_cameras,
    align_from_overlap,
    estimate_scale_to_global,
    estimate_window_scale_ratio,
    mat_to_quat_xyzw,
    quat_multiply,
)
from .streaming.fuse import TokenFuseNet, grad_scale
from .streaming.global_cloud import GlobalCloud
from .streaming.matching import (
    match_local_to_global,
    nn_spacing,
    project_points,
    spawn_veto_mask,
    visibility_mask,
)


@dataclass
class StreamingCfg:
    window_size: int = 4
    overlap: int = 2
    fuse_mode: Literal["learned", "fixed", "old_only"] = "learned"
    camera_source: Literal["gt", "vggt"] = "gt"
    # gt: rotation/translation from GT extrinsics of the window's first view
    # (consistent with camera_source=gt, which already trusts GT poses), only a
    # 1-D scale is estimated from overlap pointmaps. pm: full 7-DoF Umeyama on
    # overlap pointmaps (pose-free, needed for camera_source=vggt).
    alignment_source: Literal["gt", "pm"] = "gt"
    # Match radius = k * (local GS's nearest-sibling distance): a local GS is a
    # duplicate of a global GS only if that global GS is nearer than the local
    # cloud's own spacing. Self-calibrating w.r.t. scene scale.
    match_radius_k: float = 1.0
    match_radius_min: float = 0.0
    match_radius_max: float = 1.0e8
    refine_alpha_threshold: float = 0.05
    spawn_alpha_threshold: float = 0.3
    spawn_depth_rel_threshold: float = 0.1
    umeyama_top_m: int = 8192
    per_window_loss_weight: float = 0.0
    trainable_redecode_head: bool = True
    max_windows: int = -1  # debug: cap the number of windows (-1 = no cap)


@dataclass
class EncoderVGGTStreamingCfg(EncoderVGGTCfg):
    name: Literal["vggt_streaming"]  # overrides the parent literal, no default
    streaming: StreamingCfg = field(default_factory=StreamingCfg)


class EncoderVGGTStreaming(EncoderVGGT):
    cfg: EncoderVGGTStreamingCfg

    def __init__(self, cfg: EncoderVGGTStreamingCfg) -> None:
        super().__init__(cfg)
        assert cfg.gaussians_per_token == 1, (
            "streaming fuse assumes a 1:1 token-to-gaussian mapping"
        )

        self.fuse_net = TokenFuseNet(d_token=2048)
        # Trainable copy of the frozen token->gaussian head: fused tokens are
        # convex blends of tokens from different windows, off the frozen head's
        # training distribution. Weights are copied from gmae_to_gaussians in
        # on_pretrained_loaded() once the C3G checkpoint is in.
        self.stream_gmae_to_gaussians = nn.Linear(
            2048, self.raw_gs_dim * cfg.gaussians_per_token
        )
        if not cfg.streaming.trainable_redecode_head:
            freeze_all_params([self.stream_gmae_to_gaussians])

        # Freeze the entire C3G path; only the streaming modules train.
        freeze_all_params([self.backbone, self.gmae_decoder, self.gmae_to_gaussians])
        self.gaussian_tokens.requires_grad_(False)

        self.last_stream_stats: dict = {}
        self.window_clouds: list[Gaussians] = []

    def on_pretrained_loaded(self) -> None:
        """Called by main.py after checkpoint loading."""
        self.stream_gmae_to_gaussians.load_state_dict(
            self.gmae_to_gaussians.state_dict()
        )

    # ------------------------------------------------------------------ #
    # Window-level frozen C3G forward
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _forward_window(self, images: Tensor, global_step: int) -> dict:
        """Frozen C3G forward on one window. images: (b, vw, 3, h, w)."""
        b, vw, _, h, w = images.shape
        context = {"image": images}

        dec, _, patch_start_idx = self.backbone(context, return_views=False)

        with torch.amp.autocast("cuda", enabled=False):
            res = self.dpt_head(dec, context["image"], patch_start_idx)
        pointmaps = res[0][..., :3]  # (b, vw, h, w, 3), window first-camera frame
        conf = res[1]  # (b, vw, h, w)

        cameras_c2w = None
        if self.cfg.keep_camera_head and hasattr(self.backbone, "camera_head"):
            pose_enc = self.backbone.camera_head(dec)[-1]  # (b, vw, 9)
            extr_w2c, _ = pose_encoding_to_extri_intri(
                pose_enc, image_size_hw=(h, w), build_intrinsics=False
            )
            bottom = torch.tensor(
                [0, 0, 0, 1.0], device=images.device, dtype=extr_w2c.dtype
            ).expand(b, vw, 1, 4)
            cameras_c2w = torch.cat([extr_w2c, bottom], dim=2).inverse()

        dec_feat = dec[-1][:, :, patch_start_idx:]
        dec_feat = rearrange(dec_feat, "b v n d -> b (v n) d")
        all_decoder_tokens = torch.cat(
            (dec_feat, self.gaussian_tokens.unsqueeze(0).expand(b, -1, -1)), dim=1
        )
        decoded_tokens = self.gmae_decoder(all_decoder_tokens, mask=None)
        tokens = decoded_tokens[:, -self.gaussian_tokens.shape[0] :]  # (b, n, 2048)

        gaussian_params = self.gmae_to_gaussians(tokens)
        gaussian_params = rearrange(
            gaussian_params,
            "b n (gpt c) -> b (n gpt) c",
            gpt=self.cfg.gaussians_per_token,
            c=self.raw_gs_dim,
        )
        tokens = tokens.repeat_interleave(self.cfg.gaussians_per_token, dim=1)

        means = gaussian_params[:, :, :3] + self.anchor_positions.unsqueeze(0).repeat(
            b, self.cfg.gaussians_per_token, 1
        )
        raw = gaussian_params[:, :, 3:]
        densities = raw[..., 0].sigmoid()
        opacities = self.map_pdf_to_opacity(densities, global_step)
        dec_gs = self.gaussian_adapter.forward(
            means,
            means[..., -1],
            opacities,
            raw[..., 1:],
        )

        return {
            "means": dec_gs.means,  # (b, n, 3)
            "covariances": dec_gs.covariances,
            "harmonics": dec_gs.harmonics,
            "opacities": dec_gs.opacities,
            "scales": dec_gs.scales,
            "rotations": dec_gs.rotations,
            "tokens": tokens,
            "pointmaps": pointmaps,
            "conf": conf,
            "cameras_c2w": cameras_c2w,
            "vis_depth": res[0][..., -1],
        }

    # ------------------------------------------------------------------ #
    # Re-decode of fused tokens (trainable path)
    # ------------------------------------------------------------------ #

    def _redecode_tokens(self, tokens: Tensor, global_step: int, n_windows: int):
        """Fused tokens (m, 2048) -> gaussian params in window-local units."""
        head = (
            self.stream_gmae_to_gaussians
            if self.cfg.streaming.trainable_redecode_head
            else self.gmae_to_gaussians
        )
        raw = head(tokens)
        raw = rearrange(
            raw, "m (gpt c) -> (m gpt) c", gpt=self.cfg.gaussians_per_token
        )
        # Balance the re-decode gradient against the number of overlapping
        # forward passes per streaming pass (v1 grad-scale trick).
        raw = grad_scale(raw, 1.0 / max(n_windows - 1, 1))
        densities = raw[..., 3].sigmoid()
        opacities = self.map_pdf_to_opacity(densities, global_step)
        # The position channel raw[..., :3] is ignored: means are updated by the
        # gated small step instead.
        return self.gaussian_adapter.forward(
            raw[..., :3],
            raw[..., 2],
            opacities,
            raw[..., 4:],
        )

    # ------------------------------------------------------------------ #
    # Streaming forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        context: dict,
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
        context_feature: Optional[Tensor] = None,
    ) -> Gaussians:
        assert context_feature is None, "feature lifting not supported in streaming"
        scfg = self.cfg.streaming
        device = context["image"].device
        b, v, _, h, w = context["image"].shape

        ws = min(scfg.window_size, v)
        stride = max(ws - scfg.overlap, 1)
        starts = list(range(0, max(v - ws, 0) + 1, stride))
        if starts[-1] + ws < v:
            starts.append(v - ws)
        if scfg.max_windows > 0:
            starts = starts[: scfg.max_windows]
        n_windows = len(starts)

        clouds: list[GlobalCloud] = []
        transforms: list[Sim3] = []  # PM space -> global, per batch element
        # Logged for batch element 0 only (plain floats, one entry per window).
        stats: dict = {
            "n_windows": n_windows,
            "gs_count": [],
            "matched": [],
            "spawned": [],
            "vetoed": [],
            "r_w": [],
            "sim3_scale": [],
            "fuse_gate_mean": [],
            "means_gate_mean": [],
        }
        self.window_clouds = []
        prev_out = None
        prev_start = None
        vis_depth_full = torch.zeros(b, v, h, w, device=device)

        for w_idx, start in enumerate(starts):
            end = start + ws
            out = self._forward_window(context["image"][:, start:end], global_step)
            vis_depth_full[:, start:end] = out["vis_depth"]

            # Per-window GS-vs-pointmap scale ratio r_w and the local cloud's
            # identity-pose render (reused for direct scale estimation).
            r_ws = []
            id_renders = []
            for b_idx in range(b):
                identity = torch.eye(4, device=device).unsqueeze(0)
                alpha0, depth0 = self._render_gating(
                    identity,
                    context["intrinsics"][b_idx, start : start + 1],
                    context["near"][b_idx, start : start + 1],
                    context["far"][b_idx, start : start + 1],
                    (h, w),
                    means=out["means"][b_idx],
                    covariances=out["covariances"][b_idx],
                    opacities=out["opacities"][b_idx],
                )
                id_renders.append((alpha0[0], depth0[0]))
                r_ws.append(
                    estimate_window_scale_ratio(
                        depth0[0],
                        alpha0[0],
                        out["pointmaps"][b_idx, 0, ..., 2],
                        out["conf"][b_idx, 0],
                    )
                )
            stats["r_w"].append(float(r_ws[0]))

            if w_idx == 0:
                for b_idx in range(b):
                    clouds.append(
                        GlobalCloud(
                            means=out["means"][b_idx],
                            covariances=out["covariances"][b_idx],
                            harmonics=out["harmonics"][b_idx],
                            opacities=out["opacities"][b_idx],
                            scales=out["scales"][b_idx],
                            rotations=out["rotations"][b_idx],
                            token_feature=out["tokens"][b_idx].detach(),
                        )
                    )
                    transforms.append(Sim3.from_scale(r_ws[b_idx]))
                stats["matched"].append(0.0)
                stats["spawned"].append(float(len(clouds[0])))
                stats["vetoed"].append(0.0)
                stats["sim3_scale"].append(1.0)
                stats["fuse_gate_mean"].append(0.0)
                stats["means_gate_mean"].append(0.0)
            else:
                # Overlap frames shared with the previous window (global indices).
                ov_idx = sorted(set(range(start, end)) & set(range(prev_start, prev_start + ws)))
                for b_idx in range(b):
                    self._stream_step(
                        w_idx,
                        b_idx,
                        out,
                        prev_out,
                        start,
                        prev_start,
                        ov_idx,
                        clouds[b_idx],
                        transforms,
                        context,
                        (h, w),
                        r_ws[b_idx],
                        id_renders[b_idx],
                        global_step,
                        n_windows,
                        stats,
                    )

            stats["gs_count"].append(float(len(clouds[0])))
            if scfg.per_window_loss_weight > 0:
                self.window_clouds.append(self._pack_clouds(clouds))
            prev_out, prev_start = out, start

        self.last_stream_stats = stats

        if visualization_dump is not None:
            visualization_dump["depth"] = vis_depth_full.unsqueeze(-1).unsqueeze(-1)
            visualization_dump["scales"] = None
            visualization_dump["rotations"] = None
            visualization_dump["means"] = None
            visualization_dump["opacities"] = None

        return self._pack_clouds(clouds)

    # ------------------------------------------------------------------ #
    # One streaming step for one batch element
    # ------------------------------------------------------------------ #

    def _stream_step(
        self,
        w_idx: int,
        b_idx: int,
        out: dict,
        prev_out: dict,
        start: int,
        prev_start: int,
        ov_idx: list[int],
        cloud: GlobalCloud,
        transforms: list[Sim3],
        context: dict,
        image_shape: tuple[int, int],
        r_w: Tensor,
        local_id_render: tuple[Tensor, Tensor],
        global_step: int,
        n_windows: int,
        stats: dict,
    ) -> None:
        scfg = self.cfg.streaming
        device = out["means"].device

        # --- Sim(3): current PM space -> global -------------------------------
        cur_local = [i - start for i in ov_idx]
        prev_local = [i - prev_start for i in ov_idx]
        if scfg.alignment_source == "gt":
            # Rotation/translation from the GT pose of the window's first view
            # (global space ~= GT-normalized space, the same assumption
            # camera_source=gt already makes); only the window's scale is
            # unknown. Primary estimate: render the GLOBAL cloud from that same
            # physical viewpoint and take the median of pixel-aligned depth
            # ratios against the local cloud's identity render — one direct,
            # drift-correcting measurement in GS space (no pointmap chain).
            E = context["extrinsics"][b_idx, start]
            alpha_l0, depth_l0 = local_id_render
            alpha_g, depth_g = self._render_gating(
                E.unsqueeze(0),
                context["intrinsics"][b_idx, start : start + 1],
                context["near"][b_idx, start : start + 1],
                context["far"][b_idx, start : start + 1],
                image_shape,
                means=cloud.means.detach(),
                covariances=cloud.covariances.detach(),
                opacities=cloud.opacities.detach(),
            )
            both = (alpha_g[0] > 0.5) & (alpha_l0 > 0.5)
            if both.sum() >= 256:
                a_s = (
                    (depth_g[0][both] / alpha_g[0][both].clamp_min(1e-6))
                    / (depth_l0[both] / alpha_l0[both].clamp_min(1e-6))
                ).median()
            else:
                # Fallback: 1-D scale from pixel-aligned overlap pointmaps.
                conf_prod = (
                    prev_out["conf"][b_idx, prev_local] * out["conf"][b_idx, cur_local]
                ).reshape(-1)
                m = min(scfg.umeyama_top_m, conf_prod.shape[0])
                _, sel = torch.topk(conf_prod, m)
                pm_prev_sel = prev_out["pointmaps"][b_idx, prev_local].reshape(-1, 3)[sel]
                pm_cur_sel = out["pointmaps"][b_idx, cur_local].reshape(-1, 3)[sel]
                lam = estimate_scale_to_global(
                    transforms[b_idx].apply_points(pm_prev_sel),
                    pm_cur_sel,
                    E[:3, 3],
                )
                a_s = lam / r_w.clamp_min(1e-12)
            T_cur = Sim3(s=a_s * r_w, R=E[:3, :3].clone(), t=E[:3, 3].clone())
            sim_scale_stat = float(a_s)
        else:
            sim = align_from_overlap(
                prev_out["pointmaps"][b_idx, prev_local],
                prev_out["conf"][b_idx, prev_local],
                out["pointmaps"][b_idx, cur_local],
                out["conf"][b_idx, cur_local],
                top_m=scfg.umeyama_top_m,
            )
            bad = (
                not torch.isfinite(sim.s)
                or not torch.isfinite(sim.R).all()
                or not torch.isfinite(sim.t).all()
                or sim.s < 1e-3
                or sim.s > 1e3
            )
            if bad and out["cameras_c2w"] is not None:
                sim = align_from_cameras(
                    prev_out["cameras_c2w"][b_idx, prev_local],
                    out["cameras_c2w"][b_idx, cur_local],
                    prev_out["pointmaps"][b_idx, prev_local, ..., 2].median(),
                    out["pointmaps"][b_idx, cur_local, ..., 2].median(),
                )
            T_cur = transforms[b_idx].compose(sim)
            sim_scale_stat = float(sim.s)
        transforms[b_idx] = T_cur
        if b_idx == 0:
            stats["sim3_scale"].append(sim_scale_stat)

        # GS space of this window -> global: divide by r_w first.
        A = Sim3(s=T_cur.s / r_w.clamp_min(1e-12), R=T_cur.R, t=T_cur.t)
        q_R = mat_to_quat_xyzw(A.R)

        means_l = A.apply_points(out["means"][b_idx])
        scales_l = A.s * out["scales"][b_idx]
        rot_l = quat_multiply(
            q_R.unsqueeze(0).expand_as(out["rotations"][b_idx]),
            out["rotations"][b_idx],
        )
        cov_l = (A.s**2) * (A.R @ out["covariances"][b_idx] @ A.R.transpose(-1, -2))
        tokens_l = out["tokens"][b_idx]

        # --- Gating renders of the current global cloud -----------------------
        view_slice = slice(start, start + out["pointmaps"].shape[1])
        if scfg.camera_source == "vggt" and out["cameras_c2w"] is not None:
            cam_pm = out["cameras_c2w"][b_idx]  # window PM frame
            R_g, t_g, s_g = T_cur.R, T_cur.t, T_cur.s
            cams = cam_pm.clone()
            cams[:, :3, :3] = R_g @ cam_pm[:, :3, :3]
            cams[:, :3, 3] = s_g * (cam_pm[:, :3, 3] @ R_g.transpose(-1, -2)) + t_g
        else:
            cams = context["extrinsics"][b_idx, view_slice]
        intr = context["intrinsics"][b_idx, view_slice]
        near = context["near"][b_idx, view_slice]
        far = context["far"][b_idx, view_slice]

        alpha_maps, depth_maps = self._render_gating(
            cams,
            intr,
            near,
            far,
            image_shape,
            means=cloud.means.detach(),
            covariances=cloud.covariances.detach(),
            opacities=cloud.opacities.detach(),
        )

        # --- Match (refine channel) -------------------------------------------
        uv_g, _, valid_g = project_points(cloud.means.detach(), cams, intr)
        vis_g = visibility_mask(
            alpha_maps, uv_g, valid_g, scfg.refine_alpha_threshold
        )
        radius = (
            scfg.match_radius_k * nn_spacing(means_l.detach())
        ).clamp(scfg.match_radius_min, scfg.match_radius_max)
        match = match_local_to_global(
            means_l.detach(), cloud.means.detach(), vis_g, radius
        )
        if b_idx == 0:
            stats["matched"].append(float(match.matched_local.numel()))

        # --- Fuse matched pairs ------------------------------------------------
        if match.matched_local.numel() > 0:
            ml, mg = match.matched_local, match.matched_global
            t_old = cloud.token_feature[mg]
            t_obs = tokens_l[ml]
            g = self.fuse_net.compute_fuse_gate(t_old, t_obs, scfg.fuse_mode)
            t_fused = (1.0 - g) * t_old + g * t_obs
            if b_idx == 0:
                stats["fuse_gate_mean"].append(float(g.mean()))

            re_dec = self._redecode_tokens(t_fused, global_step, n_windows)
            cov_f = (A.s**2) * (
                A.R @ re_dec.covariances @ A.R.transpose(-1, -2)
            )
            rot_f = quat_multiply(
                q_R.unsqueeze(0).expand_as(re_dec.rotations), re_dec.rotations
            )
            alpha_m = self.fuse_net.compute_means_gate(t_old, t_obs, scfg.fuse_mode)
            if b_idx == 0:
                stats["means_gate_mean"].append(float(alpha_m.mean()))
            old_means = cloud.means[mg].detach()
            new_means = old_means + alpha_m * (means_l[ml].detach() - old_means)

            cloud.update_matched(
                mg,
                means=new_means,
                covariances=cov_f,
                harmonics=re_dec.harmonics,
                opacities=re_dec.opacities,
                scales=A.s * re_dec.scales,
                rotations=rot_f,
            )
            cloud.set_token_feature(mg, t_fused)
        elif b_idx == 0:
            stats["fuse_gate_mean"].append(0.0)
            stats["means_gate_mean"].append(0.0)

        # --- Spawn unmatched (with duplicate veto) -----------------------------
        um = match.unmatched_local
        if um.numel() > 0:
            veto = spawn_veto_mask(
                means_l[um].detach(),
                alpha_maps,
                depth_maps,
                cams,
                intr,
                scfg.spawn_alpha_threshold,
                scfg.spawn_depth_rel_threshold,
            )
            keep = um[~veto]
            if keep.numel() > 0:
                cloud.concat(
                    w_idx,
                    means=means_l[keep],
                    covariances=cov_l[keep],
                    harmonics=out["harmonics"][b_idx, keep],
                    opacities=out["opacities"][b_idx, keep],
                    scales=scales_l[keep],
                    rotations=rot_l[keep],
                    token_feature=tokens_l[keep],
                )
            if b_idx == 0:
                stats["vetoed"].append(float(veto.sum()))
                stats["spawned"].append(float(keep.numel()))
        elif b_idx == 0:
            stats["vetoed"].append(0.0)
            stats["spawned"].append(0.0)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _render_gating(
        self,
        extrinsics: Tensor,  # (v, 4, 4) c2w
        intrinsics: Tensor,  # (v, 3, 3) normalized
        near: Tensor,  # (v,)
        far: Tensor,  # (v,)
        image_shape: tuple[int, int],
        means: Tensor,
        covariances: Tensor,
        opacities: Tensor,
    ) -> tuple[Tensor, Tensor]:
        from ..decoder.cuda_splatting import render_alpha_depth

        n_views = extrinsics.shape[0]
        with torch.no_grad():
            return render_alpha_depth(
                extrinsics,
                intrinsics,
                near,
                far,
                image_shape,
                means.unsqueeze(0).expand(n_views, -1, -1),
                covariances.unsqueeze(0).expand(n_views, -1, -1, -1),
                opacities.unsqueeze(0).expand(n_views, -1),
            )

    def _pack_clouds(self, clouds: list[GlobalCloud]) -> Gaussians:
        """Pad per-element clouds to a common size (zero-opacity) and stack."""
        n_max = max(len(c) for c in clouds)
        means, covs, shs, opas, scales, rots = [], [], [], [], [], []
        for c in clouds:
            pad = n_max - len(c)
            if pad > 0:
                means.append(
                    torch.cat([c.means, c.means.new_zeros(pad, 3)])
                )
                covs.append(
                    torch.cat(
                        [
                            c.covariances,
                            torch.eye(3, device=c.means.device)
                            .expand(pad, 3, 3)
                            .clone()
                            * 1e-8,
                        ]
                    )
                )
                shs.append(
                    torch.cat(
                        [c.harmonics, c.harmonics.new_zeros(pad, *c.harmonics.shape[1:])]
                    )
                )
                opas.append(torch.cat([c.opacities, c.opacities.new_zeros(pad)]))
                scales.append(torch.cat([c.scales, c.scales.new_full((pad, 3), 1e-8)]))
                rot_pad = c.rotations.new_zeros(pad, 4)
                rot_pad[:, 3] = 1.0
                rots.append(torch.cat([c.rotations, rot_pad]))
            else:
                means.append(c.means)
                covs.append(c.covariances)
                shs.append(c.harmonics)
                opas.append(c.opacities)
                scales.append(c.scales)
                rots.append(c.rotations)
        return Gaussians(
            torch.stack(means),
            torch.stack(covs),
            torch.stack(shs),
            torch.stack(opas),
            None,
            scales=torch.stack(scales),
            rotations=torch.stack(rots),
        )
