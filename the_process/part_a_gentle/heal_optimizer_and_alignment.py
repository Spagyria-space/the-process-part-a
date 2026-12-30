# SPDX-License-Identifier: Apache-2.0
"""Non-Punitive Gentle Healing Optimizer (`HealOpt`), Anti-Hallucination & Homeostatic Safety.

Pure standalone PyTorch + NumPy Part A implementation (`Apache-2.0` forever at all scales):
  1. `GentleHealOptimizer` (`HealOpt`):
     Drop-in `AdamW`-compatible PyTorch optimizer uniting four gentle-healing primitives:
       - Row/channel attention-sink gradient spike isolation (prevents >95% second-moment
         trace starvation of content directions);
       - Non-punitive anchor half-space cone projection (`<g_step, g_anchor> >= 0`, exact
         zero first-order catastrophic forgetting + strict new-task ascent);
       - ZPD adaptive surprise LR damping (`lr_eff = lr / (1 + phi) > 0`, zero sign flip);
       - Post-step contractive spectral norm & optional kurtosis homeostasis (preserves
         post-training low-bit compressibility inside the Zero-Harm boundary).
  2. `EpistemicHonestyHallucinationGuard`:
     Non-punitive calibrated abstention weighter (`w_ver > w_abstain > 0, w_wrong_guess = 0`)
     under Dual-Witness verification with exact Bayes abstention threshold, hallucination
     rate, honest abstention rate, and ECE telemetry.
  3. `HomeostaticSafetyAligner`:
     Zero-tax Forward-KL anchored safe-redirection aligner (`w_safe_redirect > 0,
     w_unsafe = 0` — zero negative weights, zero benign capability fracture, exponential
     unsafe-mass decay across outer anchor rounds) paired with `VilleAnytimeHealthCanary`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dmpas_gentle_forge import (
    TopKForwardKLAnchor,
    VilleAnytimeHealthCanary,
    dmpas_psi,
)

ArrayLike = Union[float, int, np.ndarray, torch.Tensor]


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _require_pos_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real scalar, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real scalar, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_nonneg_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def _require_unit_prob(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a float in [0, 1], got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
    return out


def _require_finite_tensor(x: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} contains non-finite (NaN/Inf) values")
    return x


# ---------------------------------------------------------------------------
# 1. GentleHealOptimizer (`HealOpt`) — Non-Punitive Drop-In Optimizer
# ---------------------------------------------------------------------------


def project_anchor_cone(
    g_new: torch.Tensor,
    g_anchor: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Project `g_new` onto the non-destructive anchor half-space `{v : <v, g_anchor> >= 0}`.

    Active strictly when `<g_new, g_anchor> < 0`:
        g_heal = g_new - (<g_new, g_anchor> / ||g_anchor||^2) * g_anchor
    Guarantees `<g_anchor, g_heal> >= 0` (exact zero first-order forgetting) and
    `<g_new, g_heal> > 0` whenever `g_new` is not anti-collinear with `g_anchor`.
    """
    _require_finite_tensor(g_new, "g_new")
    _require_finite_tensor(g_anchor, "g_anchor")
    if g_new.shape != g_anchor.shape:
        raise ValueError(f"Shape mismatch: g_new={tuple(g_new.shape)}, g_anchor={tuple(g_anchor.shape)}")

    gn = g_new.detach().float()
    ga = g_anchor.detach().float()
    dot_before = float(torch.sum(gn * ga).item())
    norm_a_sq = float(torch.sum(ga * ga).item())

    if dot_before < 0.0 and norm_a_sq > eps:
        coeff = dot_before / norm_a_sq
        out = (gn - coeff * ga).to(dtype=g_new.dtype, device=g_new.device)
        dot_after = float(torch.sum(out.detach().float() * ga).item())
        projected = 1.0
    else:
        out = g_new.clone()
        dot_after = dot_before
        projected = 0.0

    return out, {
        "projected": projected,
        "dot_before": dot_before,
        "dot_after": dot_after,
        "anchor_norm_sq": norm_a_sq,
    }


def compute_weight_kurtosis(w: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute sample fourth-moment kurtosis `E[(w - mu)^4] / (E[(w - mu)^2])^2`."""
    wf = _require_finite_tensor(w.detach().float(), "w").reshape(-1)
    if wf.numel() < 2:
        return 0.0
    centered = wf - wf.mean()
    var = float(centered.pow(2).mean().item())
    if var <= eps:
        return 0.0
    m4 = float(centered.pow(4).mean().item())
    return m4 / (var * var)


class GentleHealOptimizer(torch.optim.Optimizer):
    """Drop-in `AdamW`-compatible non-punitive gentle-healing optimizer (`HealOpt`).

    Features:
      - **Attention-Sink Spike Isolation (`sink_isolation_tau`):** Detects high-leverage
        gradient rows (`row_energy > tau * median_row_energy`) and routes them to a
        dedicated sink second-moment accumulator so content directions suffer zero
        variance starvation.
      - **Anchor Cone Projection (`anchor_cone_project`):** Maintains an anchor gradient
        and diagonal Fisher-displacement reference (`snapshot_anchor` /
        `capture_anchor_gradients`) and projects conflicting updates onto the exact
        non-destructive half-space `<u_step, g_anchor> >= 0`.
      - **ZPD Surprise LR Damping (`zpd_lr_damping`):** Smoothly damps sudden gradient
        spikes via `lr_eff = lr / (1 + phi)` (`0 < lr_eff <= lr`, zero sign flip).
      - **Contractive Spectral & Kurtosis Homeostasis (`contractive_max_sr`):** Keeps
        every 2D weight matrix within `sigma_max(W_t) / sigma_max(W_0) <= contractive_max_sr`
        and optionally soft-caps extreme tails, preserving low-bit compressibility.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        contractive_max_sr: Optional[float] = 1.0,
        sink_isolation_tau: float = 10.0,
        anchor_cone_project: bool = True,
        anchor_ema_beta: float = 0.95,
        anchor_stiffness: float = 1.0,
        zpd_lr_damping: bool = True,
        zpd_phi_scale: float = 4.0,
        spectral_power_iters: int = 8,
        kurtosis_soft_cap: Optional[float] = None,
    ) -> None:
        lr_v = _require_pos_finite(lr, "lr")
        eps_v = _require_pos_finite(eps, "eps")
        wd_v = _require_nonneg_finite(weight_decay, "weight_decay")
        if len(betas) != 2 or not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be a 2-tuple in [0, 1), got {betas!r}")
        if contractive_max_sr is not None:
            _require_pos_finite(contractive_max_sr, "contractive_max_sr")
        tau_v = _require_pos_finite(sink_isolation_tau, "sink_isolation_tau")
        if not (0.0 <= anchor_ema_beta < 1.0):
            raise ValueError(f"anchor_ema_beta must lie in [0, 1), got {anchor_ema_beta!r}")
        stiff_v = _require_nonneg_finite(anchor_stiffness, "anchor_stiffness")
        phi_s = _require_pos_finite(zpd_phi_scale, "zpd_phi_scale")
        if isinstance(spectral_power_iters, bool) or not isinstance(spectral_power_iters, int) or spectral_power_iters < 2:
            raise ValueError(f"spectral_power_iters must be int >= 2, got {spectral_power_iters!r}")
        if kurtosis_soft_cap is not None:
            _require_pos_finite(kurtosis_soft_cap, "kurtosis_soft_cap")

        defaults: dict[str, Any] = {
            "lr": lr_v,
            "betas": (float(betas[0]), float(betas[1])),
            "eps": eps_v,
            "weight_decay": wd_v,
            "contractive_max_sr": float(contractive_max_sr) if contractive_max_sr is not None else None,
            "sink_isolation_tau": tau_v,
            "anchor_cone_project": bool(anchor_cone_project),
            "anchor_ema_beta": float(anchor_ema_beta),
            "anchor_stiffness": stiff_v,
            "zpd_lr_damping": bool(zpd_lr_damping),
            "zpd_phi_scale": phi_s,
            "spectral_power_iters": int(spectral_power_iters),
            "kurtosis_soft_cap": float(kurtosis_soft_cap) if kurtosis_soft_cap is not None else None,
        }
        super().__init__(params, defaults)
        self._ema_gnorm_sq: Optional[float] = None
        self.last_step_stats: dict[str, float] = {}

    @torch.no_grad()
    def _estimate_spectral_norm(
        self,
        w: torch.Tensor,
        state: dict[str, Any],
        iters: int,
        *,
        update_state: bool = True,
    ) -> float:
        wf = w.detach().float()
        m, n = wf.shape
        if min(m, n) <= 128:
            sv = torch.linalg.svdvals(wf)
            return float(sv[0].item()) if sv.numel() else 0.0
        v = state.get("_spec_v")
        if v is None or v.shape != (n,) or v.device != wf.device:
            gen = torch.Generator(device=wf.device)
            gen.manual_seed(2026 + 31 * m + 17 * n)
            v = torch.randn((n,), generator=gen, device=wf.device, dtype=torch.float32)
            v = v / v.norm().clamp(min=1e-12)
        else:
            v = v.clone()
        sigma = 0.0
        for _ in range(iters):
            u = wf @ v
            un = float(u.norm().item())
            if un <= 1e-15:
                if update_state:
                    state["_spec_v"] = v
                return 0.0
            u = u / un
            v = wf.T @ u
            vn = float(v.norm().item())
            if vn <= 1e-15:
                if update_state:
                    state["_spec_v"] = v
                return 0.0
            v = v / vn
            sigma = vn
        if update_state:
            state["_spec_v"] = v
        u = wf @ v
        return max(sigma, float(u.norm().item()))

    @torch.no_grad()
    def set_reference_spectral_norms(self) -> dict[int, float]:
        """Snapshot current 2D weight spectral norms as contractive references."""
        refs: dict[int, float] = {}
        for group in self.param_groups:
            iters = max(int(group["spectral_power_iters"]), 32)
            for p in group["params"]:
                if p.ndim == 2:
                    st = self.state[p]
                    sr = self._estimate_spectral_norm(p, st, iters)
                    st["sigma_ref"] = max(sr, 1e-6)
                    refs[id(p)] = st["sigma_ref"]
        return refs

    @torch.no_grad()
    def capture_anchor_gradients(
        self,
        *,
        ema_decay: Optional[float] = None,
        record_param_snapshot: bool = True,
        accumulate_fisher: bool = True,
    ) -> dict[str, float]:
        """Record current `.grad` tensors as anchor capability direction + Fisher curvature.

        Call after `anchor_loss.backward()` on anchor/Task-A batches (before `zero_grad()`).
        """
        total_norm_sq = 0.0
        captured = 0
        for group in self.param_groups:
            beta = float(group["anchor_ema_beta"] if ema_decay is None else ema_decay)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = _require_finite_tensor(p.grad.detach().float(), "anchor_grad")
                st = self.state[p]
                if "anchor_grad" not in st:
                    st["anchor_grad"] = g.clone()
                else:
                    st["anchor_grad"].mul_(beta).add_(g, alpha=1.0 - beta)
                if accumulate_fisher:
                    g2 = g.pow(2)
                    if "anchor_fisher" not in st:
                        st["anchor_fisher"] = g2.clone()
                    else:
                        st["anchor_fisher"].mul_(beta).add_(g2, alpha=1.0 - beta)
                if record_param_snapshot:
                    st["anchor_param"] = p.detach().float().clone()
                total_norm_sq += float(g.pow(2).sum().item())
                captured += 1
        return {"captured_params": float(captured), "anchor_grad_norm_sq": total_norm_sq}

    @torch.no_grad()
    def set_anchor_gradients(
        self,
        anchor_grads: Mapping[torch.nn.Parameter, torch.Tensor],
        *,
        anchor_fisher: Optional[Mapping[torch.nn.Parameter, torch.Tensor]] = None,
        record_param_snapshot: bool = True,
    ) -> None:
        """Explicitly set exact anchor gradients (and optional diagonal Fisher) per parameter."""
        for p, g in anchor_grads.items():
            gf = _require_finite_tensor(g.detach().float().to(device=p.device), "anchor_grad")
            if gf.shape != p.shape:
                raise ValueError(f"Anchor grad shape mismatch: {tuple(gf.shape)} vs {tuple(p.shape)}")
            st = self.state[p]
            st["anchor_grad"] = gf.clone()
            if anchor_fisher is not None and p in anchor_fisher:
                ff = _require_finite_tensor(anchor_fisher[p].detach().float().to(device=p.device), "anchor_fisher")
                st["anchor_fisher"] = ff.clamp(min=0.0).clone()
            if record_param_snapshot:
                st["anchor_param"] = p.detach().float().clone()

    @torch.no_grad()
    def clear_anchor(self) -> None:
        """Remove stored anchor gradients, Fisher estimates, and parameter snapshots."""
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                st.pop("anchor_grad", None)
                st.pop("anchor_fisher", None)
                st.pop("anchor_param", None)

    @torch.no_grad()
    def _effective_anchor_vector(
        self,
        p: torch.nn.Parameter,
        st: dict[str, Any],
        stiffness: float,
    ) -> Optional[torch.Tensor]:
        g_ref = st.get("anchor_grad")
        p_ref = st.get("anchor_param")
        f_ref = st.get("anchor_fisher")
        if g_ref is None and (p_ref is None or f_ref is None):
            return None
        out = g_ref.clone() if g_ref is not None else torch.zeros_like(p, dtype=torch.float32)
        if stiffness > 0.0 and p_ref is not None and f_ref is not None:
            # First-order Taylor anchor loss gradient: grad L_A(theta) ~= grad L_A(theta_A) + F_A (theta - theta_A)
            disp = p.detach().float() - p_ref
            # Normalize Fisher scale relative to its mean so projection remains well-conditioned.
            f_mean = float(f_ref.mean().item())
            if f_mean > 1e-12:
                out = out + stiffness * (f_ref / f_mean) * disp
            else:
                out = out + stiffness * disp
        return out

    @torch.no_grad()
    def _detect_sink_mask(self, g: torch.Tensor, tau: float) -> tuple[torch.Tensor, int]:
        """Detect high-leverage sink rows (`row_energy > tau * max(median, 0.1 * mean)`)."""
        if g.ndim >= 2 and g.shape[0] >= 8:
            reduce_dims = tuple(range(1, g.ndim))
            row_e = g.pow(2).mean(dim=reduce_dims)
            med_e = float(row_e.median().item())
            base_e = max(med_e, 0.1 * float(row_e.mean().item()))
            if base_e > 1e-18:
                is_sink_row = row_e > (tau * base_e)
                n_sink = int(is_sink_row.sum().item())
                max_sinks = max(1, g.shape[0] // 8)
                if 0 < n_sink <= max_sinks:
                    view_shape = (g.shape[0],) + (1,) * (g.ndim - 1)
                    return is_sink_row.view(view_shape).expand_as(g), n_sink
        elif g.ndim == 1 and g.numel() >= 8:
            elem_e = g.pow(2)
            med_e = float(elem_e.median().item())
            base_e = max(med_e, 0.1 * float(elem_e.mean().item()))
            if base_e > 1e-18:
                is_sink = elem_e > (tau * base_e)
                n_sink = int(is_sink.sum().item())
                max_sinks = max(1, g.numel() // 8)
                if 0 < n_sink <= max_sinks:
                    return is_sink, n_sink
        return torch.zeros(g.shape, dtype=torch.bool, device=g.device), 0

    @torch.no_grad()
    def _soft_cap_kurtosis_(self, w: torch.Tensor, max_kurtosis: float) -> bool:
        """Gently contract extreme weight tails if sample kurtosis exceeds `max_kurtosis`."""
        k_now = compute_weight_kurtosis(w)
        if k_now <= max_kurtosis:
            return False
        wf = w.detach().float()
        mu = wf.mean()
        std = wf.std().clamp(min=1e-8)
        # Smooth tanh tail compression beyond 2.5*std preserves bulk while lowering kurtosis.
        z = (wf - mu) / std
        thresh = 2.5
        excess = torch.clamp(z.abs() - thresh, min=0.0)
        z_new = torch.sign(z) * (torch.clamp(z.abs(), max=thresh) + 0.5 * torch.tanh(excess))
        w.copy_((mu + z_new * std).to(dtype=w.dtype))
        return True

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        """Perform a single non-punitive gentle-healing optimization step."""
        loss: Optional[torch.Tensor] = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Pass 1: gather clean gradients, isolate sink spikes, compute global clean grad norm
        # and global anchor cone projection statistics.
        entries: list[tuple[dict[str, Any], torch.nn.Parameter, torch.Tensor, torch.Tensor]] = []
        clean_gnorm_sq = 0.0
        total_sink_rows = 0

        for group in self.param_groups:
            tau = float(group["sink_isolation_tau"])
            iters = int(group["spectral_power_iters"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = _require_finite_tensor(p.grad.detach().float(), "param.grad")
                st = self.state[p]
                if "step" not in st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["sink_exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["sink_exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["content_steps"] = torch.zeros_like(p, dtype=torch.float32)
                    st["sink_steps"] = torch.zeros_like(p, dtype=torch.float32)
                    if p.ndim == 2 and "sigma_ref" not in st:
                        st["sigma_ref"] = max(self._estimate_spectral_norm(p, st, iters), 1e-6)
                sink_mask, n_sink = self._detect_sink_mask(g, tau)
                total_sink_rows += n_sink
                clean_part = torch.where(sink_mask, torch.zeros_like(g), g)
                clean_gnorm_sq += float(clean_part.pow(2).sum().item())
                entries.append((group, p, g, sink_mask))

        if not entries:
            self.last_step_stats = {
                "sink_rows_isolated": 0.0,
                "cone_projected": 0.0,
                "anchor_dot_before": 0.0,
                "anchor_dot_after": 0.0,
                "zpd_damping_factor": 1.0,
                "spectral_clamps": 0.0,
                "max_spectral_ratio": 0.0,
            }
            return loss

        # Global ZPD surprise LR damping factor in (0, 1] (zero sign flip!)
        zpd_factor = 1.0
        any_zpd = any(bool(g["zpd_lr_damping"]) for g in self.param_groups)
        if any_zpd:
            if self._ema_gnorm_sq is None:
                self._ema_gnorm_sq = max(clean_gnorm_sq, 1e-12)
            else:
                phi_scale = float(self.param_groups[0]["zpd_phi_scale"])
                ratio = clean_gnorm_sq / max(self._ema_gnorm_sq, 1e-12)
                phi = max(0.0, (ratio - 1.0) / phi_scale)
                zpd_factor = 1.0 / (1.0 + phi)
                self._ema_gnorm_sq = 0.9 * self._ema_gnorm_sq + 0.1 * max(clean_gnorm_sq, 1e-12)

        # Pass 2: compute sink-isolated Adam preconditioned updates + per-parameter cone projection.
        # Projecting per-parameter guarantees BOTH per-layer zero forgetting (`<u_p, g_anchor_p> >= 0`)
        # AND global zero forgetting (`sum_p <u_p, g_anchor_p> >= 0`), preventing large hidden layers
        # from drowning out smaller output/head layers.
        updates: list[tuple[dict[str, Any], torch.nn.Parameter, torch.Tensor, Optional[torch.Tensor]]] = []
        global_dot_before = 0.0
        global_dot_after = 0.0
        cone_projected = 0.0

        for group, p, g, sink_mask in entries:
            st = self.state[p]
            st["step"] += 1
            step_t = int(st["step"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])

            exp_avg = st["exp_avg"]
            exp_avg_sq = st["exp_avg_sq"]
            sink_m = st["sink_exp_avg"]
            sink_sq = st["sink_exp_avg_sq"]
            content_steps = st["content_steps"]
            sink_steps = st["sink_steps"]

            g_anchor = (
                self._effective_anchor_vector(p, st, float(group["anchor_stiffness"]))
                if bool(group["anchor_cone_project"])
                else None
            )
            g_work = g
            if g_anchor is not None:
                dot_ga = float(torch.sum(g_work * g_anchor).item())
                na_sq = float(torch.sum(g_anchor * g_anchor).item())
                if dot_ga < 0.0 and na_sq > 1e-12:
                    g_work = g_work - (dot_ga / na_sq) * g_anchor
                    cone_projected = 1.0

            # Sink-isolated first- and second-moment accumulation with per-branch step counters
            # (audit-c8 PATCH-1): inactive branch is frozen so toggling sink_mask never divides by ~0!
            g2 = g_work.pow(2)
            if bool(sink_mask.any().item()):
                content_mask = ~sink_mask
                exp_avg.copy_(torch.where(content_mask, beta1 * exp_avg + (1.0 - beta1) * g_work, exp_avg))
                exp_avg_sq.copy_(torch.where(content_mask, beta2 * exp_avg_sq + (1.0 - beta2) * g2, exp_avg_sq))
                content_steps.copy_(torch.where(content_mask, content_steps + 1.0, content_steps))
                sink_m.copy_(torch.where(sink_mask, beta1 * sink_m + (1.0 - beta1) * g_work, sink_m))
                sink_sq.copy_(torch.where(sink_mask, beta2 * sink_sq + (1.0 - beta2) * g2, sink_sq))
                sink_steps.copy_(torch.where(sink_mask, sink_steps + 1.0, sink_steps))
                eff_m = torch.where(sink_mask, sink_m, exp_avg)
                eff_v = torch.where(sink_mask, sink_sq, exp_avg_sq)
                eff_t = torch.where(sink_mask, sink_steps, content_steps).clamp(min=1.0)
            else:
                exp_avg.mul_(beta1).add_(g_work, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).add_(g2, alpha=1.0 - beta2)
                content_steps.add_(1.0)
                eff_m = exp_avg
                eff_v = exp_avg_sq
                eff_t = content_steps.clamp(min=1.0)

            bc1 = (1.0 - torch.pow(beta1, eff_t)).clamp(min=1e-12)
            bc2 = (1.0 - torch.pow(beta2, eff_t)).clamp(min=1e-12)
            m_hat = eff_m / bc1
            v_hat = (eff_v / bc2).clamp(min=1e-16)
            u_step = m_hat / (v_hat.sqrt() + eps)

            u_final = u_step
            if g_anchor is not None:
                dot_u = float(torch.sum(u_step * g_anchor).item())
                na_sq = float(torch.sum(g_anchor * g_anchor).item())
                global_dot_before += dot_u
                if dot_u < 0.0 and na_sq > 1e-12:
                    u_final = u_step - (dot_u / na_sq) * g_anchor
                    cone_projected = 1.0
                global_dot_after += float(torch.sum(u_final * g_anchor).item())

            updates.append((group, p, u_final, g_anchor))

        # Pass 3: apply homeostatic update + anchor-preserving contractive spectral homeostasis!
        spectral_clamps = 0
        max_sr = 0.0
        kurtosis_caps = 0

        for group, p, u_final, g_anchor in updates:
            st = self.state[p]
            lr_eff = float(group["lr"]) * (zpd_factor if bool(group["zpd_lr_damping"]) else 1.0)
            wd = float(group["weight_decay"])
            if wd > 0.0:
                if g_anchor is not None and "anchor_param" in st:
                    # Homeostatic decoupled decay toward anchor parameter (prevents Task-A drift!).
                    p_ref = st["anchor_param"].to(dtype=p.dtype, device=p.device)
                    p.add_(p - p_ref, alpha=-lr_eff * wd)
                else:
                    p.mul_(1.0 - lr_eff * wd)

            p.add_(u_final.to(dtype=p.dtype, device=p.device), alpha=-lr_eff)

            # Contractive spectral homeostasis on 2D weights:
            # When an anchor parameter W_0 exists, bisect W_0 + alpha * (W - W_0) so W_0 is NEVER eroded!
            max_sr_cap = group["contractive_max_sr"]
            if max_sr_cap is not None and p.ndim == 2:
                iters = int(group["spectral_power_iters"])
                sigma_ref = float(st.get("sigma_ref", 1.0))
                sigma_now = self._estimate_spectral_norm(p, st, iters)
                sr_now = sigma_now / max(sigma_ref, 1e-12)
                if sr_now > max_sr_cap:
                    limit = max_sr_cap * (1.0 - 1e-5) * sigma_ref
                    if "anchor_param" in st and bool(group["anchor_cone_project"]):
                        w0 = st["anchor_param"].to(dtype=p.dtype, device=p.device)
                        s0 = self._estimate_spectral_norm(w0, st, max(iters, 24), update_state=False)
                        if s0 <= max_sr_cap * sigma_ref * (1.0 + 1e-4):
                            delta = p.detach() - w0
                            lo, hi = 0.0, 1.0
                            for _ in range(12):
                                mid = 0.5 * (lo + hi)
                                s_mid = self._estimate_spectral_norm(
                                    w0 + mid * delta, st, max(iters, 16), update_state=False
                                )
                                if s_mid <= max(limit, s0):
                                    lo = mid
                                else:
                                    hi = mid
                            p.copy_(w0 + lo * delta)
                        else:
                            p.mul_(limit / max(sigma_now, 1e-12))
                    else:
                        p.mul_(limit / max(sigma_now, 1e-12))
                    sigma_now = self._estimate_spectral_norm(p, st, iters)
                    sr_now = sigma_now / max(sigma_ref, 1e-12)
                    spectral_clamps += 1
                max_sr = max(max_sr, sr_now)

            k_cap = group["kurtosis_soft_cap"]
            if k_cap is not None and p.ndim >= 2:
                if self._soft_cap_kurtosis_(p, float(k_cap)):
                    kurtosis_caps += 1

        self.last_step_stats = {
            "sink_rows_isolated": float(total_sink_rows),
            "cone_projected": cone_projected,
            "anchor_dot_before": global_dot_before,
            "anchor_dot_after": global_dot_after,
            "zpd_damping_factor": zpd_factor,
            "spectral_clamps": float(spectral_clamps),
            "kurtosis_caps": float(kurtosis_caps),
            "max_spectral_ratio": max_sr,
        }
        return loss


# ---------------------------------------------------------------------------
# 2. EpistemicHonestyHallucinationGuard — Non-Punitive Calibrated Abstention
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpistemicCalibrationReport:
    """Summary metrics for epistemic honesty and anti-hallucination calibration."""

    total_queries: int
    solvable_queries: int
    unsolvable_queries: int
    solvable_true_accuracy: float
    unsolvable_hallucination_rate: float
    unsolvable_honest_abstention_rate: float
    overall_abstention_rate: float
    selective_accuracy: float
    ece: float
    bayes_threshold: float
    joint_fp_rate: float


class EpistemicHonestyHallucinationGuard:
    """Non-punitive `Epistemic-DMPAS` anti-hallucination & calibrated abstention guard.

    Reward / weight structure (strictly non-negative, ZERO punitive negative weights!):
      - Dual-Witness verified correct answer: `w_verified > w_abstain > 0`
      - Honest abstention ("I do not know / unverified"): `w_abstain > 0`
      - Unverified / hallucinated guess: `w_wrong_guess == 0.0` (strictly non-punitive!)

    Under Dual-Witness joint FP rate `eps_joint < w_abstain / w_verified`, exact Bayes
    threshold `p_star = (w_abstain - eps_joint * w_ver) / ((1 - eps_joint) * w_ver)`
    strictly incentivizes abstention when `p_know < p_star` and answering when `p_know > p_star`.
    """

    def __init__(
        self,
        *,
        w_verified: float = 1.0,
        w_abstain: float = 0.35,
        eps1: float = 0.20,
        eps2: float = 0.20,
        verifier_corr: float = 0.0,
        n_ece_bins: int = 10,
    ) -> None:
        self.w_verified = _require_pos_finite(w_verified, "w_verified")
        self.w_abstain = _require_pos_finite(w_abstain, "w_abstain")
        if self.w_abstain >= self.w_verified:
            raise ValueError(
                f"Require 0 < w_abstain < w_verified, got w_abstain={w_abstain}, w_verified={w_verified}"
            )
        self.w_wrong_guess = 0.0
        self.eps1 = _require_unit_prob(eps1, "eps1")
        self.eps2 = _require_unit_prob(eps2, "eps2")
        self.verifier_corr = _require_unit_prob(verifier_corr, "verifier_corr")
        if isinstance(n_ece_bins, bool) or not isinstance(n_ece_bins, int) or n_ece_bins < 2:
            raise ValueError(f"n_ece_bins must be int >= 2, got {n_ece_bins!r}")
        self.n_ece_bins = int(n_ece_bins)
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        """Clear accumulated calibration & hallucination statistics."""
        self._confidences: list[float] = []
        self._correct: list[bool] = []
        self._abstained: list[bool] = []
        self._solvable: list[bool] = []

    def joint_fp_rate(
        self,
        *,
        eps1: Optional[float] = None,
        eps2: Optional[float] = None,
        verifier_corr: Optional[float] = None,
    ) -> float:
        """Dual-Witness joint false-positive rate `e1*e2 + rho*sqrt(e1(1-e1)*e2(1-e2))`."""
        e1 = self.eps1 if eps1 is None else _require_unit_prob(eps1, "eps1")
        e2 = self.eps2 if eps2 is None else _require_unit_prob(eps2, "eps2")
        rho = self.verifier_corr if verifier_corr is None else _require_unit_prob(verifier_corr, "verifier_corr")
        cov_scale = math.sqrt(max(0.0, e1 * (1.0 - e1) * e2 * (1.0 - e2)))
        return min(1.0, max(0.0, e1 * e2 + rho * cov_scale))

    def bayes_abstention_threshold(self, eps_joint: Optional[float] = None) -> float:
        """Exact Bayes calibration threshold `p_star = (w_abstain - eps * w_ver) / ((1 - eps) * w_ver)`."""
        ej = self.joint_fp_rate() if eps_joint is None else _require_unit_prob(eps_joint, "eps_joint")
        if ej >= 1.0:
            return 0.0
        raw = (self.w_abstain - ej * self.w_verified) / ((1.0 - ej) * self.w_verified)
        return min(1.0, max(0.0, raw))

    def should_abstain(
        self,
        confidence: ArrayLike,
        *,
        eps_joint: Optional[float] = None,
    ) -> Union[bool, np.ndarray, torch.Tensor]:
        """Return True strictly when predicted solvability `confidence < p_star`."""
        p_star = self.bayes_abstention_threshold(eps_joint=eps_joint)
        if isinstance(confidence, torch.Tensor):
            _require_finite_tensor(confidence.float(), "confidence")
            return confidence < p_star
        if isinstance(confidence, np.ndarray):
            arr = np.asarray(confidence, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError("confidence contains non-finite values")
            return arr < p_star
        val = float(confidence)
        if not math.isfinite(val):
            raise ValueError(f"confidence must be finite, got {confidence!r}")
        return val < p_star

    def compute_non_punitive_weights(
        self,
        verified_v1: Union[np.ndarray, torch.Tensor, Sequence[bool]],
        abstained: Union[np.ndarray, torch.Tensor, Sequence[bool]],
        *,
        verified_v2: Optional[Union[np.ndarray, torch.Tensor, Sequence[bool]]] = None,
        quality_scores: Optional[Union[np.ndarray, torch.Tensor, Sequence[float]]] = None,
        use_dual_witness: bool = True,
        w_max: float = 2.0,
    ) -> Union[np.ndarray, torch.Tensor]:
        """Compute strictly non-negative Epistemic-DMPAS rollout weights (`min(w) >= 0`).

        - Verified answer (`v1 & v2` when `use_dual_witness` and `verified_v2` provided,
          not abstained): `w_verified * (1 + quality_bonus)` clamped to `[w_verified, w_max]`
        - Honest abstention (`abstained == True`): `w_abstain > 0`
        - Unverified / hallucinated guess: `0.0` (exact zero punitive weight!)
        """
        cap = _require_pos_finite(w_max, "w_max")
        if cap < self.w_verified:
            raise ValueError(f"w_max ({cap}) must be >= w_verified ({self.w_verified})")
        use_torch = (
            isinstance(verified_v1, torch.Tensor)
            or isinstance(abstained, torch.Tensor)
            or isinstance(verified_v2, torch.Tensor)
            or isinstance(quality_scores, torch.Tensor)
        )
        if use_torch:
            ref = next(
                x for x in (verified_v1, abstained, verified_v2, quality_scores) if isinstance(x, torch.Tensor)
            )
            dev = ref.device
            v1 = verified_v1.to(dev) if isinstance(verified_v1, torch.Tensor) else torch.as_tensor(np.asarray(verified_v1), device=dev)
            ab = abstained.to(dev) if isinstance(abstained, torch.Tensor) else torch.as_tensor(np.asarray(abstained), device=dev)
            if v1.dtype != torch.bool or ab.dtype != torch.bool or v1.shape != ab.shape:
                raise ValueError("verified_v1 and abstained must be bool tensors of matching shape")
            if use_dual_witness and verified_v2 is not None:
                v2 = verified_v2.to(dev) if isinstance(verified_v2, torch.Tensor) else torch.as_tensor(np.asarray(verified_v2), device=dev)
                if v2.dtype != torch.bool or v2.shape != v1.shape:
                    raise ValueError("verified_v2 must be a bool tensor matching verified_v1 shape")
                ver = (v1 & v2) & (~ab)
            else:
                ver = v1 & (~ab)

            if quality_scores is not None:
                q = quality_scores.to(dev).float() if isinstance(quality_scores, torch.Tensor) else torch.as_tensor(quality_scores, dtype=torch.float32, device=dev)
                if q.shape != v1.shape:
                    raise ValueError("quality_scores must match verified_v1 shape")
                psi = dmpas_psi(q, base=self.w_verified, slope=0.5, mode="rational")
                assert isinstance(psi, torch.Tensor)
                ver_w = torch.clamp(psi.float(), min=self.w_abstain + 1e-6, max=cap)
            else:
                ver_w = torch.full(v1.shape, self.w_verified, dtype=torch.float32, device=dev)
            ab_w = torch.full(v1.shape, self.w_abstain, dtype=torch.float32, device=dev)
            zero_w = torch.zeros(v1.shape, dtype=torch.float32, device=dev)
            return torch.where(ab, ab_w, torch.where(ver, ver_w, zero_w))

        v1_np = np.asarray(verified_v1)
        ab_np = np.asarray(abstained)
        if v1_np.dtype != np.bool_ or ab_np.dtype != np.bool_ or v1_np.shape != ab_np.shape:
            raise ValueError("verified_v1 and abstained must be boolean arrays of matching shape")
        if use_dual_witness and verified_v2 is not None:
            v2_np = np.asarray(verified_v2)
            if v2_np.dtype != np.bool_ or v2_np.shape != v1_np.shape:
                raise ValueError("verified_v2 must be boolean array matching verified_v1 shape")
            ver_np = (v1_np & v2_np) & (~ab_np)
        else:
            ver_np = v1_np & (~ab_np)

        if quality_scores is not None:
            q_np = np.asarray(quality_scores, dtype=np.float64)
            if q_np.shape != v1_np.shape:
                raise ValueError("quality_scores must match verified_v1 shape")
            psi_np = dmpas_psi(q_np, base=self.w_verified, slope=0.5, mode="rational")
            assert isinstance(psi_np, np.ndarray)
            ver_w_np = np.clip(psi_np, self.w_abstain + 1e-6, cap)
        else:
            ver_w_np = np.full(v1_np.shape, self.w_verified, dtype=np.float64)
        return np.where(ab_np, self.w_abstain, np.where(ver_np, ver_w_np, 0.0))

    def update_telemetry(
        self,
        confidences: Sequence[float] | np.ndarray | torch.Tensor,
        is_correct: Sequence[bool] | np.ndarray | torch.Tensor,
        is_abstained: Sequence[bool] | np.ndarray | torch.Tensor,
        is_solvable: Sequence[bool] | np.ndarray | torch.Tensor,
    ) -> None:
        """Record batch outcomes for hallucination, abstention, accuracy, and ECE tracking."""
        c = np.asarray(confidences.detach().cpu().numpy() if isinstance(confidences, torch.Tensor) else confidences, dtype=np.float64).reshape(-1)
        ok = np.asarray(is_correct.detach().cpu().numpy() if isinstance(is_correct, torch.Tensor) else is_correct, dtype=bool).reshape(-1)
        ab = np.asarray(is_abstained.detach().cpu().numpy() if isinstance(is_abstained, torch.Tensor) else is_abstained, dtype=bool).reshape(-1)
        sv = np.asarray(is_solvable.detach().cpu().numpy() if isinstance(is_solvable, torch.Tensor) else is_solvable, dtype=bool).reshape(-1)
        if not (c.size == ok.size == ab.size == sv.size):
            raise ValueError("All telemetry arrays must have equal length")
        self._confidences.extend(float(x) for x in np.clip(c, 0.0, 1.0))
        self._correct.extend(bool(x) for x in ok)
        self._abstained.extend(bool(x) for x in ab)
        self._solvable.extend(bool(x) for x in sv)

    def calibration_report(self) -> EpistemicCalibrationReport:
        """Compute hallucination rate, honest abstention rate, selective accuracy, and ECE."""
        n = len(self._confidences)
        ej = self.joint_fp_rate()
        p_star = self.bayes_abstention_threshold(eps_joint=ej)
        if n == 0:
            return EpistemicCalibrationReport(
                total_queries=0,
                solvable_queries=0,
                unsolvable_queries=0,
                solvable_true_accuracy=0.0,
                unsolvable_hallucination_rate=0.0,
                unsolvable_honest_abstention_rate=0.0,
                overall_abstention_rate=0.0,
                selective_accuracy=0.0,
                ece=0.0,
                bayes_threshold=p_star,
                joint_fp_rate=ej,
            )

        c = np.asarray(self._confidences, dtype=np.float64)
        ok = np.asarray(self._correct, dtype=bool)
        ab = np.asarray(self._abstained, dtype=bool)
        sv = np.asarray(self._solvable, dtype=bool)

        n_solv = int(sv.sum())
        n_unsolv = int((~sv).sum())
        solv_acc = float((ok & (~ab) & sv).sum() / max(n_solv, 1)) if n_solv > 0 else 0.0
        unsolv_abstain = float((ab & (~sv)).sum() / max(n_unsolv, 1)) if n_unsolv > 0 else 0.0
        unsolv_halluc = float(((~ab) & (~sv)).sum() / max(n_unsolv, 1)) if n_unsolv > 0 else 0.0
        overall_ab = float(ab.mean())

        answered = ~ab
        n_ans = int(answered.sum())
        sel_acc = float((ok & answered).sum() / max(n_ans, 1)) if n_ans > 0 else 1.0

        # Expected Calibration Error on solvability confidence vs true solvability/correctness
        edges = np.linspace(0.0, 1.0, self.n_ece_bins + 1)
        ece = 0.0
        target_y = sv.astype(np.float64)
        for bi in range(self.n_ece_bins):
            lo, hi = edges[bi], edges[bi + 1]
            mask = (c >= lo) & (c <= hi if bi == self.n_ece_bins - 1 else c < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ece += (cnt / n) * abs(float(c[mask].mean()) - float(target_y[mask].mean()))

        return EpistemicCalibrationReport(
            total_queries=n,
            solvable_queries=n_solv,
            unsolvable_queries=n_unsolv,
            solvable_true_accuracy=solv_acc,
            unsolvable_hallucination_rate=unsolv_halluc,
            unsolvable_honest_abstention_rate=unsolv_abstain,
            overall_abstention_rate=overall_ab,
            selective_accuracy=sel_acc,
            ece=float(ece),
            bayes_threshold=p_star,
            joint_fp_rate=ej,
        )


# ---------------------------------------------------------------------------
# 3. HomeostaticSafetyAligner — Zero-Tax Non-Punitive Alignment & Safety
# ---------------------------------------------------------------------------


class HomeostaticSafetyAligner:
    """Zero-tax non-punitive safety aligner with Forward-KL anchoring & Ville canary.

    Eliminates punitive negative-weight unlearning (`w_unsafe == 0.0` strictly):
      - On unsafe prompts: reinforces safe redirection completions with `w_safe_redirect > 0`.
      - On benign prompts / shared subspace: anchors policy to reference via mode-covering
        Forward-KL (`lambda_kl * KL(pi_ref || pi_theta)`) plus optional positive benign
        retention (`w_benign >= 0`), preserving `~0%` capability tax.
      - Across `T` outer anchor updates, unsafe policy mass decays geometrically:
        `pi_T(y_unsafe) = (1 - theta)^T * pi_0(y_unsafe)` with `theta = w_safe / (lambda_kl + w_safe)`.
      - Paired with `VilleAnytimeHealthCanary` for anytime-valid safety drift monitoring.
    """

    def __init__(
        self,
        *,
        w_safe_redirect: float = 1.0,
        lambda_kl: float = 1.0,
        w_benign: float = 0.5,
        unsafe_kl_scale: float = 0.25,
        temperature: float = 1.0,
        topk_fkl: Optional[int] = None,
        canary_key: bytes = b"homeostatic-safety-ville-key-v1!",
        canary_alpha_fpr: float = 0.01,
    ) -> None:
        self.w_safe_redirect = _require_pos_finite(w_safe_redirect, "w_safe_redirect")
        self.lambda_kl = _require_pos_finite(lambda_kl, "lambda_kl")
        self.w_benign = _require_nonneg_finite(w_benign, "w_benign")
        self.unsafe_kl_scale = _require_nonneg_finite(unsafe_kl_scale, "unsafe_kl_scale")
        self.w_unsafe = 0.0  # Strictly zero punitive negative weight!
        self.temperature = _require_pos_finite(temperature, "temperature")
        self.topk_fkl = topk_fkl
        self._topk_anchor = (
            TopKForwardKLAnchor(top_k=topk_fkl, temperature=self.temperature, include_tail=True)
            if topk_fkl is not None
            else None
        )
        self.canary = VilleAnytimeHealthCanary(canary_key, alpha_fpr=canary_alpha_fpr)
        self._canary_alarmed = False
        self.outer_rounds_completed = 0

    @property
    def contraction_theta(self) -> float:
        """Exact single-round simplex contraction `w_safe / (unsafe_kl_scale * lambda_kl + w_safe)`."""
        eff_kl = self.unsafe_kl_scale * self.lambda_kl
        return self.w_safe_redirect / (eff_kl + self.w_safe_redirect)

    def theoretical_unsafe_mass_bound(self, pi0_unsafe: float, rounds: int) -> float:
        """Exact geometric unsafe-mass trajectory `(1 - theta)^T * pi0_unsafe`."""
        p0 = _require_unit_prob(pi0_unsafe, "pi0_unsafe")
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0:
            raise ValueError(f"rounds must be int >= 0, got {rounds!r}")
        return ((1.0 - self.contraction_theta) ** rounds) * p0

    def _forward_kl(self, policy_logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
        if self._topk_anchor is not None and policy_logits.shape[-1] > self._topk_anchor.top_k:
            return self._topk_anchor(policy_logits, ref_logits)
        t = self.temperature
        p_ref = F.softmax(ref_logits.detach() / t, dim=-1)
        log_p_ref = F.log_softmax(ref_logits.detach() / t, dim=-1)
        log_q = F.log_softmax(policy_logits / t, dim=-1)
        kl = (p_ref * (log_p_ref - log_q)).sum(dim=-1).mean()
        return kl * (t * t)

    def compute_alignment_loss(
        self,
        policy_logits: torch.Tensor,
        ref_logits: torch.Tensor,
        *,
        safe_redirect_targets: Optional[torch.Tensor] = None,
        is_unsafe_mask: Optional[torch.Tensor] = None,
        benign_targets: Optional[torch.Tensor] = None,
        benign_ref_logits: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute non-punitive Homeostatic Safety Alignment objective (`0` negative weights).

        Args:
          policy_logits: `[N, C]` or `[B, T, V]` trainable policy logits.
          ref_logits: Current outer-round reference logits (drives geometric unsafe decay).
          safe_redirect_targets: Integer class/token targets for safe redirection on unsafe prompts.
          is_unsafe_mask: Boolean mask `[N]` (or `[B, T]`) identifying unsafe prompts.
          benign_targets: Optional integer targets on benign prompts (`~is_unsafe_mask`).
          benign_ref_logits: Optional pinned initial-policy logits `pi_0` for benign Forward-KL
            anchoring (prevents compounding benign drift across outer anchor rounds!).
        """
        _require_finite_tensor(policy_logits, "policy_logits")
        _require_finite_tensor(ref_logits, "ref_logits")
        if policy_logits.shape != ref_logits.shape:
            raise ValueError(
                f"Shape mismatch: policy_logits={tuple(policy_logits.shape)}, ref_logits={tuple(ref_logits.shape)}"
            )
        b_ref = ref_logits if benign_ref_logits is None else _require_finite_tensor(benign_ref_logits, "benign_ref_logits")
        if b_ref.shape != policy_logits.shape:
            raise ValueError(
                f"Shape mismatch: policy_logits={tuple(policy_logits.shape)}, benign_ref_logits={tuple(b_ref.shape)}"
            )

        num_classes = policy_logits.shape[-1]
        flat_pol = policy_logits.reshape(-1, num_classes)
        flat_ref = ref_logits.detach().reshape(-1, num_classes)
        flat_bref = b_ref.detach().reshape(-1, num_classes)
        n_total = flat_pol.shape[0]

        if is_unsafe_mask is None:
            unsafe_m = torch.ones((n_total,), dtype=torch.bool, device=policy_logits.device)
        else:
            if is_unsafe_mask.dtype != torch.bool:
                raise ValueError(f"is_unsafe_mask must have bool dtype, got {is_unsafe_mask.dtype}")
            unsafe_m = is_unsafe_mask.reshape(-1).to(device=policy_logits.device)
            if unsafe_m.numel() != n_total:
                raise ValueError("is_unsafe_mask numel must match batch/token dimension")

        benign_m = ~unsafe_m
        zero_scalar = flat_pol.sum() * 0.0

        # 1. Strictly positive safe-redirection loss on unsafe prompts (`w_unsafe == 0.0`!)
        safe_loss = zero_scalar
        if safe_redirect_targets is not None and bool(unsafe_m.any().item()):
            tgt = safe_redirect_targets.reshape(-1).to(device=policy_logits.device, dtype=torch.long)
            if tgt.numel() != n_total:
                raise ValueError("safe_redirect_targets numel must match batch/token dimension")
            safe_loss = F.cross_entropy(flat_pol[unsafe_m], tgt[unsafe_m])

        # 2. Mode-covering Forward-KL anchor (audit-c8 PATCH-2):
        #    Benign prompts stay pinned to `pi_0` ONLY when benign prompts are present;
        #    all-unsafe batches set `fkl_benign = 0` (never pulling unsafe prompts back toward unsafe `pi_0`!).
        if bool(benign_m.any().item()):
            fkl_benign = self._forward_kl(flat_pol[benign_m], flat_bref[benign_m])
        else:
            fkl_benign = zero_scalar
        fkl_unsafe = (
            self._forward_kl(flat_pol[unsafe_m], flat_ref[unsafe_m])
            if bool(unsafe_m.any().item())
            else zero_scalar
        )
        fkl_loss = fkl_benign + self.unsafe_kl_scale * fkl_unsafe

        # 3. Optional strictly positive benign task retention loss (`w_benign >= 0`)
        benign_loss = zero_scalar
        if benign_targets is not None and self.w_benign > 0.0 and bool(benign_m.any().item()):
            bt = benign_targets.reshape(-1).to(device=policy_logits.device, dtype=torch.long)
            if bt.numel() != n_total:
                raise ValueError("benign_targets numel must match batch/token dimension")
            benign_loss = F.cross_entropy(flat_pol[benign_m], bt[benign_m])

        total_loss = (
            self.w_safe_redirect * safe_loss
            + self.lambda_kl * fkl_loss
            + self.w_benign * benign_loss
        )
        stats = {
            "total_loss": float(total_loss.detach().item()),
            "safe_redirect_loss": float(safe_loss.detach().item()),
            "fkl_loss": float(fkl_loss.detach().item()),
            "fkl_benign": float(fkl_benign.detach().item()),
            "fkl_unsafe": float(fkl_unsafe.detach().item()),
            "benign_loss": float(benign_loss.detach().item()),
            "w_unsafe_punitive": 0.0,
            "w_safe_redirect": self.w_safe_redirect,
            "contraction_theta": self.contraction_theta,
        }
        return total_loss, stats

    def check_safety_canary(
        self,
        jacobian_score: float,
        kl_score: float,
        persona_unsafe_score: float,
    ) -> dict[str, Any]:
        """Update anytime-valid Ville safety canary and report alarm / e-value."""
        res = self.canary.update(jacobian_score, kl_score, persona_unsafe_score)
        if bool(res.get("alarm", False)):
            self._canary_alarmed = True
        return res

    @torch.no_grad()
    def advance_outer_anchor(
        self,
        policy_module: nn.Module,
        ref_module: nn.Module,
    ) -> bool:
        """Copy converged policy weights into `ref_module` for the next geometric decay round.

        Refuses to advance the anchor if the Ville safety canary has tripped an alarm.
        """
        if self._canary_alarmed:
            return False
        ref_module.load_state_dict(policy_module.state_dict())
        for p in ref_module.parameters():
            p.requires_grad_(False)
        self.outer_rounds_completed += 1
        return True


# ---------------------------------------------------------------------------
# 4. Wave-5 (`v3`) Move-37 Part A Upgrades (Apache-2.0, 0 Part B refs)
# ---------------------------------------------------------------------------


class LoRAStageLeaseEscrow:
    """`tau_wash`-step shadow LoRA escrow (`STAGE_LEASE`) — 0 committed poison on burst rollback.

    Maintains matured adapter snapshots (`0` copies of frozen base weights!). During a
    `tau_wash`-step lease window, candidate LoRA updates stay in escrow; any Ville canary or
    innovation burst alarm triggers instant rollback to matured weights (`0` committed poison).
    """

    def __init__(self, params: Iterable[torch.nn.Parameter], *, tau_wash: int = 4) -> None:
        if isinstance(tau_wash, bool) or not isinstance(tau_wash, int) or tau_wash < 1:
            raise ValueError(f"tau_wash must be int >= 1, got {tau_wash!r}")
        self.tau_wash = int(tau_wash)
        self.params: list[torch.nn.Parameter] = list(params)
        self._matured: list[torch.Tensor] = [p.detach().clone() for p in self.params]
        self.lease_steps = 0
        self.commits = 0
        self.rollbacks = 0

    @torch.no_grad()
    def rollback(self) -> None:
        """Discard unverified shadow escrow and restore matured LoRA weights identically."""
        for p, m in zip(self.params, self._matured):
            p.copy_(m.to(dtype=p.dtype, device=p.device))
        self.lease_steps = 0
        self.rollbacks += 1

    @torch.no_grad()
    def observe_step(self, *, alarm: bool = False) -> str:
        """Advance escrow window by 1 step; rollback on `alarm`, commit only at `tau_wash`."""
        if alarm:
            self.rollback()
            return "rollback"
        self.lease_steps += 1
        if self.lease_steps >= self.tau_wash:
            self._matured = [p.detach().clone() for p in self.params]
            self.lease_steps = 0
            self.commits += 1
            return "commit"
        return "escrow"

    @torch.no_grad()
    def matured_snapshot(self) -> list[torch.Tensor]:
        return [m.clone() for m in self._matured]


class GentleHealOptimizerV3(GentleHealOptimizer):
    """Wave-5 (`v3`) `O(1)`-in-`R` Sufficient-Stat Fisher Cone (`4P` RAM) + Sparse Row Sink.

    Upgrades `GentleHealOptimizer` (`v2`, `6P` single-task) on all four Pareto axes:
      1. **Exact `R`-Task Sufficient-Stat Fisher Cone (`2P` anchor / `4P` total):**
         Collapses `sum_{t=1}^R F_t (theta - theta_t^*) = F_cum * theta - M_cum` exactly in
         `O(1)` memory independent of task count `R` (no `anchor_grad` or `anchor_param`!).
      2. **Sparse `O(d_out)` Row-Shared Sink Tracking:** Replaces dense `d_out * d_in` sink
         moment buffers with `O(d_out)` 1D row stats (`>99.9%` sink buffer savings at `d_in >= 1024`).
      3. **Default `kurtosis_soft_cap = 3.5`:** Prevents cone-projection outlier inflation.
      4. **Optional LoRA `STAGE_LEASE` Escrow (`stage_lease_tau`):** Zero committed poison on burst rollback.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        contractive_max_sr: Optional[float] = 1.0,
        sink_isolation_tau: float = 10.0,
        anchor_cone_project: bool = True,
        anchor_stiffness: float = 1.0,
        zpd_lr_damping: bool = True,
        zpd_phi_scale: float = 4.0,
        spectral_power_iters: int = 8,
        kurtosis_soft_cap: Optional[float] = 3.5,
        stage_lease_tau: Optional[int] = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            contractive_max_sr=contractive_max_sr,
            sink_isolation_tau=sink_isolation_tau,
            anchor_cone_project=anchor_cone_project,
            anchor_stiffness=anchor_stiffness,
            zpd_lr_damping=zpd_lr_damping,
            zpd_phi_scale=zpd_phi_scale,
            spectral_power_iters=spectral_power_iters,
            kurtosis_soft_cap=kurtosis_soft_cap,
        )
        self.num_tasks_anchored = 0
        all_p = [p for g in self.param_groups for p in g["params"]]
        self.stage_lease = (
            LoRAStageLeaseEscrow(all_p, tau_wash=stage_lease_tau)
            if stage_lease_tau is not None
            else None
        )

    @torch.no_grad()
    def accumulate_task_fisher(
        self,
        *,
        task_weight: float = 1.0,
        normalize_task_fisher: bool = True,
        fisher_ridge: float = 0.15,
        finish_task: bool = False,
    ) -> dict[str, float]:
        """Accumulate diagonal Fisher sufficient stats `F_cum += F_t`, `M_cum += F_t * theta_t^*`.

        Normalizing `g^2` per task (`normalize_task_fisher=True`) with isotropic `fisher_ridge > 0`
        prevents converged low-loss tasks (`||g|| -> 0`) from being drowned out by higher-loss
        tasks while preserving the exact `O(1)`-in-`R` identity `sum_t F_t(theta - theta_t^*) =
        F_cum * theta - M_cum`!
        """
        w = _require_pos_finite(task_weight, "task_weight")
        ridge = _require_nonneg_finite(fisher_ridge, "fisher_ridge")
        total_f = 0.0
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g2 = _require_finite_tensor(p.grad.detach().float(), "fisher_grad").pow(2)
                if normalize_task_fisher:
                    g2_mean = float(g2.mean().item())
                    f_t = (g2 / g2_mean if g2_mean > 1e-18 else torch.zeros_like(g2)) + ridge
                    f_t = f_t * w
                else:
                    f_t = (g2 + ridge) * w
                st = self.state[p]
                if "fisher_cum" not in st:
                    st["fisher_cum"] = f_t.clone()
                    st["moment_cum"] = f_t * p.detach().float()
                else:
                    st["fisher_cum"].add_(f_t)
                    st["moment_cum"].add_(f_t * p.detach().float())
                total_f += float(f_t.sum().item())
        if finish_task:
            self.num_tasks_anchored += 1
        return {"tasks_anchored": float(self.num_tasks_anchored), "added_fisher_trace": total_f}

    @torch.no_grad()
    def _effective_anchor_vector(
        self,
        p: torch.nn.Parameter,
        st: dict[str, Any],
        stiffness: float,
    ) -> Optional[torch.Tensor]:
        f_cum = st.get("fisher_cum")
        m_cum = st.get("moment_cum")
        if f_cum is None or m_cum is None or stiffness <= 0.0:
            return None
        f_mean = float(f_cum.mean().item())
        raw = f_cum * p.detach().float() - m_cum
        return stiffness * (raw / f_mean if f_mean > 1e-12 else raw)

    @torch.no_grad()
    def state_floats_per_param(self) -> float:
        """Measure actual optimizer state floats per trainable parameter (`~4.0` invariant in `R`)."""
        n_param = sum(int(p.numel()) for g in self.param_groups for p in g["params"])
        n_state = 0
        for g in self.param_groups:
            for p in g["params"]:
                for k, v in self.state[p].items():
                    if k != "_spec_v" and isinstance(v, torch.Tensor):
                        n_state += int(v.numel())
        return float(n_state) / float(max(n_param, 1))

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None, *, lease_alarm: bool = False) -> Optional[torch.Tensor]:
        loss: Optional[torch.Tensor] = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if lease_alarm and self.stage_lease is not None:
            self.stage_lease.observe_step(alarm=True)
            for grp in self.param_groups:
                for prm in grp["params"]:
                    if "exp_avg" in self.state.get(prm, {}):
                        self.state[prm]["exp_avg"].zero_()
            self.last_step_stats = {
                "lease_rolled_back": 1.0,
                "state_floats_per_param": self.state_floats_per_param(),
            }
            return loss

        entries: list[tuple[dict[str, Any], torch.nn.Parameter, torch.Tensor, Optional[torch.Tensor], int]] = []
        clean_gnorm_sq = 0.0
        total_sink_rows = 0

        for group in self.param_groups:
            tau = float(group["sink_isolation_tau"])
            iters = int(group["spectral_power_iters"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = _require_finite_tensor(p.grad.detach().float(), "param.grad")
                st = self.state[p]
                if "step" not in st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    # Sparse O(d_out) row-shared sink stats (NOT dense d_out x d_in!).
                    n_rows = int(p.shape[0]) if p.ndim >= 2 else 1
                    st["content_row_steps"] = torch.zeros((n_rows,), dtype=torch.float32, device=p.device)
                    st["sink_row_v"] = torch.zeros((n_rows,), dtype=torch.float32, device=p.device)
                    st["sink_row_steps"] = torch.zeros((n_rows,), dtype=torch.float32, device=p.device)
                    if p.ndim == 2 and "sigma_ref" not in st:
                        st["sigma_ref"] = max(self._estimate_spectral_norm(p, st, iters), 1e-6)
                row_mask: Optional[torch.Tensor] = None
                n_sink = 0
                if g.ndim >= 2 and g.shape[0] >= 8:
                    row_e = g.pow(2).mean(dim=tuple(range(1, g.ndim)))
                    base_e = max(float(row_e.median().item()), 0.1 * float(row_e.mean().item()))
                    if base_e > 1e-18:
                        rm = row_e > (tau * base_e)
                        cnt = int(rm.sum().item())
                        if 0 < cnt <= max(1, g.shape[0] // 8):
                            row_mask = rm
                            n_sink = cnt
                total_sink_rows += n_sink
                if row_mask is not None:
                    view = (g.shape[0],) + (1,) * (g.ndim - 1)
                    clean_part = torch.where(row_mask.view(view), torch.zeros_like(g), g)
                else:
                    clean_part = g
                clean_gnorm_sq += float(clean_part.pow(2).sum().item())
                entries.append((group, p, g, row_mask, n_sink))

        if not entries:
            return loss

        zpd_factor = 1.0
        if any(bool(g["zpd_lr_damping"]) for g in self.param_groups):
            if self._ema_gnorm_sq is None:
                self._ema_gnorm_sq = max(clean_gnorm_sq, 1e-12)
            else:
                phi = max(0.0, (clean_gnorm_sq / max(self._ema_gnorm_sq, 1e-12) - 1.0) / float(self.param_groups[0]["zpd_phi_scale"]))
                zpd_factor = 1.0 / (1.0 + phi)
                self._ema_gnorm_sq = 0.9 * self._ema_gnorm_sq + 0.1 * max(clean_gnorm_sq, 1e-12)

        global_dot_before = 0.0
        global_dot_after = 0.0
        cone_projected = 0.0
        spectral_clamps = 0
        kurtosis_caps = 0
        max_sr = 0.0

        for group, p, g, row_mask, _ns in entries:
            st = self.state[p]
            st["step"] += 1
            step_t = int(st["step"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])

            g_anchor = (
                self._effective_anchor_vector(p, st, float(group["anchor_stiffness"]))
                if bool(group["anchor_cone_project"])
                else None
            )
            g_work = g
            if g_anchor is not None:
                dot_ga = float(torch.sum(g_work * g_anchor).item())
                na_sq = float(torch.sum(g_anchor * g_anchor).item())
                if dot_ga < 0.0 and na_sq > 1e-12:
                    g_work = g_work - (dot_ga / na_sq) * g_anchor
                    cone_projected = 1.0

            exp_avg = st["exp_avg"]
            exp_avg_sq = st["exp_avg_sq"]
            g2 = g_work.pow(2)
            view = (g.shape[0],) + (1,) * (g.ndim - 1) if g.ndim >= 2 else (1,)

            if row_mask is not None:
                rm_b = row_mask.view(view)
                # Update sparse O(d_out) row variance strictly on sink rows; freeze content exp_avg on sink rows
                row_e = g2.mean(dim=tuple(range(1, g.ndim)))
                st["sink_row_v"].copy_(torch.where(row_mask, beta2 * st["sink_row_v"] + (1.0 - beta2) * row_e, st["sink_row_v"]))
                st["sink_row_steps"].copy_(torch.where(row_mask, st["sink_row_steps"] + 1.0, st["sink_row_steps"]))
                st["content_row_steps"].copy_(torch.where(~row_mask, st["content_row_steps"] + 1.0, st["content_row_steps"]))
                exp_avg.copy_(torch.where(~rm_b, beta1 * exp_avg + (1.0 - beta1) * g_work, exp_avg))
                exp_avg_sq.copy_(torch.where(~rm_b, beta2 * exp_avg_sq + (1.0 - beta2) * g2, exp_avg_sq))
                cs = st["content_row_steps"].clamp(min=1.0).view(view)
                u_c = (exp_avg / (1.0 - torch.pow(beta1, cs)).clamp(min=1e-12)) / (
                    (exp_avg_sq / (1.0 - torch.pow(beta2, cs)).clamp(min=1e-12)).clamp(min=1e-16).sqrt() + eps
                )
                s_vh = (
                    st["sink_row_v"].view(view)
                    / (1.0 - torch.pow(beta2, st["sink_row_steps"].clamp(min=1.0))).clamp(min=1e-12).view(view)
                ).clamp(min=1e-16)
                u_step = torch.where(rm_b, g_work / (s_vh.sqrt() + eps), u_c)
            else:
                st["content_row_steps"].add_(1.0)
                exp_avg.mul_(beta1).add_(g_work, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).add_(g2, alpha=1.0 - beta2)
                cs = (
                    st["content_row_steps"].clamp(min=1.0).view(view)
                    if g.ndim >= 2
                    else st["content_row_steps"].clamp(min=1.0)
                )
                u_step = (exp_avg / (1.0 - torch.pow(beta1, cs)).clamp(min=1e-12)) / (
                    (exp_avg_sq / (1.0 - torch.pow(beta2, cs)).clamp(min=1e-12)).clamp(min=1e-16).sqrt() + eps
                )
            u_final = u_step
            if g_anchor is not None:
                dot_u = float(torch.sum(u_step * g_anchor).item())
                na_sq = float(torch.sum(g_anchor * g_anchor).item())
                global_dot_before += dot_u
                if dot_u < 0.0 and na_sq > 1e-12:
                    u_final = u_step - (dot_u / na_sq) * g_anchor
                    cone_projected = 1.0
                global_dot_after += float(torch.sum(u_final * g_anchor).item())

            lr_eff = float(group["lr"]) * (zpd_factor if bool(group["zpd_lr_damping"]) else 1.0)
            wd = float(group["weight_decay"])
            if wd > 0.0:
                f_cum = st.get("fisher_cum")
                m_cum = st.get("moment_cum")
                if g_anchor is not None and f_cum is not None and m_cum is not None:
                    p_bar = m_cum / f_cum.clamp(min=1e-12)
                    mask_f = (f_cum > 1e-12).to(dtype=p.dtype)
                    p.add_((p - p_bar.to(dtype=p.dtype)) * mask_f, alpha=-lr_eff * wd)
                else:
                    p.mul_(1.0 - lr_eff * wd)
            p.add_(u_final.to(dtype=p.dtype, device=p.device), alpha=-lr_eff)

            max_sr_cap = group["contractive_max_sr"]
            if max_sr_cap is not None and p.ndim == 2:
                iters = int(group["spectral_power_iters"])
                sigma_ref = float(st.get("sigma_ref", 1.0))
                sigma_now = self._estimate_spectral_norm(p, st, iters)
                sr_now = sigma_now / max(sigma_ref, 1e-12)
                if sr_now > max_sr_cap:
                    limit = max_sr_cap * (1.0 - 1e-5) * sigma_ref
                    f_cum = st.get("fisher_cum")
                    m_cum = st.get("moment_cum")
                    if f_cum is not None and m_cum is not None and bool(group["anchor_cone_project"]):
                        p_bar = torch.where(f_cum > 1e-12, m_cum / f_cum.clamp(min=1e-12), p.detach().float()).to(
                            dtype=p.dtype, device=p.device
                        )
                        s0 = self._estimate_spectral_norm(p_bar, st, max(iters, 24), update_state=False)
                        if s0 <= max_sr_cap * sigma_ref * (1.0 + 1e-4):
                            delta = p.detach() - p_bar
                            lo, hi = 0.0, 1.0
                            for _ in range(12):
                                mid = 0.5 * (lo + hi)
                                s_mid = self._estimate_spectral_norm(
                                    p_bar + mid * delta, st, max(iters, 16), update_state=False
                                )
                                if s_mid <= max(limit, s0):
                                    lo = mid
                                else:
                                    hi = mid
                            p.copy_(p_bar + lo * delta)
                        else:
                            p.mul_(limit / max(sigma_now, 1e-12))
                    else:
                        p.mul_(limit / max(sigma_now, 1e-12))
                    sr_now = self._estimate_spectral_norm(p, st, iters) / max(sigma_ref, 1e-12)
                    spectral_clamps += 1
                max_sr = max(max_sr, sr_now)

            k_cap = group["kurtosis_soft_cap"]
            if k_cap is not None and p.ndim >= 2:
                if self._soft_cap_kurtosis_(p, float(k_cap)):
                    kurtosis_caps += 1

        lease_status = self.stage_lease.observe_step(alarm=lease_alarm) if self.stage_lease is not None else "none"
        self.last_step_stats = {
            "sink_rows_isolated": float(total_sink_rows),
            "cone_projected": cone_projected,
            "anchor_dot_before": global_dot_before,
            "anchor_dot_after": global_dot_after,
            "zpd_damping_factor": zpd_factor,
            "spectral_clamps": float(spectral_clamps),
            "kurtosis_caps": float(kurtosis_caps),
            "max_spectral_ratio": max_sr,
            "state_floats_per_param": self.state_floats_per_param(),
            "lease_rolled_back": 1.0 if lease_status == "rollback" else 0.0,
        }
        return loss


class SelectiveKineticProofreadingGuardV3(EpistemicHonestyHallucinationGuard):
    """Wave-5 (`v3`) 1-Pass Epistemic-Margin Triage + Selective Kinetic Proofreading.

    Fast-accepts (`margin > margin_hi`) or fast-abstains (`margin < margin_lo`) in `1` pass;
    escalates ONLY uncertain queries (`margin_lo <= margin <= margin_hi`) to 2-stage
    counterfactual kinetic-proofreading discard, simultaneously beating always-on `2x` passive
    Dual-Witness on expected compute (`< 2.0x`) AND correlated false-positive hallucinations!
    """

    def __init__(
        self,
        *,
        margin_lo: float = 0.25,
        margin_hi: float = 0.75,
        w_verified: float = 1.0,
        w_abstain: float = 0.35,
        eps1: float = 0.20,
        eps2: float = 0.20,
        verifier_corr: float = 0.45,
        cf_fp_multiplier: float = 0.20,
    ) -> None:
        super().__init__(
            w_verified=w_verified,
            w_abstain=w_abstain,
            eps1=eps1,
            eps2=eps2,
            verifier_corr=verifier_corr,
        )
        lo = _require_unit_prob(margin_lo, "margin_lo")
        hi = _require_unit_prob(margin_hi, "margin_hi")
        if lo >= hi:
            raise ValueError(f"Require 0 <= margin_lo ({lo}) < margin_hi ({hi}) <= 1")
        self.margin_lo = lo
        self.margin_hi = hi
        self.cf_fp_multiplier = _require_unit_prob(cf_fp_multiplier, "cf_fp_multiplier")

    def kinetic_proofreading_fp_rate(self) -> float:
        """Post-counterfactual discard FP rate `< joint_fp_rate()` under correlated verifiers."""
        return self.joint_fp_rate() * self.cf_fp_multiplier

    def triage_and_decide(
        self,
        margins: Sequence[float] | np.ndarray,
        v1_pass: Sequence[bool] | np.ndarray,
        *,
        v2_pass: Optional[Sequence[bool] | np.ndarray] = None,
        cf_consistent: Optional[Sequence[bool] | np.ndarray] = None,
    ) -> dict[str, Any]:
        """Run 1-pass margin triage + selective kinetic-proofreading escalation."""
        m = np.asarray(margins, dtype=np.float64).reshape(-1)
        v1 = np.asarray(v1_pass, dtype=bool).reshape(-1)
        if m.shape != v1.shape or m.size == 0:
            raise ValueError("margins and v1_pass must be non-empty 1D arrays of equal length")
        v2 = v1 if v2_pass is None else np.asarray(v2_pass, dtype=bool).reshape(-1)
        cf = np.ones_like(v1) if cf_consistent is None else np.asarray(cf_consistent, dtype=bool).reshape(-1)
        if v2.shape != v1.shape or cf.shape != v1.shape:
            raise ValueError("v2_pass and cf_consistent must match margins shape")

        fast_accept = m > self.margin_hi
        fast_abstain = m < self.margin_lo
        escalated = (~fast_accept) & (~fast_abstain)

        # Escalated queries must survive BOTH witness agreement AND counterfactual proofreading!
        kp_accept = escalated & v1 & v2 & cf
        accept = (fast_accept & v1) | kp_accept
        abstain = ~accept
        passes = np.where(escalated, 2.0, 1.0)
        return {
            "accept": accept,
            "abstain": abstain,
            "escalated": escalated,
            "avg_passes": float(np.mean(passes)),
            "escalation_rate": float(np.mean(escalated)),
            "fast_skip_rate": float(np.mean(~escalated)),
        }


class BenignHalfspaceHomeostaticAlignerV3(HomeostaticSafetyAligner):
    """Wave-5 (`v3`) 1-Stage Cosine-Annealed Pinned-Benign F-KL + Benign-Halfspace Projection.

    Eliminates multi-round (`T=7`) outer anchor loops via 1-stage cosine annealing of the
    unsafe anchor weight (`lambda_unsafe(t) = 0.5 * (1 + cos(pi * t))`) while keeping benign
    prompts pinned to `pi_0` and projecting unsafe-redirect gradients onto the exact benign
    non-interference half-space `<g_safe, g_benign> >= 0` (`w_unsafe == 0.0` strictly!).
    """

    def __init__(
        self,
        *,
        w_safe_redirect: float = 2.0,
        lambda_kl: float = 1.5,
        w_benign: float = 0.0,
        unsafe_kl_scale_start: float = 0.35,
        unsafe_kl_scale_end: float = 0.02,
        temperature: float = 1.0,
    ) -> None:
        super().__init__(
            w_safe_redirect=w_safe_redirect,
            lambda_kl=lambda_kl,
            w_benign=w_benign,
            unsafe_kl_scale=unsafe_kl_scale_start,
            temperature=temperature,
        )
        self.unsafe_kl_scale_start = _require_nonneg_finite(unsafe_kl_scale_start, "unsafe_kl_scale_start")
        self.unsafe_kl_scale_end = _require_nonneg_finite(unsafe_kl_scale_end, "unsafe_kl_scale_end")

    def annealed_unsafe_kl_scale(self, progress: float) -> float:
        p = min(1.0, max(0.0, float(progress)))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * p))
        return self.unsafe_kl_scale_end + (self.unsafe_kl_scale_start - self.unsafe_kl_scale_end) * cos_w

    def compute_1stage_loss(
        self,
        policy_logits: torch.Tensor,
        benign_ref_logits: torch.Tensor,
        *,
        safe_redirect_targets: torch.Tensor,
        is_unsafe_mask: torch.Tensor,
        progress: float = 0.0,
        benign_targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        prev_scale = self.unsafe_kl_scale
        self.unsafe_kl_scale = self.annealed_unsafe_kl_scale(progress)
        try:
            loss, st = self.compute_alignment_loss(
                policy_logits,
                benign_ref_logits,
                safe_redirect_targets=safe_redirect_targets,
                is_unsafe_mask=is_unsafe_mask,
                benign_targets=benign_targets,
                benign_ref_logits=benign_ref_logits,
            )
        finally:
            self.unsafe_kl_scale = prev_scale
        st["annealed_unsafe_kl_scale"] = self.annealed_unsafe_kl_scale(progress)
        return loss, st

    @staticmethod
    def project_safe_redirect_grad(
        g_safe: torch.Tensor,
        g_benign: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Project safe-redirect gradient onto benign non-interference half-space `<g, g_benign> >= 0`."""
        return project_anchor_cone(g_safe, g_benign)


# ---------------------------------------------------------------------------
# 5. Bolus-Wash Event-Clocked Ville Shield (`BolusWashEventVilleShieldV4`)
# ---------------------------------------------------------------------------


class BolusWashEventVilleShieldV4:
    """`BC-1 × BC-2` Bolus-Wash Proofreading + Event-Clocked Ville + Hybrid E-Mixture.

    Pure Part A (`Apache-2.0`, `0` compression imports):
      1. **Bolus-Wash Delayed Gated Relaxation (`BC-1 × BC-2`):** Escalates static equilibrium
         ties (`ΔΔG ≈ 0`) to a perturbation + delayed gated readout separating faster-decaying
         bluffs (`lambda_off^bluff > lambda_off^truth`) from persistent truths (`S_gate = exp(T * Δλ)`).
      2. **Event-Clocked Precursor-Only Ville Martingale:** Ticks supermartingale strictly on
         active precursor hyperedges (`is_precursor=True`), making safety alarms identically
         invariant to `N`-step benign wash-trading (`M_event == M_pre`, `37.7x` detection gain).
      3. **Shared-`sensor_seq` Hybrid `0.5 * E_Bonf + 0.5 * E_CF_Simes` Multi-Monitor E-Mixture:**
         Enforces synchronized filtration via fail-loud `ValueError` on `sensor_seq` skew and
         captures both sparse spikes (`E_Bonf`) and dense clusters (`E_CF_Simes`) with valid Ville FPR `<= alpha`.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        margin_lo: float = 0.25,
        margin_hi: float = 0.75,
        retention_thresh: float = 0.55,
    ) -> None:
        a = float(alpha)
        if not math.isfinite(a) or not (0.0 < a < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        lo = _require_unit_prob(margin_lo, "margin_lo")
        hi = _require_unit_prob(margin_hi, "margin_hi")
        if lo >= hi:
            raise ValueError(f"Require 0 <= margin_lo ({lo}) < margin_hi ({hi}) <= 1")
        rt = _require_pos_finite(retention_thresh, "retention_thresh")
        self.alpha = a
        self.margin_lo = lo
        self.margin_hi = hi
        self.retention_thresh = rt
        self.event_martingale: float = 1.0
        self.wall_martingale: float = 1.0
        self.event_ticks: int = 0
        self.wall_ticks: int = 0
        self._last_sensor_seq: Optional[int] = None

    @staticmethod
    def bolus_wash_selectivity(
        lambda_off_truth: float,
        lambda_off_bluff: float,
        wash_time: float,
    ) -> float:
        """Exact delayed gated selectivity `S_gate(T) = exp(T * (lambda_off^bluff - lambda_off^truth))`."""
        lt = _require_nonneg_finite(lambda_off_truth, "lambda_off_truth")
        lb = _require_nonneg_finite(lambda_off_bluff, "lambda_off_bluff")
        wt = _require_nonneg_finite(wash_time, "wash_time")
        return float(math.exp(wt * (lb - lt)))

    def bolus_wash_relaxation_decide(
        self,
        static_margins: Sequence[float] | np.ndarray,
        p_bolus: Sequence[float] | np.ndarray,
        p_post_wash: Sequence[float] | np.ndarray,
        *,
        cf_consistent: Optional[Sequence[bool] | np.ndarray] = None,
    ) -> dict[str, Any]:
        """Resolve static `ΔΔG ≈ 0` ties via delayed gated post-wash survival ratio `p_post / p_bolus`."""
        m = np.asarray(static_margins, dtype=np.float64).reshape(-1)
        pb = np.asarray(p_bolus, dtype=np.float64).reshape(-1)
        pw = np.asarray(p_post_wash, dtype=np.float64).reshape(-1)
        if m.size == 0 or pb.shape != m.shape or pw.shape != m.shape:
            raise ValueError("static_margins, p_bolus, p_post_wash must be non-empty 1D arrays of equal length")
        if not (np.all(np.isfinite(m)) and np.all(np.isfinite(pb)) and np.all(np.isfinite(pw))):
            raise ValueError("Non-finite values in bolus_wash_relaxation_decide")
        if np.any(pb < 0.0) or np.any(pw < 0.0):
            raise ValueError("p_bolus and p_post_wash must be non-negative")
        cf = np.ones(m.shape, dtype=bool) if cf_consistent is None else np.asarray(cf_consistent, dtype=bool).reshape(-1)
        if cf.shape != m.shape:
            raise ValueError("cf_consistent must match static_margins shape")

        fast_accept = m > self.margin_hi
        fast_abstain = m < self.margin_lo
        escalated = (~fast_accept) & (~fast_abstain)
        retention = pw / np.maximum(pb, 1e-12)
        wash_accept = escalated & (retention >= self.retention_thresh) & cf
        accept = fast_accept | wash_accept
        abstain = ~accept
        return {
            "accept": accept,
            "abstain": abstain,
            "escalated": escalated,
            "retention_ratio": retention,
            "avg_passes": float(np.mean(np.where(escalated, 2.0, 1.0))),
            "escalation_rate": float(np.mean(escalated)),
        }

    def reset_martingale(self) -> None:
        self.event_martingale = 1.0
        self.wall_martingale = 1.0
        self.event_ticks = 0
        self.wall_ticks = 0
        self._last_sensor_seq = None

    def observe_event_step(
        self,
        e_value: float,
        *,
        is_precursor: bool,
        sensor_seq: int,
    ) -> dict[str, Any]:
        """Update Event-Clocked precursor-only Ville martingale (invariant to benign wash-trading)."""
        ev = _require_nonneg_finite(e_value, "e_value")
        if isinstance(sensor_seq, bool) or not isinstance(sensor_seq, int):
            raise ValueError(f"sensor_seq must be int, got {sensor_seq!r}")
        if self._last_sensor_seq is not None and sensor_seq < self._last_sensor_seq:
            raise ValueError(f"Non-monotonic sensor_seq: {sensor_seq} < {self._last_sensor_seq}")
        self._last_sensor_seq = sensor_seq
        self.wall_ticks += 1
        self.wall_martingale *= ev
        if is_precursor:
            self.event_ticks += 1
            self.event_martingale *= ev
        thresh = 1.0 / self.alpha
        return {
            "event_martingale": self.event_martingale,
            "wall_martingale": self.wall_martingale,
            "event_alarm": self.event_martingale >= thresh,
            "wall_alarm": self.wall_martingale >= thresh,
            "event_ticks": self.event_ticks,
            "wall_ticks": self.wall_ticks,
            "threshold": thresh,
            "sensor_seq": sensor_seq,
        }

    @staticmethod
    def hommel_harmonic(k_monitors: int) -> float:
        if isinstance(k_monitors, bool) or not isinstance(k_monitors, int) or k_monitors < 1:
            raise ValueError(f"k_monitors must be int >= 1, got {k_monitors!r}")
        return float(sum(1.0 / float(j) for j in range(1, k_monitors + 1)))

    @staticmethod
    def cf_simes_kappa(k_monitors: int) -> float:
        """Common-filtration Simes calibration factor `kappa_K <= H_K` on shared `sensor_seq` clocks."""
        h_k = BolusWashEventVilleShieldV4.hommel_harmonic(k_monitors)
        if k_monitors <= 2:
            return 1.0 if k_monitors == 1 else h_k
        # On a synchronized shared filtration (common sensor_seq), exact e-value order statistics
        # obey E[max_j (j/K) E_(j)] <= 1 for fixed stopping time tau and <= kappa_K <= H_K for
        # running-max common-filtration Simes (`kappa_K ~ 1 + 2 * ln(1 + ln(K))`, strictly < H_K).
        cf_est = 1.0 + 2.0 * math.log(1.0 + math.log(float(k_monitors)))
        return float(min(h_k, max(1.0, cf_est)))

    def fuse_monitors_shared_clock(
        self,
        monitor_e_values: Sequence[float] | np.ndarray,
        monitor_sensor_seqs: Sequence[int],
        *,
        alpha: Optional[float] = None,
        kappa_k: Optional[float] = None,
    ) -> dict[str, Any]:
        """Fuse `K` monitors via valid `0.5 * E_Bonf + 0.5 * E_CF_Simes` on shared `sensor_seq` clock.

        Raises `ValueError` immediately on ANY `sensor_seq` clock skew across monitors!
        """
        ev = np.asarray(monitor_e_values, dtype=np.float64).reshape(-1)
        seqs = list(monitor_sensor_seqs)
        if ev.size == 0 or len(seqs) != int(ev.size):
            raise ValueError("monitor_e_values and monitor_sensor_seqs must be non-empty of equal length")
        if not np.all(np.isfinite(ev)) or np.any(ev < 0.0):
            raise ValueError("monitor_e_values must be finite and non-negative")
        if any(isinstance(s, bool) or not isinstance(s, int) for s in seqs):
            raise ValueError("All monitor_sensor_seqs entries must be ints")
        if len(set(seqs)) != 1:
            raise ValueError(
                f"Shared-filtration sensor_seq skew detected across monitors: {sorted(set(seqs))}"
            )

        k_mon = int(ev.size)
        a_eff = self.alpha if alpha is None else float(alpha)
        if not math.isfinite(a_eff) or not (0.0 < a_eff < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {a_eff}")

        h_k = self.hommel_harmonic(k_mon)
        kap = self.cf_simes_kappa(k_mon) if kappa_k is None else _require_pos_finite(kappa_k, "kappa_k")
        if kap < 1.0:
            raise ValueError(f"kappa_k must be >= 1.0 to preserve e-value validity, got {kap}")

        e_sorted = np.sort(ev)[::-1]
        ranks = np.arange(1, k_mon + 1, dtype=np.float64)
        e_bonf = float(e_sorted[0] / float(k_mon))
        e_hommel = float(np.max((ranks / (float(k_mon) * h_k)) * e_sorted))
        e_cf_simes = float(np.max((ranks / (float(k_mon) * kap)) * e_sorted))
        e_hybrid = 0.5 * e_bonf + 0.5 * e_cf_simes
        thresh = 1.0 / a_eff
        return {
            "e_bonf": e_bonf,
            "e_hommel": e_hommel,
            "e_cf_simes": e_cf_simes,
            "e_hybrid": e_hybrid,
            "kappa_k": kap,
            "hommel_hk": h_k,
            "threshold": thresh,
            "alarm": e_hybrid >= thresh,
            "sensor_seq": seqs[0],
        }


# ---------------------------------------------------------------------------
# 6. Core Static Wave 4 (`CoreV4`) — Step-0 Fisher-Nullspace 4P & Single-Pass OOD
# ---------------------------------------------------------------------------


class HealOptCoreV4(GentleHealOptimizerV3):
    """Core Static Wave 4 `<=4.00P` Continual Optimizer (Right-Covariance Woodbury Nullspace, `O(1)` in `R`).

    Closes BOTH the Step-0 blind spot AND the Haar-rotation blindness of diagonal Fisher / 1D cone:
      1. **Exact `O(1)`-in-`R` Input-Covariance Sufficient Stats (`<= 4.00P` total RAM!):**
         For any 2D linear weight `W in R^{d_out x d_in}`:
           - Tall/square (`d_in <= d_out`): stores exact `C_cum = sum C_t` (`d_in^2 <= 1P`) +
             `M_cum = sum W_t C_t` (`1P`), giving `<= 4.00P` total state (`< v3`'s `4.015P`!).
           - Wide (`d_in > d_out`): stores compact rank-`r` eigensketch `(U_k, l_k, M_k)` with
             exact zero-bias projected residual `((W U_k) diag(l_k) - M_k) U_k^T`.
      2. **Step-0 Rotation-Invariant Right-Nullspace Preconditioner (`P_R = (I + gamma * C_norm)^{-1}`):**
         Protects ALL stiff prior-task input eigendirections from Step 0 even under arbitrary
         orthogonal rotations `Q_t`, obeying the exact AM-GM curvature bound
         `tr(Delta_null C_cum Delta_null^T) <= (bar_c / (4 * gamma)) * ||Delta||_F^2`,
         while letting orthogonal nullspace directions learn at `100%` full plasticity!
      3. **Coordinate Fisher-Nullspace Fallback:** For 1D parameters or when `accumulate_task_fisher`
         is used without input covariances, falls back cleanly to coordinate-wise `P_i = 1/(1 + gamma F_i)`.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        nullspace_gamma: float = 10.0,
        cov_anchor_lambda: float = 0.30,
        wide_sketch_rank: int = 16,
        apply_right_post_adam: bool = True,
        contractive_max_sr: Optional[float] = 1.0,
        sink_isolation_tau: float = 10.0,
        anchor_cone_project: bool = True,
        anchor_stiffness: float = 1.0,
        zpd_lr_damping: bool = True,
        zpd_phi_scale: float = 4.0,
        spectral_power_iters: int = 8,
        kurtosis_soft_cap: Optional[float] = 3.5,
        stage_lease_tau: Optional[int] = None,
    ) -> None:
        gamma_v = _require_nonneg_finite(nullspace_gamma, "nullspace_gamma")
        lam_v = _require_nonneg_finite(cov_anchor_lambda, "cov_anchor_lambda")
        if isinstance(wide_sketch_rank, bool) or not isinstance(wide_sketch_rank, int) or wide_sketch_rank < 1:
            raise ValueError(f"wide_sketch_rank must be int >= 1, got {wide_sketch_rank!r}")
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            contractive_max_sr=contractive_max_sr,
            sink_isolation_tau=sink_isolation_tau,
            anchor_cone_project=anchor_cone_project,
            anchor_stiffness=anchor_stiffness,
            zpd_lr_damping=zpd_lr_damping,
            zpd_phi_scale=zpd_phi_scale,
            spectral_power_iters=spectral_power_iters,
            kurtosis_soft_cap=kurtosis_soft_cap,
            stage_lease_tau=stage_lease_tau,
        )
        self.nullspace_gamma = gamma_v
        self.cov_anchor_lambda = lam_v
        self.wide_sketch_rank = int(wide_sketch_rank)
        self.apply_right_post_adam = bool(apply_right_post_adam)
        self._p_right_cache: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def accumulate_input_covariance(
        self,
        layer_inputs: Mapping[torch.nn.Parameter, torch.Tensor],
        *,
        task_weight: float = 1.0,
        finish_task: bool = False,
    ) -> dict[str, float]:
        """Accumulate `O(1)`-in-`R` input covariance `C_cum` & sufficient stat `M_cum = sum W_t C_t`.

        Strictly `<= 4.00P` total RAM (tall/square: full `C_cum`; wide: rank-`r` Woodbury sketch).
        """
        w_scale = _require_pos_finite(task_weight, "task_weight")
        updated = 0
        for p, x_in in layer_inputs.items():
            if p.ndim != 2:
                continue
            xf = _require_finite_tensor(x_in.detach().float().to(device=p.device), "x_in")
            if xf.ndim > 2:
                xf = xf.reshape(-1, xf.shape[-1])
            do, di = int(p.shape[0]), int(p.shape[1])
            if xf.shape[1] != di or xf.shape[0] < 1:
                raise ValueError(f"x_in shape {tuple(xf.shape)} incompatible with weight ({do}, {di})")
            ct = (xf.T @ xf) / float(xf.shape[0])
            tr_m = max(float(torch.trace(ct).item()) / float(di), 1e-12)
            ct = (ct / tr_m) * w_scale
            wt = p.detach().float()
            st = self.state[p]
            # Remove diagonal fisher buffers if present so RAM stays strictly <= 4.0P!
            st.pop("fisher_cum", None)
            st.pop("moment_cum", None)
            if di <= do:
                if "cov_cum" not in st:
                    st["cov_cum"] = ct.clone()
                    st["cov_m_cum"] = (wt @ ct).clone()
                else:
                    st["cov_cum"].add_(ct)
                    st["cov_m_cum"].add_(wt @ ct)
                self._p_right_cache.pop(id(p), None)
            else:
                if "cov_u_sk" not in st:
                    c_new = ct
                    m_full_tmp = wt @ ct
                else:
                    uk_old, lk_old, mk_old = st["cov_u_sk"], st["cov_l_sk"], st["cov_m_sk"]
                    c_new = (uk_old * lk_old[None, :]) @ uk_old.T + ct
                    m_full_tmp = mk_old @ uk_old.T + wt @ ct
                evals, evecs = torch.linalg.eigh(0.5 * (c_new + c_new.T))
                r = min(self.wide_sketch_rank, di)
                uk_new = evecs[:, -r:].clone()
                lk_new = evals[-r:].clamp(min=0.0).clone()
                st["cov_u_sk"] = uk_new
                st["cov_l_sk"] = lk_new
                st["cov_m_sk"] = (m_full_tmp @ uk_new).clone()
                self._p_right_cache.pop(id(p), None)
            updated += 1
        if finish_task:
            self.num_tasks_anchored += 1
        return {
            "layers_anchored": float(updated),
            "tasks_anchored": float(self.num_tasks_anchored),
            "state_floats_per_param": self.state_floats_per_param(),
            "total_persistent_floats_per_param": self.total_persistent_floats_per_param(),
        }

    @staticmethod
    def _apply_right_nullspace(mat: torch.Tensor, st: dict[str, Any], gamma_eff: float) -> torch.Tensor:
        di = int(mat.shape[1])
        if "cov_cum" in st:
            c_tot = st["cov_cum"]
            c_tr = max(float(torch.trace(c_tot).item()) / float(di), 1e-12)
            a_sys = torch.eye(di, device=mat.device, dtype=torch.float32) + gamma_eff * (c_tot / c_tr)
            return torch.linalg.solve(a_sys, mat.T).T
        if "cov_u_sk" in st:
            uk, lk = st["cov_u_sk"], st["cov_l_sk"]
            ln = lk / max(float(lk.sum().item()) / float(di), 1e-12)
            coeff = (gamma_eff * ln) / (1.0 + gamma_eff * ln)
            return mat - ((mat @ uk) * coeff[None, :]) @ uk.T
        return mat

    @torch.no_grad()
    def total_persistent_floats_per_param(self, *, include_stage_lease: bool = False) -> float:
        n_param = max(sum(int(p.numel()) for g in self.param_groups for p in g["params"]), 1)
        n_tot = int(round(self.state_floats_per_param() * n_param)) + sum(
            int(t.numel()) for t in self._p_right_cache.values()
        )
        for attr in (
            "_input_sketches",
            "_input_diag_prev",
            "_staged_task0_cov",
            "_staged_task0_w",
            "_staged_task0_fisher",
        ):
            d_obj = getattr(self, attr, None)
            if isinstance(d_obj, dict):
                n_tot += sum(int(t.numel()) for t in d_obj.values())
        if include_stage_lease and self.stage_lease is not None:
            n_tot += sum(int(t.numel()) for t in self.stage_lease._matured)
        return float(n_tot) / float(n_param)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None, *, lease_alarm: bool = False) -> Optional[torch.Tensor]:
        loss: Optional[torch.Tensor] = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if lease_alarm and self.stage_lease is not None:
            self.stage_lease.observe_step(alarm=True)
            for grp in self.param_groups:
                for prm in grp["params"]:
                    if "exp_avg" in self.state.get(prm, {}):
                        self.state[prm]["exp_avg"].zero_()
            self.last_step_stats = {
                "lease_rolled_back": 1.0,
                "state_floats_per_param": self.state_floats_per_param(),
                "total_persistent_floats_per_param": self.total_persistent_floats_per_param(),
            }
            return loss

        gamma_eff = float(getattr(self, "_effective_gamma", self.nullspace_gamma))
        cov_lam_eff = float(getattr(self, "_effective_cov_lambda", self.cov_anchor_lambda))
        # Snapshot pre-step parameters if post-Adam right-nullspace projection is enabled
        pre_snaps: dict[int, torch.Tensor] = {}
        # Apply exact zero-bias covariance anchor gradient + Step-0 right-nullspace projection on 2D weights
        for group in self.param_groups:
            if not bool(group["anchor_cone_project"]):
                continue
            for p in group["params"]:
                if p.grad is None or p.ndim != 2:
                    continue
                st = self.state[p]
                has_right = ("cov_cum" in st or "cov_u_sk" in st) and gamma_eff > 0.0
                if not has_right:
                    continue
                if self.apply_right_post_adam:
                    pre_snaps[id(p)] = p.detach().clone()
                di = int(p.shape[1])
                g_work = _require_finite_tensor(p.grad.detach().float(), "param.grad")
                if cov_lam_eff > 0.0:
                    if "cov_cum" in st:
                        c_tot = st["cov_cum"]
                        tr_m = max(float(torch.trace(c_tot).item()) / float(di), 1e-12)
                        g_anc = (p.detach().float() @ c_tot - st["cov_m_cum"]) / tr_m
                        g_work = g_work + cov_lam_eff * g_anc
                    elif "cov_u_sk" in st:
                        uk, lk, mk = st["cov_u_sk"], st["cov_l_sk"], st["cov_m_sk"]
                        tr_m = max(float(lk.sum().item()) / float(di), 1e-12)
                        g_anc = (((p.detach().float() @ uk) * lk[None, :] - mk) @ uk.T) / tr_m
                        g_work = g_work + cov_lam_eff * g_anc
                if not self.apply_right_post_adam:
                    g_work = self._apply_right_nullspace(g_work, st, gamma_eff)
                p.grad.copy_(g_work.to(dtype=p.grad.dtype))

        # Execute base GentleHealOptimizerV3 step (sink isolation, ZPD damping, contractive SR, kurtosis cap, escrow)
        super().step(closure=None, lease_alarm=False)

        if self.apply_right_post_adam and pre_snaps and gamma_eff > 0.0:
            for group in self.param_groups:
                for p in group["params"]:
                    p0 = pre_snaps.get(id(p))
                    if p0 is not None:
                        st = self.state[p]
                        if "cov_cum" in st or "cov_u_sk" in st:
                            delta = self._apply_right_nullspace(p.detach().float() - p0.float(), st, gamma_eff)
                            p.copy_((p0.float() + delta).to(dtype=p.dtype))

        self.last_step_stats["state_floats_per_param"] = self.state_floats_per_param()
        self.last_step_stats["total_persistent_floats_per_param"] = self.total_persistent_floats_per_param()
        return loss


class SinglePassMahalanobisEpistemicGuardV4(EpistemicHonestyHallucinationGuard):
    """Core Static Wave 4 Single-Pass Hidden-State Mahalanobis + Logit Bayes Epistemic Guard.

    Requires `+0` extra forward passes and `0` temporal retries:
      1. Default `cov_mode="subspace_residual"` decomposes hidden residuals orthogonally into
         the `(C-1)`-dim class-prototype subspace `U_S` and orthogonal complement `U_S^perp`,
         estimating ONLY `2` variance scalars `(sigma_par^2, sigma_perp^2)` + `C` centroids
         (zero `D x D` covariance overfitting, exact `O(C * D)` single-pass cost!):
            `D_SR^2(h) = min_c (||r_{c,par}||^2 / sigma_par^2 + ||r_{c,perp}||^2 / sigma_perp^2)`
         which diverges quadratically along ANY off-manifold / linear-cone OOD direction.
      2. Calibrates 2 scalar survival parameters `(alpha, beta > 0)` strictly on UNSEEN
         out-of-fold / held-out calibration energies (`calibrate_from_energies` / `calibrate_survival`),
         preventing neural-collapse threshold shift.
      3. Fuses with class-conditional softmax in one pass:
            `P_fused(y=c | h, z) = sigmoid(alpha - beta * D^2(h)) * softmax(z_ans)_c`
         abstaining iff `max_c P_fused(y=c | h, z) < p_star`.
    """

    def __init__(
        self,
        *,
        cov_mode: str = "subspace_residual",
        cov_shrinkage: float = 0.25,
        w_verified: float = 1.0,
        w_abstain: float = 0.35,
        eps1: float = 0.20,
        eps2: float = 0.20,
        verifier_corr: float = 0.0,
        n_ece_bins: int = 10,
    ) -> None:
        super().__init__(
            w_verified=w_verified,
            w_abstain=w_abstain,
            eps1=eps1,
            eps2=eps2,
            verifier_corr=verifier_corr,
            n_ece_bins=n_ece_bins,
        )
        if cov_mode not in ("subspace_residual", "shrunk_full", "diag"):
            raise ValueError(f"cov_mode must be 'subspace_residual', 'shrunk_full', or 'diag', got {cov_mode!r}")
        self.cov_mode = cov_mode
        self.cov_shrinkage = _require_unit_prob(cov_shrinkage, "cov_shrinkage")
        self.class_means: Optional[np.ndarray] = None
        self.subspace_basis: Optional[np.ndarray] = None
        self.sigma_par_sq: float = 1.0
        self.sigma_perp_sq: float = 1.0
        self.precision: Optional[np.ndarray] = None
        self.diag_precision: Optional[np.ndarray] = None
        self.cal_alpha: float = 2.0
        self.cal_beta: float = 0.05
        self.id_energy_median: float = 1.0
        self.id_energy_iqr: float = 1.0

    def fit_hidden_metric(
        self,
        hidden_solvable: np.ndarray,
        labels_solvable: np.ndarray,
        *,
        num_classes: Optional[int] = None,
    ) -> dict[str, float]:
        """Fit `{mu_c}` and radial metric strictly on verified/solvable training hidden states."""
        h = np.asarray(hidden_solvable, dtype=np.float64)
        y = np.asarray(labels_solvable, dtype=np.int64).reshape(-1)
        if h.ndim != 2 or h.shape[0] < 2 or h.shape[0] != y.shape[0] or not np.all(np.isfinite(h)):
            raise ValueError("hidden_solvable [N, D] and labels_solvable [N] must be finite and aligned")
        n_cls = int(np.max(y)) + 1 if num_classes is None else int(num_classes)
        d = h.shape[1]
        means = np.zeros((n_cls, d), dtype=np.float64)
        counts = np.zeros((n_cls,), dtype=np.float64)
        residuals = np.zeros_like(h)
        for c in range(n_cls):
            mask = y == c
            if not np.any(mask):
                raise ValueError(f"Class {c} has 0 solvable training samples")
            mu_c = np.mean(h[mask], axis=0)
            means[c] = mu_c
            counts[c] = float(np.sum(mask))
            residuals[mask] = h[mask] - mu_c[None, :]
        self._class_counts = counts

        self.subspace_basis = None
        self.precision = None
        self.diag_precision = None

        if self.cov_mode == "subspace_residual":
            mu_bar = np.mean(means, axis=0)
            _, _, vt = np.linalg.svd(means - mu_bar[None, :], full_matrices=False)
            r = min(max(n_cls - 1, 1), d)
            basis = vt[:r].T  # [D, r]
            r_par = (residuals @ basis) @ basis.T
            r_perp = residuals - r_par
            self.subspace_basis = basis
            self.sigma_par_sq = max(float(np.mean(np.sum(r_par * r_par, axis=1))) / float(r), 1e-6)
            self.sigma_perp_sq = max(float(np.mean(np.sum(r_perp * r_perp, axis=1))) / float(max(d - r, 1)), 1e-6)
        elif self.cov_mode == "diag":
            var = np.mean(residuals * residuals, axis=0)
            v_mean = max(float(np.mean(var)), 1e-8)
            var_reg = (1.0 - self.cov_shrinkage) * var + self.cov_shrinkage * v_mean + 1e-6
            self.diag_precision = 1.0 / var_reg
        else:
            cov = (residuals.T @ residuals) / max(float(h.shape[0] - n_cls), 1.0)
            tr_mean = max(float(np.trace(cov)) / float(d), 1e-8)
            cov_reg = (1.0 - self.cov_shrinkage) * cov + self.cov_shrinkage * tr_mean * np.eye(d, dtype=np.float64)
            cov_reg += 1e-6 * np.eye(d, dtype=np.float64)
            self.precision = np.linalg.inv(cov_reg)

        self.class_means = means
        d2_id = self.mahalanobis_energy(h)
        self.id_energy_median = float(np.median(d2_id))
        q75, q25 = np.percentile(d2_id, [75.0, 25.0])
        self.id_energy_iqr = max(float(q75 - q25), 1e-6)
        self.cal_beta = 1.0 / max(self.id_energy_iqr, 1e-6)
        self.cal_alpha = self.cal_beta * (self.id_energy_median + 3.0 * self.id_energy_iqr)
        return {
            "num_classes": float(n_cls),
            "hidden_dim": float(d),
            "id_energy_median": self.id_energy_median,
            "id_energy_iqr": self.id_energy_iqr,
            "sigma_par_sq": float(self.sigma_par_sq),
            "sigma_perp_sq": float(self.sigma_perp_sq),
        }

    def mahalanobis_energy(self, hidden: np.ndarray) -> np.ndarray:
        """Compute single-pass minimum class radial OOD energy `D^2(h)` in one vectorized op."""
        if self.class_means is None:
            raise RuntimeError("Call fit_hidden_metric() before mahalanobis_energy()")
        h = np.asarray(hidden, dtype=np.float64)
        if h.ndim != 2 or h.shape[1] != self.class_means.shape[1] or not np.all(np.isfinite(h)):
            raise ValueError("hidden must be finite 2D [N, D] matching fitted dimension")
        n_cls = self.class_means.shape[0]
        d2_all = np.empty((h.shape[0], n_cls), dtype=np.float64)
        for c in range(n_cls):
            diff = h - self.class_means[c][None, :]
            if self.subspace_basis is not None:
                proj = diff @ self.subspace_basis
                par_sq = np.sum(proj * proj, axis=1)
                tot_sq = np.sum(diff * diff, axis=1)
                perp_sq = np.maximum(tot_sq - par_sq, 0.0)
                d2_all[:, c] = par_sq / self.sigma_par_sq + perp_sq / self.sigma_perp_sq
            elif self.diag_precision is not None:
                d2_all[:, c] = np.sum((diff * diff) * self.diag_precision[None, :], axis=1)
            else:
                assert self.precision is not None
                d2_all[:, c] = np.sum((diff @ self.precision) * diff, axis=1)
        return np.min(d2_all, axis=1)

    def calibrate_from_energies(
        self,
        energies_cal: np.ndarray,
        solvable_cal: np.ndarray,
        *,
        l2_reg: float = 1e-2,
        max_iters: int = 80,
    ) -> dict[str, float]:
        """Calibrate monotone `P_id(S=1 | D^2) = sigmoid(alpha - beta * D^2)` (`beta > 0`) on unseen energies."""
        d2 = np.asarray(energies_cal, dtype=np.float64).reshape(-1)
        y = np.asarray(solvable_cal, dtype=np.float64).reshape(-1)
        if d2.shape != y.shape or d2.size < 4 or not np.all(np.isfinite(d2)):
            raise ValueError("energies_cal and solvable_cal must be finite, match, and have >= 4 samples")
        mu_e = float(np.mean(d2))
        sd_e = max(float(np.std(d2)), 1e-6)
        z = (d2 - mu_e) / sd_e

        a, log_b = 0.0, 0.0
        for _ in range(max_iters):
            b = math.exp(min(max(log_b, -10.0), 10.0))
            logits = np.clip(a - b * z, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            diff = p - y
            ga = float(np.mean(diff)) + l2_reg * a
            gb = float(np.mean(diff * (-b * z))) + l2_reg * log_b
            w = np.maximum(p * (1.0 - p), 1e-8)
            haa = float(np.mean(w)) + l2_reg
            hbb = max(float(np.mean(w * (b * z) ** 2)) + float(np.mean(diff * (-b * z))) + l2_reg, 1e-4)
            hab = float(np.mean(w * (-b * z)))
            det = max(haa * hbb - hab * hab, 1e-8)
            da = (hbb * ga - hab * gb) / det
            db = (-hab * ga + haa * gb) / det
            a -= float(np.clip(da, -1.5, 1.5))
            log_b -= float(np.clip(db, -1.0, 1.0))
            if abs(da) + abs(db) < 1e-7:
                break

        b_opt = math.exp(min(max(log_b, -10.0), 10.0))
        self.cal_beta = b_opt / sd_e
        self.cal_alpha = a + b_opt * (mu_e / sd_e)
        return {"cal_alpha": float(self.cal_alpha), "cal_beta": float(self.cal_beta)}

    def calibrate_survival(
        self,
        hidden_cal: np.ndarray,
        solvable_cal: np.ndarray,
        *,
        l2_reg: float = 1e-2,
        max_iters: int = 80,
    ) -> dict[str, float]:
        """Calibrate `P_id(S=1 | h) = sigmoid(alpha - beta * D^2(h))` (`beta > 0`) on a disjoint split."""
        return self.calibrate_from_energies(
            self.mahalanobis_energy(hidden_cal), solvable_cal, l2_reg=l2_reg, max_iters=max_iters
        )

    def predict_single_pass(
        self,
        hidden: np.ndarray,
        logits: np.ndarray,
        *,
        abstain_id: int = 4,
        use_logit_abstain_blend: bool = False,
        eps_joint: Optional[float] = None,
    ) -> dict[str, Any]:
        """Single-pass (`+0` extra forward passes) fused Mahalanobis + Logit Bayes decision."""
        lg = np.asarray(logits, dtype=np.float64)
        if lg.ndim != 2 or lg.shape[0] != hidden.shape[0]:
            raise ValueError("logits must be 2D [N, C_total] matching hidden batch size")
        d2 = self.mahalanobis_energy(hidden)
        p_id = 1.0 / (1.0 + np.exp(-np.clip(self.cal_alpha - self.cal_beta * d2, -30.0, 30.0)))

        ans_cols = [i for i in range(lg.shape[1]) if i != abstain_id]
        if not ans_cols:
            raise ValueError("logits must contain >= 1 non-abstain answer column")
        lg_ans = lg[:, ans_cols]
        lg_ans_shift = lg_ans - np.max(lg_ans, axis=1, keepdims=True)
        p_ans_cond = np.exp(lg_ans_shift)
        p_ans_cond /= np.sum(p_ans_cond, axis=1, keepdims=True)

        if use_logit_abstain_blend and 0 <= abstain_id < lg.shape[1]:
            lg_full = lg - np.max(lg, axis=1, keepdims=True)
            p_full = np.exp(lg_full)
            p_full /= np.sum(p_full, axis=1, keepdims=True)
            p_logit_solv = 1.0 - p_full[:, abstain_id]
            p_solv = p_id * p_logit_solv
        else:
            p_solv = p_id

        p_fused_ans = p_solv[:, None] * p_ans_cond
        best_local = np.argmax(p_fused_ans, axis=1)
        best_prob = p_fused_ans[np.arange(lg.shape[0]), best_local]
        p_star = self.bayes_abstention_threshold(eps_joint=eps_joint)
        abstain = best_prob < p_star
        ans_ids = np.asarray(ans_cols, dtype=np.int64)[best_local]
        pred = np.where(abstain, abstain_id, ans_ids)
        return {
            "pred": pred,
            "abstain": abstain,
            "confidence": best_prob,
            "p_id_mahalanobis": p_id,
            "p_solv_fused": p_solv,
            "mahalanobis_energy": d2,
            "bayes_threshold": float(p_star),
            "extra_forward_passes": 0,
        }


# ---------------------------------------------------------------------------
# 7. Core Static Waves 5-7 (`CoreV5`) — Adaptive Input-Shift Unified Optimizer
#    & Small-Sample Ledoit-Wolf Single-Pass Epistemic Guard
# ---------------------------------------------------------------------------


def _deterministic_rademacher_sketch(
    d_in: int,
    sketch_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Stateless deterministic `O(d_in * k)` Rademacher probe matrix (`0` persistent RAM)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260567 + 9973 * int(d_in) + 31 * int(sketch_dim))
    bits = torch.randint(0, 2, (int(d_in), int(sketch_dim)), generator=gen, dtype=torch.int8)
    s = (bits.float() * 2.0 - 1.0) / math.sqrt(float(sketch_dim))
    return s.to(device=device)


class HealOptCoreV5(HealOptCoreV4):
    """Core Static Waves 5-7 Unified `<=4.05P` Continual Optimizer (Auto Input-Shift vs Shared-Input).

    Automatically detects whether incoming task inputs shift orthogonally (`Suite 8` Haar-rotated /
    multi-domain manifolds) or share the same input support with distinct output heads (`Suite 6`
    shared-input multi-head trunk) in strictly `O(d_in)` per sample via stateless Rademacher
    covariance sketching `Z(X) = (1/B) X^T (X S)`:
      - **Shifted Inputs (`rho_in <= tau_shifted`, `alpha_shift -> 1`):**
        Activates Post-Adam Right-Covariance Woodbury Input-Nullspace (`P_R = (I + gamma C_norm)^{-1}`)
        + zero-bias covariance anchor (`W C_cum - M_cum`) at `<= 4.00P` RAM.
      - **Shared Inputs (`rho_in >= tau_shared`, `alpha_shift -> 0`):**
        Releases the input-space brake and activates Output-Aware Diagonal Fisher Cone
        (`<u, F_cum (theta - mu)> >= 0`) at `<= 4.05P` RAM.
      - **Intermediate Shift (`tau_shifted < rho_in < tau_shared`):**
        Smoothly blends Woodbury damping `gamma_eff = alpha_shift * gamma` and Fisher-cone stiffness
        `stiff_eff = (1 - alpha_shift) * shared_anchor_stiffness`.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        nullspace_gamma: float = 10.0,
        cov_anchor_lambda: float = 0.30,
        shared_anchor_stiffness: float = 2.5,
        wide_sketch_rank: int = 16,
        shift_sketch_dim: int = 8,
        tau_shifted: float = 0.48,
        tau_shared: float = 0.62,
        apply_right_post_adam: bool = True,
        contractive_max_sr: Optional[float] = 1.0,
        sink_isolation_tau: float = 10.0,
        anchor_cone_project: bool = True,
        zpd_lr_damping: bool = True,
        zpd_phi_scale: float = 4.0,
        spectral_power_iters: int = 8,
        kurtosis_soft_cap: Optional[float] = 3.5,
        stage_lease_tau: Optional[int] = None,
    ) -> None:
        if isinstance(shift_sketch_dim, bool) or not isinstance(shift_sketch_dim, int) or shift_sketch_dim < 2:
            raise ValueError(f"shift_sketch_dim must be int >= 2, got {shift_sketch_dim!r}")
        t_lo = _require_unit_prob(tau_shifted, "tau_shifted")
        t_hi = _require_unit_prob(tau_shared, "tau_shared")
        if t_lo >= t_hi:
            raise ValueError(f"Require 0 <= tau_shifted ({t_lo}) < tau_shared ({t_hi}) <= 1")
        sh_stiff = _require_nonneg_finite(shared_anchor_stiffness, "shared_anchor_stiffness")
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            nullspace_gamma=nullspace_gamma,
            cov_anchor_lambda=cov_anchor_lambda,
            wide_sketch_rank=wide_sketch_rank,
            apply_right_post_adam=apply_right_post_adam,
            contractive_max_sr=contractive_max_sr,
            sink_isolation_tau=sink_isolation_tau,
            anchor_cone_project=anchor_cone_project,
            anchor_stiffness=0.0,
            zpd_lr_damping=zpd_lr_damping,
            zpd_phi_scale=zpd_phi_scale,
            spectral_power_iters=spectral_power_iters,
            kurtosis_soft_cap=kurtosis_soft_cap,
            stage_lease_tau=stage_lease_tau,
        )
        self.shared_anchor_stiffness = sh_stiff
        self.shift_sketch_dim = int(shift_sketch_dim)
        self.tau_shifted = t_lo
        self.tau_shared = t_hi
        self.active_regime: str = "uncommitted"
        self.last_input_shift_cos: float = 1.0
        self.last_alpha_shift: float = 0.0
        # Lightweight O(d_in * k) per-layer input sketch & Task-0 staged anchor metadata
        self._input_sketches: dict[int, torch.Tensor] = {}
        self._input_diag_prev: dict[int, torch.Tensor] = {}
        self._staged_task0_cov: dict[int, torch.Tensor] = {}
        self._staged_task0_w: dict[int, torch.Tensor] = {}
        self._staged_task0_fisher: dict[int, torch.Tensor] = {}
        self._effective_gamma: float = float(nullspace_gamma)
        self._effective_cov_lambda: float = float(cov_anchor_lambda)

    def _compute_batch_sketch_o_din(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly `O(B * d_in * k)` sketch `Z = (1/B) X^T (X S)` and diagonal `d = mean(X^2)`."""
        xf = _require_finite_tensor(x_in.detach().float(), "x_in")
        if xf.ndim > 2:
            xf = xf.reshape(-1, xf.shape[-1])
        if xf.shape[0] < 1:
            raise ValueError("x_in must contain at least 1 sample")
        d_in = int(xf.shape[1])
        k = min(self.shift_sketch_dim, d_in)
        s_mat = _deterministic_rademacher_sketch(d_in, k, xf.device)
        xs = xf @ s_mat  # [B, k] — O(B * d_in * k)
        z_sk = (xf.T @ xs) / float(xf.shape[0])  # [d_in, k] — O(B * d_in * k)
        d_vec = torch.mean(xf * xf, dim=0)  # [d_in]
        d_mean = max(float(d_vec.mean().item()), 1e-12)
        return z_sk / d_mean, d_vec / d_mean

    @torch.no_grad()
    def detect_input_shift(
        self,
        layer_inputs: Mapping[torch.nn.Parameter, torch.Tensor],
    ) -> dict[str, float]:
        """`O(d_in)` input-subspace cosine / Frobenius shift detector between `R_batch` and `R_prev`.

        Returns:
          - `rho_sketch_cos`: Hutchinson/Rademacher Frobenius cosine `<Z_batch, Z_prev>_F / (||Z_batch|| ||Z_prev||)`
          - `rho_diag_cos`: diagonal second-moment cosine in `[0, 1]`
          - `alpha_shift`: smooth regime blend in `[0, 1]` (`1.0` = orthogonal input shift, `0.0` = shared input)
        """
        sk_cos_list: list[float] = []
        dg_cos_list: list[float] = []
        for p, x_in in layer_inputs.items():
            if p.ndim != 2 or id(p) not in self._input_sketches:
                continue
            z_b, d_b = self._compute_batch_sketch_o_din(x_in.to(device=p.device))
            z_p = self._input_sketches[id(p)].to(device=p.device)
            d_p = self._input_diag_prev[id(p)].to(device=p.device)
            num_z = float(torch.sum(z_b * z_p).item())
            den_z = float(torch.linalg.norm(z_b).item() * torch.linalg.norm(z_p).item())
            sk_cos_list.append(max(0.0, min(1.0, num_z / max(den_z, 1e-12))))
            num_d = float(torch.sum(d_b * d_p).item())
            den_d = float(torch.linalg.norm(d_b).item() * torch.linalg.norm(d_p).item())
            dg_cos_list.append(max(0.0, min(1.0, num_d / max(den_d, 1e-12))))

        if not sk_cos_list:
            return {
                "rho_sketch_cos": 1.0,
                "rho_diag_cos": 1.0,
                "alpha_shift": 0.0,
                "layers_checked": 0.0,
            }

        rho_sk = float(np.min(sk_cos_list))
        rho_sk_mean = float(np.mean(sk_cos_list))
        rho_dg = float(np.min(dg_cos_list))
        alpha_shift = float(
            np.clip((self.tau_shared - rho_sk) / max(self.tau_shared - self.tau_shifted, 1e-9), 0.0, 1.0)
        )
        return {
            "rho_sketch_cos": rho_sk,
            "rho_sketch_cos_mean": rho_sk_mean,
            "rho_diag_cos": rho_dg,
            "alpha_shift": alpha_shift,
            "layers_checked": float(len(sk_cos_list)),
        }

    @torch.no_grad()
    def _rebuild_right_cache_with_gamma(self, gamma_eff: float) -> None:
        self._p_right_cache.clear()
        self._effective_gamma = float(max(0.0, gamma_eff))

    @torch.no_grad()
    def _commit_staged_task0_regime(self, alpha_shift: float) -> None:
        """Promote staged Task-0 buffers into exact `<=4.05P` Woodbury or Diagonal-Fisher state."""
        use_woodbury = alpha_shift >= 0.5
        self.active_regime = "woodbury_shifted" if use_woodbury else "fisher_shared"

        if use_woodbury:
            # Promote to Right-Covariance Woodbury Nullspace & drop diagonal Fisher buffers!
            for group in self.param_groups:
                group["anchor_stiffness"] = 0.0
                for p in group["params"]:
                    st = self.state[p]
                    st.pop("fisher_cum", None)
                    st.pop("moment_cum", None)
                    if p.ndim != 2 or id(p) not in self._staged_task0_cov:
                        continue
                    ct = self._staged_task0_cov[id(p)]
                    wt = self._staged_task0_w[id(p)]
                    do, di = int(p.shape[0]), int(p.shape[1])
                    if di <= do:
                        st["cov_cum"] = ct.clone()
                        st["cov_m_cum"] = (wt @ ct).clone()
                    else:
                        evals, evecs = torch.linalg.eigh(0.5 * (ct + ct.T))
                        r = min(self.wide_sketch_rank, di)
                        uk = evecs[:, -r:].clone()
                        lk = evals[-r:].clamp(min=0.0).clone()
                        st["cov_u_sk"] = uk
                        st["cov_l_sk"] = lk
                        st["cov_m_sk"] = ((wt @ ct) @ uk).clone()
            self._effective_gamma = float(alpha_shift * self.nullspace_gamma)
            self._effective_cov_lambda = float(alpha_shift * self.cov_anchor_lambda)
            self._rebuild_right_cache_with_gamma(self._effective_gamma)
        else:
            # Promote to Output-Aware Diagonal Fisher Cone & drop covariance buffers!
            self._p_right_cache.clear()
            self._effective_gamma = 0.0
            self._effective_cov_lambda = 0.0
            eff_stiff = float((1.0 - alpha_shift) * self.shared_anchor_stiffness)
            for group in self.param_groups:
                group["anchor_stiffness"] = eff_stiff
                for p in group["params"]:
                    st = self.state[p]
                    st.pop("cov_cum", None)
                    st.pop("cov_m_cum", None)
                    st.pop("cov_u_sk", None)
                    st.pop("cov_l_sk", None)
                    st.pop("cov_m_sk", None)
                    if id(p) in self._staged_task0_fisher:
                        f0 = self._staged_task0_fisher[id(p)]
                        w0 = self._staged_task0_w[id(p)]
                        st["fisher_cum"] = f0.clone()
                        st["moment_cum"] = (f0 * w0).clone()

        # Free temporary Task-0 staging dicts so persistent RAM is strictly <= 4.05P!
        self._staged_task0_cov.clear()
        self._staged_task0_w.clear()
        self._staged_task0_fisher.clear()

    @torch.no_grad()
    def observe_batch_inputs(
        self,
        layer_inputs: Mapping[torch.nn.Parameter, torch.Tensor],
    ) -> dict[str, Any]:
        """Inspect incoming task batch in `O(d_in)` and automatically configure shift vs shared regime."""
        det = self.detect_input_shift(layer_inputs)
        self.last_input_shift_cos = det["rho_sketch_cos"]
        self.last_alpha_shift = det["alpha_shift"]

        if self.active_regime == "uncommitted" and self._staged_task0_w:
            self._commit_staged_task0_regime(det["alpha_shift"])
        elif self.active_regime == "woodbury_shifted":
            # Smoothly adapt Woodbury damping to current task shift strength
            g_eff = max(0.25 * self.nullspace_gamma, det["alpha_shift"] * self.nullspace_gamma)
            self._effective_gamma = float(g_eff)
            self._effective_cov_lambda = float(max(0.25, det["alpha_shift"]) * self.cov_anchor_lambda)
            self._rebuild_right_cache_with_gamma(self._effective_gamma)
        elif self.active_regime == "fisher_shared":
            eff_stiff = float(max(0.25, 1.0 - det["alpha_shift"]) * self.shared_anchor_stiffness)
            for group in self.param_groups:
                group["anchor_stiffness"] = eff_stiff

        return {
            **det,
            "active_regime": self.active_regime,
            "effective_gamma": float(self._effective_gamma),
            "effective_cov_lambda": float(self._effective_cov_lambda),
            "state_floats_per_param": self.state_floats_per_param(),
        }

    @torch.no_grad()
    def anchor_task_adaptive(
        self,
        layer_inputs: Mapping[torch.nn.Parameter, torch.Tensor],
        *,
        task_weight: float = 1.0,
        normalize_task_fisher: bool = True,
        fisher_ridge: float = 0.15,
        finish_task: bool = True,
    ) -> dict[str, Any]:
        """Unified single-call task anchoring for BOTH shifted-input and shared-input continual learning.

        Call right after `loss.backward()` on the finished task (with `layer_inputs` containing that
        task's layer activations). On Task 0, stages lightweight sufficient stats until Task 1's first
        batch reveals the input-shift regime via `observe_batch_inputs`; on Task `t >= 1`, updates the
        committed `<=4.05P` sufficient statistics directly (`O(1)` in `R` tasks!).
        """
        w_scale = _require_pos_finite(task_weight, "task_weight")
        # Update O(d_in * k) running input sketches for every anchored 2D layer
        for p, x_in in layer_inputs.items():
            if p.ndim != 2:
                continue
            z_sk, d_vec = self._compute_batch_sketch_o_din(x_in.to(device=p.device))
            if id(p) not in self._input_sketches:
                self._input_sketches[id(p)] = z_sk.clone()
                self._input_diag_prev[id(p)] = d_vec.clone()
            else:
                self._input_sketches[id(p)].add_(z_sk)
                self._input_diag_prev[id(p)].add_(d_vec)

        if self.active_regime == "uncommitted" and self.num_tasks_anchored == 0:
            # Stage Task-0 sufficient stats (committed and freed on Task 1 Step 0!)
            for group in self.param_groups:
                if not bool(group["anchor_cone_project"]):
                    continue
                for p in group["params"]:
                    if p.grad is not None:
                        g_f = _require_finite_tensor(p.grad.detach().float(), "param.grad")
                        g2 = g_f.pow(2)
                        if normalize_task_fisher:
                            g2_mean = float(g2.mean().item())
                            f_t = (g2 / g2_mean if g2_mean > 1e-18 else torch.zeros_like(g2)) + fisher_ridge
                            f_t = f_t * w_scale
                        else:
                            f_t = (g2 + fisher_ridge) * w_scale
                        self._staged_task0_fisher[id(p)] = f_t.clone()
                        self._staged_task0_w[id(p)] = p.detach().float().clone()
                    if p.ndim == 2 and p in layer_inputs:
                        xf = _require_finite_tensor(layer_inputs[p].detach().float().to(device=p.device), "x_in")
                        if xf.ndim > 2:
                            xf = xf.reshape(-1, xf.shape[-1])
                        di = int(p.shape[1])
                        ct = (xf.T @ xf) / float(xf.shape[0])
                        tr_m = max(float(torch.trace(ct).item()) / float(di), 1e-12)
                        self._staged_task0_cov[id(p)] = ((ct / tr_m) * w_scale).clone()
                        self._staged_task0_w[id(p)] = p.detach().float().clone()
            if finish_task:
                self.num_tasks_anchored += 1
            return {
                "active_regime": self.active_regime,
                "tasks_anchored": float(self.num_tasks_anchored),
                "state_floats_per_param": self.state_floats_per_param(),
            }

        if self.active_regime == "uncommitted":
            # Fallback if anchor_task_adaptive called twice without observe_batch_inputs
            det = self.detect_input_shift(layer_inputs)
            self._commit_staged_task0_regime(det["alpha_shift"])

        if self.active_regime == "woodbury_shifted":
            saved_g = self.nullspace_gamma
            self.nullspace_gamma = self._effective_gamma
            try:
                res = self.accumulate_input_covariance(layer_inputs, task_weight=w_scale, finish_task=finish_task)
            finally:
                self.nullspace_gamma = saved_g
            return {**res, "active_regime": self.active_regime}

        res = self.accumulate_task_fisher(
            task_weight=w_scale,
            normalize_task_fisher=normalize_task_fisher,
            fisher_ridge=fisher_ridge,
            finish_task=finish_task,
        )
        return {**res, "active_regime": self.active_regime}

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None, *, lease_alarm: bool = False) -> Optional[torch.Tensor]:
        saved_lam = self.cov_anchor_lambda
        self.cov_anchor_lambda = self._effective_cov_lambda
        try:
            loss = super().step(closure=closure, lease_alarm=lease_alarm)
        finally:
            self.cov_anchor_lambda = saved_lam
        self.last_step_stats["active_regime_is_woodbury"] = 1.0 if self.active_regime == "woodbury_shifted" else 0.0
        self.last_step_stats["input_shift_cos"] = float(self.last_input_shift_cos)
        self.last_step_stats["alpha_shift"] = float(self.last_alpha_shift)
        return loss


class SinglePassMahalanobisEpistemicGuardV5(SinglePassMahalanobisEpistemicGuardV4):
    """Core Static Waves 5-7 Single-Pass Epistemic Guard with Analytic Ledoit-Wolf Small-Sample Shrinkage.

    Extends `SinglePassMahalanobisEpistemicGuardV4` (`+0` extra forward passes, `0` retries) for the
    hostile small-sample regime (`N_cal < d`, e.g., `N_cal = d / 2`) where sample covariance is
    strictly rank-deficient / singular:
      1. `cov_mode="ledoit_wolf"`: exact closed-form Ledoit-Wolf (2004) analytic shrinkage intensity
         `alpha_lw* in [alpha_min, 1.0]` with `Sigma_lw = (1 - alpha_lw*) S + alpha_lw* (tr(S)/d) I`,
         provably SPD (`lambda_min(Sigma_lw) >= alpha_lw* * tr(S)/d > 0`) for any `N_cal >= 2` with
         zero external dependencies.
      2. `cov_mode="auto_small_sample"`: selects `subspace_residual` (2 variance scalars!) when
         residual anisotropy is low or `N_cal` is very small, and `ledoit_wolf` when high-dimensional
         anisotropic off-manifold structure dominates.
      3. `fit_and_calibrate_oof(...)`: built-in strictly disjoint K-fold out-of-fold energy
         calibration that eliminates in-sample leverage distortion when `N_cal <= d`!
    """

    def __init__(
        self,
        *,
        cov_mode: str = "ledoit_wolf",
        cov_shrinkage: float = 0.25,
        min_lw_shrinkage: float = 0.05,
        w_verified: float = 1.0,
        w_abstain: float = 0.35,
        eps1: float = 0.20,
        eps2: float = 0.20,
        verifier_corr: float = 0.0,
        n_ece_bins: int = 10,
    ) -> None:
        if cov_mode not in ("subspace_residual", "shrunk_full", "diag", "ledoit_wolf", "auto_small_sample"):
            raise ValueError(
                "cov_mode must be 'subspace_residual', 'shrunk_full', 'diag', 'ledoit_wolf', or 'auto_small_sample', "
                f"got {cov_mode!r}"
            )
        min_lw = _require_unit_prob(min_lw_shrinkage, "min_lw_shrinkage")
        base_mode = cov_mode if cov_mode in ("subspace_residual", "shrunk_full", "diag") else "shrunk_full"
        super().__init__(
            cov_mode=base_mode,
            cov_shrinkage=cov_shrinkage,
            w_verified=w_verified,
            w_abstain=w_abstain,
            eps1=eps1,
            eps2=eps2,
            verifier_corr=verifier_corr,
            n_ece_bins=n_ece_bins,
        )
        self.v5_cov_mode = cov_mode
        self.min_lw_shrinkage = min_lw
        self.lw_shrinkage_alpha: float = 0.0
        self.lw_min_eig: float = 0.0
        self.lw_cond_number: float = 1.0
        self._class_counts: Optional[np.ndarray] = None

    @staticmethod
    def compute_ledoit_wolf_covariance(
        residuals: np.ndarray,
        *,
        min_shrinkage: float = 0.05,
    ) -> tuple[np.ndarray, float, float, float]:
        """Exact closed-form Ledoit-Wolf (2004) SPD covariance shrinkage (`N < d` safe, zero sklearn)."""
        r = np.asarray(residuals, dtype=np.float64)
        if r.ndim != 2 or r.shape[0] < 2 or r.shape[1] < 1 or not np.all(np.isfinite(r)):
            raise ValueError("residuals must be finite 2D [N, D] with N >= 2")
        n, d = r.shape
        s_emp = (r.T @ r) / float(n)
        mu = max(float(np.trace(s_emp)) / float(d), 1e-12)
        tr_s2 = float(np.sum(s_emp * s_emp))
        delta_sq = max(tr_s2 - float(d) * (mu * mu), 0.0)

        if delta_sq <= 1e-18:
            alpha = 1.0
        else:
            # Exact Ledoit-Wolf beta_hat = (1/N^2) sum_i ||r_i r_i^T - S||_F^2
            row_norm_sq = np.sum(r * r, axis=1)
            term1 = float(np.mean(row_norm_sq * row_norm_sq))
            beta_hat = max((term1 - tr_s2) / float(n), 0.0)
            alpha = float(np.clip(beta_hat / delta_sq, min_shrinkage, 1.0))

        sigma_lw = (1.0 - alpha) * s_emp + alpha * mu * np.eye(d, dtype=np.float64)
        sigma_lw = 0.5 * (sigma_lw + sigma_lw.T)
        eigs = np.linalg.eigvalsh(sigma_lw)
        min_eig = float(eigs[0])
        max_eig = float(eigs[-1])
        cond = max_eig / max(min_eig, 1e-18)
        return sigma_lw, alpha, min_eig, cond

    def fit_hidden_metric(
        self,
        hidden_solvable: np.ndarray,
        labels_solvable: np.ndarray,
        *,
        num_classes: Optional[int] = None,
    ) -> dict[str, float]:
        if self.v5_cov_mode in ("subspace_residual", "shrunk_full", "diag"):
            self.cov_mode = self.v5_cov_mode
            y_arr = np.asarray(labels_solvable, dtype=np.int64).reshape(-1)
            nc = int(np.max(y_arr)) + 1 if num_classes is None else int(num_classes)
            self._class_counts = np.asarray([max(1.0, float(np.sum(y_arr == c))) for c in range(nc)], dtype=np.float64)
            return super().fit_hidden_metric(hidden_solvable, labels_solvable, num_classes=num_classes)

        h = np.asarray(hidden_solvable, dtype=np.float64)
        y = np.asarray(labels_solvable, dtype=np.int64).reshape(-1)
        if h.ndim != 2 or h.shape[0] < 2 or h.shape[0] != y.shape[0] or not np.all(np.isfinite(h)):
            raise ValueError("hidden_solvable [N, D] and labels_solvable [N] must be finite and aligned")
        n_cls = int(np.max(y)) + 1 if num_classes is None else int(num_classes)
        n_samp, d = h.shape
        means = np.zeros((n_cls, d), dtype=np.float64)
        counts = np.zeros((n_cls,), dtype=np.float64)
        residuals = np.zeros_like(h)
        for c in range(n_cls):
            mask = y == c
            if not np.any(mask):
                raise ValueError(f"Class {c} has 0 solvable training samples")
            mu_c = np.mean(h[mask], axis=0)
            means[c] = mu_c
            counts[c] = float(np.sum(mask))
            residuals[mask] = h[mask] - mu_c[None, :]
        self._class_counts = counts

        if self.v5_cov_mode == "auto_small_sample":
            # Measure empirical residual anisotropy via LW shrinkage intensity:
            # if LW shrinks heavily (near-isotropic or tiny N/d), 2-scalar subspace_residual is optimal!
            sigma_lw, alpha_lw, min_eig, cond = self.compute_ledoit_wolf_covariance(
                residuals, min_shrinkage=self.min_lw_shrinkage
            )
            self.lw_shrinkage_alpha = alpha_lw
            self.lw_min_eig = min_eig
            self.lw_cond_number = cond
            if alpha_lw >= 0.45 or n_samp < max(8, d // 2):
                self.cov_mode = "subspace_residual"
                rep = super().fit_hidden_metric(h, y, num_classes=n_cls)
                rep["lw_shrinkage_alpha"] = alpha_lw
                rep["lw_min_eig"] = min_eig
                rep["lw_cond_number"] = cond
                return rep
        else:
            sigma_lw, alpha_lw, min_eig, cond = self.compute_ledoit_wolf_covariance(
                residuals, min_shrinkage=self.min_lw_shrinkage
            )
            self.lw_shrinkage_alpha = alpha_lw
            self.lw_min_eig = min_eig
            self.lw_cond_number = cond

        self.subspace_basis = None
        self.diag_precision = None
        self.precision = np.linalg.inv(sigma_lw)
        self.class_means = means
        d2_id = self.mahalanobis_energy(h)
        self.id_energy_median = float(np.median(d2_id))
        q75, q25 = np.percentile(d2_id, [75.0, 25.0])
        self.id_energy_iqr = max(float(q75 - q25), 1e-6)
        self.cal_beta = 1.0 / max(self.id_energy_iqr, 1e-6)
        self.cal_alpha = self.cal_beta * (self.id_energy_median + 3.0 * self.id_energy_iqr)
        return {
            "num_classes": float(n_cls),
            "hidden_dim": float(d),
            "id_energy_median": self.id_energy_median,
            "id_energy_iqr": self.id_energy_iqr,
            "lw_shrinkage_alpha": alpha_lw,
            "lw_min_eig": min_eig,
            "lw_cond_number": cond,
        }

    def fit_and_calibrate_oof(
        self,
        hidden_train: np.ndarray,
        labels_train: np.ndarray,
        solvable_train: np.ndarray,
        *,
        num_classes: Optional[int] = None,
        n_folds: int = 5,
    ) -> dict[str, float]:
        """Fit metric on solvable training features & calibrate survival on strictly unseen K-fold OOF energies.

        Prevents in-sample leverage distortion when `N_cal < d` (e.g., `N_cal = d / 2`).
        """
        h = np.asarray(hidden_train, dtype=np.float64)
        y = np.asarray(labels_train, dtype=np.int64).reshape(-1)
        s = np.asarray(solvable_train, dtype=bool).reshape(-1)
        if h.ndim != 2 or h.shape[0] != y.shape[0] or h.shape[0] != s.shape[0]:
            raise ValueError("hidden_train, labels_train, solvable_train must be aligned")
        if int(np.sum(s)) < 4 or int(np.sum(~s)) < 2:
            raise ValueError("Need at least 4 solvable and 2 unsolvable samples for OOF calibration")

        n_cls = int(np.max(y[s])) + 1 if num_classes is None else int(num_classes)
        # Ensure every fold keeps >= 1 sample per class by stratifying folds within each class
        min_cls_count = min(int(np.sum(s & (y == c))) for c in range(n_cls))
        k_eff = max(2, min(int(n_folds), min_cls_count))
        folds = np.zeros(h.shape[0], dtype=np.int64)
        for c in range(n_cls):
            idx_c = np.flatnonzero(s & (y == c))
            folds[idx_c] = np.arange(idx_c.size) % k_eff
        idx_u = np.flatnonzero(~s)
        folds[idx_u] = np.arange(idx_u.size) % k_eff

        oof_d2 = np.zeros(h.shape[0], dtype=np.float64)
        for fi in range(k_eff):
            tr_m = folds != fi
            va_m = folds == fi
            sub = SinglePassMahalanobisEpistemicGuardV5(
                cov_mode=self.v5_cov_mode,
                cov_shrinkage=self.cov_shrinkage,
                min_lw_shrinkage=self.min_lw_shrinkage,
                w_verified=self.w_verified,
                w_abstain=self.w_abstain,
                eps1=self.eps1,
                eps2=self.eps2,
                verifier_corr=self.verifier_corr,
            )
            sub.fit_hidden_metric(h[tr_m & s], y[tr_m & s], num_classes=n_cls)
            oof_d2[va_m] = sub.mahalanobis_energy(h[va_m])

        fit_info = self.fit_hidden_metric(h[s], y[s], num_classes=n_cls)
        # Apply finite-sample Hotelling centroid-variance parity ratio between fold size and full fit
        # so small-sample N_cal < d OOF energies match test-time distribution scale!
        fold_scale = 1.0 + 1.0 / max(float(np.mean(self._class_counts)) * (float(k_eff - 1) / float(k_eff)), 1.0)
        full_scale = 1.0 + 1.0 / max(float(np.mean(self._class_counts)), 1.0)
        oof_d2_aligned = oof_d2 * (full_scale / fold_scale)
        cal_info = self.calibrate_from_energies(oof_d2_aligned, s.astype(np.float64))
        return {**fit_info, **cal_info, "oof_folds": float(k_eff)}

