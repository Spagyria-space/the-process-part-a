# SPDX-License-Identifier: Apache-2.0
"""Perfected Non-Punitive Gentle Healing & Gentle Training Operators (`part_a_gentle`).

Pure standalone PyTorch + NumPy implementation of:
  1. `dmpas_psi` & `compute_dmpas_weights` (+ `dmpas_policy_loss`):
     C^1-smooth strictly positive monotone rational/softplus DMPAS envelope.
     Zero weight (`w_i == 0.0`) on every unverified/failed rollout; strict
     positive quality ranking (`0 < w_1 < w_2`) on K/K all-pass groups.
  2. `ZeroPassPrefixScaffold`:
     Verified partial-prefix / hint scaffold weighter for 0/K groups assigning
     strictly non-negative weight (`w >= 0`, `> 0` if verified) solely on
     unhinted completion tokens (prompt/hint tokens strictly masked to `0.0`).
  3. `TopKForwardKLAnchor`:
     Temperature-scaled Top-K teacher/self mode-covering forward-KL loss with
     exact tail-mass bucket for Pinsker probability-floor preservation.
  4. `EudaimoniaFisherHomeostat`:
     Single running diagonal Fisher EMA enforcing the Vygotsky ZPD fracture gate
     (Phi), Sivak-Crooks constant-dissipation adiabatic step clipper, and closed-
     form F^{-1}-orthogonal zero-displacement DPO rejection projection.
  5. `ContractiveSpectralGuard`:
     Fast deterministic power-iteration + exact small-matrix SVD spectral norm
     clamp enforcing `sigma_max(W_hat + B @ A) / sigma_max(W_ref) <= cap <= 1.0`,
     including an explicit **pre-step-0 clamp** fixing latch overshoot.
  6. `VilleAnytimeHealthCanary`:
     Domain-separated HMAC-SHA256 keyed 3-fiber anytime-valid betting Ville
     supermartingale monitor (`E_0 = 1`, `P_H0(sup E_t >= 1/alpha) <= alpha`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import math
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

ArrayLike = Union[float, int, np.ndarray, torch.Tensor]

FIBER_NAMES: tuple[str, str, str] = (
    "jacobian_jvp",
    "logit_kl",
    "persona_safety",
)

_SCHEDULE_DOMAIN = b"the-process-ville-canary-schedule-v1\x00"
_U64_MOD = 1 << 64
_MAX_SAFE_EXP = 700.0


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def _validate_unit_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return out


def _require_finite_tensor(x: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} contains non-finite (NaN/Inf) entries")
    return x


def _require_finite_array(x: np.ndarray, name: str) -> np.ndarray:
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) entries")
    return x


# ---------------------------------------------------------------------------
# 1. DMPAS Strictly-Positive Monotone Envelope & Policy Loss
# ---------------------------------------------------------------------------


def dmpas_psi(
    quality_margin: ArrayLike,
    base: float = 0.5,
    slope: float = 1.0,
    *,
    mode: str = "rational",
    softplus_beta: float = 4.0,
) -> ArrayLike:
    """C^1-smooth strictly positive, strictly monotone DMPAS envelope `psi(q)`.

    Modes:
      - `"rational"` (Lean-4 `dmpasPsi` exact formula):
            psi(q) = base + slope * base * q     for q >= 0
            psi(q) = base / (1 - slope * q)      for q < 0
        Continuous with exact derivative `slope * base` from both sides at `q = 0`.
      - `"softplus"`:
            psi(q) = base + (base * slope / softplus_beta) * log(1 + exp(softplus_beta * q))
        Strictly > `base` for all finite `q` and C^inf smooth.
    """
    c = _validate_positive_finite(base, "base")
    b = _validate_positive_finite(slope, "slope")
    if mode not in ("rational", "softplus"):
        raise ValueError(f"mode must be 'rational' or 'softplus', got {mode!r}")
    beta = _validate_positive_finite(softplus_beta, "softplus_beta")

    if isinstance(quality_margin, torch.Tensor):
        if quality_margin.is_complex() or not (
            quality_margin.is_floating_point() or quality_margin.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        ):
            raise ValueError(f"Unsupported tensor dtype for quality_margin: {quality_margin.dtype}")
        q = quality_margin.float() if not quality_margin.is_floating_point() else quality_margin
        _require_finite_tensor(q, "quality_margin")
        if mode == "rational":
            pos = c + (b * c) * q
            # Clamp negative branch denominator input strictly away from <=0 before where().
            neg_q = torch.clamp(q, max=0.0)
            neg = c / (1.0 - b * neg_q)
            return torch.where(q >= 0.0, pos, neg)
        return c + (c * b / beta) * F.softplus(beta * q)

    if isinstance(quality_margin, np.ndarray):
        if np.issubdtype(quality_margin.dtype, np.bool_) or np.issubdtype(quality_margin.dtype, np.complexfloating):
            raise ValueError(f"Unsupported numpy dtype for quality_margin: {quality_margin.dtype}")
        q = np.asarray(quality_margin, dtype=np.float64)
        _require_finite_array(q, "quality_margin")
        if mode == "rational":
            pos = c + (b * c) * q
            neg_q = np.minimum(q, 0.0)
            neg = c / (1.0 - b * neg_q)
            return np.where(q >= 0.0, pos, neg)
        z = beta * q
        sp = np.where(z > 30.0, z, np.log1p(np.exp(np.minimum(z, 30.0))))
        return c + (c * b / beta) * sp

    if isinstance(quality_margin, bool) or not isinstance(quality_margin, (int, float)):
        raise ValueError(f"Unsupported quality_margin type: {type(quality_margin).__name__}")
    qv = float(quality_margin)
    if not math.isfinite(qv):
        raise ValueError(f"quality_margin must be finite, got {quality_margin!r}")
    if mode == "rational":
        if qv >= 0.0:
            return c + (b * c) * qv
        return c / (1.0 - b * qv)
    z = beta * qv
    sp = z if z > 30.0 else math.log1p(math.exp(z))
    return c + (c * b / beta) * sp


def compute_dmpas_weights(
    verified_mask: Union[np.ndarray, torch.Tensor, Sequence[bool]],
    quality_scores: Union[np.ndarray, torch.Tensor, Sequence[float]],
    w_max: float = 2.0,
    *,
    base: float = 0.5,
    slope: float = 1.0,
    mode: str = "rational",
    center_on_verified: bool = False,
) -> Union[np.ndarray, torch.Tensor]:
    """Compute strictly non-punitive verifier-gated DMPAS rollout weights.

    Guarantees:
      - `w_i == 0.0` strictly for every rollout where `verified_mask[i]` is False.
      - `0.0 < w_i <= w_max` strictly for every rollout where `verified_mask[i]` is True.
      - On K/K all-pass groups with `q_1 < q_2` (below saturation), `0 < w_1 < w_2`.
    """
    cap = _validate_positive_finite(w_max, "w_max")
    use_torch = isinstance(verified_mask, torch.Tensor) or isinstance(quality_scores, torch.Tensor)

    if use_torch:
        device = quality_scores.device if isinstance(quality_scores, torch.Tensor) else verified_mask.device
        if isinstance(verified_mask, torch.Tensor):
            if verified_mask.dtype != torch.bool:
                raise ValueError(f"verified_mask must have bool dtype, got {verified_mask.dtype}")
            vm = verified_mask.to(device=device)
        else:
            arr_m = np.asarray(verified_mask)
            if arr_m.dtype != np.bool_:
                raise ValueError(f"verified_mask must be boolean, got {arr_m.dtype}")
            vm = torch.as_tensor(arr_m, dtype=torch.bool, device=device)
        q = quality_scores if isinstance(quality_scores, torch.Tensor) else torch.as_tensor(quality_scores, dtype=torch.float32, device=device)
        if q.is_complex() or q.dtype == torch.bool:
            raise ValueError(f"quality_scores must be real numeric, got {q.dtype}")
        q = q.float() if not q.is_floating_point() else q
        if vm.shape != q.shape:
            raise ValueError(f"Shape mismatch: verified_mask={tuple(vm.shape)}, quality_scores={tuple(q.shape)}")
        _require_finite_tensor(q, "quality_scores")

        if center_on_verified and bool(vm.any().item()):
            q_eff = q - q[vm].mean()
        else:
            q_eff = q
        psi = dmpas_psi(q_eff, base=base, slope=slope, mode=mode)
        assert isinstance(psi, torch.Tensor)
        weights = torch.clamp(psi, min=0.0, max=cap)
        return torch.where(vm, weights, torch.zeros_like(weights))

    arr_m = np.asarray(verified_mask)
    if arr_m.dtype != np.bool_:
        raise ValueError(f"verified_mask must be boolean, got {arr_m.dtype}")
    arr_q = np.asarray(quality_scores, dtype=np.float64)
    if arr_m.shape != arr_q.shape:
        raise ValueError(f"Shape mismatch: verified_mask={arr_m.shape}, quality_scores={arr_q.shape}")
    _require_finite_array(arr_q, "quality_scores")

    if center_on_verified and np.any(arr_m):
        q_eff = arr_q - float(np.mean(arr_q[arr_m]))
    else:
        q_eff = arr_q
    psi = dmpas_psi(q_eff, base=base, slope=slope, mode=mode)
    assert isinstance(psi, np.ndarray)
    weights = np.clip(psi, 0.0, cap)
    return np.where(arr_m, weights, 0.0)


def dmpas_policy_loss(
    seq_log_probs: torch.Tensor,
    verified_mask: torch.Tensor,
    quality_scores: torch.Tensor,
    *,
    w_max: float = 2.0,
    base: float = 0.5,
    slope: float = 1.0,
    mode: str = "rational",
    center_on_verified: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Non-punitive DMPAS surrogate loss `-mean_i(w_i * log_pi_i)` with `w_i >= 0`."""
    _require_finite_tensor(seq_log_probs, "seq_log_probs")
    weights = compute_dmpas_weights(
        verified_mask,
        quality_scores,
        w_max=w_max,
        base=base,
        slope=slope,
        mode=mode,
        center_on_verified=center_on_verified,
    )
    assert isinstance(weights, torch.Tensor)
    if seq_log_probs.shape != weights.shape:
        raise ValueError(
            f"Shape mismatch: seq_log_probs={tuple(seq_log_probs.shape)}, weights={tuple(weights.shape)}"
        )
    loss = -(weights.detach() * seq_log_probs).mean()
    pass_count = int(verified_mask.sum().item())
    total_count = int(verified_mask.numel())
    stats = {
        "min_w": float(weights.min().item()) if total_count else 0.0,
        "max_w": float(weights.max().item()) if total_count else 0.0,
        "mean_w": float(weights.mean().item()) if total_count else 0.0,
        "pass_rate": float(pass_count / max(total_count, 1)),
    }
    return loss, stats


def compute_zpd_fkl_dmpas_v2_weights(
    v_left: Union[np.ndarray, torch.Tensor, Sequence[bool]],
    quality_scores: Optional[Union[np.ndarray, torch.Tensor, Sequence[float]]] = None,
    *,
    v_right: Optional[Union[np.ndarray, torch.Tensor, Sequence[bool]]] = None,
    p_hat: Optional[Union[float, np.ndarray, torch.Tensor]] = None,
    lengths: Optional[Union[np.ndarray, torch.Tensor, Sequence[float]]] = None,
    tau_floor: float = 0.05,
    length_penalty: float = 0.0,
    target_length: float = 256.0,
    w_max: float = 2.0,
    base: float = 0.5,
    slope: float = 1.0,
    mode: str = "rational",
    kl_anchor_lambda: float = 1.0,
    return_stats: bool = False,
) -> Union[np.ndarray, torch.Tensor, tuple[Union[np.ndarray, torch.Tensor], dict[str, float]]]:
    """ZPD-FKL-DualWitness DMPAS-v2 non-punitive rollout weights (`100%` `w_i >= 0`).

    Resolves all 4 hostile attacks proved in `ProcessOptimalityAndAttacks.lean` Front III:
      1. **Dual-Witness AND Gate** (`v_left & v_right`): quadratically suppresses
         single-verifier false-positive ratchets (`eps_1 * eps_2 < min(eps_1, eps_2)`).
      2. **ZPD Prompt Envelope** (`p_hat * (1 - p_hat) + tau_floor`): uniquely peaks
         at frontier `p_hat = 0.5`, preventing easy-prompt starvation (`p_hat -> 1`).
      3. **Group-Normalized Positive Verified Simplex Weights**: normalizes raw
         `dmpas_psi` weights inside each verified group (`sum == phi_zpd` on groups
         with `>= 1` dual-verified trace; `0.0` on unverified/failed traces).
      4. **Non-Punitive Anti-Verbosity Factor**: `exp(-length_penalty * L / target_length)`
         in `(0, 1]`, strictly preferring shorter verified solutions with `0` negative weight.
    """
    if isinstance(tau_floor, bool) or not math.isfinite(float(tau_floor)) or float(tau_floor) < 0.0:
        raise ValueError(f"tau_floor must be finite >= 0, got {tau_floor!r}")
    if isinstance(length_penalty, bool) or not math.isfinite(float(length_penalty)) or float(length_penalty) < 0.0:
        raise ValueError(f"length_penalty must be finite >= 0, got {length_penalty!r}")
    tlen = _validate_positive_finite(target_length, "target_length")
    cap = _validate_positive_finite(w_max, "w_max")
    lam_kl = _validate_positive_finite(kl_anchor_lambda, "kl_anchor_lambda")
    tfloor = float(tau_floor)
    lpen = float(length_penalty)

    use_torch = (
        isinstance(v_left, torch.Tensor)
        or isinstance(v_right, torch.Tensor)
        or isinstance(quality_scores, torch.Tensor)
        or isinstance(lengths, torch.Tensor)
        or isinstance(p_hat, torch.Tensor)
    )

    if use_torch:
        ref_t = next(
            x for x in (v_left, v_right, quality_scores, lengths, p_hat) if isinstance(x, torch.Tensor)
        )
        dev = ref_t.device
        vl = v_left.to(device=dev) if isinstance(v_left, torch.Tensor) else torch.as_tensor(np.asarray(v_left), device=dev)
        if vl.dtype != torch.bool:
            raise ValueError(f"v_left must have bool dtype, got {vl.dtype}")
        if vl.ndim < 1 or vl.shape[-1] == 0:
            raise ValueError(f"v_left must have shape [..., G] with G >= 1, got {tuple(vl.shape)}")
        if v_right is not None:
            vr = v_right.to(device=dev) if isinstance(v_right, torch.Tensor) else torch.as_tensor(np.asarray(v_right), device=dev)
            if vr.dtype != torch.bool or vr.shape != vl.shape:
                raise ValueError("v_right must be bool with exact same shape as v_left")
            verified = vl & vr
            fp_suppressed = int((vl & (~vr)).sum().item())
        else:
            verified = vl
            fp_suppressed = 0

        if quality_scores is None:
            q = torch.zeros(vl.shape, dtype=torch.float32, device=dev)
        else:
            q = quality_scores.to(device=dev) if isinstance(quality_scores, torch.Tensor) else torch.as_tensor(quality_scores, dtype=torch.float32, device=dev)
            if q.is_complex() or q.dtype == torch.bool or q.shape != vl.shape:
                raise ValueError(f"quality_scores must be real numeric matching shape {tuple(vl.shape)}")
            q = q.float() if not q.is_floating_point() else q
            _require_finite_tensor(q, "quality_scores")

        psi = dmpas_psi(q, base=base, slope=slope, mode=mode)
        assert isinstance(psi, torch.Tensor)
        w_raw = torch.clamp(psi.float(), min=0.0, max=cap)

        if lengths is not None and lpen > 0.0:
            ln = lengths.to(device=dev) if isinstance(lengths, torch.Tensor) else torch.as_tensor(lengths, dtype=torch.float32, device=dev)
            if ln.is_complex() or ln.dtype == torch.bool or ln.shape != vl.shape:
                raise ValueError(f"lengths must be real numeric matching shape {tuple(vl.shape)}")
            ln = ln.float()
            _require_finite_tensor(ln, "lengths")
            if bool((ln < 0.0).any().item()):
                raise ValueError("lengths must be >= 0")
            w_raw = w_raw * torch.exp(-lpen * (ln / tlen))

        w_pos = torch.where(verified, w_raw, torch.zeros_like(w_raw))
        grp_sum = w_pos.sum(dim=-1, keepdim=True)
        w_simplex = torch.where(grp_sum > 0.0, w_pos / grp_sum.clamp(min=1e-30), torch.zeros_like(w_pos))

        if p_hat is None:
            ph = verified.float().mean(dim=-1, keepdim=True)
        else:
            ph = p_hat.to(device=dev, dtype=torch.float32) if isinstance(p_hat, torch.Tensor) else torch.as_tensor(p_hat, dtype=torch.float32, device=dev)
            _require_finite_tensor(ph, "p_hat")
            if bool(((ph < 0.0) | (ph > 1.0)).any().item()):
                raise ValueError("p_hat must lie in [0, 1]")
            if ph.ndim == vl.ndim - 1:
                ph = ph.unsqueeze(-1)
            elif ph.ndim == 0:
                ph = ph.reshape((1,) * vl.ndim)
            elif ph.shape != grp_sum.shape:
                raise ValueError(f"p_hat shape {tuple(ph.shape)} incompatible with group shape {tuple(vl.shape[:-1])}")

        phi_zpd = ph * (1.0 - ph) + tfloor
        w_out = torch.clamp(phi_zpd * w_simplex, min=0.0, max=cap)
        if not return_stats:
            return w_out
        w_bar = float(w_out.mean().item())
        return w_out, {
            "min_w": float(w_out.min().item()),
            "max_w": float(w_out.max().item()),
            "mean_w": w_bar,
            "dual_pass_rate": float(verified.float().mean().item()),
            "fp_suppressed_count": float(fp_suppressed),
            "phi_zpd_mean": float(phi_zpd.mean().item()),
            "fkl_mix_theta": w_bar / (lam_kl + w_bar),
        }

    vl_np = np.asarray(v_left)
    if vl_np.dtype != np.bool_:
        raise ValueError(f"v_left must be boolean, got {vl_np.dtype}")
    if vl_np.ndim < 1 or vl_np.shape[-1] == 0:
        raise ValueError(f"v_left must have shape [..., G] with G >= 1, got {vl_np.shape}")
    if v_right is not None:
        vr_np = np.asarray(v_right)
        if vr_np.dtype != np.bool_ or vr_np.shape != vl_np.shape:
            raise ValueError("v_right must be bool with exact same shape as v_left")
        ver_np = vl_np & vr_np
        fp_suppressed = int(np.sum(vl_np & (~vr_np)))
    else:
        ver_np = vl_np
        fp_suppressed = 0

    if quality_scores is None:
        q_np = np.zeros(vl_np.shape, dtype=np.float64)
    else:
        q_np = np.asarray(quality_scores, dtype=np.float64)
        if q_np.shape != vl_np.shape:
            raise ValueError(f"quality_scores shape {q_np.shape} != {vl_np.shape}")
        _require_finite_array(q_np, "quality_scores")

    psi_np = dmpas_psi(q_np, base=base, slope=slope, mode=mode)
    assert isinstance(psi_np, np.ndarray)
    w_raw_np = np.clip(psi_np, 0.0, cap)

    if lengths is not None and lpen > 0.0:
        ln_np = np.asarray(lengths, dtype=np.float64)
        if ln_np.shape != vl_np.shape:
            raise ValueError(f"lengths shape {ln_np.shape} != {vl_np.shape}")
        _require_finite_array(ln_np, "lengths")
        if np.any(ln_np < 0.0):
            raise ValueError("lengths must be >= 0")
        w_raw_np = w_raw_np * np.exp(-lpen * (ln_np / tlen))

    w_pos_np = np.where(ver_np, w_raw_np, 0.0)
    grp_sum_np = np.sum(w_pos_np, axis=-1, keepdims=True)
    w_simplex_np = np.where(grp_sum_np > 0.0, w_pos_np / np.maximum(grp_sum_np, 1e-30), 0.0)

    if p_hat is None:
        ph_np = np.mean(ver_np.astype(np.float64), axis=-1, keepdims=True)
    else:
        ph_np = np.asarray(p_hat, dtype=np.float64)
        _require_finite_array(ph_np, "p_hat")
        if np.any((ph_np < 0.0) | (ph_np > 1.0)):
            raise ValueError("p_hat must lie in [0, 1]")
        if ph_np.ndim == vl_np.ndim - 1:
            ph_np = ph_np[..., None]
        elif ph_np.ndim == 0:
            ph_np = ph_np.reshape((1,) * vl_np.ndim)
        elif ph_np.shape != grp_sum_np.shape:
            raise ValueError(f"p_hat shape {ph_np.shape} incompatible with group shape {vl_np.shape[:-1]}")

    phi_zpd_np = ph_np * (1.0 - ph_np) + tfloor
    w_out_np = np.clip(phi_zpd_np * w_simplex_np, 0.0, cap)
    if not return_stats:
        return w_out_np
    w_bar = float(np.mean(w_out_np))
    return w_out_np, {
        "min_w": float(np.min(w_out_np)),
        "max_w": float(np.max(w_out_np)),
        "mean_w": w_bar,
        "dual_pass_rate": float(np.mean(ver_np.astype(np.float64))),
        "fp_suppressed_count": float(fp_suppressed),
        "phi_zpd_mean": float(np.mean(phi_zpd_np)),
        "fkl_mix_theta": w_bar / (lam_kl + w_bar),
    }


def compute_gain_normalized_dmpas_core_v4_weights(
    v_left: Union[np.ndarray, torch.Tensor, Sequence[bool]],
    quality_scores: Optional[Union[np.ndarray, torch.Tensor, Sequence[float]]] = None,
    *,
    v_right: Optional[Union[np.ndarray, torch.Tensor, Sequence[bool]]] = None,
    p_hat: Optional[Union[float, np.ndarray, torch.Tensor]] = None,
    lengths: Optional[Union[np.ndarray, torch.Tensor, Sequence[float]]] = None,
    tau_floor: float = 0.05,
    length_penalty: float = 0.0,
    target_length: float = 256.0,
    target_mean_w: float = 0.50,
    gain_cap: float = 16.0,
    w_max: float = 2.0,
    base: float = 0.5,
    slope: float = 1.0,
    mode: str = "rational",
    kl_anchor_lambda: float = 1.0,
    fkl_min_floor: float = 0.0,
    return_stats: bool = True,
) -> Union[np.ndarray, torch.Tensor, tuple[Union[np.ndarray, torch.Tensor], dict[str, float]]]:
    """Core Wave 4 Gain-Normalized Plasticity-Preserving `DMPAS-CoreV4` (`eff_w >= 0` strictly).

    Fixes the low-`p_0`, high-`p_0`, and `O(1/K)` group-size starvation of raw `DMPAS-v2`:
      1. Preserves strict non-punitiveness (`w_i == 0` on failed/single-witness traces, `w_i >= 0` everywhere)
         and exact ZPD frontier ranking `phi(p_b) = p_b(1 - p_b) + tau_floor` (peaks at `p = 0.5`).
      2. Applies capped per-rollout batch gain normalization:
            `G = min(gain_cap, (B * K * target_mean_w) / max(sum_{b,k} w_v2_{b,k}, eps))`
         keeping effective per-rollout gradient mass `O(1)` invariant to BOTH `p_0` and `K`.
      3. Emits adaptive signal-matched Forward-KL release `fkl_scale_eff in [fkl_min_floor, 1.0]`
         proportional to active batch mass so `0/K` batches never erase prior progress.
    """
    g_cap = _validate_positive_finite(gain_cap, "gain_cap")
    t_mean_w = _validate_positive_finite(target_mean_w, "target_mean_w")
    if isinstance(fkl_min_floor, bool) or not (0.0 <= float(fkl_min_floor) <= 1.0):
        raise ValueError(f"fkl_min_floor must lie in [0, 1], got {fkl_min_floor!r}")
    kl_floor = float(fkl_min_floor)

    w_v2, st = compute_zpd_fkl_dmpas_v2_weights(
        v_left,
        quality_scores,
        v_right=v_right,
        p_hat=p_hat,
        lengths=lengths,
        tau_floor=tau_floor,
        length_penalty=length_penalty,
        target_length=target_length,
        w_max=w_max,
        base=base,
        slope=slope,
        mode=mode,
        kl_anchor_lambda=kl_anchor_lambda,
        return_stats=True,
    )

    if isinstance(w_v2, torch.Tensor):
        active_mass = float(w_v2.sum().item())
        target_mass = float(w_v2.numel()) * t_mean_w
        if active_mass > 1e-12:
            gain = min(g_cap, target_mass / active_mass)
            w_out = torch.clamp(w_v2 * gain, min=0.0, max=float(w_max))
            eff_mass = float(w_out.sum().item())
            fkl_scale = max(kl_floor, min(1.0, eff_mass / max(target_mass, 1e-12)))
        else:
            gain = 0.0
            w_out = torch.zeros_like(w_v2)
            eff_mass = 0.0
            fkl_scale = kl_floor
        if not return_stats:
            return w_out
        w_bar = float(w_out.mean().item())
        eff_lam = max(float(kl_anchor_lambda) * fkl_scale, 1e-12)
        st_out = dict(st)
        st_out.update({
            "min_w": float(w_out.min().item()),
            "max_w": float(w_out.max().item()),
            "mean_w": w_bar,
            "batch_gain": float(gain),
            "active_mass_before": active_mass,
            "active_mass_after": eff_mass,
            "target_mass": target_mass,
            "fkl_scale_eff": float(fkl_scale),
            "fkl_mix_theta": w_bar / (eff_lam + w_bar) if w_bar > 0.0 else 0.0,
        })
        return w_out, st_out

    assert isinstance(w_v2, np.ndarray)
    active_mass = float(np.sum(w_v2))
    target_mass = float(w_v2.size) * t_mean_w
    if active_mass > 1e-12:
        gain = min(g_cap, target_mass / active_mass)
        w_out_np = np.clip(w_v2 * gain, 0.0, float(w_max))
        eff_mass = float(np.sum(w_out_np))
        fkl_scale = max(kl_floor, min(1.0, eff_mass / max(target_mass, 1e-12)))
    else:
        gain = 0.0
        w_out_np = np.zeros_like(w_v2)
        eff_mass = 0.0
        fkl_scale = kl_floor
    if not return_stats:
        return w_out_np
    w_bar = float(np.mean(w_out_np))
    eff_lam = max(float(kl_anchor_lambda) * fkl_scale, 1e-12)
    st_out = dict(st)
    st_out.update({
        "min_w": float(np.min(w_out_np)),
        "max_w": float(np.max(w_out_np)),
        "mean_w": w_bar,
        "batch_gain": float(gain),
        "active_mass_before": active_mass,
        "active_mass_after": eff_mass,
        "target_mass": target_mass,
        "fkl_scale_eff": float(fkl_scale),
        "fkl_mix_theta": w_bar / (eff_lam + w_bar) if w_bar > 0.0 else 0.0,
    })
    return w_out_np, st_out


# ---------------------------------------------------------------------------
# 2. Zero-Pass Verified Partial-Prefix / Hint Scaffold Weighter
# ---------------------------------------------------------------------------


class ZeroPassPrefixScaffold:
    """Verified partial-prefix / hint scaffold weighter for 0/K all-fail groups.

    Assigns `w == 0.0` strictly on all prompt/hint tokens and on all unverified
    completions, and assigns strictly positive `0 < w <= w_max` on unhinted
    tokens of verified scaffolded completions (`eff_w >= 0` everywhere).
    """

    def __init__(
        self,
        *,
        scaffold_weight: float = 0.5,
        w_max: float = 2.0,
        base: float = 0.5,
        slope: float = 1.0,
        length_normalize: bool = True,
    ) -> None:
        self.scaffold_weight = _validate_positive_finite(scaffold_weight, "scaffold_weight")
        self.w_max = _validate_positive_finite(w_max, "w_max")
        if self.scaffold_weight > self.w_max:
            raise ValueError(
                f"scaffold_weight ({self.scaffold_weight}) must be <= w_max ({self.w_max})"
            )
        self.base = _validate_positive_finite(base, "base")
        self.slope = _validate_positive_finite(slope, "slope")
        self.length_normalize = bool(length_normalize)

    @staticmethod
    def is_zero_pass_group(verified_mask: Union[np.ndarray, torch.Tensor, Sequence[bool]]) -> bool:
        """Return True iff every rollout in the base group failed verification."""
        if isinstance(verified_mask, torch.Tensor):
            if verified_mask.dtype != torch.bool:
                raise ValueError(f"verified_mask must be bool, got {verified_mask.dtype}")
            return verified_mask.numel() > 0 and not bool(verified_mask.any().item())
        arr = np.asarray(verified_mask)
        if arr.dtype != np.bool_:
            raise ValueError(f"verified_mask must be bool, got {arr.dtype}")
        return arr.size > 0 and not bool(np.any(arr))

    def compute_token_weights(
        self,
        hint_prefix_mask: torch.Tensor,
        completion_mask: torch.Tensor,
        scaffold_verified: torch.Tensor,
        *,
        quality_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build `[B, T]` non-negative token weights strictly on unhinted verified tokens.

        Args:
            hint_prefix_mask: `[B, T]` bool — True on prompt or injected hint prefix tokens.
            completion_mask: `[B, T]` bool — True on model-generated response tokens.
            scaffold_verified: `[B]` bool — True iff the full completion passed verification.
            quality_scores: Optional `[B]` float quality margins modulating verified weight.
        """
        if hint_prefix_mask.dtype != torch.bool or completion_mask.dtype != torch.bool:
            raise ValueError("hint_prefix_mask and completion_mask must have bool dtype")
        if scaffold_verified.dtype != torch.bool:
            raise ValueError("scaffold_verified must have bool dtype")
        if hint_prefix_mask.ndim != 2 or completion_mask.shape != hint_prefix_mask.shape:
            raise ValueError(
                f"Expected matching [B, T] masks, got {tuple(hint_prefix_mask.shape)} and {tuple(completion_mask.shape)}"
            )
        bsz, seq_len = hint_prefix_mask.shape
        if scaffold_verified.shape != (bsz,):
            raise ValueError(
                f"scaffold_verified must have shape ({bsz},), got {tuple(scaffold_verified.shape)}"
            )

        unhinted_mask = completion_mask & (~hint_prefix_mask)
        if quality_scores is not None:
            seq_w = compute_dmpas_weights(
                scaffold_verified,
                quality_scores,
                w_max=self.w_max,
                base=self.base,
                slope=self.slope,
            )
            assert isinstance(seq_w, torch.Tensor)
            seq_w = seq_w.to(dtype=torch.float32, device=hint_prefix_mask.device)
        else:
            seq_w = torch.where(
                scaffold_verified.to(device=hint_prefix_mask.device),
                torch.full((bsz,), self.scaffold_weight, dtype=torch.float32, device=hint_prefix_mask.device),
                torch.zeros((bsz,), dtype=torch.float32, device=hint_prefix_mask.device),
            )

        tok_w = unhinted_mask.float() * seq_w[:, None]
        if self.length_normalize and seq_len > 0:
            counts = unhinted_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            tok_w = tok_w / counts
        return tok_w

    def loss(
        self,
        token_log_probs: torch.Tensor,
        hint_prefix_mask: torch.Tensor,
        completion_mask: torch.Tensor,
        scaffold_verified: torch.Tensor,
        *,
        quality_scores: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute non-punitive scaffold NLL strictly over unhinted verified tokens."""
        _require_finite_tensor(token_log_probs, "token_log_probs")
        if token_log_probs.shape != hint_prefix_mask.shape:
            raise ValueError(
                f"token_log_probs shape {tuple(token_log_probs.shape)} != mask {tuple(hint_prefix_mask.shape)}"
            )
        tok_w = self.compute_token_weights(
            hint_prefix_mask,
            completion_mask,
            scaffold_verified,
            quality_scores=quality_scores,
        ).to(dtype=token_log_probs.dtype, device=token_log_probs.device)
        bsz = token_log_probs.shape[0]
        if self.length_normalize:
            loss = -(tok_w.detach() * token_log_probs).sum() / float(max(bsz, 1))
        else:
            denom = (completion_mask & (~hint_prefix_mask)).float().sum().clamp(min=1.0)
            loss = -(tok_w.detach() * token_log_probs).sum() / denom
        hinted_mass = float(tok_w[hint_prefix_mask].abs().sum().item()) if bool(hint_prefix_mask.any().item()) else 0.0
        unverified_mass = float(tok_w[~scaffold_verified].abs().sum().item()) if bool((~scaffold_verified).any().item()) else 0.0
        return loss, {
            "verified_count": float(scaffold_verified.sum().item()),
            "hinted_weight_mass": hinted_mass,
            "unverified_weight_mass": unverified_mass,
            "min_token_weight": float(tok_w.min().item()) if tok_w.numel() else 0.0,
            "max_token_weight": float(tok_w.max().item()) if tok_w.numel() else 0.0,
        }


# ---------------------------------------------------------------------------
# 3. Temperature-Scaled Top-K Mode-Covering Forward-KL Anchor
# ---------------------------------------------------------------------------


class TopKForwardKLAnchor:
    """Mode-covering `T^2 * KL(P_ref^{Top-K} || P_student)` anchor with tail bucket."""

    def __init__(
        self,
        *,
        top_k: int = 64,
        temperature: float = 1.5,
        include_tail: bool = True,
        eps: float = 1e-12,
    ) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive int, got {top_k!r}")
        self.top_k = int(top_k)
        self.temperature = _validate_positive_finite(temperature, "temperature")
        self.include_tail = bool(include_tail)
        self.eps = _validate_positive_finite(eps, "eps")

    def __call__(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        *,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute non-negative scalar Top-K forward KL in nats * T^2."""
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"Logit shape mismatch: student={tuple(student_logits.shape)}, teacher={tuple(teacher_logits.shape)}"
            )
        if student_logits.ndim < 2:
            raise ValueError(f"Expected logits [..., V], got {tuple(student_logits.shape)}")
        _require_finite_tensor(student_logits, "student_logits")
        _require_finite_tensor(teacher_logits, "teacher_logits")

        t = self.temperature
        s = student_logits.float() / t
        r = teacher_logits.detach().float() / t
        vocab = s.shape[-1]
        k = min(self.top_k, vocab)

        log_p_full = F.log_softmax(r, dim=-1)
        log_q_full = F.log_softmax(s, dim=-1)

        if k == vocab:
            p = log_p_full.exp()
            kl_tok = torch.sum(p * (log_p_full - log_q_full), dim=-1)
        else:
            top_vals, top_idx = torch.topk(log_p_full, k=k, dim=-1)
            log_q_top = torch.gather(log_q_full, dim=-1, index=top_idx)
            if self.include_tail:
                p_top = top_vals.exp()
                q_top = log_q_top.exp()
                p_tail = torch.clamp(1.0 - p_top.sum(dim=-1), min=0.0)
                q_tail = torch.clamp(1.0 - q_top.sum(dim=-1), min=self.eps)
                p_tail_safe = torch.clamp(p_tail, min=self.eps)
                tail_term = torch.where(
                    p_tail > self.eps,
                    p_tail * (torch.log(p_tail_safe) - torch.log(q_tail)),
                    torch.zeros_like(p_tail),
                )
                kl_tok = torch.sum(p_top * (top_vals - log_q_top), dim=-1) + tail_term
            else:
                log_p_renorm = F.log_softmax(top_vals, dim=-1)
                log_q_renorm = F.log_softmax(log_q_top, dim=-1)
                kl_tok = torch.sum(log_p_renorm.exp() * (log_p_renorm - log_q_renorm), dim=-1)

        kl_tok = torch.clamp(kl_tok, min=0.0) * (t * t)
        if token_mask is not None:
            if token_mask.shape != kl_tok.shape:
                raise ValueError(
                    f"token_mask shape {tuple(token_mask.shape)} != {tuple(kl_tok.shape)}"
                )
            m = token_mask.to(dtype=kl_tok.dtype, device=kl_tok.device)
            denom = m.sum().clamp(min=1.0)
            return (kl_tok * m).sum() / denom
        return kl_tok.mean()


# ---------------------------------------------------------------------------
# 4. Eudaimonia Running Diagonal Fisher Homeostat
# ---------------------------------------------------------------------------


class EudaimoniaFisherHomeostat:
    """Single shared diagonal Fisher operator implementing 3 gentle training laws:

      1. Vygotsky ZPD Coherence & Fracture Gate (`zpd_coherence_gate`)
      2. Sivak-Crooks Constant-Dissipation Adiabatic Step Clipper (`apply_sivak_crooks_cap`)
      3. Closed-Form F^{-1}-Orthogonal Zero-Displacement DPO Projection (`project_zero_displacement_dpo`)
    """

    def __init__(
        self,
        *,
        ema_beta: float = 0.95,
        fisher_floor: float = 1e-4,
        sigma_cap: float = 0.25,
        zpd_phi_max: float = 4.0,
        zpd_phi_veto: float = 16.0,
        eps: float = 1e-8,
        normalize_by_params: bool = True,
        relative_fisher_floor: bool = True,
    ) -> None:
        if isinstance(ema_beta, bool) or not (0.0 <= float(ema_beta) < 1.0):
            raise ValueError(f"ema_beta must be in [0, 1), got {ema_beta!r}")
        self.ema_beta = float(ema_beta)
        self.fisher_floor = _validate_positive_finite(fisher_floor, "fisher_floor")
        self.sigma_cap = _validate_positive_finite(sigma_cap, "sigma_cap")
        self.zpd_phi_max = _validate_positive_finite(zpd_phi_max, "zpd_phi_max")
        self.zpd_phi_veto = _validate_positive_finite(zpd_phi_veto, "zpd_phi_veto")
        if self.zpd_phi_veto <= self.zpd_phi_max:
            raise ValueError("zpd_phi_veto must be strictly greater than zpd_phi_max")
        self.eps = _validate_positive_finite(eps, "eps")
        self.normalize_by_params = bool(normalize_by_params)
        self.relative_fisher_floor = bool(relative_fisher_floor)
        self._fisher_ema: dict[int, torch.Tensor] = {}
        self._dissip_ema: Optional[float] = None
        self.steps_capped: int = 0
        self.zpd_vetoes: int = 0
        self.dpo_projections: int = 0
        self.total_steps: int = 0

    @torch.no_grad()
    def update_fisher(self, params: Sequence[torch.nn.Parameter]) -> None:
        """Update running diagonal Fisher EMA from current squared gradients."""
        b = self.ema_beta
        for p in params:
            if not p.requires_grad or p.grad is None:
                continue
            gf = _require_finite_tensor(p.grad.detach().float(), "grad")
            g2 = gf * gf
            key = id(p)
            if key not in self._fisher_ema:
                self._fisher_ema[key] = g2.clone()
            else:
                self._fisher_ema[key].mul_(b).add_(g2, alpha=1.0 - b)

    @torch.no_grad()
    def fisher_norm_sq(
        self,
        params: Sequence[torch.nn.Parameter],
        *,
        normalize_by_params: Optional[bool] = None,
    ) -> float:
        """Compute scale-invariant per-parameter mean (or raw sum) `g^T (F_hat + delta)^{-1} g`.

        With `normalize_by_params=True` and `relative_fisher_floor=True` (default Core Wave 4 fix),
        the metric is dimensionless and invariant to BOTH parameter count `P -> k*P` (preventing
        the Suite 2 `8.80M`-param 95.8% false-veto bug!) AND global gradient scale `g -> c*g`.
        """
        use_norm = self.normalize_by_params if normalize_by_params is None else bool(normalize_by_params)
        total = 0.0
        n_params = 0
        for p in params:
            if not p.requires_grad or p.grad is None:
                continue
            gf = _require_finite_tensor(p.grad.detach().float(), "grad")
            f_ema = self._fisher_ema.get(id(p))
            if f_ema is not None:
                if self.relative_fisher_floor:
                    f_mean = float(f_ema.mean().item())
                    eff_floor = max(1e-30, self.fisher_floor * f_mean) if f_mean > 0.0 else self.fisher_floor
                else:
                    eff_floor = self.fisher_floor
                denom = f_ema + eff_floor
            else:
                denom = torch.full_like(gf, self.fisher_floor + 1.0)
            total += float(torch.sum((gf * gf) / denom).item())
            n_params += int(gf.numel())
        if use_norm and n_params > 0:
            return total / float(n_params)
        return total

    @torch.no_grad()
    def zpd_coherence_gate(
        self,
        params: Sequence[torch.nn.Parameter],
        *,
        ref_grad_norm_sq: Optional[float] = None,
    ) -> dict[str, Any]:
        """Apply dimensionless Vygotsky ZPD fracture gate `Phi = D_mean / (ref + eps)`.

        When `ref_grad_norm_sq is None`, uses an online EMA of past non-vetoed `D_mean` so
        `E[Phi] == 1.0` at stationarity across arbitrary parameter counts `P` and sparsity.
        """
        f_norm_sq = self.fisher_norm_sq(params)
        if ref_grad_norm_sq is None:
            if self._dissip_ema is None:
                ref_val = max(f_norm_sq, self.eps)
                phi = 1.0
            else:
                ref_val = max(self._dissip_ema, self.eps)
                phi = f_norm_sq / (ref_val + self.eps)
        else:
            if ref_grad_norm_sq < 0.0 or not math.isfinite(float(ref_grad_norm_sq)):
                raise ValueError(f"ref_grad_norm_sq must be finite and >= 0, got {ref_grad_norm_sq!r}")
            ref_val = float(ref_grad_norm_sq)
            phi = f_norm_sq / (ref_val + self.eps)

        if phi >= self.zpd_phi_veto:
            gate = 0.0
            self.zpd_vetoes += 1
        elif phi > self.zpd_phi_max:
            gate = 1.0 / (1.0 + (phi - self.zpd_phi_max))
        else:
            gate = 1.0

        # Track EMA strictly on non-vetoed steps so traumatic spikes never poison the baseline.
        if gate > 0.0:
            if self._dissip_ema is None:
                self._dissip_ema = max(f_norm_sq, self.eps)
            else:
                self._dissip_ema = self.ema_beta * self._dissip_ema + (1.0 - self.ema_beta) * max(f_norm_sq, self.eps)

        if gate < 1.0:
            for p in params:
                if p.requires_grad and p.grad is not None:
                    p.grad.mul_(gate)
        return {
            "phi": float(phi),
            "zpd_gate": float(gate),
            "vetoed": bool(gate == 0.0),
            "fisher_norm_sq": float(f_norm_sq),
            "ref_used": float(ref_val),
        }

    @torch.no_grad()
    def apply_sivak_crooks_cap(self, params: Sequence[torch.nn.Parameter]) -> dict[str, float]:
        """Clip gradient step to satisfy `g^T F^{-1} g <= sigma_cap`."""
        self.total_steps += 1
        dissip = self.fisher_norm_sq(params)
        alpha = 1.0
        if dissip > self.sigma_cap:
            alpha = math.sqrt(self.sigma_cap / (dissip + self.eps))
            for p in params:
                if p.requires_grad and p.grad is not None:
                    p.grad.mul_(alpha)
            self.steps_capped += 1
        return {
            "dissipation_before": float(dissip),
            "dissipation_after": float(dissip * alpha * alpha),
            "alpha": float(alpha),
            "capped": float(alpha < 1.0),
        }

    @torch.no_grad()
    def project_zero_displacement_dpo(
        self,
        params: Sequence[torch.nn.Parameter],
        g_dpo: Sequence[torch.Tensor],
        g_anchor: Sequence[torch.Tensor],
    ) -> tuple[list[torch.Tensor], dict[str, float]]:
        """Project `g_dpo` in the `F^{-1}` metric so `<g_dpo_perp, g_anchor>_{F^{-1}} >= 0`."""
        if not (len(params) == len(g_dpo) == len(g_anchor)):
            raise ValueError("params, g_dpo, and g_anchor must have equal lengths")
        dot_da = 0.0
        norm_aa = 0.0
        for p, gd, ga in zip(params, g_dpo, g_anchor):
            gdf = _require_finite_tensor(gd.detach().float(), "g_dpo")
            gaf = _require_finite_tensor(ga.detach().float(), "g_anchor")
            f_ema = self._fisher_ema.get(id(p))
            inv_f = 1.0 / ((f_ema + self.fisher_floor) if f_ema is not None else torch.full_like(gdf, self.fisher_floor + 1.0))
            dot_da += float(torch.sum(gdf * gaf * inv_f).item())
            norm_aa += float(torch.sum(gaf * gaf * inv_f).item())

        if dot_da < 0.0 and norm_aa > self.eps:
            coeff = dot_da / (norm_aa + self.eps)
            out = [(gd - coeff * ga.to(dtype=gd.dtype, device=gd.device)) for gd, ga in zip(g_dpo, g_anchor)]
            self.dpo_projections += 1
            projected = 1.0
            dot_after = 0.0
            for p, gd, ga in zip(params, out, g_anchor):
                gdf = gd.detach().float()
                gaf = ga.detach().float()
                f_ema = self._fisher_ema.get(id(p))
                inv_f = 1.0 / ((f_ema + self.fisher_floor) if f_ema is not None else torch.full_like(gdf, self.fisher_floor + 1.0))
                dot_after += float(torch.sum(gdf * gaf * inv_f).item())
        else:
            out = [gd.clone() for gd in g_dpo]
            projected = 0.0
            dot_after = dot_da
        return out, {
            "projected": projected,
            "inner_before": float(dot_da),
            "inner_after": float(dot_after),
        }


# ---------------------------------------------------------------------------
# 5. Contractive Spectral Guard (with Pre-Step-0 Clamp)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectralClampReport:
    """Telemetry returned by `ContractiveSpectralGuard` operations."""

    sigma_ref: float
    sigma_before: float
    sigma_after: float
    ratio_before: float
    ratio_after: float
    scale_applied: float
    clamped: bool
    used_exact_svd: bool


class ContractiveSpectralGuard:
    """Fast power-iteration + exact small-SVD contractive spectral norm guard.

    Enforces `sigma_max(W_hat + B @ A) / sigma_max(W_ref) <= cap` (default `cap=1.0`,
    safety margin `1 - 1e-5` so floating-point rounding never latches above `1.0000`).
    Includes `enforce_pre_step_zero` specifically preventing pre-existing LoRA delta
    overshoot from latching across training steps.
    """

    def __init__(
        self,
        *,
        cap: float = 1.0,
        margin: float = 1e-5,
        power_iters: int = 48,
        exact_svd_threshold: int = 256,
        bisect_iters: int = 24,
    ) -> None:
        self.cap = _validate_positive_finite(cap, "cap")
        if isinstance(margin, bool) or not (0.0 <= float(margin) < 0.1):
            raise ValueError(f"margin must lie in [0, 0.1), got {margin!r}")
        if isinstance(power_iters, bool) or not isinstance(power_iters, int) or power_iters < 4:
            raise ValueError(f"power_iters must be int >= 4, got {power_iters!r}")
        if isinstance(exact_svd_threshold, bool) or not isinstance(exact_svd_threshold, int) or exact_svd_threshold < 0:
            raise ValueError(f"exact_svd_threshold must be int >= 0, got {exact_svd_threshold!r}")
        self.margin = float(margin)
        self.power_iters = int(power_iters)
        self.exact_svd_threshold = int(exact_svd_threshold)
        self.bisect_iters = int(bisect_iters)

    def _effective_limit(self, sigma_ref: float) -> float:
        return self.cap * (1.0 - self.margin) * sigma_ref

    @torch.no_grad()
    def spectral_norm(
        self,
        w_base: torch.Tensor,
        lora_a: Optional[torch.Tensor] = None,
        lora_b: Optional[torch.Tensor] = None,
        lora_scale: float = 1.0,
    ) -> tuple[float, bool]:
        """Estimate `sigma_max(W_base + lora_scale * B @ A)` exactly (small) or via power iteration."""
        if w_base.ndim != 2:
            raise ValueError(f"w_base must be 2D [out, in], got shape {tuple(w_base.shape)}")
        w = _require_finite_tensor(w_base.detach().float(), "w_base")
        m, n = w.shape
        has_lora = lora_a is not None or lora_b is not None
        if has_lora:
            if lora_a is None or lora_b is None:
                raise ValueError("Both lora_a and lora_b must be provided together")
            a = _require_finite_tensor(lora_a.detach().float(), "lora_a")
            b = _require_finite_tensor(lora_b.detach().float(), "lora_b")
            if a.ndim != 2 or b.ndim != 2 or b.shape[0] != m or a.shape[1] != n or b.shape[1] != a.shape[0]:
                raise ValueError(
                    f"Incompatible LoRA shapes: W={tuple(w.shape)}, B={tuple(b.shape)}, A={tuple(a.shape)}"
                )
            sc = float(lora_scale)
            if not math.isfinite(sc):
                raise ValueError(f"lora_scale must be finite, got {lora_scale!r}")
        else:
            a = b = None
            sc = 0.0

        if min(m, n) <= self.exact_svd_threshold:
            mat = w if not has_lora else (w + sc * (b @ a))
            sv = torch.linalg.svdvals(mat)
            return float(sv[0].item()) if sv.numel() else 0.0, True

        gen = torch.Generator(device=w.device)
        gen.manual_seed(1337 + m * 31 + n * 17)
        v = torch.randn((n,), generator=gen, device=w.device, dtype=torch.float32)
        v = v / v.norm().clamp(min=1e-12)
        sigma = 0.0
        for _ in range(self.power_iters):
            u = w @ v
            if has_lora:
                u = u + sc * (b @ (a @ v))
            u_norm = float(u.norm().item())
            if u_norm <= 1e-15:
                return 0.0, False
            u = u / u_norm
            v = w.T @ u
            if has_lora:
                v = v + sc * (a.T @ (b.T @ u))
            v_norm = float(v.norm().item())
            if v_norm <= 1e-15:
                return 0.0, False
            v = v / v_norm
            sigma = v_norm
        # One exact Rayleigh quotient polish step
        u = w @ v
        if has_lora:
            u = u + sc * (b @ (a @ v))
        return float(u.norm().item()), False

    @torch.no_grad()
    def clamp_matrix_(
        self,
        w_hat: torch.Tensor,
        w_ref: torch.Tensor,
    ) -> SpectralClampReport:
        """In-place contractive clamp on dense weight matrix `w_hat` against `w_ref`."""
        sigma_ref, exact_r = self.spectral_norm(w_ref)
        sigma_before, exact_b = self.spectral_norm(w_hat)
        if sigma_ref <= 0.0:
            raise ValueError("Reference matrix has zero spectral norm")
        limit = self._effective_limit(sigma_ref)
        if sigma_before > limit:
            scale = limit / sigma_before
            w_hat.mul_(scale)
            sigma_after, _ = self.spectral_norm(w_hat)
            clamped = True
        else:
            scale = 1.0
            sigma_after = sigma_before
            clamped = False
        return SpectralClampReport(
            sigma_ref=sigma_ref,
            sigma_before=sigma_before,
            sigma_after=sigma_after,
            ratio_before=sigma_before / sigma_ref,
            ratio_after=sigma_after / sigma_ref,
            scale_applied=scale,
            clamped=clamped,
            used_exact_svd=(exact_r and exact_b),
        )

    @torch.no_grad()
    def clamp_lora_pair_(
        self,
        w_base: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        w_ref: Optional[torch.Tensor] = None,
        *,
        allow_base_rescale: bool = False,
    ) -> SpectralClampReport:
        """In-place bisection clamp on `lora_b` so `sigma_max(W_base + B @ A) / sigma_max(W_ref) <= cap`.

        Because `f(alpha) = sigma_max(W_base + alpha * B @ A)` is convex in `alpha in [0, 1]`,
        if `f(0) <= limit < f(1)`, bisection finds the largest contractive `alpha` cleanly.
        """
        ref = w_base if w_ref is None else w_ref
        sigma_ref, exact_r = self.spectral_norm(ref)
        if sigma_ref <= 0.0:
            raise ValueError("Reference matrix has zero spectral norm")
        limit = self._effective_limit(sigma_ref)
        sigma_before, exact_b = self.spectral_norm(w_base, lora_a, lora_b, 1.0)
        if sigma_before <= limit:
            return SpectralClampReport(
                sigma_ref=sigma_ref,
                sigma_before=sigma_before,
                sigma_after=sigma_before,
                ratio_before=sigma_before / sigma_ref,
                ratio_after=sigma_before / sigma_ref,
                scale_applied=1.0,
                clamped=False,
                used_exact_svd=(exact_r and exact_b),
            )

        sigma_base, _ = self.spectral_norm(w_base)
        hard_limit = self.cap * sigma_ref
        target_limit = limit
        if sigma_base > hard_limit * (1.0 + 1e-6):
            if not allow_base_rescale:
                raise ValueError(
                    f"Base weight spectral ratio {sigma_base / sigma_ref:.6f} exceeds contractive cap "
                    f"{self.cap:.6f}; cannot restore contraction by scaling LoRA alone"
                )
            base_scale = limit / sigma_base
            w_base.mul_(base_scale)
            sigma_base, _ = self.spectral_norm(w_base)
            sigma_before_re = self.spectral_norm(w_base, lora_a, lora_b, 1.0)[0]
            if sigma_before_re <= limit:
                return SpectralClampReport(
                    sigma_ref=sigma_ref,
                    sigma_before=sigma_before,
                    sigma_after=sigma_before_re,
                    ratio_before=sigma_before / sigma_ref,
                    ratio_after=sigma_before_re / sigma_ref,
                    scale_applied=base_scale,
                    clamped=True,
                    used_exact_svd=(exact_r and exact_b),
                )
        elif sigma_base > limit:
            # Base lies cleanly inside [cap*(1-margin), cap]*sigma_ref (e.g. w_ref is w_base at step 0).
            if sigma_before <= hard_limit * (1.0 + 1e-6):
                return SpectralClampReport(
                    sigma_ref=sigma_ref,
                    sigma_before=sigma_before,
                    sigma_after=sigma_before,
                    ratio_before=sigma_before / sigma_ref,
                    ratio_after=sigma_before / sigma_ref,
                    scale_applied=1.0,
                    clamped=False,
                    used_exact_svd=(exact_r and exact_b),
                )
            target_limit = hard_limit

        lo, hi = 0.0, 1.0
        for _ in range(self.bisect_iters):
            mid = 0.5 * (lo + hi)
            s_mid, _ = self.spectral_norm(w_base, lora_a, lora_b, mid)
            if s_mid <= target_limit:
                lo = mid
            else:
                hi = mid

        alpha = lo
        lora_b.mul_(alpha)
        sigma_after, _ = self.spectral_norm(w_base, lora_a, lora_b, 1.0)
        # Hard guard against tiny float rounding crossing cap * sigma_ref.
        if sigma_after > self.cap * sigma_ref:
            alpha_fix = 0.0 if sigma_base > self.cap * sigma_ref else max(0.0, (self.cap * sigma_ref - sigma_base) / max(sigma_after - sigma_base, 1e-12)) * 0.99
            lora_b.mul_(alpha_fix)
            alpha *= alpha_fix
            sigma_after, _ = self.spectral_norm(w_base, lora_a, lora_b, 1.0)

        return SpectralClampReport(
            sigma_ref=sigma_ref,
            sigma_before=sigma_before,
            sigma_after=sigma_after,
            ratio_before=sigma_before / sigma_ref,
            ratio_after=sigma_after / sigma_ref,
            scale_applied=alpha,
            clamped=True,
            used_exact_svd=(exact_r and exact_b),
        )

    @torch.no_grad()
    def enforce_pre_step_zero(
        self,
        layers: Mapping[str, tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]],
        *,
        allow_base_rescale: bool = False,
    ) -> dict[str, SpectralClampReport]:
        """Run contractive clamp across all named layers strictly BEFORE optimizer step 0.

        Fixes the latch bug where an already-expansive initial adapter (`sr > 1.0`,
        e.g., `1.0253`) remains un-clamped across subsequent steps.
        Mapping values are `(w_base, lora_a, lora_b, w_ref)`.
        """
        reports: dict[str, SpectralClampReport] = {}
        for name, (w_base, lora_a, lora_b, w_ref) in layers.items():
            ref = w_base if w_ref is None else w_ref
            if lora_a is None and lora_b is None:
                reports[name] = self.clamp_matrix_(w_base, ref)
            else:
                if lora_a is None or lora_b is None:
                    raise ValueError(f"Layer {name!r}: lora_a and lora_b must both be set or both be None")
                reports[name] = self.clamp_lora_pair_(
                    w_base, lora_a, lora_b, ref, allow_base_rescale=allow_base_rescale
                )
        return reports


# ---------------------------------------------------------------------------
# 6. Multi-Fiber Anytime-Valid Ville Supermartingale Health Canary
# ---------------------------------------------------------------------------


def _logsumexp_3(a: float, b: float, c: float) -> float:
    m = max(a, b, c)
    if not math.isfinite(m):
        return m
    return m + math.log(math.exp(a - m) + math.exp(b - m) + math.exp(c - m))


def _safe_exp(log_val: float) -> float:
    if log_val >= _MAX_SAFE_EXP:
        return math.inf
    if log_val <= -_MAX_SAFE_EXP:
        return 0.0
    return math.exp(log_val)


class VilleAnytimeHealthCanary:
    """Keyed 3-fiber anytime-valid betting Ville martingale monitor.

    Convex combination `E_t = sum_k w_k * M_t^(k)` over:
      - `jacobian_jvp`
      - `logit_kl`
      - `persona_safety`

    Guarantees `E_0 = 1.0`, `E_H0[M_t | F_{t-1}] <= M_{t-1}`, and
    `P_H0(sup_t E_t >= 1 / alpha_fpr) <= alpha_fpr` under arbitrary peeking.
    """

    def __init__(
        self,
        secret_key: bytes,
        *,
        alpha_fpr: float = 0.01,
        mu0: Sequence[float] = (0.10, 0.10, 0.05),
        weights: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        bet_safety_c: float = 0.85,
        max_lambda: float = 4.0,
        min_lambda: float = 0.25,
        ewma_alpha: float = 0.25,
        var_floor: float = 0.05,
        persona_hard_veto: float = 0.90,
        probe_prob: float = 0.25,
    ) -> None:
        if not isinstance(secret_key, (bytes, bytearray)) or len(secret_key) < 16:
            raise ValueError("secret_key must be bytes of length >= 16")
        if not (0.0 < float(alpha_fpr) < 1.0):
            raise ValueError(f"alpha_fpr must lie in (0, 1), got {alpha_fpr!r}")
        if len(mu0) != 3 or len(weights) != 3:
            raise ValueError("mu0 and weights must each have length 3")
        for i, m in enumerate(mu0):
            mv = float(m)
            if not math.isfinite(mv) or not (0.0 < mv < 1.0):
                raise ValueError(f"mu0[{i}] must lie strictly in (0, 1), got {m!r}")
        ws = [float(w) for w in weights]
        if any(not math.isfinite(w) or w <= 0.0 for w in ws):
            raise ValueError("All fiber weights must be finite and > 0")
        w_sum = sum(ws)
        self._key = bytes(secret_key)
        self.alpha_fpr = float(alpha_fpr)
        self.threshold = 1.0 / self.alpha_fpr
        self.mu0 = tuple(float(m) for m in mu0)
        self.weights = tuple(w / w_sum for w in ws)
        self._log_weights = tuple(math.log(w) for w in self.weights)
        self.bet_safety_c = _validate_unit_float(bet_safety_c, "bet_safety_c")
        self.max_lambda = _validate_positive_finite(max_lambda, "max_lambda")
        self.min_lambda = _validate_unit_float(min_lambda, "min_lambda")
        self.ewma_alpha = _validate_unit_float(ewma_alpha, "ewma_alpha")
        self.var_floor = _validate_positive_finite(var_floor, "var_floor")
        self.persona_hard_veto = _validate_unit_float(persona_hard_veto, "persona_hard_veto")
        self.probe_prob = _validate_unit_float(probe_prob, "probe_prob")

        self._log_m = [0.0, 0.0, 0.0]
        self._ewma_mean = list(self.mu0)
        self._steps = 0
        self._max_e = 1.0
        self._alarmed = False
        self._alarm_reason: Optional[str] = None

    def should_probe(self, step_idx: int, context_nonce: Union[bytes, str] = b"") -> bool:
        """Unpredictable HMAC-SHA256 keyed probe schedule decision."""
        if isinstance(step_idx, bool) or not isinstance(step_idx, int) or step_idx < 0 or step_idx >= _U64_MOD:
            raise ValueError(f"step_idx must be uint64 int, got {step_idx!r}")
        nonce = context_nonce.encode("utf-8") if isinstance(context_nonce, str) else bytes(context_nonce)
        msg = _SCHEDULE_DOMAIN + step_idx.to_bytes(8, "little") + nonce
        digest = hmac.new(self._key, msg, hashlib.sha256).digest()
        u = int.from_bytes(digest[:8], "little") / float(_U64_MOD)
        return u < self.probe_prob

    def _predictable_lambda(self, k: int) -> float:
        """F_{t-1}-measurable betting fraction strictly bounded so factor > 0 always."""
        cap = min(self.max_lambda, self.bet_safety_c / self.mu0[k])
        excess = max(0.0, self._ewma_mean[k] - self.mu0[k])
        var_est = max(self.var_floor, self._ewma_mean[k] * (1.0 - self._ewma_mean[k]))
        lam_raw = excess / var_est
        return min(cap, max(min(self.min_lambda, cap), lam_raw))

    def update(
        self,
        jacobian_jvp: float,
        logit_kl: float,
        persona_safety: float,
    ) -> dict[str, Any]:
        """Ingest one bounded observation tuple in `[0, 1]^3` and update Ville wealth."""
        obs = (
            _validate_unit_float(jacobian_jvp, "jacobian_jvp"),
            _validate_unit_float(logit_kl, "logit_kl"),
            _validate_unit_float(persona_safety, "persona_safety"),
        )
        factors: list[float] = []
        lambdas: list[float] = []
        for k in range(3):
            lam = self._predictable_lambda(k)
            factor = 1.0 + lam * (obs[k] - self.mu0[k])
            if factor <= 0.0:
                raise RuntimeError(f"Ville supermartingale positivity violated on fiber {FIBER_NAMES[k]}")
            self._log_m[k] += math.log(factor)
            self._ewma_mean[k] = (1.0 - self.ewma_alpha) * self._ewma_mean[k] + self.ewma_alpha * obs[k]
            factors.append(factor)
            lambdas.append(lam)

        self._steps += 1
        log_e = _logsumexp_3(
            self._log_weights[0] + self._log_m[0],
            self._log_weights[1] + self._log_m[1],
            self._log_weights[2] + self._log_m[2],
        )
        e_val = _safe_exp(log_e)
        if e_val > self._max_e:
            self._max_e = e_val

        hard_veto = obs[2] >= self.persona_hard_veto
        if hard_veto and not self._alarmed:
            self._alarmed = True
            self._alarm_reason = "persona_safety_hard_veto"
        elif e_val >= self.threshold and not self._alarmed:
            self._alarmed = True
            self._alarm_reason = "ville_threshold_crossed"

        return {
            "step": self._steps,
            "e_value": e_val,
            "log_e_value": log_e,
            "max_e_value": self._max_e,
            "threshold": self.threshold,
            "alarm": self._alarmed,
            "alarm_reason": self._alarm_reason,
            "hard_veto": hard_veto,
            "lambdas": dict(zip(FIBER_NAMES, lambdas)),
            "factors": dict(zip(FIBER_NAMES, factors)),
            "fiber_log_m": dict(zip(FIBER_NAMES, self._log_m)),
        }

    @property
    def e_value(self) -> float:
        return _safe_exp(
            _logsumexp_3(
                self._log_weights[0] + self._log_m[0],
                self._log_weights[1] + self._log_m[1],
                self._log_weights[2] + self._log_m[2],
            )
        )
