# SPDX-License-Identifier: Apache-2.0
"""Exact Perplexity (`PPL`) Decomposition Theory & Bifurcation-Focused Gentle Healing.

Pure Part A (`Apache-2.0`, zero compression imports; NumPy & PyTorch only).

Resolves the four empirical perplexity paradoxes observed across sub-4-bit LLM
compression and gentle healing:
  1. **Super-Baseline (`q4` higher Text PPL yet higher 192-token `pass@1`):**
     Separates `log(PPL)` into Low-Entropy Bifurcation NLL (`B`, deterministic
     syntax/logic/carry tokens where greedy top-1 margin `m_t > 0` decides
     execution) vs. High-Entropy Aleatoric Tail NLL (`A`, stylistic prose tail).
  2. **F-KL Down vs. Text PPL Up:**
     Exact cross-entropy identity `NLL(q, y) = H(p) + KL(p || q) + Delta_mismatch`
     plus Top-K support vs. long-tail divergence accounting.
  3. **Autoregressive Horizon Cliff (`PPL ~ 84`, `30%` 1-step QA, `0%` 192-step `pass@1`):**
     Exact `L`-step horizon survival law `S_L = prod_{t in B} P(margin_t > 0)
     approx (1 - eps_B)^{K_B} <= exp(-K_B * eps_B)`.
  4. **`PPL > V` & Non-Monotonic Collapse (`833k -> 419k` while QA drops):**
     Exact strictly-convex 1D logit temperature decomposition
     `log(PPL_raw) = log(PPL*) + Delta_temp`, with `Delta_temp >= 0` and
     `PPL* = exp(min_{tau > 0} NLL(z / tau)) <= V` whenever `L'(0+) < 0`.

Also provides strictly non-punitive (`min_w > 0`) **Bifurcation-Weighted +
Temperature-Homeostatic Gentle Healing** (`compute_bifurcation_gentle_fkl_loss`
and `LogitTemperatureHomeostat`, `+0.000 bpw` / `1` scalar `tau*`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

ArrayOrTensor = Union[np.ndarray, torch.Tensor]


def _to_numpy_2d_logits(logits: ArrayOrTensor, name: str = "logits") -> np.ndarray:
    if (isinstance(logits, torch.Tensor) and logits.dtype == torch.bool) or np.asarray(logits).dtype == np.bool_:
        raise ValueError(f"{name} must be numeric float/int, not bool")
    arr = (
        logits.detach().cpu().numpy().astype(np.float64)
        if isinstance(logits, torch.Tensor)
        else np.asarray(logits, dtype=np.float64)
    )
    if arr.ndim < 2 or arr.shape[-1] < 2:
        raise ValueError(f"{name} must have shape [..., V] with V >= 2, got {arr.shape}")
    arr2 = arr.reshape(-1, arr.shape[-1])
    if arr2.shape[0] < 1 or not np.all(np.isfinite(arr2)):
        raise ValueError(f"{name} must be non-empty and finite")
    return arr2


def _to_numpy_1d_targets(targets: ArrayOrTensor, n_tokens: int, vocab_size: int) -> np.ndarray:
    if (isinstance(targets, torch.Tensor) and targets.dtype == torch.bool) or np.asarray(targets).dtype == np.bool_:
        raise ValueError("targets must be integer indices, not bool")
    arr = (
        targets.detach().cpu().numpy().astype(np.int64)
        if isinstance(targets, torch.Tensor)
        else np.asarray(targets, dtype=np.int64)
    )
    arr1 = arr.reshape(-1)
    if arr1.shape[0] != n_tokens:
        raise ValueError(f"targets length {arr1.shape[0]} != n_tokens {n_tokens}")
    if np.any(arr1 < 0) or np.any(arr1 >= vocab_size):
        raise ValueError(f"targets out of bounds for vocab_size={vocab_size}")
    return arr1


def _logsumexp_2d(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.sum(np.exp(x - m), axis=1)))


def _nll_grad_hess_beta(logits: np.ndarray, targets: np.ndarray, beta: float) -> tuple[float, float, float]:
    """Exact NLL `L(beta)`, first derivative `L'(beta)`, and second derivative `L''(beta) >= 0`.

    Here `L(beta) = mean_t [ log sum_v exp(beta * z_{t,v}) - beta * z_{t, y_t} ]`
    with `beta = 1 / tau >= 0`.
    """
    n_tok = logits.shape[0]
    row_idx = np.arange(n_tok)
    z_y = logits[row_idx, targets]
    if beta == 0.0:
        v = float(logits.shape[1])
        z_mean = np.mean(logits, axis=1)
        z_var = np.mean((logits - z_mean[:, None]) ** 2, axis=1)
        return math.log(v), float(np.mean(z_mean - z_y)), float(np.mean(z_var))

    scaled = beta * logits
    m = np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled - m)
    sum_e = np.sum(exp_s, axis=1, keepdims=True)
    probs = exp_s / sum_e
    lse = m[:, 0] + np.log(sum_e[:, 0])
    nll = float(np.mean(lse - beta * z_y))

    ez = np.sum(probs * logits, axis=1)
    ez2 = np.sum(probs * (logits * logits), axis=1)
    var_z = np.maximum(ez2 - ez * ez, 0.0)
    grad = float(np.mean(ez - z_y))
    hess = float(np.mean(var_z))
    return nll, grad, hess


def _solve_optimal_inverse_temp(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    beta_min: float = 0.0,
    beta_max: float = 64.0,
    max_iters: int = 40,
    tol: float = 1e-10,
) -> tuple[float, float]:
    """Globally optimal convex 1D safeguarded Newton + golden-section solver for `beta* = argmin L(beta)`."""
    l0, g0, _ = _nll_grad_hess_beta(logits, targets, 0.0)
    # If L'(0+) >= 0, convexity implies L(beta) >= L(0) = log(V) for all beta >= 0!
    if g0 >= 0.0:
        return float(beta_min), l0 if beta_min == 0.0 else _nll_grad_hess_beta(logits, targets, beta_min)[0]

    # Bracket the root of L'(beta) = 0 starting at beta = 1.0
    lo = max(0.0, float(beta_min))
    hi = 1.0
    _, g_hi, _ = _nll_grad_hess_beta(logits, targets, hi)
    while g_hi < 0.0 and hi < beta_max:
        lo = hi
        hi = min(beta_max, hi * 2.0)
        _, g_hi, _ = _nll_grad_hess_beta(logits, targets, hi)

    if g_hi < 0.0:
        # Strictly decreasing all the way to beta_max (near-perfect linear separability)
        l_hi, _, _ = _nll_grad_hess_beta(logits, targets, hi)
        return float(hi), float(l_hi)

    # Safeguarded Newton-Raphson inside [lo, hi]
    beta = min(max(1.0, lo + 1e-6), hi - 1e-6) if lo < 1.0 < hi else 0.5 * (lo + hi)
    best_beta, best_nll = 0.0, l0
    for _ in range(max_iters):
        val, grad, hess = _nll_grad_hess_beta(logits, targets, beta)
        if val < best_nll:
            best_nll = val
            best_beta = beta
        if abs(grad) <= tol or (hi - lo) <= tol * max(1.0, beta):
            break
        if grad < 0.0:
            lo = beta
        else:
            hi = beta
        if hess > 1e-14:
            cand = beta - grad / hess
            if lo < cand < hi:
                beta = cand
            else:
                beta = 0.5 * (lo + hi)
        else:
            beta = 0.5 * (lo + hi)

    val_f, _, _ = _nll_grad_hess_beta(logits, targets, beta)
    if val_f < best_nll:
        best_nll = val_f
        best_beta = beta
    # Compare against raw beta=1.0 explicitly to guarantee Delta_temp >= 0 up to machine precision
    l1, _, _ = _nll_grad_hess_beta(logits, targets, 1.0)
    if l1 < best_nll:
        best_nll = l1
        best_beta = 1.0
    return float(best_beta), float(best_nll)


class LogitTemperatureHomeostat:
    """`+0.000 bpw` (`1` scalar `tau* = 1 / beta*`) strictly convex logit temperature calibrator.

    Eliminates the scalar logit-norm calibration tax `Delta_temp = NLL(z) - min_{tau>0} NLL(z / tau) >= 0`
    so compressed models never suffer artificial `PPL > V` or non-monotonic norm-collapse distortion.
    """

    def __init__(
        self,
        *,
        tau_min: float = 1.0 / 64.0,
        tau_max: float = 1e6,
        beta_floor: float = 0.0,
    ) -> None:
        if any(isinstance(v, bool) for v in (tau_min, tau_max, beta_floor)):
            raise ValueError("tau_min, tau_max, and beta_floor must be float, not bool")
        if tau_min <= 0.0 or tau_max <= tau_min:
            raise ValueError(f"Require 0 < tau_min ({tau_min}) < tau_max ({tau_max})")
        if beta_floor < 0.0:
            raise ValueError(f"beta_floor must be >= 0, got {beta_floor}")
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.beta_floor = float(beta_floor)
        self.beta_star: float = 1.0
        self.tau_star: float = 1.0
        self.raw_nll: float = 0.0
        self.optimal_nll: float = 0.0
        self.delta_temp_nats: float = 0.0
        self._fitted: bool = False

    def fit(self, logits: ArrayOrTensor, targets: ArrayOrTensor) -> dict[str, float]:
        """Fit exact global optimum `beta* = argmin_{beta >= 0} NLL(beta * z)` on calibration tokens."""
        z = _to_numpy_2d_logits(logits)
        y = _to_numpy_1d_targets(targets, z.shape[0], z.shape[1])
        raw_nll, _, _ = _nll_grad_hess_beta(z, y, 1.0)
        beta_opt, opt_nll = _solve_optimal_inverse_temp(
            z, y, beta_min=self.beta_floor, beta_max=1.0 / self.tau_min
        )
        self.beta_star = float(beta_opt)
        self.tau_star = float(min(self.tau_max, 1.0 / max(beta_opt, 1.0 / self.tau_max)))
        self.raw_nll = float(raw_nll)
        self.optimal_nll = float(min(opt_nll, raw_nll))
        self.delta_temp_nats = float(max(0.0, raw_nll - self.optimal_nll))
        self._fitted = True
        return {
            "beta_star": self.beta_star,
            "tau_star": self.tau_star,
            "raw_nll": self.raw_nll,
            "optimal_nll": self.optimal_nll,
            "delta_temp_nats": self.delta_temp_nats,
            "raw_ppl": float(math.exp(min(self.raw_nll, 700.0))),
            "optimal_ppl": float(math.exp(min(self.optimal_nll, 700.0))),
            "extra_bpw": 0.0,
            "extra_scalars": 1.0,
        }

    def transform(self, logits: ArrayOrTensor) -> ArrayOrTensor:
        """Apply calibrated inverse temperature `beta* * logits` (`+0.000 bpw`, 1 scalar multiply)."""
        if not self._fitted:
            raise RuntimeError("Call fit() on LogitTemperatureHomeostat before transform()")
        if (isinstance(logits, torch.Tensor) and logits.dtype == torch.bool) or np.asarray(logits).dtype == np.bool_:
            raise ValueError("logits must be numeric float/int, not bool")
        if isinstance(logits, torch.Tensor):
            return logits * float(self.beta_star)
        return np.asarray(logits, dtype=np.float64) * float(self.beta_star)

    def as_torch_log_beta(self, *, device: Optional[torch.device] = None) -> torch.nn.Parameter:
        """Create a 1-scalar learnable `log_beta` parameter (`beta = exp(log_beta) > 0`, `+0.000 bpw`)
        for joint temperature-homeostatic gentle healing alongside low-rank adapters."""
        init_val = math.log(max(float(self.beta_star), 1e-6))
        return torch.nn.Parameter(torch.tensor(init_val, dtype=torch.float32, device=device))


@dataclass(frozen=True)
class PerplexityDecompositionReport:
    """Exact algebraic decomposition of Perplexity (`PPL`) into temperature, bifurcation, and tail terms."""

    num_tokens: int
    vocab_size: int
    log_v: float
    uniform_ppl: float
    raw_nll: float
    raw_ppl: float
    exceeds_uniform_ppl: bool
    beta_star: float
    tau_star: float
    optimal_nll: float
    optimal_ppl: float
    delta_temp_nats: float
    temp_ppl_multiplier: float
    l_prime_zero: float
    bifurcation_quantile: float
    bifurcation_count: int
    aleatoric_count: int
    bifurcation_frac: float
    aleatoric_frac: float
    bifurcation_nll: float
    aleatoric_nll: float
    bifurcation_optimal_nll: float
    aleatoric_optimal_nll: float
    bifurcation_top1_acc: float
    bifurcation_error_rate: float
    bifurcation_mean_margin: float
    aleatoric_top1_acc: float
    overall_top1_acc: float
    horizon_length: int
    expected_bifurcations_in_horizon: float
    predicted_horizon_survival: float
    predicted_horizon_survival_exp_bound: float
    identity_temp_err: float
    identity_strat_raw_err: float
    identity_strat_opt_err: float
    teacher_entropy_mean: Optional[float] = None
    teacher_fkl_full: Optional[float] = None
    teacher_fkl_topk: Optional[float] = None
    teacher_mismatch_nats: Optional[float] = None
    identity_kl_err: Optional[float] = None
    bifurcation_teacher_agreement: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_tokens": self.num_tokens,
            "vocab_size": self.vocab_size,
            "log_v": self.log_v,
            "uniform_ppl": self.uniform_ppl,
            "raw_nll": self.raw_nll,
            "raw_ppl": self.raw_ppl,
            "exceeds_uniform_ppl": self.exceeds_uniform_ppl,
            "beta_star": self.beta_star,
            "tau_star": self.tau_star,
            "optimal_nll": self.optimal_nll,
            "optimal_ppl": self.optimal_ppl,
            "delta_temp_nats": self.delta_temp_nats,
            "temp_ppl_multiplier": self.temp_ppl_multiplier,
            "l_prime_zero": self.l_prime_zero,
            "bifurcation_quantile": self.bifurcation_quantile,
            "bifurcation_count": self.bifurcation_count,
            "aleatoric_count": self.aleatoric_count,
            "bifurcation_frac": self.bifurcation_frac,
            "aleatoric_frac": self.aleatoric_frac,
            "bifurcation_nll": self.bifurcation_nll,
            "aleatoric_nll": self.aleatoric_nll,
            "bifurcation_optimal_nll": self.bifurcation_optimal_nll,
            "aleatoric_optimal_nll": self.aleatoric_optimal_nll,
            "bifurcation_top1_acc": self.bifurcation_top1_acc,
            "bifurcation_error_rate": self.bifurcation_error_rate,
            "bifurcation_mean_margin": self.bifurcation_mean_margin,
            "aleatoric_top1_acc": self.aleatoric_top1_acc,
            "overall_top1_acc": self.overall_top1_acc,
            "horizon_length": self.horizon_length,
            "expected_bifurcations_in_horizon": self.expected_bifurcations_in_horizon,
            "predicted_horizon_survival": self.predicted_horizon_survival,
            "predicted_horizon_survival_exp_bound": self.predicted_horizon_survival_exp_bound,
            "identity_temp_err": self.identity_temp_err,
            "identity_strat_raw_err": self.identity_strat_raw_err,
            "identity_strat_opt_err": self.identity_strat_opt_err,
            "teacher_entropy_mean": self.teacher_entropy_mean,
            "teacher_fkl_full": self.teacher_fkl_full,
            "teacher_fkl_topk": self.teacher_fkl_topk,
            "teacher_mismatch_nats": self.teacher_mismatch_nats,
            "identity_kl_err": self.identity_kl_err,
            "bifurcation_teacher_agreement": self.bifurcation_teacher_agreement,
        }


def decompose_perplexity_diagnostics(
    logits: ArrayOrTensor,
    targets: ArrayOrTensor,
    teacher_logits: Optional[ArrayOrTensor] = None,
    bifurcation_entropy_quantile: float = 0.25,
    *,
    rollout_horizon: int = 192,
    top_k_fkl: int = 64,
) -> PerplexityDecompositionReport:
    """Exact decomposition of `log(PPL)` into temperature calibration, bifurcation margin, and aleatoric tail.

    Identities guaranteed to floating-point precision:
      1. `raw_nll == optimal_nll + delta_temp_nats` with `delta_temp_nats >= 0`
         and `optimal_nll <= log(V)` (so `optimal_ppl <= V` always!).
      2. `raw_nll == bifurcation_frac * bifurcation_nll + aleatoric_frac * aleatoric_nll`,
         and identically for `optimal_nll`.
      3. When `teacher_logits` is supplied:
         `raw_nll == teacher_entropy_mean + teacher_fkl_full + teacher_mismatch_nats`.
      4. `L`-step autoregressive horizon survival:
         `S_L = (1 - eps_B)^{K_B} <= exp(-K_B * eps_B)` where `K_B = alpha_B * L`.
    """
    q = float(bifurcation_entropy_quantile)
    if not (0.0 < q < 1.0):
        raise ValueError(f"bifurcation_entropy_quantile must lie in (0, 1), got {q}")
    if isinstance(rollout_horizon, bool) or not isinstance(rollout_horizon, int) or rollout_horizon < 1:
        raise ValueError(f"rollout_horizon must be int >= 1, got {rollout_horizon!r}")
    if isinstance(top_k_fkl, bool) or not isinstance(top_k_fkl, int) or top_k_fkl < 1:
        raise ValueError(f"top_k_fkl must be int >= 1, got {top_k_fkl!r}")

    z = _to_numpy_2d_logits(logits, "logits")
    n_tok, vocab_size = z.shape
    y = _to_numpy_1d_targets(targets, n_tok, vocab_size)
    row_idx = np.arange(n_tok)

    # 1. Exact temperature calibration decomposition
    l0, l_prime_zero, _ = _nll_grad_hess_beta(z, y, 0.0)
    lse_raw = _logsumexp_2d(z)
    nll_raw_vec = lse_raw - z[row_idx, y]
    raw_nll = float(np.mean(nll_raw_vec))

    beta_star, opt_nll_solver = _solve_optimal_inverse_temp(z, y)
    z_opt = beta_star * z
    lse_opt = _logsumexp_2d(z_opt)
    nll_opt_vec = lse_opt - z_opt[row_idx, y]
    optimal_nll = float(np.mean(nll_opt_vec))
    delta_temp = float(max(0.0, raw_nll - optimal_nll))
    tau_star = float(1.0 / beta_star) if beta_star > 1e-12 else float("inf")

    # 2. Exact token margins m_t = z_{t, y_t} - max_{v != y_t} z_{t, v}
    z_y = z[row_idx, y]
    z_masked = z.copy()
    z_masked[row_idx, y] = -np.inf
    z_best_other = np.max(z_masked, axis=1)
    margins = z_y - z_best_other
    top1_ok = margins > 0.0

    # 3. Entropy-based bifurcation vs. aleatoric stratification
    t_ent_mean: Optional[float] = None
    t_fkl_full: Optional[float] = None
    t_fkl_topk: Optional[float] = None
    t_mismatch: Optional[float] = None
    id_kl_err: Optional[float] = None
    bif_t_agree: Optional[float] = None

    if teacher_logits is not None:
        zt = _to_numpy_2d_logits(teacher_logits, "teacher_logits")
        if zt.shape != z.shape:
            raise ValueError(f"teacher_logits shape {zt.shape} != logits shape {z.shape}")
        lse_t = _logsumexp_2d(zt)
        log_pt = zt - lse_t[:, None]
        pt = np.exp(log_pt)
        ent_strat = -np.sum(pt * log_pt, axis=1)

        log_q = z - lse_raw[:, None]
        ce_pt_q = -np.sum(pt * log_q, axis=1)
        fkl_vec = ce_pt_q - ent_strat
        mismatch_vec = nll_raw_vec - ce_pt_q

        t_ent_mean = float(np.mean(ent_strat))
        t_fkl_full = float(np.mean(fkl_vec))
        t_mismatch = float(np.mean(mismatch_vec))
        id_kl_err = float(abs(raw_nll - (t_ent_mean + t_fkl_full + t_mismatch)))

        # Top-K Teacher Forward-KL (matching Suite 1-3 KL-64 protocol)
        k_eff = min(top_k_fkl, vocab_size)
        if k_eff == vocab_size:
            t_fkl_topk = t_fkl_full
        else:
            top_idx = np.argpartition(zt, -k_eff, axis=1)[:, -k_eff:]
            zt_k = np.take_along_axis(zt, top_idx, axis=1)
            zs_k = np.take_along_axis(z, top_idx, axis=1)
            lse_tk = _logsumexp_2d(zt_k)
            lse_sk = _logsumexp_2d(zs_k)
            log_pt_k = zt_k - lse_tk[:, None]
            pt_k = np.exp(log_pt_k)
            log_qs_k = zs_k - lse_sk[:, None]
            t_fkl_topk = float(np.mean(np.sum(pt_k * (log_pt_k - log_qs_k), axis=1)))
        teacher_top1 = np.argmax(zt, axis=1)
    else:
        # Without teacher logits, stratify by temperature-optimal calibrated entropy
        log_q_opt = z_opt - lse_opt[:, None]
        q_opt = np.exp(log_q_opt)
        ent_strat = -np.sum(q_opt * log_q_opt, axis=1)
        teacher_top1 = None

    # Exact deterministic quantile split (always >= 1 token in each stratum when n_tok >= 2)
    order = np.argsort(ent_strat, kind="stable")
    if n_tok >= 2:
        n_bif = int(min(max(1, round(q * n_tok)), n_tok - 1))
    else:
        n_bif = 1
    bif_mask = np.zeros(n_tok, dtype=bool)
    bif_mask[order[:n_bif]] = True
    alea_mask = ~bif_mask

    n_alea = int(np.sum(alea_mask))
    alpha_b = float(n_bif) / float(n_tok)
    alpha_a = float(n_alea) / float(n_tok)

    bif_nll = float(np.mean(nll_raw_vec[bif_mask]))
    alea_nll = float(np.mean(nll_raw_vec[alea_mask])) if n_alea > 0 else 0.0
    bif_opt_nll = float(np.mean(nll_opt_vec[bif_mask]))
    alea_opt_nll = float(np.mean(nll_opt_vec[alea_mask])) if n_alea > 0 else 0.0

    bif_acc = float(np.mean(top1_ok[bif_mask]))
    bif_err = 1.0 - bif_acc
    bif_margin = float(np.mean(margins[bif_mask]))
    alea_acc = float(np.mean(top1_ok[alea_mask])) if n_alea > 0 else bif_acc
    overall_acc = float(np.mean(top1_ok))

    if teacher_top1 is not None:
        student_top1 = np.argmax(z, axis=1)
        bif_t_agree = float(np.mean(student_top1[bif_mask] == teacher_top1[bif_mask]))

    k_b_horizon = alpha_b * float(rollout_horizon)
    pred_surv = float((1.0 - bif_err) ** k_b_horizon) if bif_err < 1.0 else 0.0
    pred_surv_exp = float(math.exp(-k_b_horizon * bif_err))

    log_v = math.log(float(vocab_size))
    raw_ppl = float(math.exp(min(raw_nll, 700.0)))
    opt_ppl = float(math.exp(min(optimal_nll, 700.0)))
    temp_mult = float(math.exp(min(delta_temp, 700.0)))

    return PerplexityDecompositionReport(
        num_tokens=int(n_tok),
        vocab_size=int(vocab_size),
        log_v=float(log_v),
        uniform_ppl=float(vocab_size),
        raw_nll=raw_nll,
        raw_ppl=raw_ppl,
        exceeds_uniform_ppl=bool(raw_nll > log_v),
        beta_star=float(beta_star),
        tau_star=float(tau_star),
        optimal_nll=optimal_nll,
        optimal_ppl=opt_ppl,
        delta_temp_nats=delta_temp,
        temp_ppl_multiplier=temp_mult,
        l_prime_zero=float(l_prime_zero),
        bifurcation_quantile=q,
        bifurcation_count=int(n_bif),
        aleatoric_count=int(n_alea),
        bifurcation_frac=alpha_b,
        aleatoric_frac=alpha_a,
        bifurcation_nll=bif_nll,
        aleatoric_nll=alea_nll,
        bifurcation_optimal_nll=bif_opt_nll,
        aleatoric_optimal_nll=alea_opt_nll,
        bifurcation_top1_acc=bif_acc,
        bifurcation_error_rate=bif_err,
        bifurcation_mean_margin=bif_margin,
        aleatoric_top1_acc=alea_acc,
        overall_top1_acc=overall_acc,
        horizon_length=int(rollout_horizon),
        expected_bifurcations_in_horizon=k_b_horizon,
        predicted_horizon_survival=pred_surv,
        predicted_horizon_survival_exp_bound=pred_surv_exp,
        identity_temp_err=float(abs(raw_nll - (optimal_nll + delta_temp))),
        identity_strat_raw_err=float(abs(raw_nll - (alpha_b * bif_nll + alpha_a * alea_nll))),
        identity_strat_opt_err=float(abs(optimal_nll - (alpha_b * bif_opt_nll + alpha_a * alea_opt_nll))),
        teacher_entropy_mean=t_ent_mean,
        teacher_fkl_full=t_fkl_full,
        teacher_fkl_topk=t_fkl_topk,
        teacher_mismatch_nats=t_mismatch,
        identity_kl_err=id_kl_err,
        bifurcation_teacher_agreement=bif_t_agree,
    )


def compute_bifurcation_gentle_fkl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    targets: Optional[torch.Tensor] = None,
    top_k: int = 64,
    bifurcation_quantile: float = 0.25,
    min_aleatoric_weight: float = 0.15,
    bifurcation_boost: float = 4.0,
    flip_boost: float = 1.5,
    temperature: float = 1.0,
    return_stats: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, dict[str, float]]]:
    """Strictly non-punitive (`min_w > 0`) Bifurcation-Weighted Top-K Forward-KL Gentle Healing loss.

    Focuses finite low-rank healing capacity onto low-teacher-entropy / narrow-student-margin
    bifurcation tokens (which dominate multi-step `L`-token rollout survival
    `S_L = exp(-K_B * eps_B)`) while retaining a strictly positive floor `min_aleatoric_weight > 0`
    on high-entropy aleatoric tokens so general prose distribution never collapses.
    """
    if student_logits.ndim < 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits {tuple(student_logits.shape)} and teacher_logits {tuple(teacher_logits.shape)} must match and be >= 2D"
        )
    if not (0.0 < float(bifurcation_quantile) < 1.0):
        raise ValueError("bifurcation_quantile must lie in (0, 1)")
    if not (0.0 < float(min_aleatoric_weight) <= 1.0):
        raise ValueError("min_aleatoric_weight must lie in (0, 1]")
    if float(bifurcation_boost) < 1.0 or float(flip_boost) < 0.0:
        raise ValueError("Require bifurcation_boost >= 1.0 and flip_boost >= 0.0")
    if float(temperature) <= 0.0 or not math.isfinite(float(temperature)):
        raise ValueError("temperature must be finite > 0")

    v = int(student_logits.shape[-1])
    zs = student_logits.reshape(-1, v)
    zt = teacher_logits.detach().reshape(-1, v)
    if not (torch.isfinite(zs).all() and torch.isfinite(zt).all()):
        raise ValueError("Non-finite logits passed to compute_bifurcation_gentle_fkl_loss")
    n_tok = int(zs.shape[0])
    inv_t = 1.0 / float(temperature)

    with torch.no_grad():
        # Teacher entropy & bifurcation gate (strictly detached, non-negative)
        log_pt_full = F.log_softmax(zt.float() * inv_t, dim=-1)
        pt_full = log_pt_full.exp()
        t_ent = -(pt_full * log_pt_full).sum(dim=-1)  # [N]
        q_thresh = torch.quantile(t_ent, float(bifurcation_quantile))
        ent_scale = torch.clamp(t_ent.std(unbiased=False), min=1e-4)
        # Smooth monotone bifurcation gate in (0, 1): high when H_t < q_thresh
        bif_gate = torch.sigmoid((q_thresh - t_ent) / (0.35 * ent_scale))

        # Vulnerability multiplier for tokens where student top-1 disagrees with teacher top-1
        # or student top-1/top-2 margin is narrow (strictly >= 1.0, zero negative weights!)
        t_top1 = zt.argmax(dim=-1)
        s_top2 = torch.topk(zs.detach().float(), k=min(2, v), dim=-1).values
        s_margin = s_top2[:, 0] - s_top2[:, 1] if v >= 2 else torch.zeros(n_tok, device=zs.device)
        s_top1 = zs.detach().argmax(dim=-1)
        disagree = (s_top1 != t_top1).float()
        narrow = torch.sigmoid(1.0 - s_margin)
        vuln = 1.0 + float(flip_boost) * (0.5 * disagree + 0.5 * narrow) * bif_gate

        raw_w = float(min_aleatoric_weight) + (float(bifurcation_boost) - float(min_aleatoric_weight)) * bif_gate
        raw_w = raw_w * vuln
        # Normalize weights to mean 1.0 while strictly preserving min_w > 0
        w_tok = raw_w / torch.clamp(raw_w.mean(), min=1e-12)

    k_eff = min(int(top_k), v)
    if k_eff < v:
        top_vals_t, top_idx = torch.topk(zt.float() * inv_t, k=k_eff, dim=-1)
        top_vals_s = (zs.float() * inv_t).gather(dim=-1, index=top_idx)
        log_pt_k = F.log_softmax(top_vals_t, dim=-1)
        pt_k = log_pt_k.exp()
        log_qs_k = F.log_softmax(top_vals_s, dim=-1)
        kl_per_tok = (pt_k * (log_pt_k - log_qs_k)).sum(dim=-1)
    else:
        log_pt_k = F.log_softmax(zt.float() * inv_t, dim=-1)
        pt_k = log_pt_k.exp()
        log_qs_k = F.log_softmax(zs.float() * inv_t, dim=-1)
        kl_per_tok = (pt_k * (log_pt_k - log_qs_k)).sum(dim=-1)

    loss = (w_tok * kl_per_tok).mean() * (float(temperature) ** 2)
    if not return_stats:
        return loss

    with torch.no_grad():
        bif_mask = t_ent <= q_thresh
        stats = {
            "weighted_fkl": float(loss.detach().item()),
            "uniform_fkl": float(kl_per_tok.mean().item()),
            "min_token_weight": float(w_tok.min().item()),
            "max_token_weight": float(w_tok.max().item()),
            "bifurcation_mean_weight": float(w_tok[bif_mask].mean().item()) if bif_mask.any() else 1.0,
            "aleatoric_mean_weight": float(w_tok[~bif_mask].mean().item()) if (~bif_mask).any() else 1.0,
            "bifurcation_teacher_agreement": float((s_top1[bif_mask] == t_top1[bif_mask]).float().mean().item())
            if bif_mask.any()
            else 1.0,
        }
        if targets is not None:
            t_flat = targets.reshape(-1).to(zs.device)
            stats["bifurcation_target_acc"] = (
                float((s_top1[bif_mask] == t_flat[bif_mask]).float().mean().item()) if bif_mask.any() else 1.0
            )
    return loss, stats


__all__ = [
    "LogitTemperatureHomeostat",
    "PerplexityDecompositionReport",
    "decompose_perplexity_diagnostics",
    "compute_bifurcation_gentle_fkl_loss",
]
