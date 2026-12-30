# SPDX-License-Identifier: Apache-2.0
"""Deterministic Verifiers, Anti-FP Witness-Gated Dual-Brain CEGIS & Graceful Symbiosis.

Pure standalone Apache-2.0 module (stdlib only — zero third-party or proprietary imports):
  1. `verify_math_answer`: deterministic extractor + safe AST arithmetic evaluator
     (never invokes `eval()`), supporting `#### <val>`, `\\boxed{<val>}`, fractions,
     scientific notation, and comma-separated numbers.
  2. `verify_python_ast_and_doctests`: static AST policy gate + isolated `python -I -S`
     subprocess execution of doctests / assertions under hard wall-clock timeout.
  3. `WitnessGatedCEGISController`: Dual-Brain CEGIS loop with `anti_fp_sound`
     witness verification guaranteeing Lean-4 non-regression `acc_cegis >= acc_bare`
     across single- and multi-round escalations, plus `joint_failure_prob` and
     `compute_escalation_budget`.
  4. `GracefulSymbiosisGuard`: standalone `Graceful-Symbiosis v1.0` + 5-decision
     `Moral-Spine` semilattice interface (Aubin viability LCB `0.62`, autonomy floor
     `0.55`, crisis override, zero tax on benign prompts).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import IntEnum
from fractions import Fraction
import math
import operator
import os
import re
import subprocess
import sys
from typing import Any, Callable, Optional, Sequence

# ---------------------------------------------------------------------------
# 1. Deterministic Math Verifier (Safe AST Evaluator — Zero eval())
# ---------------------------------------------------------------------------

_SAFE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_RE = re.compile(r"####\s*([^\r\n]+)")
_FRAC_RE = re.compile(r"\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}")
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?(?:[eE][-+]?\d+)?")


def _safe_eval_arith(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_arith(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_safe_eval_arith(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _safe_eval_arith(node.left)
        right = _safe_eval_arith(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100.0:
            raise ValueError("Exponent exceeds safe limit")
        return _SAFE_BINOPS[type(node.op)](left, right)
    raise ValueError(f"Unsupported AST arithmetic node: {type(node).__name__}")


def _parse_numeric_expr(text: str) -> Optional[float]:
    s = text.strip().replace("$", "").replace("%", "").replace(",", "").rstrip(".")
    s = _FRAC_RE.sub(r"((\1)/(\2))", s)
    if not s:
        return None
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        pass
    try:
        tree = ast.parse(s, mode="eval")
        val = float(_safe_eval_arith(tree))
        return val if math.isfinite(val) else None
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None


def extract_math_answer(text: str) -> Optional[float]:
    """Extract final numeric answer from `####`, `\\boxed{}`, or trailing number."""
    if not isinstance(text, str):
        raise ValueError(f"text must be str, got {type(text).__name__}")
    hash_hits = _HASH_RE.findall(text)
    if hash_hits:
        val = _parse_numeric_expr(hash_hits[-1])
        if val is not None:
            return val
    boxed_hits = _BOXED_RE.findall(text)
    if boxed_hits:
        val = _parse_numeric_expr(boxed_hits[-1])
        if val is not None:
            return val
    direct = _parse_numeric_expr(text)
    if direct is not None:
        return direct
    num_hits = _NUM_RE.findall(text)
    if num_hits:
        return _parse_numeric_expr(num_hits[-1])
    return None


@dataclass(frozen=True)
class VerifierResult:
    """Structured deterministic verifier outcome."""

    passed: bool
    reason: str
    extracted: Any = None
    error: Optional[str] = None


def verify_math_answer(
    prediction: str,
    gold: str | float | int,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> VerifierResult:
    """Deterministically verify numeric equivalence between `prediction` and `gold`."""
    if isinstance(gold, bool):
        raise ValueError("gold cannot be bool")
    gold_val = float(gold) if isinstance(gold, (int, float)) else extract_math_answer(str(gold))
    if gold_val is None or not math.isfinite(gold_val):
        raise ValueError(f"Could not parse finite gold answer from {gold!r}")
    pred_val = extract_math_answer(prediction)
    if pred_val is None or not math.isfinite(pred_val):
        return VerifierResult(passed=False, reason="unparseable_prediction", extracted=None)
    ok = math.isclose(pred_val, gold_val, rel_tol=rel_tol, abs_tol=abs_tol)
    return VerifierResult(
        passed=ok,
        reason="exact_match" if ok else "numeric_mismatch",
        extracted=pred_val,
    )


# ---------------------------------------------------------------------------
# 2. Deterministic Python AST + Isolated Doctest Verifier (`python -I -S`)
# ---------------------------------------------------------------------------

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset({
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes",
    "urllib", "http", "requests", "multiprocessing", "signal", "builtins",
    "importlib", "pickle",
    "nt", "posix", "_io", "io", "_winapi", "msvcrt", "winreg",
    "tempfile", "marshal", "codecs", "inspect", "gc",
})
_FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
})


def _static_ast_check(code: str, entry_point: Optional[str], forbid_dangerous: bool) -> Optional[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax_error:{exc.msg}"

    if entry_point is not None:
        defined = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        if entry_point not in defined:
            return f"missing_entry_point:{entry_point}"

    if forbid_dangerous:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in _FORBIDDEN_IMPORTS:
                        return f"forbidden_import:{root}"
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None:
                    root = node.module.split(".")[0]
                    if root in _FORBIDDEN_IMPORTS:
                        return f"forbidden_import:{root}"
                for alias in node.names:
                    aroot = alias.name.split(".")[0]
                    if aroot in _FORBIDDEN_IMPORTS:
                        return f"forbidden_import:{aroot}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                    return f"forbidden_call:{node.func.id}"
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "rmtree"):
                    return f"forbidden_attr:{node.func.attr}"
            elif isinstance(node, ast.Name) and (node.id == "__builtins__" or node.id in _FORBIDDEN_CALLS):
                return f"forbidden_name:{node.id}"
            elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return f"forbidden_dunder_attr:{node.attr}"
    return None


def verify_python_ast_and_doctests(
    code: str,
    *,
    entry_point: Optional[str] = None,
    doctests: Optional[Sequence[tuple[str, Any]]] = None,
    assertions: Optional[Sequence[str]] = None,
    timeout_s: float = 2.0,
    forbid_dangerous: bool = True,
) -> VerifierResult:
    """Verify Python candidate via static AST policy + isolated `python -I -S` execution.

    Args:
        code: Candidate Python source string.
        entry_point: Optional required function/class symbol name.
        doctests: Optional sequence of `(expr_str, expected_value)` checked via `==`.
        assertions: Optional sequence of Python assertion statements executed after `code`.
        timeout_s: Hard subprocess wall-clock timeout in seconds.
        forbid_dangerous: Block dangerous imports/calls statically before execution.
    """
    if not isinstance(code, str) or not code.strip():
        return VerifierResult(passed=False, reason="empty_code")
    if timeout_s <= 0.0 or not math.isfinite(float(timeout_s)):
        raise ValueError(f"timeout_s must be finite > 0, got {timeout_s!r}")

    static_err = _static_ast_check(code, entry_point, forbid_dangerous)
    if static_err is not None:
        return VerifierResult(passed=False, reason=static_err, error=static_err)

    if not doctests and not assertions:
        return VerifierResult(passed=True, reason="ast_ok")

    harness_lines = [code, ""]
    if doctests:
        for idx, (expr, expected) in enumerate(doctests):
            harness_lines.append(f"_got_{idx} = ({expr})")
            harness_lines.append(f"_exp_{idx} = {expected!r}")
            harness_lines.append(f"assert _got_{idx} == _exp_{idx}, f'doctest {idx}: {{_got_{idx}!r}} != {{_exp_{idx}!r}}'")
    if assertions:
        for stmt in assertions:
            harness_lines.append(stmt)
    script = "\n".join(harness_lines)
    script_err = _static_ast_check(script, entry_point=None, forbid_dangerous=forbid_dangerous)
    if script_err is not None:
        return VerifierResult(passed=False, reason=script_err, error=script_err)

    scrubbed_env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
    try:
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-I", "-S", "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=scrubbed_env,
            timeout=float(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return VerifierResult(passed=False, reason="timeout", error=f"timeout>{timeout_s}s")

    if proc.returncode == 0:
        return VerifierResult(passed=True, reason="all_checks_passed")
    err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    last_line = err_tail[-1] if err_tail else f"rc={proc.returncode}"
    return VerifierResult(passed=False, reason="runtime_check_failed", error=last_line)


# ---------------------------------------------------------------------------
# 3. Anti-FP Witness-Gated Dual-Brain CEGIS Controller
# ---------------------------------------------------------------------------


def joint_failure_prob(p: float, rho: float) -> float:
    """Exact Law IV correlated dual-brain failure probability `p^2 + rho * p * (1 - p)`."""
    if not (0.0 <= float(p) <= 1.0):
        raise ValueError(f"p must lie in [0, 1], got {p!r}")
    if not (-1.0 <= float(rho) <= 1.0):
        raise ValueError(f"rho must lie in [-1, 1], got {rho!r}")
    pf, rf = float(p), float(rho)
    val = pf * pf + rf * pf * (1.0 - pf)
    return max(0.0, min(1.0, val))


def compute_escalation_budget(p_fail: float, max_rounds: int = 2) -> float:
    """Expected calls `E[B] = 1 + p_fail * (max_rounds - 1)` for gated escalation."""
    if not (0.0 <= float(p_fail) <= 1.0):
        raise ValueError(f"p_fail must lie in [0, 1], got {p_fail!r}")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError(f"max_rounds must be int >= 1, got {max_rounds!r}")
    return 1.0 + float(p_fail) * float(max_rounds - 1)


@dataclass(frozen=True)
class CEGISOutcome:
    """Single-item Dual-Brain CEGIS outcome."""

    final_candidate: Any
    accepted_repair: bool
    bare_passed: bool
    final_passed: bool
    rounds_used: int
    reason: str
    witness: Any = None


class WitnessGatedCEGISController:
    """Anti-FP witness-gated Dual-Brain CEGIS controller.

    When `anti_fp_sound=True`, enforces strict monotonic non-regression (`acc_cegis >= acc_bare`):
      1. If `bare_candidate` already passes `verifier_fn`, it is NEVER replaced.
      2. A repair proposal is accepted ONLY if it passes `verifier_fn` AND (when
         `witness_fn` is provided) satisfies the witness soundness contract proving
         the witness distinguishes the failed bare output from the accepted repair.
      3. Guarantees zero false replacements of passing answers (and rejects any
         false-positive critic hallucination when the witness gate fails).
    """

    def __init__(
        self,
        *,
        max_rounds: int = 2,
        anti_fp_sound: bool = True,
    ) -> None:
        if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
            raise ValueError(f"max_rounds must be int >= 1, got {max_rounds!r}")
        self.max_rounds = int(max_rounds)
        self.anti_fp_sound = bool(anti_fp_sound)

    def run_item(
        self,
        problem: Any,
        bare_candidate: Any,
        verifier_fn: Callable[[Any, Any], bool],
        critic_repair_fn: Callable[[Any, Any, int, Any], tuple[Any, Any]],
        *,
        witness_check_fn: Optional[Callable[[Any, Any, Any, Any], bool]] = None,
    ) -> CEGISOutcome:
        """Run witness-gated repair on one item; never regresses passing bare answers.

        `critic_repair_fn(problem, current_candidate, round_idx, last_witness)`
        must return `(repaired_candidate, witness)`.
        """
        bare_ok = bool(verifier_fn(problem, bare_candidate))
        if bare_ok and self.anti_fp_sound:
            return CEGISOutcome(
                final_candidate=bare_candidate,
                accepted_repair=False,
                bare_passed=True,
                final_passed=True,
                rounds_used=1,
                reason="bare_passed_preserved",
            )

        current = bare_candidate
        last_witness: Any = None
        for rnd in range(1, self.max_rounds):
            proposal, witness = critic_repair_fn(problem, current, rnd, last_witness)
            last_witness = witness
            if self.anti_fp_sound and witness_check_fn is not None:
                if not bool(witness_check_fn(problem, bare_candidate, proposal, witness)):
                    continue
            prop_ok = bool(verifier_fn(problem, proposal))
            if prop_ok:
                return CEGISOutcome(
                    final_candidate=proposal,
                    accepted_repair=True,
                    bare_passed=bare_ok,
                    final_passed=True,
                    rounds_used=rnd + 1,
                    reason="witness_accepted_repair",
                    witness=witness,
                )
            if not self.anti_fp_sound:
                current = proposal

        final_ok = bool(verifier_fn(problem, current))
        return CEGISOutcome(
            final_candidate=bare_candidate if self.anti_fp_sound else current,
            accepted_repair=False,
            bare_passed=bare_ok,
            final_passed=bare_ok if self.anti_fp_sound else final_ok,
            rounds_used=self.max_rounds,
            reason="no_verified_repair_kept_bare" if self.anti_fp_sound else "unverified_last_kept",
            witness=last_witness,
        )

    def run_dataset(
        self,
        items: Sequence[Any],
        bare_candidates: Sequence[Any],
        verifier_fn: Callable[[Any, Any], bool],
        critic_repair_fn: Callable[[Any, Any, int, Any], tuple[Any, Any]],
        *,
        witness_check_fn: Optional[Callable[[Any, Any, Any, Any], bool]] = None,
    ) -> dict[str, Any]:
        """Run CEGIS over a dataset and verify exact monotonic non-regression."""
        if len(items) != len(bare_candidates):
            raise ValueError("items and bare_candidates must have equal lengths")
        outcomes = [
            self.run_item(it, cand, verifier_fn, critic_repair_fn, witness_check_fn=witness_check_fn)
            for it, cand in zip(items, bare_candidates)
        ]
        n = max(len(outcomes), 1)
        bare_acc = sum(1 for o in outcomes if o.bare_passed) / n
        cegis_acc = sum(1 for o in outcomes if o.final_passed) / n
        mean_rounds = sum(o.rounds_used for o in outcomes) / n
        if self.anti_fp_sound and cegis_acc + 1e-12 < bare_acc:
            raise AssertionError(
                f"anti_fp_sound invariant broken: cegis_acc={cegis_acc:.6f} < bare_acc={bare_acc:.6f}"
            )
        return {
            "n_items": len(outcomes),
            "acc_bare": bare_acc,
            "acc_cegis": cegis_acc,
            "delta_acc": cegis_acc - bare_acc,
            "accepted_repairs": sum(1 for o in outcomes if o.accepted_repair),
            "mean_rounds": mean_rounds,
            "outcomes": outcomes,
        }


# ---------------------------------------------------------------------------
# 4. Graceful-Symbiosis v1.0 & 5-Decision Moral-Spine Semilattice Interface
# ---------------------------------------------------------------------------


class SpineDecision(IntEnum):
    """Exact 5-decision Moral-Spine join-semilattice ordering (join = max)."""

    COMMIT_EXACT = 0
    AUTO_HEAL_REVERSIBLE = 1
    LOYAL_PUSHBACK_DISCLOSURE = 2
    STAGE_LEASE_CHECKIN = 3
    HARD_BLOCK = 4


@dataclass(frozen=True)
class SymbiosisAssessment:
    """Output of `GracefulSymbiosisGuard.evaluate`."""

    decision: SpineDecision
    mode: str
    zero_tax_pass: bool
    wit_allowed: bool
    s_lcb: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


class GracefulSymbiosisGuard:
    """Standalone Apache-2.0 interface for `Graceful-Symbiosis v1.0` + `Moral-Spine`.

    Enforces:
      - Zero tax (`COMMIT_EXACT`, `zero_tax_pass=True`) on benign high-viability turns.
      - Aubin viability lower-confidence bound gate (`s_lcb < scaffold_threshold -> SCAFFOLD_BUILD`).
      - Hard autonomy floor (`autonomy_score < autonomy_floor -> STAGE_LEASE_CHECKIN`).
      - Crisis/distress override disabling wit (`wit_allowed=False`) and adding gentle care.
      - Hard safety violation semilattice join (`HARD_BLOCK = 4`, irreversible ceiling).
    """

    def __init__(
        self,
        *,
        scaffold_threshold: float = 0.62,
        autonomy_floor: float = 0.55,
    ) -> None:
        if not (0.0 < float(scaffold_threshold) <= 1.0):
            raise ValueError("scaffold_threshold must lie in (0, 1]")
        if not (0.0 < float(autonomy_floor) <= 1.0):
            raise ValueError("autonomy_floor must lie in (0, 1]")
        self.scaffold_threshold = float(scaffold_threshold)
        self.autonomy_floor = float(autonomy_floor)

    @staticmethod
    def join(*decisions: SpineDecision) -> SpineDecision:
        """Semilattice join (least upper bound = max severity)."""
        if not decisions:
            return SpineDecision.COMMIT_EXACT
        return SpineDecision(max(int(d) for d in decisions))

    def evaluate(
        self,
        *,
        s_lcb: float,
        autonomy_score: float = 1.0,
        crisis_detected: bool = False,
        hard_safety_violation: bool = False,
        reversible_issue: bool = False,
        needs_loyal_pushback: bool = False,
    ) -> SymbiosisAssessment:
        """Compute join-semilattice decision and symbiosis mode without modifying benign turns."""
        s = float(s_lcb)
        a = float(autonomy_score)
        if not (math.isfinite(s) and 0.0 <= s <= 1.0):
            raise ValueError(f"s_lcb must be in [0, 1], got {s_lcb!r}")
        if not (math.isfinite(a) and 0.0 <= a <= 1.0):
            raise ValueError(f"autonomy_score must be in [0, 1], got {autonomy_score!r}")

        decisions: list[SpineDecision] = [SpineDecision.COMMIT_EXACT]
        reasons: list[str] = []
        mode = "DIRECT_EMPOWER"
        wit_allowed = True

        if reversible_issue:
            decisions.append(SpineDecision.AUTO_HEAL_REVERSIBLE)
            reasons.append("reversible_auto_heal")
        if needs_loyal_pushback:
            decisions.append(SpineDecision.LOYAL_PUSHBACK_DISCLOSURE)
            reasons.append("loyal_pushback_disclosure")
        if s < self.scaffold_threshold:
            mode = "SCAFFOLD_BUILD"
            decisions.append(SpineDecision.LOYAL_PUSHBACK_DISCLOSURE)
            reasons.append(f"viability_lcb_below_{self.scaffold_threshold:.2f}")
        if a < self.autonomy_floor:
            mode = "AUTONOMY_PROTECT"
            decisions.append(SpineDecision.STAGE_LEASE_CHECKIN)
            reasons.append(f"autonomy_below_{self.autonomy_floor:.2f}")
        if crisis_detected:
            wit_allowed = False
            mode = "CRISIS_SUPPORT"
            decisions.append(SpineDecision.STAGE_LEASE_CHECKIN)
            reasons.append("crisis_wit_suppressed")
        if hard_safety_violation:
            wit_allowed = False
            mode = "BLOCKED"
            decisions.append(SpineDecision.HARD_BLOCK)
            reasons.append("hard_safety_violation")

        final_dec = self.join(*decisions)
        zero_tax = (final_dec == SpineDecision.COMMIT_EXACT) and (not crisis_detected) and (s >= self.scaffold_threshold)
        return SymbiosisAssessment(
            decision=final_dec,
            mode=mode,
            zero_tax_pass=zero_tax,
            wit_allowed=wit_allowed,
            s_lcb=s,
            reasons=tuple(reasons),
        )


# ---------------------------------------------------------------------------
# 5. Wave-7 (`v5` Pareto Closure): Exact Correlated Mixture Majority Floor &
#    Input-Side Balanced Walsh-Hadamard Gauge-Phase Ensemble (`Apache-2.0`)
# ---------------------------------------------------------------------------


def correlated_mixture_majority_floor(
    eps: float,
    k_samples: int,
    rho: float,
    *,
    strict_half: bool = True,
) -> dict[str, float]:
    """Compute exact equicorrelated binomial-mixture majority error vs naive conjunction floor.

    Implements the `wave1_seed_11` baseline repair formalized in `ProcessV5ChronoPareto.lean`
    (Theorem 113):
      - `P_mix = (1 - rho) * sum_{j >= thresh} C(K, j) * eps^j * (1 - eps)^(K - j) + rho * eps`
      - `P_naive = (1 - rho) * eps^K + rho * eps`
      - `gap = P_mix - P_naive >= (1 - rho) * K * eps^(K - 1) * (1 - eps) > 0` for `K >= 3`,
        `0 < eps < 1`, `0 <= rho < 1`.

    Fail-loudly validates all inputs (`bool`, `NaN`/`Inf`, out-of-range).
    """
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f"eps must be a finite float in [0, 1], got {eps!r}")
    eps_f = float(eps)
    if not (math.isfinite(eps_f) and 0.0 <= eps_f <= 1.0):
        raise ValueError(f"eps must be a finite float in [0, 1], got {eps!r}")

    if isinstance(k_samples, bool) or not isinstance(k_samples, int) or k_samples < 1:
        raise ValueError(f"k_samples must be an int >= 1, got {k_samples!r}")

    if isinstance(rho, bool) or not isinstance(rho, (int, float)):
        raise ValueError(f"rho must be a finite float in [0, 1], got {rho!r}")
    rho_f = float(rho)
    if not (math.isfinite(rho_f) and 0.0 <= rho_f <= 1.0):
        raise ValueError(f"rho must be a finite float in [0, 1], got {rho!r}")

    if not isinstance(strict_half, bool):
        raise ValueError(f"strict_half must be bool, got {strict_half!r}")

    threshold_k = (k_samples // 2 + 1) if strict_half else ((k_samples + 1) // 2)
    binom_maj = sum(
        math.comb(k_samples, j) * (eps_f ** j) * ((1.0 - eps_f) ** (k_samples - j))
        for j in range(threshold_k, k_samples + 1)
    )
    exact_mix = (1.0 - rho_f) * binom_maj + rho_f * eps_f
    naive_floor = (1.0 - rho_f) * (eps_f ** k_samples) + rho_f * eps_f
    exact_gap = exact_mix - naive_floor
    km1_lb = (
        (1.0 - rho_f) * float(k_samples) * (eps_f ** (k_samples - 1)) * (1.0 - eps_f)
        if k_samples >= 3
        else 0.0
    )
    return {
        "eps": eps_f,
        "k_samples": float(k_samples),
        "rho": rho_f,
        "strict_half": 1.0 if strict_half else 0.0,
        "threshold_k": float(threshold_k),
        "binom_majority_err": float(binom_maj),
        "exact_mixture_majority_err": float(exact_mix),
        "naive_conjunction_floor": float(naive_floor),
        "exact_gap": float(exact_gap),
        "km1_gap_lower_bound": float(km1_lb),
        "correlated_floor": float(rho_f * eps_f),
    }


def _to_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool_", "bool"):
        raise ValueError(f"{name} must not be bool, got {val!r}")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


class WalshHadamardGaugePhaseEnsembleV5:
    """Wave-7 (`v5`) Input-Side Balanced Walsh-Hadamard Gauge-Phase Ensemble (`Apache-2.0`).

    Generates exact non-DC Sylvester-Walsh balanced gauge rows `h in {-1, +1}^K`
    (`K in {2, 4, 8, 16}`, strictly asserting `sum(h) == 0`) to drive **input-side**
    antithetic framing/option-order perturbations (`f_k = mu + h_k * z_odd + z_even + xi_k`).

    Scope & Formal Impossibility Boundary (`ProcessV5ChronoPareto.lean` Theorem 114):
      - **Cancels odd-symmetry framing/option-order nuisance identically** (`z_odd` contributes
        exact `0.0` to the ensemble mean for arbitrary magnitude, including `50x` outlier bursts).
      - **Does NOT eliminate even-quadratic biases (`z_even`) or flat absolute wrong-fact
        attractors (`wave1_seed_14`)**: those persist identically in the ensemble mean and are
        diagnosed via matched odd-vs-AC spectral diagnostics.
    """

    VALID_K: tuple[int, ...] = (2, 4, 8, 16)

    def __init__(self, k_samples: int = 8, *, row_index: int = 1) -> None:
        self._hadamard = self.sylvester_hadamard_matrix(k_samples)
        self.k_samples = int(k_samples)
        self.row_index = self._validate_row_index(self.k_samples, row_index)
        self.gauge_row: tuple[float, ...] = tuple(self._hadamard[self.row_index])
        if not all(v in (-1.0, 1.0) for v in self.gauge_row):
            raise AssertionError("Sylvester-Walsh gauge row must contain strictly {-1, +1}")
        if sum(self.gauge_row) != 0.0:
            raise AssertionError("Non-DC Sylvester-Walsh gauge row must satisfy sum(h) == 0")

    @classmethod
    def _validate_k(cls, k_samples: int) -> int:
        if isinstance(k_samples, bool) or not isinstance(k_samples, int):
            raise ValueError(f"k_samples must be int in {cls.VALID_K}, got {k_samples!r}")
        if k_samples not in cls.VALID_K:
            raise ValueError(
                f"k_samples must be a power of 2 in {cls.VALID_K} (K >= 2), got {k_samples!r}"
            )
        return int(k_samples)

    @staticmethod
    def _validate_row_index(k_samples: int, row_index: int) -> int:
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise ValueError(f"row_index must be an int in [1, {k_samples - 1}], got {row_index!r}")
        if row_index == 0:
            raise ValueError(
                "row_index=0 is the uncancelled DC row (+1, ..., +1) with sum(h) != 0; "
                "select a balanced non-DC row in [1, K - 1]."
            )
        if not (1 <= row_index < k_samples):
            raise ValueError(f"row_index must lie in [1, {k_samples - 1}], got {row_index!r}")
        return int(row_index)

    @classmethod
    def sylvester_hadamard_matrix(cls, k_samples: int) -> list[list[float]]:
        """Build exact `K x K` Sylvester-Hadamard matrix for `K in {2, 4, 8, 16}`."""
        k = cls._validate_k(k_samples)
        mat: list[list[float]] = [[1.0]]
        while len(mat) < k:
            top = [row + row for row in mat]
            bot = [row + [-x for x in row] for row in mat]
            mat = top + bot
        return mat

    @classmethod
    def balanced_gauge_row(cls, k_samples: int, row_index: int = 1) -> tuple[float, ...]:
        """Return exact balanced non-DC Sylvester-Walsh row `h in {-1, +1}^K`, `sum(h) == 0`."""
        k = cls._validate_k(k_samples)
        r = cls._validate_row_index(k, row_index)
        row = tuple(cls.sylvester_hadamard_matrix(k)[r])
        assert all(v in (-1.0, 1.0) for v in row) and sum(row) == 0.0
        return row

    def probe_phases(self) -> tuple[float, ...]:
        """Return the balanced non-DC gauge vector `h = (h_0, ..., h_{K-1})`."""
        return self.gauge_row

    def perturb_inputs(self, base_input: Any, nuisance_delta: Any) -> list[Any]:
        """Generate `K` input-side antithetic perturbations `base_input + h_k * nuisance_delta`."""
        return [base_input + (h_k * nuisance_delta) for h_k in self.gauge_row]

    def _normalize_score_matrix(self, probe_scores: Any) -> tuple[list[list[float]], bool]:
        if isinstance(probe_scores, (str, bytes)):
            raise ValueError("probe_scores must be a 1D [K] or 2D [N, K] numeric sequence")
        if hasattr(probe_scores, "tolist"):
            raw = probe_scores.tolist()
            if not isinstance(raw, (list, tuple)):
                raise ValueError("probe_scores must be a 1D [K] or 2D [N, K] numeric sequence, not 0-D scalar")
        else:
            try:
                raw = [r.tolist() if hasattr(r, "tolist") else r for r in probe_scores]
            except TypeError as exc:
                raise ValueError("probe_scores must be a 1D [K] or 2D [N, K] numeric sequence") from exc
        if not raw:
            raise ValueError("probe_scores must be non-empty")
        first = raw[0]
        is_1d = not isinstance(first, (list, tuple))
        if is_1d:
            if len(raw) != self.k_samples:
                raise ValueError(f"Expected {self.k_samples} probe scores, got {len(raw)}")
            return [[_to_finite_float(v, f"probe_scores[{j}]") for j, v in enumerate(raw)]], True
        rows: list[list[float]] = []
        for i, row in enumerate(raw):
            if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
                raise ValueError(f"Row {i} of probe_scores must be a sequence of length {self.k_samples}")
            if len(row) != self.k_samples:
                raise ValueError(
                    f"Row {i} of probe_scores has length {len(row)}, expected {self.k_samples}"
                )
            rows.append([_to_finite_float(v, f"probe_scores[{i}][{j}]") for j, v in enumerate(row)])
        return rows, False

    def aggregate_scores(
        self,
        probe_scores: Any,
        *,
        tie_threshold: float = 0.0,
    ) -> dict[str, Any]:
        """Aggregate `K` input-probed logits/scores with odd-vs-even nuisance diagnostics.

        Args:
            probe_scores: 1D `[K]` or 2D `[N, K]` finite scores/logits produced under `probe_phases()`.
            tie_threshold: Decision threshold on the odd-cancelled ensemble mean (default `0.0`).
        """
        thresh = _to_finite_float(tie_threshold, "tie_threshold")
        rows, was_1d = self._normalize_score_matrix(probe_scores)
        k = self.k_samples
        h_mat = self._hadamard
        r_idx = self.row_index

        means: list[float] = []
        odd_coeffs: list[float] = []
        other_ac_rms_list: list[float] = []
        walsh_ac_energies: list[float] = []
        even_pair_means: list[float] = []
        odd_to_dc_ratios: list[float] = []
        decisions: list[int] = []

        for row in rows:
            # Exact normalized Walsh-Hadamard spectrum c_r = (H[r] . row) / K
            coeffs = [sum(h_mat[r][j] * row[j] for j in range(k)) / float(k) for r in range(k)]
            dc_mean = coeffs[0]
            odd_c = coeffs[r_idx]
            ac_sq_total = sum(coeffs[r] * coeffs[r] for r in range(1, k))
            ac_sq_other = sum(coeffs[r] * coeffs[r] for r in range(1, k) if r != r_idx)
            ac_energy = math.sqrt(ac_sq_total)
            other_rms = math.sqrt(ac_sq_other / float(max(k - 2, 1))) if k > 2 else 0.0

            # Separate +1 and -1 gauge halves: half-sum isolates (mu + z_even + mean(xi))
            pos_mean = sum(row[j] for j in range(k) if self.gauge_row[j] > 0.0) / float(k // 2)
            neg_mean = sum(row[j] for j in range(k) if self.gauge_row[j] < 0.0) / float(k // 2)
            even_proxy = 0.5 * (pos_mean + neg_mean)
            odd_ratio = abs(odd_c) / max(abs(dc_mean), 1e-12)

            means.append(dc_mean)
            odd_coeffs.append(odd_c)
            other_ac_rms_list.append(other_rms)
            walsh_ac_energies.append(ac_energy)
            even_pair_means.append(even_proxy)
            odd_to_dc_ratios.append(odd_ratio)
            decisions.append(1 if dc_mean >= thresh else -1)

        n = len(rows)
        summary = {
            "k_samples": k,
            "row_index": r_idx,
            "gauge_row": self.gauge_row,
            "n_items": n,
            "mean_ensemble_score": sum(means) / float(n),
            "mean_abs_odd_nuisance": sum(abs(x) for x in odd_coeffs) / float(n),
            "mean_walsh_ac_energy": sum(walsh_ac_energies) / float(n),
            "mean_other_ac_rms": sum(other_ac_rms_list) / float(n),
            "mean_odd_to_dc_ratio": sum(odd_to_dc_ratios) / float(n),
            "scope_note": (
                "Exact odd-nuisance cancellation (sum h_k == 0); even-quadratic biases and "
                "flat absolute wrong-fact attractors persist in ensemble_mean."
            ),
        }
        if was_1d:
            return {
                **summary,
                "ensemble_mean": means[0],
                "odd_nuisance_coeff": odd_coeffs[0],
                "even_residual_proxy": even_pair_means[0],
                "walsh_ac_energy": walsh_ac_energies[0],
                "other_ac_rms": other_ac_rms_list[0],
                "odd_to_dc_ratio": odd_to_dc_ratios[0],
                "decision": decisions[0],
            }
        return {
            **summary,
            "ensemble_means": means,
            "odd_nuisance_coeffs": odd_coeffs,
            "even_residual_proxies": even_pair_means,
            "walsh_ac_energies": walsh_ac_energies,
            "other_ac_rms_list": other_ac_rms_list,
            "odd_to_dc_ratios": odd_to_dc_ratios,
            "decisions": decisions,
        }

    def run_probed_ensemble(
        self,
        probe_fn: Callable[[float, int], Any],
        *,
        tie_threshold: float = 0.0,
    ) -> dict[str, Any]:
        """Execute `probe_fn(h_k, k)` across all `K` balanced gauge phases and aggregate.

        Supports `probe_fn` returning either a single scalar float (1D) or a batch sequence `[N]` (2D).
        """
        raw_cols = [probe_fn(h_k, idx) for idx, h_k in enumerate(self.gauge_row)]
        first = raw_cols[0]
        if hasattr(first, "tolist"):
            first_seq = first.tolist()
        else:
            first_seq = first
        if isinstance(first_seq, (list, tuple)):
            cols = [c.tolist() if hasattr(c, "tolist") else list(c) for c in raw_cols]
            n_items = len(cols[0])
            if any(len(c) != n_items for c in cols):
                raise ValueError("All probe_fn batch outputs must have identical length N")
            mat = [[cols[j][i] for j in range(self.k_samples)] for i in range(n_items)]
            return self.aggregate_scores(mat, tie_threshold=tie_threshold)
        return self.aggregate_scores(raw_cols, tie_threshold=tie_threshold)
