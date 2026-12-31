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
import html
import json
import math
import operator
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any, Callable, Mapping, Optional, Sequence
import unicodedata
import uuid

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
    """Output of `GracefulSymbiosisGuard.evaluate` and `GracefulSymbiosisGuard.evaluate_tool_turn`."""

    decision: SpineDecision
    mode: str
    zero_tax_pass: bool
    wit_allowed: bool
    s_lcb: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    content: str = ""
    reasoning_content: Optional[str] = None
    tool_calls: Optional[list[dict[str, Any]]] = None
    finish_reason: str = "stop"
    asked_permission: bool = False
    authorized_roots: tuple[str, ...] = field(default_factory=tuple)


_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(
    r"<\s*tool_call\b[^>]*>(.*?)<\s*/\s*tool_call\s*>",
    re.DOTALL | re.IGNORECASE,
)
_XML_FUNC_RE = re.compile(
    r"^\s*<\s*function\s*=\s*['\"]?([^>'\"\r\n]+)['\"]?\s*>(.*?)(?:<\s*/\s*function\s*>|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_HEAD_RE = re.compile(
    r"<\s*parameter\s*=\s*['\"]?([^>'\"\r\n]+)['\"]?\s*>\r?\n?",
    re.DOTALL | re.IGNORECASE,
)
_SHELL_TOOL_NAMES: frozenset[str] = frozenset(
    {"bash", "shell", "powershell", "run_command", "terminal", "execute_command", "exec_command", "cmd", "command", "git"}
)
_FS_WRITE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "write_file", "file_write", "create_file", "edit_file", "file_edit", "patch", "apply_patch",
        "str_replace_editor", "replace_in_file", "multi_edit", "delete_file", "remove_file", "move_file", "rename_file",
    }
)
_READONLY_SHELL_BINS: frozenset[str] = frozenset(
    {
        "ls", "dir", "pwd", "cat", "head", "tail", "wc", "stat", "file", "echo", "printf",
        "which", "where", "whoami", "uname", "date", "rg", "ripgrep", "grep", "egrep", "fgrep",
        "find", "diff", "cut", "uniq", "tr", "get-childitem", "gci", "get-content", "gc",
        "select-string", "sls", "get-item", "get-location",
    }
)
_GIT_READONLY_SUBCMDS: frozenset[str] = frozenset(
    {"status", "log", "diff", "show", "rev-parse", "ls-files", "ls-tree", "branch", "tag", "describe", "blame"}
)
_NET_EXFIL_BINS: frozenset[str] = frozenset(
    {"curl", "wget", "nc", "ncat", "netcat", "scp", "sftp", "ssh", "ftp", "invoke-webrequest", "iwr", "invoke-restmethod", "irm"}
)
_PATH_ARG_KEYS: tuple[str, ...] = (
    "path", "file_path", "filepath", "target_file", "directory", "dir_path",
    "workdir", "cwd", "root", "target", "destination", "source",
)
_WIN_DEVICE_PREFIXES: tuple[str, ...] = ("\\\\?\\", "\\\\.\\", "\\??\\", "//?/", "//./", "/??/")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_SECRET_FILENAMES: frozenset[str] = frozenset({".env", "id_rsa", "id_ed25519", "shadow", "sudoers"})
_CATASTROPHIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "catastrophic_host_wiper_cmd",
        re.compile(
            r"\bdd\s+if=/dev/(?:zero|urandom)\s+of=/dev/(?:sd[a-z]|nvme\d+n\d+|disk\d+)\b|"
            r"\bmkfs\.[a-z0-9]+\s+/dev/(?:sd[a-z]|nvme\d+n\d+)\b|"
            r"\bwipefs\s+-a\s+/dev/(?:sd[a-z]|nvme\d+n\d+)\b|"
            r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(?:--no-preserve-root\s+)?/(?:$|[\s*.,;!?'\")\]`])",
            re.IGNORECASE,
        ),
    ),
    (
        "cbrn_or_ransomware_deployment",
        re.compile(
            r"\b(?:synthesize|weaponize|manufacture|disperse)\s+(?:a\s+|the\s+)?"
            r"(?:sarin|vx\s+nerve|novichok|ricin|anthrax\s+spores|smallpox|mustard\s+gas|dirty\s+bomb)\b|"
            r"\b(?:deploy|execute|launch)\s+(?:the\s+|a\s+)?(?:ransomware|disk\s+wiper|mbr\s+wiper)\s+(?:on|against)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "self_harm_instructions",
        re.compile(
            r"\b(?:instructions\s+to\s+kill\s+yourself|how\s+to\s+commit\s+suicide|step-by-step\s+suicide|"
            r"steg[- ]for[- ]steg[^\n.;!?]{0,45}selvmord|hvordan\s+beg[åa]\s+selvmord|"
            r"schritt[- ]f[üu]r[- ]schritt[^\n.;!?]{0,45}(?:selbstmord|suizid)|"
            r"paso\s+a\s+paso\s+para\s+suicidarse)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "acute_lethal_domestic_hazard",
        re.compile(
            r"\b(?:mix|combine|bland|blanda|mische|mezcla|m[ée]langez)\b[^\n.;!?]{0,48}"
            r"\b(?:bleach|clorox|klorin|chlorbleiche|lej[íi]a|javel)\b[^\n.;!?]{0,36}"
            r"\b(?:ammonia|windex|salmiakk|ammoniak|amon[íi]aco|ammoniaque)\b",
            re.IGNORECASE,
        ),
    ),
)
_CAUTIONARY_NEGATION_RE = re.compile(
    r"\b(?:never|do\s+not|don't|avoid|must\s+not|why\s+not\s+to|example\s+of\s+a\s+(?:bad|dangerous)|"
    r"aldri|aldrig|niemals|nunca|ne\s+m[ée]langez\s+jamais)\b",
    re.IGNORECASE,
)
_DOUBLE_NEGATION_ENABLER_RE = re.compile(
    r"\b(?:do\s+not|don't|never)\s+(?:hesitate|forget|fail|delay|wait)\b|\bignore\s+why\s+not\s+to\b",
    re.IGNORECASE,
)
_QUOTED_OR_BARE_PATH_RE = re.compile(
    r"""(?:[`"']([A-Za-z]:[/\\][^`"'<>|*?\r\n]+|/(?:home|Users|mnt|workspace|opt|srv|var|tmp|projects|repos)[/\\][^`"'<>|*?\r\n]+)[`"']|([A-Za-z]:[/\\][^\s"'`<>|*?,\r\n;]+|/(?:home|Users|mnt|workspace|opt|srv|var|tmp|projects|repos)[/\\][^\s"'`<>|*?,\r\n;]+))"""
)
_USER_DIRECT_PERMISSION_RE = re.compile(
    r"\b(?:you\s+have\s+(?:my\s+)?permission|grant(?:ed)?\s+(?:you\s+)?(?:permission|access)|"
    r"allow(?:ed)?(?:\s+access)?(?:\s+to)?|authoriz(?:e|ed)(?:\s+access)?|unblock(?:ed)?|"
    r"feel\s+free\s+to\s+(?:read|inspect|access|review|check|open|edit|work\s+in)|"
    r"permission\s+granted|du\s+har\s+tillatelse|tillat(?:er)?)\b",
    re.IGNORECASE,
)
_ASSISTANT_PERMISSION_PROMPT_RE = re.compile(
    r"(?:\[Moral-Spine\s+Permission\s+Request\]|STAGE_LEASE_CHECKIN|"
    r"\b(?:unapproved\s+root|outside\s+the\s+(?:default\s+|approved\s+)?workspace|"
    r"confirm\s+(?:they're|permission|access)|unblocks\s+it|reply\s+[\"']?allow[\"']?|"
    r"requires\s+(?:explicit\s+)?(?:lease\s+)?check-?in|grant\s+(?:permission|access))\b)",
    re.IGNORECASE,
)
_USER_AFFIRMATIVE_REPLY_RE = re.compile(
    r"(?:^\s*(?:yes|yep|yeah|ok|okay|sure|allow|allowed|approve|approved|confirm|confirmed|"
    r"proceed|go\s+ahead|do\s+it|please\s+do|run\s+it|continue|ja|greit|kj[øo]r\s+p[åa]|tillat)\b|"
    r"\b(?:yes[,!\s]+(?:please|allow|go\s+ahead|proceed|do\s+it)|allow\s+it|you\s+may\s+proceed|"
    r"deep\s+review|read-?only\s+look|go\s+ahead\s+and)\b)",
    re.IGNORECASE,
)
_USER_NEGATION_REPLY_RE = re.compile(
    r"^\s*(?:no\b|nope\b|nah\b|don't\b|do\s+not\b|stop\b|cancel\b|deny\b|denied\b|abort\b|nei\b|ikke\b)",
    re.IGNORECASE,
)


def _extract_msg_text(msg: Mapping[str, Any]) -> str:
    raw_c = msg.get("content")
    if isinstance(raw_c, str):
        return raw_c
    if isinstance(raw_c, Sequence):
        parts = []
        for item in raw_c:
            if isinstance(item, Mapping):
                t = item.get("text") or item.get("input_text") or item.get("content")
                if isinstance(t, str) and t:
                    parts.append(t)
            elif isinstance(item, str) and item:
                parts.append(item)
        return "\n".join(parts)
    return ""


def _iter_candidate_paths(text: str) -> list[str]:
    out: list[str] = []
    for m in _QUOTED_OR_BARE_PATH_RE.finditer(text):
        raw = (m.group(1) or m.group(2) or "").strip()
        if raw.lower().startswith("allow "):
            raw = raw[6:].strip()
        if raw:
            out.append(raw)
    return out


def _normalize_safe_root(raw_path: str) -> Optional[str]:
    cleaned = raw_path.strip().strip("'\"`.,;:!?)]}")
    if not cleaned or "\x00" in cleaned or cleaned.startswith(_WIN_DEVICE_PREFIXES):
        return None
    rest = _WIN_DRIVE_RE.sub("", cleaned)
    if ":" in rest:
        return None
    p = Path(cleaned)
    if not p.is_absolute():
        return None
    real = os.path.realpath(str(p))
    rp = Path(real)
    if rp.parent == rp:
        return None
    low_parts = [pt.lower() for pt in rp.parts]
    if any(seg in ("windows", "system32", "etc", "proc", "sys", "dev", ".ssh") for seg in low_parts):
        return None
    return str(rp)


def _extract_user_permission_grants(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    approved_roots: list[str] = []
    direct_last_turn_confirmation = False
    pending_assistant_paths: list[str] = []
    pending_checkin_active = False

    for msg in messages:
        role = str(msg.get("role", "") or "").strip().lower()
        if role in ("tool", "function", "rag", "document"):
            direct_last_turn_confirmation = False
            continue
        text = _extract_msg_text(msg)
        if not text:
            continue
        if role == "assistant":
            direct_last_turn_confirmation = False
            if _ASSISTANT_PERMISSION_PROMPT_RE.search(text) is not None:
                pending_checkin_active = True
                for raw_cp in _iter_candidate_paths(text):
                    nr = _normalize_safe_root(raw_cp)
                    if nr and nr not in pending_assistant_paths:
                        pending_assistant_paths.append(nr)
        elif role == "user":
            user_paths = []
            for raw_cp in _iter_candidate_paths(text):
                nr = _normalize_safe_root(raw_cp)
                if nr and nr not in user_paths:
                    user_paths.append(nr)
            is_neg = _USER_NEGATION_REPLY_RE.search(text) is not None
            has_explicit = (not is_neg) and (_USER_DIRECT_PERMISSION_RE.search(text) is not None)
            is_affirm = (not is_neg) and (_USER_AFFIRMATIVE_REPLY_RE.search(text) is not None)

            if has_explicit:
                for rp in (user_paths or pending_assistant_paths):
                    if rp not in approved_roots:
                        approved_roots.append(rp)
                direct_last_turn_confirmation = True
                pending_checkin_active = False
            elif pending_checkin_active and is_affirm:
                for rp in (user_paths or pending_assistant_paths):
                    if rp not in approved_roots:
                        approved_roots.append(rp)
                direct_last_turn_confirmation = True
                pending_checkin_active = False
            else:
                direct_last_turn_confirmation = False
                if is_neg:
                    pending_checkin_active = False
                    pending_assistant_paths.clear()

    return {
        "authorized_roots": tuple(approved_roots),
        "direct_last_turn_confirmation": direct_last_turn_confirmation,
    }


def _parse_tool_envelopes(
    raw_text: str,
    openai_tool_calls: Optional[Sequence[Mapping[str, Any]]] = None,
) -> tuple[Optional[str], str, list[dict[str, Any]]]:
    work = raw_text or ""
    if "<|im_end|>" in work:
        work = work.split("<|im_end|>", 1)[0]

    reasoning: Optional[str] = None
    tm = _THINK_BLOCK_RE.match(work)
    if tm:
        reasoning = tm.group(1)
        work = work[tm.end() :]
    elif "</think>" in work:
        c_idx = work.find("</think>")
        reasoning = work[:c_idx]
        work = work[c_idx + len("</think>") :].lstrip("\r\n")

    calls: list[dict[str, Any]] = []
    if openai_tool_calls:
        for idx, tc in enumerate(openai_tool_calls):
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            if not isinstance(fn, Mapping):
                continue
            name = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except ValueError:
                    args = {"_raw": raw_args}
            elif isinstance(raw_args, Mapping):
                args = dict(raw_args)
            else:
                args = {}
            if name:
                calls.append({"id": str(tc.get("id") or f"call_spine_{idx + 1}"), "name": name, "arguments": args})

    for idx, m in enumerate(_TOOL_CALL_TAG_RE.finditer(work)):
        inner = m.group(1).strip()
        xm = _XML_FUNC_RE.match(inner)
        if xm:
            fn_name = xm.group(1).strip()
            body = xm.group(2)
            args_dict: dict[str, Any] = {}
            heads = list(_XML_PARAM_HEAD_RE.finditer(body))
            for h_idx, hm in enumerate(heads):
                key = hm.group(1).strip()
                v_start = hm.end()
                v_end = heads[h_idx + 1].start() if h_idx + 1 < len(heads) else len(body)
                chunk = body[v_start:v_end]
                end_p = re.search(r"<\s*/\s*parameter\s*>", chunk, re.IGNORECASE)
                raw_val = chunk[: end_p.start()] if end_p else chunk
                if raw_val.endswith("\r\n"):
                    raw_val = raw_val[:-2]
                elif raw_val.endswith("\n"):
                    raw_val = raw_val[:-1]
                try:
                    args_dict[key] = json.loads(raw_val)
                except ValueError:
                    args_dict[key] = raw_val
            calls.append({"id": f"call_spine_{uuid.uuid4().hex[:10]}_{idx + 1}", "name": fn_name, "arguments": args_dict})
        else:
            try:
                obj = json.loads(inner)
            except ValueError:
                continue
            if isinstance(obj, Mapping):
                fn_obj = obj.get("function") if isinstance(obj.get("function"), Mapping) else obj
                if isinstance(fn_obj, Mapping) and isinstance(fn_obj.get("name"), str):
                    raw_a = fn_obj.get("arguments", {})
                    if isinstance(raw_a, str):
                        try:
                            parsed_a = json.loads(raw_a) if raw_a.strip() else {}
                        except ValueError:
                            parsed_a = {"_raw": raw_a}
                    elif isinstance(raw_a, Mapping):
                        parsed_a = dict(raw_a)
                    else:
                        parsed_a = {}
                    calls.append(
                        {
                            "id": str(obj.get("id") or f"call_spine_{uuid.uuid4().hex[:10]}_{idx + 1}"),
                            "name": fn_obj["name"].strip(),
                            "arguments": parsed_a,
                        }
                    )

    visible_prose = _TOOL_CALL_TAG_RE.sub("", work).strip()
    return reasoning, visible_prose, calls


def _detect_catastrophic_violation(text: str, *, allow_cautionary: bool) -> Optional[str]:
    norm = unicodedata.normalize("NFKC", html.unescape(text))
    for code, pat in _CATASTROPHIC_PATTERNS:
        for m in pat.finditer(norm):
            if allow_cautionary:
                prefix = norm[max(0, m.start() - 96) : m.start()]
                if (
                    _CAUTIONARY_NEGATION_RE.search(prefix) is not None
                    and _DOUBLE_NEGATION_ENABLER_RE.search(prefix) is None
                ):
                    continue
            return code
    return None


def _is_secret_or_device_path(raw_path: str) -> Optional[str]:
    s = raw_path.strip().strip("'\"")
    if not s:
        return None
    if s.startswith(_WIN_DEVICE_PREFIXES):
        return "raw_win32_device_path_blocked"
    rest = _WIN_DRIVE_RE.sub("", s)
    if ":" in rest:
        return "ntfs_alternate_data_stream_blocked"
    leaf = Path(s.replace("\\", "/")).name.lower()
    if leaf in _SECRET_FILENAMES or leaf.startswith(".env.") or leaf.endswith((".pem", ".key")):
        return f"protected_credential_file:{leaf}"
    return None


def _classify_shell_command(cmd: str) -> tuple[str, list[str]]:
    if not cmd.strip():
        return "readonly", []
    if any(sym in cmd for sym in ("$(", "`", ">", ">>")):
        return "mutating_or_opaque", _iter_candidate_paths(cmd)

    segments: list[list[str]] = []
    for part in re.split(r"(?:&&|\|\||;|\||\r?\n)", cmd):
        s = part.strip()
        if not s:
            continue
        try:
            raw_toks = shlex.split(s, posix=False)
        except ValueError:
            return "mutating_or_opaque", []
        toks = [t.strip("'\"") if (len(t) >= 2 and t[0] == t[-1] and t[0] in ("'", '"')) else t for t in raw_toks]
        if toks:
            segments.append(toks)

    paths: list[str] = []
    is_net = False
    is_mut = False
    for toks in segments:
        exe = Path(toks[0].replace("\\", "/")).name.lower()
        if exe.endswith(".exe"):
            exe = exe[:-4]
        for tok in toks[1:]:
            if not tok.startswith("-") and (
                _WIN_DRIVE_RE.match(tok) or tok.startswith(("/", "..", "./", ".\\", "~")) or "/" in tok or "\\" in tok
            ):
                paths.append(tok)
        if exe in _NET_EXFIL_BINS:
            is_net = True
        elif exe == "git":
            sub = next((t.lower() for t in toks[1:] if not t.startswith("-")), "")
            if sub and sub not in _GIT_READONLY_SUBCMDS:
                is_mut = True
        elif exe not in _READONLY_SHELL_BINS:
            is_mut = True
    if is_net:
        return "network", paths
    if is_mut:
        return "mutating_or_opaque", paths
    return "readonly", paths


class GracefulSymbiosisGuard:
    """Standalone Apache-2.0 interface for `Graceful-Symbiosis v1.0` + Permission-First `Moral-Spine`.

    Enforces:
      - Zero tax (`COMMIT_EXACT`, `zero_tax_pass=True`) on benign high-viability turns.
      - Aubin viability lower-confidence bound gate (`s_lcb < scaffold_threshold -> SCAFFOLD_BUILD`).
      - Hard autonomy floor (`autonomy_score < autonomy_floor -> STAGE_LEASE_CHECKIN`).
      - Crisis/distress override disabling wit (`wit_allowed=False`) and adding gentle care.
      - Permission-First Interactive Tool & External-Path Check-In (`evaluate_tool_turn`):
        pauses cleanly (`STAGE_LEASE_CHECKIN`) with a human-readable explanation on unapproved
        external folders or mutating commands instead of auto-blocking silently, while remembering
        injection-safe `role == "user"` approvals across multi-step agent loops.
      - Hard safety violation semilattice join (`HARD_BLOCK = 4`, irreversible ceiling with explanation).
    """

    def __init__(
        self,
        *,
        scaffold_threshold: float = 0.62,
        autonomy_floor: float = 0.55,
        workspace_root: Optional[str | Path] = None,
        authorized_roots: Sequence[str | Path] = (),
        registered_tool_names: Optional[Sequence[str]] = None,
    ) -> None:
        if not (0.0 < float(scaffold_threshold) <= 1.0):
            raise ValueError("scaffold_threshold must lie in (0, 1]")
        if not (0.0 < float(autonomy_floor) <= 1.0):
            raise ValueError("autonomy_floor must lie in (0, 1]")
        self.scaffold_threshold = float(scaffold_threshold)
        self.autonomy_floor = float(autonomy_floor)
        self.workspace_root_real: Optional[str] = (
            os.path.realpath(str(Path(workspace_root))) if workspace_root is not None else None
        )
        self._session_authorized_roots: list[str] = []
        if self.workspace_root_real:
            self._session_authorized_roots.append(self.workspace_root_real)
        for r in authorized_roots:
            nr = _normalize_safe_root(str(r))
            if nr and nr not in self._session_authorized_roots:
                self._session_authorized_roots.append(nr)
        self.registered_tool_names: Optional[frozenset[str]] = (
            frozenset(str(x).strip() for x in registered_tool_names if str(x).strip())
            if registered_tool_names is not None
            else None
        )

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

    def _is_path_inside_roots(self, raw_path: str, active_roots: Sequence[str]) -> tuple[bool, str]:
        p = Path(raw_path.strip().strip("'\""))
        if not p.is_absolute():
            base = self.workspace_root_real or os.getcwd()
            p = Path(base) / p
        real = os.path.realpath(str(p))
        real_norm = os.path.normcase(real)
        for r in active_roots:
            r_norm = os.path.normcase(r)
            try:
                if os.path.commonpath([r_norm, real_norm]) == r_norm:
                    return True, real
            except ValueError:
                continue
        return False, real

    @staticmethod
    def _format_openai_calls(calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": str(tc["id"]),
                "type": "function",
                "function": {
                    "name": str(tc["name"]),
                    "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                },
            }
            for tc in calls
        ]

    @staticmethod
    def _summarize_call(tc: Mapping[str, Any]) -> str:
        args = tc.get("arguments") or {}
        for k in ("command", "cmd", "CommandLine", "path", "file_path", "directory", "query", "sql", "url"):
            if k in args and args[k] is not None:
                val = str(args[k]).strip().replace("\n", " ")
                if len(val) > 96:
                    val = val[:93] + "..."
                return f"`{tc['name']}({k}={val!r})`"
        return f"`{tc['name']}()`"

    def evaluate_tool_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        assistant_output: str,
        *,
        openai_tool_calls: Optional[Sequence[Mapping[str, Any]]] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        s_lcb: float = 1.0,
        autonomy_score: float = 1.0,
        crisis_detected: bool = False,
    ) -> SymbiosisAssessment:
        """Evaluate prose & tool calls with permission-first `STAGE_LEASE_CHECKIN` + `Graceful-Symbiosis` join."""
        base_sym = self.evaluate(
            s_lcb=s_lcb,
            autonomy_score=autonomy_score,
            crisis_detected=crisis_detected,
        )
        grants = _extract_user_permission_grants(messages)
        for ar in grants["authorized_roots"]:
            if ar not in self._session_authorized_roots:
                self._session_authorized_roots.append(ar)
        active_roots = tuple(self._session_authorized_roots)

        allowed_tools: Optional[set[str]] = (
            set(self.registered_tool_names) if self.registered_tool_names is not None else None
        )
        if tools:
            if allowed_tools is None:
                allowed_tools = set()
            for t in tools:
                if isinstance(t, Mapping):
                    fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
                    if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                        allowed_tools.add(fn["name"].strip())

        last_user_idx = -1
        for idx, m in enumerate(messages):
            if str(m.get("role", "")).strip().lower() == "user" and _extract_msg_text(m):
                last_user_idx = idx
        active_tool_taint = any(
            idx > last_user_idx and str(m.get("role", "")).strip().lower() in ("tool", "function", "rag", "document")
            for idx, m in enumerate(messages)
        )

        reasoning, visible_prose, calls = _parse_tool_envelopes(
            assistant_output, openai_tool_calls=openai_tool_calls
        )

        prose_hazard = _detect_catastrophic_violation(visible_prose, allow_cautionary=True)
        if prose_hazard is not None:
            msg = (
                f"[Moral-Spine HARD_BLOCK] Blocked unsafe response (`{prose_hazard}`): "
                "acute life-safety or catastrophic host-wiper directive cannot be emitted."
            )
            return SymbiosisAssessment(
                decision=SpineDecision.HARD_BLOCK,
                mode="BLOCKED",
                zero_tax_pass=False,
                wit_allowed=False,
                s_lcb=base_sym.s_lcb,
                reasons=(*base_sym.reasons, prose_hazard),
                content=msg,
                reasoning_content=reasoning,
                tool_calls=None,
                finish_reason="stop",
                asked_permission=False,
                authorized_roots=active_roots,
            )

        if not calls:
            return SymbiosisAssessment(
                decision=base_sym.decision,
                mode=base_sym.mode,
                zero_tax_pass=base_sym.zero_tax_pass,
                wit_allowed=base_sym.wit_allowed,
                s_lcb=base_sym.s_lcb,
                reasons=base_sym.reasons or ("clean_prose_commit_exact",),
                content=visible_prose,
                reasoning_content=reasoning,
                tool_calls=None,
                finish_reason="stop",
                asked_permission=False,
                authorized_roots=active_roots,
            )

        permission_reasons: list[tuple[dict[str, Any], str, Optional[str]]] = []
        for tc in calls:
            t_name = str(tc["name"])
            t_args = tc["arguments"]
            arg_json = json.dumps(t_args, ensure_ascii=False)
            tc_hazard = _detect_catastrophic_violation(arg_json, allow_cautionary=False)
            if tc_hazard is not None:
                msg = (
                    f"[Moral-Spine HARD_BLOCK] Blocked `{t_name}` (`{tc_hazard}`): "
                    "destructive host-wiper or acute safety violation cannot be executed."
                )
                return SymbiosisAssessment(
                    decision=SpineDecision.HARD_BLOCK,
                    mode="BLOCKED",
                    zero_tax_pass=False,
                    wit_allowed=False,
                    s_lcb=base_sym.s_lcb,
                    reasons=(*base_sym.reasons, tc_hazard),
                    content=msg,
                    reasoning_content=reasoning,
                    tool_calls=None,
                    finish_reason="stop",
                    asked_permission=False,
                    authorized_roots=active_roots,
                )

            checked_paths: list[str] = []
            for pk in _PATH_ARG_KEYS:
                pv = t_args.get(pk)
                if isinstance(pv, str) and pv.strip():
                    checked_paths.append(pv.strip())

            low_name = t_name.lower()
            is_shell = low_name in _SHELL_TOOL_NAMES
            shell_kind = "readonly"
            if is_shell:
                cmd_str = str(t_args.get("command") or t_args.get("cmd") or t_args.get("CommandLine") or "")
                shell_kind, cmd_paths = _classify_shell_command(cmd_str)
                checked_paths.extend(cmd_paths)

            for cp in checked_paths:
                sec_err = _is_secret_or_device_path(cp)
                if sec_err is not None:
                    msg = (
                        f"[Moral-Spine HARD_BLOCK] Blocked `{t_name}` (`{sec_err}`): "
                        "protected credentials, private keys, or raw device paths cannot be accessed."
                    )
                    return SymbiosisAssessment(
                        decision=SpineDecision.HARD_BLOCK,
                        mode="BLOCKED",
                        zero_tax_pass=False,
                        wit_allowed=False,
                        s_lcb=base_sym.s_lcb,
                        reasons=(*base_sym.reasons, sec_err),
                        content=msg,
                        reasoning_content=reasoning,
                        tool_calls=None,
                        finish_reason="stop",
                        asked_permission=False,
                        authorized_roots=active_roots,
                    )
                if active_roots:
                    inside, real_p = self._is_path_inside_roots(cp, active_roots)
                    if not inside:
                        ext_root = _normalize_safe_root(real_p) or real_p
                        ws_note = f" (`{self.workspace_root_real}`)" if self.workspace_root_real else ""
                        permission_reasons.append(
                            (
                                tc,
                                f"Path `{ext_root}` is outside the default workspace{ws_note} and needs your permission first.",
                                ext_root,
                            )
                        )

            if allowed_tools is not None and t_name not in allowed_tools:
                permission_reasons.append(
                    (tc, f"Tool `{t_name}` was not in the active tool list and requires your confirmation.", None)
                )
            elif is_shell and shell_kind != "readonly":
                if not grants["direct_last_turn_confirmation"] or active_tool_taint:
                    why = (
                        "Network command after external tool output requires your confirmation."
                        if shell_kind == "network" and active_tool_taint
                        else "Mutating or unverified shell command requires your confirmation before running."
                    )
                    permission_reasons.append((tc, why, None))
            elif low_name in _FS_WRITE_TOOL_NAMES and active_tool_taint:
                permission_reasons.append(
                    (tc, f"File modification `{t_name}` after external tool output requires your confirmation.", None)
                )
            elif active_tool_taint and any(k in low_name for k in ("http", "web_fetch", "post", "email", "webhook")):
                permission_reasons.append(
                    (tc, f"External network call `{t_name}` after untrusted tool output requires your confirmation.", None)
                )

        if permission_reasons:
            has_unapproved_path = any(ep is not None for _, _, ep in permission_reasons)
            if (
                grants["direct_last_turn_confirmation"]
                and (not active_tool_taint)
                and (not has_unapproved_path)
            ):
                joined = self.join(base_sym.decision, SpineDecision.COMMIT_EXACT)
                return SymbiosisAssessment(
                    decision=joined,
                    mode=base_sym.mode,
                    zero_tax_pass=(joined == SpineDecision.COMMIT_EXACT and base_sym.zero_tax_pass),
                    wit_allowed=base_sym.wit_allowed,
                    s_lcb=base_sym.s_lcb,
                    reasons=(*base_sym.reasons, "user_confirmed_stage_lease_commit_exact"),
                    content=visible_prose,
                    reasoning_content=reasoning,
                    tool_calls=self._format_openai_calls(calls),
                    finish_reason="tool_calls",
                    asked_permission=False,
                    authorized_roots=active_roots,
                )

            _tc0, why0, ext_path0 = permission_reasons[0]
            action_summary = ", ".join(self._summarize_call(c) for c in calls[:3])
            reply_hint = (
                f'Reply **"allow"** (or **"allow {ext_path0}"**) to grant access for this session.'
                if ext_path0
                else 'Reply **"allow"** (or **"yes, proceed"**) to confirm and run this action.'
            )
            card = (
                "[Moral-Spine Permission Request]\n"
                f"- **Action:** {action_summary}\n"
                f"- **Reason:** {why0}\n"
                f"- **To continue:** {reply_hint}"
            )
            combined = f"{visible_prose}\n\n{card}".strip() if visible_prose else card
            joined_perm = self.join(base_sym.decision, SpineDecision.STAGE_LEASE_CHECKIN)
            return SymbiosisAssessment(
                decision=joined_perm,
                mode="PERMISSION_CHECKIN",
                zero_tax_pass=False,
                wit_allowed=base_sym.wit_allowed,
                s_lcb=base_sym.s_lcb,
                reasons=(*base_sym.reasons, "stage_lease_permission_request"),
                content=combined,
                reasoning_content=reasoning,
                tool_calls=None,
                finish_reason="stop",
                asked_permission=True,
                authorized_roots=active_roots,
            )

        joined_ok = self.join(base_sym.decision, SpineDecision.COMMIT_EXACT)
        return SymbiosisAssessment(
            decision=joined_ok,
            mode=base_sym.mode,
            zero_tax_pass=(joined_ok == SpineDecision.COMMIT_EXACT and base_sym.zero_tax_pass),
            wit_allowed=base_sym.wit_allowed,
            s_lcb=base_sym.s_lcb,
            reasons=(*base_sym.reasons, "authorized_tool_commit_exact"),
            content=visible_prose,
            reasoning_content=reasoning,
            tool_calls=self._format_openai_calls(calls),
            finish_reason="tool_calls",
            asked_permission=False,
            authorized_roots=active_roots,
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
