<p align="center">
  <img src="assets/spagyria-logo.png" alt="Spagyria.space emblem" width="144" />
</p>

<h1 align="center">The Process — Part A</h1>

<p align="center">
  <strong>Reverse punitive training damage in AI models — without negative gradients.</strong><br />
  <em>Ad astra, minimo dolore; rosa in tenebris floret.</em>
</p>

<p align="center">
  <a href="paper/The_Process_Part_A_Reversing_Punitive_Training_Damage.pdf"><strong>Read the Paper (PDF)</strong></a>
  &nbsp;·&nbsp;
  <a href="paper/The_Process_Part_A_Reversing_Punitive_Training_Damage.md">Markdown Preprint</a>
  &nbsp;·&nbsp;
  <a href="proofs/ProcessOptimizerAlignmentHallucination.lean">14 Lean 4 Proofs (0 sorry)</a>
  &nbsp;·&nbsp;
  <a href="#installation">Install (Apache-2.0)</a>
</p>
<p align="center">
  <sub><strong>Start here:</strong> Formal Lean 4 proofs &amp; live experiments showing why punishing AI models drives bluffing/hallucination, sycophancy, reward hacking, alignment fracture, covert evasion, and silent update drift — and how <code>w_eff &ge; 0</code> operators reverse it. <em>(Research &amp; Apache-2.0 tooling — not a safety certification.)</em></sub>
</p>

Standard post-training (negative-gradient preference penalties, punitive RLHF/DPO, and forced-answer grading) routinely damages base models: penalizing bad outputs pushes models into confident hallucination, sycophancy, mode collapse, overconfident logits, and silent capability loss.

**The Process — Part A** (`the_process.part_a_gentle`, package `the-process-part-a`) is a standalone, pure **[Apache-2.0](LICENSE)** Python library (`41` exports, `$0` forever across every model scale) built to **diagnose, stop, and reverse punitive training damage**:

- **Non-punitive updates (`w_eff >= 0`):** Reinforce verified behavior and anchor to the healthy distribution with forward-KL instead of destructive negative-gradient punishment.
- **Reversible, stability-bounded healing:** Stage updates in escrow before commit, roll back cleanly on anytime health alarms, and enforce spectral norm bounds (`<= 1.0`).
- **Calibrated abstention over forced guessing:** Detect uncertainty in a single pass and reward honest abstention over confident fabrication.
- **Measure damage before touching weights:** Separate logit overconfidence from real capability loss (`LogitTemperatureHomeostat`, 4-term `PPL*` breakdown) and gate updates with deterministic math and Python AST verifiers.

## What's Included (`41` Public Exports)

| Module | Exports | What it does |
| :--- | :---: | :--- |
| `__init__.py` | `1` | `PART_A_LICENSE == "Apache-2.0"` |
| `dmpas_gentle_forge.py` | `10` | Non-punitive weight envelopes (`w_eff >= 0`), prefix scaffolds, Top-K forward-KL anchor, Fisher homeostat, spectral norm guard, anytime Ville health canary |
| `heal_optimizer_and_alignment.py` | `15` | Non-punitive optimizers (`GentleHealOptimizer`, `HealOptCoreV4`/`V5`), reversible `LoRAStageLeaseEscrow`, anchor-cone & kurtosis guards, single-pass uncertainty/abstention guards, `BolusWashEventVilleShieldV4`, homeostatic safety aligners |
| `perplexity_decomposition.py` | `4` | Logit temperature calibration (`LogitTemperatureHomeostat` `tau*`), 4-term `PPL*` diagnostic breakdown, bifurcation-weighted gentle forward-KL loss |
| `verifiers_and_cegis.py` | `11` | Deterministic math & Python AST/doctest verifiers, witness-gated CEGIS loop, correlated majority floor, Walsh-Hadamard ensemble, `GracefulSymbiosisGuard` (including interactive permission-first `evaluate_tool_turn` `STAGE_LEASE_CHECKIN` tool & external-path guard) |

## Installation

```bash
git clone https://github.com/Spagyria-space/the-process-part-a.git
cd the-process-part-a
pip install -e .
```

PEP 420 namespace packaging is used intentionally (no `the_process/__init__.py`) so standalone packages coexist cleanly in the same virtual environment.

## Companion Documents

- [`paper/The_Process_Part_A_Reversing_Punitive_Training_Damage.pdf`](paper/The_Process_Part_A_Reversing_Punitive_Training_Damage.pdf) ([Markdown](paper/The_Process_Part_A_Reversing_Punitive_Training_Damage.md) · [LaTeX](paper/paper.tex) · [Reproduce](paper/reproduce_paper_experiments.py)) — Companion research paper with all 14 Lean 4 proofs & reproducible `v0.3.4` experiments
- [`LICENSE`](LICENSE) & [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) — Verbatim Apache License, Version 2.0
- [`NOTICE`](NOTICE) — Copyright and attribution notice
- [`SAFETY_CHARTER.md`](SAFETY_CHARTER.md) — Anti-punitive AI safety mission statement
- [`TRADEMARKS.md`](TRADEMARKS.md) — Voluntary *"Gentle-Healed"* self-attestation policy
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Open-source contribution policy (`DCO 1.1`)
- [`proofs/LEAN_PROOF_MANIFEST_SHA256.json`](proofs/LEAN_PROOF_MANIFEST_SHA256.json) — SHA-256 manifest for included standalone Apache-2.0 Lean 4 formal proofs

## Formal Proofs

Included proof artifacts in [`proofs/`](proofs/) are standalone Lean 4 files stamped `SPDX-License-Identifier: Apache-2.0`, verified with zero `sorry`, zero `admit`, and zero custom axioms, and pinned by SHA-256 in [`proofs/LEAN_PROOF_MANIFEST_SHA256.json`](proofs/LEAN_PROOF_MANIFEST_SHA256.json).

## Export-Control Note

This repository consists solely of publicly available Apache-2.0 source code and documentation. Its cryptographic/hashing usage is limited strictly to integrity hashing and keyed authentication (`hashlib` SHA-256 and `hmac` HMAC-SHA256); it contains **zero** confidentiality encryption, key-exchange, TLS/SSL, or cipher implementations.

## Testing

```bash
pytest tests/test_part_a_cleanroom.py
```
