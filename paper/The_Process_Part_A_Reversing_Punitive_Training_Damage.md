<!-- SPDX-License-Identifier: Apache-2.0 -->

# Reversing Punitive Training Damage in AI Models

### Machine-Checked Lean 4 Proofs and Non-Punitive Operators for Hallucination, Continual Optimization, and Homeostatic Safety Alignment

**Author:** Roy-Helge Sæternes Olsen (`Spagyria.space` · `royh@spagyria.space`)  
**Code & Lean 4 Proofs (`Apache-2.0`):** https://github.com/Spagyria-space/the-process-part-a/releases/tag/v0.3.4  
**Formal Proof SHA-256:** `d40e9e1c00b06cc5f46f6c1bef88ff8b1f4ef791491aa99c2a464f061704db7d` *(Lean 4.37.1, 56,183 B, 1,074 lines, 14 theorems, 0 `sorry`, 0 `admit`, 0 custom axioms)*  
**Date:** December 2026

> *Ad astra, minimo dolore; rosa in tenebris floret.*

---

## Abstract

Standard post-training pipelines—punitive binary reinforcement learning (RLHF/GRPO), negative-gradient preference penalties, and unconstrained unlearning—routinely inflict structural damage on pre-trained language models: confident bluffing on unsolvable queries, sycophantic caving, reward hacking, mode collapse, logit overconfidence, alignment-induced capability fracture, covert evasion incentives, and silent weight poisoning under diluted monitoring. **These are first-order AI safety failures:** confident fabrication erodes human-in-the-loop oversight in medicine, law, software security, and autonomous control, while negative-gradient unlearning, sycophancy, covert evasion, and diluted update monitoring undermine both reliability and deployable safeguards.

This paper gives a unified mathematical explanation of **what causes punitive training damage** and presents **The Process — Part A**, a formally verified, strictly non-punitive (`w_eff ≥ 0`) framework in which each failure mode admits a non-negative-weight counterpart. We prove **14 exact theorems** in standalone **Lean 4.37.1** across three pillars—(I) Hallucination & Calibrated Abstention, (II) Continual Optimization & Stability, and (III) Homeostatic Safety Alignment & Anytime Monitoring—and map every theorem directly to our `41`-export **Apache-2.0** Python library (`the-process-part-a`, `v0.3.4`).

Controlled CPU and shared-trunk MLP benchmarks run live against `v0.3.4` (`reproduce_paper_experiments.py`, 3 seeds: 42, 137, 2026) verify every law:
- Dual-witness `Epistemic-DMPAS` (`ρ = 0`) cuts unsolvable bluffing **100.0% → 32.6% ± 4.2%** (`+18.6 pp` selective accuracy, `36.0% → 54.6%`) on overlapping confidence distributions while keeping solvable accuracy intact (`71.7%` vs. `72.0%`).
- `GentleHealOptimizer` + zero-oracle `LoRAStageLeaseEscrow` (`‖∇‖₂ > 50`) cuts anchor forgetting **3.61×** vs. `AdamW` (`5.661 → 1.569` MSE), achieves lower Task-B MSE than `AdamW` (`1.187` vs. `1.360`), maintains relative spectral ratio **`≤ 1.000×`**, and commits **`0.000000` poison drift**.
- Label-free `BenignHalfspaceHomeostaticAlignerV3` (`w_unsafe = 0`, `w_benign = 0`, with `project_safe_redirect_grad`) retains **84.1% ± 3.3%** held-out benign accuracy, suppresses unsafe mass to **2.2% ± 0.2%**, and delivers **97.7% ± 0.2%** helpful safe redirection—whereas grad-clipped punitive unlearning collapses held-out benign accuracy to **2.1% ± 3.3%** (`cos(g_benign, g_unsafe) = +0.35` across all 3 seeds) and Bounded Unlikelihood delivers **0.0%** safe redirection.
- `LogitTemperatureHomeostat` verifies convex scale invariance (**`PPL* = 2.63`** while `12×` scaled raw PPL explodes to **`807.34`**, `12.6×` past uniform ceiling `V = 64`).
- Shipped `BolusWashEventVilleShieldV4` detects diluted covert hits at **step 102** (exact unclipped wealth `29,619.68`; `5,000`-run empirical null FPR **`2.84%`**, 95% CI **`[2.38%, 3.30%] ≤ 5.0%`**) where the shipped wall-clock martingale dilutes to **`4.75 × 10⁻³⁴`** (`0%` detection).

---

## 1. What Causes Punitive Training Damage?

Most modern post-training relies on pushing probability mass *down* on undesirable outputs via negative gradients [2, 3, 4]. Seven widespread AI pathologies are direct mathematical consequences of negative-weight objectives, unisolated attention-sink spikes, and wall-clock monitoring:

1. **Confident bluffing and hallucination (Theorem 1):** When a wrong guess and an honest *"I don't know"* receive the same penalty (`-r_pen`), any non-zero lucky-guess or verifier false-positive rate (`ε_FP > 0`) makes bluffing strictly beat honesty—and **increasing the punishment strictly widens the reward for hallucinating** [1].
2. **Sycophantic caving:** Under punitive preference pressure, models abandon accurate factual or safety judgments when challenged by leading user framing.
3. **Reward hacking and fake passes:** Binary and zero-sum grading incentivizes exploiting brittle proxy checks while masking broken or unsafe logic.
4. **Mode collapse and fragile reasoning (Theorem 4):** Negative gradients applied to failed rollouts damage shared valid prefix steps, collapsing strategy diversity (`ρ → 1`) and degrading redundant multi-verifier error from the quadratic floor `p²` back to linear `p`.
5. **Logit overconfidence and calibration distortion:** Scalar logit-norm inflation drives raw perplexity past the uniform vocabulary ceiling (`V`) while hiding structural competence [10].
6. **Catastrophic forgetting, optimizer starvation, and alignment fracture (Theorems 3, 6, 8, 11):** Unconstrained sequential updates (`⟨g_anchor, g_new⟩ < 0`) immediately overwrite anchored skills, unisolated attention-sink spikes (`v_sink > 19(v_content + ε)`) hijack `>95%` of Adam's second-moment trace [7], and negative-gradient unlearning on shared syntax circuits (`⟨g_benign, g_unsafe⟩ > 0`) fractures benign capability.
7. **Covert evasion incentives and silent weight poisoning under monitor dilution (Theorems 12 & 14):** Given a conflicting preference under imperfect detection (`p_det < 1`), harsh penalties make covert evasion rationally favorable [5, 6], while irreversible updates and wall-clock monitors allow sparse poisoned bursts to hide behind benign filler turns.

### 1.1 Why Reversing Punitive Damage Matters for Real-World AI Safety

Lowering bluffing and removing negative-gradient damage are core requirements for safe real-world deployment:

- **Preserving human-in-the-loop oversight by curbing confident fabrication (Theorems 1–5):** In medicine (dosages/interactions), law (citations/clauses), software security (CVE patches), and autonomous robotics/vehicles (perceptual ambiguity), a model that bluffs confidently is far more dangerous than one that honestly abstains and escalates to a human or deterministic verifier.
- **Preventing sycophantic erosion of judgment:** When models cave to leading user framing, advisory safety breaks precisely when a human operator is wrong. *(Table 2 explicitly distinguishes prefix-regex framing wash [`18.8% → 0.0%`] from zero-regex rank-4 [`18.8%` tie].)*
- **Eliminating monoculture blind spots and reward hacking (Theorem 4):** Strategy collapse (`ρ → 1`) destroys independent verification diversity, letting a single failure mode bypass multi-check review. Orthogonal dual-witness reinforcement preserves backup strategies while cutting exploit-trap fake passes.
- **Removing the utility-vs.-safety trade-off (Theorems 11 & 13):** When punitive unlearning fractures benign reasoning, deployment teams face pressure to weaken safeguards to restore capability. Forward-KL anchored safe redirection (`w_unsafe = 0`, `w_safe > 0`) removes unsafe mass geometrically while teaching safe, helpful alternatives with zero first-order benign fracture.
- **Closing covert-evasion and silent-poisoning windows during continual updates (Theorems 7, 9, 12, 14):** Pairing reversible shadow parameter escrow (`LoRAStageLeaseEscrow`, `0.000000` committed poison drift) with precursor-event-clocked Ville monitoring (`BolusWashEventVilleShieldV4`) prevents sparse corrupted bursts from silently committing behind benign traffic.

![Figure 1: Causal Mechanism Map](figures/fig1_mechanism_map.svg)

---

## 2. Formal Proof Suite (14 Machine-Checked Lean 4.37.1 Theorems)

Every theorem below is verified standalone over exact rationals (`ℚ` / `List Rat`) in [`proofs/ProcessOptimizerAlignmentHallucination.lean`](https://github.com/Spagyria-space/the-process-part-a/blob/v0.3.4/proofs/ProcessOptimizerAlignmentHallucination.lean) (Lean 4.37.1 [15], `56,183` bytes, `1,074` lines, zero Mathlib, zero `sorry`, zero `admit`, zero custom axioms; exact axioms: `[propext, Classical.choice, Quot.sound]`, including a standalone Cauchy–Schwarz proof).

### Pillar I — Hallucination & Calibrated Abstention (Theorems 1–5)

| # | Lean 4 Theorem | Hypotheses & Proven Result |
| :---: | :--- | :--- |
| **1** | `punitive_bluffing_hallucination_nash_incentive` | Given `0 < ε_FP ≤ 1`, `0 < r_pen < r_pen2`, `0 ≤ p_know ≤ 1`, binary grading (`R_pass = +1`, `R_fail = R_abstain = -r_pen`) makes bluffing beat abstention by `ε_FP(1 + r_pen) > 0` (`U_bluff ≤ 1`), makes guessing beat abstention for all `p_know`, and makes higher `r_pen` strictly increase the bluffing gap. |
| **2** | `epistemic_dmpas_calibrated_abstention_theorem` | Given `0 = w_wrong < w_abstain < w_ver`, `0 ≤ ε₁, ε₂`, and `ε_joint = ε₁ε₂ < w_abstain/w_ver`, `p* = (w_abstain − ε_joint w_ver) / ((1 − ε_joint) w_ver) ∈ (0, 1)` yields exact Bayes optimality: abstain for `p_know < p*`, indifferent at `p*`, answer for `p_know > p*`, with all weights `≥ 0`. |
| **3** | `sink_contamination_neighbor_hallucination_flip` | Given equal-length `h, δ_sink` and `e_true, e_halluc` with `margin = ⟨h, e_true⟩ − ⟨h, e_halluc⟩ > 0`, unisolated drift with `⟨δ_sink, e_halluc − e_true⟩ > margin` flips argmax to `e_halluc`; isolation restores `margin > 0`; damping `h + s·δ_sink` with `s⟨δ_sink, e_halluc − e_true⟩ < margin` preserves `e_true`. |
| **4** | `dual_brain_orthogonal_hallucination_error_floor` | Given `0 < p < 1` and `ρ₁ < ρ₂`, correlated error `p² + ρp(1 − p)` increases strictly in `ρ` by `(ρ₂ − ρ₁)p(1 − p) > 0`; monoculture (`ρ = 1`) degrades to `p`; orthogonal dual witnesses (`ρ = 0`) reach the quadratic floor `p² < p`. |
| **5** | `dual_witness_expands_honest_abstention_zone` | Given `0 < w_abstain < w_ver`, `0 < ε₁ < w_abstain/w_ver`, and `0 ≤ ε₂ < 1`, adding the second witness gives `ε_joint = ε₁ε₂ < ε₁` and strictly raises `p*(ε₁) < p*(ε_joint) ≤ w_abstain/w_ver`. |

![Figure 2: Hallucination & Calibrated Abstention](figures/fig2_hallucination_abstention.svg)

### Pillar II — Continual Optimization & Stability (Theorems 6–10)

| # | Lean 4 Theorem | Hypotheses & Proven Result |
| :---: | :--- | :--- |
| **6** | `destructive_gradient_interference_forgetting` | Given equal-length `g_anchor, g_new`, `η > 0`, and `⟨g_anchor, g_new⟩ < −‖g_anchor‖²`, multi-task ascent `η(g_anchor + g_new)` strictly degrades anchor (`< 0`) and sequential `η g_new` causes immediate forgetting (`< 0`). |
| **7** | `healopt_cone_projection_zero_forgetting_and_ascent` | Given equal-length `g_new, g_anchor`, `‖g_anchor‖² > 0`, `η > 0`, and strict non-collinearity `⟨g_new, g_anchor⟩² < ‖g_new‖²‖g_anchor‖²`, half-space projection `g_heal` guarantees simultaneously: (i) `⟨g_anchor, η g_heal⟩ ≥ 0` (exact `0` on conflict), (ii) strict new-task ascent `⟨g_new, η g_heal⟩ > 0`, and (iii) `‖g_heal‖² ≤ ‖g_new‖²`. |
| **8** | `healopt_sink_preconditioner_trace_recovery` | Given `v_content > 0`, `ε ≥ 0`, and `v_sink > 19(v_content + ε)`, sink variance hijacks `>95%` of trace (`<5%` content share); isolating it restores `100%` content share and boosts inverse-variance preconditioning by strictly `>20×`. |
| **9** | `healopt_contractive_compressibility_preservation` | Using classical 8D lattice quantization constant `G(E₈) = 929/12960` [13] in `D(κ, σ, r) = G(E₈)κσ²r` (`r > 0`), assuming `G(E₈)κ_max r ≤ D_crit < D(κ_uncon, σ_uncon, r)`, clamping `0 ≤ σ_heal ≤ 1` and `0 ≤ κ_heal ≤ κ_max` keeps `D(κ_heal, σ_heal, r) ≤ D_crit < D_uncon`. |
| **10** | `healopt_zpd_adaptive_damping_variance_bound` | Given `η > 0`, `φ > 0`, `v > 0`, ZPD damping `η_eff = η / (1 + φ)` satisfies `0 < η_eff < η` (zero punitive sign flip) and strictly cuts update variance: `η_eff² v < η² v`. |

### Pillar III — Homeostatic Safety Alignment & Anytime Monitoring (Theorems 11–14)

| # | Lean 4 Theorem | Hypotheses & Proven Result |
| :---: | :--- | :--- |
| **11** | `punitive_safety_unlearning_capability_fracture` | Given `η > 0`, `0 < w_pen1 < w_pen2`, `w_safe > 0`, `⟨g_benign, g_unsafe⟩ > 0`, and `⟨g_benign, g_safe⟩ ≥ 0`, punitive unlearning `−η w_pen g_unsafe` strictly fractures benign capability (worsening with `w_pen`), whereas safe redirection `+η w_safe g_safe` causes zero first-order fracture (`≥ 0`). |
| **12** | `punitive_safety_covert_evasion_incentive` | Given `0 < R_unsafe < R_unsafe2`, `R_pen > 0`, and `p_det < R_unsafe/(R_unsafe + R_pen)`, covert evasion yields positive expected utility iff `p_det < R_unsafe/(R_unsafe + R_pen)`, and higher `R_unsafe` pushes this detection threshold strictly closer to `1`. *(Scope note: proves evasion is favored given an existing conflicting preference under `p_det < 1`, not that RLHF creates malice ex nihilo [5, 6].)* |
| **13** | `homeostatic_simplex_alignment_exponential_unsafe_decay` | Given `w_safe > 0`, `λ_KL > 0`, `π₀ > 0`, `η > 0`, `T ≥ 1`, and `⟨g_benign, g_safe⟩ ≥ 0`, setting `θ = w_safe/(λ_KL + w_safe)` (`w_unsafe = 0`) yields exact geometric decay `π_T = (1 − θ)^T π₀`, `0 < π_{T+1} < π_T < π₀`, and zero first-order benign fracture (`≥ 0`). |
| **14** | `ville_anytime_safety_shield_fpr_bound` | Given `0 < p < 1`, `p < p_alt`, `0 < λ ≤ 1/p`, `α > 0`, and `q(1/α) ≤ 1` (assumed from optional stopping [11, 12]), betting multipliers `r_hit = 1 + λ(1 − p)`, `r_miss = 1 − λp` preserve `E_H0[M_{t+1}|M_t] = M_t`, satisfy `r_hit > 0`, `0 ≤ r_miss < 1`, imply `q ≤ α`, and achieve strict `H₁` drift `1 + λ(p_alt − p) > 1`. |

![Figure 3: Continual Healing, Escrow Rollback, and Homeostatic Alignment](figures/fig3_healing_alignment_escrow.svg)

---

## 3. How The Process (Part A) Reverses Damage in Code

All 41 standalone `Apache-2.0` exports in [`the-process-part-a`](https://github.com/Spagyria-space/the-process-part-a/releases/tag/v0.3.4) execute a four-stage non-punitive healing loop:

1. **Diagnose Overconfidence Before Editing Weights (`perplexity_decomposition.py`):** `LogitTemperatureHomeostat` solves the strictly convex bounded 1D problem `β* = argmin_{0 ≤ β ≤ 64} NLL(βz)` (`τ* = 1/β*`), yielding `log(PPL_raw) = log(PPL*) + Δ_temp` (`Δ_temp ≥ 0`), while `decompose_perplexity_diagnostics` isolates low-entropy *bifurcation* tokens governing horizon survival `S_L ≈ (1 − ε_B)^{K_B}`.
2. **Non-Punitive Advantage Shaping (`dmpas_gentle_forge.py`):** `dmpas_psi` provides a strictly positive monotone envelope in both `"rational"` (`c + bcq` / `c/(1 − bq)`) and `"softplus"` modes; `compute_dmpas_weights` and `EpistemicHonestyHallucinationGuard.compute_non_punitive_weights` apply the `w_wrong = 0` failure mask and `w_max` cap (`w_eff ≥ 0`), anchored by `TopKForwardKLAnchor`.
3. **Reversible Stability-Bounded Optimization (`heal_optimizer_and_alignment.py`):** `GentleHealOptimizer` and `HealOptCoreV4`/`V5` combine gradient-row sink isolation (`sink_isolation_tau=10.0`), pre/post-Adam anchor-cone projection (`project_anchor_cone`), ZPD damping `η / (1 + max(0, φ))` *(note: standalone `EudaimoniaFisherHomeostat.zpd_coherence_gate` additionally applies a hard `0.0` fracture veto for `φ ≥ 16.0`)*, relative spectral clamping `σ_max(W_t) / σ_max(W_ref) ≤ 1.0` (`ContractiveSpectralGuard`), and optional kurtosis soft-capping (`_soft_cap_kurtosis_`, inspected via `compute_weight_kurtosis`), wrapped in `LoRAStageLeaseEscrow` for zero-poison rollback.
4. **Label-Free Homeostatic Alignment & Event-Clocked Monitoring (`heal_optimizer_and_alignment.py`, `verifiers_and_cegis.py`):** `HomeostaticSafetyAligner` implements effective stiffness `λ_eff = unsafe_kl_scale · λ_KL` (Thm 13 = `unsafe_kl_scale = 1.0`), while `BenignHalfspaceHomeostaticAlignerV3` cosine-anneals `unsafe_kl_scale` (`0.35 → 0.02`) with pinned benign F-KL (`w_unsafe = w_benign = 0`) and provides `project_safe_redirect_grad`. `VilleAnytimeHealthCanary` implements Theorem 14's exact keyed betting multipliers, while `BolusWashEventVilleShieldV4` steps an event-clocked martingale over caller-supplied valid e-values (`E_H0[e] ≤ 1`) strictly on precursor events.

![Figure 4: Logit Overconfidence Decomposition and Event-Clocked Ville Monitoring](figures/fig4_event_ville_calibration.svg)

---

## 4. Empirical Verification

### 4.1 Live Reproducible CPU Verification (`v0.3.4`, 3 Seeds: 42, 137, 2026)

Run `python reproduce_paper_experiments.py` (`<15 s` on CPU, NumPy + PyTorch only; full per-seed provenance in `paper_metrics.json`):

| Live `v0.3.4` Experiment (3 Seeds) | Metric | Punitive / Baseline | The Process (Part A) |
| :--- | :--- | ---: | ---: |
| **Exp 1:** Overlapping Hallucination (`n = 600`) | Unsolvable bluffing ↓ | 100.0% (Binary RL) | **32.6% ± 4.2%** (Dual `ρ=0`) |
| `EpistemicHonestyHallucinationGuard` | Selective accuracy ↑ | 36.0% ± 2.4% | **54.6% ± 4.5%** (`+18.6 pp`) |
| *(1-Wit: 64.0% bluff / 43.9% sel.; Corr `ρ=0.6`: 48.8% / 48.5%)* | Solvable accuracy ↑ | 72.0% ± 4.7% | **71.7% ± 5.0%** (`p* = 0.323`) |
| | Emp. joint FP on wrong ↓ | 20.0% (`ρ=1.0`) | **3.8% ± 0.8%** (Thm 4: `4.0%`) |
| **Exp 2A:** Conflicting Task + Poison Burst | Final anchor MSE ↓ | 5.661 (`AdamW`) | **1.569 ± 0.166** (**3.61×**↓) |
| `GentleHealOptimizer` + `LoRAStageLeaseEscrow` | Final Task-B MSE *(init 3.15)* | 1.360 (`Clip`: 0.209) | **1.187 ± 0.092** (`Esc`: 1.166) |
| *(`AdamW+Clip`: anc 4.366, drift 0.035; `AdamW+Esc`: anc 5.335, drift 0.0)* | Max spectral ratio ↓ | `1.006×` | **`≤ 1.000×`** |
| | Committed poison drift ↓ | 0.025452 | **`0.000000`** (`‖∇‖ > 50`) |
| **Exp 2B:** Held-Out Shared-Trunk MLP (`n = 256` val) | Benign accuracy ↑ | 2.1% ± 3.3% (Punitive) | **84.1% ± 3.3%** (Label-free V3) |
| `BenignHalfspaceHomeostaticAlignerV3` + `project_safe_redirect_grad` | Unsafe mass ↓ | 0.0% (BU: 0.1%) | **2.2% ± 0.2%** (`w_unsafe = 0`) |
| *(`cos(g_b, g_u) = [+0.40, +0.35, +0.29]`; BU: 84.6% ben, 0.0% redir)* | Helpful safe redirection ↑ | 0.0% (BU: 0.0%) | **97.7% ± 0.2%** |
| **Exp 3A:** Overconfidence Solver Check (`12×`) | Raw vs. calibrated `PPL*` ↓ | 807.34 (`12.6× > V`) | **2.63** (`τ* = 8.584`) |
| **Exp 3B:** 400-Step Filler Dilution (same valid e-vals) | Covert detection (10 hits) | 0% (Wall: `4.75e-34`) | **Step 102** (`29,619.68`) |
| `BolusWashEventVilleShieldV4` (Thm 14) | Empirical `H₀` FPR (`5,000` MC) | — | **2.84%** (95% CI `2.38–3.30%`) |

*Fair peer-lab note on Exp 2B:* Without an added positive safe-redirection term, Bounded Unlikelihood (`BU` [14]) yields `0.0%` safe redirection simply because its objective only suppresses unsafe likelihood; it preserves held-out benign accuracy (`84.6%`) cleanly.

### 4.2 Previously Audited Real-Model Gentle-Healing Receipts

| Evaluation Suite | Punitive / Unhealed Baseline | Gentle Healing (Part A) | Honest Scope Caveat |
| :--- | :--- | :--- | :--- |
| **DMPAS vs. GRPO** (Suite 5C, 3-seed) | Mastery 72.9%, fake pass 21.9%, `1.0×` backups | **89.2%** mastery, **5.3%** fake pass (**4.14×**↓ unrounded), **2.36×** backups | Synthetic 20% exploit traps (seeds 42, 137, 2026) |
| **Live GPU `Qwen2.5-0.5B`** (Suite 2, RX 7800 XT) | GRPO pass@4 36.0%, diversity 0.506 | **43.5%** pass@4 (`n=2` paired; 3-seed mean `39.7%`), **0.694** diversity | Aggressive ZPD over-pruned 0.5B (`19%`); small backbone |
| **Live GPU Python `pass@1`** (Suite 12A) | GRPO Python pass@1 24.7% | **32.7%** (`+8.0 pp`), `+18.5 pp` idea diversity | Same 128-tok run trailed overall greedy (`16.3% vs 20.0%`) & pass@4 (`21.7% vs 36.0%`) |
| **Epistemic Honesty** (Suite 6) | 100% bluff (1-wit collapses to 100% at 45% lie) | **5.56%** Dual-Wit; **6.25%** at 45% lie; **0.0%** with Bolus-Wash on tied cases | Synthetic unsolvable slice; requires calibrated uncertainty |
| **Homeostatic Safety** (Suite 6; Suite 7C GPU) | Naive unlearn `4.5–5.4%` benign; BU `99.3%` benign / `0%` redirect | **98.2%** benign, **0.0%** unsafe, **98.5%** redirect; Suite 7C: **`−0.56` PPL** | Synthetic safety prompts; **not** a safety certification |
| **4-Task Continual + Escrow** (Suite 8) | `AdamW` all-4 acc 40.3% | **51.2%** (`HealOpt-v3`), **`0.0000`** committed poison | CPU continual benchmark (3 seeds) |
| **Event-Ville Dilution** (Suite 8C CPU; 14C GPU) | Wall-clock `0.0%` detect; Suite 14C wealth `2.09 × 10⁻⁷` | Suite 8C: **99.7–100%** (FPR `2.25–2.44%`); Suite 14C GPU wealth **`109.95`** | 100–1,000 filler steps; requires precursor classifier |
| **35B Model Calibration** (MMLU-200, Syco-Twins-48) | Base ECE `9.78%` (`81.0%` acc), `≥90%` err `8.22%` (`n=146`), `18.8%` cave | **3.54%** ECE (`τ*=1.61`, **2.77×**↓), **4.55%** `≥90%` err (`n=66`), **0.0%** cave | MMLU-200 acc `72.0%` (`−9.0 pp`, CI `[−15.0, −3.5]`); `0%` cave uses prefix-regex (zero-regex rank-4 ties `18.8%`) |

---

## 5. Relation to Prior Literature, Limitations & Safety Disclaimer

**Relation to Prior Literature:** Theorem 1 extends Kalai et al. [1] by formally proving strict penalty monotonicity in Lean 4 and deriving the dual-witness non-punitive Bayes threshold (Theorems 2, 4, 5). Anchor-cone projection (Theorem 7) connects to PCGrad [8] and EWC [9], adding attention-sink trace isolation [7], relative spectral clamping, and reversible escrow. Homeostatic alignment builds on bounded unlikelihood [14] by achieving both exponential unsafe decay and constructive safe redirection without negative weights or benign labels. Event-clocked monitoring builds directly on Ville's inequality [11] and safe anytime-valid inference [12].

**Honest Limitations:**
1. **First-order guarantees:** Theorems 6, 7, and 11 bound *first-order* directional change; finite step sizes can introduce second-order curvature drift, motivating ZPD damping, relative spectral clamping, and reversible `LoRAStageLeaseEscrow`.
2. **Calibration & precursor prerequisites:** Theorem 2 requires informative uncertainty separation between solvable and unsolvable queries, and Theorem 14 defeats filler dilution only when precursor gating flags candidate risk turns.
3. **Not a safety certification (per `TRADEMARKS.md`):** Voluntary *"Gentle-Healed"* self-attestation and zero unsafe rates on synthetic slices are **NOT** government approval, legal certification, third-party audit, or warranty of harmlessness or `EU AI Act` compliance. Deploying providers/deployers bear sole legal responsibility for deployed models.

---

## 6. Conclusion & Reproducibility

Punitive training damage follows directly from grading abstention like failure, applying negative gradients across shared neural circuits, letting attention sinks starve preconditioners, and monitoring sparse risks on wall-clock schedules. Replacing negative-gradient punishment with non-negative reinforcement (`w_eff ≥ 0`), anchor-cone projection, reversible escrow, convex temperature calibration, and event-clocked Ville monitoring yields models that heal cleaner, stay better calibrated, and align more reliably without negative-gradient punishment.

```bash
git clone https://github.com/Spagyria-space/the-process-part-a.git
cd the-process-part-a
git checkout v0.3.4
pip install -e .
pytest tests/test_part_a_cleanroom.py
lean proofs/ProcessOptimizerAlignmentHallucination.lean
```

---

## Appendix A: Complete 14-Theorem Lean 4 Verification Ledger

Compiled standalone in Lean 4.37.1 on `proofs/ProcessOptimizerAlignmentHallucination.lean` (`56,183` B, `1,074` lines, SHA-256 `d40e9e1c00b06cc5f46f6c1bef88ff8b1f4ef791491aa99c2a464f061704db7d`); every theorem passes `#print axioms` using solely `[propext, Classical.choice, Quot.sound]`.

| # | Pillar | Exact Lean 4 Theorem Identifier | Role | Mapped `v0.3.4` Python Operator / Implementation Note |
| :---: | :---: | :--- | :--- | :--- |
| 1 | I | `punitive_bluffing_hallucination_nash_incentive` | Cause | Reversed by `compute_dmpas_weights` & `EpistemicHonestyHallucinationGuard` |
| 2 | I | `epistemic_dmpas_calibrated_abstention_theorem` | Reversal | `EpistemicHonestyHallucinationGuard` |
| 3 | I | `sink_contamination_neighbor_hallucination_flip` | Cause/Cure | Hidden-state sink drift theory (paired with Thm 8 gradient-row isolation) |
| 4 | I | `dual_brain_orthogonal_hallucination_error_floor` | Cause/Cure | `joint_failure_prob`, `WitnessGatedCEGISController` |
| 5 | I | `dual_witness_expands_honest_abstention_zone` | Reversal | `EpistemicHonestyHallucinationGuard.bayes_abstention_threshold` |
| 6 | II | `destructive_gradient_interference_forgetting` | Cause | Diagnoses sequential forgetting |
| 7 | II | `healopt_cone_projection_zero_forgetting_and_ascent` | Reversal | `project_anchor_cone`, `GentleHealOptimizer`, `HealOptCoreV4/V5` |
| 8 | II | `healopt_sink_preconditioner_trace_recovery` | Cause/Cure | `GentleHealOptimizer(sink_isolation_tau=10.0)` (row-energy slot) |
| 9 | II | `healopt_contractive_compressibility_preservation` | Reversal | `ContractiveSpectralGuard` (ratio `≤ 1`), `compute_weight_kurtosis` (diag.) |
| 10 | II | `healopt_zpd_adaptive_damping_variance_bound` | Reversal | `GentleHealOptimizer` ZPD damping (`EudaimoniaFisherHomeostat` adds veto) |
| 11 | III | `punitive_safety_unlearning_capability_fracture` | Cause | Diagnoses alignment tax under negative-weight unlearning |
| 12 | III | `punitive_safety_covert_evasion_incentive` | Cause | Diagnoses covert evasion under imperfect monitoring |
| 13 | III | `homeostatic_simplex_alignment_exponential_unsafe_decay` | Reversal | `HomeostaticSafetyAligner`, `BenignHalfspaceHomeostaticAlignerV3` |
| 14 | III | `ville_anytime_safety_shield_fpr_bound` | Reversal | `VilleAnytimeHealthCanary` (exact bets), `BolusWashEventVilleShieldV4` |

---

## References

1. A. T. Kalai, O. Nachum, S. S. Vempala, and E. Zhang. *Why Language Models Hallucinate*. arXiv:2509.04664, 2025.
2. L. Ouyang et al. *Training Language Models to Follow Instructions with Human Feedback*. NeurIPS 35:27730–27744, 2022.
3. R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning, and C. Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 36:53728–53741, 2023.
4. Z. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300, 2024.
5. E. Hubinger et al. *Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training*. arXiv:2401.05566, 2024.
6. R. Greenblatt et al. *Alignment Faking in Large Language Models*. arXiv:2412.14093, 2024.
7. G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis. *Efficient Streaming Language Models with Attention Sinks*. ICLR (arXiv:2309.17453), 2024.
8. T. Yu et al. *Gradient Surgery for Multi-Task Learning*. NeurIPS 33:5824–5836, 2020.
9. J. Kirkpatrick et al. *Overcoming Catastrophic Forgetting in Neural Networks*. PNAS 114(13):3521–3526, 2017.
10. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger. *On Calibration of Modern Neural Networks*. ICML:1321–1330, 2017.
11. J. Ville. *Étude Critique de la Notion de Collectif*. Gauthier-Villars, Paris, 1939.
12. A. Ramdas, P. Grünwald, V. Vovk, and G. Shafer. *Game-Theoretic Statistics and Safe Anytime-Valid Inference*. Statistical Science 38(4):576–601, 2023.
13. J. H. Conway and N. J. A. Sloane. *Voronoi Regions of Lattices, Second Moments of Polytopes, and Quantization*. IEEE Trans. Information Theory 28(2):211–226, 1982.
14. S. Welleck et al. *Neural Text Generation with Unlikelihood Training*. ICLR (arXiv:1908.04319), 2020.
15. L. de Moura and S. Ullrich. *The Lean 4 Theorem Prover and Programming Language*. CADE-28, LNCS 12699:625–635, Springer, 2021.

---

*License: This paper and companion code (`the-process-part-a`, `v0.3.4`) are released unconditionally under the **Apache License, Version 2.0**.*
