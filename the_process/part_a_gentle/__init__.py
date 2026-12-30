# SPDX-License-Identifier: Apache-2.0
"""The Process — Part A Gentle Healing Foundations (`Apache-2.0`).

Standalone PEP 420 namespace package exporting 41 pure Apache-2.0 symbols
across all model scales forever (`$0`, zero parameter or revenue caps).
Depends solely on Python stdlib, NumPy, and PyTorch.
"""

from __future__ import annotations

from .dmpas_gentle_forge import (
    ContractiveSpectralGuard,
    EudaimoniaFisherHomeostat,
    TopKForwardKLAnchor,
    VilleAnytimeHealthCanary,
    ZeroPassPrefixScaffold,
    compute_dmpas_weights,
    compute_gain_normalized_dmpas_core_v4_weights,
    compute_zpd_fkl_dmpas_v2_weights,
    dmpas_policy_loss,
    dmpas_psi,
)
from .heal_optimizer_and_alignment import (
    BenignHalfspaceHomeostaticAlignerV3,
    BolusWashEventVilleShieldV4,
    EpistemicCalibrationReport,
    EpistemicHonestyHallucinationGuard,
    GentleHealOptimizer,
    GentleHealOptimizerV3,
    HealOptCoreV4,
    HealOptCoreV5,
    HomeostaticSafetyAligner,
    LoRAStageLeaseEscrow,
    SelectiveKineticProofreadingGuardV3,
    SinglePassMahalanobisEpistemicGuardV4,
    SinglePassMahalanobisEpistemicGuardV5,
    compute_weight_kurtosis,
    project_anchor_cone,
)
from .perplexity_decomposition import (
    LogitTemperatureHomeostat,
    PerplexityDecompositionReport,
    compute_bifurcation_gentle_fkl_loss,
    decompose_perplexity_diagnostics,
)
from .verifiers_and_cegis import (
    GracefulSymbiosisGuard,
    SpineDecision,
    SymbiosisAssessment,
    VerifierResult,
    WalshHadamardGaugePhaseEnsembleV5,
    WitnessGatedCEGISController,
    compute_escalation_budget,
    correlated_mixture_majority_floor,
    joint_failure_prob,
    verify_math_answer,
    verify_python_ast_and_doctests,
)

PART_A_LICENSE = "Apache-2.0"

__all__ = [
    # Header (1)
    "PART_A_LICENSE",
    # dmpas_gentle_forge.py (10)
    "dmpas_psi",
    "compute_dmpas_weights",
    "compute_gain_normalized_dmpas_core_v4_weights",
    "compute_zpd_fkl_dmpas_v2_weights",
    "dmpas_policy_loss",
    "ZeroPassPrefixScaffold",
    "TopKForwardKLAnchor",
    "EudaimoniaFisherHomeostat",
    "ContractiveSpectralGuard",
    "VilleAnytimeHealthCanary",
    # heal_optimizer_and_alignment.py (15)
    "GentleHealOptimizer",
    "GentleHealOptimizerV3",
    "HealOptCoreV4",
    "HealOptCoreV5",
    "LoRAStageLeaseEscrow",
    "project_anchor_cone",
    "compute_weight_kurtosis",
    "EpistemicHonestyHallucinationGuard",
    "SelectiveKineticProofreadingGuardV3",
    "SinglePassMahalanobisEpistemicGuardV4",
    "SinglePassMahalanobisEpistemicGuardV5",
    "BolusWashEventVilleShieldV4",
    "EpistemicCalibrationReport",
    "HomeostaticSafetyAligner",
    "BenignHalfspaceHomeostaticAlignerV3",
    # perplexity_decomposition.py (4)
    "LogitTemperatureHomeostat",
    "PerplexityDecompositionReport",
    "decompose_perplexity_diagnostics",
    "compute_bifurcation_gentle_fkl_loss",
    # verifiers_and_cegis.py (11)
    "verify_math_answer",
    "verify_python_ast_and_doctests",
    "VerifierResult",
    "WitnessGatedCEGISController",
    "joint_failure_prob",
    "compute_escalation_budget",
    "correlated_mixture_majority_floor",
    "WalshHadamardGaugePhaseEnsembleV5",
    "SpineDecision",
    "SymbiosisAssessment",
    "GracefulSymbiosisGuard",
]
