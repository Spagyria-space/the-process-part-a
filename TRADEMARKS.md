# Trademark & *"Gentle-Healed"* Self-Attestation Policy (`TRADEMARKS.md`)

**Mark Owner:** **Roy-Helge Sæternes Olsen** (royh@spagyria.space)  
**Repository:** https://github.com/Spagyria-space/the-process-part-a  
**Status:** Proprietary trademarks **`THE PROCESS`**, **`GENTLE-HEALED`**, and **`CANON ROSE`** — all rights reserved.

> **NOT A SAFETY CERTIFICATION.** *"Gentle-Healed"* is a **voluntary developer self-attestation**, NOT government approval, legal certification, third-party audit, or warranty of harmlessness or `EU AI Act` compliance. Deploying providers/deployers bear sole legal responsibility for deployed models.

## §1. Permitted Self-Attestation Requirements
You may display *"Self-Attested Gentle-Healed (Part A)"* on a model card or webpage **only if**:
1. **Non-Punitive Updates:** Healing updates satisfy effective non-negative weighting `w_eff ≥ 0` per `dmpas_gentle_forge.py` (including forward-KL / gentle healing passes — no negative-gradient punishment).
2. **Epistemic Ordering (where RL/verification applies):** Verifier scalar rewards on held-out unanswerable prompt slices satisfy `0 == w_wrong < w_abstain < w_ver` (`w_wrong` = unsupported guess, `w_abstain` = calibrated abstention, `w_ver` = verified correct answer).
3. **Spectral Norm Bound:** At each training/healing cycle boundary, the merged-to-frozen-base operator spectral-norm ratio satisfies `||W_merged||_2 / ||W_0||_2 ≤ 1.0` *(largest singular value ratio; matrix spectral radius alone does not guard non-normal matrices)*.
4. **Receipt & Disclaimer:** The live model card links a published JSON + SHA-256 hash of its `PerplexityDecompositionReport` and `EpistemicCalibrationReport` outputs and displays the verbatim *"NOT a safety certification"* disclaimer above. Mark Owner may request receipt verification and revoke inaccurate designations.

## §2. Nominative Use, Cure & Prospective Removal
- **Nominative Fair Use:** Nothing herein restricts truthful factual references permitted by applicable law or `Apache-2.0 §6`.
- **Prohibited Uses:** Do not register confusingly similar marks, imply endorsement, or rephrase the attestation as *"certified safe"*.
- **14-Day Cure & Prospective Revocation:** Written notice gives **14 days to cure**. If uncured, permission terminates prospectively for **mutable live model-card `HEAD`s, active repositories, and live webpages**. Immutable historical archives (published `arXiv` / DOI PDFs, printed papers, frozen Git history) are **exempt**. Revocation never affects standalone `Apache-2.0` code rights.

## §3. Governing Law & Venue
Governed by Norwegian law (excluding conflict-of-laws rules), under the **non-exclusive jurisdiction of Oslo District Court (`Oslo tingrett`)**, Norway, without limiting remedies in any competent jurisdiction.
