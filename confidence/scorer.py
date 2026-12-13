"""

confidence/scorer.py

---------------------

Confidence scoring engine for AuditLens.
 
Takes the two validation signals from the hallucination guard and

produces a single weighted confidence score per finding.
 
Weights (from config):

    Citation verification : 60%

    Semantic similarity   : 40%
 
Labels:

    High   : score >= 0.80

    Medium : score >= 0.50

    Low    : score <  0.50
 
Output per finding:

    {

        "score": 0.87,

        "label": "High"

    }

"""
 
from __future__ import annotations
 
from config.settings import (

    CITATION_WEIGHT,

    SEMANTIC_WEIGHT,

    CONFIDENCE_HIGH_THRESHOLD,

    CONFIDENCE_MEDIUM_THRESHOLD,

)

from utils.helpers import get_logger
 
logger = get_logger("auditlens.confidence")
 
 
# ── Label assignment ───────────────────────────────────────────────────────────
 
def assign_label(score: float) -> str:

    """

    Convert a numeric confidence score to a human-readable label.
 
    Args:

        score: float in [0.0, 1.0]
 
    Returns:

        "High" | "Medium" | "Low"

    """

    if score >= CONFIDENCE_HIGH_THRESHOLD:

        return "High"

    if score >= CONFIDENCE_MEDIUM_THRESHOLD:

        return "Medium"

    return "Low"
 
 
# ── Per-finding scoring ────────────────────────────────────────────────────────
 
def score_finding(finding: dict) -> dict:

    """

    Compute the weighted confidence score for a single finding.
 
    Reads the "_validation" key injected by the hallucination guard.

    Writes a "_confidence" key back into the finding dict.
 
    Args:

        finding: merged finding dict with "_validation" attached
 
    Returns:

        The same finding dict, augmented with "_confidence" key.

    """

    validation = finding.get("_validation", {})
 
    citation_score = float(validation.get("citation_score", 0.0))

    semantic_score = float(validation.get("semantic_score", 0.0))
 
    # Weighted combination — kept as a continuous number for fine-grained

    # sorting/display within a label bucket. NOT used to derive the label

    # anymore — see below.

    weighted_score = round(

        (citation_score * CITATION_WEIGHT) + (semantic_score * SEMANTIC_WEIGHT),

        4,

    )
 
    # ── Label: defer to the hallucination guard, don't re-derive it here ────

    # PREVIOUSLY this called assign_label(weighted_score) using

    # CONFIDENCE_HIGH_THRESHOLD/CONFIDENCE_MEDIUM_THRESHOLD (0.80/0.50) — a

    # different scale than the guard's own pass/fail thresholds

    # (NGRAM_MATCH_THRESHOLD=0.15, SEMANTIC_SIMILARITY_THRESHOLD=0.35).

    # Those guard thresholds are deliberately lax per-signal bars ("did this

    # evidence show even a plausible trace of the right source"), not "the

    # blended score is >= 50%". A citation score that just clears 0.15 only

    # contributes 0.6*0.15=0.09 to the weighted sum here — nowhere near

    # enough to ever cross 0.50, even though the guard correctly counted it

    # as a pass. Net effect: the guard would call a finding "Medium" (one

    # signal legitimately passed) while this scorer, independently

    # re-judging the identical two numbers against an unrelated threshold

    # scale, called it "Low" — two silently disagreeing sources of truth.

    # This is exactly what showed up in production logs on the same 14

    # findings: guard reported Medium=9/Low=0, this scorer reported

    # Medium=0/Low=9.

    #

    # The guard's label is now authoritative for what gets displayed — it

    # already encodes calibrated pass/fail judgement per signal, which is

    # the trust assessment a human reviewer should see. The weighted score

    # above is kept only as a supplementary number.

    guard_label = validation.get("label")

    if guard_label:

        label = guard_label

    else:

        # Defensive fallback — shouldn't happen in the normal pipeline,

        # since the hallucination guard always runs before scoring, but

        # avoids a missing label if this is ever called on unguarded data.

        logger.warning(

            f"score_finding: no guard label on finding (clause="

            f"{finding.get('clause_id')}) — falling back to weighted-score "

            f"threshold, which may disagree with how the guard would have "

            f"judged the same evidence"

        )

        label = assign_label(weighted_score)
 
    # Hard safety cap, duplicated here defensively even though

    # hallucination_guard.py already applies it before this ever runs — if

    # evidence_duplicated is ever true, this finding must never display as

    # "High" no matter which code path produced its label.

    if validation.get("evidence_duplicated") and label == "High":

        label = "Medium"
 
    finding["_confidence"] = {

        "score":               weighted_score,

        "label":               label,

        "citation_score":      citation_score,

        "semantic_score":      semantic_score,

        "citation_weight":     CITATION_WEIGHT,

        "semantic_weight":     SEMANTIC_WEIGHT,

        "evidence_duplicated": validation.get("evidence_duplicated", False),

    }
 
    return finding
 
 
# ── Batch scoring ──────────────────────────────────────────────────────────────
 
def score_findings(findings: list[dict]) -> list[dict]:

    """

    Score all findings and attach confidence metadata.
 
    Args:

        findings: list of merged+validated finding dicts
 
    Returns:

        Same list with "_confidence" attached to each finding.

    """

    for finding in findings:

        score_finding(finding)
 
    # Summary log

    high   = sum(1 for f in findings if f["_confidence"]["label"] == "High")

    medium = sum(1 for f in findings if f["_confidence"]["label"] == "Medium")

    low    = sum(1 for f in findings if f["_confidence"]["label"] == "Low")
 
    logger.info(

        f"Confidence scoring: {len(findings)} findings — "

        f"High={high} Medium={medium} Low={low}"

    )
 
    return findings
 
 
# ── Audit-level summary score ──────────────────────────────────────────────────
 
def compute_audit_score(findings: list[dict]) -> dict:

    """

    Compute an overall compliance score for the full audit run.
 
    Formula:

        - Compliant findings contribute positively

        - Partial findings contribute half

        - Non-Compliant findings contribute zero

        - Weighted by individual confidence scores
 
    Returns:

        {

            "overall_score":      float 0-100,

            "total_findings":     int,

            "compliant_count":    int,

            "partial_count":      int,

            "noncompliant_count": int,

            "high_confidence":    int,

            "medium_confidence":  int,

            "low_confidence":     int,

        }

    """

    if not findings:

        return {"overall_score": 0.0, "total_findings": 0}
 
    STATUS_SCORE = {

        "compliant":     1.0,

        "partial":       0.5,

        "non-compliant": 0.0,

    }
 
    total_weighted = 0.0

    total_weight   = 0.0
 
    compliant_count    = 0

    partial_count      = 0

    noncompliant_count = 0
 
    for f in findings:

        status = f.get("status", "non-compliant").lower()

        conf   = f.get("_confidence", {}).get("score", 0.5)
 
        status_score = STATUS_SCORE.get(status, 0.0)

        total_weighted += status_score * conf

        total_weight   += conf
 
        if status == "compliant":

            compliant_count += 1

        elif status == "partial":

            partial_count += 1

        else:

            noncompliant_count += 1
 
    overall = round((total_weighted / total_weight) * 100, 1) if total_weight else 0.0
 
    return {

        "overall_score":      overall,

        "total_findings":     len(findings),

        "compliant_count":    compliant_count,

        "partial_count":      partial_count,

        "noncompliant_count": noncompliant_count,

        "high_confidence":    sum(1 for f in findings if f.get("_confidence", {}).get("label") == "High"),

        "medium_confidence":  sum(1 for f in findings if f.get("_confidence", {}).get("label") == "Medium"),

        "low_confidence":     sum(1 for f in findings if f.get("_confidence", {}).get("label") == "Low"),

    }

# ── Status / confidence reconciliation ─────────────────────────────────────────

def apply_status_confidence_guard(findings: list[dict]) -> list[dict]:
    """
    Downgrade "Compliant" to "Partial" whenever the hallucination guard
    could not actually verify that finding's evidence — guards against the
    symptom of a fully-Compliant verdict on two pieces of evidence that are
    semantically unrelated. Never upgrades status, never touches Non-Compliant.
    Must run AFTER run_hallucination_guard() and score_findings(), before
    compute_audit_score().
    """
    downgraded = 0
    for f in findings:
        if (f.get("status") or "").strip().lower() != "compliant":
            continue
        validation = f.get("_validation", {})
        confidence = f.get("_confidence", {})
        label = confidence.get("label", "Low")
        unverified = (
            label == "Low"
            or validation.get("evidence_duplicated", False)
            or not validation.get("guard_passed", True)
        )
        if unverified:
            f["_status_downgraded_from"] = "Compliant"
            f["status"] = "Partial"
            f.setdefault("_review_notes", []).append(
                f"Status downgraded Compliant → Partial: guard label was "
                f"'{label}', evidence not reliably verified."
            )
            downgraded += 1
            logger.warning(
                f"Downgraded Compliant → Partial: clause={f.get('clause_id')} "
                f"section={f.get('client_section')} guard_label='{label}'"
            )
    if downgraded:
        logger.info(
            f"Status/confidence guard: {downgraded} finding(s) downgraded "
            f"Compliant → Partial due to unverified evidence"
        )
    return findings

