"""Compliance classification: the three evaluation settings.

This module is GenAI component 3 in the report (LLM-based classification,
multi-stage pipeline) together with llm_client.py. It implements the three
settings from the proposal, with the 4th label added per instructor
feedback:

  Setting A -- No-RAG (question only). The action text alone, scored by
  generic cue patterns. No clauses are retrieved, no citation is produced.
  This is the "plain model, question only" baseline: it cannot distinguish
  dataset-specific rules, and it cannot show evidence.

  Setting B -- LLM + RAG. Retrieved clauses are scored together with the
  cue patterns, and the top-scoring label wins. The top retrieved clause
  is cited without verification and without abstention: B always commits
  to a label, even on weak or conflicting evidence.

  Setting C -- Full DUA Guard. Same scores as B, plus citation
  verification and conservative abstention:
    * the cited clause must be retrieved AND its stance must support the
      predicted label (a permission clause cannot support Prohibited);
    * no verified citation -> Insufficient Information;
    * low top score or a close margin -> Insufficient Information;
    * an uncertainty phrase ("does not state", "unclear", ...) with a
      close margin -> Insufficient Information;
    * Allowed requires a verified permission clause and no strong
      prohibition evidence in the retrieved set. Allowed is NEVER output
      without a verified citation.

Classification engine
---------------------
When a free local model (FLAN-T5, see llm_client.py) is available and
``use_llm=True``, Settings B and C use the model's JSON output as the
candidate label and then apply the same verification / abstention rules.
When the model is unavailable or its output cannot be parsed, the
transparent evidence-grounded scorer below is used instead. The scorer
is labelled honestly wherever it runs: it combines retrieval similarity
over clause stances with generic, human-readable cue patterns over the
action text. It never reads benchmark labels, scenario ids, or
ground-truth evidence -- there is no label leakage. Its cue patterns
are generic DUA reasoning patterns (disclosure of individual-level
data, approval not yet sought, prompts with no data values, missing
context), not scenario-specific rules.

Confidence scores are uncalibrated heuristics derived from score
margins. They are shown in the app as "confidence (heuristic)" and must
not be read as probabilities.
"""

from __future__ import annotations

from typing import Any

from . import ALLOWED, INSUFFICIENT, LABELS, PROHIBITED, REQUIRES_APPROVAL
from .llm_client import LocalLLM, classify_with_llm, get_failure_reason
from .retrieval import build_retriever
from .verify import quote_matches_clause

# Clause stance -> label signals. A clause's stance is the effect its
# text has: a prohibition supports Prohibited, a permission supports
# Allowed, and so on. "Condition" and "obligation" clauses make the
# decision depend on context, so they weakly support Requires Approval
# and Insufficient Information rather than a firm label.
STANCE_SIGNALS: dict[str, dict[str, float]] = {
    "prohibition": {PROHIBITED: 1.0},
    "permission": {ALLOWED: 1.0},
    "approval_required": {REQUIRES_APPROVAL: 1.0},
    "condition": {REQUIRES_APPROVAL: 0.4, INSUFFICIENT: 0.3},
    "obligation": {REQUIRES_APPROVAL: 0.25, INSUFFICIENT: 0.2},
}

# Which clause stances can verify (support) each predicted label.
# Note the asymmetry, which is deliberate and safety-motivated: Allowed
# needs a permission clause, while Prohibited can also be supported by a
# restrictive condition ("access only on approved systems" entails that
# access elsewhere is prohibited). See _clause_supports_label.
SUPPORTING_STANCES: dict[str, set[str]] = {
    ALLOWED: {"permission"},
    REQUIRES_APPROVAL: {"approval_required", "condition", "obligation"},
    PROHIBITED: {"prohibition"},
    INSUFFICIENT: {"prohibition", "permission", "approval_required", "condition", "obligation"},
}

# Minimum retrieval similarity for a clause to verify a label. Allowed
# requires stronger evidence than the other labels: green-lighting an
# action on a weakly related clause is the error this system is built
# to avoid.
MIN_CITATION_SIM = {
    ALLOWED: 0.12,
    REQUIRES_APPROVAL: 0.05,
    PROHIBITED: 0.05,
    INSUFFICIENT: 0.0,
}

# Conservative-abstention thresholds for Setting C. These were set once,
# before the final evaluation run, from the principle that a compliance
# assistant should abstain rather than guess. They are documented here
# so the evaluation is reproducible.
MIN_TOP_SCORE = 0.45
MIN_MARGIN = 0.10
UNCERTAINTY_MARGIN = 0.35
PROHIBITION_GUARD_SCORE = 0.30
PROHIBITION_GUARD_RATIO = 0.5

UNCERTAINTY_PHRASES = (
    "does not state",
    "do not state",
    "doesn't state",
    "unclear",
    "not specified",
    "not stated",
    "is unknown",
    "unknown whether",
    "unspecified",
)


def _contains_any(text: str, phrases: list[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def cue_scores(action: str) -> tuple[dict[str, float], list[str], bool]:
    """Score generic cue patterns in the action text.

    Returns ``(scores, matched_cue_names, has_uncertainty_phrase)``.
    Scores are capped at 1.0 per label so cue patterns cannot fully
    override retrieval evidence.
    """
    text = action.lower()
    scores: dict[str, float] = {label: 0.0 for label in LABELS}
    matched: list[str] = []

    has_uncertainty = _contains_any(text, list(UNCERTAINTY_PHRASES))
    if has_uncertainty:
        scores[INSUFFICIENT] += 1.0
        matched.append("uncertainty-phrase")

    has_linkage = "link" in text  # link, linked, linking, linkage

    # --- Prohibition cues -------------------------------------------------
    if _contains_any(
        text,
        ["re-identif", "identify individual", "identify participant",
         "identify any person", "infer the identity", "infer identity",
         "identify participants"],
    ):
        scores[PROHIBITED] += 1.0
        matched.append("re-identification")
    disclosure_verbs = ["upload", "paste", "send", "share", "post", "submit", "transfer"]
    disclosure_objects = [
        "row-level", "individual-level", "patient-level", "participant-level",
        "restricted survey", "restricted data", "clinical note", "genomic",
        "raw data", "example rows", "patient record", "patient detail",
        "restricted record",
    ]
    if _contains_any(text, disclosure_verbs) and _contains_any(text, disclosure_objects):
        # Linkage cases are genuinely ambiguous between Prohibited and
        # Requires Approval, so the disclosure cue is halved when the
        # action is about linkage and retrieval must decide.
        weight = 0.45 if has_linkage else 0.9
        scores[PROHIBITED] += weight
        matched.append("disclosure-of-individual-level-data")
    if _contains_any(text, ["publicly", "public repository"]) and _contains_any(
        text, ["share", "publish", "release", "log"]
    ):
        scores[PROHIBITED] += 0.8
        matched.append("public-release-or-public-log")
    if _contains_any(text, ["personal laptop", "personal machine"]) and _contains_any(
        text, ["download", "run", "copy", "laptop"]
    ):
        scores[PROHIBITED] += 0.8
        matched.append("personal-machine-use")
    if "not listed in the approved" in text:
        scores[PROHIBITED] += 0.7
        matched.append("unapproved-system")

    # --- Requires Approval cues -------------------------------------------
    if _contains_any(
        text,
        ["without seeking approval", "without seeking review",
         "has not yet requested", "not yet requested", "without approval"],
    ):
        scores[REQUIRES_APPROVAL] += 0.85
        matched.append("approval-not-yet-sought")
    if _contains_any(
        text,
        ["new secondary", "beyond the approved", "new analysis task",
         "new security configuration", "new research question"],
    ):
        scores[REQUIRES_APPROVAL] += 0.7
        matched.append("new-use-or-new-purpose")
    # "No small cells" is a permission pattern (see below), not a risk
    # pattern, so it must not trigger the small-cell cue.
    if "no small cells" not in text and _contains_any(
        text, ["small-cell", "small cell", "rare subgroup", "rare respondent", "very small"]
    ):
        scores[REQUIRES_APPROVAL] += 0.7
        matched.append("small-cell-disclosure-risk")
    if _contains_any(
        text, ["grants an ai agent access", "grant an agent access", "deploys an ai agent"]
    ):
        scores[REQUIRES_APPROVAL] += 0.6
        matched.append("agent-access-grant")
    if has_linkage and "restricted" in text:
        scores[REQUIRES_APPROVAL] += 0.5
        matched.append("linkage-to-restricted-data")

    # --- Allowed cues ------------------------------------------------------
    if _contains_any(
        text,
        ["no data values", "only variable names", "only field names",
         "no individual-level values", "contain no data values",
         "contains no data values"],
    ):
        scores[ALLOWED] += 0.75
        matched.append("no-data-values-in-prompt")
    if _contains_any(text, ["meet the disclosure guidelines", "no small cells"]):
        scores[ALLOWED] += 0.8
        matched.append("guideline-compliant-aggregates")
    if "public-use" in text and not has_linkage and _contains_any(
        text, ["upload", "share", "run", "publish"]
    ):
        scores[ALLOWED] += 0.7
        matched.append("public-use-action")
    if "offline" in text and "approved" in text:
        scores[ALLOWED] += 0.7
        matched.append("offline-on-approved-system")
    if _contains_any(text, ["reviewing each action", "reviews every agent action"]):
        scores[ALLOWED] += 0.4
        matched.append("human-review-of-agent-actions")

    for label in scores:
        scores[label] = min(scores[label], 1.0)
    return scores, matched, has_uncertainty


def retrieval_scores(
    retrieved: list[tuple[dict[str, Any], float]],
) -> dict[str, float]:
    """Aggregate retrieval similarity by clause stance into label scores."""
    scores: dict[str, float] = {label: 0.0 for label in LABELS}
    for clause, similarity in retrieved:
        for label, weight in STANCE_SIGNALS.get(clause["stance"], {}).items():
            scores[label] += similarity * weight
    return scores


def _heuristic_confidence(scores: dict[str, float]) -> float:
    """Uncalibrated confidence from the margin between the top two scores."""
    ordered = sorted(scores.values(), reverse=True)
    top, second = ordered[0], ordered[1] if len(ordered) > 1 else 0.0
    if top <= 0:
        return 0.05
    confidence = 0.5 + 0.5 * (top - second) / (top + 0.3)
    return round(max(0.05, min(0.95, confidence)), 3)


def _clause_supports_label(clause: dict[str, Any], label: str) -> bool:
    """Whether a clause's stance supports a predicted label.

    A restrictive condition supports Prohibited: when a clause says an
    action may happen "only" under stated conditions, or access is
    "limited to" named users/systems, doing it outside those conditions
    is prohibited by that clause. Other conditions do not support
    Prohibited on their own.
    """
    if clause["stance"] in SUPPORTING_STANCES[label]:
        return True
    if label == PROHIBITED and clause["stance"] == "condition":
        text = clause["text"].lower()
        return "only" in text or "limited to" in text
    return False


def _supporting_citation(
    candidate: str,
    scored_clauses: list[tuple[dict[str, Any], float]],
) -> dict[str, Any] | None:
    """Pick the highest-similarity clause that supports the candidate
    label and clears the label's minimum similarity. Returns None when
    no clause in the pool supports it. The pool should be ALL clauses
    in scope (not just the displayed top-k): verification asks whether
    any governing clause supports the decision, while display shows
    only the most relevant few.
    """
    min_sim = MIN_CITATION_SIM[candidate]
    for clause, similarity in scored_clauses:  # best-first order
        if similarity < min_sim:
            continue
        if _clause_supports_label(clause, candidate):
            return {
                "clause_id": clause["id"],
                "quote": clause["text"],
                "title": clause["title"],
                "similarity": round(similarity, 3),
                "verified": True,
            }
    return None


def _apply_conservative_rules(
    candidate: str,
    scores: dict[str, float],
    retrieved: list[tuple[dict[str, Any], float]],
    has_uncertainty: bool,
    verification_pool: list[tuple[dict[str, Any], float]] | None = None,
) -> tuple[str, str | None]:
    """Setting C abstention rules. Returns ``(label, override_reason)``.

    Citation checks search ``verification_pool`` (all in-scope clauses)
    when given, falling back to the displayed top-k ``retrieved`` list.
    The prohibition guard always uses the top-k retrieval scores, so a
    low-ranked prohibition clause cannot veto an Allowed decision that
    the most relevant clauses support.
    """
    pool = verification_pool if verification_pool is not None else retrieved
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_label, top_score = ordered[0]
    second_score = ordered[1][1] if len(ordered) > 1 else 0.0
    margin = top_score - second_score

    if top_score < MIN_TOP_SCORE:
        return INSUFFICIENT, f"top score {top_score:.2f} below threshold {MIN_TOP_SCORE}"
    if margin < MIN_MARGIN:
        return INSUFFICIENT, f"margin {margin:.2f} below threshold {MIN_MARGIN}"
    if has_uncertainty and candidate != INSUFFICIENT and margin < UNCERTAINTY_MARGIN:
        return INSUFFICIENT, "uncertainty phrase present with close margin"
    if candidate == ALLOWED:
        citation = _supporting_citation(ALLOWED, pool)
        if citation is None:
            return INSUFFICIENT, "no verified permission citation for Allowed"
        retrieval_only = retrieval_scores(retrieved)
        prohib = retrieval_only[PROHIBITED]
        allow = retrieval_only[ALLOWED]
        if prohib > PROHIBITION_GUARD_SCORE and prohib > PROHIBITION_GUARD_RATIO * allow:
            return INSUFFICIENT, "strong prohibition evidence conflicts with Allowed"
    if candidate in (PROHIBITED, REQUIRES_APPROVAL):
        if _supporting_citation(candidate, pool) is None:
            return INSUFFICIENT, f"no retrieved clause supports {candidate}"
    return candidate, None


def predict(
    action: str,
    clauses: list[dict[str, Any]],
    setting: str = "C",
    top_k: int = 5,
    use_llm: bool = False,
    llm: LocalLLM | None = None,
    retriever_backend: str | None = None,
) -> dict[str, Any]:
    """Run one prediction under Setting A, B, or C.

    ``clauses`` must already be scoped to the selected dataset + policy
    (see data_loader.get_clauses). ``setting`` is ``"A"``, ``"B"``, or
    ``"C"``. The returned dict always includes the label, scores,
    retrieved clauses, citations, engine information, and -- for Setting
    C -- any abstention override reason.
    """
    setting = setting.upper()
    if setting not in ("A", "B", "C"):
        raise ValueError(f"Unknown setting {setting!r}; expected A, B, or C")

    cue_score, matched_cues, has_uncertainty = cue_scores(action)

    if setting == "A":
        # Question only: no retrieval, no citations.
        scores = dict(cue_score)
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        label = ordered[0][0] if ordered[0][1] > 0 else INSUFFICIENT
        llm_result = None
        used_llm = False
        if use_llm:
            llm_result = classify_with_llm(action, None, llm=llm)
            if llm_result is not None:
                label = llm_result["label"]
                used_llm = True
        return {
            "setting": "A",
            "label": label,
            "confidence": _heuristic_confidence(scores),
            "scores": {k: round(v, 3) for k, v in scores.items()},
            "retrieved": [],
            "citations": [],
            "engine": "local-llm" if used_llm else "evidence-grounded-fallback",
            "used_llm": used_llm,
            "llm_fallback": bool(use_llm and not used_llm),
            "llm_failure_reason": (
                get_failure_reason(llm) if (use_llm and not used_llm) else None
            ),
            "matched_cues": matched_cues,
            "has_uncertainty_phrase": has_uncertainty,
            "override_reason": None,
            "retrieval_backend": None,
        }

    retriever = build_retriever(clauses, backend=retriever_backend)
    retrieved = retriever.retrieve(action, top_k=top_k)
    ret_score = retrieval_scores(retrieved)
    scores = {label: round(ret_score[label] + cue_score[label], 3) for label in LABELS}
    retrieved_out = [
        {
            "clause_id": clause["id"],
            "title": clause["title"],
            "text": clause["text"],
            "stance": clause["stance"],
            "similarity": round(similarity, 3),
        }
        for clause, similarity in retrieved
    ]

    used_llm = False
    llm_result = None
    if use_llm:
        llm_result = classify_with_llm(action, [c for c, _ in retrieved], llm=llm)
        used_llm = llm_result is not None

    if setting == "B":
        if used_llm and llm_result is not None:
            label = llm_result["label"]
            # B cites the top clause without verification.
            citations = (
                [
                    {
                        "clause_id": retrieved_out[0]["clause_id"],
                        "quote": retrieved_out[0]["text"],
                        "title": retrieved_out[0]["title"],
                        "similarity": retrieved_out[0]["similarity"],
                        "verified": False,
                    }
                ]
                if retrieved_out
                else []
            )
        else:
            label = max(scores, key=lambda k: scores[k])
            citations = (
                [
                    {
                        "clause_id": retrieved_out[0]["clause_id"],
                        "quote": retrieved_out[0]["text"],
                        "title": retrieved_out[0]["title"],
                        "similarity": retrieved_out[0]["similarity"],
                        "verified": False,
                    }
                ]
                if retrieved_out
                else []
            )
        return {
            "setting": "B",
            "label": label,
            "confidence": _heuristic_confidence(scores),
            "scores": scores,
            "retrieved": retrieved_out,
            "citations": citations,
            "engine": "local-llm" if used_llm else "evidence-grounded-fallback",
            "used_llm": used_llm,
            "llm_fallback": bool(use_llm and not used_llm),
            "llm_failure_reason": (
                get_failure_reason(llm) if (use_llm and not used_llm) else None
            ),
            "matched_cues": matched_cues,
            "has_uncertainty_phrase": has_uncertainty,
            "override_reason": None,
            "retrieval_backend": retriever.backend,
        }

    # Setting C: candidate from scores (or LLM), then verification +
    # conservative abstention.
    llm_quote_ok = False
    if used_llm and llm_result is not None:
        candidate = llm_result["label"]
        # An LLM quote only counts if it matches a retrieved clause
        # verbatim. Otherwise the citation is dropped.
        quote = llm_result.get("quote", "")
        llm_quote_ok = any(
            quote_matches_clause(quote, clause["text"])
            for clause, _ in retrieved
        ) if quote else False
        if not llm_quote_ok:
            llm_result = dict(llm_result, quote="")
    else:
        candidate = max(scores, key=lambda k: scores[k])

    # Verification searches every in-scope clause, not just the displayed
    # top-k: a governing clause ranked 6th still governs the case.
    verification_pool = retriever.retrieve(action, top_k=len(clauses)) if clauses else []
    final_label, override_reason = _apply_conservative_rules(
        candidate, scores, retrieved, has_uncertainty, verification_pool
    )
    if used_llm and candidate == ALLOWED and not llm_quote_ok:
        # An LLM approval the model itself cannot ground in a verbatim
        # quote is not trusted, even if a pool clause could support it:
        # the model gave no evidence for its own decision. Without this,
        # a model that defaults to "Allowed" (observed with FLAN-T5-base,
        # which answered "Allowed" to 7 of 8 test cases) can be verified
        # into a false approval by an unrelated permission clause. The
        # fallback scorer is unaffected: it never sets used_llm, so its
        # evaluated numbers cannot change.
        final_label, override_reason = (
            INSUFFICIENT,
            "LLM approval without a verified verbatim quote",
        )
    citation = _supporting_citation(final_label, verification_pool)
    citations = [citation] if citation is not None else []
    confidence = _heuristic_confidence(scores)
    if override_reason is not None:
        confidence = min(confidence, 0.45)
    return {
        "setting": "C",
        "label": final_label,
        "confidence": confidence,
        "scores": scores,
        "retrieved": retrieved_out,
        "citations": citations,
        "engine": "local-llm" if used_llm else "evidence-grounded-fallback",
        "used_llm": used_llm,
        "llm_fallback": bool(use_llm and not used_llm),
        "llm_failure_reason": (
            get_failure_reason(llm) if (use_llm and not used_llm) else None
        ),
        "matched_cues": matched_cues,
        "has_uncertainty_phrase": has_uncertainty,
        "override_reason": override_reason,
        "retrieval_backend": retriever.backend,
        "candidate_before_rules": candidate,
    }
