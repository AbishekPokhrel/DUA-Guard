"""Explanation and recommendation generation.

This module is GenAI component 6 in the report (LLM-based recommendation /
explanation generation). In the current build, explanations are generated
from deterministic templates filled ONLY with verified citations and the
pipeline's own scores -- no free-form generation is allowed to invent
clause language. If a local LLM is available, its one-sentence reason
may be shown as an additional, clearly labelled model note, but the
template explanation and the verified quotes remain the primary output
and are never replaced by model text.

The separation matters: the explanation must be faithful to the cited
clauses even when the underlying model is not. Templates guarantee that
every claim in the explanation traces to a retrieved clause id.
"""

from __future__ import annotations

from typing import Any

from . import ALLOWED, INSUFFICIENT, PROHIBITED, REQUIRES_APPROVAL


def build_explanation(prediction: dict[str, Any]) -> str:
    """Build a short explanation from the prediction's citations/scores."""
    label = prediction["label"]
    citations = prediction.get("citations", [])
    cited_ids = ", ".join(c["clause_id"] for c in citations) if citations else "none"
    if label == ALLOWED:
        base = (
            "The retrieved clauses permit this action as described. "
            f"The decision rests on {cited_ids}. Check that the action you "
            "actually take matches the description you entered: adding data "
            "values, new recipients, or a different system can change the answer."
        )
    elif label == REQUIRES_APPROVAL:
        base = (
            "The retrieved clauses do not permit this action as described "
            "without prior approval, amendment, or review. "
            f"The governing clauses are {cited_ids}. Do not proceed until "
            "the approval is obtained and recorded."
        )
    elif label == PROHIBITED:
        base = (
            "The retrieved clauses prohibit this action as described. "
            f"The governing clauses are {cited_ids}. Do not do this, and do "
            "not rephrase the action to evade the restriction: the same "
            "disclosure through a different tool is still the same disclosure."
        )
    else:
        reason = prediction.get("override_reason")
        base = (
            "DUA Guard cannot decide this case from the information given. "
            "Either a fact the clauses make important is missing, the "
            "evidence is weak or conflicting, or no clause clearly supports "
            "a decision."
        )
        if reason:
            base += f" (Abstention reason: {reason}.)"
        if cited_ids != "none":
            base += f" The closest clauses found were {cited_ids}."
        base += " A human reviewer should decide."
    return base


def recommended_next_steps(prediction: dict[str, Any], dataset_name: str = "") -> list[str]:
    """Actionable next steps for each label. Never legal advice."""
    label = prediction["label"]
    if label == ALLOWED:
        return [
            "Keep a record of the decision: the action as described, the cited clauses, and the date.",
            "If any detail changes (data values added, new recipients, different tool or system), re-check before proceeding.",
            "Follow the agreement's citation and acknowledgement requirements in any publication.",
        ]
    if label == REQUIRES_APPROVAL:
        return [
            "Identify the approver named in the authoritative agreement (data provider, access committee, or institution).",
            "Submit an amendment or approval request describing exactly the action, tool, data, and systems involved.",
            "Wait for written approval before proceeding, and keep the approval with your project records.",
            "If approval is denied, do not proceed under a different description of the same action.",
        ]
    if label == PROHIBITED:
        return [
            "Do not carry out the action as described.",
            "Consider a compliant alternative: aggregate-only analysis, code prompts with no data values, or local processing on an approved system -- and re-check the alternative here.",
            "If you believe the prohibition does not apply, ask the data provider or your institution in writing; do not rely on this tool to override the agreement.",
        ]
    steps = [
        "Add the missing information to your description and re-check: approval status, whether data values are included, where data will be stored or sent, and who will receive outputs.",
        "Ask a human reviewer (data provider contact, supervisor, or institutional compliance contact) to decide.",
        "Do not treat the absence of a Prohibited label as permission: Insufficient Information means the system could not decide.",
    ]
    if prediction.get("has_uncertainty_phrase"):
        steps.insert(
            0,
            "Your description leaves out a decision-relevant fact. State it explicitly: for example, whether approval was obtained, what exactly will be uploaded, and which vendor settings are enabled.",
        )
    return steps


def format_citations_for_display(prediction: dict[str, Any]) -> list[dict[str, str]]:
    """Citations in display form: clause id, title, and verbatim quote."""
    return [
        {
            "clause_id": c["clause_id"],
            "title": c.get("title", ""),
            "quote": c["quote"],
        }
        for c in prediction.get("citations", [])
    ]
