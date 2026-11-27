"""DUA Guard: evidence-grounded compliance assistant for Data Use Agreements.

This package implements the full pipeline described in the project proposal,
reduced in scope per instructor feedback:

    user action -> retrieval (RAG) -> classification -> citation verification
    -> explanation + recommendation

Labels (4, per instructor feedback -- the 4th label is required, not optional):
    Allowed, Requires Approval, Prohibited,
    Insufficient Information / Requires Human Review

Honesty contract: this system gives an evidence-based *interpretation* of
representative clause sets. It is NOT legal advice and NOT authoritative
institutional compliance advice. See README.md and report/FINAL_REPORT.md.
"""

ALLOWED = "Allowed"
REQUIRES_APPROVAL = "Requires Approval"
PROHIBITED = "Prohibited"
INSUFFICIENT = "Insufficient Information / Requires Human Review"

LABELS = [ALLOWED, REQUIRES_APPROVAL, PROHIBITED, INSUFFICIENT]

DISCLAIMER = (
    "DUA Guard gives an evidence-based interpretation of representative "
    "clause sets. It is not legal advice and not authoritative legal or "
    "institutional compliance advice. Always check the authoritative "
    "agreement and consult your institution before acting on restricted data."
)

__all__ = [
    "ALLOWED",
    "REQUIRES_APPROVAL",
    "PROHIBITED",
    "INSUFFICIENT",
    "LABELS",
    "DISCLAIMER",
]
