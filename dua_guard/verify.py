"""Citation verification.

This module is GenAI component 5 in the report (output verification /
hallucination mitigation). Its job is narrow and strict: a quoted
citation counts only if it matches a retrieved clause *verbatim* (after
normalizing case, whitespace, and punctuation). Anything else is dropped,
not repaired. The full pipeline never outputs ``Allowed`` without a
verified citation (see classify.py).

Why verbatim matching? A compliance assistant that paraphrases a clause
as a quote can silently change its meaning ("must not" becoming "should
not", for example). Verbatim matching makes every displayed quote
checkable against the clause set by the reader.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    lowered = text.lower()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return re.sub(r"\s+", " ", no_punct).strip()


def quote_matches_clause(quote: str, clause_text: str, min_ratio: float = 0.92) -> bool:
    """Return True if ``quote`` is a verbatim (normalized) part of a clause.

    A quote matches when the normalized quote is a substring of the
    normalized clause text, or when the whole-quote similarity ratio is
    at least ``min_ratio`` (covers a trailing word cut off at a display
    boundary). Short quotes (under 20 normalized characters) never match:
    a fragment like "must not" proves nothing about which clause it came
    from.
    """
    normalized_quote = normalize_text(quote)
    normalized_clause = normalize_text(clause_text)
    if len(normalized_quote) < 20:
        return False
    if normalized_quote in normalized_clause:
        return True
    ratio = difflib.SequenceMatcher(None, normalized_quote, normalized_clause).ratio()
    return ratio >= min_ratio


def verify_citation(
    quote: str, retrieved_clauses: list[tuple[dict[str, Any], float]]
) -> tuple[bool, str | None]:
    """Check one quote against the retrieved clauses.

    Returns ``(verified, clause_id)``. Only clauses in the retrieved set
    can verify a quote: the system cannot cite a clause it did not
    retrieve for this query.
    """
    for clause, _score in retrieved_clauses:
        if quote_matches_clause(quote, clause["text"]):
            return True, clause["id"]
    return False, None


def verify_citations(
    quotes: list[str], retrieved_clauses: list[tuple[dict[str, Any], float]]
) -> list[dict[str, Any]]:
    """Verify each quote; return only the verified ones with clause ids."""
    verified: list[dict[str, Any]] = []
    seen: set[str] = set()
    for quote in quotes:
        ok, clause_id = verify_citation(quote, retrieved_clauses)
        if ok and clause_id is not None and clause_id not in seen:
            seen.add(clause_id)
            clause = next(c for c, _ in retrieved_clauses if c["id"] == clause_id)
            verified.append(
                {"clause_id": clause_id, "quote": clause["text"], "title": clause["title"]}
            )
    return verified


def citation_is_in_evidence_set(
    cited_ids: list[str], evidence_ids: list[str]
) -> bool:
    """Citation accuracy helper for evaluation: at least one cited clause
    must be in the scenario's ground-truth evidence set.

    This is a strict definition, stated here so evaluation numbers are
    reproducible: a citation to a different-but-related clause does not
    count, even if it looks plausible. See evaluate.py for the full
    citation-accuracy definition, including the no-citation case.
    """
    return any(cited in evidence_ids for cited in cited_ids)
