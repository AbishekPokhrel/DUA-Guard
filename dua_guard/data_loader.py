"""Data loading, clause indexing, and custom-DUA clause extraction.

This module is GenAI component 1 in the report (document intelligence /
information extraction): it turns agreement and policy documents into
structured clause records with stable IDs, titles, text, stance, and topics.

The bundled clause sets are REPRESENTATIVE paraphrases of common public
Data Use Agreement patterns, written for classroom evaluation. They are
NOT verbatim legal documents. See data/agreements.json ``disclaimer`` and
``pattern_sources`` for grounding.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file and return its contents."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_agreements(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[dict[str, Any]]:
    """Return the list of agreement records (each with its clauses)."""
    return load_json(Path(data_dir) / "agreements.json")["agreements"]


def load_policies(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[dict[str, Any]]:
    """Return the list of AI-policy records (each with its clauses)."""
    return load_json(Path(data_dir) / "ai_policies.json")["policies"]


def load_benchmark(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Return the full benchmark document (metadata + scenarios)."""
    return load_json(Path(data_dir) / "benchmark.json")


def build_clause_index(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> dict[str, dict[str, Any]]:
    """Build ``{clause_id: clause}`` over all agreements and policies.

    Each clause record is annotated with ``source_id`` (the agreement or
    policy it belongs to) and ``source_type`` (``"agreement"`` or ``"policy"``).
    """
    index: dict[str, dict[str, Any]] = {}
    for agreement in load_agreements(data_dir):
        for clause in agreement["clauses"]:
            record = dict(clause)
            record["source_id"] = agreement["id"]
            record["source_type"] = "agreement"
            record["source_name"] = agreement["name"]
            index[record["id"]] = record
    for policy in load_policies(data_dir):
        for clause in policy["clauses"]:
            record = dict(clause)
            record["source_id"] = policy["id"]
            record["source_type"] = "policy"
            record["source_name"] = policy["name"]
            index[record["id"]] = record
    return index


def get_clauses(
    dataset_id: str,
    policy_id: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> list[dict[str, Any]]:
    """Return the clauses for one dataset agreement plus one AI policy.

    Retrieval is scoped to exactly these clauses: the system never cites a
    clause from a different agreement. This scoping is what lets the system
    distinguish, for example, uploading public-use data (permitted) from
    uploading restricted data (prohibited).
    """
    index = build_clause_index(data_dir)
    clauses = [
        clause
        for clause in index.values()
        if clause["source_id"] in (dataset_id, policy_id)
    ]
    # Keep a stable order: agreement clauses first, then policy clauses,
    # each in file order (dict insertion order is preserved).
    clauses.sort(key=lambda c: (0 if c["source_type"] == "agreement" else 1, c["id"]))
    return clauses


def get_agreement(dataset_id: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Return one agreement record by id, raising KeyError if unknown."""
    for agreement in load_agreements(data_dir):
        if agreement["id"] == dataset_id:
            return agreement
    raise KeyError(f"Unknown dataset id: {dataset_id}")


def get_policy(policy_id: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Return one AI-policy record by id, raising KeyError if unknown."""
    for policy in load_policies(data_dir):
        if policy["id"] == policy_id:
            return policy
    raise KeyError(f"Unknown AI policy id: {policy_id}")


# ---------------------------------------------------------------------------
# Custom DUA extraction (used by the Streamlit app when a user pastes or
# uploads their own agreement text). This is a transparent, rule-based
# splitter: it does NOT invent clause meanings. Custom clauses get stance
# "condition" (unknown effect) so the conservative pipeline treats them as
# weak evidence and abstains more often -- the honest behaviour for text
# the system has not classified.
# ---------------------------------------------------------------------------

_SECTION_RE = re.compile(r"^\s*(?:section\s+\d+|article\s+\d+|\d+[.)])\s+", re.IGNORECASE)


def extract_clauses_from_text(text: str, prefix: str = "CUSTOM") -> list[dict[str, Any]]:
    """Split pasted/uploaded agreement text into clause-like records.

    Splitting rules, in order: blank-line separated paragraphs; lines that
    start a numbered/section heading start a new clause; very short
    fragments are merged into the previous clause. Paragraphs shorter than
    25 characters are dropped as probable headings.
    """
    if not text or not text.strip():
        return []
    paragraphs = [p.strip().replace("\n", " ") for p in re.split(r"\n\s*\n", text)]
    chunks: list[str] = []
    for paragraph in paragraphs:
        if not paragraph:
            continue
        # A paragraph may contain several numbered items on one line block;
        # split on " 1. ", " 2. " style markers when present.
        parts = re.split(r"\s+(?=\d+[.)]\s+[A-Z])", paragraph)
        chunks.extend(part.strip() for part in parts if part.strip())
    clauses: list[dict[str, Any]] = []
    for chunk in chunks:
        chunk = re.sub(r"\s+", " ", chunk).strip()
        if len(chunk) < 25:
            # Probable heading: prepend it to the next clause if possible.
            if clauses:
                continue
            continue
        clauses.append(
            {
                "id": f"{prefix}-{len(clauses) + 1:02d}",
                "title": chunk[:60].rstrip() + ("..." if len(chunk) > 60 else ""),
                "text": chunk,
                "stance": "condition",
                "topics": [],
                "source_id": "custom-dua",
                "source_type": "custom",
                "source_name": "User-provided agreement text",
            }
        )
    return clauses


def validate_benchmark(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[str]:
    """Validate the benchmark and return a list of problems (empty = valid).

    Checks: every evidence clause id resolves; every scenario has the
    required fields; no duplicate scenario ids or actions; label and
    category counts are reported by the caller (see tests/validate_benchmark.py).
    """
    problems: list[str] = []
    index = build_clause_index(data_dir)
    benchmark = load_benchmark(data_dir)
    scenarios = benchmark.get("scenarios", [])
    seen_ids: set[str] = set()
    seen_actions: set[str] = set()
    required = {
        "id",
        "category",
        "dataset",
        "ai_tool",
        "action",
        "ground_truth",
        "evidence_clause_ids",
        "rationale",
        "uncertainty",
        "uncertainty_note",
    }
    agreement_ids = {a["id"] for a in load_agreements(data_dir)}
    policy_ids = {p["id"] for p in load_policies(data_dir)}
    for scenario in scenarios:
        missing = required - set(scenario)
        if missing:
            problems.append(f"{scenario.get('id', '?')}: missing fields {sorted(missing)}")
        sid = scenario.get("id", "?")
        if sid in seen_ids:
            problems.append(f"{sid}: duplicate scenario id")
        seen_ids.add(sid)
        action = scenario.get("action", "")
        if action in seen_actions:
            problems.append(f"{sid}: duplicate action text")
        seen_actions.add(action)
        if scenario.get("dataset") not in agreement_ids:
            problems.append(f"{sid}: unknown dataset {scenario.get('dataset')!r}")
        if scenario.get("ai_tool") not in policy_ids:
            problems.append(f"{sid}: unknown ai_tool {scenario.get('ai_tool')!r}")
        for clause_id in scenario.get("evidence_clause_ids", []):
            if clause_id not in index:
                problems.append(f"{sid}: evidence clause {clause_id} does not exist")
        # Evidence should come from the scenario's own dataset/policy, so a
        # cited clause can actually govern the case. Custom exceptions are
        # not allowed: this keeps citations honest.
        allowed_sources = {scenario.get("dataset"), scenario.get("ai_tool")}
        for clause_id in scenario.get("evidence_clause_ids", []):
            clause = index.get(clause_id)
            if clause and clause["source_id"] not in allowed_sources:
                problems.append(
                    f"{sid}: evidence clause {clause_id} belongs to "
                    f"{clause['source_id']}, not to this scenario's dataset/policy"
                )
    if not scenarios:
        problems.append("benchmark has no scenarios")
    return problems
