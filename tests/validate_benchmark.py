"""Benchmark validation script.

Run:  python tests/validate_benchmark.py

Checks that every scenario is well formed, every evidence clause id
resolves to a real clause in the scenario's own dataset/policy, no
actions or ids are duplicated, and the category/label counts match the
design (7/7/7/7/6/6 categories, 10 of each label). Exits non-zero if any
check fails, so it can be used as a gate before running the evaluation.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dua_guard.data_loader import load_benchmark, validate_benchmark

EXPECTED_CATEGORIES = {
    "Raw Data Upload": 7,
    "Metadata Usage": 7,
    "AI Code Generation": 7,
    "Local Models": 7,
    "Derived Results": 6,
    "AI Agents": 6,
}
EXPECTED_LABELS = {
    "Allowed": 10,
    "Requires Approval": 10,
    "Prohibited": 10,
    "Insufficient Information / Requires Human Review": 10,
}


def main() -> int:
    problems = validate_benchmark()
    benchmark = load_benchmark()
    scenarios = benchmark["scenarios"]
    category_counts = Counter(s["category"] for s in scenarios)
    label_counts = Counter(s["ground_truth"] for s in scenarios)
    if dict(category_counts) != EXPECTED_CATEGORIES:
        problems.append(
            f"category counts {dict(category_counts)} != expected {EXPECTED_CATEGORIES}"
        )
    if dict(label_counts) != EXPECTED_LABELS:
        problems.append(
            f"label counts {dict(label_counts)} != expected {EXPECTED_LABELS}"
        )
    if len(scenarios) != 40:
        problems.append(f"expected 40 scenarios, found {len(scenarios)}")
    if problems:
        print("VALIDATION FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"VALIDATION PASSED: {len(scenarios)} scenarios, "
          f"categories {dict(category_counts)}, labels {dict(label_counts)}")
    print("All evidence clause ids resolve to the scenario's own dataset/policy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
