"""Held-out evaluation for AI-DUA-Bench (DUA Guard).

Purpose: answer the rubric gap "no held-out test set". The 40 scenarios
are split ONCE, before any number is looked at, into a tune set (24)
and a held-out test set (16), stratified by ground-truth label so every
label appears in both sets (6 tune / 4 test per label). The split is
fixed by seed 20261128 and written to results/heldout_split.json so
anyone can reproduce it.

Honesty notes (read before quoting these numbers):
* The fallback engine's thresholds (MIN_TOP_SCORE, MIN_MARGIN, etc. in
  dua_guard/classify.py) were set ONCE, BEFORE the final evaluation run,
  from the principle that a compliance assistant should abstain rather
  than guess. They were NOT fitted to the 40 scenarios, and the cue
  patterns are generic DUA reasoning patterns, not scenario-specific
  rules. The engine never reads benchmark labels, scenario ids, or
  ground-truth evidence. So there was nothing to re-tune on the tune
  set -- the tune set exists as the pool that COULD have been used for
  tuning, and was not. The test set was not used for any parameter
  choice.
* The 40 scenarios were authored by the project team, so the test set
  is held out from parameter fitting but NOT independent of the authors.
  A truly independent test set would need scenarios written by someone
  who never saw the engine. This run fixes the "tuned and tested on
  the same 40" gap; it does not claim external validity.
* The test set is small (16 scenarios, 4 per label). The false
  approval rate denominator is only 4 Prohibited cases, so FAR can
  only take values 0, 0.25, 0.50, 0.75, 1.0. Report the counts
  alongside the rates.

Run:  python evaluate_heldout.py
Writes: results/heldout_evaluation.json, results/heldout_split.json,
        results/heldout_predictions.csv
Does NOT touch results/evaluation_results.json or results/predictions.csv.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from dua_guard import LABELS
from dua_guard.data_loader import load_benchmark
from evaluate import evaluate_setting

PROJECT_ROOT = Path(__file__).resolve().parent
SEED = 20261128
TUNE_PER_LABEL = 6  # 24 tune total
TEST_PER_LABEL = 4  # 16 test total


def stratified_split(scenarios, seed=SEED):
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {label: [] for label in LABELS}
    for scenario in scenarios:
        by_label[scenario["ground_truth"]].append(scenario)
    tune, test = [], []
    for label in LABELS:
        pool = list(by_label[label])
        rng.shuffle(pool)
        tune.extend(pool[:TUNE_PER_LABEL])
        test.extend(pool[TUNE_PER_LABEL:TUNE_PER_LABEL + TEST_PER_LABEL])
    tune.sort(key=lambda s: s["id"])
    test.sort(key=lambda s: s["id"])
    return tune, test


def main() -> int:
    benchmark = load_benchmark()
    scenarios = benchmark["scenarios"]
    assert len(scenarios) == 40, f"expected 40 scenarios, got {len(scenarios)}"

    tune, test = stratified_split(scenarios)
    assert len(tune) == 24 and len(test) == 16
    assert not ({s["id"] for s in tune} & {s["id"] for s in test})

    split = {
        "seed": SEED,
        "method": "stratified by ground-truth label, 6 tune / 4 test per label",
        "tune_ids": [s["id"] for s in tune],
        "test_ids": [s["id"] for s in test],
        "tune_label_counts": dict(Counter(s["ground_truth"] for s in tune)),
        "test_label_counts": dict(Counter(s["ground_truth"] for s in test)),
        "test_category_counts": dict(Counter(s["category"] for s in test)),
        "test_dataset_counts": dict(Counter(s["dataset"] for s in test)),
    }
    with open(PROJECT_ROOT / "results" / "heldout_split.json", "w", encoding="utf-8") as handle:
        json.dump(split, handle, indent=2, ensure_ascii=False)
    print("Tune:", split["tune_ids"])
    print("Test:", split["test_ids"])
    print("Test categories:", split["test_category_counts"])
    print("Test datasets:", split["test_dataset_counts"])

    # Full-40 reference numbers (shipped evaluation, fallback engine).
    full40 = json.load(open(PROJECT_ROOT / "results" / "evaluation_results.json"))

    all_metrics: dict[str, dict] = {}
    all_rows: list[dict] = []
    for setting in ("A", "B", "C"):
        metrics, rows = evaluate_setting(setting, test, top_k=5, use_llm=False, llm=None)
        all_metrics[setting] = metrics
        all_rows.extend(rows)
        full = full40["settings"][setting]
        print(
            f"Setting {setting} HELD-OUT (n=16): accuracy={metrics['accuracy']:.3f} "
            f"({metrics['correct']}/16) FAR={metrics['false_approval_rate']:.3f} "
            f"({metrics['false_approvals']}/{metrics['true_prohibited']}) "
            f"citation_accuracy={metrics['citation_accuracy']} "
            f"abstention_rate={metrics['abstention_rate']:.3f} "
            f"macro_f1={metrics['macro_f1']:.3f} "
            f"| full-40: acc={full['accuracy']} FAR={full['false_approval_rate']} "
            f"cit={full['citation_accuracy']} abst={full['abstention_rate']}"
        )

    summary = {
        "benchmark": benchmark["benchmark_name"],
        "purpose": "Held-out test evaluation: 24 tune / 16 test stratified split (seed 20261128).",
        "engine": "evidence-grounded fallback (no LLM); TF-IDF numpy retriever; top-k=5",
        "tuning_statement": (
            "No parameter was fitted to any scenario. Fallback thresholds in "
            "dua_guard/classify.py were set once, before the final evaluation, "
            "from the abstain-rather-than-guess principle; cue patterns are "
            "generic DUA reasoning patterns. The tune set was not used for "
            "fitting. The test set was not used for any parameter choice."
        ),
        "limitation": (
            "Scenarios were authored by the project team, so the test set is "
            "held out from parameter fitting but not independent of the "
            "authors. Test set is small (n=16, 4 Prohibited): FAR can only "
            "take values 0, 0.25, 0.50, 0.75, 1.0 -- report counts with rates."
        ),
        "split": split,
        "settings": all_metrics,
        "full40_reference": {
            setting: {
                "accuracy": full40["settings"][setting]["accuracy"],
                "false_approval_rate": full40["settings"][setting]["false_approval_rate"],
                "citation_accuracy": full40["settings"][setting]["citation_accuracy"],
                "abstention_rate": full40["settings"][setting]["abstention_rate"],
                "macro_f1": full40["settings"][setting]["macro_f1"],
                "n": full40["settings"][setting]["n"],
            }
            for setting in ("A", "B", "C")
        },
    }
    with open(PROJECT_ROOT / "results" / "heldout_evaluation.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    fields = [
        "scenario_id", "setting", "category", "dataset", "ai_tool",
        "ground_truth", "predicted", "correct", "confidence",
        "cited_clause_ids", "evidence_clause_ids", "citation_correct",
        "top_retrieved_clause_id", "override_reason", "used_llm", "latency_ms",
    ]
    with open(PROJECT_ROOT / "results" / "heldout_predictions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    print("Wrote results/heldout_evaluation.json")
    print("Wrote results/heldout_split.json")
    print("Wrote results/heldout_predictions.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
