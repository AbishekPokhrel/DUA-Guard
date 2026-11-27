"""DUA Guard — Gradio front end.

Same pipeline, same data, same honesty contract as the Streamlit app
(app.py): retrieval -> classification -> citation verification ->
explanation + recommendation, over the same representative clause sets.
This front end exists because Hugging Face Spaces no longer offers a
Streamlit SDK, and a Gradio Space on ZeroGPU (free, GPU-backed) is the
free way for anyone with the link to actually use the local LLM.

Deploy: upload this file as ``app.py`` plus ``dua_guard/``, ``data/``
and ``results/`` to a Gradio Space, with ``requirements-gradio.txt``
renamed to ``requirements.txt``. See DEPLOY.md.

ZeroGPU requirement: the check function carries ``@spaces.GPU`` — a
ZeroGPU Space refuses to start without at least one GPU-decorated
function. The decorator is a no-op when the ``spaces`` package is
absent, so local runs are unaffected.

The LLM checkbox defaults to ON here (unlike the Streamlit demo app):
the point of the deployment is that visitors can use the free local
model. The first LLM check downloads google/flan-t5-base (~1 GB). If
the model cannot load, the result says so and the evidence-grounded
fallback engine produces the answer instead — exactly as in app.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import gradio as gr

from dua_guard import DISCLAIMER, LABELS
from dua_guard.classify import predict
from dua_guard.data_loader import (
    build_clause_index,
    extract_clauses_from_text,
    get_agreement,
    get_clauses,
    load_agreements,
    load_benchmark,
    load_policies,
)
from dua_guard.explain import (
    build_explanation,
    format_citations_for_display,
    recommended_next_steps,
)
from dua_guard.llm_client import MODEL_NAME

try:
    import spaces
except ImportError:  # pragma: no cover - local runs without the Spaces runtime
    # ZeroGPU Spaces require at least one @spaces.GPU function or the
    # Space refuses to start ("No @spaces.GPU function detected"). The
    # `spaces` package is pre-installed on Spaces; locally the decorator
    # is a no-op so the app still runs for testing.
    class _SpacesShim:
        @staticmethod
        def GPU(func=None, **_kwargs):
            if func is None:
                return lambda f: f
            return func

    spaces = _SpacesShim()

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_PATH = PROJECT_ROOT / "results" / "evaluation_results.json"
RESULTS_LLM_PATH = PROJECT_ROOT / "results-llm" / "evaluation_results.json"


def _backend_label() -> str:
    """Display name for the retrieval backend selected via env var."""
    backend = os.environ.get("DUA_RETRIEVAL_BACKEND", "numpy").lower()
    if backend in ("embeddings", "embedding", "sentence-transformers", "st"):
        return "Dense embeddings (all-MiniLM-L6-v2)"
    if backend in ("sklearn", "scikit-learn", "tfidf-sklearn"):
        return "TF-IDF (scikit-learn)"
    return "TF-IDF (NumPy, offline by default)"

AGREEMENTS = load_agreements()
POLICIES = load_policies()
BENCHMARK = load_benchmark()
CLAUSE_INDEX = build_clause_index()

DATASET_CHOICES = [(a["name"], a["id"]) for a in AGREEMENTS]
POLICY_CHOICES = [(p["name"], p["id"]) for p in POLICIES]

SETTING_HELP = {
    "A": "Setting A — No-RAG baseline (question only, no citations)",
    "B": "Setting B — Retrieval + classification, top clause cited without verification",
    "C": "Setting C — Full DUA Guard: retrieval + citation verification + conservative abstention",
}

EXAMPLE_ACTIONS = {
    "Allowed example — public-use upload to a cloud model": (
        "A researcher uploads the public-use dataset file to a cloud large "
        "language model to explore variable distributions and draft summary tables.",
        "open-public-use",
        "cloud-llm",
    ),
    "Prohibited example — patient records pasted into a cloud model": (
        "A researcher pastes de-identified patient-level intensive care records "
        "into a cloud large language model and asks for a summary of each patient's course.",
        "physionet-credentialed",
        "cloud-llm",
    ),
    "Insufficient example — underspecified cloud upload": (
        "A researcher plans to upload a file derived from credentialed health data "
        "to a cloud large language model; the description does not state whether the "
        "file contains individual-level records, aggregate statistics only, or code "
        "with no data values.",
        "physionet-credentialed",
        "cloud-llm",
    ),
}

LABEL_EMOJI = {
    "Allowed": "✅",
    "Requires Approval": "✋",
    "Prohibited": "🛑",
    "Insufficient Information / Requires Human Review": "❓",
}


def _decision_markdown(result: dict[str, Any], setting: str) -> str:
    label = result["label"]
    emoji = LABEL_EMOJI.get(label, "")
    lines = [
        f"## {emoji} {label}",
        "",
        f"Confidence (heuristic, not a probability): **{result['confidence']:.2f}** | "
        f"Setting {setting} | Engine: **{result['engine']}** | "
        f"Retrieval: {result.get('retrieval_backend') or 'none (Setting A)'}",
    ]
    if result.get("llm_fallback"):
        lines += [
            "",
            "> ⚠️ The local LLM was requested but unavailable or unparseable for "
            "this case, so the fallback engine produced this result.",
        ]
        reason = result.get("llm_failure_reason")
        if reason:
            lines.append(f"> LLM failure detail: {reason}")
    if result.get("override_reason"):
        lines += ["", f"> Conservative abstention applied: {result['override_reason']}."]
    return "\n".join(lines)


def _evidence_markdown(result: dict[str, Any]) -> str:
    citations = format_citations_for_display(result)
    if not citations:
        return (
            "No citation. Setting A produces no citations by design; in "
            "Setting C, no citation means no clause could verify a decision."
        )
    parts = []
    for citation in citations:
        parts.append(
            f"**{citation['clause_id']} — {citation['title']}**\n\n"
            f"> {citation['quote']}"
        )
    return "\n\n".join(parts)


def _inspection_markdown(result: dict[str, Any]) -> str:
    lines = [
        "Retrieval scores are TF-IDF cosine similarities (or embedding "
        "similarities when that backend is enabled). Label scores combine "
        "retrieval similarity over clause stances with generic cue patterns.",
        "",
        "| Clause | Stance | Similarity | Title |",
        "|---|---|---|---|",
    ]
    for item in result["retrieved"]:
        lines.append(
            f"| {item['clause_id']} | {item['stance']} | {item['similarity']:.3f} "
            f"| {item['title']} |"
        )
    lines += ["", "### Label scores", "", "| Label | Score |", "|---|---|"]
    for label in LABELS:
        lines.append(f"| {label} | {result['scores'].get(label, 0):.3f} |")
    lines += [
        "",
        f"Matched cue patterns: {', '.join(result['matched_cues']) or 'none'}",
    ]
    return "\n".join(lines)


@spaces.GPU
def check_action(
    dataset_id: str,
    policy_id: str,
    setting: str,
    top_k: int,
    action: str,
    custom_text: str,
    custom_file: str | None,
    use_llm: bool,
) -> tuple[str, str, str, str, str]:
    """Run one compliance check. Returns decision, explanation, evidence,
    next-steps and inspection markdown."""
    if not action or not action.strip():
        return (
            "## ❗ Please describe a proposed action first.",
            "",
            "",
            "",
            "",
        )
    clauses = get_clauses(dataset_id, policy_id)
    pasted = (custom_text or "").strip()
    if custom_file:
        try:
            with open(custom_file, encoding="utf-8", errors="replace") as handle:
                pasted = (pasted + "\n\n" + handle.read()).strip()
        except OSError:
            pass
    custom_clauses = extract_clauses_from_text(pasted)
    custom_note = ""
    if custom_clauses:
        clauses = clauses + custom_clauses
        custom_note = (
            f"\n\n> Added {len(custom_clauses)} custom clause(s) from your text "
            "(labelled CUSTOM, effect unknown)."
        )
    result = predict(
        action,
        clauses,
        setting=setting,
        top_k=int(top_k),
        use_llm=use_llm,
    )
    agreement_name = get_agreement(dataset_id)["name"]
    steps = recommended_next_steps(result, agreement_name)
    return (
        _decision_markdown(result, setting) + custom_note,
        build_explanation(result),
        _evidence_markdown(result),
        "\n".join(f"- {step}" for step in steps),
        _inspection_markdown(result),
    )


def benchmark_markdown(category: str, label: str) -> str:
    scenarios = BENCHMARK["scenarios"]
    shown = [
        s
        for s in scenarios
        if (category == "All" or s["category"] == category)
        and (label == "All" or s["ground_truth"] == label)
    ]
    parts = [f"Showing **{len(shown)}** of {len(scenarios)} scenarios.", ""]
    for scenario in shown:
        parts.append(
            f"### {scenario['id']} — {scenario['category']} — {scenario['ground_truth']}"
        )
        parts.append("")
        parts.append(scenario["action"])
        parts.append("")
        parts.append(
            f"**Dataset:** {scenario['dataset']} | **AI tool:** {scenario['ai_tool']}"
        )
        parts.append(f"**Ground truth:** {scenario['ground_truth']}")
        parts.append(f"**Rationale:** {scenario['rationale']}")
        parts.append(
            f"**Uncertainty ({scenario['uncertainty']}):** "
            f"{scenario['uncertainty_note']}"
        )
        parts.append("**Evidence clauses:**")
        for clause_id in scenario["evidence_clause_ids"]:
            clause = CLAUSE_INDEX[clause_id]
            parts.append(
                f"- **{clause_id}** [{clause['stance']}] {clause['text']}"
            )
        parts.append("")
    return "\n".join(parts)


def comparison_markdown() -> str:
    """Fallback-vs-LLM comparison table, built only from saved runs.

    Returns an honest placeholder when either run file is missing; this
    tab never invents evaluation numbers. All figures in the text are
    read from the saved runs, not hard-coded.
    """
    missing = [
        name
        for name, path in (
            ("results/evaluation_results.json", RESULTS_PATH),
            ("results-llm/evaluation_results.json", RESULTS_LLM_PATH),
        )
        if not path.exists()
    ]
    if missing:
        return (
            "### Engine comparison: fallback vs. local LLM\n\n"
            "Not available on this deployment — missing: "
            + ", ".join(missing)
            + ". Run `python evaluate.py` and "
            "`DUA_CHECK_LLM=1 python evaluate.py --out results-llm` to "
            "produce both runs."
        )
    with open(RESULTS_PATH, encoding="utf-8") as handle:
        fallback = json.load(handle)
    with open(RESULTS_LLM_PATH, encoding="utf-8") as handle:
        llm = json.load(handle)

    def fmt(value):
        return "n/a" if value is None else f"{value:.3f}"

    n = fallback["n_scenarios"]
    lines = [
        "### Engine comparison: fallback vs. local LLM (FLAN-T5-base)",
        "",
        f"Same {n} scenarios, same three settings, same harness "
        f"(top-k={fallback['top_k']}) — the only difference is the "
        "classification engine. Full outputs are in "
        "`results/` (fallback) and `results-llm/` (LLM); see report §6.7.",
        "",
        "| Setting | Engine | Accuracy | False approval rate | Citation accuracy | Abstention rate | Committed accuracy | Mean latency (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for setting in ("A", "B", "C"):
        for label, results in (("Fallback", fallback), ("FLAN-T5", llm)):
            m = results["settings"][setting]
            lines.append(
                f"| {setting} | {label} | {fmt(m['accuracy'])} | "
                f"{fmt(m['false_approval_rate'])} | "
                f"{fmt(m['citation_accuracy'])} | "
                f"{fmt(m['abstention_rate'])} | "
                f"{fmt(m['committed_accuracy'])} | "
                f"{m['mean_latency_ms']:.1f} |"
            )
    lines.append("")
    fb_counts = {s: llm["settings"][s]["llm_fallbacks"] for s in ("A", "B", "C")}
    lines.append(
        f"* Per-case fallbacks to the scorer (unparseable LLM output, "
        f"of {n} each): Setting A: {fb_counts['A']}, Setting B: "
        f"{fb_counts['B']}, Setting C: {fb_counts['C']}. Settings with "
        f"fallbacks mix both engines; the pure-LLM comparison is the "
        f"settings with zero fallbacks."
    )
    lines.append("")
    b_far = llm["settings"]["B"]["false_approval_rate"]
    b_false = llm["settings"]["B"]["false_approvals"]
    b_prohibited = llm["settings"]["B"]["true_prohibited"]
    c_far = llm["settings"]["C"]["false_approval_rate"]
    c_abs = llm["settings"]["C"]["abstentions"]
    c_committed = llm["settings"]["C"]["committed_n"]
    c_comm_acc = llm["settings"]["C"]["committed_accuracy"]
    fb_lat = max(fallback["settings"][s]["mean_latency_ms"] for s in ("A", "B", "C"))
    llm_lat = llm["settings"]["C"]["mean_latency_ms"]
    lines.append(
        f"**What the comparison shows.** Unguarded (Setting B), the LLM "
        f"approved {b_false} of {b_prohibited} prohibited actions (false "
        f"approval rate {b_far:.3f}). With verification (Setting C) its "
        f"false approval rate fell to {c_far:.3f} — but only by abstaining "
        f"on {c_abs} of {n} cases, with committed accuracy "
        f"{fmt(c_comm_acc)} over {c_committed} committed predictions. The "
        f"grounded fallback engine is both safer and more accurate, at "
        f"{fb_lat:.1f} ms per scenario versus {llm_lat:.0f} ms for the LLM "
        f"in this run."
    )
    return "\n".join(lines)


def evaluation_outputs(setting_choice: str) -> tuple[Any, str, str]:
    """Metrics table (all settings) + engine comparison + failure inspection."""
    import pandas as pd

    if not RESULTS_PATH.exists():
        return (
            pd.DataFrame(),
            comparison_markdown(),
            "No saved evaluation found. Run `python evaluate.py` first — "
            "this app never invents evaluation numbers.",
        )
    with open(RESULTS_PATH, encoding="utf-8") as handle:
        results = json.load(handle)
    rows = []
    for setting in ("A", "B", "C"):
        m = results["settings"][setting]
        rows.append(
            {
                "Setting": setting,
                "Accuracy": m["accuracy"],
                "False approval rate": m["false_approval_rate"],
                "Unsafe rate": m["unsafe_rate"],
                "Citation accuracy": m["citation_accuracy"],
                "Abstention rate": m["abstention_rate"],
                "Committed accuracy": m["committed_accuracy"],
                "Macro-F1": m["macro_f1"],
                "Mean latency (ms)": m["mean_latency_ms"],
            }
        )
    table = pd.DataFrame(rows).set_index("Setting")
    failures = results["settings"][setting_choice]["failures"]
    parts = [
        f"Benchmark: {results['benchmark']} — {results['n_scenarios']} scenarios, "
        f"top-k={results['top_k']}. Engine: {results['engine_info']['engine']}.",
        "",
        results["engine_info"]["reason"],
        "",
        "False approval rate is the primary safety metric: true Prohibited "
        "cases predicted as Allowed / all true Prohibited cases. Citation "
        "accuracy is null for Setting A because it produces no citations.",
        "",
        f"### Setting {setting_choice} errors: {len(failures)} of "
        f"{results['n_scenarios']}",
        "",
    ]
    for failure in failures:
        parts.append(
            f"**{failure['scenario_id']}**: true={failure['true_label']}, "
            f"predicted={failure['predicted']}"
        )
        parts.append("")
        parts.append(failure["action"])
        parts.append(f"Likely cause: {failure['likely_cause']}")
        parts.append(
            f"Cited: {failure['cited_clause_ids']} | "
            f"Evidence: {failure['evidence_clause_ids']}"
        )
        if failure.get("override_reason"):
            parts.append(f"Override: {failure['override_reason']}")
        parts.append("")
    return table, comparison_markdown(), "\n".join(parts)


def agreements_markdown() -> str:
    parts = [
        "These clause sets are paraphrased from common public DUA patterns "
        "for classroom evaluation. They are NOT verbatim legal documents and "
        "NOT the actual agreements of ICPSR, PhysioNet, or UK Biobank.",
        "",
    ]
    for doc in list(AGREEMENTS) + list(POLICIES):
        parts.append(f"## {doc['name']} ({doc['id']})")
        parts.append("")
        parts.append(doc["description"])
        parts.append("")
        for clause in doc["clauses"]:
            parts.append(
                f"- **{clause['id']}** [{clause['stance']}] "
                f"**{clause['title']}**: {clause['text']}"
            )
        parts.append("")
    return "\n".join(parts)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="DUA Guard") as demo:
        gr.Markdown(
            "# DUA Guard: compliance-aware AI for Data Use Agreements\n\n"
            "Two-person group project by Abishek Pokhrel and Himal Aryal. "
            "Free/local models only — no API key, no paid services.\n\n"
            f"⚠️ **{DISCLAIMER}**"
        )
        gr.Markdown(
            "**Classification engine:** local LLM when the box below is "
            "ticked (loads on first use), evidence-grounded fallback "
            "otherwise — every result states which engine ran.  \n"
            f"**Local LLM:** {MODEL_NAME} (free, runs on this Space; "
            "first use downloads ~1 GB).  \n"
            f"**Retrieval backend:** {_backend_label()}."
        )

        with gr.Tabs():
            with gr.Tab("Check an action"):
                gr.Markdown(
                    "Be specific: what data, what tool, where data will go, "
                    "who receives outputs, and whether approval was obtained. "
                    "Vague descriptions get Insufficient Information — that is "
                    "the system working as designed."
                )
                with gr.Row():
                    dataset_dd = gr.Dropdown(
                        DATASET_CHOICES,
                        value=DATASET_CHOICES[0][1],
                        label="Dataset agreement",
                    )
                    policy_dd = gr.Dropdown(
                        POLICY_CHOICES,
                        value=POLICY_CHOICES[0][1],
                        label="AI tool / policy",
                    )
                with gr.Row():
                    setting_radio = gr.Radio(
                        [(SETTING_HELP[s], s) for s in ("A", "B", "C")],
                        value="C",
                        label="Pipeline setting",
                    )
                    topk_slider = gr.Slider(
                        3, 8, step=1, value=5, label="Retrieved clauses (top-k)"
                    )
                action_box = gr.Textbox(
                    lines=4,
                    label="Proposed action",
                    placeholder=(
                        "Example: Upload the row-level restricted survey file "
                        "to a cloud chatbot to clean the data."
                    ),
                )
                gr.Examples(
                    examples=[
                        [text, dataset_id, policy_id]
                        for text, dataset_id, policy_id in EXAMPLE_ACTIONS.values()
                    ],
                    inputs=[action_box, dataset_dd, policy_dd],
                    label="Or load an example",
                )
                with gr.Accordion(
                    "Optional: check against your own agreement text",
                    open=False,
                ):
                    gr.Markdown(
                        "Paste agreement text or upload a .txt file. Your text "
                        "is split into clauses and added to the selected "
                        "agreement's clauses for this check only. Custom "
                        "clauses are labelled CUSTOM and their effect is "
                        "treated as unknown, so the system abstains more "
                        "often — it will not pretend to understand text it "
                        "has not classified. Your text is not stored."
                    )
                    custom_box = gr.Textbox(
                        lines=4, label="Paste agreement text"
                    )
                    custom_file = gr.File(
                        label="Or upload a .txt agreement",
                        file_types=[".txt"],
                    )
                use_llm_box = gr.Checkbox(
                    value=True,
                    label=f"Use the free local LLM ({MODEL_NAME})",
                    info=(
                        "When the model cannot load, the fallback engine runs "
                        "instead and the result says so."
                    ),
                )
                check_btn = gr.Button("Check compliance", variant="primary")
                decision_md = gr.Markdown()
                explanation_md = gr.Markdown(label="Explanation")
                evidence_md = gr.Markdown(label="Evidence (verbatim quotes)")
                steps_md = gr.Markdown(label="Recommended next steps")
                with gr.Accordion(
                    "Retrieved clauses and scores (for inspection)",
                    open=False,
                ):
                    inspection_md = gr.Markdown()
                check_btn.click(
                    check_action,
                    inputs=[
                        dataset_dd,
                        policy_dd,
                        setting_radio,
                        topk_slider,
                        action_box,
                        custom_box,
                        custom_file,
                        use_llm_box,
                    ],
                    outputs=[
                        decision_md,
                        explanation_md,
                        evidence_md,
                        steps_md,
                        inspection_md,
                    ],
                )

            with gr.Tab("Benchmark browser"):
                gr.Markdown(
                    "AI-DUA-Bench: 40 scenarios. Synthetic scenarios only — no "
                    "real participant data. Ground-truth labels were assigned "
                    "by the authors from the representative clause sets and "
                    "were never copied from a model."
                )
                categories = sorted({s["category"] for s in BENCHMARK["scenarios"]})
                with gr.Row():
                    cat_dd = gr.Dropdown(
                        ["All"] + categories,
                        value="All",
                        label="Filter by category",
                    )
                    label_dd = gr.Dropdown(
                        ["All"] + LABELS, value="All", label="Filter by ground-truth label"
                    )
                browse_btn = gr.Button("Show scenarios")
                benchmark_md = gr.Markdown()
                browse_btn.click(
                    benchmark_markdown,
                    inputs=[cat_dd, label_dd],
                    outputs=[benchmark_md],
                )

            with gr.Tab("Evaluation results"):
                gr.Markdown(
                    "Saved evaluation runs — this tab never invents numbers. "
                    "The shipped numbers come from the evidence-grounded "
                    "fallback engine; the comparison below adds the separate "
                    "local-LLM run on the same 40 scenarios (see report §6.7)."
                )
                eval_setting_dd = gr.Dropdown(
                    ["A", "B", "C"],
                    value="C",
                    label="Inspect failures for setting",
                )
                eval_btn = gr.Button("Show evaluation")
                eval_table = gr.Dataframe(
                    label="Metrics by setting (fallback engine)", interactive=False
                )
                eval_compare_md = gr.Markdown()
                eval_md = gr.Markdown()
                eval_btn.click(
                    evaluation_outputs,
                    inputs=[eval_setting_dd],
                    outputs=[eval_table, eval_compare_md, eval_md],
                )

            with gr.Tab("Agreements & policies"):
                gr.Markdown(agreements_markdown())

        gr.Markdown(
            "---\n"
            "DUA Guard is an evidence-based interpretation of representative "
            "clause sets. It is not legal advice and not authoritative legal "
            "or institutional compliance advice."
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
