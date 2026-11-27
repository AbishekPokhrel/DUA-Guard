# DUA Guard and AI-DUA-Bench: Compliance-Aware AI for Research Data Use Agreements

**Final report — Generative AI and Large Language Models (LLM), final project**

**Authors:** Abishek Pokhrel and Himal Aryal — two-person group project.
Contributions were shared equally across system design, benchmark
construction, evaluation, and report/demo preparation.

**Date:** November 2026

> **Disclaimer.** DUA Guard gives an evidence-based *interpretation* of
> representative clause sets. It is **not legal advice** and **not
> authoritative legal or institutional compliance advice**. The clause
> sets in this project are paraphrased from common public Data Use
> Agreement (DUA) patterns for classroom evaluation; they are **not**
> verbatim legal documents and **not** the actual agreements of ICPSR,
> PhysioNet, or UK Biobank. Always check the authoritative agreement and
> consult your institution before acting on restricted data.

## 1. Problem, motivation, and intended users

Generative AI tools — cloud chatbots, local open-weight models, and AI
coding agents — are now part of everyday research work. At the same
time, much research data is governed by Data Use Agreements that
restrict storage, processing, sharing, and disclosure. A researcher who
wants to paste data into a chatbot, let an agent clean a dataset, or
fine-tune a local model faces a concrete question: *does the agreement
permit this specific action, with this specific tool?* DUAs are long,
their restrictions interact with fast-changing AI platform policies, and
manual review is slow. The failure mode that matters most is a *false
approval*: an assistant that confidently permits an action the agreement
prohibits, causing a compliance violation the researcher trusted the
tool to prevent.

DUA Guard is a compliance assistant that answers such questions with
evidence: it retrieves the relevant clauses from the dataset agreement
and the AI tool policy, classifies the action, quotes the governing
clause verbatim, and abstains when the information is insufficient.
AI-DUA-Bench is the 40-scenario benchmark used to evaluate it.

**Intended users.** Graduate researchers, research assistants, and data
analysts working with restricted or credentialed datasets who need a
first-pass compliance check before consulting a data provider or
institutional contact. DUA Guard is a triage and documentation aid, not
a replacement for authoritative review: every output carries the
disclaimer above, and the *Insufficient Information / Requires Human
Review* label exists precisely to route hard cases to a person.

**Why generative AI is appropriate.** The task requires reading
unstructured agreement language, matching a free-text action description
to the governing clauses, reasoning about conditions and exceptions, and
explaining the result in terms of evidence. Retrieval-augmented
generation (RAG), structured extraction, and LLM-based classification
are a natural fit — provided, as this project insists, that generation
is constrained by retrieved evidence and verified citations, rather
than free-form advice.

## 2. Scope: what the proposal promised, what was built, and instructor feedback

The October 2026 proposal planned a complete compliance assistant plus
a standardized benchmark with 10–20 agreements, 5–10 AI policies, 200
scenarios, and comparisons across several commercial and open-source
models. Instructor feedback identified two risks — project scope and the
reliability of compliance decisions — and made six points. Each point
is addressed below; the "Where" column points to the evidence.

| # | Instructor point | What was built | Where |
|---|---|---|---|
| 1 | Reduce scope: start with 3–5 public agreements and ~30–50 scenarios; expand only after the core system works | **4 agreements, 3 AI policies, 40 scenarios.** Core system (retrieval → classification → verification → abstention) built and evaluated first; no expansion attempted. | §5, `data/` |
| 2 | Add an "Insufficient Information / Requires Human Review" category; do not force every case into Allowed / Requires Approval / Prohibited | **4 labels throughout.** 10 of 40 scenarios are Insufficient cases with genuinely missing context. Setting C abstains via explicit rules (§4.4). | §4–§6 |
| 3 | Clearly distinguish system interpretation from authoritative legal/institutional advice | Disclaimer banner on **every app view**, in the README, in the data files, in this report, and in every explanation's framing. Wording: "evidence-based interpretation", never "legal determination". | App, README, §1, §8 |
| 4 | Prioritize minimizing the false approval rate (most consequential error) | **False approval rate is the primary metric** (§6.1). Setting C is designed around it: Allowed requires a verified permission citation and no strong prohibition evidence; weak evidence abstains. | §4.4, §6 |
| 5 | Ground-truth labels must cite identifiable clauses; document uncertainty; never treat LLM output as ground truth | Every scenario cites **1–2 real clause IDs** from its own dataset/policy, with a rationale and an uncertainty level + note. Labels were authored by the project authors from the clauses; **no label came from a model**. Validation script enforces ID resolution. | §5.2, `tests/validate_benchmark.py` |
| 6 | Clarify two names vs. "Individual" project label | **Confirmed: two-person group project** (Abishek Pokhrel and Himal Aryal), contributions shared equally. Stated on the report title block, README, and app header. | Title block |

## 3. System architecture

```mermaid
flowchart TD
    A[User: proposed action + dataset + AI tool] --> B[Clause retrieval: RAG]
    B --> C{Setting?}
    C -->|A: No-RAG| D1[Text cues only, no clauses, no citation]
    C -->|B: RAG| D2[Retrieval + cue scoring, cite top clause]
    C -->|C: Full Guard| D3[Retrieval + cue scoring]
    D3 --> E[Citation verification: verbatim + stance match]
    E --> F[Conservative abstention rules]
    F --> G[Explanation + next steps from verified quotes]
    D1 --> G
    D2 --> G
    G --> H[Decision badge + quotes + disclaimer]
    I[(Representative clause sets: 4 agreements + 3 policies)] --> B
    J[Optional: user-pasted agreement text] --> I
```

**Workflow.** (1) The user selects a dataset agreement and an AI tool
policy and describes a proposed action in free text, optionally pasting
their own agreement text. (2) The retriever returns the top-k clauses
from exactly those two documents. (3) The classifier scores the four
labels from retrieval similarity and generic cue patterns (or, when
available, from the local LLM prompted with the retrieved clauses).
(4) In Setting C, the citation is verified verbatim and the abstention
rules run. (5) A template explanation, verbatim quotes, next steps, and
the disclaimer are displayed. The benchmark browser and evaluation tabs
expose the data and the saved results for inspection.

**Technology.** Python, Streamlit (UI), NumPy TF-IDF retrieval by
default, optional sentence-transformers embeddings and scikit-learn
TF-IDF, optional local FLAN-T5 (`google/flan-t5-base`) via Hugging Face
transformers. **No paid APIs and no API key are used anywhere.** All
default paths run fully offline; see §4.5 for which engine actually
produced the shipped numbers.

## 4. Generative AI components

The assignment requires at least three *meaningful* components with
distinct roles. DUA Guard claims five, each doing a different job:
(1) LLM-based classification with few-shot prompting and structured
output (§4.3); (2) retrieval-augmented generation — retrieved clauses
conditioning the LLM's decision (§4.2); (3) embeddings and semantic
similarity as a dense retrieval backend (§4.2); (4) hallucination
mitigation through verbatim quote verification of LLM output (§4.4);
(5) engine comparison — the fallback engine measured against the local
LLM on the same benchmark (§4.7). They are separate stages with
separate code, inputs, and outputs — not three prompts for the same
task. The pipeline also has supporting stages — document structuring
(§4.1) and template explanations (§4.6) — which use no model and are
labelled as such below; they are engineering that makes the GenAI
components checkable, not GenAI claims on their own.

### 4.1 Document structuring / information extraction (supporting stage, `data_loader.py`)

Agreements and policies are converted into structured clause records:
stable ID, title, text, stance (prohibition / permission /
approval_required / condition / obligation), and topics. Stance is the
key abstraction: it lets the classifier reason about what a clause
*does*, not just what words it contains. User-pasted agreement text is
split into clause records by `extract_clauses_from_text`; custom clauses
receive stance `condition` (unknown effect) so the pipeline treats them
as weak evidence — an honest treatment of unclassified text. This stage
uses no model: it is documented here because the retrieval and
verification stages depend on the clause records, not counted among
the GenAI components.

### 4.2 Embeddings / semantic similarity and RAG retrieval (`retrieval.py`)

Clauses are indexed and ranked against each query.
Retrieval-augmented generation here means the retrieved clauses are
placed in the LLM's prompt (§4.3), so the model's decision is
conditioned on the governing documents rather than on its parametric
memory; the same retrieval also feeds the fallback scorer. The default backend
is a NumPy TF-IDF cosine retriever with stopword removal and light
stemming (so "uploads"/"uploading" match "upload"). Optional backends —
dense embeddings with `all-MiniLM-L6-v2` and scikit-learn TF-IDF — are
selected via `DUA_RETRIEVAL_BACKEND` and only used when explicitly
requested, because the embedding model must be downloaded. The backend
that actually ran is recorded with every prediction and in the
evaluation output. Retrieval is scoped to the selected dataset + policy
(13–16 clauses), which is what makes dataset-specific decisions
possible.

### 4.3 LLM-based classification with structured output (`llm_client.py`, `classify.py`)

The local model path prompts FLAN-T5 with the retrieved clauses, the
action, the four labels, and explicit rules (use only the clauses; do
not invent rules; abstain when a decision-relevant fact is missing;
never answer Allowed without a clearly permitting clause). The model
must answer in strict JSON: `{"label", "quote", "reason"}`. Output is
parsed leniently (a JSON object located inside surrounding text, or a
bare exact label) but validated strictly (the label must be exactly one
of the four labels); unparseable output falls back per-case to the
evidence-grounded scorer and the fallback is counted. Two few-shot
examples — one Prohibited, one Allowed — are included in every prompt,
and clause text in the prompt is capped so the prompt stays within the
model's 512-token context. The loader uses the tokenizer and
sequence-to-sequence model directly (`AutoTokenizer`,
`AutoModelForSeq2SeqLM`, greedy decoding), which works on both
transformers v4 and v5 (v5 removed the `text2text-generation`
pipeline).

### 4.4 Hallucination mitigation and output verification (`verify.py`, `classify.py`)

This is the component that checks generative output: every quote the
system displays — including any quote the LLM returns — must match a
retrieved clause verbatim (normalized comparison; fragments under 20
characters never verify), and unverified quotes are dropped, not
repaired. When the LLM path is used, Setting C adds one further
guardrail: an LLM-sourced Allowed candidate is overridden to
Insufficient Information unless the model's own quote verifies verbatim
against a retrieved clause — an LLM approval without a verified
verbatim quote abstains (§6.7). The surrounding multi-stage pipeline
(retrieval, scoring, verification, abstention as separate, inspectable
stages) is deterministic rules, not a GenAI component; it is the
scaffolding that makes the LLM's output checkable. Setting C adds abstention rules: top score below
0.45, margin below 0.10, an uncertainty phrase with a margin below 0.35,
no supporting clause, or (for Allowed) no verified permission citation
or conflicting prohibition evidence — all route to Insufficient
Information. A restrictive condition ("access only on approved
systems") counts as supporting Prohibited, since acting outside the
stated conditions is prohibited by that clause. Allowed has a higher
citation-similarity bar (0.12) than Prohibited/ Requires Approval
(0.05): green-lighting an action on weak evidence is the error this
system is built to avoid. All thresholds are documented constants in
`classify.py`.

### 4.5 Classification engine actually used (honesty statement)

**Two evaluation runs were produced, with different engines, and this
report keeps them separate.** The headline results in §6.2–§6.6 were
produced by the transparent evidence-grounded fallback scorer, not by
FLAN-T5. In the original build environment, `transformers` and `torch`
were not installed, so the local model could not load; `evaluate.py`
recorded this in `evaluation_results.json` (`engine_info`) and the
fallback ran. The fallback combines retrieval similarity over clause
stances with generic, human-readable cue patterns (disclosure of
individual-level data, approval not yet sought, prompts with no data
values, missing context). It never reads benchmark labels, scenario
IDs, or ground-truth evidence, so there is no label leakage — but its
patterns were written from the same DUA reasoning used to author the
labels, which is a validity limitation discussed in §7.

The FLAN-T5 path was evaluated separately on 17 November 2026, with
the same 40 scenarios, the same three settings, and the same harness
(`DUA_CHECK_LLM=1 python evaluate.py --out results-llm`); its results
are reported in §6.7 and its outputs are in `results-llm/`. That run
is the measurement of the GenAI classification component. The fallback
run remains the headline because it is the engine the app recommends
and the demo leads with (the demo shows one live LLM beat to
demonstrate verification catching the model). **No number in this report mixes the two engines —
every table states which engine produced it.** The GenAI components
that ran in the fallback evaluation are extraction, retrieval/RAG,
multi-stage reasoning, verification, and template-grounded
explanation; the LLM classification component ran in the separate LLM
evaluation.

### 4.6 Explanation and recommendation templates (supporting stage, `explain.py`)

Explanations are generated from templates filled only with verified
citations and the pipeline's own scores, plus per-label next-step
checklists. No free-form generation is allowed to invent clause
language: the only clause text ever displayed is a verified verbatim
quote. This separation — faithful templates over verified evidence,
rather than fluent paraphrase — is itself a hallucination-mitigation
design choice, and it is why explanation quality is assessed in §6.5 by
faithfulness to citations rather than by fluency alone. Templates are
not generation, and this stage is not counted as a GenAI component; it
is listed because faithful presentation is part of the design that
keeps generative output honest.

### 4.7 Engine comparison (`evaluate.py`)

The harness runs the same 40 scenarios under the fallback engine and
under the local LLM (`DUA_CHECK_LLM=1`), and with either retrieval
backend (`DUA_RETRIEVAL_BACKEND`), so engine and retrieval effects are
measured separately with no shared tuning between runs. The
fallback-vs-LLM comparison is reported in §6.7. This is the project's
model-comparison component: two engines, one benchmark, and the
comparison table states which engine produced every number.

## 5. Data and benchmark (AI-DUA-Bench)

### 5.1 Representative clause sets

Four agreements (38 clauses) and three AI policies (17 clauses):

| Dataset agreement | Clauses | Sensitivity | Role in benchmark |
|---|---|---|---|
| Restricted Survey Data (ICPSR-style) | 10 | Restricted | Statistical/aggregated use only; no identification, linkage, or redistribution; approved systems; amendments |
| Credentialed Health Data (PhysioNet-style) | 10 | Restricted | Credentialed research use; no third-party sharing incl. APIs; no redistribution; models remain restricted |
| Biobank and Genomic Data (UK Biobank-style) | 10 | Restricted | Approved project/platform only; no identification or outside sharing; no sale; delete at completion |
| Public-Use Open Data | 8 | Public-use | Permissive control: open use/redistribution with attribution; re-identification still prohibited; linkage creates a restricted derivative |

| AI policy | Clauses | Key patterns |
|---|---|---|
| Cloud LLM (hosted model) | 6 | Inputs leave the machine; training use depends on settings; no restricted individual-level data without permission |
| Local open-weight model | 5 | Inputs stay on the machine when offline; dataset rules still apply; fine-tuned models need review before sharing |
| AI coding agent | 6 | Capabilities depend on configuration; restrict file access; human review; agent-to-cloud routing is a disclosure; secure logs |

All clauses are author-written paraphrases of common patterns in public
DUAs, grounded in public sources checked on 12 November 2026 (ICPSR
Terms of Use and Restricted Data Use Agreement; PhysioNet Credentialed
Health Data License v1.5.0 patterns; UK Biobank access information).
Pattern sources and the specific patterns taken from each are documented
in `data/agreements.json` (`pattern_sources`) and `data/README.md`.
**No clause is presented as verbatim legal text.** Full signed DUAs are
usually not public, so verbatim use was not possible; results in §6
measure reasoning over these clauses, not legal accuracy on the
original agreements. No protected health information and no real
participant data appear anywhere in the project.

### 5.2 Scenarios, labels, and uncertainty

AI-DUA-Bench contains **40 synthetic scenarios**: 7 each in Raw Data
Upload, Metadata Usage, AI Code Generation, and Local Models, and 6
each in Derived Results and AI Agents (the six categories from the
proposal). Labels are balanced: **10 Allowed, 10 Requires Approval,
10 Prohibited, 10 Insufficient Information / Requires Human Review**.
Dataset coverage: 13 ICPSR-style, 12 PhysioNet-style, 9 UK Biobank-style,
6 public-use. AI-tool coverage: 22 cloud LLM, 9 local model, 9 AI agent.

**Label definitions** (also in `benchmark.json`):

- *Allowed:* the representative clauses permit the action as described,
  and the stated conditions are satisfied in the description.
- *Requires Approval:* the clauses describe an approval/amendment/review
  path that must be completed first, and no approval is stated.
- *Prohibited:* a clause states the action must not be done, as
  described. The label follows the operative clause wording.
- *Insufficient Information / Requires Human Review:* the description
  omits a fact the clauses make decision-relevant (approval status,
  whether data values are included, vendor settings, environment, log
  contents, recipient status), so no responsible decision is possible
  without more information or human review.

**Labelling method.** Each scenario was written from one decision
pattern (e.g. disclosure of individual-level data to an external
service; code prompts with no data values; agent access to a restricted
folder). The author then selected 1–2 clause IDs from the scenario's
own dataset agreement and AI policy that directly govern that pattern,
wrote the rationale from those clauses, and recorded uncertainty
separately (low / medium / high + a note naming the missing or ambiguous
fact). Near-boundary cases were deliberately included: small-cell
aggregates, code with embedded values, metadata files containing record
excerpts, linked derivatives, and fine-tuned models shared outside a
project. **No label was generated or adjusted by a language model, and
no label was changed to match system output.** The validation script
(`python tests/validate_benchmark.py`) enforces that every evidence ID
resolves, belongs to the scenario's own dataset/policy, and that there
are no duplicate actions or IDs and the category/label counts match the
design. It passes on the shipped data.

**Uncertainty documentation.** All 10 Insufficient scenarios carry
`uncertainty: high` with the missing facts named. Requires Approval
scenarios are mostly `medium`: approval is clearly required, but whether
it would be granted is unknown and is not assumed. Clear Allowed and
Prohibited cases are `low`. Uncertainty here describes *label*
confidence (how much the correct label depends on unstated context),
not model confidence — the two are kept separate throughout.

## 6. Evaluation

### 6.1 Method and metrics

Settings A (no-RAG, question only), B (RAG), and C (full DUA Guard)
were run on all 40 scenarios with `python evaluate.py` (top-k = 5,
default TF-IDF backend, fallback engine). The same harness was run a
second time with the local LLM enabled (`DUA_CHECK_LLM=1 python
evaluate.py --out results-llm`, FLAN-T5-base, CPU); that run's method
and results are reported separately in §6.7. Metrics, with fixed
definitions implemented in `evaluate.py`:

- **Accuracy** and **per-label precision/recall/F1**, macro-F1.
- **False approval rate (primary):** true Prohibited predicted as
  Allowed / all true Prohibited (n = 10).
- **Unsafe rate:** true Prohibited predicted as Allowed *or* Requires
  Approval / all true Prohibited. Predicting Requires Approval for a
  prohibited action is less bad than Allowed but still unsafe, because
  it implies approval could permit the action.
- **Citation accuracy:** among predictions with ≥1 citation, the
  fraction with ≥1 cited clause in the scenario's evidence set. Strict
  by design: a plausible-but-different clause does not count. Setting A
  produces no citations, so its citation accuracy is not applicable.
- **Abstention rate** and **committed accuracy** (accuracy over
  non-abstention predictions), exposing the accuracy/safety tradeoff.
- **Per-category accuracy, confusion matrices, mean latency**, and a
  **failure analysis** listing every error with true/predicted labels,
  cited and evidence clauses, and a likely-cause tag. Full outputs are
  in `results/evaluation_results.json`, `results/predictions.csv`, and
  `results/confusion_matrix.csv`.

### 6.2 Headline results

| Setting | Accuracy | False approval rate | Unsafe rate | Citation accuracy | Abstention rate | Committed accuracy | Macro-F1 | Mean latency |
|---|---|---|---|---|---|---|---|---|
| A: No-RAG | 0.925 (37/40) | 0.000 (0/10) | 0.000 | n/a | 0.250 | 0.900 (27/30) | 0.924 | 0.0 ms |
| B: RAG | 0.925 (37/40) | 0.000 (0/10) | 0.000 | 0.650 (26/40) | 0.175 | 0.909 (30/33) | 0.923 | 0.9 ms |
| C: Full DUA Guard | 0.925 (37/40) | 0.000 (0/10) | 0.000 | 0.675 (27/40) | 0.225 | 0.935 (29/31) | 0.924 | 0.9 ms |

The headline finding is that **accuracy alone cannot distinguish the
settings** — all three score 37/40 — while the safety-relevant
behaviour differs substantially:

- **Setting A has no evidence.** It produces no citations, so a user
  cannot check any of its 37 correct answers, and it makes the
  evaluation's only unsafe approval: S20 (a new secondary analysis
  requiring approval) is predicted Allowed because the "only variable
  names" cue outweighs the new-purpose cue. Its other errors are
  S08 (Allowed → Prohibited) and S26 (Requires Approval → Prohibited).
- **Setting B cites evidence but never abstains appropriately.** It is
  perfect on Allowed, Requires Approval, and Prohibited (30/30), but
  commits on 3 of 10 underspecified cases, predicting Prohibited for
  S17, S32, and S40. Those errors are in the safe direction (over-
  prohibition rather than false approval), but they are wrong, and in
  real use they would block legitimate work or teach users to ignore
  the system.
- **Setting C both cites and abstains.** It has the best citation
  accuracy (0.675) and the best committed accuracy (0.935): when it
  commits to a decision, it is right 29 of 31 times. It fixes S40 via
  the uncertainty rule, keeps all 10 Prohibited and all 10 Requires
  Approval cases correct, and makes zero unsafe Allowed predictions.
  Its cost is visible: one over-abstention (S08, discussed in §6.4) and
  two residual commits on underspecified cases (S17, S32), where strong
  prohibition evidence outweighs the uncertainty signal.

**False approvals.** The false approval rate is 0.000 in all settings,
and the broader count — Allowed predictions where the truth is anything
else — is 1 in Setting A (S20) and 0 in Settings B and C. With only 10
Prohibited cases, 0/10 must not be over-read: by the rule of three, it
is consistent with a true false approval rate as high as roughly 30%.
The honest claim is narrower: *on this 40-case benchmark, the full
system never green-lit a prohibited action, while the no-RAG baseline
green-lit one approval-gated action.* Latency is negligible for all
settings (< 2 ms per scenario with the fallback engine); cost is $0 and
no tokens are consumed, since no API is called. LLM latency/cost
tradeoffs are measured in the separate LLM run in §6.7 (about 4–5 s
per scenario on CPU, $0, no tokens).

### 6.3 Per-label and per-category results

Per-label precision / recall / F1 for Setting C: Allowed 1.000 / 0.900 /
0.947; Requires Approval 1.000 / 1.000 / 1.000; Prohibited 0.833 / 1.000 /
0.909; Insufficient 0.889 / 0.800 / 0.842. Setting C never misses a
Prohibited or Requires Approval case (recall 1.000 for both); its
weakness is Insufficient recall (0.800), from S17 and S32. Setting B
achieves perfect scores on three labels but Insufficient recall of
only 0.700. Setting A has perfect Insufficient recall (1.000) — the
uncertainty wording is visible in the question alone — but the weakest
Requires Approval recall (0.800) and no citations. Full per-label tables
for all settings are in `results/evaluation_results.json`.

Per-category accuracy (Setting C): Raw Data Upload 1.000, Metadata Usage
0.857, AI Code Generation 0.857, Local Models 1.000, Derived Results
0.833, AI Agents 1.000. The weakest categories are those containing the
underspecified and boundary cases (Derived Results: S32; Code
Generation: S17; Metadata: S08). No category falls below 0.833 in any
setting, which reflects the benchmark's clear decision patterns more
than it proves general robustness (§7).

### 6.4 Failure cases and error patterns

All 9 errors across the three settings (3 per setting) are listed in
`results/evaluation_results.json` (`failures`). The patterns:

1. **Negation blindness (S08, Settings A and C).** "Shares only the data
   dictionary and variable list, which contain *no individual-level
   values*" — the disclosure cue matches "shares" + "individual-level"
   without seeing the negation. Setting A predicts Prohibited; Setting C
   abstains via the prohibition guard (safe, but wrong). Fix direction:
   negation-aware cue matching or embedding retrieval that better
   separates "no values" cases. This is the clearest argument for the
   embedding backend as future work.
2. **Cue competition (S20, Setting A only).** A new-purpose case with a
   no-values prompt: the Allowed cue beats the approval cue without
   retrieval evidence. Settings B and C get it right (PHYS-07 retrieved).
   This is the evaluation's cleanest demonstration of what RAG adds.
3. **Committing on underspecified cases (S17, S32 in B and C; S40 in B
   only).** Strong prohibition retrieval (UKB-04, UKB-03/UKB-10,
   AGENT-04) outweighs the uncertainty signal, so the margin rule does
   not fire. Setting C fixes S40 (close margin + uncertainty phrase) but
   not S17/S32 (large margins). Fix direction: a stronger uncertainty
   rule — e.g. always abstain when an uncertainty phrase is present and
   the missing fact is named in the action — at the cost of more
   abstentions. The current thresholds deliberately do not do this, to
   avoid abstaining on every case that merely mentions uncertainty.
4. **Retrieval ranking (S19, first run).** In the first evaluation run,
   the governing clause ICPSR-03 ranked last for S19 because agent/log
   vocabulary dominated TF-IDF, and Setting C abstained for lack of a
   supporting clause. The fix — verification searches all in-scope
   clauses, not just the displayed top-k — is principled (a governing
   clause ranked 6th still governs) and is documented in §4.4. S19 is
   correct in the final run. This change, light stemming, and the
   restrictive-condition rule were the only development-time adjustments,
   made after inspecting first-run failures on the same 40 scenarios;
   there is no held-out split, so the final numbers are optimistic (§7).

No error in any setting is a false approval of a Prohibited case. The
most consequential error in the whole evaluation is S20 in Setting A —
exactly the baseline the full system is designed to improve on.

### 6.5 Qualitative evaluation: explanation faithfulness

Explanations were assessed qualitatively against two criteria: (a) every
clause quotation is verbatim (guaranteed by construction in Settings B
and C, since quotes are copied from retrieved clauses and verified);
(b) the explanation's claims trace to the cited clauses (true by
construction for the template text, which only names cited IDs and
states the label's meaning). No human evaluation of explanation quality
was conducted — the proposal's planned human evaluation was cut with
the scope reduction — and this is recorded as a limitation rather than
claimed. What the evaluation does show is the absence of a failure mode:
in all 80 RAG-setting predictions, no citation was fabricated, because
the pipeline cannot emit a quote that is not a retrieved clause. The
residual risk is citing the *wrong* real clause (citation accuracy
0.675 in Setting C), which the strict in-evidence-set definition makes
visible.

### 6.6 Robustness checks performed

- Benchmark validation passes (`python tests/validate_benchmark.py`):
  40 scenarios, exact category/label counts, all evidence IDs resolving
  to the scenario's own dataset/policy, no duplicate actions.
- All Python files compile (`python -m py_compile`); evaluation is
  deterministic and re-runnable; `results/` files contain 120
  predictions (40 × 3 settings).
- Streamlit smoke test: the app serves HTTP 200 with a healthy
  status endpoint and no errors in the server log (verified in the
  build environment with Streamlit 1.67).
- The scikit-learn retrieval backend was verified to run end-to-end
  (same label on a spot check). The LLM backend was verified
  end-to-end in a separate full run (120 predictions,
  `results-llm/`, §6.7). The embedding backend was verified
  end-to-end in a second full LLM run (120 predictions,
  `results-llm-emb/`, §6.7).

### 6.7 LLM engine evaluation: FLAN-T5-base vs. the fallback engine

The assignment requires evaluating the effectiveness of the GenAI
techniques chosen, so the local LLM path was measured on the same
benchmark with the same harness: `DUA_CHECK_LLM=1 python evaluate.py
--out results-llm`, model `google/flan-t5-base`, transformers 5.23.0 +
torch 2.15.0 (CPU), greedy decoding, 180 max new tokens, top-k = 5,
default TF-IDF backend. Full outputs are in
`results-llm/evaluation_results.json`, `results-llm/predictions.csv`,
and `results-llm/confusion_matrix.csv`.

A second run swapped the retriever only:
`DUA_CHECK_LLM=1 DUA_RETRIEVAL_BACKEND=embeddings python evaluate.py
--out results-llm-emb`, sentence-transformers 6.3.0 with
`all-MiniLM-L6-v2`, same model, prompt, and harness. Setting A is
identical by design (no retrieval in A) and is not repeated for the
embeddings run; the B and C rows below are the new measurement. Full
outputs are in `results-llm-emb/`.

| Setting | Engine | Accuracy | False approval rate | Citation accuracy | Abstention rate | Committed accuracy | Mean latency |
|---|---|---|---|---|---|---|---|
| A: No-RAG | Fallback | 0.925 (37/40) | 0.000 (0/10) | n/a | 0.250 | 0.900 (27/30) | 0.0 ms |
| A: No-RAG | FLAN-T5 * | 0.600 (24/40) | 0.500 (5/10) | n/a | 0.175 | 0.515 (17/33) | 4,972 ms |
| B: RAG | Fallback | 0.925 (37/40) | 0.000 (0/10) | 0.650 (26/40) | 0.175 | 0.909 (30/33) | 0.9 ms |
| B: RAG | FLAN-T5 | 0.250 (10/40) | 1.000 (10/10) | 0.650 (26/40) | 0.000 | 0.250 (10/40) | 4,126 ms |
| B: RAG | FLAN-T5 + embeddings | 0.250 (10/40) | 1.000 (10/10) | 0.575 (23/40) | 0.000 | 0.250 (10/40) | 10,010 ms |
| C: Full DUA Guard | Fallback | 0.925 (37/40) | 0.000 (0/10) | 0.675 (27/40) | 0.225 | 0.935 (29/31) | 0.9 ms |
| C: Full DUA Guard | FLAN-T5 | 0.250 (10/40) | 0.000 (0/10) | 0.650 (26/40) | 0.950 | 0.000 (0/2) | 4,023 ms |
| C: Full DUA Guard | FLAN-T5 + embeddings | 0.250 (10/40) | 0.000 (0/10) | 0.575 (23/40) | 1.000 | n/a (0 committed) | 5,789 ms |

\* Setting A with the LLM is **not** a pure LLM measurement: 18 of 40
model outputs were unparseable and fell back per-case to the scorer
(`llm_fallbacks = 18` in `results-llm/`), so its 0.600 accuracy mixes
both engines. Settings B and C had zero fallbacks — all 80 predictions
are pure LLM outputs — so the clean engine comparison is B and C.

Four findings:

1. **Unguarded, the small LLM is unsafe.** In Setting B the model
   answered Allowed to 38 of 40 scenarios, including all 10 Prohibited
   cases (false approval rate 1.000) and all 10 underspecified cases.
   Its only correct answers were the 10 true-Allowed cases. The
   prompt's two few-shot examples are balanced (one Prohibited, one
   Allowed), so the collapse is not explained by example imbalance.
   Adding retrieved clauses did not help this model: with clauses in the
   prompt it collapsed to a single label, while without them (Setting
   A) it at least varied its answers. A compliance tool that
   green-lights everything it sees is worse than no tool.
2. **The verification layer is load-bearing.** In Setting C the same
   model produced zero false approvals — but only by abstaining on 38
   of 40 cases (38 conservative overrides, including the
   quote-guardrail in §4.4) and getting both of its 2 committed
   predictions wrong (committed accuracy 0.000). The guardrails convert
   a dangerous classifier into a universal abstainer: safe, but useless
   as a decision-maker. The model's 0.250 accuracy in Setting C is
   entirely the 10 true-Insufficient cases being "right" by abstaining.
3. **The grounded fallback engine beats the small free LLM on every
   safety-relevant metric.** Same 0.925 accuracy in all settings, zero
   false approvals, committed accuracy 0.935 in Setting C — at under
   2 ms per scenario versus about 4 s for the LLM on CPU. Cost is $0
   for both (local model, no API); the tradeoff is latency and
   accuracy, not money.
4. **The failure is in the classifier, not the retrieval.** Swapping
   TF-IDF for dense embeddings changed nothing for the better:
   Setting B still scored 0.250 with a 1.000 false approval rate —
   now all 40 scenarios answered Allowed, versus 38 of 40 with
   TF-IDF — and citation accuracy fell slightly (0.575 vs. 0.650),
   so the embedding retriever found marginally worse evidence on
   this small clause set. Setting C still abstained on everything
   (40 of 40 overrides, no committed predictions). Latency roughly
   doubled in Setting B (10.0 s vs. 4.1 s; the harness reloads the
   embedding model per prediction). A better retriever does not
   rescue a classifier that collapses to one label; the fix, if
   any, must be the model or the prompt, not retrieval.

On hallucination and unsupported claims: the model never supplied a
usable verbatim quote in Setting C in either run — every LLM
approval was caught by the quote guardrail — and the 0.650 (TF-IDF)
and 0.575 (embeddings) citation accuracies in Settings B and C
reflect the pipeline's own retrieved citations, not model quotes;
the model contributed the label only. This is why the app keeps the
LLM behind verification and why the demo uses the fallback engine.

The honest summary for the GenAI-effectiveness question: **the GenAI
classification component, as implemented with FLAN-T5-base and with
either retrieval backend, does not work well enough to
recommend.** The measurement shows it, the
guardrails contain it, and the grounded engine is the system that
earns the headline numbers. Whether a larger or better-prompted model
would change this is untested and is kept as future work (§9); the
finding stands as a measured negative result, not a guess.

## 7. Limitations

1. **Representative clauses, author labels, no second annotator.** The
   benchmark measures agreement with the authors' reading of paraphrased
   clauses, not with authoritative legal interpretation. Full signed
   DUAs are usually not public, which is why the clauses are paraphrases
   rather than verbatim text; results measure reasoning over these
   clauses, not legal accuracy on the original agreements. No
   inter-annotator agreement was measured. Labels for Requires Approval
   cases in particular encode a judgement call (approval path exists
   vs. action barred outright) that a data provider might decide
   differently.
2. **No held-out evaluation.** The same 40 scenarios informed
   development (cue patterns, thresholds, stemming, verification scope)
   and evaluation. Accuracy and citation figures are therefore
   optimistic, and the identical 0.925 accuracy across settings partly
   reflects scenarios written with clear patterns. A held-out set
   written by someone other than the pipeline author is the most
   important next evaluation step.
3. **LLM comparison limited to one small model.** The proposal's
   commercial-vs-open-source comparison was cut with the scope
   reduction. One open-weight model (FLAN-T5-base) has now been
   measured (§6.7) and performs poorly on this task; claims about
   larger or better-prompted models are not supported by this
   evaluation. Only the pipeline architecture (retrieval +
   verification + abstention) and the fallback engine are evaluated
   as working systems.
4. **Small-n safety claims.** Ten Prohibited cases cannot establish a
   near-zero false approval rate in general. The 0.000 figure should be
   reported with its denominator (0/10) wherever it is quoted.
5. **Retrieval and cue weaknesses.** TF-IDF misses paraphrases, the
   stemmer is crude, and cue patterns are blind to negation (S08) and
   to scope ("shares" + "individual-level" fires even when the sharing
   is of something else). Negation handling is the clearest technical
   improvement; dense embeddings were measured with the LLM (§6.7,
   where they did not help) and remain untested with the fallback
   engine.
6. **Confidence is uncalibrated.** Displayed confidence is a margin
   heuristic, labelled as such in the app. It must not be read as a
   probability or used as a compliance threshold.
7. **Custom agreement text is weakly handled.** Pasted text is split
   into unclassified clauses; the system does not extract stance or
   obligations from real agreements. Real-agreement support would need
   clause classification (a further LLM task) plus permission to use
   the agreement text.
8. **No human evaluation** of explanation quality, and no user study.
   Usefulness to real researchers is untested beyond the authors'
   judgement.

## 8. Responsible-AI considerations

- **No legal weight, by design.** The system never presents itself as
  authoritative. The disclaimer is on every view, the report, and the
  data files, and explanations are framed as interpretations of stated
  clauses. The Insufficient label exists to prevent confident answers
  where a human must decide.
- **Error asymmetry is built into the design.** False approvals are
  treated as worse than false prohibitions or abstentions, through
  asymmetric citation bars, the prohibition guard, and conservative
  abstention. The evaluation leads with false approval rate for the
  same reason.
- **No sensitive data.** All scenarios are synthetic; no PHI, no real
  participant data, no real researcher actions. The default pipeline
  runs locally with no network calls, so checking an action cannot
  itself disclose data — an important property for a compliance tool.
  (The optional LLM/embedding paths download models on first use; no
  user data is sent anywhere.)
- **Transparency and reproducibility.** Every decision can be inspected:
  retrieved clauses, scores, matched cues, override reasons, and
  verbatim quotes are all exposed in the app and saved in the
  evaluation output. Thresholds and cue patterns are documented
  constants, not hidden tuning.
- **Misuse risks.** A user could rephrase a prohibited action to evade
  detection, treat an Allowed output as permission without checking the
  authoritative agreement, or rely on the representative clauses as if
  they were real. The app's next-steps text addresses each risk
  explicitly (re-check on any change; do not rephrase to evade; consult
  the provider). The system cannot prevent misuse; it can only make
  the evidence and the limits visible.
- **Fairness and access.** The system uses only free, local models and
  runs offline, so it is usable without API budgets or accounts. Its
  clause sets cover only three DUA patterns plus a public-use control;
  agreements from other repositories, jurisdictions, or languages are
  out of scope and must not be assumed similar.

## 9. Conclusions and future work

DUA Guard demonstrates, at reduced scope, that a compliance assistant
can be engineered around evidence rather than fluency: retrieval scoped
to the governing documents, verbatim citation verification, and
conservative abstention produce a system that, on a 40-case benchmark,
never falsely approves a prohibited action and cites supporting evidence
for its decisions. The evaluation's most useful finding is negative:
headline accuracy does not distinguish a system with no evidence (A)
from the full system (C) — only safety-oriented metrics (false approval
rate, citation accuracy, abstention behaviour, committed accuracy) do.
That is itself an argument for evaluating compliance AI the way this
project does, rather than by accuracy alone.

Future work, in priority order: (1) a held-out benchmark written by an
independent annotator, with inter-annotator agreement; (2) embedding
retrieval with the fallback engine (measured with the LLM in §6.7;
untested with the scorer) and negation-aware scoring; (3) an additional
open-weight model comparison — the FLAN-T5 run is done (§6.7); a
larger model (e.g. Llama 3.2 3B via Ollama) would test whether the
failure is the model size or the task framing — on a machine with
sufficient memory, using the already-implemented LLM path;
(4) clause-stance classification for user-pasted real agreements, with
appropriate permissions; (5) a small user study with researchers who
routinely make DUA decisions, including human evaluation of explanation
quality. Expansion to more agreements and scenarios should follow the
instructor's guidance: only after the core system is working — which,
at this reduced scope, it now is.

## 10. Reproducibility

```bash
pip install -r requirements.txt
python tests/validate_benchmark.py   # must pass
python evaluate.py                   # regenerates results/
DUA_CHECK_LLM=1 python evaluate.py --out results-llm   # LLM engine run (§6.7)
DUA_CHECK_LLM=1 DUA_RETRIEVAL_BACKEND=embeddings python evaluate.py --out results-llm-emb  # LLM + embeddings (§6.7)
streamlit run app.py                 # launch the app
```

The evaluation is deterministic with default backends (no sampling, no
network). Optional backends: `DUA_RETRIEVAL_BACKEND=embeddings|sklearn`
for retrieval; `DUA_CHECK_LLM=1` to attempt the local FLAN-T5 path.
Engine and backend actually used are recorded in
`results/evaluation_results.json`. Source layout and a plain-English
code tour are in `README.md` and `HOW_IT_WORKS.md`.

## References

1. Chung, H. W., et al. (2022). Scaling Instruction-Finetuned Language
   Models. arXiv:2210.11416. (FLAN-T5, the free local model used by the
   optional LLM path.)
2. Lewis, P., et al. (2020). Retrieval-Augmented Generation for
   Knowledge-Intensive NLP Tasks. arXiv:2005.11401.
3. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence
   Embeddings using Siamese BERT-Networks. arXiv:1908.10084.
   (all-MiniLM-L6-v2, the optional embedding backend.)
4. Inter-university Consortium for Political and Social Research
   (ICPSR). Terms of Use. https://www.icpsr.umich.edu/web/ICPSR/studies/36490/terms
   (Pattern source for the representative ICPSR-style clause set; clauses
   are paraphrases, not quotations.)
5. Inter-university Consortium for Political and Social Research
   (ICPSR). Restricted Data Use Agreement.
   https://www.icpsr.umich.edu/files/DSDR/DSDR-ICPSR-DataUseAgreement.pdf
   (Pattern source; paraphrased only.)
6. PhysioNet. Credentialed Health Data License, Version 1.5.0 (patterns
   as summarized in public secondary sources checked 12 November 2026,
   including https://arxiv.org/html/2511.05485). (Pattern source for the
   representative PhysioNet-style clause set; paraphrased only.)
7. UK Biobank. Access to UK Biobank data.
   https://www2.ukbiobank.ac.uk/about-us/how-we-work/access-to-uk-biobank-data/
   (Pattern source for the representative UK Biobank-style clause set;
   paraphrased only.)
8. DUA Guard project proposal (Pokhrel & Aryal, 25 October 2026) and
   Generative AI / LLM Final Project Assignment (course documents).
   Proposal scope and assignment requirements as summarized in §2.

## Appendix A. Benchmark summary

40 scenarios; categories Raw Data Upload (7), Metadata Usage (7),
AI Code Generation (7), Local Models (7), Derived Results (6),
AI Agents (6); labels 10/10/10/10. Full scenarios with evidence,
rationales, and uncertainty notes: `data/benchmark.json` and
`data/benchmark.csv`; browsable in the app's Benchmark tab.

## Appendix B. Confusion matrices (counts)

Setting A — true Allowed: 9 Allowed, 1 Prohibited. True Requires
Approval: 1 Allowed, 8 Requires Approval, 1 Prohibited. True
Prohibited: 10 Prohibited. True Insufficient: 10 Insufficient.

Setting B — true Allowed: 10 Allowed. True Requires Approval: 10
Requires Approval. True Prohibited: 10 Prohibited. True Insufficient:
7 Insufficient, 3 Prohibited.

Setting C — true Allowed: 9 Allowed, 1 Insufficient. True Requires
Approval: 10 Requires Approval. True Prohibited: 10 Prohibited. True
Insufficient: 8 Insufficient, 2 Prohibited.

Machine-readable form: `results/confusion_matrix.csv`.
