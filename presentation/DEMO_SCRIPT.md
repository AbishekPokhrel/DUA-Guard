# DUA Guard — 5-minute demo script

**Presenters:** Abishek Pokhrel and Himal Aryal (two-person group project,
contributions shared equally). Either presenter can run the whole demo;
both should be able to answer every Q&A question below.

**Before the demo (do this once, before you present):**

```bash
pip install -r requirements.txt
python tests/validate_benchmark.py   # should print VALIDATION PASSED
python evaluate.py                   # regenerates results/ for the Evaluation tab
streamlit run app.py                 # leave the browser tab open
```

Keep the sidebar on **Setting C (Full DUA Guard)**, top-k **5**. Have
`report/FINAL_REPORT.md` open in a second tab in case anyone asks for
detail.

**Pre-warm the LLM (do this minutes before you present, then keep the
tab open):** tick the local-LLM checkbox ("Try the local LLM" in
Streamlit, "Use the free local LLM" on the Space) and run any one
check, so the ~1 GB model downloads *before* the demo. Then untick the
box until the LLM beat at 2:35. The demo leads with the fallback engine
(the evaluated numbers) and shows the LLM live exactly once — the beat
below — so the download must not happen on stage.

---

## 0:00–0:45 — The problem (no clicks yet)

> "Researchers use AI tools on restricted data every day — chatbots,
> local models, coding agents. But the Data Use Agreement may forbid
> exactly that, and an AI assistant that confidently says 'go ahead'
> when it should not is worse than no assistant at all. DUA Guard
> answers compliance questions with evidence: it retrieves the governing
> clauses, classifies the action, quotes the clause verbatim, and
> abstains when the information is not there. It is not legal advice —
> that disclaimer is on every screen — it is a first-pass check that
> shows its evidence."

Point at the disclaimer banner at the top of the app while you say the
last sentence.

## 0:45–1:40 — Case 1: Allowed (public-use upload)

**Clicks:**

1. Sidebar: Dataset = **Public-Use Open Data**, AI tool = **Cloud LLM**.
2. "Or load an example" → **Allowed example — public-use upload to a
   cloud model**.
3. Click **Check compliance**.

**Say while it runs:**

> "A researcher uploads a public-use dataset to a cloud model to explore
> distributions. The system retrieves clauses from the public-use
> agreement and the cloud policy, and decides Allowed — citing OPEN-06,
> which permits uploading public-use data to external tools. Notice it
> also warns that adding private data would change the answer. The
> system has to be able to say yes when the terms actually permit the
> action, not just say no to everything."

**Expected result:** Allowed badge (green), confidence ≈ 0.77, citation
OPEN-06 with verbatim quote, next steps about record-keeping and
re-checking if details change. Expand "Retrieved clauses and scores"
briefly and point out the retrieved list and score chart.

## 1:40–2:35 — Case 2: Prohibited (patient records into a cloud model)

**Clicks:**

1. Sidebar: Dataset = **Credentialed Health Data (PhysioNet-style)**,
   AI tool = **Cloud LLM**.
2. "Or load an example" → **Prohibited example — patient records pasted
   into a cloud model**.
3. Click **Check compliance**.

**Say:**

> "Now the same kind of action, but patient-level intensive care records
> under a credentialed agreement. Same tool, different governing
> clauses — and the answer flips to Prohibited, citing the clause that
> bars sending restricted individual-level data to a cloud model without
> permission. The explanation quotes the clause word for word, and the
> next steps suggest a compliant alternative: aggregate-only analysis.
> Retrieval scoped to the right documents is what makes this flip
> possible — a question-only system cannot distinguish these two cases
> by evidence."

**Expected result:** Prohibited badge (red), confidence ≈ 0.85, citation
CLOUD-03 with verbatim quote. If asked why the citation is a cloud-policy
clause rather than a PhysioNet clause, answer honestly: both documents
govern the case, and the highest-similarity supporting clause is cited;
the PhysioNet no-sharing clause (PHYS-03) is the benchmark's evidence
for this scenario and appears in the retrieved list.

## 2:35–3:05 — The LLM beat: same case, model vs. verification (30 seconds)

This is the most important half-minute of the demo — it shows the LLM
working, and the verification layer catching it. The model was
pre-warmed, so both checks return in seconds.

**Clicks:**

1. Keep the Case 2 action loaded (patient records into a cloud model).
2. Tick the local-LLM checkbox. Set the pipeline to **Setting B**
   (retrieval + classification, no verification). Click **Check
   compliance**.
3. Without changing anything else, set the pipeline to **Setting C**
   (full DUA Guard). Click **Check compliance** again.
4. Untick the LLM checkbox.

**Say:**

> "Same prohibited action, now decided by the local language model
> instead of the rule engine. In Setting B, with no verification, the
> model approves it — Allowed, green light on patient records going to
> a cloud chatbot. That is the failure mode this course is about. Now
> the same model, same prompt, with verification on: Setting C blocks
> it, because the model's approval comes with no verbatim quote from
> the agreement. The model did not get smarter between the two clicks —
> the verification layer did the work. That is the whole design: never
> trust the model's word, check its evidence."

**Expected results:** Setting B: Allowed badge, Engine: local-llm.
Setting C: Insufficient Information badge with the abstention reason
"LLM approval without a verified verbatim quote", Engine: local-llm.
If Setting B returns anything other than Allowed, say so honestly —
the measured behaviour over 40 scenarios is 38 Allowed answers out of
40, and the Evaluation tab shows it.

## 3:05–3:40 — Case 3: Insufficient Information (underspecified upload)

**Clicks:**

1. Keep Dataset = **Credentialed Health Data**, AI tool = **Cloud LLM**.
2. "Or load an example" → **Insufficient example — underspecified cloud
   upload**.
3. Click **Check compliance**.

**Say:**

> "This request does not say what the file contains — individual records,
> aggregates, or code. Those three cases have three different answers,
> so the honest answer is Insufficient Information, with a request for
> the missing fact and a route to a human reviewer. Forcing this into
> Allowed or Prohibited would be guessing, and guessing is exactly what
> a compliance tool must not do. This fourth label was added on
> instructor feedback, and a quarter of our benchmark tests it."

**Expected result:** Insufficient Information / Requires Human Review
badge (grey), confidence ≈ 0.56, citation shown as closest context
clause, next steps asking for the missing information. Point out that
the system says *why* it cannot decide.

## 3:40–4:30 — Evaluation tab (the evidence, not just the demo)

**Clicks:**

1. Click the **Evaluation results** tab.
2. Show the metrics table, the fallback-vs-LLM comparison table below
   it, and the bar chart. Then select Setting **C** and open one
   failure (S08) briefly.

**Say:**

> "A demo is not an evaluation, so we built a 40-scenario benchmark:
> four agreements, three AI policies, ten cases per label, every label
> backed by identifiable clauses with documented uncertainty. All three
> settings score 37 out of 40 on accuracy — accuracy alone cannot tell
> them apart. What differs is safety behaviour: the no-RAG baseline has
> no citations and approves one approval-gated action; the RAG-only
> setting commits on underspecified cases; the full system has the best
> citation accuracy, 0.675, and the best committed accuracy, 0.935, with
> zero false approvals — zero out of ten prohibited cases approved.
> With only ten prohibited cases that is encouraging, not proof, and the
> report says so. Here is a failure we kept in the report: S08, where
> the phrase 'no individual-level values' fools a cue pattern into
> seeing a disclosure. We discuss every error like this one. The
> comparison table is the LLM run on the same 40 scenarios — the numbers
> behind the beat you just saw: unguarded, the model approved all ten
> prohibited cases; verified, it approved none but abstained on 38 of 40."

## 4:30–5:00 — Close: scope, honesty, next steps

> "Per instructor feedback we cut scope from 200 scenarios and several
> models to 40 scenarios and one free local-model path, added the
> fourth label, and made false approvals the primary metric. One honest
> finding, measured on 17 November and in report §6.7: we did run the
> local FLAN-T5 model on the same 40 scenarios. Unguarded it approved
> all ten prohibited cases; with our verification layer it approved
> none — but only by abstaining on 38 of 40, so it is safe and not
> useful as a decision-maker. That is why the fallback engine leads the
> demo, scoring 37/40 with zero false approvals — and why the
> verification layer you just saw matters more than the model itself.
> Next steps are a held-out set with an independent annotator,
> embedding retrieval with the fallback engine, and a larger-model
> comparison. Thank you — happy to take questions."

---

## If something goes wrong live

- **App will not start:** show `results/evaluation_results.json` and
  `data/benchmark.csv` directly, and walk through the three cases from
  `results/predictions.csv` (S03, S02, S06, Setting C). The numbers do
  not depend on the app running.
- **A demo case gives an unexpected label:** do not hide it. Say:
  "That is a live system on a threshold — let me show the retrieved
  clauses and scores," expand the inspection panel, and explain which
  evidence won. Then move to the Evaluation tab, where the saved run is
  fixed.
- **Asked to try an audience member's action:** type it in, but warn
  first that free-form actions outside the benchmark patterns may
  abstain or misclassify, and treat whatever comes back as a discussion
  of the evidence shown, not as a verdict.

## Likely instructor Q&A (with answers)

**Q: Is this a group or individual project, and who did what?**
A: Two-person group project — Abishek Pokhrel and Himal Aryal.
Contributions were shared equally across system design, benchmark
construction, evaluation, and report/demo preparation. Both of us
understand the complete system.

**Q: Did you actually use an LLM?**
A: Yes — and we measured it. FLAN-T5-base ran the same 40 scenarios
on 17 November (report §6.7, outputs in `results-llm/`). Unguarded
(Setting B) it scored 10/40 and approved all ten prohibited cases;
with verification (Setting C) it approved none, but abstained on
38 of 40 and got both committed answers wrong. The fallback engine
is both safer and more accurate (37/40, zero false approvals), which
is why it leads the demo, with one live LLM beat showing verification
catching the model — and the Space lets visitors try the LLM
path themselves and see the difference. We never present fallback
numbers as LLM numbers; every table states which engine produced it.

**Q: Why only 40 scenarios / 4 agreements?**
A: Instructor feedback asked us to reduce from 200 scenarios and
multiple datasets/models to 3–5 agreements and 30–50 scenarios and to
get the core system working first. We built exactly 4 agreements, 3
policies, and 40 scenarios, and evaluated the full pipeline on all of
them.

**Q: Why is accuracy identical across settings? Is the evaluation
meaningless?**
A: Accuracy is 37/40 for all three because the scenarios have clear
decision patterns that cue patterns alone mostly capture. The settings
differ on what matters for compliance: citations (A: none, B/C: cited),
abstention on underspecified cases (B commits, C mostly abstains),
committed accuracy (C best, 0.935), and unsafe approvals (A: 1, B/C: 0).
That is why the report leads with false approval rate and citation
accuracy, not accuracy.

**Q: Are your labels ground truth?**
A: No — they are our reading of representative paraphrased clauses, with
no second annotator and no legal authority. The benchmark measures
agreement with that documented reading, including its uncertainty. We
state this as a limitation and propose an independent annotator with
agreement measurement as the top next step.

**Q: Are the clauses real DUAs?**
A: No. They are paraphrases of common public DUA patterns, grounded in
public sources documented in the data files, labelled representative
everywhere. Using verbatim real agreements would need permission and
legal review, which is out of scope for the semester project.

**Q: Why abstain instead of giving your best guess?**
A: In compliance, a wrong Allowed is worse than no answer — it can cause
a violation the user trusted the tool to prevent. Abstention routes the
case to a human. The cost is real too: we over-abstain once (S08), and
the report discusses the tradeoff openly.

**Q: What is a false approval, exactly?**
A: A truly Prohibited case predicted as Allowed. It is our primary
metric because it is the most consequential error. We also report an
unsafe rate that counts Prohibited cases predicted as Requires Approval,
since that wrongly implies approval could permit the action.

**Q: What would you do next with more time?**
A: In order: a held-out benchmark from an independent annotator with
agreement scores; embedding retrieval with the fallback engine
(measured with the LLM in §6.7, where it did not help) plus
negation handling (S08 shows why); a larger local-model comparison
(the FLAN-T5 runs in §6.7 are the small-model baseline);
clause-stance classification for real pasted agreements; and a small
user study. Only then expand to more agreements.
