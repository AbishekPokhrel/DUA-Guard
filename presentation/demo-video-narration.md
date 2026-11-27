# DUA Guard demo video — narration script (5 segments, one per slide)

Voice: default (Helio). Language: English. Read exactly as written; numbers are spelled out as they should sound.

--- SEGMENT 1 — Slide 1: title, problem, users (~60 seconds) ---

This is DUA Guard, a compliance assistant for research Data Use Agreements, built by Abishek Pokhrel and Himal Aryal for the Generative AI final project.

Here is the problem. Researchers use AI tools on restricted data every day: chatbots, local models, coding agents. But the Data Use Agreement may forbid exactly that. And an AI assistant that confidently says go ahead when it should not is worse than no assistant at all.

DUA Guard answers compliance questions with evidence. It retrieves the governing clauses, classifies the action, quotes the clause word for word, and abstains when the information is not there. It is not legal advice. That disclaimer is on every screen. It is a first pass check that shows its evidence.

--- SEGMENT 2 — Slide 2: architecture and GenAI components (~75 seconds) ---

The pipeline has five steps: retrieval, classification, verification, abstention, and explanation.

First, retrieval. The system retrieves the top five clauses from the selected dataset agreement and AI policy, so the decision is based on the governing documents, not on the model's memory. That is retrieval augmented generation, or RAG.

Second, classification. A local language model, Flan T five base, reads those clauses with two few shot examples and must answer in structured JSON: label, quote, and reason. It is a free model from Google, it runs locally, and there is no API key anywhere in this project.

Third, embeddings. Dense retrieval with a small local embedding model is an alternative to the default T F I D F retriever.

Fourth, verification. Every quote the model returns must match a retrieved clause word for word, and a model approval without a verified quote is overridden to insufficient information.

Fifth, engine comparison. The same forty scenarios run under the fallback engine and the local model, so engine and retrieval effects are measured separately.

--- SEGMENT 3 — Slide 3: the live demo plan (~95 seconds) ---

Here is what happens live on stage, in eighteen minutes.

Case one, the normal case. A researcher uploads a public use dataset to a cloud model to explore distributions. Keep the sidebar on Setting C, full DUA Guard, top K five. Load the Allowed example and click Check compliance. The system returns Allowed, confidence about zero point seven seven, citing clause OPEN zero six, which permits uploading public use data to external tools. This is scenario S zero three, and the ground truth is Allowed.

Case two, the edge case. The same kind of request, but now the file is credentialed health data, and the request does not say what the file contains. Individual records, aggregates, or code would each have a different answer. So the honest answer is Insufficient Information, with a request for the missing fact and a route to a human reviewer. This is scenario S zero six, and a quarter of the benchmark tests this fourth label.

Then the most important two minutes: the model versus verification beat. Take the prohibited case, patient records into a cloud model, scenario S zero two. With the local model ticked and the pipeline on Setting B, no verification, the model approves it. Allowed, a green light on patient records going to a cloud chatbot. Switch to Setting C, same model, same prompt, with verification on, and it blocks it, because the approval comes with no verified word for word quote. The model did not get smarter between the two clicks. The verification layer did the work.

Before the demo, pre-warm the model: tick the local model box a few minutes early and run one check, so the one gigabyte download happens before you present. And note the box is ticked by default when the page loads, so untick it before running the fallback checks.

--- SEGMENT 4 — Slide 4: evaluation results (~75 seconds) ---

A demo is not an evaluation, so the project built a forty scenario benchmark: four agreements, three AI policies, ten cases per label, every label backed by identifiable clauses.

All three settings score thirty seven out of forty on accuracy. Accuracy alone cannot tell them apart. What differs is safety behaviour. The no RAG baseline has no citations and approves one approval gated action, scenario S two zero. The RAG only setting commits on underspecified cases. The full system has the best citation accuracy, zero point six seven five, and the best committed accuracy, zero point nine three five, with zero false approvals: zero out of ten prohibited cases approved. With only ten prohibited cases, that is encouraging, not proof, and the report says so.

The comparison table is the model run on the same forty scenarios. Unguarded, it approved all ten prohibited cases. Verified, it approved none, but abstained on thirty eight of forty. That is a measured negative result for the small model, and it is why the fallback engine leads the demo.

One failure is kept in the report: scenario S zero eight, where the phrase no individual level values fools a cue pattern into seeing a disclosure. Every error is discussed like this one.

--- SEGMENT 5 — Slide 5: limitations, next steps, and the demo day checklist (~60 seconds) ---

Limitations, briefly. The clauses are representative paraphrases, not verbatim agreements. The labels are our own reading, with no second annotator. And the same forty scenarios shaped development and evaluation, so the numbers are optimistic. Next steps are a held out set with an independent annotator, negation handling, and a larger model comparison.

And the demo day checklist. Open the deployed app, not a local run. Confirm it loads and one check returns. Keep the sidebar on Setting C, top K five. Pre-warm the model before you present. Untick the model box until the beat at nine minutes. Have the five page report and these slides open in a second tab. And if anything goes wrong live, say so plainly, show the retrieved clauses, and move to the Evaluation tab, where the saved run is fixed.

Thank you. That is everything you need for the demo.
