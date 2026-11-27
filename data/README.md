# Data: representative clause sets and AI-DUA-Bench

## What is here

- `agreements.json` -- 4 representative Data Use Agreements (38 clauses):
  restricted survey data (ICPSR-style, 10 clauses), credentialed health
  data (PhysioNet-style, 10), biobank/genomic data (UK Biobank-style, 10),
  and public-use open data (8, permissive control).
- `ai_policies.json` -- 3 representative AI policies (17 clauses): cloud
  LLM (6), local open-weight model (5), AI coding agent (6).
- `benchmark.json` / `benchmark.csv` -- AI-DUA-Bench: 40 synthetic
  scenarios, 7/7/7/7/6/6 across the six proposal categories, 10 of each
  of the four labels. Each scenario carries ground truth, 1-2 evidence
  clause IDs, a rationale, and a documented uncertainty level + note.

## Representative, not verbatim

Every clause is a paraphrase of a common pattern in public Data Use
Agreements, written for classroom evaluation. The clauses are NOT
verbatim legal documents, NOT the actual agreements of ICPSR, PhysioNet,
or UK Biobank, and NOT legal advice. Pattern sources and the specific
patterns taken from each are documented in `agreements.json`
(`pattern_sources`), grounded in public search results checked on
12 November 2026:

- ICPSR: statistical/aggregated use only; no investigation of specific
  individuals; no linkage to identify; no redistribution without written
  agreement; approved Data Security Plan; derivatives treated as data.
- PhysioNet Credentialed Health Data License v1.5.0 patterns: credentialed
  access with training; research only; no identification attempts; no
  sharing with third parties including through APIs; no redistribution;
  report possible identifying information; models trained on credentialed
  data remain restricted.
- UK Biobank: approved health-related research only; no identification
  attempts; no sharing outside the approved project; approved secure
  platform; delete data at project end; no redistribution or sale.
- Public-use control: open use/redistribution with attribution, with
  re-identification still prohibited and linkage to restricted data
  creating a restricted derivative.

## Privacy

No protected health information (PHI) and no real participant data
anywhere in this project. All scenarios are synthetic. All clause text
is author-written paraphrase.

## Labelling

Labels were assigned by the project authors from the representative
clauses (see `benchmark.json`: `labeling_method` and `label_definitions`).
No label was copied from a language model. Run
`python tests/validate_benchmark.py` to check that every evidence ID
resolves to the scenario's own dataset/policy, with no duplicate actions.
