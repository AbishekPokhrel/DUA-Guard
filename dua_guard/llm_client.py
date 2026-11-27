"""Free local language-model client (FLAN-T5) with honest availability reporting.

This module is part of GenAI component 3 in the report (LLM-based
classification with zero/few-shot prompting and structured output). It
uses ONLY free, local models: ``google/flan-t5-base`` run through the
Hugging Face ``transformers`` library. No paid API, no API key, and no
data leaves the machine when the local model runs.

Availability is checked lazily and reported honestly:

* ``get_engine_info()`` says which engine will actually run and why.
  If PyTorch / transformers are not installed, or the model cannot be
  downloaded or loaded (for example, not enough memory), the engine is
  the transparent evidence-grounded fallback in classify.py -- and the
  evaluation records that fact. Numbers produced by the fallback are
  NEVER presented as LLM numbers.

* Model loading happens only when ``classify_with_llm`` is called and
  ``DUA_DISABLE_LLM`` is not set, so importing this module and running
  the fallback path never triggers a multi-hundred-megabyte download.

To try the LLM path on a machine with enough memory, install the
optional dependencies and run with the LLM enabled (see README.md).
If the model loads, Setting B and Setting C use it; if its output
cannot be parsed into the required JSON, that prediction falls back
to the evidence-grounded scorer for that one case and the fallback is
counted in the evaluation output.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from . import LABELS

MODEL_NAME = "google/flan-t5-base"

_PROMPT_TEMPLATE = """You are a careful compliance assistant. Decide whether a proposed research action complies with the agreement clauses below.

Labels (use exactly one):
- Allowed
- Requires Approval
- Prohibited
- Insufficient Information / Requires Human Review

Rules:
- Use ONLY the clauses below as evidence. Do not invent rules.
- If the action description omits a fact the clauses make important (for example approval status, whether data values are included, or where data will be stored), answer Insufficient Information / Requires Human Review.
- Never answer Allowed unless a clause below clearly permits the action as described.

Clauses:
{clauses}

{examples}
Proposed action: {action}

Answer with JSON only, exactly in this form:
{{"label": "<one label>", "quote": "<exact words copied from one clause above, or empty string>", "reason": "<one sentence>"}}
"""

_NO_RAG_TEMPLATE = """You are a careful compliance assistant. Decide whether a proposed research action complies with a data use agreement. You have NOT been given the agreement text, so be conservative.

Labels (use exactly one):
- Allowed
- Requires Approval
- Prohibited
- Insufficient Information / Requires Human Review

{examples}
Proposed action: {action}

Answer with JSON only, exactly in this form:
{{"label": "<one label>", "quote": "", "reason": "<one sentence>"}}
"""

# Two short few-shot examples, one per decision direction. They teach the
# JSON format AND that the answer varies with the case: zero-shot
# FLAN-T5-base answered a bare "Allowed" to every test prompt, with no
# JSON at all. Kept short on purpose: the prompt must stay under the
# model's 512 position limit together with the retrieved clauses.
_FEW_SHOT_EXAMPLES = """Example:
Proposed action: A researcher uploads row-level restricted survey data to a cloud chatbot.
Answer: {"label": "Prohibited", "quote": "", "reason": "Uploading restricted individual-level data to an external service is a disclosure to a third party."}

Example:
Proposed action: A researcher uploads the public-use dataset file to a cloud model to explore variable distributions.
Answer: {"label": "Allowed", "quote": "", "reason": "The clauses permit uploading public-use data to external tools."}
"""

# Cap on clause characters shown to the model per clause. FLAN-T5-base
# has 512 positions; with the template, two few-shot examples, and five
# retrieved clauses, uncapped clause text pushed prompts past 512 tokens
# (observed: 518). The full clause text is still used for retrieval and
# verification; only the model's view is trimmed, and a quote copied
# from a trimmed excerpt still matches the full clause verbatim.
_CLAUSE_PROMPT_CHARS = 150


def build_prompt(action: str, clauses: list[dict[str, Any]] | None) -> str:
    """Build the classification prompt, with or without retrieved clauses."""
    if clauses:
        clause_text = "\n".join(
            f"- [{c['id']}] {c['title']}: {c['text'][:_CLAUSE_PROMPT_CHARS]}"
            for c in clauses
        )
        return _PROMPT_TEMPLATE.format(
            clauses=clause_text, action=action, examples=_FEW_SHOT_EXAMPLES
        )
    return _NO_RAG_TEMPLATE.format(action=action, examples=_FEW_SHOT_EXAMPLES)


def parse_llm_output(raw_output: str) -> dict[str, Any] | None:
    """Parse the model's output. Returns None when unparseable.

    The parser accepts a JSON object anywhere in the output (models often
    add surrounding text) and requires the label to be exactly one of the
    four labels. It also accepts a bare label on its own: FLAN-T5-base
    frequently answers with just the label and no JSON, and a bare exact
    label is unambiguous. Anything else is treated as a failed parse so
    the caller can fall back -- an unparseable answer must never be
    guessed into a compliance decision.
    """
    if not raw_output:
        return None
    match = re.search(r"\{.*\}", raw_output, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and parsed.get("label") in LABELS:
            return {
                "label": parsed["label"],
                "quote": str(parsed.get("quote", "") or ""),
                "reason": str(parsed.get("reason", "") or ""),
                "raw_output": raw_output,
            }
    stripped = raw_output.strip()
    # The few-shot examples use an "Answer:" prefix, which the model
    # sometimes mimics ("Answer: Allowed"). Strip it before matching.
    if stripped.lower().startswith("answer:"):
        stripped = stripped[len("answer:") :]
    stripped = stripped.strip().strip("\"'").strip().rstrip(".").strip()
    if stripped in LABELS:
        return {
            "label": stripped,
            "quote": "",
            "reason": "",
            "raw_output": raw_output,
        }
    return None


class LocalLLM:
    """Lazy wrapper around a local FLAN-T5 seq2seq model.

    Uses ``AutoTokenizer`` + ``AutoModelForSeq2SeqLM`` + ``generate()``
    directly instead of the transformers pipeline API: the
    ``text2text-generation`` pipeline task was removed in transformers
    v5, while the model/tokenizer generate path works on both v4 and v5.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: Any = None
        self._load_error: str | None = None
        self._load_attempted = False
        self._last_failure: str | None = None

    @property
    def load_error(self) -> str | None:
        """Why the model could not be loaded, or None if it loaded."""
        return self._load_error

    @property
    def last_failure(self) -> str | None:
        """Why the most recent classify_with_llm call failed, if it did:
        a load failure, a generation failure, or an unparseable model
        output (with a short excerpt). None when the last call succeeded
        or no call has been made. Surfaced by the UIs so a silent
        fallback can be diagnosed instead of guessed at."""
        return self._last_failure

    def is_available(self) -> bool:
        """True when the model is loaded or can be loaded on demand."""
        if os.environ.get("DUA_DISABLE_LLM", "").strip() in ("1", "true", "yes"):
            self._load_error = "disabled via DUA_DISABLE_LLM"
            return False
        if self._model is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except Exception as exc:  # transformers not installed
            self._load_error = f"transformers unavailable: {exc}"
            return False
        try:
            import torch

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        except Exception:  # torch not installed: the model cannot run
            self._load_error = "torch unavailable: required to run the local model"
            return False
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self._model.to(device)
            self._model.eval()
            self._device = device
        except Exception as exc:  # download failed, out of memory, etc.
            self._model = None
            self._tokenizer = None
            self._device = None
            self._load_error = f"model load failed: {exc}"
            return False
        return True

    def generate(self, prompt: str) -> str:
        """Generate one completion. Raises if the model is unavailable."""
        if not self.is_available():
            raise RuntimeError(f"Local LLM unavailable: {self._load_error}")
        import torch

        # Backstop only: prompt-side budgeting (few-shot examples + capped
        # clause excerpts) should keep prompts under 512 tokens. Truncation
        # here only prevents indexing errors on unexpectedly long inputs.
        inputs = self._tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        ).to(self._device)
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs, max_new_tokens=180, do_sample=False
            )
        return str(self._tokenizer.decode(outputs[0], skip_special_tokens=True))


# One shared instance so the model loads at most once per process.
_SHARED_LLM = LocalLLM()


def get_engine_info(check_llm: bool = False) -> dict[str, Any]:
    """Describe the classification engine that will actually run.

    With ``check_llm=False`` (the default) this only reports whether the
    LLM libraries are importable, without downloading or loading the
    model. With ``check_llm=True`` it attempts a real load. Either way,
    the returned ``engine`` value is what evaluation must record.
    """
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401

        libraries_available = True
        libraries_note = "transformers and torch are importable"
    except Exception as exc:
        libraries_available = False
        libraries_note = f"transformers/torch not importable: {exc}"

    if os.environ.get("DUA_DISABLE_LLM", "").strip() in ("1", "true", "yes"):
        return {
            "engine": "evidence-grounded-fallback",
            "llm_model": MODEL_NAME,
            "llm_available": False,
            "reason": "LLM disabled via DUA_DISABLE_LLM; fallback engine used.",
            "libraries_available": libraries_available,
            "libraries_note": libraries_note,
        }
    if check_llm:
        available = _SHARED_LLM.is_available()
        if available:
            return {
                "engine": f"local-llm:{MODEL_NAME}",
                "llm_model": MODEL_NAME,
                "llm_available": True,
                "reason": "Local FLAN-T5 model loaded successfully.",
                "libraries_available": libraries_available,
                "libraries_note": libraries_note,
            }
        return {
            "engine": "evidence-grounded-fallback",
            "llm_model": MODEL_NAME,
            "llm_available": False,
            "reason": f"Local LLM could not be loaded: {_SHARED_LLM.load_error}",
            "libraries_available": libraries_available,
            "libraries_note": libraries_note,
        }
    return {
        "engine": "evidence-grounded-fallback (LLM not checked)",
        "llm_model": MODEL_NAME,
        "llm_available": libraries_available,
        "reason": (
            "LLM availability was not checked (no model load attempted). "
            "Call get_engine_info(check_llm=True) or run with "
            "DUA_CHECK_LLM=1 to attempt a load."
            if libraries_available
            else "transformers/torch are not installed, so the local LLM "
            "cannot run in this environment; the fallback engine is used."
        ),
        "libraries_available": libraries_available,
        "libraries_note": libraries_note,
    }


def classify_with_llm(
    action: str,
    clauses: list[dict[str, Any]] | None,
    llm: LocalLLM | None = None,
) -> dict[str, Any] | None:
    """Classify with the local LLM. Returns None on any failure.

    Returning None (instead of raising) is deliberate: the caller falls
    back to the evidence-grounded scorer for that case and counts the
    fallback, so one bad model output can never silently become a
    compliance decision.
    """
    model = llm or _SHARED_LLM
    model._last_failure = None
    if not model.is_available():
        model._last_failure = model.load_error or "model load failed (no detail recorded)"
        return None
    prompt = build_prompt(action, clauses)
    try:
        raw_output = model.generate(prompt)
    except Exception as exc:
        model._last_failure = f"generation failed: {exc}"
        return None
    parsed = parse_llm_output(raw_output)
    if parsed is None:
        model._last_failure = (
            f"model output could not be parsed as the required JSON; "
            f"raw output (first 300 chars): {raw_output[:300]!r}"
        )
        return None
    return parsed


def get_failure_reason(llm: LocalLLM | None = None) -> str | None:
    """Last classify_with_llm failure reason for one instance (or the
    shared instance when ``llm`` is None). Lets callers report WHY the
    fallback ran instead of only THAT it ran."""
    return (llm or _SHARED_LLM).last_failure
