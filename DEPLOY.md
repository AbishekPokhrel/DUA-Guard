# Deploying DUA Guard so anyone can use it

No API key or secrets are needed anywhere — the app runs fully free/local.

## Correction (17 Nov 2026): Hugging Face removed the Streamlit SDK

The Hugging Face Spaces picker no longer offers Streamlit — only Gradio,
Docker, and Static. Docker Spaces require a PRO subscription ($9/month),
and Static cannot run Python. So a Streamlit app cannot be hosted on
Hugging Face for free any more. The two free paths are below.

## Option A: Streamlit Community Cloud — free, fallback engine only

1. Push this project to a public GitHub repository.
2. Go to https://share.streamlit.io, New app, select the repo/branch and
   `app.py` as the main file, with `requirements.txt`.
3. Deploy. The app will run, but each app gets 1 GB of RAM and FLAN-T5-base
   weights alone are ~1 GB, so the LLM will almost certainly fail to load
   and the app will fall back to the evidence-grounded scorer — honestly
   labelled in the result and in the sidebar. That fallback engine is what
   the report evaluates, so the deployed app still matches the report.

## Option B: Gradio front end on Hugging Face ZeroGPU — free, visitors CAN use the LLM

Free personal accounts can host up to 2 Gradio Spaces on ZeroGPU (shared
GPU). `gradio_app.py` in this project is a Gradio UI over the same
`dua_guard` backend — same checks, same clauses, same settings — with
the LLM checkbox on by default:

1. Go to https://huggingface.co/spaces and sign in (free account).
2. New Space: name it, pick SDK **Gradio**, hardware **ZeroGPU** (the free
   option), visibility **Public**.
3. Upload these files (drag and drop in the browser — no GitHub needed):
   - `gradio_app.py`, renamed to **`app.py`**
   - `requirements-gradio.txt`, renamed to **`requirements.txt`**
   - the `dua_guard/`, `data/` and `results/` folders
   Do NOT upload the project's `README.md` — the Space creates its own
   and overwriting it breaks the setup. Skip `report/`, `presentation/`,
   `tests/` and any `__pycache__` folders. Drag the folders themselves
   into the upload box, and check the listed paths carry the folder
   prefix (`dua_guard/...`, `data/...`) before committing — uploading
   loose files puts them at the top level and the app cannot find them.
   Note: `gradio_app.py` must keep its `@spaces.GPU` decorator on the
   check function — ZeroGPU Spaces refuse to start without one.
4. The Space builds, then the app runs on a shared GPU. The first LLM
   check downloads the ~1 GB model, so give it a few minutes. If the
   model cannot load, the result says so and the fallback engine answers
   instead — the same honesty contract as the Streamlit app.

## Option C (paid): Hugging Face Docker Space — $9/month PRO

Pick the Docker SDK, add a Dockerfile that runs Streamlit on port 7860
with `--server.address=0.0.0.0`, and deploy with `requirements-cloud.txt`
renamed to `requirements.txt`. CPU Basic hardware (2 vCPU, 16 GB) has
enough memory for FLAN-T5-base. Only worth it if you want the Streamlit
UI itself hosted with the LLM.

## Notes

- The report's numbers (37/40, zero false approvals) come from the fallback
  engine. If visitors run the LLM path, their results may differ — the app
  records which engine ran with every result.
- For the class demo, lead with the fallback engine (the evaluated
  numbers), but show the LLM at least once: run the Prohibited demo case
  with the LLM box ticked in Setting B (the model wrongly approves it),
  then the same case in Setting C (verification blocks it). That 30-second
  beat is the verification layer working — see
  `presentation/DEMO_SCRIPT.md`. Pre-warm the model before presenting
  (run one LLM check in advance) so the ~1 GB download does not happen
  live.
