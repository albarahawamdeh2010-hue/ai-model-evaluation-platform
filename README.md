# AI Model Evaluation & Benchmarking Platform

[![Tests](https://github.com/albarahawamdeh2010-hue/ai-model-evaluation-platform/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/albarahawamdeh2010-hue/ai-model-evaluation-platform/actions/workflows/tests.yml)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-dataset-yellow)](https://huggingface.co/datasets/AlbaraH/ai-model-evaluation-benchmark)
[![License: CC BY 4.0](https://img.shields.io/badge/Benchmark%20data-CC%20BY%204.0-lightgrey)](data/huggingface_dataset_card.md)

A local portfolio project for running repeatable benchmark datasets against multiple models and comparing response quality, latency, and reliability.

## Project overview

This repository contains a Streamlit dashboard, a reusable Python evaluation module, a starter dataset, and automated tests. The dashboard runs locally without a provider API key by using deterministic demo models.

**Quick links:** [Hugging Face dataset](https://huggingface.co/datasets/AlbaraH/ai-model-evaluation-benchmark) · [GitHub Actions](https://github.com/albarahawamdeh2010-hue/ai-model-evaluation-platform/actions) · [Dataset card source](data/huggingface_dataset_card.md)

## Features

- Compare deterministic demo models and an OpenAI-compatible chat-completions endpoint.
- Evaluate answers with exact-match, contains, keyword-rubric, and static Python checks.
- Report mean score separately from pass rate so partial rubric scores are not mistaken for passed tests.
- Perform **Python static validation**: parse source syntax and check required function, class, or variable names without executing submitted code.
- Track dataset versions, model IDs/versions, evaluation types, individual benchmark run IDs, and response-level results.
- Explore model leaderboards, category performance, latency, failure rate, and dataset-version comparisons.
- Filter results by dataset, dataset version, and individual benchmark run; export filtered results to CSV or a structured JSON benchmark report.
- Import JSON and CSV datasets.

## Safety and interpretation

The Python validation feature uses Python's AST parser and never executes model-generated code. It checks syntax and the presence of requested symbols; it does **not** prove that code is functionally correct. A future isolated test runner would need a properly sandboxed execution environment before running untrusted code.

Built-in demo models are deterministic placeholders, not real AI systems. Their results only demonstrate that the evaluation pipeline works. Real model comparisons require provider API access. API calls may incur charges; check provider pricing and usage limits before enabling them.

## Run locally

Requires Python 3.10 or newer.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app/dashboard.py
```

If PowerShell blocks environment activation, run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app/dashboard.py
```

## Connect a real model (optional)

The sidebar accepts a model ID, API base URL, and API key for an OpenAI-compatible `/chat/completions` endpoint. You can also set `MODEL_ID`, `MODEL_BASE_URL`, and `MODEL_API_KEY` in a local `.env` file copied from `.env.example`.

Never commit `.env`, paste API keys into source code, or upload keys to GitHub. The app is intended for local use; do not deploy it publicly with personal credentials without adding authentication and secret management.

## Dataset format

JSON is a list of objects. `prompt` and `expected_answer` are required. Supported optional fields: `id`, `category`, `difficulty`, `evaluation_type`, `rubric_keywords`, and `required_symbols`.

Supported `evaluation_type` values:

- `exact_match`
- `contains`
- `rubric` (70% of listed keywords passes)
- `python_static` (syntax parsing and required-symbol presence; no execution)

Example Python-static case:

```json
{
  "id": "function-01",
  "category": "Programming",
  "difficulty": "Medium",
  "prompt": "Write a function named greet.",
  "expected_answer": "def greet(name):\\n    return f'Hello {name}'",
  "evaluation_type": "python_static",
  "required_symbols": ["greet"]
}
```

CSV supports the same fields. Separate multiple `rubric_keywords` or `required_symbols` with `|`.

## Run tests

```bash
python -m compileall -q app
python -m pytest -q
```

A GitHub Actions workflow is configured to run the compile check and test suite on Python 3.10, 3.11, and 3.12 for pushes to `main` and pull requests.

## Architecture

1. **Data ingestion:** the loader parses JSON or CSV and validates required fields, supported evaluation methods, and unique case IDs.
2. **Model adapters:** deterministic demo adapters support offline testing; an optional OpenAI-compatible adapter sends prompts to a configured provider.
3. **Scoring:** exact-match, contains, keyword-rubric, and static Python AST checks return pass/fail, partial score, and an explanatory note.
4. **Persistence and analytics:** results are stored locally in data/runs.json, then summarized by model/version and displayed in the dashboard.
5. **Exports:** filtered records can be downloaded as CSV or as a JSON report with filters, summaries, and raw results.

## Security notes

- Keep provider credentials in a local .env file or the dashboard password input. Never commit real credentials.
- Treat uploaded datasets and model responses as untrusted text.
- The app does not execute submitted Python code.
- Local run history can contain prompts and model responses. Review it before sharing or committing run data.
- Public hosting is not configured. Add authentication, managed secrets, and access controls before exposing a live instance.

See [SECURITY.md](SECURITY.md) for security guidance.

## Project structure

```text
ai-model-evaluation-platform/
├── app/
│   ├── dashboard.py
│   └── evaluator.py
├── data/
│   ├── starter_dataset.json
│   ├── huggingface_benchmark.json
│   ├── huggingface_dataset_card.md
│   └── runs.json (local run history)
├── tests/
│   └── test_evaluator.py
├── .env.example
├── SECURITY.md
├── .gitignore
├── README.md
└── requirements.txt
```

## Deployment status

This is currently a **local-first application**. It is not deployed as a public hosted service. For a review, follow the local setup above and use demo models to avoid external API charges. Do not publish a credential-bearing instance without authentication and proper secret management.

## Known limitations / next improvements

- API adapter currently targets OpenAI-compatible chat-completions APIs; provider-specific authentication and response formats may differ.
- Static code validation is not a substitute for isolated unit-test execution.
- Semantic judging, repeated trials, confidence intervals, and provider-specific retry/backoff remain future work.
- Before public deployment, add authentication, access controls, and managed secret storage.

## Skills demonstrated

Python, AST parsing, API integration, data ingestion, automated testing, evaluation metrics, pandas, Streamlit, error handling, version tracking, and technical documentation.

## Connecting real AI models

The dashboard supports up to three live models through APIs that implement the OpenAI-compatible `POST /chat/completions` interface. This includes OpenAI and compatible hosted or local endpoints. For each connection, enter a display name, provider model ID, documented API base URL, and API key (leave the key empty only if your local server accepts unauthenticated requests; the current UI requires a key for enabled connections). Enable the connection and run a benchmark.

- OpenAI base URL: `https://api.openai.com/v1`
- The dashboard appends `/chat/completions` automatically; you may also paste the full endpoint.
- The API key is entered into a password field and is not written to `runs.json`. Do not put keys in source files, datasets, screenshots, chat messages, or GitHub.
- API requests may incur separate provider charges. Check the provider's current pricing and usage controls with a parent/guardian before using a paid API. A ChatGPT subscription does not automatically include API usage.
- Live model access requires a valid provider credential and available account access. The project cannot test a live provider until those are configured.

For the first live test, use one short dataset and one model to keep usage small. Compare multiple models only after the first connection succeeds.

## Public benchmark dataset

A separately documented 12-case starter benchmark is published on [Hugging Face](https://huggingface.co/datasets/AlbaraH/ai-model-evaluation-benchmark). The source JSON is maintained in `data/huggingface_benchmark.json`, and its dataset card is available at `data/huggingface_dataset_card.md`. The JSON file uses the same fields and evaluation types supported by this application, so it can be imported directly into the dashboard.

The benchmark is intended as a transparent portfolio demonstration, not a validated measure of general model capability. See the dataset card for scope and limitations.
