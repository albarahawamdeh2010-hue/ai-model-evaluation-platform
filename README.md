# AI Model Evaluation & Benchmarking Platform

A beginner-friendly portfolio project that runs the same benchmark questions against multiple AI models, evaluates responses, and summarizes accuracy, latency, and request failures.

## Features

- **Model comparison:** run identical prompts against multiple demo models or an OpenAI-compatible chat-completions endpoint.
- **Automated evaluation:** exact-match, contains, and keyword-rubric scoring.
- **Scoring and ranking:** accuracy score, average latency, failure rate, and leaderboard.
- **Analytics dashboard:** charts by model and category, plus dataset-version comparisons.
- **Dataset management:** import JSON or CSV test sets; organize by category and difficulty.
- **Export:** download individual evaluation results as CSV.

## Important note about the demo

The built-in demo models are predictable simulators, not real AI models. They let you test the platform without an API key. Their scores demonstrate that the evaluation pipeline works; they are **not** evidence that one real AI model is better than another. For genuine comparisons, connect a real model endpoint.

## Run locally

You need Python 3.10 or newer.

### 1. Download the project

Clone the repository or download it as a ZIP from GitHub, then open a terminal in the project folder.

### 2. Create a virtual environment (recommended)

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard opens in your browser. Select **Use built-in demo models** and click **Run evaluation**.

## Connect a real model (optional)

1. Copy `.env.example` to `.env`.
2. Add your provider's API key, model ID, and OpenAI-compatible base URL.
3. In the dashboard, enter the same values and select **Include API model**.
4. Run the benchmark.

Never commit `.env`, paste API keys into source code, or upload keys to GitHub. API calls may incur charges. Check the provider's pricing and usage limits first. The dashboard's password field is intended for local use; avoid deploying this app publicly with personal credentials.

## Dataset format

JSON example:

```json
[
  {
    "id": "logic-01",
    "category": "Reasoning",
    "difficulty": "Medium",
    "prompt": "Your test question",
    "expected_answer": "The expected response",
    "evaluation_type": "exact_match"
  }
]
```

CSV supports the same columns. Required fields are `prompt` and `expected_answer`. Optional fields are `id`, `category`, `difficulty`, `evaluation_type`, and `rubric_keywords`. For rubric keywords, separate values with `|` in CSV. Supported evaluation types: `exact_match`, `contains`, and `rubric`.

## Run tests

```bash
python -m pytest
```

## Project structure

```text
ai-model-evaluation-platform/
├── app/
│   ├── dashboard.py       # Streamlit user interface
│   └── evaluator.py       # Model adapters, dataset loader, scoring, storage
├── data/
│   └── starter_dataset.json
├── tests/
│   └── test_evaluator.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Current limitations / future improvements

- Add provider-specific adapters and retry/backoff policies.
- Add semantic evaluation using a separate judge model, with human review for borderline cases.
- Add safer isolated execution for programming-task unit tests; this starter intentionally does not execute arbitrary submitted code.
- Add user accounts, a database, and deployment authentication before hosting publicly.
- Add confidence intervals and repeated trials to make comparisons more statistically meaningful.

## Skills demonstrated

Python, API integration, data ingestion, automated testing, evaluation metrics, data analysis, Streamlit dashboards, error handling, and software documentation.
