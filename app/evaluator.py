"""Core evaluation logic for the AI Model Evaluation & Benchmarking Platform."""
from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
RUNS_FILE = ROOT / "data" / "runs.json"


@dataclass
class TestCase:
    id: str
    category: str
    difficulty: str
    prompt: str
    expected_answer: str
    evaluation_type: str = "exact_match"
    rubric_keywords: list[str] | None = None


def load_dataset(uploaded_file: Any) -> list[TestCase]:
    """Load JSON or CSV data. Required columns/keys: id, prompt, expected_answer."""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".json"):
        rows = json.loads(raw.decode("utf-8"))
    elif name.endswith(".csv"):
        rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    else:
        raise ValueError("Please upload a .json or .csv file.")

    cases = []
    for index, row in enumerate(rows, start=1):
        if not row.get("prompt") or row.get("expected_answer") is None:
            raise ValueError(f"Row {index} must include prompt and expected_answer.")
        keywords = row.get("rubric_keywords", [])
        if isinstance(keywords, str):
            keywords = [word.strip() for word in keywords.split("|") if word.strip()]
        cases.append(TestCase(
            id=str(row.get("id", index)),
            category=str(row.get("category", "General")),
            difficulty=str(row.get("difficulty", "Unspecified")),
            prompt=str(row["prompt"]),
            expected_answer=str(row["expected_answer"]),
            evaluation_type=str(row.get("evaluation_type", "exact_match")),
            rubric_keywords=keywords or [],
        ))
    return cases


class DemoModel:
    """Predictable local model simulator; useful before connecting real model APIs."""
    def __init__(self, name: str):
        self.name = name

    def answer(self, prompt: str, case: TestCase) -> str:
        if self.name == "Demo-Accurate":
            return case.expected_answer
        if self.name == "Demo-Verbose":
            return f"After considering the question, my answer is: {case.expected_answer}."
        return "I am not sure, but here is a possible response."


class OpenAICompatibleModel:
    """Connect to an OpenAI-compatible chat-completions endpoint."""
    def __init__(self, name: str, model: str, base_url: str, api_key: str):
        self.name, self.model, self.base_url, self.api_key = name, model, base_url.rstrip("/"), api_key

    def answer(self, prompt: str, case: TestCase) -> str:
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


def score_response(case: TestCase, answer: str) -> tuple[bool, float, str]:
    expected = case.expected_answer.strip().casefold()
    actual = answer.strip().casefold()
    if case.evaluation_type == "exact_match":
        passed = actual == expected
        return passed, 1.0 if passed else 0.0, "Exact match"
    if case.evaluation_type == "contains":
        passed = expected in actual
        return passed, 1.0 if passed else 0.0, "Expected answer contained"
    if case.evaluation_type == "rubric":
        keywords = case.rubric_keywords or [w for w in re.findall(r"[a-zA-Z]{4,}", expected)]
        if not keywords:
            return False, 0.0, "No rubric keywords supplied"
        hits = sum(1 for word in keywords if word.casefold() in actual)
        score = hits / len(keywords)
        return score >= 0.7, score, f"Matched {hits}/{len(keywords)} rubric keywords"
    raise ValueError(f"Unsupported evaluation_type: {case.evaluation_type}")


def run_evaluation(cases: list[TestCase], models: list[Any], dataset_name: str, version: str) -> list[dict[str, Any]]:
    results = []
    for model in models:
        for case in cases:
            started = time.perf_counter()
            try:
                answer = model.answer(case.prompt, case)
                latency_ms = (time.perf_counter() - started) * 1000
                passed, score, note = score_response(case, answer)
                results.append({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset": dataset_name, "dataset_version": version,
                    "model": model.name, "case_id": case.id,
                    "category": case.category, "difficulty": case.difficulty,
                    "prompt": case.prompt, "expected_answer": case.expected_answer,
                    "answer": answer, "passed": passed, "score": score,
                    "latency_ms": round(latency_ms, 2), "error": "", "evaluation_note": note,
                })
            except Exception as exc:  # Store failures so they count in reliability metrics.
                latency_ms = (time.perf_counter() - started) * 1000
                results.append({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset": dataset_name, "dataset_version": version,
                    "model": model.name, "case_id": case.id,
                    "category": case.category, "difficulty": case.difficulty,
                    "prompt": case.prompt, "expected_answer": case.expected_answer,
                    "answer": "", "passed": False, "score": 0.0,
                    "latency_ms": round(latency_ms, 2), "error": str(exc), "evaluation_note": "Request failed",
                })
    return results


def save_run(results: list[dict[str, Any]]) -> None:
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if RUNS_FILE.exists():
        try:
            existing = json.loads(RUNS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    existing.extend(results)
    RUNS_FILE.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def load_runs() -> list[dict[str, Any]]:
    if not RUNS_FILE.exists():
        return []
    try:
        return json.loads(RUNS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def summarize(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for model in sorted({row["model"] for row in results}):
        rows = [row for row in results if row["model"] == model]
        summaries.append({
            "Model": model,
            "Accuracy (%)": round(100 * sum(row["score"] for row in rows) / len(rows), 1),
            "Avg latency (ms)": round(sum(row["latency_ms"] for row in rows) / len(rows), 1),
            "Failure rate (%)": round(100 * sum(bool(row["error"]) for row in rows) / len(rows), 1),
            "Tests": len(rows),
        })
    return summaries
