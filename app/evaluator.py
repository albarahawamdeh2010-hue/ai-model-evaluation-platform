"""Core evaluation logic for the AI Model Evaluation & Benchmarking Platform."""
from __future__ import annotations

import ast
import csv
import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
RUNS_FILE = ROOT / "data" / "runs.json"


@dataclass
class TestCase:
    __test__ = False
    id: str
    category: str
    difficulty: str
    prompt: str
    expected_answer: str
    evaluation_type: str = "exact_match"
    rubric_keywords: list[str] | None = None
    required_symbols: list[str] | None = None


def load_dataset(uploaded_file: Any) -> list[TestCase]:
    """Load and validate JSON or CSV benchmark cases.

    Dataset input is treated as untrusted data: validate field types and
    identifiers before creating TestCase objects. No submitted code is run.
    """
    name = str(getattr(uploaded_file, "name", "")).lower()
    raw = uploaded_file.getvalue()
    try:
        decoded = raw.decode("utf-8-sig")
    except (AttributeError, UnicodeDecodeError) as exc:
        raise ValueError("Dataset must be a UTF-8 JSON or CSV file.") from exc

    if name.endswith(".json"):
        try:
            rows = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {exc.lineno}, column {exc.colno}.") from exc
    elif name.endswith(".csv"):
        try:
            rows = list(csv.DictReader(decoded.splitlines()))
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV: {exc}") from exc
    else:
        raise ValueError("Please upload a .json or .csv file.")

    if not isinstance(rows, list):
        raise ValueError("A JSON dataset must contain a list of test cases.")
    if not rows:
        raise ValueError("The dataset must contain at least one test case.")

    supported = {"exact_match", "contains", "rubric", "python_static"}
    cases: list[TestCase] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {index} must be a JSON object.")
        prompt, expected = row.get("prompt"), row.get("expected_answer")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Row {index} must include a non-empty string prompt.")
        if not isinstance(expected, (str, int, float)) or isinstance(expected, bool):
            raise ValueError(f"Row {index} expected_answer must be a string or number.")

        evaluation_type = str(row.get("evaluation_type", "exact_match")).strip().lower()
        if evaluation_type not in supported:
            raise ValueError(f"Row {index} has unsupported evaluation_type: {evaluation_type}")

        def parse_list(value: Any, field: str) -> list[str]:
            if value is None or value == "":
                return []
            if isinstance(value, str):
                values = value.split("|")
            elif isinstance(value, list):
                values = value
            else:
                raise ValueError(f"Row {index} field {field} must be a list of strings.")
            if any(not isinstance(item, str) or not item.strip() for item in values):
                raise ValueError(f"Row {index} field {field} must contain non-empty strings.")
            return list(dict.fromkeys(item.strip() for item in values))

        keywords = parse_list(row.get("rubric_keywords", []), "rubric_keywords")
        symbols = parse_list(row.get("required_symbols", []), "required_symbols")
        if evaluation_type == "rubric" and not keywords:
            raise ValueError(f"Row {index} uses rubric evaluation but has no rubric_keywords.")
        if evaluation_type == "python_static" and not symbols:
            raise ValueError(f"Row {index} uses python_static evaluation but has no required_symbols.")

        case_id = str(row.get("id", index)).strip()
        if not case_id:
            raise ValueError(f"Row {index} must have a non-empty id.")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate case id: {case_id}")
        seen_ids.add(case_id)

        cases.append(TestCase(
            id=case_id,
            category=str(row.get("category") or "General").strip(),
            difficulty=str(row.get("difficulty") or "Unspecified").strip(),
            prompt=prompt.strip(),
            expected_answer=str(expected),
            evaluation_type=evaluation_type,
            rubric_keywords=keywords,
            required_symbols=symbols,
        ))
    return cases

def validate_python_code(source: str, required_symbols: list[str] | None = None) -> tuple[bool, float, str]:
    """Statically inspect Python source; never execute submitted code."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, 0.0, f"Syntax error on line {exc.lineno}: {exc.msg}"
    required = required_symbols or []
    if not required:
        return True, 1.0, "Valid Python syntax; no required symbols specified"
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.Name):
            found.add(node.id)
    hits = [symbol for symbol in required if symbol in found]
    score = len(hits) / len(required)
    missing = [symbol for symbol in required if symbol not in found]
    note = f"Found {len(hits)}/{len(required)} required symbols"
    if missing:
        note += "; missing: " + ", ".join(missing)
    return score == 1.0, score, note


class DemoModel:
    """Predictable local simulator; not a real AI model."""
    version = "demo-1.0"
    def __init__(self, name: str):
        self.name = name
        self.model_id = name

    def answer(self, prompt: str, case: TestCase) -> str:
        if self.name == "Demo-Accurate":
            return case.expected_answer
        if self.name == "Demo-Verbose":
            return f"After considering the question, my answer is: {case.expected_answer}."
        return "I am not sure, but here is a possible response."


class OpenAICompatibleModel:
    """Connect to an OpenAI-compatible chat-completions endpoint."""
    def __init__(self, name: str, model: str, base_url: str, api_key: str):
        self.name, self.model, self.version = name, model, model\n        self.model_id = model
        self.base_url, self.api_key = base_url.rstrip("/"), api_key

    def answer(self, prompt: str, case: TestCase) -> str:
        """Call a chat-completions-compatible provider without exposing credentials."""
        endpoint = self.base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        response = requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
            timeout=90,
        )
        response.raise_for_status()
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ValueError("The provider returned an unexpected chat-completions response.") from exc
        if not isinstance(content, str):
            raise ValueError("The model endpoint returned a non-text response.")
        return content


def score_response(case: TestCase, answer: str) -> tuple[bool, float, str]:
    if case.evaluation_type == "python_static":
        return validate_python_code(answer, case.required_symbols)
    expected, actual = case.expected_answer.strip().casefold(), answer.strip().casefold()
    if case.evaluation_type == "exact_match":
        passed = actual == expected
        return passed, 1.0 if passed else 0.0, "Exact match"
    if case.evaluation_type == "contains":
        passed = expected in actual
        return passed, 1.0 if passed else 0.0, "Expected answer contained"
    if case.evaluation_type == "rubric":
        keywords = case.rubric_keywords or re.findall(r"[a-zA-Z]{4,}", expected)
        if not keywords:
            return False, 0.0, "No rubric keywords supplied"
        hits = sum(1 for word in keywords if word.casefold() in actual)
        score = hits / len(keywords)
        return score >= 0.7, score, f"Matched {hits}/{len(keywords)} rubric keywords"
    raise ValueError(f"Unsupported evaluation_type: {case.evaluation_type}")


def run_evaluation(cases: list[TestCase], models: list[Any], dataset_name: str, version: str) -> list[dict[str, Any]]:
    results, run_id = [], str(uuid.uuid4())
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    for model in models:
        for case in cases:
            started = time.perf_counter()
            try:
                answer = model.answer(case.prompt, case)
                latency_ms = (time.perf_counter() - started) * 1000
                passed, score, note = score_response(case, answer)
                error = ""
            except Exception as exc:
                answer, passed, score, note = "", False, 0.0, "Request or evaluation failed"
                error = f"{type(exc).__name__}: {exc}"
                latency_ms = (time.perf_counter() - started) * 1000
            results.append({
                "run_id": run_id, "timestamp": run_timestamp, "dataset": dataset_name,
                "dataset_version": version, "model": model.name,
                "model_version": getattr(model, "version", "unspecified"),
                "case_id": case.id, "category": case.category, "difficulty": case.difficulty,\n                "evaluation_type": case.evaluation_type, "model_id": getattr(model, "model_id", model.name),
                "prompt": case.prompt, "expected_answer": case.expected_answer,
                "answer": answer, "passed": passed, "score": score,
                "latency_ms": round(latency_ms, 4), "error": error, "evaluation_note": note,
            })
    return results


def save_run(results: list[dict[str, Any]]) -> None:
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = load_runs()
    existing.extend(results)
    temp_file = RUNS_FILE.with_suffix(".tmp")
    temp_file.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    temp_file.replace(RUNS_FILE)


def load_runs() -> list[dict[str, Any]]:
    if not RUNS_FILE.exists():
        return []
    try:
        data = json.loads(RUNS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def summarize(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    keys = sorted({(row.get("model", "Unknown"), row.get("model_version", "unspecified")) for row in results})
    for model, model_version in keys:
        rows = [r for r in results if r.get("model", "Unknown") == model and r.get("model_version", "unspecified") == model_version]
        if not rows:
            continue
        summaries.append({
            "Model": model, "Version": model_version,
            "Mean score (%)": round(100 * sum(float(r.get("score", 0)) for r in rows) / len(rows), 1),
            "Pass rate (%)": round(100 * sum(bool(r.get("passed")) for r in rows) / len(rows), 1),
            "Avg latency (ms)": round(sum(float(r.get("latency_ms", 0)) for r in rows) / len(rows), 4),
            "Failure rate (%)": round(100 * sum(bool(r.get("error")) for r in rows) / len(rows), 1),
            "Tests": len(rows),
        })
    return summaries
