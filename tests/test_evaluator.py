import io
import json
import sys
from pathlib import Path

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.evaluator import TestCase, load_dataset, score_response, summarize, validate_python_code


def test_exact_match_passes():
    case = TestCase("1", "Math", "Easy", "2+2?", "4")
    assert score_response(case, "4")[0] is True


def test_exact_match_is_case_insensitive():
    case = TestCase("1", "General", "Easy", "Capital?", "Paris")
    assert score_response(case, "PARIS")[0] is True


def test_contains_evaluation():
    case = TestCase("1", "Math", "Easy", "What is 6x6?", "36", "contains")
    assert score_response(case, "The answer is 36.")[0] is True


def test_rubric_partial_score():
    case = TestCase("1", "Science", "Medium", "Explain", "", "rubric", ["solid", "liquid", "gas"])
    passed, score, _ = score_response(case, "Solid and liquid")
    assert passed is False
    assert round(score, 2) == 0.67


def test_python_static_valid_code_and_required_function():
    case = TestCase("p", "Programming", "Medium", "write add", "", "python_static", required_symbols=["add_numbers"])
    passed, score, note = score_response(case, "def add_numbers(a, b):\n    return a + b")
    assert passed and score == 1.0 and "Found 1/1" in note


def test_python_static_rejects_syntax_error():
    passed, score, note = validate_python_code("def broken(:\n pass", ["broken"])
    assert not passed and score == 0 and "Syntax error" in note


def test_python_static_reports_missing_symbol():
    passed, score, note = validate_python_code("def add(a, b): return a+b", ["add_numbers"])
    assert not passed and score == 0 and "add_numbers" in note


def test_python_static_does_not_execute_code():
    passed, score, _ = validate_python_code("raise RuntimeError('should not run')")
    assert passed and score == 1.0


def test_dataset_rejects_unknown_evaluation_type():
    payload = json.dumps([{"prompt": "x", "expected_answer": "y", "evaluation_type": "magic"}]).encode()
    upload = type("Upload", (), {"name": "x.json", "getvalue": lambda self: payload})()
    with pytest.raises(ValueError, match="unsupported evaluation_type"):
        load_dataset(upload)


def test_summary_separates_model_versions():
    rows = [
        {"model": "A", "model_version": "1", "score": 1, "latency_ms": 5, "error": ""},
        {"model": "A", "model_version": "2", "score": 0, "latency_ms": 7, "error": "bad"},
    ]
    result = summarize(rows)
    assert len(result) == 2
    assert {row["Version"] for row in result} == {"1", "2"}


def test_openai_compatible_model_calls_chat_completions(monkeypatch):
    from app.evaluator import OpenAICompatibleModel

    captured = {}
    class FakeResponse:
        def raise_for_status(self):
            pass
        def json(self):
            return {"choices": [{"message": {"content": "model answer"}}]}
    def fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, payload=json, timeout=timeout)
        return FakeResponse()
    monkeypatch.setattr("app.evaluator.requests.post", fake_post)
    model = OpenAICompatibleModel("Test API", "sample-model", "https://provider.example/v1/", "secret")
    answer = model.answer("Say hello", TestCase("1", "General", "Easy", "Say hello", "hello"))
    assert answer == "model answer"
    assert captured["url"] == "https://provider.example/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["payload"]["model"] == "sample-model"


def test_openai_compatible_model_accepts_full_endpoint(monkeypatch):
    from app.evaluator import OpenAICompatibleModel
    class FakeResponse:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "ok"}}]}
    urls = []
    monkeypatch.setattr("app.evaluator.requests.post", lambda url, **kwargs: (urls.append(url) or FakeResponse()))
    model = OpenAICompatibleModel("Test", "m", "https://provider.example/v1/chat/completions", "secret")
    assert model.answer("p", TestCase("1", "G", "E", "p", "ok")) == "ok"
    assert urls == ["https://provider.example/v1/chat/completions"]



def make_upload(payload, name="cases.json"):
    encoded = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return type("Upload", (), {"name": name, "getvalue": lambda self: encoded})()


def test_dataset_rejects_empty_dataset():
    with pytest.raises(ValueError, match="at least one"):
        load_dataset(make_upload([]))


def test_dataset_rejects_duplicate_ids():
    rows = [
        {"id": "same", "prompt": "first", "expected_answer": "a"},
        {"id": "same", "prompt": "second", "expected_answer": "b"},
    ]
    with pytest.raises(ValueError, match="Duplicate case id"):
        load_dataset(make_upload(rows))


def test_dataset_requires_rubric_keywords():
    with pytest.raises(ValueError, match="rubric_keywords"):
        load_dataset(make_upload([{"prompt": "Explain", "expected_answer": "", "evaluation_type": "rubric"}]))


def test_dataset_requires_python_symbols():
    with pytest.raises(ValueError, match="required_symbols"):
        load_dataset(make_upload([{"prompt": "Write code", "expected_answer": "", "evaluation_type": "python_static"}]))


def test_dataset_accepts_pipe_delimited_csv_fields():
    payload = b"id,prompt,expected_answer,evaluation_type,rubric_keywords\n1,Explain,water cycle,rubric,evaporation|condensation\n"
    cases = load_dataset(make_upload(payload, "cases.csv"))
    assert cases[0].rubric_keywords == ["evaporation", "condensation"]


def test_dataset_rejects_non_string_keyword_values():
    rows = [{"prompt": "Explain", "expected_answer": "", "evaluation_type": "rubric", "rubric_keywords": [1, 2]}]
    with pytest.raises(ValueError, match="non-empty strings"):
        load_dataset(make_upload(rows))


def test_summary_reports_mean_score_separately_from_pass_rate():
    rows = [
        {"model": "A", "model_version": "1", "score": 0.5, "passed": False, "latency_ms": 5, "error": ""},
        {"model": "A", "model_version": "1", "score": 1.0, "passed": True, "latency_ms": 7, "error": ""},
    ]
    result = summarize(rows)[0]
    assert result["Mean score (%)"] == 75.0
    assert result["Pass rate (%)"] == 50.0


def test_run_evaluation_records_evaluation_type_and_model_id():
    from app.evaluator import DemoModel, run_evaluation
    case = TestCase("1", "Math", "Easy", "2+2?", "4")
    result = run_evaluation([case], [DemoModel("Demo-Accurate")], "test", "v1")[0]
    assert result["evaluation_type"] == "exact_match"
    assert result["model_id"] == "Demo-Accurate"
    assert result["passed"] is True


def test_published_huggingface_benchmark_loads_as_12_valid_cases():
    benchmark_path = Path(__file__).resolve().parents[1] / "data" / "huggingface_benchmark.json"
    cases = load_dataset(make_upload(benchmark_path.read_bytes()))
    assert len(cases) == 12
    assert len({case.id for case in cases}) == 12
    assert {case.category for case in cases} >= {"Mathematics", "Science", "Programming", "Reasoning", "Writing"}
