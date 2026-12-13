import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.evaluator import TestCase, score_response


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
