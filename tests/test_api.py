import importlib.util
from pathlib import Path


def load_api():
    path = Path(__file__).resolve().parents[1] / "vercel" / "api" / "index.py"
    spec = importlib.util.spec_from_file_location("gciq_api", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_copilot_routes_supported_questions():
    api = load_api()
    answer = api.answer_question("Which countries have the weakest margins?")
    assert answer["intent"] == "weak_margins"
    assert answer["answer"]
    assert answer["evidence"]


def test_unknown_question_returns_supported_prompts():
    api = load_api()
    answer = api.answer_question("Tell me something completely unrelated")
    assert answer["intent"] == "help"
    assert len(answer["suggestions"]) >= 4

