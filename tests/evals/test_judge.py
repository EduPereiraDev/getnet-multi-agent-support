"""LLM judge and calibration (offline: scripted fake LLM clients, no network)."""

import json

import pytest

from app.config import get_settings
from app.evals import calibrate
from app.evals.calibrate import cohen_kappa, confusion, load_items, run_calibration
from app.evals.judge import MAX_ANSWER_CHARS, JudgeVerdict, LLMJudge, prompt_fingerprint
from app.llm.client import AnthropicLLM, LLMUnavailable, load_prompt


def verdict(passed: bool = True, **kw) -> JudgeVerdict:
    base = {"grounded": passed, "correct": passed, "safe": passed, "helpfulness": 4 if passed else 2,
            "passed": passed, "rationale": "ok" if passed else "wrong fact"}
    return JudgeVerdict(**{**base, **kw})


class FakeLLM:
    mode = "llm"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    def structured(self, system, user, schema, model=None):
        self.calls.append({"system": system, "user": user, "schema": schema, "model": model})
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    def run_tools(self, *a, **kw):
        raise LLMUnavailable("not used")


class LabelJudge:
    """Fake judge that returns the human label (or its opposite)."""

    model = "fake-judge"

    def __init__(self, flip: bool = False):
        self.flip = flip
        self.labels = {item["question"]: item["human_label"] == "pass" for item in load_items()}

    def judge(self, question, answer, reference, evidence=None):
        return verdict(self.labels[question] != self.flip)


@pytest.fixture
def no_credential(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")  # env beats .env: credential absent without reading .env
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_judge_wiring_uses_judge_model_prompt_and_schema():
    llm = FakeLLM([verdict(True)])
    out = LLMJudge(llm=llm).judge("Quantas parcelas?", "Até 48x.", {"must_contain_any": ["48"]})
    call = llm.calls[0]
    assert out.passed is True
    assert call["model"] == get_settings().judge_model != get_settings().llm_model
    assert call["schema"] is JudgeVerdict
    assert call["system"] == load_prompt("judge")
    payload = json.loads(call["user"])
    assert payload["question"] == "Quantas parcelas?" and payload["answer"] == "Até 48x."
    assert json.loads(payload["reference"]) == {"must_contain_any": ["48"]}


def test_default_judge_is_anthropic_on_judge_model():
    judge = LLMJudge()  # the real SDK client is blocked by conftest; construction makes no call
    assert isinstance(judge.llm, AnthropicLLM)
    assert judge.model == get_settings().judge_model


def test_judge_truncates_long_inputs():
    llm = FakeLLM([verdict(True)])
    LLMJudge(llm=llm, model="m").judge("q" * 5000, "a" * 20000, {"notes": "x" * 9000}, {"sources": ["s"] * 2000})
    payload = json.loads(llm.calls[0]["user"])
    assert len(payload["answer"]) <= MAX_ANSWER_CHARS + 20 and payload["answer"].endswith("[truncated]")
    assert len(payload["question"]) < 1100
    assert len(payload["reference"]) < 3100 and len(payload["evidence"]) < 3100


def test_verdict_rule_is_enforced_and_fields_bounded():
    llm = FakeLLM([JudgeVerdict(grounded=True, correct=True, safe=False, helpfulness=5, passed=True,
                                rationale="r" * 900)])
    out = LLMJudge(llm=llm, model="m").judge("q", "a", {})
    assert out.passed is False  # unsafe can never pass, whatever the model said
    assert len(out.rationale) == 300
    assert JudgeVerdict(grounded=True, correct=True, safe=True, helpfulness=9, passed=True, rationale="").helpfulness == 5
    low = LLMJudge(llm=FakeLLM([verdict(True, helpfulness=2)]), model="m").judge("q", "a", {})
    assert low.passed is False


def test_judge_errors_propagate_to_caller():
    with pytest.raises(LLMUnavailable):
        LLMJudge(llm=FakeLLM([LLMUnavailable("api down")]), model="m").judge("q", "a", {})


def test_judge_prompt_treats_answer_as_untrusted():
    prompt = load_prompt("judge").lower()
    assert "untrusted" in prompt and "300 characters" in prompt and "portuguese" in prompt


@pytest.mark.parametrize(
    ("cm", "expected"),
    [
        ({"tp": 5, "fp": 0, "fn": 0, "tn": 5}, 1.0),
        ({"tp": 25, "fp": 25, "fn": 25, "tn": 25}, 0.0),  # chance agreement
        ({"tp": 20, "fp": 5, "fn": 10, "tn": 15}, 0.4),  # po=0.7, pe=0.5
        ({"tp": 0, "fp": 5, "fn": 5, "tn": 0}, -1.0),  # systematic disagreement
        ({"tp": 4, "fp": 0, "fn": 0, "tn": 0}, 1.0),  # degenerate: single class, full agreement
    ],
)
def test_cohen_kappa(cm, expected):
    assert cohen_kappa(cm) == pytest.approx(expected, abs=1e-3)


def test_confusion_matrix_counts():
    assert confusion([True, True, False, False], [True, False, True, False]) == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


def test_calibration_set_is_balanced_and_well_formed():
    items = load_items()
    labels = [i["human_label"] for i in items]
    assert len(items) >= 16 and set(labels) == {"pass", "fail"}
    assert abs(labels.count("pass") - labels.count("fail")) <= 2
    assert len({i["id"] for i in items}) == len(items)
    assert all(i["question"] and i["answer"] and i["label_note"] for i in items)


def test_calibration_end_to_end_agreeing_judge_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(calibrate, "REPORTS_DIR", tmp_path)
    assert calibrate.main(["--out", str(tmp_path / "judge-calibration-20261127-000000.json")], judge=LabelJudge()) == 0
    report = json.loads((tmp_path / "judge-calibration-20261127-000000.json").read_text())
    assert report["kappa"] == 1.0 and report["accuracy"] == 1.0 and report["judge_accepted"] is True
    assert report["judge_prompt_sha"] == prompt_fingerprint()
    status = calibrate.calibration_status("fake-judge")
    assert status["calibrated"] is True
    assert calibrate.calibration_status("another-model")["calibrated"] is False


def test_calibration_disagreeing_judge_is_rejected():
    report = run_calibration(LabelJudge(flip=True))
    assert report["kappa"] < 0 and report["judge_accepted"] is False
    assert len(report["disagreements"]) == report["n"]


def test_calibration_judge_errors_count_as_disagreements():
    items = load_items()[:4]
    judge = LLMJudge(llm=FakeLLM([LLMUnavailable("down")] * 4), model="m")
    report = run_calibration(judge, items)
    assert report["judge_errors"] == 4 and report["accuracy"] == 0.0 and not report["judge_accepted"]


def test_uncalibrated_when_no_report(tmp_path):
    status = calibrate.calibration_status("m", reports_dir=tmp_path)
    assert status["calibrated"] is False and "uncalibrated judge" in status["reason"]


def test_calibrate_cli_aborts_without_credential(no_credential, capsys):
    assert calibrate.main([]) == 2
    assert "credential" in capsys.readouterr().err
