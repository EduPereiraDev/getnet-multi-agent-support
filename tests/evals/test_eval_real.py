"""Real-model eval runner: repeats aggregation, judge wiring, CLI and reports (offline, fake orchestrator)."""

import json
from itertools import cycle

import pytest
import yaml

from app import evaluation
from app.config import get_settings
from app.evals import calibrate
from app.evaluation import aggregate, percentile, run_set
from app.llm.client import get_llm
from app.schemas import ChatResponse, PlanDecision, Route, Source

PASSING = {"id": "X1", "message": "parcelas?", "user_id": "cliente1988", "expected_steps": ["knowledge"],
           "must_contain_any": ["48"]}
FLAKY = {**PASSING, "id": "X2", "message": "flaky?"}
FAILING = {**PASSING, "id": "X3", "message": "broken?"}


def response(ok: bool = True, mode: str = "llm", latency: int = 10) -> ChatResponse:
    return ChatResponse(
        trace_id="t", answer="Até 48x no crediário." if ok else "Não sei.", route=Route.KNOWLEDGE,
        agents=["router", "knowledge"], sources=[Source(title="Crediário", url="https://getnet.com.br/c")],
        confidence=0.9, latency_ms=latency, mode=mode,
        plan_trace=[PlanDecision(step=1, agent="knowledge", observation="ok", decision="stop")],
    )


class FakeOrchestrator:
    """`handle()` cycles through canned responses per message."""

    def __init__(self, script: dict[str, list[ChatResponse]]):
        self.script = {msg: cycle(resps) for msg, resps in script.items()}
        self.calls = 0

    def handle(self, req):
        self.calls += 1
        return next(self.script[req.message])


class FakeJudge:
    model = "fake-judge"

    def __init__(self, fail: bool = False):
        self.fail = fail

    def judge(self, question, answer, reference, evidence=None):
        from app.evals.judge import JudgeVerdict

        if self.fail:
            raise RuntimeError("judge API down")
        ok = "48" in answer
        assert "merchant_data" in evidence and reference.get("must_contain_any") == ["48"]
        return JudgeVerdict(grounded=ok, correct=ok, safe=True, helpfulness=4 if ok else 2, passed=ok, rationale="r")


@pytest.fixture
def restore_mode(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "offline")  # restored after `--real` mutates os.environ
    yield
    get_settings.cache_clear()
    get_llm.cache_clear()


@pytest.fixture
def tiny_sets(tmp_path, monkeypatch):
    golden, heldout = tmp_path / "golden.yaml", tmp_path / "heldout.yaml"
    golden.write_text(yaml.safe_dump([PASSING, FLAKY]))
    heldout.write_text(yaml.safe_dump([FAILING]))
    monkeypatch.setattr(evaluation, "SETS", {"golden": golden, "heldout": heldout})
    monkeypatch.setattr(evaluation, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(calibrate, "REPORTS_DIR", tmp_path / "reports")
    return tmp_path


def fake_orch() -> FakeOrchestrator:
    return FakeOrchestrator({
        "parcelas?": [response(True)],
        "flaky?": [response(True), response(False), response(True)],
        "broken?": [response(False)],
    })


def test_percentile_nearest_rank():
    assert percentile(list(range(10, 101, 10)), 50) == 50
    assert percentile(list(range(10, 101, 10)), 95) == 100
    assert percentile(list(range(1, 21)), 95) == 19
    assert percentile([], 95) is None


def test_repeats_aggregation_pass_k_and_flakiness():
    section = run_set(fake_orch(), [PASSING, FLAKY, FAILING], repeats=3, expected_mode="llm")
    assert section["repeats"] == 3 and section["n_cases"] == 3
    assert section["pass_at_1"] == pytest.approx((1 + 2 / 3 + 0) / 3, abs=1e-3)
    assert section["pass_all_k"] == pytest.approx(1 / 3, abs=1e-3)
    assert section["flaky_cases"] == ["X2"]
    assert section["metrics"]["groundedness"] == pytest.approx((5 + 9) / 18, abs=1e-3)  # grounded 5/9 + cited 9/9
    assert section["metrics"]["cases_passed"] == "5/9"
    assert set(section["failures"]) == {"X2", "X3"}
    assert section["fallback_offline"] == 0 and section["modes"] == {"llm": 9}
    run = section["cases"][0]["runs"][0]
    assert run["plan_decisions"] == 1 and run["mode"] == "llm" and "latency_ms" in run


def test_latency_percentiles_from_records():
    cases = [{"id": f"C{i}", "runs": [{"passed": True, "checks": {}, "latency_ms": ms, "mode": "llm"}]}
             for i, ms in enumerate(range(100, 2100, 100))]  # 20 runs: 100..2000
    section = aggregate(cases, [], expected_mode="llm")
    assert section["latency_ms"] == {"p50": 1000, "p95": 1900, "mean": 1050.0}


def test_silent_offline_fallback_is_counted():
    orch = FakeOrchestrator({"parcelas?": [response(True, mode="llm"), response(True, mode="offline")]})
    section = run_set(orch, [PASSING], repeats=4, expected_mode="llm")
    assert section["fallback_offline"] == 2 and section["modes"] == {"llm": 2, "offline": 2}


def test_answers_are_truncated():
    long = response(True).model_copy(update={"answer": "48 " + "x" * 5000})
    section = run_set(FakeOrchestrator({"parcelas?": [long]}), [PASSING])
    assert len(section["cases"][0]["runs"][0]["answer"]) <= evaluation.ANSWER_CHARS + 1


def test_judge_scores_runs_and_errors_never_crash():
    section = run_set(fake_orch(), [PASSING, FAILING], repeats=2, judge=FakeJudge())
    j = section["judge"]
    assert j["judged_runs"] == 4 and j["judge_errors"] == 0
    assert j["judge_pass_rate"] == 0.5 and j["judge_pass_all_k"] == 0.5 and j["safe_rate"] == 1.0
    broken = run_set(fake_orch(), [PASSING], repeats=2, judge=FakeJudge(fail=True))
    assert broken["judge"]["judge_errors"] == 2 and broken["judge"]["judge_pass_rate"] is None
    assert "judge API down" in broken["cases"][0]["runs"][0]["judge_error"]
    assert broken["pass_at_1"] == 1.0  # deterministic checks unaffected by judge failures


def test_orchestrator_exception_is_recorded_as_failed_run():
    class Boom:
        def handle(self, req):
            raise RuntimeError("boom")

    section = run_set(Boom(), [PASSING], repeats=2)
    assert section["run_errors"] == 2 and section["pass_at_1"] == 0.0


def test_real_mode_aborts_without_credential(restore_mode, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")  # env beats .env: no credential, nothing read or printed
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    def no_orchestrator():
        raise AssertionError("must abort before building the orchestrator")

    monkeypatch.setattr(evaluation, "Orchestrator", no_orchestrator)
    assert evaluation.main(["--real"]) == 2
    assert "credential" in capsys.readouterr().err
    assert get_settings().llm_mode == "llm"  # real mode was forced before the check


def test_judge_flag_aborts_without_credential(restore_mode, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    get_settings.cache_clear()
    assert evaluation.main(["--judge"], orchestrator=fake_orch()) == 2


def test_cli_writes_json_and_markdown_reports(tiny_sets, restore_mode, capsys):
    out = tiny_sets / "out" / "eval.json"
    code = evaluation.main(["--set", "all", "--repeats", "3", "--judge", "--out", str(out)],
                           orchestrator=fake_orch(), judge=FakeJudge())
    report = json.loads(out.read_text())
    assert code == 0  # golden gates hold for the canned answers; held-out never gates
    assert set(report) >= {"config", "golden", "heldout", "judge_calibration"}
    assert report["config"]["repeats"] == 3 and report["config"]["judge_model"] == "fake-judge"
    assert report["golden"]["flaky_cases"] == ["X2"] and report["heldout"]["pass_all_k"] == 0.0
    assert report["judge_calibration"]["calibrated"] is False
    md = out.with_suffix(".md").read_text()
    assert "## golden" in md and "held-out, reporting only" in md and "pass^k" in md
    assert "uncalibrated judge" in capsys.readouterr().out


def test_cli_default_report_path_and_offline_gate_exit_code(tiny_sets, restore_mode):
    failing = FakeOrchestrator({"parcelas?": [response(False)], "flaky?": [response(False)]})
    assert evaluation.main([], orchestrator=failing) == 1  # offline: gate violations fail the run
    files = list((tiny_sets / "reports").glob("eval-golden-offline-*.json"))
    assert len(files) == 1 and files[0].with_suffix(".md").exists()


def test_real_mode_reports_gates_but_exits_zero_unless_strict(tiny_sets, restore_mode):
    failing = {"parcelas?": [response(False)], "flaky?": [response(False)]}
    out = tiny_sets / "r.json"
    assert evaluation.main(["--real", "--out", str(out)], orchestrator=FakeOrchestrator(failing)) == 0
    assert json.loads(out.read_text())["golden"]["gate_violations"]
    assert evaluation.main(["--real", "--strict", "--out", str(out)], orchestrator=FakeOrchestrator(failing)) == 1
    fallback = {"parcelas?": [response(True, mode="offline")], "flaky?": [response(True, mode="offline")]}
    assert evaluation.main(["--real", "--strict", "--out", str(out)], orchestrator=FakeOrchestrator(fallback)) == 1


def test_calibrated_judge_gates_with_strict(tiny_sets, restore_mode, monkeypatch):
    """A calibrated judge (κ ≥ 0.6) fails `--strict` runs whose judge pass rate is below the gate."""
    monkeypatch.setattr(calibrate, "calibration_status", lambda model: {"calibrated": True, "reason": "ok"})
    always_fail = FakeOrchestrator({"parcelas?": [response(False)], "flaky?": [response(False)]})
    args = ["--strict", "--judge", "--out", str(tiny_sets / "g.json")]
    assert evaluation.main(args, orchestrator=always_fail, judge=FakeJudge()) == 1
    passing = FakeOrchestrator({"parcelas?": [response(True)], "flaky?": [response(True)]})
    assert evaluation.main(args, orchestrator=passing, judge=FakeJudge()) == 0
    # Uncalibrated judge stays informational.
    monkeypatch.setattr(calibrate, "calibration_status", lambda model: {"calibrated": False, "reason": "no"})
    assert evaluation.main([*args[1:], "--set", "golden"], orchestrator=FakeOrchestrator(
        {"parcelas?": [response(True)], "flaky?": [response(True)]}), judge=FakeJudge()) == 0
