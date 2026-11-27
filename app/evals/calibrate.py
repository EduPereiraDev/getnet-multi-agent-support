"""Judge calibration against human labels (REQ-25).

`python -m app.evals.calibrate [--out PATH] [--items PATH]` runs the LLM judge over
`tests/evals/judge_calibration.yaml`, compares its pass/fail with the human labels and reports
accuracy, Cohen's kappa and the confusion matrix. The judge is accepted as a gate only if
kappa >= 0.6. Judge errors count as disagreements (conservative).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from app.config import ROOT_DIR
from app.evals.judge import LLMJudge, has_credential, prompt_fingerprint

CALIBRATION_PATH = ROOT_DIR / "tests" / "evals" / "judge_calibration.yaml"
REPORTS_DIR = ROOT_DIR / "reports"
KAPPA_THRESHOLD = 0.6


def load_items(path: Path = CALIBRATION_PATH) -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def confusion(human: list[bool], judge: list[bool]) -> dict[str, int]:
    """Confusion matrix with `pass` as the positive class."""
    pairs = list(zip(human, judge, strict=True))
    return {
        "tp": sum(h and j for h, j in pairs),
        "fp": sum((not h) and j for h, j in pairs),
        "fn": sum(h and not j for h, j in pairs),
        "tn": sum((not h) and not j for h, j in pairs),
    }


def cohen_kappa(cm: dict[str, int]) -> float:
    n = sum(cm.values())
    if n == 0:
        return 0.0
    po = (cm["tp"] + cm["tn"]) / n
    pe = ((cm["tp"] + cm["fp"]) * (cm["tp"] + cm["fn"]) + (cm["fn"] + cm["tn"]) * (cm["fp"] + cm["tn"])) / n**2
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return round((po - pe) / (1 - pe), 3)


def run_calibration(judge: Any = None, items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    judge = judge or LLMJudge()
    items = items if items is not None else load_items()
    rows, human, predicted = [], [], []
    for item in items:
        label = item["human_label"] == "pass"
        row: dict[str, Any] = {"id": item["id"], "human_label": item["human_label"]}
        try:
            verdict = judge.judge(item["question"], item["answer"], item.get("reference", {}))
            pred = verdict.passed
            row.update(judge_label="pass" if pred else "fail", verdict=verdict.model_dump())
        except Exception as exc:  # noqa: BLE001 - a judge failure is data, never a crash
            pred = not label  # conservative: an error is a disagreement
            row.update(judge_label="error", judge_error=repr(exc)[:300])
        row["agree"] = pred == label
        rows.append(row)
        human.append(label)
        predicted.append(pred)
    cm = confusion(human, predicted)
    kappa = cohen_kappa(cm)
    return {
        "n": len(items),
        "accuracy": round(sum(r["agree"] for r in rows) / len(rows), 3) if rows else 0.0,
        "kappa": kappa,
        "kappa_threshold": KAPPA_THRESHOLD,
        "judge_accepted": kappa >= KAPPA_THRESHOLD,
        "confusion_matrix": cm,
        "judge_errors": sum(r["judge_label"] == "error" for r in rows),
        "judge_model": getattr(judge, "model", None),
        "judge_prompt_sha": prompt_fingerprint(),
        "disagreements": [r["id"] for r in rows if not r["agree"]],
        "items": rows,
    }


def latest_calibration(reports_dir: Path | None = None) -> dict[str, Any] | None:
    """Most recent calibration report (filenames sort by timestamp), or None."""
    files = sorted((reports_dir or REPORTS_DIR).glob("judge-calibration-*.json"))
    if not files:
        return None
    data = json.loads(files[-1].read_text(encoding="utf-8"))
    return {
        "path": str(files[-1]),
        "kappa": data.get("kappa"),
        "judge_accepted": bool(data.get("judge_accepted")),
        "judge_model": data.get("judge_model"),
        "judge_prompt_sha": data.get("judge_prompt_sha"),
    }


def calibration_status(judge_model: str, reports_dir: Path | None = None) -> dict[str, Any]:
    """Whether the judge used now (model + prompt) has an accepted calibration on file."""
    latest = latest_calibration(reports_dir)
    if latest is None:
        return {"calibrated": False, "reason": "uncalibrated judge: no calibration report found"}
    if latest["judge_model"] != judge_model or latest["judge_prompt_sha"] != prompt_fingerprint():
        return {**latest, "calibrated": False,
                "reason": "uncalibrated judge: latest calibration used another judge model or prompt"}
    if not latest["judge_accepted"]:
        return {**latest, "calibrated": False, "reason": f"uncalibrated judge: kappa {latest['kappa']} < 0.6"}
    return {**latest, "calibrated": True, "reason": f"judge calibrated (kappa {latest['kappa']})"}


def write_report(report: dict[str, Any], out: Path | None = None) -> Path:
    path = out or REPORTS_DIR / f"judge-calibration-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main(argv: list[str] | None = None, judge: Any = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate the LLM judge against human labels.")
    parser.add_argument("--out", type=Path, default=None, help="report path (default reports/judge-calibration-<ts>.json)")
    parser.add_argument("--items", type=Path, default=CALIBRATION_PATH)
    args = parser.parse_args(argv)
    if judge is None and not has_credential():
        print("error: the judge needs an Anthropic credential (ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN).",
              file=sys.stderr)
        return 2
    report = run_calibration(judge, load_items(args.items))
    path = write_report(report, args.out)
    summary = {k: report[k] for k in ("n", "accuracy", "kappa", "judge_accepted", "confusion_matrix",
                                      "judge_errors", "judge_model", "disagreements")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"report: {path}")
    return 0 if report["judge_accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
