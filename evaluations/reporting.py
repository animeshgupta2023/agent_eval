import csv
import hashlib
import json
import platform
import re
from collections import defaultdict
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Iterator, Mapping, TypedDict
from uuid import uuid4

from deepeval.evaluate.types import EvaluationResult
from deepeval.dataset import Golden
from deepeval.test_run import MetricData


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
SUMMARY_PATH = RESULTS_DIR / "summary.csv"


class MetricRecord(TypedDict):
    name: str
    score: float | None
    threshold: float | None
    success: bool | None
    reason: str | None
    error: str | None
    evaluation_model: str | None
    evaluation_cost: float | None
    input_tokens: int | None
    output_tokens: int | None


class CaseRecord(TypedDict):
    part: str
    case_number: int
    metrics: list[MetricRecord]


class MetricSummary(TypedDict):
    metric: str
    cases_evaluated: int
    cases_with_outcome: int
    passed_cases: int
    failed_cases: int
    pass_rate: float | None
    average_score: float | None
    thresholds: list[float]
    total_evaluation_cost: float | None
    error_cases: int


def get_agent_model() -> object:
    return import_module("agent").model


def consume_evaluation_iterator(
    iterator: Iterator[Golden],
    on_golden: Callable[[Golden], None],
) -> EvaluationResult:
    while True:
        try:
            golden = next(iterator)
        except StopIteration as stopped:
            if not isinstance(stopped.value, EvaluationResult):
                raise RuntimeError(
                    "DeepEval's evaluation iterator finished without returning results."
                )
            return stopped.value
        on_golden(golden)


def _model_name(model: object) -> str:
    get_model_name = getattr(model, "get_model_name", None)
    if callable(get_model_name):
        return str(get_model_name())

    model_name = getattr(model, "model", None)
    if isinstance(model_name, str):
        return model_name
    return type(model).__name__


def _source_hashes() -> dict[str, str]:
    source_paths = [
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
        *sorted((ROOT / "agent").glob("*.py")),
        *sorted((ROOT / "evaluations").glob("*.py")),
    ]
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
        if path.is_file()
    }


def _metric_record(metric_data: MetricData) -> MetricRecord:
    return {
        "name": metric_data.name,
        "score": metric_data.score,
        "threshold": metric_data.threshold,
        "success": metric_data.success,
        "reason": metric_data.reason,
        "error": metric_data.error,
        "evaluation_model": metric_data.evaluation_model,
        "evaluation_cost": metric_data.evaluation_cost,
        "input_tokens": metric_data.input_tokens,
        "output_tokens": metric_data.output_tokens,
    }


def _summarize_metrics(
    cases: list[CaseRecord],
) -> list[MetricSummary]:
    grouped: dict[str, list[MetricRecord]] = defaultdict(list)
    for case in cases:
        for metric in case["metrics"]:
            grouped[metric["name"]].append(metric)

    summaries: list[MetricSummary] = []
    for name, metrics in sorted(grouped.items()):
        outcomes = [
            metric["success"]
            for metric in metrics
            if metric["success"] is not None
        ]
        scores = [
            metric["score"]
            for metric in metrics
            if metric["score"] is not None
        ]
        thresholds = sorted({
            metric["threshold"]
            for metric in metrics
            if metric["threshold"] is not None
        })
        costs = [
            metric["evaluation_cost"]
            for metric in metrics
            if metric["evaluation_cost"] is not None
        ]
        summaries.append(
            {
                "metric": name,
                "cases_evaluated": len(metrics),
                "cases_with_outcome": len(outcomes),
                "passed_cases": sum(outcomes),
                "failed_cases": len(outcomes) - sum(outcomes),
                "pass_rate": round(sum(outcomes) / len(outcomes), 4) if outcomes else None,
                "average_score": round(sum(scores) / len(scores), 4) if scores else None,
                "thresholds": thresholds,
                "total_evaluation_cost": round(sum(costs), 8) if costs else None,
                "error_cases": sum(metric["error"] is not None for metric in metrics),
            }
        )
    return summaries


def save_evaluation_report(
    *,
    evaluation_name: str,
    results: Mapping[str, EvaluationResult],
    dataset_size: int,
    agent_model: object,
    evaluator_model: object,
) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", evaluation_name):
        raise ValueError(f"Invalid evaluation name: {evaluation_name!r}")

    completed_time = datetime.now(timezone.utc)
    completed_at = completed_time.isoformat(timespec="seconds")
    run_id = f"{completed_time:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    cases: list[CaseRecord] = []
    deep_eval_runs = []

    for part, result in results.items():
        deep_eval_runs.append(
            {
                "part": part,
                "test_run_id": result.test_run_id,
                "confident_link": result.confident_link,
            }
        )
        for fallback_index, test_result in enumerate(result.test_results, start=1):
            cases.append(
                {
                    "part": part,
                    "case_number": (
                        test_result.index + 1
                        if test_result.index is not None
                        else fallback_index
                    ),
                    "metrics": [
                        _metric_record(metric)
                        for metric in (test_result.metrics_data or [])
                    ],
                }
            )

    metric_summaries = _summarize_metrics(cases)
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "evaluation_name": evaluation_name,
        "completed_at_utc": completed_at,
        "dataset_case_count": dataset_size,
        "models": {
            "agent": _model_name(agent_model),
            "evaluator": _model_name(evaluator_model),
        },
        "environment": {
            "python_version": platform.python_version(),
            "deepeval_version": version("deepeval"),
        },
        "source_sha256": _source_hashes(),
        "deepeval_runs": deep_eval_runs,
        "metric_summaries": metric_summaries,
        "case_results": cases,
    }

    report_directory = RESULTS_DIR / evaluation_name
    report_directory.mkdir(parents=True, exist_ok=True)
    report_path = report_directory / f"{run_id}.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "run_id",
        "completed_at_utc",
        "evaluation_name",
        "metric",
        "dataset_case_count",
        "cases_evaluated",
        "cases_with_outcome",
        "passed_cases",
        "failed_cases",
        "pass_rate",
        "average_score",
        "thresholds",
        "total_evaluation_cost",
        "error_cases",
        "agent_model",
        "evaluator_model",
        "report_file",
    ]
    write_header = not SUMMARY_PATH.exists() or SUMMARY_PATH.stat().st_size == 0
    with SUMMARY_PATH.open("a", encoding="utf-8", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=columns)
        if write_header:
            writer.writeheader()
        for summary in metric_summaries:
            writer.writerow(
                {
                    "run_id": run_id,
                    "completed_at_utc": completed_at,
                    "evaluation_name": evaluation_name,
                    "dataset_case_count": dataset_size,
                    "agent_model": report["models"]["agent"],
                    "evaluator_model": report["models"]["evaluator"],
                    "report_file": str(report_path.relative_to(RESULTS_DIR)),
                    **summary,
                    "thresholds": json.dumps(summary["thresholds"]),
                }
            )

    for summary in metric_summaries:
        if summary["error_cases"]:
            print(
                f"Warning: {summary['metric']} had errors in "
                f"{summary['error_cases']} case(s); see the detailed report."
            )
    print(f"Detailed evaluation report saved to {report_path}")
    print(f"Evaluation summary updated at {SUMMARY_PATH}")
    return report_path
