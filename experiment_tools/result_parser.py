#!/usr/bin/env -S uv run --locked
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

METRIC_PRIORITY = (
    "math_verify",
    "exact_match,flexible-extract",
    "exact_match,strict-match",
    "exact_match",
    "pass@1",
    "pass_at_1",
    "acc_norm",
    "acc",
    "f1",
)
METRICS_RE = re.compile(r"generation_metrics\s+(\{.*\})$")
SCHEDULE_RE = re.compile(r"LoopSpec: R=(\d+) d1=(\d+) d2=(\d+|None) ")
LOOPSPEC_FIELDS = ("pipeline_cycles", "first_accept", "second_accept", "second_reject")


class ParseError(ValueError):
    pass


def result_layout(directory: Path) -> tuple[str, str, str, str, str | None] | None:
    match = re.fullmatch(r"(?:baseline|d(\d+)(?:-(\d+))?)_(.+?)(?:_r(\d+))?", directory.name)
    if match is None:
        return None
    first, second, sampling, recurrences = match.groups()
    decoding = "greedy" if sampling == "greedy" else "sampling"
    return first or "—", second or "—", decoding, sampling, recurrences


def sampling_label(sampling: str) -> str:
    if sampling == "greedy":
        return "greedy"
    match = re.fullmatch(r"t([^_]+)_p(.+)", sampling)
    if match is not None:
        temperature, top_p = match.groups()
        return f"sampling ({temperature}, {top_p})"
    return f"sampling ({sampling})"


def number(value: Any, digits: int = 2) -> str:
    if (
        value is None
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return "—"
    return f"{value:.{digits}f}"


def percent(value: Any) -> str:
    if (
        value is None
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return "—"
    return f"{100 * value:.2f}%"


class GenerationMetrics(list[dict[str, Any]]):
    @staticmethod
    def _valid(metric: Any) -> bool:
        if not isinstance(metric, dict):
            return False
        tokens, seconds = metric.get("decode_tokens"), metric.get("decode_seconds")
        if not (
            type(tokens) is int
            and tokens >= 0
            and type(seconds) in (int, float)
            and math.isfinite(seconds)
            and seconds >= 0
        ):
            return False
        values = [metric.get(name) for name in LOOPSPEC_FIELDS]
        if all(value is None for value in values):
            return True
        return (
            all(type(value) is int and value >= 0 for value in values)
            and metric["first_accept"] <= tokens
            and metric["second_accept"] + metric["second_reject"] <= tokens - metric["first_accept"]
        )

    @classmethod
    def from_log(cls, log: Path) -> GenerationMetrics:
        metrics = cls()
        lines = [line for line in log.read_text(errors="replace").splitlines() if "generation_metrics" in line]
        for line in lines[1:]:
            match = METRICS_RE.search(line)
            value = json.loads(match.group(1)) if match else None
            if not cls._valid(value):
                raise ParseError(f"{log}: invalid generation metrics: {line}")
            metrics.append(value)
        return metrics

    def total(self, name: str) -> float:
        return sum(
            value
            for metric in self
            if (
                isinstance((value := metric.get(name)), (int, float))
                and not isinstance(value, bool)
            )
        )

    def cycle_metric(self, first_depth: int, second_depth: int, full_depth: int) -> int:
        tokens = int(self.total("decode_tokens"))
        first_rejected = tokens - int(self.total("first_accept"))
        final_rejected = first_rejected - int(self.total("second_accept"))
        return (
            tokens * first_depth
            + first_rejected * (second_depth - first_depth)
            + final_rejected * (full_depth - second_depth)
        )

    def cycle_accept_length(self, first_depth: int, second_depth: int, full_depth: int) -> float | None:
        cycles = self.cycle_metric(first_depth, second_depth, full_depth)
        if cycles <= 0:
            return None
        return full_depth * self.total("decode_tokens") / cycles

    def summary(self) -> dict[str, str]:
        tokens = self.total("decode_tokens")
        seconds = self.total("decode_seconds")
        first_accepted = self.total("first_accept")
        second_accepted = self.total("second_accept")
        second_rejected = self.total("second_reject")
        first_rejected = tokens - first_accepted
        second_skipped = first_rejected - second_accepted - second_rejected
        loopspec = any("first_accept" in metric for metric in self)
        ratio = lambda part, whole: percent(part / whole if loopspec and whole else None)
        return {
            "tok_s": number(tokens / seconds if seconds else None),
            "first_rejection": ratio(first_rejected, tokens),
            "second_skip": ratio(second_skipped, first_rejected),
            "second_acceptance": ratio(second_accepted, first_rejected),
            "second_rejection": ratio(second_rejected, first_rejected),
            "final_rejection": ratio(second_skipped + second_rejected, tokens),
            "accept_len": "—",
        }


def primary_metric(values: dict[str, Any]) -> tuple[str, Any] | None:
    numeric = {
        key: value
        for key, value in values.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and key not in ("sample_len", "sample_count")
        and "_stderr" not in key
    }
    for preferred in METRIC_PRIORITY:
        for key, value in numeric.items():
            if key == preferred or key.split(",", 1)[0] == preferred:
                return key, value
    return None


def task_summaries(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    results = payload.get("results", {})
    groups = payload.get("groups", {})
    group_subtasks = payload.get("group_subtasks", {})
    if not isinstance(results, dict):
        results = {}
    if not isinstance(groups, dict):
        groups = {}
    if not isinstance(group_subtasks, dict):
        group_subtasks = {}

    summaries = [
        (task, values)
        for task, values in groups.items()
        if isinstance(values, dict)
    ]
    group_names = set(groups)
    subtasks = {
        task
        for children in group_subtasks.values()
        if isinstance(children, list)
        for task in children
    }
    summaries.extend(
        (task, values)
        for task, values in results.items()
        if (
            task not in subtasks
            and task not in group_names
            and isinstance(values, dict)
        )
    )
    return summaries


def aggregate_metric(
    summaries: list[tuple[str, dict[str, Any]]],
    result: Path,
) -> tuple[float, int]:
    selected: list[tuple[str, float, int]] = []
    for _, values in summaries:
        metric = primary_metric(values)
        if metric is None:
            continue
        key, score = metric
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            continue
        sample_len = values.get("sample_len")
        weight = (
            int(sample_len)
            if (
                isinstance(sample_len, (int, float))
                and not isinstance(sample_len, bool)
                and sample_len > 0
            )
            else 1
        )
        selected.append((key, float(score), weight))

    if not selected:
        raise ParseError(f"{result}: no supported metric")
    metric_keys = {key for key, _, _ in selected}
    if len(metric_keys) != 1:
        details = ", ".join(sorted(metric_keys))
        raise ParseError(
            f"{result}: task summaries use incompatible primary metrics: "
            f"{details}"
        )
    total_samples = sum(weight for _, _, weight in selected)
    score = sum(value * weight for _, value, weight in selected) / total_samples
    return score, total_samples


def matching_server_log(result: Path) -> Path:
    marker = f"pipelined_result={result.name}"
    runs = [
        log.stem.removeprefix("lm_eval_")
        for log in result.parent.glob("lm_eval_*.log")
        if marker in log.read_text(errors="replace")
    ]
    if len(runs) != 1:
        raise ParseError(f"{result}: expected one lm-eval log with {marker}, found {len(runs)}")
    server_log = result.with_name(f"server_{runs[0]}.log")
    if not server_log.is_file():
        raise ParseError(f"{result}: missing {server_log.name}")
    return server_log


def result_concurrency(payload: dict[str, Any]) -> int | None:
    config = payload.get("config", {})
    config = config if isinstance(config, dict) else {}
    model_args = config.get("model_args", {})
    model_args = model_args if isinstance(model_args, dict) else {}
    value = model_args.get("num_concurrent")
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and int(value) == value
    ):
        return int(value)
    return None


def loopspec_depths(server_log: Path) -> tuple[int, int, int] | None:
    match = SCHEDULE_RE.search(server_log.read_text(errors="replace"))
    if match is None:
        return None
    full, first, second = match.groups()
    return int(first), int(full) if second == "None" else int(second), int(full)


def parse_results(result: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(result.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    summaries = task_summaries(payload)
    if not summaries:
        return []
    layout = result_layout(result.parent)
    if layout is None:
        return []
    first, second, decoding, sampling, recurrences = layout
    score, samples = aggregate_metric(summaries, result)
    server_log = matching_server_log(result)
    metrics = GenerationMetrics.from_log(server_log)
    if len(metrics) != samples:
        raise ParseError(f"{server_log}: expected {samples} generations, found {len(metrics)}")
    speed = metrics.summary()
    depths = loopspec_depths(server_log)
    named = None if first == "—" else (int(first), None if second == "—" else int(second))
    ran = None if depths is None else (depths[0], None if depths[1] == depths[2] else depths[1])
    if named != ran:
        raise ParseError(f"{result}: directory names d1/d2 {named} but {server_log.name} ran {ran}")
    if depths is not None:
        speed["accept_len"] = number(metrics.cycle_accept_length(*depths))
    return [
        {
            "source": result,
            "model": result.parent.parent.parent.name + ("" if recurrences is None else f" (R={recurrences})"),
            "benchmark": result.parent.parent.name,
            "first": first,
            "second": second,
            "decoding": decoding,
            "sampling": sampling,
            "sampling_label": sampling_label(sampling),
            "samples": samples,
            "score": percent(score),
            "num_concurrent": result_concurrency(payload),
            **speed,
        }
    ]
