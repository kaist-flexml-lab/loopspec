import json
import logging
import time
from collections import Counter
from typing import Any

logger = logging.getLogger(__name__)


def load() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.process_batch_result", _time_batch_result, HookType.AROUND
    )


def _time_batch_result(original, scheduler: Any, batch: Any, result: Any) -> Any:
    alive = [not (req.finished() or req.is_retracted) for req in batch.reqs]
    output = original(scheduler, batch, result)

    now = time.perf_counter()
    outcomes = getattr(result, "loopspec_outcomes", None)
    if outcomes is not None:
        for req, live, code in zip(batch.reqs, alive, outcomes.tolist()):
            if live:
                req.__dict__.setdefault("_loopspec_outcomes", bytearray()).append(code)

    for req in batch.reqs:
        if req.output_ids and getattr(req, "_generation_decode_started_at", None) is None:
            req._generation_decode_started_at = now
        if req.finished():
            _log_decode_metrics(req, now)

    return output


def _log_decode_metrics(req: Any, finished_at: float) -> None:
    from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX

    if req.rid.startswith(HEALTH_CHECK_RID_PREFIX) or getattr(req, "_generation_metrics_logged", False):
        return
    req._generation_metrics_logged = True

    started_at = getattr(req, "_generation_decode_started_at", None)
    if started_at is None:
        tokens, seconds = 0, 0.0
    else:
        tokens, seconds = len(req.output_ids_through_stop) - 1, finished_at - started_at
    metrics = {"decode_seconds": seconds, "decode_tokens": tokens}

    history = getattr(req, "_loopspec_outcomes", None)
    if history is not None:
        metrics.update(_outcome_metrics(history, len(req.output_ids_through_stop) - 1))

    logger.info("generation_metrics %s", json.dumps(metrics, separators=(",", ":"), sort_keys=True))


def _outcome_metrics(history: bytearray, decode_tokens: int) -> dict[str, int]:
    from plugins.loopspec.kernels import (
        OUTCOME_IDLE,
        OUTCOME_WAIT,
        OUTCOME_FIRST,
        OUTCOME_FIRST_GATED,
        OUTCOME_SECOND_ACCEPT,
        OUTCOME_SECOND_REJECT,
    )

    counts = Counter([code for code in history if code > OUTCOME_WAIT.value][: max(decode_tokens, 0)])
    return {
        "pipeline_cycles": sum(code != OUTCOME_IDLE.value for code in history),
        "first_accept": counts[OUTCOME_FIRST.value] + counts[OUTCOME_FIRST_GATED.value],
        "first_accept_gated": counts[OUTCOME_FIRST_GATED.value],
        "second_accept": counts[OUTCOME_SECOND_ACCEPT.value],
        "second_reject": counts[OUTCOME_SECOND_REJECT.value],
    }
