import json
import logging
import re

from . import is_loopspec


def _update_finish_state(original, self, new_accepted_len: int = 1):
    if new_accepted_len == 0:
        if not self.finished() and self.to_finish:
            self.finished_reason = self.to_finish
            self.to_finish = None
        return None
    return original(self, new_accepted_len)


def _update_histogram(original, self, num_correct_drafts: int):
    first_accept = self.__dict__.pop("_loopspec_first_accept", None)
    if first_accept is None:
        return original(self, num_correct_drafts)
    if num_correct_drafts < 0:
        return None
    return original(self, first_accept)


def _spec_metrics(original, self, meta_info, recv_obj, i):
    original(self, meta_info, recv_obj, i)
    if "spec_num_proposed_drafts" in meta_info and is_loopspec(self.server_args.speculative_algorithm):
        proposed = sum(recv_obj.spec_correct_drafts_histogram[i] or ())
        meta_info["spec_num_proposed_drafts"] = meta_info["spec_proposed_drafts"] = proposed
        meta_info["spec_accept_rate"] = meta_info["spec_num_correct_drafts"] / proposed if proposed else 0.0


class _AcceptRateFilter(logging.Filter):
    rate = None

    def filter(self, record):
        if self.rate is not None and isinstance(record.msg, str) and "accept rate: " in record.msg:
            record.msg = re.sub(r"accept rate: -?[0-9.]+", f"accept rate: {self.rate:.2f}", record.msg)
        return True


_accept_rate_filter = _AcceptRateFilter()


def _decode_stats(original, self, *args, **kwargs):
    verified = self.__dict__.get("_loopspec_first_verified", 0)
    if not verified:
        return original(self, *args, **kwargs)
    from sglang.srt.managers.scheduler_components import metrics_reporter

    if _accept_rate_filter not in metrics_reporter.logger.filters:
        metrics_reporter.logger.addFilter(_accept_rate_filter)
    rate = self._loopspec_first_accepted / verified
    _accept_rate_filter.rate = rate
    try:
        output = original(self, *args, **kwargs)
    finally:
        _accept_rate_filter.rate = None
    if self.spec_num_forward_ct == 0:
        if self.current_scheduler_metrics_enabled:
            self.stats.spec_accept_rate = rate
        self._loopspec_first_accepted = self._loopspec_first_verified = 0
    return output


def _stream_accept(original, self, *, req):
    if not req.finished() and req.send_token_offset >= len(req.output_ids) > 0:
        return None
    return original(self, req=req)


def _reject_unsupported(original, self, req, *args, **kwargs):
    if is_loopspec(self.server_args.speculative_algorithm):
        params = req.sampling_params
        unsupported = [
            name
            for name, used in (
                ("return_logprob", req.return_logprob),
                ("regex", params.regex is not None),
                ("json_schema", params.json_schema is not None),
                ("ebnf", params.ebnf is not None),
                ("structural_tag", params.structural_tag is not None),
                ("frequency_penalty", params.frequency_penalty != 0.0),
                ("presence_penalty", params.presence_penalty != 0.0),
                ("repetition_penalty", params.repetition_penalty != 1.0),
                ("min_new_tokens", params.min_new_tokens > 0),
                ("logit_bias", bool(params.logit_bias)),
                ("custom_logit_processor", req.custom_logit_processor is not None),
            )
            if used
        ]
        if unsupported:
            req.set_finish_with_abort(f"LoopSpec speculative decoding does not support {', '.join(unsupported)}")
    return original(self, req, *args, **kwargs)


def _cache_commit_len(original, self):
    length = original(self)
    from sglang.srt.server_args import get_global_server_args

    if is_loopspec(get_global_server_args().speculative_algorithm):
        length = min(length, len(self.origin_input_ids) + max(len(self.output_ids) - 1, 0))
    return length


def _count_outcomes(original, self, batch, result):
    from .kernels import OUTCOME_FIRST, OUTCOME_FIRST_GATED, OUTCOME_WAIT

    outcomes = getattr(result, "loopspec_outcomes", None)
    if outcomes is None:
        return original(self, batch, result)
    if result.copy_done is not None:
        result.copy_done.synchronize()
    accepted = committed = 0
    for req, code in zip(batch.reqs, outcomes.tolist()):
        if req.finished() or req.is_retracted:
            continue
        first, commit = int(code in (OUTCOME_FIRST.value, OUTCOME_FIRST_GATED.value)), int(code > OUTCOME_WAIT.value)
        req._loopspec_first_accept = first
        req.spec_num_correct_drafts += first + 1 - commit
        accepted += first
        committed += commit
    reporter = self.metrics_reporter
    reporter._loopspec_first_accepted = getattr(reporter, "_loopspec_first_accepted", 0) + accepted
    reporter._loopspec_first_verified = getattr(reporter, "_loopspec_first_verified", 0) + committed
    return original(self, batch, result)


def _req_to_token_headroom(original, server_args):
    extra = original(server_args)
    if is_loopspec(server_args.speculative_algorithm):
        extra = max(extra, 2 * server_args.speculative_num_draft_tokens)
    return extra


def _add_cli_args(original, parser):
    original(parser)
    parser.add_argument(
        "--first-depth",
        type=int,
        default=1,
        help="LoopSpec d1: recurrent depth of the first proposal q1; must divide R",
    )
    parser.add_argument(
        "--second-depth",
        type=int,
        help="LoopSpec d2: optional recurrent depth of the second proposal q2; a multiple of d1 with d1 < d2 < R",
    )


def _from_cli_args(original, cls, args):
    if not is_loopspec(args.speculative_algorithm):
        return original(cls, args)
    from types import SimpleNamespace

    from transformers import PreTrainedConfig

    from ..recurrent_models.configs import recurrence_count
    from .schedule import Schedule

    config_dict, _ = PreTrainedConfig.get_config_dict(
        args.model_path,
        cache_dir=args.download_dir,
        revision=args.revision,
    )
    config_dict.update(json.loads(args.json_model_override_args or "{}"))
    schedule = Schedule(recurrence_count(SimpleNamespace(**config_dict)), args.first_depth, args.second_depth)
    args.speculative_num_draft_tokens = schedule.kv_reserve_draft_tokens
    args.disable_decode_cuda_graph = True
    server_args = original(cls, args)
    server_args.recurrent_first_depth = args.first_depth
    server_args.recurrent_second_depth = args.second_depth
    server_args.recurrent_readout_stages = schedule.endpoint_stages
    return server_args


HOOKS = {
    "sglang.srt.server_args.ServerArgs.add_cli_args": _add_cli_args,
    "sglang.srt.server_args.ServerArgs.from_cli_args": _from_cli_args,
    "sglang.srt.model_executor.model_runner_kv_cache_mixin.get_req_to_token_extra_context_len": _req_to_token_headroom,
    "sglang.srt.managers.scheduler.Scheduler._add_request_to_queue": _reject_unsupported,
    "sglang.srt.managers.schedule_batch.Req.update_finish_state": _update_finish_state,
    "sglang.srt.managers.schedule_batch.Req.update_spec_correct_drafts_histogram": _update_histogram,
    "sglang.srt.managers.schedule_batch.Req._cache_commit_len": _cache_commit_len,
    "sglang.srt.managers.scheduler_components.output_streamer._GenerationStreamAccumulator.accept": _stream_accept,
    "sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_decode": _count_outcomes,
    "sglang.srt.managers.tokenizer_manager.TokenizerManager._calculate_spec_decoding_metrics": _spec_metrics,
    "sglang.srt.managers.scheduler_components.metrics_reporter.SchedulerMetricsReporter.report_decode_stats": _decode_stats,
}
