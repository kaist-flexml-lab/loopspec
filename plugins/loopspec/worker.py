import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from ..recurrent_models.components import RecurrentState
from ..recurrent_models.configs import recurrence_count
from .kernels import (
    F_POS,
    FIELDS,
    GROUP_CORE,
    GROUP_POST,
    GROUP_PRE,
    R_KV,
    REQUEST_FIELDS,
    LaneKernels,
    LaneState,
    build_lane_rows,
)
from .layout import install_plane_layout
from .schedule import Schedule
from .sampling import sample_readouts
from .spec_input import LoopSpecDraftInput

logger = logging.getLogger(__name__)

GRAPH_MAX_ROWS = 256


def row_buckets(limit: int) -> list[int]:
    sizes = (
        list(range(1, 9))
        + list(range(10, 33, 2))
        + list(range(40, 65, 4))
        + list(range(72, 257, 8))
        + list(range(272, limit + 1, 16))
    )
    return [size for size in sizes if size <= limit]


class _RowsPool:
    def __init__(self, base: Any, table: torch.Tensor) -> None:
        self._base = base
        self.req_to_token = table
        self.size = table.shape[0] - 1

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _RunnerProxy:
    def __init__(self, runner: Any, rows_pool: _RowsPool) -> None:
        self._runner = runner
        self.req_to_token_pool = rows_pool

    def __getattr__(self, name: str) -> Any:
        return getattr(self._runner, name)


@dataclass
class _Role:
    name: str
    cap: int
    attention: bool
    size: int
    region: int
    device: torch.device
    backend: Any = None
    buckets: list[int] = field(default_factory=list)
    batches: dict[int, ForwardBatch] = field(default_factory=dict)
    graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = field(default_factory=dict)

    def __post_init__(self) -> None:
        zeros = lambda dtype=torch.int64: torch.zeros((self.size,), dtype=dtype, device=self.device)
        self.ok = zeros(torch.bool)
        self.flat = zeros()
        self.local = zeros()
        self.entry_b, self.entry_lane = zeros(), zeros()
        self.batch_index, self.end, self.first, self.second, self.request = (zeros() for _ in range(5))
        self.positions, self.input_ids, self.out_cache_loc, self.plane = zeros(), zeros(), zeros(), zeros()
        self.table_rows = torch.arange(self.region + 1, self.region + 1 + self.size, device=self.device)

    def graph_rows(self, need: int, limit: int) -> Optional[int]:
        return next((n for n in self.buckets if need <= n <= limit), None)


class _StepBuffers:
    def __init__(self, worker: "LoopSpecWorker", bucket: int) -> None:
        device = worker.device
        self.bucket = bucket
        self.rows = torch.zeros((bucket,), dtype=torch.int64, device=device)
        config = worker.config
        lanes = config.max_lanes
        self.fields = torch.zeros((bucket, lanes, FIELDS.value), dtype=torch.int64, device=device)
        self.path = torch.zeros((bucket, lanes, config.path_len), dtype=torch.int64, device=device)
        self.request = torch.zeros((bucket, REQUEST_FIELDS.value), dtype=torch.int64, device=device)
        self.window = torch.zeros((bucket, config.window), dtype=torch.int64, device=device)
        self.counts = torch.zeros((bucket, len(worker.roles)), dtype=torch.int64, device=device)
        self.out_token = torch.zeros((bucket,), dtype=torch.int64, device=device)
        self.out_accept = torch.zeros((bucket,), dtype=torch.int32, device=device)
        self.out_kv_len = torch.zeros((bucket,), dtype=torch.int64, device=device)
        self.out_outcome = torch.zeros((bucket,), dtype=torch.int32, device=device)
        self.plan_graph: Optional[torch.cuda.CUDAGraph] = None
        self.advance_graphs: dict[bool, torch.cuda.CUDAGraph] = {}


class LoopSpecWorker(BaseSpecWorker):
    def __init__(
        self,
        server_args: Any,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        attn_cp_rank: int,
        moe_dp_rank: int,
        nccl_port: int,
        target_worker: Any,
    ) -> None:
        self._target_worker = target_worker
        self.server_args = server_args
        self.runner = target_worker.model_runner
        self.model = self.runner.model
        self.device = self.runner.device
        hf_config = self.runner.model_config.hf_config
        stages = recurrence_count(hf_config)
        self.config = Schedule(
            stages,
            server_args.recurrent_first_depth,
            server_args.recurrent_second_depth,
        )
        self.roles: list[_Role] = []
        self.buffers: dict[int, _StepBuffers] = {}
        self._step_done = None

    @property
    def target_worker(self) -> Any:
        return self._target_worker

    @property
    def draft_worker(self) -> Any:
        return self

    @property
    def draft_runner(self) -> Any:
        return self.runner

    def clear_cache_pool(self) -> None:
        if hasattr(self, "lanes"):
            self.lanes.clear()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._target_worker, name)

    def alloc_memory_pool(self, memory_pool_config=None, req_to_token_pool=None, token_to_kv_pool_allocator=None, **kwargs) -> None:
        runner = self.runner
        layout = self.model.plane_layout
        self.plane_stride = install_plane_layout(runner.token_to_kv_pool, layout)
        self.req_to_token = runner.req_to_token_pool.req_to_token
        rows = self.req_to_token.shape[0]
        config = self.config
        self.lanes = LaneState(rows, config, self.device)
        hidden_size = runner.model_config.hidden_size
        dtype = next(self.model.parameters()).dtype
        self.hidden_bank = torch.zeros((rows, config.max_lanes, hidden_size), dtype=dtype, device=self.device)
        self.hidden_flat = self.hidden_bank.view(-1, hidden_size)
        self.injected_bank = (
            torch.zeros_like(self.hidden_bank) if self.model.pre_executor.inject_input else None
        )
        self.injected_flat = None if self.injected_bank is None else self.injected_bank.view(-1, hidden_size)
        self.max_requests = self._max_batch()
        self.max_lane_len = self.req_to_token.shape[1]

        specs = []
        if config.max_pre:
            specs.append(("pre", config.max_pre, layout.pre_layers > 0))
        specs.append(("core", config.max_lanes, True))
        specs.append(("post", config.max_post, layout.post_layers > 0))
        region = 0
        for name, cap, attention in specs:
            size = self.max_requests * cap
            self.roles.append(_Role(name, cap, attention, size, region if attention else 0, self.device))
            region += size if attention else 0
        self.lane_rows = torch.zeros((region + 1, self.max_lane_len), dtype=torch.int32, device=self.device)
        self.lane_lens = torch.ones((region,), dtype=torch.int64, device=self.device)
        self._lane_lens_host = torch.ones((region,), dtype=torch.int64, pin_memory=True)
        for role in self.roles:
            if role.attention:
                role.seq_lens = self.lane_lens[role.region : role.region + role.size]
                role.seq_lens_host = self._lane_lens_host[role.region : role.region + role.size]
            else:
                role.seq_lens = torch.ones((role.size,), dtype=torch.int64, device=self.device)
                role.seq_lens_host = torch.ones((role.size,), dtype=torch.int64)
        self.rows_pool = _RowsPool(runner.req_to_token_pool, self.lane_rows)
        self.kernels = LaneKernels(config, self.plane_stride, self.max_requests, self.device)
        self.trash = self.max_requests * config.max_lanes
        self.lane_token = torch.zeros((self.trash + 1,), dtype=torch.int64, device=self.device)
        self.lane_accept1, self.lane_accept2, self.lane_proposed2 = (
            torch.zeros((self.trash + 1,), dtype=torch.bool, device=self.device) for _ in range(3)
        )
        self.lane_out = (self.lane_token, self.lane_accept1, self.lane_accept2, self.lane_proposed2)
        self.counts = torch.zeros((len(self.roles),), dtype=torch.int64, device=self.device)
        self._counts_host = torch.zeros((len(self.roles),), dtype=torch.int64, pin_memory=True)
        self.temperature = torch.ones((self.max_requests,), dtype=torch.float32, device=self.device)
        self.top_k = torch.ones((self.max_requests,), dtype=torch.int64, device=self.device)
        self.top_p = torch.ones((self.max_requests,), dtype=torch.float32, device=self.device)
        self.min_p = torch.zeros((self.max_requests,), dtype=torch.float32, device=self.device)
        self.buckets = self._buckets()
        logger.info(
            "LoopSpec: R=%d d1=%d d2=%s lanes/request=%d window=%d plane_stride=%d",
            config.stages, config.first_depth, config.second_depth, config.max_lanes,
            config.window, self.plane_stride,
        )

    def _max_batch(self) -> int:
        limit = self.server_args.max_running_requests or self.req_to_token.shape[0] - 1
        return max(1, min(int(limit), self.req_to_token.shape[0] - 1))

    def _buckets(self) -> list[int]:
        sizes = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
        top = self.max_requests
        buckets = [s for s in sizes if s < top] + [top]
        return sorted(set(buckets))

    def init_attention_backends(self) -> None:
        from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS

        name = self.runner.decode_attention_backend_str or self.server_args.attention_backend
        proxy = _RunnerProxy(self.runner, self.rows_pool)
        total_tokens = self.runner.token_to_kv_pool.size
        for role in self.roles:
            if not role.attention:
                continue
            role.backend = ATTENTION_BACKENDS[name](proxy)
            indices = role.cap * (total_tokens + self.max_requests * self.config.window) + role.size
            if not self.server_args.disable_cuda_graph:
                kwargs = {}
                if "kv_indices_buf" in role.backend.init_cuda_graph_state.__code__.co_varnames:
                    dtype = torch.int32 if "flashinfer" in type(role.backend).__module__ else torch.int64
                    kwargs["kv_indices_buf"] = torch.zeros((indices,), dtype=dtype, device=self.device)
                role.backend.init_cuda_graph_state(role.size, role.size, **kwargs)

    def _capture_rows(self, role: _Role) -> list[int]:
        rows = {bucket * role.cap for bucket in self.buckets} | set(row_buckets(role.size))
        return sorted(n for n in rows if n <= GRAPH_MAX_ROWS)

    def init_cuda_graphs(self) -> None:
        if self.server_args.disable_cuda_graph:
            logger.info("LoopSpec: CUDA graphs disabled; running decode eagerly")
            return
        for bucket in self.buckets:
            self.buffers[bucket] = _StepBuffers(self, bucket)
        self.graph_pool = torch.cuda.graph_pool_handle()
        self._ensure_sampling_banks()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(stream):
                self._capture_all(stream)
        except torch.OutOfMemoryError as error:
            raise RuntimeError(
                "LoopSpec ran out of memory capturing decode graphs; lower "
                "--mem-fraction-static or --max-running-requests"
            ) from error
        torch.cuda.current_stream().wait_stream(stream)
        free, _ = torch.cuda.mem_get_info()
        logger.info(
            "LoopSpec captured graphs: buckets %s, rows %s; free GPU memory %.2f GB",
            self.buckets, {r.name: len(r.buckets) for r in self.roles}, free / 2**30,
        )

    def _capture(self, stream, body, prepare=None) -> torch.cuda.CUDAGraph:
        if prepare is not None:
            prepare()
        body()
        if prepare is not None:
            prepare()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.graph_pool, stream=stream):
            body()
        return graph

    def _capture_all(self, stream) -> None:
        buckets = self.buckets
        for bucket in reversed(buckets):
            buf = self.buffers[bucket]
            buf.rows.zero_()
            self._plan(buf)
            buf.plan_graph = self._capture(stream, lambda: self._plan(buf))
        self.buffers[buckets[-1]].plan_graph.replay()
        for role in self.roles:
            role.buckets = self._capture_rows(role)
            for n in reversed(role.buckets):
                self._prepare(role, n, "capture")
                for min_p in ((None, False, True) if role.name == "post" else (None,)):
                    role.graphs[(n, min_p)] = self._capture(
                        stream,
                        lambda role=role, n=n, min_p=min_p: self._run_role(role, n, min_p),
                        prepare=lambda role=role, n=n: self._prepare(role, n, "replay"),
                    )
        for bucket in reversed(buckets):
            buf = self.buffers[bucket]
            for sampling in (False, True):
                buf.advance_graphs[sampling] = self._capture(
                    stream, lambda buf=buf, sampling=sampling: self._advance(buf, sampling),
                    prepare=buf.plan_graph.replay,
                )

    def _plan(self, buf: _StepBuffers) -> None:
        rows = buf.rows
        kernels = self.kernels
        kernels.plan(
            rows, self.lanes, self.req_to_token, buf.fields, buf.path, buf.request, buf.window,
            buf.counts, has_pre=self.roles[0].name == "pre",
        )
        kinds = {"pre": GROUP_PRE, "core": GROUP_CORE, "post": GROUP_POST}
        post = self.roles[-1]
        for index, role in enumerate(self.roles):
            kernels.entries(kinds[role.name], index, rows, buf.fields, buf.counts, self.counts, self.trash, role, post)
            if role.attention:
                count = buf.bucket * role.cap
                build_lane_rows(
                    self.lane_rows, role.region + 1, self.req_to_token, rows, buf.request[:, R_KV.value],
                    role.entry_b[:count], role.entry_lane[:count], role.ok[:count],
                    buf.fields[..., F_POS.value], buf.path, role.plane[:count], role.seq_lens[:count],
                )

    def _forward_batch(self, role: _Role, n: int) -> ForwardBatch:
        fb = role.batches.get(n)
        if fb is None:
            fb = ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                batch_size=n,
                input_ids=role.input_ids[:n],
                req_pool_indices=role.table_rows[:n],
                seq_lens=role.seq_lens[:n],
                out_cache_loc=role.out_cache_loc[:n],
                seq_lens_sum=n * self.max_lane_len,
                positions=role.positions[:n],
                spec_algorithm=SpeculativeAlgorithm.NONE,
                capture_hidden_mode=CaptureHiddenMode.NULL,
            )
            fb.token_to_kv_pool = self.runner.token_to_kv_pool
            fb.req_to_token_pool = self.rows_pool
            fb.attn_backend = role.backend
            fb.recurrent_role = role.name
            role.batches[n] = fb
        return fb

    def _prepare(self, role: _Role, n: int, mode: str) -> None:
        if role.backend is None:
            return
        fb = self._forward_batch(role, n)
        fb.seq_lens_cpu = role.seq_lens_host[:n]
        fb.seq_lens_sum = int(fb.seq_lens_cpu.sum())
        if mode == "eager":
            role.backend.init_forward_metadata(fb)
        else:
            role.backend.init_forward_metadata_out_graph(fb, in_capture=mode == "capture")

    def _role_forward(self, role: _Role, n: int, run, eager: bool):
        fb = self._forward_batch(role, n)
        if role.backend is None:
            return run(fb)
        if not eager:
            role.backend.init_forward_metadata_in_graph(fb)
        with forward_context(ForwardContext(attn_backend=role.backend)):
            return run(fb)

    def _run_role(self, role: _Role, n: int, min_p: bool | None, eager: bool = False) -> None:
        model = self.model
        flat = role.flat[:n]
        if role.name == "pre":
            state = self._role_forward(role, n, lambda fb: model.decode_pre(fb.input_ids, fb.positions, fb), eager)
            self.hidden_flat.index_put_((flat,), state.hidden)
            if self.injected_flat is not None:
                self.injected_flat.index_put_((flat,), state.injected)
        elif role.name == "core":
            def run(fb):
                injected = None if self.injected_flat is None else self.injected_flat[flat]
                state = RecurrentState(hidden=self.hidden_flat[flat], positions=fb.positions, injected=injected)
                for shift in range(self.config.first_depth):
                    state = model.decode_core(state, fb, shift)
                return state
            self.hidden_flat.index_put_((flat,), self._role_forward(role, n, run, eager).hidden)
        else:
            def run(fb):
                state = RecurrentState(hidden=self.hidden_flat[flat], positions=fb.positions)
                return model.decode_post(state, fb.input_ids, fb).next_token_logits
            logits = self._role_forward(role, n, run, eager)
            if envs.SGLANG_SANITIZE_NAN_LOGITS.get():
                torch.nan_to_num_(logits, nan=-1e30, posinf=1e30, neginf=-1e30)
            if min_p is not None:
                self._decide_sampling(role, n, logits, min_p)
            else:
                self.lane_token.index_put_((role.local[:n],), logits.argmax(-1))

    def _ensure_sampling_banks(self) -> None:
        if getattr(self, "first_state", None) is not None:
            return
        vocab = self.runner.model_config.vocab_size
        shape = (self.req_to_token.shape[0] - 1, self.config.max_lanes, vocab)
        self.first_state = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.second_state = torch.zeros(shape, dtype=torch.float32, device=self.device)

    def _decide_sampling(self, post: _Role, n: int, logits: torch.Tensor, need_min_p: bool) -> None:
        config = self.config
        ok, end = post.ok[:n], post.end[:n]
        q2 = -1000 if config.q2_stage is None else config.q2_stage
        kind = torch.where(end == config.q1_stage, 0, torch.where(end == q2, 1, 2))
        kind = torch.where(ok, kind, -1)
        position = post.batch_index[:n]
        params = (self.temperature[position], self.top_k[position], self.top_p[position], self.min_p[position])
        out = sample_readouts(
            logits,
            kind,
            params,
            post.first[:n],
            post.second[:n],
            post.request[:n],
            post.entry_lane[:n],
            self.first_state,
            self.second_state,
            need_min_p=need_min_p,
        )
        local = post.local[:n]
        self.lane_token.index_put_((local,), out[:, 0].long())
        self.lane_proposed2.index_put_((local,), out[:, 1] != 0)
        self.lane_accept1.index_put_((local,), out[:, 2] != 0)
        self.lane_accept2.index_put_((local,), out[:, 3] != 0)

    def _advance(self, buf: _StepBuffers, sampling: bool) -> None:
        self.kernels.advance(
            buf.rows, buf.fields, buf.path, buf.request, buf.window,
            self.lane_out,
            self.lanes, self.req_to_token, (buf.out_token, buf.out_accept, buf.out_kv_len, buf.out_outcome),
            sampling,
        )

    def _read_counts(self) -> list[int]:
        self._counts_host.copy_(self.counts, non_blocking=True)
        self._lane_lens_host.copy_(self.lane_lens, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        event.synchronize()
        return self._counts_host.tolist()

    def prepare_for_kv_cache_release(self, req) -> None:
        if self._step_done is not None:
            torch.cuda.current_stream().wait_event(self._step_done)

    def _decode(self, batch) -> GenerationBatchResult:
        bs = batch.batch_size()
        info = batch.sampling_info
        sampling = info is not None and not info.is_all_greedy
        bucket = next(b for b in self.buckets if b >= bs)
        buf = self.buffers.get(bucket)
        if buf is None:
            buf = _StepBuffers(self, bucket)
            self.buffers[bucket] = buf
        if sampling:
            self._ensure_sampling_banks()
            self.temperature[:bs].copy_(info.temperatures.view(-1))
            self.top_k[:bs].copy_(info.top_ks.view(-1))
            self.top_p[:bs].copy_(info.top_ps.view(-1))
            if info.min_ps is None:
                self.min_p[:bs].zero_()
            else:
                self.min_p[:bs].copy_(info.min_ps.view(-1))
        buf.rows.zero_()
        buf.rows[:bs].copy_(batch.req_pool_indices)
        if buf.plan_graph is None:
            self._plan(buf)
        else:
            buf.plan_graph.replay()
        counts = self._read_counts()
        for index, role in enumerate(self.roles):
            need = counts[index]
            if need == 0:
                continue
            min_p = bool(info.need_min_p_sampling) if sampling and role.name == "post" else None
            n = role.graph_rows(need, bucket * role.cap)
            if n is None:
                self._prepare(role, need, "eager")
                self._run_role(role, need, min_p, eager=True)
            else:
                self._prepare(role, n, "replay")
                role.graphs[(n, min_p)].replay()
        advance_graph = buf.advance_graphs.get(sampling)
        if advance_graph is None:
            self._advance(buf, sampling)
        else:
            advance_graph.replay()
        self._step_done = torch.cuda.Event()
        self._step_done.record()
        result = GenerationBatchResult(
            logits_output=None,
            next_token_ids=buf.out_token[:bs].clone(),
            accept_lens=buf.out_accept[:bs].clone(),
            can_run_cuda_graph=True,
            next_draft_input=batch.spec_info,
            speculative_num_draft_tokens=1,
            new_seq_lens=buf.out_kv_len[:bs].clone(),
        )
        result.loopspec_outcomes = buf.out_outcome[:bs].to("cpu", non_blocking=True)
        return result

    def forward_batch_generation(self, batch, on_publish=None) -> GenerationBatchResult:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            batch.capture_hidden_mode = CaptureHiddenMode.NULL
            result = self._target_worker.forward_batch_generation(batch)
            result.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(result.new_seq_lens)
            budgets = [
                max(req.sampling_params.max_new_tokens - len(req.output_ids), 0)
                for req in batch.reqs
            ]
            budget = torch.tensor(budgets, dtype=torch.int64).to(self.device, non_blocking=True)
            self.lanes.start_requests(
                batch.req_pool_indices.to(torch.int64),
                result.next_token_ids.to(self.device, torch.int64),
                batch.seq_lens.to(torch.int64),
                budget,
            )
            result.next_draft_input = LoopSpecDraftInput()
            return result

        if batch.spec_info is None:
            batch.spec_info = LoopSpecDraftInput()
        if batch.forward_mode.is_idle() or batch.batch_size() == 0:
            empty = torch.empty((0,), dtype=torch.int64, device=self.device)
            if on_publish is not None:
                on_publish(empty)
            return GenerationBatchResult(
                next_token_ids=empty,
                accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
                next_draft_input=batch.spec_info,
                speculative_num_draft_tokens=1,
                new_seq_lens=empty,
            )
        result = self._decode(batch)
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        return result
