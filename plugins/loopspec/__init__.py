import os

ALGORITHM = "LOOPSPEC"


def is_loopspec(name) -> bool:
    return name is not None and name.upper() == ALGORITHM


def load() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    from .hooks import HOOKS

    class LoopSpecAlgorithm(CustomSpecAlgo):
        def has_draft_kv(self) -> bool:
            return False

        def need_topk(self) -> bool:
            return False

        def carries_draft_hidden_states(self) -> bool:
            return False

        def create_future_map(self, device, req_to_token_pool, needs_cpu_seq_lens: bool = True):
            from sglang.srt.managers.overlap_utils import FutureMap

            return FutureMap(device, self, req_to_token_pool, needs_cpu_seq_lens)

        def handle_server_args(self, server_args) -> None:
            server_args.speculative_num_steps = 1
            server_args.speculative_eagle_topk = 1
            if server_args.page_size not in (None, 1):
                raise ValueError("LoopSpec requires --page-size 1")
            server_args.page_size = 1
            if not server_args.speculative_num_draft_tokens:
                raise ValueError("LoopSpec sets speculative_num_draft_tokens from its KV window")
            if server_args.model_impl not in ("auto", "sglang"):
                raise ValueError("LoopSpec requires SGLang's model implementation")
            if server_args.disaggregation_mode != "null":
                raise ValueError("LoopSpec does not support PD disaggregation")
            unsupported = {
                "--speculative-adaptive": server_args.speculative_adaptive,
                "DP attention": server_args.enable_dp_attention,
                "--enable-mixed-chunk": server_args.enable_mixed_chunk,
                "--enable-return-hidden-states": server_args.enable_return_hidden_states,
                "--enable-memory-saver": server_args.enable_memory_saver,
                "--enable-hierarchical-cache": server_args.enable_hierarchical_cache,
                "--kv-cache-dtype fp4_e2m1": server_args.kv_cache_dtype == "fp4_e2m1",
                "SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d": os.environ.get("SGLANG_AITER_KV_CACHE_LAYOUT") == "vectorized_5d",
            }
            used = [name for name, enabled in unsupported.items() if enabled]
            if used:
                raise ValueError(f"LoopSpec does not support {', '.join(used)}")

    @SpeculativeAlgorithm.register(ALGORITHM, supports_overlap=True, spec_class=LoopSpecAlgorithm)
    def _factory(server_args):
        from .worker import LoopSpecWorker

        return LoopSpecWorker

    for target, hook in HOOKS.items():
        HookRegistry.register(target, hook, HookType.AROUND)
