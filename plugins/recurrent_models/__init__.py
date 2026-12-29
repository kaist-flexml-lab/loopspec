from functools import partial


def _adjust_swa_layers(original, self):
    layer_ids = getattr(self.model, "hybrid_swa_layer_ids", None)
    if self.is_hybrid_swa and layer_ids is not None:
        self.model_config.swa_attention_layer_ids, self.model_config.full_attention_layer_ids = layer_ids()
    return original(self)


def _swa_chunk_cap_applicable(original, mr):
    chunk = mr.server_args.chunked_prefill_size
    if chunk is not None and chunk <= 0:
        return False
    return original(mr)


def _detokenizer(run, *args, **kwargs):
    from .configs import register_recurrent_configs

    register_recurrent_configs()
    return run(*args, **kwargs)


def _launch_subprocesses(original, *args, run_detokenizer_process_func, **kwargs):
    return original(*args, run_detokenizer_process_func=partial(_detokenizer, run_detokenizer_process_func), **kwargs)


def load() -> None:
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from .configs import register_recurrent_configs

    register_recurrent_configs()
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.adjust_hybrid_swa_layers_for_pp",
        _adjust_swa_layers,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.pool_configurator.SWAChunkCapPoolConfigurator.is_applicable",
        _swa_chunk_cap_applicable,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.entrypoints.engine.Engine._launch_subprocesses", _launch_subprocesses, HookType.AROUND
    )
    ModelRegistry.register(__name__, overwrite=True, strict=True)
