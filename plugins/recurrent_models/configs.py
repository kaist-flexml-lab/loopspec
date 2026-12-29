from typing import Any

from transformers import AutoConfig, PreTrainedConfig


class RavenConfig(PreTrainedConfig):
    model_type = "huginn_raven"
    attribute_map = {
        "num_attention_heads": "n_heads",
        "hidden_size": "n_embd",
        "num_hidden_layers": "n_layers",
    }

    def __init__(
        self,
        n_embd: int = 5280,
        n_heads: int = 55,
        n_layers: int = 8,
        block_size: int = 4096,
        vocab_size: int = 65536,
        padded_vocab_size: int | None = None,
        tie_embeddings: bool = True,
        rope_base: float = 50_000,
        rope_theta: float | None = None,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        max_position_embeddings: int | None = None,
        num_key_value_heads: int | None = None,
        head_dim: int | None = None,
        test_time_noise: int | float | None = None,
        torch_dtype: str | None = "bfloat16",
        **kwargs: Any,
    ):
        self.n_embd = n_embd
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.padded_vocab_size = vocab_size if padded_vocab_size is None else padded_vocab_size
        self.tie_embeddings = tie_embeddings
        self.rope_base = rope_base
        self.max_position_embeddings = block_size if max_position_embeddings is None else max_position_embeddings
        rope = dict(rope_parameters or rope_scaling or {})
        rope.setdefault("rope_theta", rope_base if rope_theta is None else rope_theta)
        self.rope_theta = rope["rope_theta"]
        self.rope_parameters = rope
        self.num_key_value_heads = n_heads if num_key_value_heads is None else num_key_value_heads
        self.head_dim = n_embd // n_heads if head_dim is None else head_dim
        self.test_time_noise = 0 if test_time_noise is None else test_time_noise
        dtype = kwargs.pop("dtype", None)
        kwargs.pop("tie_word_embeddings", None)
        super().__init__(tie_word_embeddings=tie_embeddings, dtype=torch_dtype if dtype is None else dtype, **kwargs)


class DoryConfig(PreTrainedConfig):
    model_type = "dory"

    def __init__(
        self,
        vocab_size: int = 131072,
        hidden_size: int = 2560,
        num_hidden_layers: int = 72,
        intermediate_size: int = 7168,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        head_dim: int = 256,
        max_position_embeddings: int = 8192,
        hidden_act: str = "silu",
        initializer_range: float = 0.02,
        sliding_window: int | None = 1024,
        rope_parameters: dict[str, Any] | None = None,
        layer_types: list[str] | None = None,
        ngpt_alpha_init: float = 0.05,
        attention_output_gate_logit_scale_init: float | None = None,
        mlp_bias: bool = False,
        attention_bias: bool = False,
        n_input_layers: int = 0,
        n_recurrent_layers: int | None = None,
        n_output_layers: int = 0,
        n_recurrent_loops: int = 1,
        recurrent_kv_cache_mode: str = "per_loop",
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.sliding_window = sliding_window
        self.ngpt_alpha_init = ngpt_alpha_init
        self.attention_output_gate_logit_scale_init = attention_output_gate_logit_scale_init
        self.mlp_bias = mlp_bias
        self.attention_bias = attention_bias
        self.n_input_layers = n_input_layers
        self.n_recurrent_layers = (
            num_hidden_layers - n_input_layers - n_output_layers if n_recurrent_layers is None else n_recurrent_layers
        )
        self.n_output_layers = n_output_layers
        self.n_recurrent_loops = n_recurrent_loops
        self.recurrent_kv_cache_mode = recurrent_kv_cache_mode
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.layer_types = layer_types or [
            "mlp" if i % 2 else "full_attention" if i % 8 == 6 else "sliding_attention"
            for i in range(num_hidden_layers)
        ]
        self.rope_parameters = rope_parameters or {
            kind: {"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 1.0}
            for kind in ("sliding_attention", "full_attention")
            if kind in self.layer_types
        }
        self.is_hybrid_swa = "sliding_attention" in self.layer_types
        self.hybrid_layer_pattern = [
            1 if kind == "sliding_attention" else 0 if kind == "full_attention" else -1
            for kind in self.layer_types
        ]


RECURRENCE_KEYS = {"ouro": "total_ut_steps", "dory": "n_recurrent_loops", "huginn_raven": "mean_recurrence"}


def recurrence_count(config: Any) -> int:
    return int(getattr(config, RECURRENCE_KEYS[config.model_type]))


def register_recurrent_configs() -> None:
    for config in (RavenConfig, DoryConfig):
        AutoConfig.register(config.model_type, config, exist_ok=True)


__all__ = ["DoryConfig", "RECURRENCE_KEYS", "RavenConfig", "recurrence_count", "register_recurrent_configs"]
