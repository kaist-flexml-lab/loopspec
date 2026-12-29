from copy import copy
from math import isfinite
from numbers import Real

import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.models.llama import LlamaDecoderLayer
from sglang.srt.models.olmo2 import Olmo2DecoderLayer
from sglang.srt.models.utils import WeightsMapper
from sglang.srt.utils import add_prefix

from .components import PostExecutor, PreExecutor


_RAVEN_ROOT_MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "transformer.prelude.": "pre_executor.blocks.",
        "transformer.core_block.": "recurrent_executor.blocks.",
        "transformer.coda.": "post_executor.blocks.",
        "transformer.wte.weight": "pre_executor.embed_tokens.weight",
        "transformer.adapter.weight": "recurrent_executor.adapter.weight",
        "transformer.adapter.bias": "recurrent_executor.adapter.bias",
        "transformer.ln_f.weight": "post_executor.final_norm.weight",
        "lm_head.weight": "post_executor.lm_head.weight",
    }
)
_RAVEN_COMPONENT_MAPPERS = {
    layout: WeightsMapper(
        orig_to_new_substr={
            ".attn.Wqkv.": ".self_attn.qkv_proj.",
            ".attn.proj.": ".self_attn.o_proj.",
            ".attn.q_norm.": ".self_attn.q_norm.",
            ".attn.k_norm.": ".self_attn.k_norm.",
            ".mlp.fc.": ".mlp.gate_up_proj.",
            ".mlp.proj.": ".mlp.down_proj.",
            **norm_replacements,
        }
    )
    for layout, norm_replacements in {
        "raven_pre": {
            ".norm_1.": ".input_layernorm.",
            ".norm_2.": ".post_attention_layernorm.",
        },
        "olmo_post": {
            ".norm_1.": ".post_attention_layernorm.",
            ".norm_2.": ".post_feedforward_layernorm.",
        },
    }.items()
}


class MaterializedLlamaDecoderLayer(LlamaDecoderLayer):
    def forward(self, positions, hidden_states, forward_batch):
        hidden_states, residual = super().forward(
            positions, hidden_states, forward_batch, residual=None
        )
        return hidden_states + residual


class RavenRecurrentExecutor(nn.Module):
    def __init__(self, adapter, blocks):
        super().__init__()
        self.adapter = adapter
        self.blocks = blocks

    def forward(self, state, forward_batch):
        hidden, _ = self.adapter(
            torch.cat((state.hidden, state.injected), dim=-1)
        )
        for block in self.blocks:
            hidden = block(state.positions, hidden, forward_batch)
        state.hidden = hidden
        return state


class RavenInitialState:
    def __init__(self, std, scale):
        self.std = std
        self.scale = scale

    def __call__(self, embedded):
        # TODO: The extra random draw has little impact on serving performance,
        # but randn can be replaced with torch.empty: trunc_normal_ or zero_
        # overwrites every value. This changes RNG consumption, so recheck
        # seeded reproducibility against the reference before switching.
        hidden = torch.randn(embedded.shape, device=embedded.device, dtype=embedded.dtype)
        if self.std > 0:
            nn.init.trunc_normal_(hidden, mean=0.0, std=self.std, a=-3 * self.std, b=3 * self.std)
        else:
            hidden.zero_()
        if self.scale != 1:
            hidden.mul_(self.scale)
        return hidden


def _validate_raven_serving_config(config):
    noise = getattr(config, "test_time_noise", 0)
    if (
        isinstance(noise, bool)
        or not isinstance(noise, Real)
        or not isfinite(float(noise))
        or float(noise) != 0.0
    ):
        raise ValueError(
            "Raven serving does not support test_time_noise; "
            f"expected a finite numeric zero, got {noise!r}"
        )


def _raven_decoder_config(config):
    native = copy(config)
    native.rms_norm_eps = config.norm_eps
    native.hidden_act = "silu"
    native.attention_bias = bool(config.bias)
    return native


def raven_block_layout(config):
    # TODO: Replace this checkpoint-specific heuristic with explicit layout
    # metadata. The released Raven configs call both the Llama pre-norm and
    # OLMo2 post-norm implementations "SandwichBlock" and do not identify
    # which implementation they contain; head_dim only happens to distinguish
    # the currently supported checkpoints.
    # "olmo_post": OLMo2-based Raven; normalize attention/MLP outputs before
    # adding each residual: x = x + norm_1(attn(x)); x = x + norm_2(mlp(x)).
    # "raven_pre": Llama/TinyLlama-based Raven; normalize attention/MLP inputs:
    # x = x + attn(norm_1(x)); x = x + mlp(norm_2(x)).
    return "olmo_post" if config.head_dim == 128 else "raven_pre"


def build_raven(config, block_layout, quant_config, prefix):
    _validate_raven_serving_config(config)
    native = _raven_decoder_config(config)
    block_class = (
        MaterializedLlamaDecoderLayer
        if block_layout == "raven_pre"
        else Olmo2DecoderLayer
    )

    def blocks(count, name, layer_offset=0):
        return nn.ModuleList(
            block_class(
                config=native,
                layer_id=layer_offset + index,
                quant_config=quant_config,
                prefix=add_prefix(f"{name}.{index}", prefix),
            )
            for index in range(count)
        )

    embed_tokens = VocabParallelEmbedding(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("embed_tokens", prefix),
    )
    pre = PreExecutor(
        embed_tokens,
        blocks(config.n_layers_in_prelude, "pre"),
        embed_scale=float(config.init_values["embed_scale"]),
        inject_input=True,
        initial_state=RavenInitialState(float(config.init_values["std"]), float(config.init_values["embed_scale"])),
    )
    recurrent = RavenRecurrentExecutor(
        ColumnParallelLinear(
            config.hidden_size * 2,
            config.hidden_size,
            bias=bool(config.bias),
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("adapter", prefix),
        ),
        blocks(
            config.n_layers_in_recurrent_block,
            "recurrent",
            config.n_layers_in_prelude,
        ),
    )
    post_blocks = blocks(
        config.n_layers_in_coda,
        "post",
        config.n_layers_in_prelude + config.n_layers_in_recurrent_block,
    )
    final_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
    lm_head = ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("lm_head", prefix),
    )
    if config.tie_embeddings:
        lm_head.tie_weights(embed_tokens)
    post = PostExecutor(post_blocks, final_norm, lm_head, config)
    return pre, recurrent, post


def map_raven_weight(name, block_layout):
    target = _RAVEN_ROOT_MAPPER.apply_list([name])[0]
    if target == name:
        return None, None
    return _RAVEN_COMPONENT_MAPPERS[block_layout].apply_list([target])[0], None
