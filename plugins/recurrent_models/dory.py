import functools
import math

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.utils import add_prefix

from .components import PostExecutor, PreExecutor, map_packed_weight

EPS = 1e-6
fused = functools.partial(torch.compile, dynamic=True, fullgraph=True)


def rope_positions(config):
    from sglang.srt.server_args import get_global_server_args

    context = get_global_server_args().context_length
    return config.max_position_embeddings if context is None else min(context, config.max_position_embeddings)


def justnorm(x):
    value = x.float()
    return (value * torch.rsqrt(value.pow(2).sum(dim=-1, keepdim=True) + EPS)).to(x.dtype)


@fused
def slerp_alpha(a, b, alpha, scale):
    left, right = justnorm(a).float(), justnorm(b).float()
    rate = (alpha.float() * scale).abs()
    return justnorm(left + rate * (right - left)).to(a.dtype)


@fused
def enter_recurrence(hidden, injected):
    return justnorm(hidden + injected)


@fused
def leave_recurrence(hidden):
    return justnorm(hidden)


@fused
def normalize_query_key(q, k, sqk, factor, heads, kv_heads, head_dim):
    tokens = q.shape[0]
    scale = (sqk.float() * factor).view(1, heads, head_dim)
    q = (scale.square() * justnorm(q.view(tokens, heads, head_dim)).float()).to(q.dtype)
    k = justnorm(k.view(tokens, kv_heads, head_dim))
    return q.view(tokens, heads * head_dim), k.view(tokens, kv_heads * head_dim)


@fused
def gate_attention_output(out, gate, s_gate, factor):
    scale = (s_gate.float() * factor).square()
    return justnorm((out.float() * torch.sigmoid(gate.float() * scale)).to(out.dtype))


@fused
def swiglu(merged, suv_gate, suv_up, factor):
    gate, up = merged.chunk(2, dim=-1)
    gate = (gate.float() * (suv_gate.float() * factor)).to(gate.dtype)
    up = (up.float() * (suv_up.float() * factor)).to(up.dtype)
    return justnorm((F.silu(gate.float()) * up.float()).to(merged.dtype))


class DoryAttention(nn.Module):
    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        std = config.initializer_range
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.g_proj = ColumnParallelLinear(
            config.hidden_size,
            self.q_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("g_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.q_size,
            config.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        self.sqk = nn.Parameter(torch.empty(self.q_size))
        self.s_gate = nn.Parameter(torch.empty(self.q_size))
        self.sqk_factor = self.head_dim**0.5 / std
        gate_init = config.attention_output_gate_logit_scale_init
        if gate_init is None:
            gate_init = config.hidden_size**0.5
        self.s_gate_factor = gate_init**0.5 / std
        rope = config.rope_parameters[layer_type]
        rotary_dim = int(self.head_dim * rope.get("partial_rotary_factor", 1.0))
        rope_scaling = None if rope.get("rope_type", "default") == "default" else rope
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim,
            rope_positions(config),
            rope["rope_theta"],
            is_neox_style=True,
            rope_scaling=rope_scaling,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            1.0 / math.sqrt(self.head_dim),
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=config.sliding_window - 1 if layer_type == "sliding_attention" else -1,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def forward(self, positions, hidden_states, forward_batch):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        gate, _ = self.g_proj(hidden_states)
        q, k = self.rotary_emb(positions, q, k)
        q, k = normalize_query_key(q, k, self.sqk, self.sqk_factor, self.num_heads, self.num_kv_heads, self.head_dim)
        out = self.attn(q, k, v, forward_batch)
        out, _ = self.o_proj(gate_attention_output(out, gate, self.s_gate, self.s_gate_factor))
        return out


class DoryMLP(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=config.mlp_bias,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=config.mlp_bias,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.suv_gate = nn.Parameter(torch.empty(config.intermediate_size))
        self.suv_up = nn.Parameter(torch.empty(config.intermediate_size))
        self.suv_factor = config.hidden_size**0.5

    def forward(self, hidden_states):
        merged, _ = self.gate_up_proj(hidden_states)
        out, _ = self.down_proj(swiglu(merged, self.suv_gate, self.suv_up, self.suv_factor))
        return out


class DoryBlock(nn.Module):
    def __init__(self, config, index, layer_id, quant_config, prefix):
        super().__init__()
        self.alpha_scale = config.ngpt_alpha_init / config.initializer_range
        self.self_attn = DoryAttention(
            config, config.layer_types[index], layer_id, quant_config, add_prefix("self_attn", prefix)
        )
        self.attn_alpha = nn.Parameter(torch.empty(config.hidden_size))
        self.mlp = DoryMLP(config, quant_config, add_prefix("mlp", prefix))
        self.mlp_alpha = nn.Parameter(torch.empty(config.hidden_size))

    def forward(self, positions, hidden_states, forward_batch):
        out = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states = slerp_alpha(hidden_states, out, self.attn_alpha, self.alpha_scale)
        return slerp_alpha(hidden_states, self.mlp(hidden_states), self.mlp_alpha, self.alpha_scale)


class DoryRecurrentExecutor(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks

    def forward(self, state, forward_batch):
        hidden = enter_recurrence(state.hidden, state.injected)
        for block in self.blocks:
            hidden = block(state.positions, hidden, forward_batch)
        state.hidden = leave_recurrence(hidden)
        return state


def validate_dory_config(config):
    from sglang.srt.server_args import get_global_server_args

    if get_global_server_args().tp_size != 1:
        raise ValueError("Dory serving currently requires --tp-size 1")
    if config.recurrent_kv_cache_mode != "per_loop":
        raise ValueError("Dory serving supports recurrent_kv_cache_mode=per_loop only")
    if config.hidden_act != "silu" or config.tie_word_embeddings:
        raise ValueError("Dory serving requires SiLU and untied embeddings")
    parts = (config.n_input_layers, config.n_recurrent_layers, config.n_output_layers)
    if sum(parts) != config.num_hidden_layers or len(config.layer_types) != config.num_hidden_layers:
        raise ValueError("Dory input, recurrent and output layers must cover layer_types")
    paired = all((kind != "mlp") == (index % 2 == 0) for index, kind in enumerate(config.layer_types))
    if not paired or any(part % 2 for part in parts):
        raise ValueError("Dory serving requires layer_types to alternate attention and mlp within each section")


def build_dory(config, quant_config, prefix):
    validate_dory_config(config)
    first, recurrent = config.n_input_layers, config.n_recurrent_layers

    def blocks(name, start, stop):
        return nn.ModuleList(
            DoryBlock(config, index, (index - start) // 2, quant_config, add_prefix(f"{name}.{(index - start) // 2}", prefix))
            for index in range(start, stop, 2)
        )

    embed_tokens = VocabParallelEmbedding(
        config.vocab_size, config.hidden_size, quant_config=quant_config, prefix=add_prefix("embed_tokens", prefix)
    )
    pre = PreExecutor(embed_tokens, blocks("pre", 0, first), inject_input=True)
    core = DoryRecurrentExecutor(blocks("recurrent", first, first + recurrent))
    lm_head = ParallelLMHead(
        config.vocab_size, config.hidden_size, quant_config=quant_config, prefix=add_prefix("lm_head", prefix)
    )
    post = PostExecutor(blocks("post", first + recurrent, config.num_hidden_layers), None, lm_head, config)
    return pre, core, post


def map_dory_weight(name, config):
    if name == "backbone.embeddings.weight":
        return "pre_executor.embed_tokens.weight", None
    if name == "lm_head.weight":
        return "post_executor.lm_head.weight", None
    if not name.startswith("backbone.layers."):
        return None, None
    index_text, rest = name[len("backbone.layers."):].split(".", 1)
    index = int(index_text)
    first, recurrent = config.n_input_layers, config.n_recurrent_layers
    if index < first:
        executor, local = "pre_executor", index
    elif index < first + recurrent:
        executor, local = "recurrent_executor", index - first
    else:
        executor, local = "post_executor", index - first - recurrent
    module = "self_attn" if local % 2 == 0 else "mlp"
    return map_packed_weight(f"{executor}.blocks.{local // 2}.{rest.replace('mixer.', module + '.', 1)}")


def fold_logit_scale(lm_head, logit_scale, config):
    scale = logit_scale.to(lm_head.weight.device, torch.float32) / config.initializer_range
    with torch.no_grad():
        lm_head.weight.copy_((lm_head.weight.float() * scale[:, None]).to(lm_head.weight.dtype))


__all__ = ["build_dory", "fold_logit_scale", "map_dory_weight"]
