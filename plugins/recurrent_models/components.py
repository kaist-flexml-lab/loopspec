from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import nn

from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.utils import WeightsMapper



@dataclass
class RecurrentState:
    hidden: torch.Tensor
    positions: torch.Tensor
    injected: torch.Tensor | None = None


_PACKED_WEIGHT_RULES = {
    ".self_attn.q_proj.": (".self_attn.qkv_proj.", "q"),
    ".self_attn.k_proj.": (".self_attn.qkv_proj.", "k"),
    ".self_attn.v_proj.": (".self_attn.qkv_proj.", "v"),
    ".mlp.gate_proj.": (".mlp.gate_up_proj.", 0),
    ".mlp.up_proj.": (".mlp.gate_up_proj.", 1),
}
_PACKED_WEIGHT_MAPPER = WeightsMapper(
    orig_to_new_substr={
        source: destination
        for source, (destination, _shard) in _PACKED_WEIGHT_RULES.items()
    }
)


def map_packed_weight(name: str) -> tuple[str, str | int | None]:
    for source, (_destination, shard) in _PACKED_WEIGHT_RULES.items():
        if source in name:
            return _PACKED_WEIGHT_MAPPER.apply_list([name])[0], shard
    return name, None


class PreExecutor(nn.Module):
    def __init__(
        self,
        embed_tokens: nn.Module,
        blocks: nn.ModuleList,
        *,
        embed_scale: float = 1.0,
        inject_input: bool = False,
        initial_state: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = embed_tokens
        self.blocks = blocks
        self.embed_scale = embed_scale
        self.inject_input = inject_input
        self.initial_state = initial_state

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> RecurrentState:
        hidden = (self.embed_tokens(input_ids) if input_embeds is None else input_embeds)
        if self.embed_scale != 1:
            hidden = hidden * self.embed_scale
        for block in self.blocks:
            hidden = block(positions, hidden, forward_batch)
        return RecurrentState(
            hidden=hidden if self.initial_state is None else self.initial_state(hidden),
            injected=hidden if self.inject_input else None,
            positions=positions,
        )


class PostExecutor(nn.Module):
    def __init__(
        self,
        blocks: nn.ModuleList,
        final_norm: nn.Module | None,
        lm_head: ParallelLMHead,
        config: Any,
    ) -> None:
        super().__init__()
        self.blocks = blocks
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.logits_processor = LogitsProcessor(config)

    def forward(
        self,
        state: RecurrentState,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        hidden_states = state.hidden
        for block in self.blocks:
            hidden_states = block(state.positions, hidden_states, forward_batch)
        if self.final_norm is not None:
            hidden_states = self.final_norm(hidden_states)
        return self.logits_processor(input_ids, hidden_states, self.lm_head, forward_batch)


__all__ = ["PostExecutor", "PreExecutor", "map_packed_weight"]
