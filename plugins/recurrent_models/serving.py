import copy
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader

from .components import RecurrentState
from .configs import recurrence_count
from .dory import build_dory, fold_logit_scale, map_dory_weight
from .layout import PlaneLayout
from .ouro import build_ouro, map_ouro_weight
from .raven import build_raven, map_raven_weight, raven_block_layout


def _attention_layers(executor: nn.Module) -> int:
    return sum(hasattr(block, "self_attn") for block in getattr(executor, "blocks", ()))


def _readout_stages(stages: int) -> tuple[int, ...]:
    from sglang.srt.server_args import get_global_server_args

    stages_set = getattr(get_global_server_args(), "recurrent_readout_stages", None)
    return tuple(sorted(stages_set)) if stages_set else (stages - 1,)


class RecurrentServingModel(nn.Module):
    def __init__(self, config: Any, quant_config: QuantizationConfig | None = None, prefix: str = "") -> None:
        super().__init__()
        self.config = config
        self.pre_executor, self.recurrent_executor, self.post_executor = self._build_executors(
            config, quant_config, prefix
        )

        self.recurrent_steps = recurrence_count(config)
        self.readout_stages = _readout_stages(self.recurrent_steps)
        post_layers = _attention_layers(self.post_executor)
        layout = PlaneLayout(
            pre_layers=_attention_layers(self.pre_executor),
            core_layers=_attention_layers(self.recurrent_executor),
            post_layers=post_layers,
            stages=self.recurrent_steps,
            post_planes=len(self.readout_stages) if post_layers else 0,
        )
        self.plane_layout = layout
        self.start_layer = 0
        self.end_layer = layout.logical_layers

        steps = range(self.recurrent_steps)
        pre = self._view(self.pre_executor, layout.pre_id)
        serial_views = {
            "pre": pre,
            "core": [self._view(self.recurrent_executor, lambda layer, d=depth: layout.core_id(d, layer)) for depth in steps],
            "post": [
                self._view(self.post_executor, lambda layer, e=plane: layout.post_id(e, layer))
                for plane in range(layout.post_planes or 1)
            ],
        }
        pipeline_views = {
            "pre": pre,
            "core": [
                self._view(self.recurrent_executor, lambda layer, j=shift: layout.core_virtual_id(layer, j)) for shift in steps
            ],
            "post": self._view(self.post_executor, layout.post_virtual_id),
        }
        object.__setattr__(self, "_serial_views", serial_views)
        object.__setattr__(self, "_pipeline_views", pipeline_views)

        self.logical_blocks = [None] * layout.logical_layers
        for view in (pre, *serial_views["core"], *serial_views["post"]):
            for block in getattr(view, "blocks", ()):
                self.logical_blocks[block.self_attn.attn.layer_id] = block

    @staticmethod
    def _view(executor: nn.Module, layer_id) -> nn.Module:
        if not len(executor.blocks):
            return executor
        blocks = []
        for index, block in enumerate(executor.blocks):
            block_view = copy.copy(block)
            block_view._modules = dict(block._modules)
            attention = copy.copy(block.self_attn)
            attention._modules = dict(block.self_attn._modules)
            radix = copy.copy(block.self_attn.attn)
            radix._modules = dict(block.self_attn.attn._modules)
            radix.layer_id = layer_id(index)
            attention._modules["attn"] = radix
            block_view._modules["self_attn"] = attention
            blocks.append(block_view)
        view = copy.copy(executor)
        view._modules = dict(executor._modules)
        view._modules["blocks"] = nn.ModuleList(blocks)
        return view

    def forward(self, input_ids, positions, forward_batch: ForwardBatch, input_embeds=None, **kwargs):
        views = self._serial_views
        planes = {stage: plane for plane, stage in enumerate(self.readout_stages)}
        final = self.recurrent_steps - 1

        state = views["pre"](input_ids, positions, forward_batch, input_embeds=input_embeds)
        for depth in range(self.recurrent_steps):
            state = views["core"][depth](state, forward_batch)
            if self.plane_layout.post_layers and depth in planes and depth != final:
                hidden = state.hidden
                for block in views["post"][planes[depth]].blocks:
                    hidden = block(state.positions, hidden, forward_batch)

        coda = views["post"][planes[final] if self.plane_layout.post_layers else 0]
        return coda(state, input_ids, forward_batch)

    def hybrid_swa_layer_ids(self) -> tuple[list[int], list[int]]:
        swa, full = [], []
        for layer_id, block in enumerate(self.logical_blocks):
            (swa if block.self_attn.attn.sliding_window_size >= 0 else full).append(layer_id)
        return swa, full

    def decode_pre(self, input_ids, positions, forward_batch) -> RecurrentState:
        return self._pipeline_views["pre"](input_ids, positions, forward_batch)

    def decode_core(self, state: RecurrentState, forward_batch, shift: int = 0) -> RecurrentState:
        return self._pipeline_views["core"][shift](state, forward_batch)

    def decode_post(self, state: RecurrentState, input_ids, forward_batch):
        return self._pipeline_views["post"](state, input_ids, forward_batch)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters(remove_duplicate=False))
        unmatched: list[str] = []
        loaded: set[int] = set()
        for name, weight in weights:
            target, shard_id = self._map_weight(name)
            if target == "":
                continue
            parameter = params.get(target) if target is not None else None
            if parameter is None:
                unmatched.append(name)
                continue
            loader = getattr(parameter, "weight_loader", default_weight_loader)
            if shard_id is None:
                loader(parameter, weight)
            else:
                loader(parameter, weight, shard_id)
            loaded.add(id(parameter))
        missing = sorted({name for name, parameter in params.items() if id(parameter) not in loaded})
        if unmatched or missing:
            raise ValueError(
                f"recurrent checkpoint does not match the model: {len(unmatched)} unmatched tensors "
                f"{unmatched[:8]}, {len(missing)} parameters not loaded {missing[:8]}"
            )


class OuroForCausalLM(RecurrentServingModel):
    def _build_executors(self, config, quant_config, prefix):
        return build_ouro(config, quant_config, prefix)

    def _map_weight(self, name):
        return map_ouro_weight(name)


class RavenForCausalLM(RecurrentServingModel):
    def _build_executors(self, config, quant_config, prefix):
        self.block_layout = raven_block_layout(config)
        return build_raven(config, self.block_layout, quant_config, prefix)

    def _map_weight(self, name):
        return map_raven_weight(name, self.block_layout)


class DoryForCausalLM(RecurrentServingModel):
    def _build_executors(self, config, quant_config, prefix):
        return build_dory(config, quant_config, prefix)

    def _map_weight(self, name):
        return map_dory_weight(name, self.config)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        scale = {}

        def split():
            for name, weight in weights:
                if name == "lm_head.logit_scale":
                    scale[name] = weight
                else:
                    yield name, weight

        super().load_weights(split())
        fold_logit_scale(self.post_executor.lm_head, scale["lm_head.logit_scale"], self.config)

    def get_attention_sliding_window_size(self):
        return self.config.sliding_window - 1


EntryClass = [OuroForCausalLM, RavenForCausalLM, DoryForCausalLM]
