from dataclasses import dataclass
from typing import Optional

import torch

from sglang.srt.speculative.spec_info import SpecInput, SpecInputType


@dataclass
class LoopSpecDraftInput(SpecInput):
    future_indices: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        super().__init__(spec_input_type=SpecInputType.EAGLE_DRAFT)

    def get_spec_adjust_token_coefficient(self) -> tuple[int, int]:
        return 1, 1

    def prepare_for_decode(self, batch) -> None:
        from sglang.srt.mem_cache.common import alloc_token_slots, get_alloc_reserve_per_decode
        from sglang.srt.speculative.spec_utils import assign_req_to_token_pool_func

        batch.maybe_evict_swa()
        bs = batch.batch_size()
        if bs == 0:
            return

        reserve = get_alloc_reserve_per_decode()
        current = [0] * bs
        target = [0] * bs
        needed = 0
        for i, req in enumerate(batch.reqs):
            current[i] = req.kv_allocated_len
            target[i] = max(req.kv_allocated_len, req.kv_committed_len + reserve)
            needed += target[i] - current[i]
            req.kv_allocated_len = target[i]
            req.decode_batch_idx += 1
            req.kv_committed_len += 1
        if needed == 0:
            return

        current_gpu = torch.tensor(current, dtype=torch.int32).to(batch.device, non_blocking=True)
        target_gpu = torch.tensor(target, dtype=torch.int32).to(batch.device, non_blocking=True)
        locations = alloc_token_slots(batch.tree_cache, needed)
        assign_req_to_token_pool_func(
            batch.req_pool_indices,
            batch.req_to_token_pool.req_to_token,
            current_gpu,
            target_gpu,
            locations,
            bs,
        )

    def filter_batch(self, new_indices: torch.Tensor, has_been_filtered: bool = True) -> None:
        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]

    def merge_batch(self, spec_info: "LoopSpecDraftInput") -> None:
        if self.future_indices is not None and spec_info.future_indices is not None:
            self.future_indices = torch.cat([self.future_indices, spec_info.future_indices])
        elif spec_info.future_indices is not None:
            self.future_indices = spec_info.future_indices
