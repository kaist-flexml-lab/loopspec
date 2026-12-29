from typing import NamedTuple

import numpy as np
import torch

from ..recurrent_models.layout import PlaneLayout


class _Family(NamedTuple):
    serial: list[int]
    pipeline: list[tuple[int, int]]


def _planed_pool_class(base: type) -> type:
    class PlanedKVPool(base):
        def _get_key_buffer(self, layer_id: int):
            buffer = self._loopspec_virtual_k.get(layer_id)
            if buffer is None:
                return super()._get_key_buffer(layer_id)
            return buffer.view(self.dtype) if self.store_dtype != self.dtype else buffer

        def _get_value_buffer(self, layer_id: int):
            buffer = self._loopspec_virtual_v.get(layer_id)
            if buffer is None:
                return super()._get_value_buffer(layer_id)
            return buffer.view(self.dtype) if self.store_dtype != self.dtype else buffer

        def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, k_scale=None, v_scale=None, layer_id_override=None):
            layer_id = layer.layer_id if layer_id_override is None else layer_id_override
            key_buffer = self._loopspec_virtual_k.get(layer_id)
            if key_buffer is None:
                return super().set_kv_buffer(
                    layer, loc_info, cache_k, cache_v, k_scale, v_scale, layer_id_override
                )
            from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl, unwrap_write_loc
            from sglang.srt.utils.async_probe import maybe_detect_oob

            loc, _ = unwrap_write_loc(loc_info)
            maybe_detect_oob(loc, 0, key_buffer.shape[0], "set_kv_buffer (LoopSpec planes)")
            if cache_k.dtype != self.dtype:
                if k_scale is not None:
                    cache_k.div_(k_scale)
                if v_scale is not None:
                    cache_v.div_(v_scale)
                cache_k = cache_k.to(self.dtype)
                cache_v = cache_v.to(self.dtype)
            if self.store_dtype != self.dtype:
                cache_k = cache_k.view(self.store_dtype)
                cache_v = cache_v.view(self.store_dtype)
            _set_kv_buffer_impl(
                cache_k,
                cache_v,
                key_buffer,
                self._loopspec_virtual_v[layer_id],
                loc,
                row_dim=self.row_dim,
                store_dtype=self.store_dtype,
                device_module=self.device_module,
                size_limit=key_buffer.shape[0],
                alt_stream=self.alt_stream,
                same_kv_dim=self.same_kv_dim,
            )

    PlanedKVPool.__name__ = f"Planed{base.__name__}"
    return PlanedKVPool


def _families(layout: PlaneLayout) -> list[_Family]:
    families = [_Family([layout.pre_id(layer)], []) for layer in range(layout.pre_layers)]
    for layer in range(layout.core_layers):
        families.append(_Family(
            serial=[layout.core_id(depth, layer) for depth in range(layout.stages)],
            pipeline=[(layout.core_virtual_id(layer, first), first) for first in range(layout.stages)],
        ))
    for layer in range(layout.post_layers):
        families.append(_Family(
            serial=[layout.post_id(plane, layer) for plane in range(layout.post_planes)],
            pipeline=[(layout.post_virtual_id(layer), 0)],
        ))
    return families


def _install_planes(pool, families) -> int:
    stride = pool.size + pool.page_size
    key_shape = tuple(pool.k_buffer[0].shape[1:])
    value_shape = tuple(pool.v_buffer[0].shape[1:])
    dtype = pool.store_dtype
    device = pool.device
    del pool.k_buffer, pool.v_buffer
    torch.cuda.empty_cache()

    def planes(count: int, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.zeros((count, stride, *shape), dtype=dtype, device=device)

    keys: list[torch.Tensor | None] = [None] * pool.layer_num
    values: list[torch.Tensor | None] = [None] * pool.layer_num
    virtual_k: dict[int, torch.Tensor] = {}
    virtual_v: dict[int, torch.Tensor] = {}
    for family in families:
        k, v = planes(len(family.serial), key_shape), planes(len(family.serial), value_shape)
        for plane, layer in enumerate(family.serial):
            keys[layer], values[layer] = k[plane], v[plane]
        for layer, first in family.pipeline:
            virtual_k[layer] = k.view(-1, *key_shape)[first * stride :]
            virtual_v[layer] = v.view(-1, *value_shape)[first * stride :]

    pool.k_buffer = keys
    pool.v_buffer = values
    pool._loopspec_virtual_k = virtual_k
    pool._loopspec_virtual_v = virtual_v
    pool._loopspec_plane_stride = stride
    pool.k_data_ptrs = torch.tensor([x.data_ptr() for x in keys], dtype=torch.uint64, device=device)
    pool.v_data_ptrs = torch.tensor([x.data_ptr() for x in values], dtype=torch.uint64, device=device)
    pool.data_ptrs = torch.cat([pool.k_data_ptrs, pool.v_data_ptrs], dim=0)
    pool.data_strides = torch.tensor(
        [np.prod(x.shape[1:]) * x.dtype.itemsize for x in keys + values], device=device
    )
    pool.__class__ = _planed_pool_class(type(pool))
    return stride


def _planed_swa_class(base: type) -> type:
    class PlanedSWAKVPool(base):
        def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
            index = kv_indices.to(torch.int64)
            plane = torch.div(index, self._loopspec_full_stride, rounding_mode="floor")
            slot = index - plane * self._loopspec_full_stride
            swa = plane * self._loopspec_swa_stride + self.full_to_swa_index_mapping[slot]
            return torch.where(index < 0, index, swa)

    PlanedSWAKVPool.__name__ = f"Planed{base.__name__}"
    return PlanedSWAKVPool


def _install_swa_planes(pool, layout: PlaneLayout) -> int:
    groups: dict[bool, list[_Family]] = {False: [], True: []}
    for family in _families(layout):
        is_swa = pool.layers_mapping[family.serial[0]][1]
        groups[is_swa].append(family)
    strides = {}
    for is_swa, families in groups.items():
        target = pool.swa_kv_pool if is_swa else pool.full_kv_pool
        if not families:
            strides[is_swa] = target.size + target.page_size
            continue
        next_virtual = target.layer_num
        local_families = []
        for family in families:
            pipeline = []
            for layer, first in family.pipeline:
                pool.layers_mapping[layer] = (next_virtual, is_swa)
                pipeline.append((next_virtual, first))
                next_virtual += 1
            local_families.append(_Family([pool.layers_mapping[layer][0] for layer in family.serial], pipeline))
        strides[is_swa] = _install_planes(target, local_families)
    pool._loopspec_full_stride = strides[False]
    pool._loopspec_swa_stride = strides[True]
    pool.__class__ = _planed_swa_class(type(pool))
    return strides[False]


def install_plane_layout(pool, layout: PlaneLayout) -> int:
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    if isinstance(pool, SWAKVPool):
        return _install_swa_planes(pool, layout)
    return _install_planes(pool, _families(layout))
