import functools
import logging

import torch


logger = logging.getLogger(__name__)


def _eligible(input_: torch.Tensor, weight: torch.Tensor) -> bool:
    output_features, input_features = weight.shape
    return (
        input_.dtype == torch.bfloat16
        and input_.is_contiguous()
        and 1 <= input_.numel() // input_features <= 8
        and input_features % 64 == 0
        and output_features % 16 == 0
    )


@functools.cache
def _tinygemm():
    try:
        from flashinfer.gemm import tinygemm_bf16

        major, minor = torch.cuda.get_device_capability()
        if not tinygemm_bf16.is_compute_capability_supported(major * 10 + minor):
            logger.info("FlashInfer TinyGEMM does not support sm%d%d", major, minor)
            return None
        input_ = torch.zeros((2, 64), dtype=torch.bfloat16, device="cuda")
        weight = torch.zeros((16, 64), dtype=torch.bfloat16, device="cuda")
        tinygemm_bf16(input_, weight, torch.empty((2, 16), dtype=torch.bfloat16, device="cuda"))
        torch.cuda.synchronize()
    except Exception as error:
        logger.warning("TinyGEMM unavailable: %s", error)
        return None
    return tinygemm_bf16


def tinygemm_linear_hook(original, self, layer, input_, bias=None):
    weight = layer.weight
    gemm = _tinygemm() if _eligible(input_, weight) else None
    if gemm is None:
        return original(self, layer, input_, bias)
    rows = input_.numel() // input_.shape[-1]
    output = torch.empty((rows, weight.shape[0]), dtype=input_.dtype, device=input_.device)
    gemm(input_.view(rows, input_.shape[-1]), weight, output, bias)
    return output.view(*input_.shape[:-1], weight.shape[0])


def load() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply",
        tinygemm_linear_hook,
        HookType.AROUND,
    )
