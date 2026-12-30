# SPDX-License-Identifier: Apache-2.0

"""SAIL SM89+ online per-channel FP8 W8A8 adapter on native W8A8Fp8LinearMethod.

Stores canonical ``(K, N)`` FP8 ``weight`` + ``(1, N)`` FP32 ``weight_scale`` +
``input_scale = None`` so online-quantized BF16 layers work natively with SAIL
DeepGEMM channelwise GEMM, pre-quantized ``(q_fp8, x_scale)`` tuples, KDA
scaled BFA fusion, and presharded checkpoint dump/reload.
"""

import logging
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import gemm_nt_f8f8bf16
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config, W8A8Fp8LinearMethod
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel, get_platform
from sglang.srt.utils.log_utils import print_info_once

logger = logging.getLogger(__name__)

SAIL_ONLINE_W8A8_UPDATE_ERROR = (
    "Online weight updates are not supported with SAIL online FP8 W8A8: "
    "unset SGLANG_SAIL_*_W8A8 and restart to update weights."
)
SAIL_ONLINE_W8A8_EXPORT_ERROR = (
    "Weight export is not supported with SAIL online FP8 W8A8: "
    "unset SGLANG_SAIL_*_W8A8 and restart to export weights."
)

_KIMI_BASE_PROJECTIONS = frozenset(
    "gate_up_proj down_proj routed_expert_up_proj qkv_proj fused_qkvg_proj "
    "fused_qkv_proj fused_qkvbfg_a_proj fused_qkv_a_proj_with_mqa q_proj "
    "q_a_proj kv_a_proj_with_mqa o_proj".split()
)
_KIMI_EXTRA_PROJECTIONS = frozenset(("routed_expert_down_proj", "g_proj"))
_DFLASH_MLP_PROJECTIONS = frozenset(("gate_up_proj", "down_proj"))


def _is_deterministic_inference_enabled() -> bool:
    try:
        if get_exec().deterministic.enable_deterministic_inference:
            return True
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        pass
    try:
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        return bool(is_batch_invariant_mode_enabled())
    except ImportError:
        return False


def _is_lora_enabled() -> bool:
    try:
        lora = get_lora()
        return bool(lora.enable_lora or lora.lora_paths)
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        return False


def _is_cpu_offload_enabled() -> bool:
    try:
        offload = get_exec().offload
        return bool(offload.cpu_offload_gb > 0 or offload.offload_group_size > 0)
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        return False


def is_sail_online_w8a8_layer(mod: Optional[torch.nn.Module]) -> bool:
    return bool(
        getattr(getattr(mod, "quant_method", None), "is_sail_online_w8a8_fp8", False)
    )


def register_post_fp8_weight_hook(
    module: torch.nn.Module, hook: Callable[[], Any]
) -> None:
    hooks = getattr(module, "_sail_post_fp8_weight_hooks", None)
    if hooks is None:
        hooks = []
        module._sail_post_fp8_weight_hooks = hooks
    if hook not in hooks:
        hooks.append(hook)


def run_post_fp8_weight_hooks(module: torch.nn.Module) -> None:
    for hook in getattr(module, "_sail_post_fp8_weight_hooks", None) or ():
        hook()


def quantize_per_channel_fp8(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row FP8 E4M3 quantization returning ``(q [M, K], scale [M, 1])``."""
    src = tensor if tensor.is_contiguous() else tensor.contiguous()
    if src.is_cuda:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        return sglang_per_token_quant_fp8(src, dtype=torch.float8_e4m3fn)
    finfo = torch.finfo(torch.float8_e4m3fn)
    src_fp32 = src.float()
    scale = (src_fp32.abs().amax(dim=-1, keepdim=True) / finfo.max).clamp(min=1e-12)
    q = (src_fp32 / scale).clamp(min=finfo.min, max=finfo.max).to(torch.float8_e4m3fn)
    return q, scale.to(torch.float32)


def prepare_fp8_lhs(
    x: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize a BF16 tensor or ``(q_fp8, x_scale)`` tuple into ``(q [M, K], s [M, 1])``."""
    if isinstance(x, tuple):
        q, scale = x[0], x[1]
        if q.dtype != torch.float8_e4m3fn:
            raise ValueError(f"Expected float8_e4m3fn pre-quant input, got {q.dtype}")
        q = q.reshape(-1, q.shape[-1]).contiguous()
        m_rows = q.shape[0]
        scale = (
            scale.reshape(1, 1).expand(m_rows, 1).contiguous()
            if scale.numel() == 1 and m_rows > 1
            else scale.reshape(m_rows, 1).contiguous()
        )
        return q, scale
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 input, got {x.dtype}")
    return quantize_per_channel_fp8(x.reshape(-1, x.shape[-1]).contiguous())


def prepare_sail_online_bfa_parts(
    qkvg_proj: torch.nn.Module, f_a_proj: torch.nn.Module, b_proj: torch.nn.Module
) -> Optional[Tuple[List[torch.Tensor], List[torch.Tensor]]]:
    """Quantize BF16 ``f_a_proj`` / ``b_proj`` per channel for fusion with online-FP8 ``fused_qkvg_proj``."""
    if (
        not (get_platform().is_sail and envs.SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8.get())
        or not is_sail_online_w8a8_layer(qkvg_proj)
        or _is_lora_enabled()
        or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    ):
        return None
    qkvg_w, qkvg_s = (
        getattr(qkvg_proj, "weight", None),
        getattr(qkvg_proj, "weight_scale", None),
    )
    fa_w, b_w = getattr(f_a_proj, "weight", None), getattr(b_proj, "weight", None)
    if (
        any(t is None for t in (qkvg_w, qkvg_s, fa_w, b_w))
        or qkvg_w.dtype != torch.float8_e4m3fn
        or qkvg_s.dtype != torch.float32
        or qkvg_s.numel() != qkvg_w.shape[1]
        or fa_w.dtype != torch.bfloat16
        or b_w.dtype != torch.bfloat16
        or qkvg_w.shape[0] != fa_w.shape[1]
        or qkvg_w.shape[0] != b_w.shape[1]
        or qkvg_w.shape[0] % 16 != 0
    ):
        return None
    with torch.no_grad():
        fa_q, fa_s = quantize_per_channel_fp8(fa_w.data.to(device=qkvg_w.device))
        b_q, b_s = quantize_per_channel_fp8(b_w.data.to(device=qkvg_w.device))
    return (
        [qkvg_w.t(), fa_q, b_q],
        [qkvg_s.reshape(-1, 1), fa_s.reshape(-1, 1), b_s.reshape(-1, 1)],
    )


class SailOnlineW8A8Fp8LinearMethod(W8A8Fp8LinearMethod):
    """SAIL SM89+ online per-channel FP8 W8A8 linear built on W8A8Fp8LinearMethod."""

    is_sail_online_w8a8_fp8 = True

    def __init__(
        self,
        quantization_config: Optional[W8A8Fp8Config] = None,
        *,
        opt_hit_tag: Optional[str] = None,
    ) -> None:
        super().__init__(
            quantization_config or W8A8Fp8Config(is_checkpoint_fp8_serialized=False)
        )
        self._opt_hit_tag = opt_hit_tag
        self._opt_hit_logged = False
        self._bf16_pool: Optional[Any] = None

    def _emit_opt_hit(self) -> None:
        if not self._opt_hit_logged and self._opt_hit_tag is not None:
            self._opt_hit_logged = True
            print_info_once(f"[OPT_HIT] {self._opt_hit_tag}")

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs) -> None:
        self._bf16_pool = torch.cuda.MemPool() if torch.cuda.is_available() else None
        ctx = (
            torch.cuda.use_mem_pool(self._bf16_pool)
            if self._bf16_pool is not None
            else nullcontext()
        )
        with ctx:
            super().create_weights(layer, *args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not get_platform().is_sail:
            raise RuntimeError("SailOnlineW8A8Fp8LinearMethod requires SAIL.")
        if (
            layer.weight.dtype == torch.float8_e4m3fn
            and getattr(layer, "weight_scale", None) is not None
        ):
            run_post_fp8_weight_hooks(layer)
            return
        weight = layer.weight.data
        is_cuda_w = weight.is_cuda
        tmp_pool = (
            torch.cuda.MemPool() if is_cuda_w and not weight.is_contiguous() else None
        )
        with torch.no_grad():
            with (
                torch.cuda.use_mem_pool(tmp_pool)
                if tmp_pool is not None
                else nullcontext()
            ):
                src = weight if weight.is_contiguous() else weight.contiguous()
            qweight, scale_col = quantize_per_channel_fp8(src)
            del src
        del weight
        tmp_pool = None
        layer.weight = Parameter(qweight.t(), requires_grad=False)
        layer.weight_scale = Parameter(
            scale_col.reshape(1, -1).contiguous(), requires_grad=False
        )
        layer.input_scale = None
        layer._derived_weight_cache_error = SAIL_ONLINE_W8A8_UPDATE_ERROR
        layer._weight_export_error = SAIL_ONLINE_W8A8_EXPORT_ERROR
        self._bf16_pool = None
        if is_cuda_w:
            torch.cuda.empty_cache()
        run_post_fp8_weight_hooks(layer)

    def apply(self, layer: torch.nn.Module, x, bias=None) -> torch.Tensor:
        if not isinstance(x, tuple) and x.dtype != torch.bfloat16:
            self._emit_opt_hit()
            return super().apply(layer, x, bias=bias)
        first = x[0] if isinstance(x, tuple) else x
        out_dtype = x[2] if isinstance(x, tuple) and len(x) > 2 else None
        output = first.new_empty(
            (*first.shape[:-1], layer.weight.shape[1]), dtype=torch.bfloat16
        )
        out = self.apply_into(layer, x, output, bias=bias)
        return out if out_dtype in (None, torch.bfloat16) else out.to(out_dtype)

    def apply_into(
        self, layer: torch.nn.Module, x, output: torch.Tensor, bias=None
    ) -> torch.Tensor:
        if not get_platform().is_sail:
            raise RuntimeError("SailOnlineW8A8Fp8LinearMethod requires SAIL.")
        if output.dtype != torch.bfloat16:
            raise ValueError(f"Expected bfloat16 output, got {output.dtype}")
        self._emit_opt_hit()
        first = x[0] if isinstance(x, tuple) else x
        if first.numel() == 0:
            return output
        q, scale = prepare_fp8_lhs(x)
        shape = (q.shape[0], layer.weight.shape[1])
        target = (
            output.view(shape) if output.is_contiguous() else output.new_empty(shape)
        )
        weight_nk = layer.weight.t()
        if not weight_nk.is_contiguous():
            weight_nk = weight_nk.contiguous()
        gemm_nt_f8f8bf16(
            q, scale, weight_nk, layer.weight_scale.reshape(-1, 1).contiguous(), target
        )
        if bias is not None:
            target.add_(bias)
        if not output.is_contiguous():
            output.copy_(target.view_as(output))
        return output


def linear_accepts_prequant_fp8(mod: Optional[torch.nn.Module]) -> bool:
    """Return True iff ``mod`` natively accepts per-token ``(q_fp8, x_scale)`` tuples."""
    if mod is None:
        return False
    qm = getattr(mod, "quant_method", None)
    if not isinstance(qm, (W8A8Fp8LinearMethod, Fp8LinearMethod)):
        return False
    if any(
        getattr(qm, a, False)
        for a in ("block_quant", "use_marlin", "use_mxfp8", "block_fp8_as_mxfp8")
    ):
        return False
    if getattr(mod, "input_scale", None) is not None:
        return False
    w, ws = getattr(mod, "weight", None), getattr(mod, "weight_scale", None)
    return (
        isinstance(w, torch.Tensor)
        and w.ndim == 2
        and w.dtype == torch.float8_e4m3fn
        and isinstance(ws, torch.Tensor)
        and ws.dtype == torch.float32
        and ws.numel() == w.shape[1]
    )


def sail_online_w8a8_shard_config_entries(model_config: Any) -> Dict[str, Any]:
    """Return presharded shard-config entries distinguishing BF16 vs SAIL online FP8."""
    if not get_platform().is_sail or _is_cpu_offload_enabled():
        return {}
    entries: Dict[str, Any] = {}
    hf_config = getattr(model_config, "hf_config", None)
    is_kimi = True
    if hf_config is not None:
        from sglang.srt.configs.model_config import is_kimi_k3

        is_kimi = is_kimi_k3(hf_config)
    if is_kimi:
        if envs.SGLANG_SAIL_KIMI_DENSE_W8A8.get():
            entries["sail_kimi_dense_w8a8"] = True
            if envs.SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8.get():
                entries["sail_kimi_kda_fuse_bfa_w8a8"] = True
        if envs.SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA.get():
            entries["sail_kimi_dense_w8a8_extra"] = True
        if entries:
            try:
                p = get_parallel()
                if p.dcp_enabled and p.dcp_replicate_q_proj:
                    entries["sail_kimi_dense_replicated_q"] = True
            except (AssertionError, AttributeError, RuntimeError, ValueError):
                pass
    if envs.SGLANG_SAIL_DFLASH_MLP_W8A8.get():
        entries["sail_dflash_mlp_w8a8"] = True
    return entries


def _is_eligible_bf16_linear(layer: torch.nn.Module) -> bool:
    w = getattr(layer, "weight", None)
    return (
        type(getattr(layer, "quant_method", None)) is UnquantizedLinearMethod
        and isinstance(w, torch.Tensor)
        and w.ndim == 2
        and w.dtype == torch.bfloat16
        and w.shape[0] >= 64
        and w.shape[0] % 16 == 0
        and w.shape[1] % 16 == 0
    )


def sail_enable_kimi_dense_fp8(layers: torch.nn.Module) -> int:
    """Opt-in SAIL online per-channel FP8 W8A8 on Kimi-K3 / K3.1 dense projections."""
    enable_base = envs.SGLANG_SAIL_KIMI_DENSE_W8A8.get()
    enable_extra = envs.SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA.get()
    if not (enable_base or enable_extra):
        return 0
    platform = get_platform()
    if (
        not platform.is_sail
        or platform.device_sm < 89
        or not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        or _is_deterministic_inference_enabled()
    ):
        raise ValueError(
            "SGLANG_SAIL_KIMI_DENSE_W8A8 requires SAIL SM >= 89 JIT DeepGEMM "
            "without deterministic inference."
        )
    if _is_lora_enabled() or _is_cpu_offload_enabled():
        return 0
    replicated_q = set()
    try:
        p = get_parallel()
        if p.dcp_enabled and p.dcp_replicate_q_proj:
            from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

            replicated_q = {
                a.q_proj
                for a in layers.modules()
                if isinstance(a, DeepseekV2AttentionMLA) and not a.has_q_b_proj
            }
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        pass
    count = 0
    for name, layer in layers.named_modules():
        if ".indexer." in f".{name}." or layer in replicated_q:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if enable_base and leaf in _KIMI_BASE_PROJECTIONS:
            tag = "SGLANG_SAIL_KIMI_DENSE_W8A8"
        elif enable_extra and leaf in _KIMI_EXTRA_PROJECTIONS:
            tag = "SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA"
        else:
            continue
        if _is_eligible_bf16_linear(layer):
            layer.quant_method = SailOnlineW8A8Fp8LinearMethod(opt_hit_tag=tag)
            count += 1
    for module in layers.modules():
        if is_sail_online_w8a8_layer(
            getattr(module, "routed_expert_up_proj", None)
        ) and getattr(module, "_gemm_ag_up_eligible", False):
            module._gemm_ag_up_eligible = False
        qkvg = getattr(module, "fused_qkvg_proj", None)
        if is_sail_online_w8a8_layer(qkvg) and hasattr(
            module, "_merge_scaled_bfa_weights"
        ):
            if envs.SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8.get():
                register_post_fp8_weight_hook(qkvg, module._merge_scaled_bfa_weights)
            else:
                module.use_fused_input_projection = False
    if count:
        logger.info("Enabled SAIL online W8A8 FP8 on %d Kimi projections", count)
    return count


def sail_enable_dflash_mlp_fp8(model: torch.nn.Module) -> int:
    """Opt-in SAIL online FP8 W8A8 on DFlash ``.mlp.{gate_up_proj,down_proj}`` (skips ``fc``)."""
    platform = get_platform()
    if not (
        platform.is_sail
        and envs.SGLANG_SAIL_DFLASH_MLP_W8A8.get()
        and platform.device_sm >= 89
        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and not _is_deterministic_inference_enabled()
        and not _is_lora_enabled()
        and not _is_cpu_offload_enabled()
    ):
        return 0
    count = 0
    for name, layer in model.named_modules():
        if (
            ".mlp." in f".{name}."
            and name.rsplit(".", 1)[-1] in _DFLASH_MLP_PROJECTIONS
            and _is_eligible_bf16_linear(layer)
        ):
            layer.quant_method = SailOnlineW8A8Fp8LinearMethod(
                opt_hit_tag="SGLANG_SAIL_DFLASH_MLP_W8A8"
            )
            count += 1
    if count:
        logger.info("Enabled SAIL online W8A8 FP8 on %d DFlash MLP projections", count)
    return count
