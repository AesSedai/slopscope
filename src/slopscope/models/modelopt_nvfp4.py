"""W4A16 loader and fused Triton/PyTorch dequantizer for NVIDIA ModelOpt NVFP4 checkpoints."""

from __future__ import annotations

import json
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn

_HAS_TRITON = find_spec("triton") is not None
_SUPPORTED_TEXT_ALGOS = {"NVFP4", "W4A16_NVFP4"}
_FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}

# IEEE / NVIDIA FP4 E2M1 lookup values for nibbles 0..15 (bit 3 = sign, bits 2..1 = exp, bit 0 = mantissa).
_FP4_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _decode_fp4_nibble(n):
        sign = tl.where((n & 8) != 0, -1.0, 1.0)
        exp = (n >> 1) & 3
        mant = (n & 1).to(tl.float32)
        shift = tl.maximum(exp - 1, 0)
        mag = tl.where(exp == 0, 0.5 * mant, (1.0 + 0.5 * mant) * (1 << shift).to(tl.float32))
        return sign * mag

    @triton.jit
    def _dequant_nvfp4_kernel(
        qw_ptr,
        ws_ptr,
        ws2_ptr,
        out_ptr,
        n_bytes,
        BLOCK_BYTES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        byte_offs = pid * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
        mask = byte_offs < n_bytes

        b = tl.load(qw_ptr + byte_offs, mask=mask, other=0).to(tl.int32)
        scale_blk = tl.load(ws_ptr + (byte_offs >> 3), mask=mask, other=0.0).to(tl.float32)
        global_scale = tl.load(ws2_ptr).to(tl.float32)
        scale = scale_blk * global_scale

        lo = _decode_fp4_nibble(b & 0xF) * scale
        hi = _decode_fp4_nibble((b >> 4) & 0xF) * scale
        pair = tl.interleave(lo, hi).to(out_ptr.dtype.element_ty)

        out_offs = pid * (2 * BLOCK_BYTES) + tl.arange(0, 2 * BLOCK_BYTES)
        out_mask = out_offs < (2 * n_bytes)
        tl.store(out_ptr + out_offs, pair, mask=out_mask)


@lru_cache
def _fp4_lut(device: torch.device) -> torch.Tensor:
    return torch.tensor(_FP4_E2M1_VALUES, device=device, dtype=torch.float32)


def dequantize_nvfp4_torch(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference FP32-scaled NVFP4 unpacker for CPU or non-Triton environments."""
    rows, half_cols = qweight.shape
    if half_cols % 8 != 0:
        raise ValueError(f"Packed NVFP4 columns ({half_cols}) must be a multiple of 8 (group_size=16)")
    lut = _fp4_lut(qweight.device)
    lo = lut[(qweight & 0x0F).to(torch.long)]
    hi = lut[(qweight >> 4).to(torch.long)]
    unpacked = torch.stack((lo, hi), dim=-1).view(rows, half_cols // 8, 16)
    scales = (weight_scale.to(torch.float32) * weight_scale_2.to(torch.float32)).unsqueeze(-1)
    return (unpacked * scales).view(rows, half_cols * 2).to(dtype)


def _supports_triton(device: torch.device) -> bool:
    # Triton's native E4M3 scale loads require Ada or newer.
    return _HAS_TRITON and device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 9)


def dequantize_nvfp4(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack ModelOpt NVFP4 weights `[rows, cols // 2]` to `[rows, cols]` in `dtype`."""
    rows, half_cols = qweight.shape
    if rows == 0:
        return torch.empty((0, half_cols * 2), device=qweight.device, dtype=dtype)
    if (
        _supports_triton(qweight.device)
        and half_cols % 8 == 0
        and qweight.is_contiguous()
        and weight_scale.is_contiguous()
        and weight_scale_2.is_contiguous()
    ):
        n_bytes = qweight.numel()
        out = torch.empty((rows, half_cols * 2), device=qweight.device, dtype=dtype)
        block_bytes = 512
        grid = ((n_bytes + block_bytes - 1) // block_bytes,)
        with torch.cuda.device(qweight.device):
            _dequant_nvfp4_kernel[grid](
                qweight, weight_scale, weight_scale_2, out, n_bytes, BLOCK_BYTES=block_bytes, num_warps=4
            )
        return out
    return dequantize_nvfp4_torch(qweight, weight_scale, weight_scale_2, dtype=dtype)


class _PackedWeight(nn.Module):
    """Match the checkpoint keys so PyTorch can load packed and ordinary state together."""

    def __init__(self, module: nn.Linear | nn.Embedding):
        super().__init__()
        rows, cols = module.weight.shape
        if cols % 16:
            raise ValueError(f"NVFP4 requires a multiple of 16 input features, got {cols}")
        self.register_buffer("weight", torch.empty(rows, cols // 2, device="meta", dtype=torch.uint8))
        self.register_buffer(
            "weight_scale", torch.empty(rows, cols // 16, device="meta", dtype=torch.float8_e4m3fn)
        )
        self.register_buffer("weight_scale_2", torch.empty((), device="meta", dtype=torch.float32))


class ModelOptNVFP4Linear(_PackedWeight):
    def __init__(self, module: nn.Linear):
        super().__init__(module)
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.bias = module.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = dequantize_nvfp4(self.weight, self.weight_scale, self.weight_scale_2, dtype=x.dtype)
        return F.linear(x, weight, self.bias)


class ModelOptNVFP4Embedding(_PackedWeight):
    """Unpack only requested rows, then apply the decoder's embedding transform."""

    def __init__(self, module: nn.Embedding):
        super().__init__(module)
        self.embedding_dim = module.embedding_dim
        self.compute_dtype = module.weight.dtype
        self.embed_norm = getattr(module, "embed_norm", None)
        self.register_buffer("embed_scale", getattr(module, "embed_scale", None), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids = input_ids.flatten()
        out = dequantize_nvfp4(
            self.weight.index_select(0, ids),
            self.weight_scale.index_select(0, ids),
            self.weight_scale_2,
            dtype=self.compute_dtype,
        ).view(*input_ids.shape, self.embedding_dim)
        if self.embed_scale is not None:
            out = out * self.embed_scale.to(out.dtype)
        return self.embed_norm(out) if self.embed_norm is not None else out


def _resolve_target_device(device_map: str | dict[str, Any] | None) -> torch.device:
    if isinstance(device_map, dict):
        targets = {torch.device(f"cuda:{v}" if isinstance(v, int) else v) for v in device_map.values()}
        if len(targets) != 1:
            raise ValueError(f"ModelOpt NVFP4 needs one device per worker, got device_map={device_map!r}")
        return targets.pop()
    if device_map in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_map)


def _resolve_checkpoint_dir(model_id: str) -> Path:
    local = Path(model_id)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"]))


def _read_weight_map(ckpt_dir: Path) -> dict[str, Path]:
    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.is_file():
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        return {k: ckpt_dir / v for k, v in doc["weight_map"].items()}
    single = ckpt_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}  # noqa: SIM118
    raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {ckpt_dir}")


def _quantization(ckpt_dir: Path, inline: dict) -> dict:
    sidecar = ckpt_dir / "hf_quant_config.json"
    spec = {}
    if sidecar.is_file():
        spec = json.loads(sidecar.read_text(encoding="utf-8")).get("quantization") or {}
    spec.update({key: value for key, value in inline.items() if value is not None})
    algo = spec.get("quant_algo")
    if algo not in _SUPPORTED_TEXT_ALGOS and algo != "MIXED_PRECISION":
        raise ValueError(f"Unsupported ModelOpt quant_algo={algo!r}. Expected an NVFP4 checkpoint.")
    if spec.get("group_size", 16) != 16:
        raise ValueError(f"Unsupported ModelOpt NVFP4 group_size={spec['group_size']!r} (expected 16)")
    return spec


def _detect_text_prefix(decoder: nn.Module, weight_map: dict[str, Path]) -> str:
    """Locate the decoder by its input embedding, independent of the checkpoint wrapper."""
    embedding = decoder.get_input_embeddings()
    name = next(name for name, mod in decoder.named_modules() if mod is embedding)
    suffix = f"{name}.weight"
    prefixes = [k.removesuffix(suffix) for k in weight_map if k == suffix or k.endswith("." + suffix)]
    if len(prefixes) != 1:
        raise ValueError(f"Expected one text decoder embedding matching {suffix}, found {len(prefixes)}")
    return prefixes[0]


def _replace_packed_modules(decoder: nn.Module, weight_map: dict[str, Path], prefix: str, spec: dict):
    layers = spec.get("quantized_layers") or {}
    for name, module in list(decoder.named_modules()):
        base = prefix + name
        layer = layers.get(base, {})
        algo = layer.get("quant_algo")
        if algo not in (None, "", "NONE") and algo not in _SUPPORTED_TEXT_ALGOS:
            raise ValueError(f"Unsupported ModelOpt quantization on {base}: {algo}")
        has_scales = f"{base}.weight_scale" in weight_map or f"{base}.weight_scale_2" in weight_map
        declared = algo in _SUPPORTED_TEXT_ALGOS and isinstance(module, (nn.Linear, nn.Embedding))
        if not (declared or has_scales):
            continue
        if layer.get("group_size", 16) != 16:
            raise ValueError(f"Unsupported NVFP4 group_size={layer['group_size']!r} on {base} (expected 16)")
        if isinstance(module, nn.Linear):
            replacement = ModelOptNVFP4Linear(module)
        elif isinstance(module, nn.Embedding):
            replacement = ModelOptNVFP4Embedding(module)
        else:
            raise ValueError(f"Unsupported packed ModelOpt module {base}")  # noqa: TRY004 - checkpoint layout
        parent, _, attr = name.rpartition(".")
        setattr(decoder.get_submodule(parent), attr, replacement)


def _load_state(decoder: nn.Module, weight_map: dict[str, Path], prefix: str, device: torch.device):
    # state_dict includes persistent buffers (e.g. Gemma's layer_scalar), but excludes generated RoPE.
    state = decoder.state_dict()
    by_shard = defaultdict(list)
    for name in state:
        key = prefix + name
        if key not in weight_map:
            parent, _, attr = key.rpartition(".")
            if attr == "gate_up_proj" and f"{parent}.0.gate_proj.weight" in weight_map:
                raise ValueError(
                    f"Unsupported ModelOpt MoE layout: expected fused {key}. "
                    "Separate packed expert projections are not supported."
                )
            raise ValueError(f"Missing ModelOpt decoder tensor {key}")
        by_shard[weight_map[key]].append(name)

    for shard, names in by_shard.items():
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for name in names:
                tensor = f.get_tensor(prefix + name)
                expected = state[name].dtype
                if name.endswith(".weight_scale_2"):
                    tensor = tensor.reshape(())
                # Only ordinary floating-point weights can change precision. Never cast packed bytes.
                if tensor.dtype != expected and not {tensor.dtype, expected} <= _FLOAT_DTYPES:
                    raise ValueError(f"Unexpected dtype for {prefix}{name}: {tensor.dtype}, expected {expected}")
                state[name] = tensor.to(device=device, dtype=expected)
    decoder.load_state_dict(state, assign=True)
    decoder.to(device)  # Move non-persistent buffers without changing their precision.


def load_modelopt_decoder(
    model_id: str,
    text_config: Any,
    quant: dict,
    *,
    dtype: torch.dtype,
    device_map: str | dict[str, Any],
    trust_remote_code: bool,
) -> nn.Module:
    """Load just the text decoder on one device per capture or scoring worker."""
    from transformers import AutoModel

    device = _resolve_target_device(device_map)
    ckpt_dir = _resolve_checkpoint_dir(model_id)
    spec = _quantization(ckpt_dir, quant)
    weight_map = _read_weight_map(ckpt_dir)
    config = deepcopy(text_config)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    config.dtype = dtype
    with init_empty_weights(include_buffers=False):
        decoder = AutoModel.from_config(config, trust_remote_code=trust_remote_code)

    prefix = _detect_text_prefix(decoder, weight_map)
    _replace_packed_modules(decoder, weight_map, prefix, spec)
    _load_state(decoder, weight_map, prefix, device)
    return decoder
