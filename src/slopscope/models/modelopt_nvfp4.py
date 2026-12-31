"""W4A16 loader and fused Triton/PyTorch dequantizer for NVIDIA ModelOpt NVFP4 checkpoints."""

from __future__ import annotations

import json
from collections import defaultdict
from contextlib import suppress
from copy import deepcopy
from importlib.util import find_spec
from itertools import chain
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn

_HAS_TRITON = find_spec("triton") is not None
_SUPPORTED_TEXT_ALGOS = frozenset({"NVFP4", "W4A16_NVFP4"})
_UNQUANTIZED_ALGOS = frozenset({None, "NONE", ""})
_IGNORED_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.perception_emb_norm.",
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
)

# IEEE / NVIDIA FP4 E2M1 lookup values for nibbles 0..15 (bit 3 = sign, bits 2..1 = exp, bit 0 = mantissa).
_FP4_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_LUT_CACHE: dict[torch.device, torch.Tensor] = {}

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


def _fp4_lut(device: torch.device) -> torch.Tensor:
    lut = _LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_FP4_E2M1_VALUES, device=device, dtype=torch.float32)
        _LUT_CACHE[device] = lut
    return lut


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
        _HAS_TRITON
        and qweight.is_cuda
        and half_cols % 8 == 0
        and qweight.is_contiguous()
        and weight_scale.is_contiguous()
        and weight_scale_2.is_contiguous()
    ):
        n_bytes = qweight.numel()
        out = torch.empty((rows, half_cols * 2), device=qweight.device, dtype=dtype)
        block_bytes = 512
        grid = ((n_bytes + block_bytes - 1) // block_bytes,)
        _dequant_nvfp4_kernel[grid](
            qweight, weight_scale, weight_scale_2, out, n_bytes, BLOCK_BYTES=block_bytes, num_warps=4
        )
        return out
    return dequantize_nvfp4_torch(qweight, weight_scale, weight_scale_2, dtype=dtype)


class ModelOptNVFP4Linear(nn.Module):
    """W4A16 linear layer backed by packed ModelOpt NVFP4 buffers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if in_features % 16 != 0:
            raise ValueError(f"NVFP4 requires in_features divisible by 16, got {in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.compute_dtype = dtype
        self.register_buffer(
            "qweight", torch.empty((out_features, in_features // 2), dtype=torch.uint8, device="meta")
        )
        self.register_buffer(
            "weight_scale",
            torch.empty((out_features, in_features // 16), dtype=torch.float8_e4m3fn, device="meta"),
        )
        self.register_buffer("weight_scale_2", torch.empty((), dtype=torch.float32, device="meta"))
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, dtype=dtype, device="meta"), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_nvfp4(self.qweight, self.weight_scale, self.weight_scale_2, dtype=x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class ModelOptNVFP4Embedding(nn.Module):
    """Row-wise W4A16 embedding lookup backed by packed ModelOpt NVFP4 buffers."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        padding_idx: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        embed_norm: nn.Module | None = None,
    ):
        super().__init__()
        if embedding_dim % 16 != 0:
            raise ValueError(f"NVFP4 requires embedding_dim divisible by 16, got {embedding_dim}")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.compute_dtype = dtype
        self.register_buffer(
            "qweight", torch.empty((num_embeddings, embedding_dim // 2), dtype=torch.uint8, device="meta")
        )
        self.register_buffer(
            "weight_scale",
            torch.empty((num_embeddings, embedding_dim // 16), dtype=torch.float8_e4m3fn, device="meta"),
        )
        self.register_buffer("weight_scale_2", torch.empty((), dtype=torch.float32, device="meta"))
        self.embed_norm = embed_norm

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = input_ids.reshape(-1)
        qw_sel = self.qweight.index_select(0, flat_ids).contiguous()
        ws_sel = self.weight_scale.index_select(0, flat_ids).contiguous()
        out = dequantize_nvfp4(qw_sel, ws_sel, self.weight_scale_2, dtype=self.compute_dtype)
        out = out.view(*input_ids.shape, self.embedding_dim)
        if self.embed_norm is not None:
            out = self.embed_norm(out)
        return out

    def extra_repr(self) -> str:
        return f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}"


class ModelOptTextCausalLM(nn.Module):
    """Lightweight CausalLM wrapper exposing `.model`, `.lm_head`, and `.get_decoder()`."""

    def __init__(self, config: Any, decoder: nn.Module, lm_head: nn.Module):
        super().__init__()
        self.config = config
        self.model = decoder
        self.lm_head = lm_head

    def get_decoder(self) -> nn.Module:
        return self.model

    def forward(self, *args: Any, **kwargs: Any):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        out = self.model(*args, **kwargs)
        logits = self.lm_head(out.last_hidden_state)
        cache = getattr(out, "past_key_values", getattr(out, "cache", None))
        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=cache,
            hidden_states=getattr(out, "hidden_states", None),
            attentions=getattr(out, "attentions", None),
        )


def _matches_nvfp4_quant_spec(qspec: dict[str, Any]) -> bool:
    algo = qspec.get("quant_algo")
    if algo in _SUPPORTED_TEXT_ALGOS:
        return True
    if algo == "MIXED_PRECISION":
        qlayers = qspec.get("quantized_layers") or {}
        text_algos = {
            v.get("quant_algo")
            for k, v in qlayers.items()
            if isinstance(v, dict)
            and not k.startswith(_IGNORED_PREFIXES)
            and v.get("quant_algo") not in _UNQUANTIZED_ALGOS
        }
        return bool(text_algos) and text_algos <= _SUPPORTED_TEXT_ALGOS
    return False


def _load_hf_quant_spec(model_id: str | Path) -> dict[str, Any] | None:
    local = Path(model_id)
    if local.is_dir():
        qpath = local / "hf_quant_config.json"
        if qpath.is_file():
            doc = json.loads(qpath.read_text(encoding="utf-8"))
            return doc.get("quantization") if isinstance(doc, dict) else None
        return None
    with suppress(Exception):
        from huggingface_hub import hf_hub_download

        downloaded = Path(hf_hub_download(str(model_id), "hf_quant_config.json"))
        doc = json.loads(downloaded.read_text(encoding="utf-8"))
        return doc.get("quantization") if isinstance(doc, dict) else None
    return None


def is_modelopt_nvfp4_config(config: Any, model_id: str | Path | None = None) -> bool:
    """Return True if `config` (or sibling `hf_quant_config.json`) describes a ModelOpt NVFP4 checkpoint."""
    qcfg = getattr(config, "quantization_config", None)
    if not isinstance(qcfg, dict):
        qcfg = qcfg.to_dict() if hasattr(qcfg, "to_dict") else None
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "modelopt":
        return False
    if _matches_nvfp4_quant_spec(qcfg):
        return True
    if qcfg.get("quant_algo") is None and model_id is not None:
        hf_qspec = _load_hf_quant_spec(model_id)
        if isinstance(hf_qspec, dict):
            return _matches_nvfp4_quant_spec(hf_qspec)
    return False


def _resolve_target_device(device_map: str | dict[str, Any] | None) -> torch.device:
    if isinstance(device_map, dict):
        targets = {
            torch.device(f"cuda:{v}" if isinstance(v, int) else v) for v in device_map.values()
        }
        if len(targets) > 1:
            raise ValueError(
                f"ModelOpt NVFP4 loader expects a single device per worker, got device_map={device_map!r}"
            )
        device = next(iter(targets), torch.device("cpu"))
    elif isinstance(device_map, str) and device_map != "auto":
        device = torch.device(device_map)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _resolve_checkpoint_dir(model_id: str) -> Path:
    local = Path(model_id)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            model_id,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"],
        )
    )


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


def _detect_text_prefix(weight_map: dict[str, Path]) -> str:
    for prefix in ("model.language_model.", "language_model.", "model.", ""):
        if any(k.startswith(f"{prefix}layers.0.") for k in weight_map):
            return prefix
    raise ValueError("Could not locate text decoder layers (`layers.0.*`) in checkpoint weight_map")


def _validate_quant_layers(ckpt_dir: Path, qcfg: dict[str, Any], prefix: str, include_lm_head: bool) -> None:
    qlayers = dict(qcfg.get("quantized_layers") or {})
    hf_qpath = ckpt_dir / "hf_quant_config.json"
    if not qlayers and hf_qpath.is_file():
        hf_doc = json.loads(hf_qpath.read_text(encoding="utf-8"))
        qblock = hf_doc.get("quantization") or {}
        top_algo = qblock.get("quant_algo")
        if top_algo in _SUPPORTED_TEXT_ALGOS and not qblock.get("quantized_layers"):
            gsize = qblock.get("group_size", 16)
            if gsize != 16:
                raise ValueError(f"Unsupported ModelOpt NVFP4 group_size={gsize!r} (expected 16)")
            return
        qlayers = dict(qblock.get("quantized_layers") or {})

    for name, spec in qlayers.items():
        if name.startswith(_IGNORED_PREFIXES):
            continue
        if name == "lm_head" and not include_lm_head:
            continue
        if prefix and not name.startswith(prefix) and name != "lm_head":
            continue
        algo = spec.get("quant_algo") if isinstance(spec, dict) else None
        if algo in _UNQUANTIZED_ALGOS:
            continue
        gsize = spec.get("group_size") if isinstance(spec, dict) else None
        if algo not in _SUPPORTED_TEXT_ALGOS or gsize != 16:
            raise ValueError(
                f"Unsupported ModelOpt quantization on {name}: quant_algo={algo!r}, group_size={gsize!r} "
                f"(expected one of {sorted(_SUPPORTED_TEXT_ALGOS)} with group_size=16)"
            )


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parent_path, _, attr = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, attr, new_mod)


def load_modelopt_nvfp4_model(
    model_id: str,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict[str, Any] = "auto",
    trust_remote_code: bool = False,
    include_lm_head: bool = False,
) -> nn.Module:
    """Load the text decoder (and optional `lm_head`) of a ModelOpt NVFP4 checkpoint onto `device_map`."""
    from transformers import AutoConfig, AutoModel

    ckpt_dir = _resolve_checkpoint_dir(model_id)
    cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=trust_remote_code)
    qcfg = getattr(cfg, "quantization_config", None) or {}
    if hasattr(qcfg, "to_dict"):
        qcfg = qcfg.to_dict()

    weight_map = _read_weight_map(ckpt_dir)
    prefix = _detect_text_prefix(weight_map)
    _validate_quant_layers(ckpt_dir, qcfg, prefix, include_lm_head=include_lm_head)

    tcfg = deepcopy(cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg)
    if hasattr(tcfg, "quantization_config"):
        delattr(tcfg, "quantization_config")
    tcfg.dtype = torch_dtype

    device = _resolve_target_device(device_map)
    with init_empty_weights(include_buffers=False):
        decoder = AutoModel.from_config(tcfg, trust_remote_code=trust_remote_code)

    replacements: list[tuple[str, nn.Module]] = []
    for sub_name, mod in decoder.named_modules():
        if not sub_name:
            continue
        ckpt_base = f"{prefix}{sub_name}"
        has_scales = f"{ckpt_base}.weight_scale" in weight_map and f"{ckpt_base}.weight_scale_2" in weight_map
        if not has_scales:
            continue
        if isinstance(mod, nn.Linear):
            replacements.append(
                (
                    sub_name,
                    ModelOptNVFP4Linear(
                        mod.in_features, mod.out_features, bias=(mod.bias is not None), dtype=torch_dtype
                    ),
                )
            )
        elif isinstance(mod, nn.Embedding):
            replacements.append(
                (
                    sub_name,
                    ModelOptNVFP4Embedding(
                        mod.num_embeddings,
                        mod.embedding_dim,
                        padding_idx=mod.padding_idx,
                        dtype=torch_dtype,
                        embed_norm=getattr(mod, "embed_norm", None),
                    ),
                )
            )
    for sub_name, new_mod in replacements:
        _set_submodule(decoder, sub_name, new_mod)

    lm_head: nn.Module | None = None
    if include_lm_head:
        if "lm_head.weight_scale" in weight_map and "lm_head.weight_scale_2" in weight_map:
            lm_head = ModelOptNVFP4Linear(tcfg.hidden_size, tcfg.vocab_size, bias=False, dtype=torch_dtype)
        elif "lm_head.weight" in weight_map:
            with init_empty_weights(include_buffers=False):
                lm_head = nn.Linear(tcfg.hidden_size, tcfg.vocab_size, bias=False, dtype=torch_dtype)
        elif isinstance(getattr(decoder, "embed_tokens", None), ModelOptNVFP4Embedding):
            emb = decoder.embed_tokens
            lm_head = ModelOptNVFP4Linear(
                emb.embedding_dim, emb.num_embeddings, bias=False, dtype=torch_dtype
            )
        else:
            raise ValueError("include_lm_head=True requested, but no lm_head or tied NVFP4 embed_tokens found")

    # Group required checkpoint keys by shard so each safetensors file is opened once.
    by_shard: dict[Path, list[tuple[str, nn.Module, str, bool]]] = defaultdict(list)

    def _schedule_module_loads(root: nn.Module, ckpt_prefix: str) -> None:
        for mod_name, mod in root.named_modules():
            base = f"{ckpt_prefix}{mod_name}" if mod_name else ckpt_prefix.rstrip(".")
            if isinstance(mod, (ModelOptNVFP4Linear, ModelOptNVFP4Embedding)):
                for buf_attr, ckpt_suffix in (
                    ("qweight", "weight"),
                    ("weight_scale", "weight_scale"),
                    ("weight_scale_2", "weight_scale_2"),
                ):
                    full_key = f"{base}.{ckpt_suffix}"
                    if full_key not in weight_map:
                        raise KeyError(f"Missing expected NVFP4 tensor {full_key!r} in {ckpt_dir}")
                    by_shard[weight_map[full_key]].append((full_key, mod, buf_attr, False))
                if isinstance(mod, ModelOptNVFP4Linear) and mod.bias is not None:
                    bias_key = f"{base}.bias"
                    if bias_key not in weight_map:
                        raise KeyError(f"Missing expected bias tensor {bias_key!r} in {ckpt_dir}")
                    by_shard[weight_map[bias_key]].append((bias_key, mod, "bias", True))
            else:
                for pname, _ in mod.named_parameters(recurse=False):
                    full_key = f"{base}.{pname}" if base else pname
                    if full_key not in weight_map:
                        raise KeyError(f"Missing expected parameter {full_key!r} in {ckpt_dir}")
                    by_shard[weight_map[full_key]].append((full_key, mod, pname, True))

    _schedule_module_loads(decoder, prefix)
    tied_lm_head = False
    if lm_head is not None:
        if "lm_head.weight" in weight_map:
            _schedule_module_loads(lm_head, "lm_head")
        else:
            tied_lm_head = True

    for shard_path, entries in by_shard.items():
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for full_key, mod, attr, is_param in entries:
                tensor = sf.get_tensor(full_key)
                if is_param:
                    tensor = tensor.to(device=device, dtype=torch_dtype).contiguous()
                    setattr(mod, attr, nn.Parameter(tensor, requires_grad=False))
                else:
                    expected_buf = mod._buffers[attr]
                    if attr == "weight_scale_2":
                        tensor = tensor.reshape(()).to(device=device, dtype=torch.float32).contiguous()
                    else:
                        if tuple(tensor.shape) != tuple(expected_buf.shape):
                            exp_shape = tuple(expected_buf.shape)
                            raise ValueError(
                                f"Shape mismatch for {full_key}: ckpt {tuple(tensor.shape)} vs {exp_shape}"
                            )
                        tensor = tensor.to(device=device).contiguous()
                    mod._buffers[attr] = tensor

    if tied_lm_head and isinstance(lm_head, ModelOptNVFP4Linear):
        emb = decoder.embed_tokens
        lm_head._buffers["qweight"] = emb.qweight
        lm_head._buffers["weight_scale"] = emb.weight_scale
        lm_head._buffers["weight_scale_2"] = emb.weight_scale_2

    # Move any non-persistent CPU buffers (e.g. rotary_emb.inv_freq) onto the target device.
    for mod in decoder.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and not buf.is_meta and buf.device != device:
                mod._buffers[bname] = buf.to(device=device)

    model: nn.Module = ModelOptTextCausalLM(tcfg, decoder, lm_head) if lm_head is not None else decoder
    leftover_meta = [
        name
        for name, t in chain(model.named_parameters(), model.named_buffers())
        if t is not None and t.is_meta
    ]
    if leftover_meta:
        raise RuntimeError(f"Unloaded meta tensors remain after ModelOpt NVFP4 load: {leftover_meta[:10]}")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
