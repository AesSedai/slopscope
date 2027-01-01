"""Read sentence means from a Hugging Face text decoder, one layer at a time."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType
from typing import Any, TypeVar

import torch
from torch import nn

T = TypeVar("T")


def pool_sentences(h: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
    return torch.stack([h[start:end].mean(dim=0, dtype=torch.float32) for start, end in spans])


def model_adapter(config: Any) -> ModuleType | None:
    """Optional models/<family>.py, shared by the wrapper and its text decoder."""
    family = (getattr(config, "model_type", None) or "").removesuffix("_text")
    if not family.isidentifier():
        return None
    name = f"{__package__}.{family}"
    return import_module(name) if find_spec(name) else None


def text_config(model: nn.Module):
    config = getattr(model, "config", None)
    if hasattr(config, "get_text_config"):
        return config.get_text_config(decoder=True)
    return getattr(config, "text_config", config)


def discover_decoder_layers(model: nn.Module) -> tuple[nn.ModuleList, nn.Module, str]:
    """Use HF's text decoder and configured depth. Never guess between matching stacks."""
    config = text_config(model)
    expected = getattr(config, "num_hidden_layers", None)
    path = getattr(model_adapter(config), "LAYER_PATH", None)
    if path:
        parent, _, name = path.rpartition(".")
        decoder = model.get_submodule(parent)
        layers = getattr(decoder, name)
    else:
        if hasattr(model, "get_decoder"):
            decoder, prefix = model.get_decoder(), "get_decoder()."
        elif hasattr(model, "model"):
            decoder, prefix = model.model, "model."
        else:
            decoder, prefix = model, ""
        stacks = [
            (name, child)
            for name, child in decoder.named_children()
            if isinstance(child, nn.ModuleList) and child and (expected is None or len(child) == expected)
        ]
        if len(stacks) != 1:
            raise ValueError(
                f"Cannot identify a unique decoder stack for {type(model).__name__} "
                f"(expected depth {expected}). Set LAYER_PATH in the model's adapter."
            )
        ((name, layers),) = stacks
        path = prefix + name
    if not isinstance(layers, nn.ModuleList) or not layers:
        raise ValueError(f"{path} must point to a non-empty decoder ModuleList")
    if expected is not None and len(layers) != expected:
        raise ValueError(f"{path} has {len(layers)} layers, but the text config declares {expected}")
    return layers, decoder, path


def resolve_layer_indices(
    n_layers: int,
    layers: list[int] | None = None,
    *,
    start_frac: float = 0.35,
    end_frac: float = 0.96,
) -> list[int]:
    """Resolve layer indices to hook, defaulting to the mid-to-late semantic band."""
    if layers is not None:
        if not layers:
            raise ValueError("Select at least one decoder layer")
        resolved = sorted({L if L >= 0 else n_layers + L for L in layers})
        for L in resolved:
            if not 0 <= L < n_layers:
                raise ValueError(f"Layer index {L} out of range for model with {n_layers} layers")
        return resolved
    lo = max(0, round(n_layers * start_frac))
    hi = min(n_layers, max(lo + 1, round(n_layers * end_frac)))
    return list(range(lo, hi))


def first_param_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


def configure_attention(decoder: nn.Module, device: torch.device) -> dict[str, Any]:
    """Prefer FlexAttention once per supported CUDA decoder, for every sequence length."""
    config = getattr(decoder, "config", None)
    backend = getattr(config, "_attn_implementation", None)
    if device.type != "cuda" or backend not in ("sdpa", "flex_attention"):
        return {}
    capability = torch.cuda.get_device_capability(device)
    if backend == "sdpa":
        if (
            capability < (8, 0)
            or not getattr(decoder, "_supports_flex_attn", False)
            or not hasattr(decoder, "set_attn_implementation")
        ):
            return {}
        from transformers import utils

        if not getattr(utils, "is_torch_flex_attn_available", lambda: False)():
            return {}
        decoder.set_attn_implementation("flex_attention")
    options = getattr(model_adapter(config), "flex_options", None)
    if config._attn_implementation == "flex_attention" and options:
        return options(capability)
    return {}


def load_tokenizer(model_id: str, *, trust_remote_code: bool = False):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)


def load_model_and_tokenizer(
    model_id: str,
    *,
    dtype: str = "bfloat16",
    device_map: str | dict[str, Any] = "auto",
    trust_remote_code: bool = False,
) -> tuple[nn.Module, Any]:
    """Load model and tokenizer via standard HuggingFace `transformers`."""
    from transformers import AutoConfig, AutoModelForCausalLM

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype.lower(), torch.bfloat16)

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    load_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    quant = getattr(cfg, "quantization_config", None)
    if hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    if isinstance(quant, dict) and quant.get("quant_method") == "modelopt":
        from .modelopt_nvfp4 import load_modelopt_decoder

        model = load_modelopt_decoder(model_id, cfg.get_text_config(decoder=True), quant, **load_kwargs)
    elif getattr(cfg, "vision_config", None) is not None:
        from transformers import AutoModelForImageTextToText

        try:
            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        except ValueError as exc:
            if "Unrecognized configuration class" in str(exc):
                model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            else:
                raise
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = load_tokenizer(model_id, trust_remote_code=trust_remote_code)
    return model, tokenizer


def _sliding_layers(cache):
    for i, layer in enumerate(getattr(cache, "layers", ())):
        if getattr(layer, "is_sliding", False) and hasattr(layer, "batch_repeat_interleave"):
            yield i, layer


def _compact_window(layer, *_hook_args):
    # HF's sliding K/V tensors can be views into the entire chat. Materializing the
    # existing batch releases that storage without changing the cache's positions.
    layer.batch_repeat_interleave(1)


@dataclass
class Prefix:
    """A prompt-only cache. HF mutates caches in place, so each reply needs its own copy."""

    ids: list[int]
    cache: Any
    argument: str


class SentenceReader:
    """Pool each hooked layer on its own device and consume the result before the next layer."""

    def __init__(self, model: nn.Module, layers: list[int] | None = None):
        self.layers, self.decoder, self.path = discover_decoder_layers(model)
        self.indices = resolve_layer_indices(len(self.layers), layers)
        self.device = first_param_device(self.decoder)
        self.config = text_config(model)
        self.supports_cache = getattr(self.config, "is_causal", True)
        self.reduce_streams = getattr(model_adapter(self.config), "reduce_streams", None)
        self.options = configure_attention(self.decoder, self.device)
        self.backend = getattr(getattr(self.decoder, "config", None), "_attn_implementation", None)

    @torch.no_grad()
    def prefill(self, ids: list[int]) -> Prefix | None:
        """Run a shared causal prompt without hooks, retaining only the attention state."""
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        output = self.decoder(
            input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=True, **self.options
        )
        # Transformers renamed past_key_values to cache. Use the decoder's own spelling.
        for name in ("cache", "past_key_values"):
            cache = getattr(output, name, None)
            if cache is not None:
                for _, layer in _sliding_layers(cache):
                    _compact_window(layer)
                return Prefix(ids, cache, name)
        self.supports_cache = False
        return None

    @torch.no_grad()
    def read(
        self,
        ids: list[int],
        spans: list[tuple[int, int]],
        project: Callable[[int, torch.Tensor], torch.Tensor],
        *,
        prefix: Prefix | None = None,
    ) -> dict[int, torch.Tensor]:
        if prefix is not None:
            offset = len(prefix.ids)
            if any(start < offset for start, _ in spans):
                raise ValueError("Cached prefix differs from input or overlaps a measured span")
            spans = [(start - offset, end - offset) for start, end in spans]
        return self.read_tokens(ids, lambda layer, h: project(layer, pool_sentences(h, spans)), prefix=prefix)

    @torch.no_grad()
    def read_tokens(
        self,
        ids: list[int],
        project: Callable[[int, torch.Tensor], T],
        *,
        prefix: Prefix | None = None,
    ) -> dict[int, T]:
        """Project token states inside each hook, before the decoder releases them."""
        results = {}
        offset = 0
        kwargs = {}
        if prefix is not None:
            offset = len(prefix.ids)
            if ids[:offset] != prefix.ids:
                raise ValueError("Cached prefix differs from input")
            kwargs[prefix.argument] = deepcopy(prefix.cache)

        def hook_for(layer: int):
            def hook(_module, _inputs, output):
                h = output[0] if isinstance(output, tuple) and output else output
                if not isinstance(h, torch.Tensor):
                    raise TypeError(f"Layer {layer}: unsupported output {type(h).__name__}")
                if h.ndim == 4 and self.reduce_streams:
                    h = self.reduce_streams(h, self.config)
                if h.ndim == 3 and h.shape[0] == 1:
                    h = h[0]
                if (
                    h.ndim != 2
                    or h.shape[0] != len(ids) - offset
                    or h.shape[1] != getattr(self.config, "hidden_size", h.shape[1])
                ):
                    raise ValueError(f"Layer {layer}: unexpected hidden state shape {tuple(h.shape)}")
                results[layer] = project(layer, h)

            return hook

        with ExitStack() as stack:
            if prefix is not None:
                # The reply can be much longer than the prompt. Release its discarded
                # history as each block finishes, including blocks we don't pool.
                for i, state in _sliding_layers(kwargs[prefix.argument]):
                    handle = self.layers[i].register_forward_hook(partial(_compact_window, state))
                    stack.callback(handle.remove)
            for layer in self.indices:
                handle = self.layers[layer].register_forward_hook(hook_for(layer))
                stack.callback(handle.remove)
            tokens = torch.tensor([ids[offset:]], dtype=torch.long, device=self.device)
            mask = torch.ones((1, len(ids)), dtype=torch.long, device=self.device)
            output = self.decoder(
                input_ids=tokens, attention_mask=mask, use_cache=prefix is not None, **kwargs, **self.options
            )
            if prefix is not None:
                cache = getattr(output, prefix.argument, None)
                if cache is None or (hasattr(cache, "get_seq_length") and cache.get_seq_length() != len(ids)):
                    raise ValueError("Decoder did not continue from the cached prompt")
        missing = set(self.indices) - results.keys()
        if missing:
            raise RuntimeError(f"No decoder output for layers {sorted(missing)}")
        return results
