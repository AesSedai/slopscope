"""Decoder discovery, single-file overrides, and attention selection."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from slopscope.models import SentenceReader
from slopscope.models.decoder import configure_attention, discover_decoder_layers


@pytest.mark.parametrize(
    "family,device,support,backend,flex",
    [
        ("llama", "cuda", True, "sdpa", True),
        ("gemma4_text", "cuda", True, "sdpa", True),
        ("gemma4_text", "cuda", True, "flex_attention", True),
        ("gemma4_text", "cpu", True, "sdpa", False),
        ("gemma4_text", "cuda", True, "flash_attention_2", False),
        ("example", "cuda", False, "sdpa", False),
    ],
)
def test_attention_selection(monkeypatch, family, device, support, backend, flex):
    config = SimpleNamespace(model_type=family, _attn_implementation=backend)
    decoder = Mock(config=config, _supports_flex_attn=support)
    decoder.set_attn_implementation.side_effect = lambda value: setattr(config, "_attn_implementation", value)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    opts = configure_attention(decoder, torch.device(device))
    assert (config._attn_implementation == "flex_attention") == flex
    assert bool(opts) == (flex and family == "gemma4_text")
    assert decoder.set_attn_implementation.call_count == int(flex and backend == "sdpa")


def test_config_depth_and_single_file_override(tmp_path, monkeypatch):
    from slopscope import models

    model = nn.Module()
    model.config = SimpleNamespace(num_hidden_layers=2, model_type="toy_decoder")
    model.branches = nn.ModuleList([nn.Identity(), nn.Identity()])
    model.blocks = nn.ModuleList([nn.Identity()])
    assert discover_decoder_layers(model)[0] is model.branches
    model.blocks.append(nn.Identity())
    with pytest.raises(ValueError, match="unique decoder"):
        discover_decoder_layers(model)

    monkeypatch.setattr(models, "__path__", [str(tmp_path), *models.__path__])
    (tmp_path / "toy_decoder.py").write_text('LAYER_PATH = "blocks"\n')
    assert discover_decoder_layers(model)[0] is model.blocks
    model.config.num_hidden_layers = 12
    with pytest.raises(ValueError, match="declares 12"):
        discover_decoder_layers(model)


def test_gemma4_cached_reply_releases_sliding_history_before_next_layer():
    pytest.importorskip("transformers.models.gemma4")
    from transformers import Gemma4TextConfig, Gemma4TextModel

    config = Gemma4TextConfig(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=32,
        hidden_size_per_layer_input=0,
        sliding_window=32,
    )
    model = Gemma4TextModel(config).eval()
    reader = SentenceReader(model, [1])
    prompt = list(range(16))
    prefix = reader.prefill(prompt)
    retained = []

    def observe_window(_module, _args, kwargs):
        cache = kwargs.get(prefix.argument)
        if cache is not None:
            layer = cache.layers[0]
            for tensor in (layer.keys, layer.values):
                retained.append(tensor.untyped_storage().nbytes() == tensor.nbytes)

    model.layers[1].register_forward_pre_hook(observe_window, with_kwargs=True)
    for token in (22, 23):
        ids = prompt + [token] * 512
        spans = [(16, 23), (500, 526)]
        cached = reader.read(ids, spans, lambda _, x: x, prefix=prefix)
        full = reader.read(ids, spans, lambda _, x: x)
        assert torch.all(torch.cosine_similarity(full[1], cached[1]) > 0.98)
    assert len(retained) == 4 and all(retained)
    assert prefix.cache.get_seq_length() == len(prompt)
    assert not model.layers[0]._forward_hooks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FlexAttention smoke test")
def test_gemma4_uses_block_masks_for_every_length():
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Requires Ampere or newer")
    from torch.nn.attention.flex_attention import BlockMask
    from transformers import Gemma4TextConfig, Gemma4TextModel

    config = Gemma4TextConfig(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=32,
        hidden_size_per_layer_input=0,
        sliding_window=1024,
    )
    model = Gemma4TextModel(config).eval().to("cuda", dtype=torch.bfloat16)
    masks = []
    for layer in model.layers:
        layer.register_forward_pre_hook(
            lambda mod, args, kwargs: masks.append(kwargs["attention_mask"]), with_kwargs=True
        )
    reader = SentenceReader(model, [0, 1])
    for length in [65, 33001, 129]:
        result = reader.read([1] * length, [(1, 10)], lambda _, means: means)
        assert set(result) == {0, 1}
        assert all(torch.isfinite(m).all() for m in result.values())
    assert model.config._attn_implementation == "flex_attention"
    assert len(masks) == 6 and all(isinstance(mask, BlockMask) for mask in masks)

    # Branch twice after the sliding layer has evicted the beginning of the prompt.
    prompt = [i % 30 for i in range(1300)]
    prefix = reader.prefill(prompt)
    sliding_keys = prefix.cache.layers[0].keys
    assert sliding_keys.untyped_storage().nbytes() == sliding_keys.nbytes
    for reply in ([30] * 24, [31] * 60):
        ids = prompt + reply
        spans = [(len(prompt) + 1, len(ids))]
        full = reader.read(ids, spans, lambda _, x: x)
        cached = reader.read(ids, spans, lambda _, x: x, prefix=prefix)
        assert prefix.cache.get_seq_length() == len(prompt)
        for layer in reader.indices:
            assert torch.cosine_similarity(full[layer], cached[layer]).item() > 0.98


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FlexAttention smoke test")
def test_standard_hf_decoder_uses_flex_without_an_adapter():
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Requires Ampere or newer")
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_key_value_heads=1,
    )
    model = LlamaForCausalLM(config).eval().to("cuda", dtype=torch.bfloat16)
    reader = SentenceReader(model, [1])
    assert reader.backend == "flex_attention"
    assert not reader.options
    result = reader.read([1] * 81, [(1, 8)], lambda _, x: x)
    assert result[1].shape == (1, config.hidden_size)
    assert torch.isfinite(result[1]).all()
