"""Tests for NVIDIA ModelOpt NVFP4 W4A16 dequantization and checkpoint loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from slopscope.models import SentenceReader, load_model_and_tokenizer
from slopscope.models.modelopt_nvfp4 import (
    ModelOptNVFP4Embedding,
    ModelOptNVFP4Linear,
    _supports_triton,
    dequantize_nvfp4,
    dequantize_nvfp4_torch,
)


def _pack_exact_fp4_codes(codes: torch.Tensor, block_scales: torch.Tensor, global_scale: float):
    """Pack integer nibble codes `[rows, cols]` (`0..15`) into `(qweight, weight_scale, weight_scale_2)`."""
    assert codes.ndim == 2 and codes.shape[1] % 16 == 0
    lo = codes[:, 0::2].to(torch.uint8) & 0x0F
    hi = (codes[:, 1::2].to(torch.uint8) & 0x0F) << 4
    qweight = (lo | hi).contiguous()
    ws = block_scales.to(torch.float8_e4m3fn).contiguous()
    ws2 = torch.tensor(global_scale, dtype=torch.float32)
    positive = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    lut = torch.cat((positive, -positive))
    expected = (
        lut[codes.long()].view(codes.shape[0], codes.shape[1] // 16, 16)
        * (ws.to(torch.float32) * ws2).unsqueeze(-1)
    ).view_as(codes)
    return qweight, ws, ws2, expected


def _pack_weight(state, name):
    # The reference decoder shares storage with its state dict. Give it the exact unpacked values.
    original = state[f"{name}.weight"]
    rows, cols = original.shape
    weight, scale, global_scale, exact = _pack_exact_fp4_codes(
        torch.randint(0, 16, original.shape), torch.ones(rows, cols // 16), 0.01
    )
    original.copy_(exact)
    state[f"{name}.weight"] = weight
    state[f"{name}.weight_scale"] = scale
    state[f"{name}.weight_scale_2"] = global_scale


def test_nvfp4_all_16_codes_fp16_scales_and_triton_parity():
    # Row 0 tests all 16 FP4 E2M1 codes in ascending nibble order; Row 1 reverses them.
    codes = torch.stack([torch.arange(16), torch.arange(15, -1, -1)], dim=0)
    scales = torch.tensor([[2.5], [448.0]], dtype=torch.float32)
    # Use a sub-FP16-normal global_scale (1e-5) with large block scale (448.0) to verify FP32 scale product.
    qw, ws, ws2, expected_f32 = _pack_exact_fp4_codes(codes, scales, global_scale=1e-5)

    for dt in (torch.bfloat16, torch.float16):
        cpu_out = dequantize_nvfp4(qw, ws, ws2, dtype=dt)
        assert torch.equal(cpu_out, expected_f32.to(dt))

    if torch.cuda.is_available():
        torch.manual_seed(7)
        # Non-power-of-two row count (13 x 48 -> 312 packed bytes < 512 BLOCK_BYTES) tests tail masking.
        odd_codes = torch.randint(0, 16, (13, 48))
        odd_scales = torch.randn(13, 3).abs().clamp(0.5, 240.0)
        b_qw, b_ws, b_ws2, _ = _pack_exact_fp4_codes(odd_codes, odd_scales, global_scale=7.5e-5)
        ref = dequantize_nvfp4_torch(
            b_qw.cuda(), b_ws.cuda(), b_ws2.cuda(), dtype=torch.bfloat16
        )
        tri = dequantize_nvfp4(
            b_qw.cuda(), b_ws.cuda(), b_ws2.cuda(), dtype=torch.bfloat16
        )
        assert torch.equal(ref, tri)


def test_nvfp4_linear_with_bias_and_embedding_post_norm():
    torch.manual_seed(11)
    codes_w = torch.randint(0, 16, (24, 32))
    scales_w = torch.ones((24, 2), dtype=torch.float32) * 4.0
    qw, ws, ws2, exp_w = _pack_exact_fp4_codes(codes_w, scales_w, global_scale=0.01)

    bias = torch.randn(24, dtype=torch.bfloat16)
    lin = ModelOptNVFP4Linear(nn.Linear(32, 24, dtype=torch.bfloat16))
    state = {"weight": qw, "weight_scale": ws, "weight_scale_2": ws2}
    lin.load_state_dict({**state, "bias": bias}, assign=True)
    x = torch.randn(3, 5, 32, dtype=torch.bfloat16)
    ref_lin = torch.nn.functional.linear(x, exp_w.to(torch.bfloat16), bias)
    assert torch.equal(lin(x), ref_lin)

    norm = nn.LayerNorm(32, elementwise_affine=False).to(torch.bfloat16)
    original = nn.Embedding(24, 32, dtype=torch.bfloat16)
    original.embed_norm = norm
    emb = ModelOptNVFP4Embedding(original)
    emb.load_state_dict(state, assign=True)
    ids = torch.tensor([[0, 5, 23], [12, 1, 7]], dtype=torch.long)
    ref_emb = norm(exp_w.to(torch.bfloat16)[ids])
    assert torch.equal(emb(ids), ref_emb)


@pytest.mark.parametrize(
    "capability, supported", [((8, 0), False), ((8, 6), False), ((8, 9), True), ((12, 0), True)]
)
def test_triton_dispatch(monkeypatch, capability, supported):
    monkeypatch.setattr("slopscope.models.modelopt_nvfp4._HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    assert _supports_triton(torch.device("cuda:1")) is supported


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Needs two GPUs")
def test_dequantize_on_noncurrent_gpu():
    with torch.cuda.device(0):
        codes = torch.arange(16).repeat(2, 1)
        qw, ws, ws2, expected = _pack_exact_fp4_codes(codes, torch.ones(2, 1), 0.25)
        out = dequantize_nvfp4(qw.cuda(1), ws.cuda(1), ws2.cuda(1))
        torch.testing.assert_close(out.cpu(), expected.bfloat16())
        assert torch.cuda.current_device() == 0


def test_load_modelopt_nvfp4_muse_glimmer_checkpoint(tmp_path: Path):
    mmg = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModel, PreTrainedTokenizerFast

    torch.manual_seed(42)
    text_cfg = mmg.MuseGlimmerTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
        sliding_window=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    vis_cfg = mmg.MuseGlimmerVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2
    )
    full_cfg = mmg.MuseGlimmerConfig(
        text_config=text_cfg.to_dict(),
        vision_config=vis_cfg.to_dict(),
        projector_hidden_size=32,
        out_hidden_size=32,
    )

    text_cfg.dtype = torch.bfloat16
    ref_decoder = AutoModel.from_config(text_cfg).eval()
    tensors = {f"model.language_model.{k}": v for k, v in ref_decoder.state_dict().items()}
    quantized_layers = {}
    for name, mod in ref_decoder.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            base = f"model.language_model.{name}"
            _pack_weight(tensors, base)
            is_mlp = ".mlp." in name
            if is_mlp:
                tensors[f"{base}.input_scale"] = torch.tensor(0.5, dtype=torch.float32)
            quantized_layers[base] = {
                "quant_algo": "NVFP4" if is_mlp else "W4A16_NVFP4",
                "group_size": 16,
            }

    # Neither unused component should disqualify the text decoder.
    tensors["lm_head.weight"] = torch.zeros((64, 32), dtype=torch.float8_e4m3fn)
    quantized_layers["lm_head"] = {"quant_algo": "FP8"}
    tensors["model.vision_tower.layers.0.attn.q_proj.weight"] = torch.zeros((32, 32), dtype=torch.float8_e4m3fn)
    tensors["model.vision_tower.layers.0.attn.q_proj.weight_scale_inv"] = torch.ones((32, 1), dtype=torch.uint8)
    quantized_layers["model.vision_tower.layers.0.attn.q_proj"] = {"quant_algo": "MXFP8", "group_size": 32}

    full_cfg.quantization_config = {"quant_method": "modelopt"}
    spec = {"quant_algo": "MIXED_PRECISION", "quantized_layers": quantized_layers}
    full_cfg.save_pretrained(tmp_path)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quantization": spec}), encoding="utf-8"
    )

    vocab = {f"w{i}": i for i in range(64)}
    vocab.update({"<pad>": 0, "<bos>": 1, "<eos>": 2})
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="w3"))
    tk.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>"
    )
    fast_tok.save_pretrained(tmp_path)

    loaded, _ = load_model_and_tokenizer(str(tmp_path), dtype="bfloat16", device_map="cpu")
    reader_nvfp4 = SentenceReader(loaded, [0, 1])
    reader_ref = SentenceReader(ref_decoder, [0, 1])

    ids = [1, 5, 8, 12, 19, 23, 31, 42]
    spans = [(2, 5), (5, 8)]
    got = reader_nvfp4.read(ids, spans, lambda _, m: m)
    exp = reader_ref.read(ids, spans, lambda _, m: m)
    for layer in (0, 1):
        assert torch.allclose(got[layer], exp[layer], atol=1e-4, rtol=1e-4)

    prefix = reader_nvfp4.prefill(ids[:2])
    got_cached = reader_nvfp4.read(ids, spans, lambda _, m: m, prefix=prefix)
    for layer in (0, 1):
        assert torch.allclose(got_cached[layer], exp[layer], atol=1e-4, rtol=1e-4)

    assert loaded.rotary_emb.inv_freq.dtype == torch.float32

    quantized_layers["model.language_model.embed_tokens"]["group_size"] = 32
    (tmp_path / "hf_quant_config.json").write_text(json.dumps({"quantization": spec}))
    with pytest.raises(ValueError, match="group_size=32.*embed_tokens"):
        load_model_and_tokenizer(str(tmp_path), device_map="cpu")


def _save_gemma(path, *, packed_embedding=False, moe=False):
    pytest.importorskip("transformers.models.gemma4")
    from transformers import Gemma4TextConfig, Gemma4TextModel

    torch.manual_seed(42)
    config = Gemma4TextConfig(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=64,
        hidden_size_per_layer_input=0,
        sliding_window=32,
        enable_moe_block=moe,
        num_experts=2,
        top_k_experts=1,
        moe_intermediate_size=32,
    )
    model = Gemma4TextModel(config).eval()
    model.layers[0].layer_scalar.fill_(0.25)
    model.layers[1].layer_scalar.fill_(0.5)
    state = model.state_dict()
    packed = ["layers.0.mlp.down_proj"]
    if packed_embedding:
        packed.append("embed_tokens")
    if moe:
        del state["layers.0.experts.gate_up_proj"]
        state["layers.0.experts.0.gate_proj.weight"] = torch.empty(32, 32)
        packed.append("layers.0.experts.0.gate_proj")
    for name in packed:
        _pack_weight(state, name)
    config.quantization_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    config.save_pretrained(path)
    save_file(state, path / "model.safetensors")
    return model


@pytest.mark.parametrize("packed_embedding", [False, True])
def test_gemma_sentence_means(tmp_path, packed_embedding, monkeypatch):
    reference = _save_gemma(tmp_path, packed_embedding=packed_embedding)
    monkeypatch.setattr("slopscope.models.decoder.load_tokenizer", lambda *a, **kw: None)
    loaded, _ = load_model_and_tokenizer(str(tmp_path), dtype="float32", device_map="cpu")
    ids = [1, 5, 8, 12, 19, 23, 31, 42]
    spans = [(2, 5), (5, 8)]
    actual = SentenceReader(loaded, [0, 1]).read(ids, spans, lambda _, x: x)
    expected = SentenceReader(reference, [0, 1]).read(ids, spans, lambda _, x: x)
    for layer in (0, 1):
        torch.testing.assert_close(actual[layer], expected[layer])


@pytest.mark.parametrize(
    "spec, error",
    [
        ({"quant_algo": "NVFP4", "group_size": 32}, "group_size=32"),
        ({"quant_algo": "FP8"}, "FP8"),
        (
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"layers.0.mlp.down_proj": {"quant_algo": "FP8"}},
            },
            "layers.0.mlp.down_proj.*FP8",
        ),
    ],
)
def test_reject_unsupported_modelopt_decoder(tmp_path, spec, error):
    model = _save_gemma(tmp_path)
    model.config.quantization_config = {"quant_method": "modelopt", **spec}
    model.config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match=error):
        load_model_and_tokenizer(str(tmp_path), device_map="cpu")


def test_missing_scale_fails_before_reading_shards(tmp_path):
    _save_gemma(tmp_path)
    weights = load_file(tmp_path / "model.safetensors")
    index = dict.fromkeys(weights, "unavailable.safetensors")
    del index["layers.0.mlp.down_proj.weight_scale_2"]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="Missing.*down_proj.weight_scale_2"):
        load_model_and_tokenizer(str(tmp_path), device_map="cpu")


def test_reject_separate_expert_weights(tmp_path):
    _save_gemma(tmp_path, moe=True)
    with pytest.raises(ValueError, match="MoE.*fused.*gate_up_proj"):
        load_model_and_tokenizer(str(tmp_path), device_map="cpu")
