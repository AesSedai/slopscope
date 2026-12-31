"""Tests for NVIDIA ModelOpt NVFP4 W4A16 dequantization and checkpoint loading."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from slopscope.models import SentenceReader, load_model_and_tokenizer
from slopscope.models.modelopt_nvfp4 import (
    _FP4_E2M1_VALUES,
    ModelOptNVFP4Embedding,
    ModelOptNVFP4Linear,
    dequantize_nvfp4,
    dequantize_nvfp4_torch,
    is_modelopt_nvfp4_config,
    load_modelopt_nvfp4_model,
)


def _pack_exact_fp4_codes(codes: torch.Tensor, block_scales: torch.Tensor, global_scale: float):
    """Pack integer nibble codes `[rows, cols]` (`0..15`) into `(qweight, weight_scale, weight_scale_2)`."""
    assert codes.ndim == 2 and codes.shape[1] % 16 == 0
    lo = codes[:, 0::2].to(torch.uint8) & 0x0F
    hi = (codes[:, 1::2].to(torch.uint8) & 0x0F) << 4
    qweight = (lo | hi).contiguous()
    ws = block_scales.to(torch.float8_e4m3fn).contiguous()
    ws2 = torch.tensor(global_scale, dtype=torch.float32)
    lut = torch.tensor(_FP4_E2M1_VALUES, dtype=torch.float32)
    expected = (
        lut[codes.long()].view(codes.shape[0], codes.shape[1] // 16, 16)
        * (ws.to(torch.float32) * ws2).unsqueeze(-1)
    ).view_as(codes)
    return qweight, ws, ws2, expected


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
    lin = ModelOptNVFP4Linear(32, 24, bias=True, dtype=torch.bfloat16)
    lin._buffers["qweight"] = qw
    lin._buffers["weight_scale"] = ws
    lin._buffers["weight_scale_2"] = ws2
    lin.bias = nn.Parameter(bias.clone(), requires_grad=False)
    x = torch.randn(3, 5, 32, dtype=torch.bfloat16)
    ref_lin = torch.nn.functional.linear(x, exp_w.to(torch.bfloat16), bias)
    assert torch.equal(lin(x), ref_lin)

    norm = nn.LayerNorm(32, elementwise_affine=False).to(torch.bfloat16)
    emb = ModelOptNVFP4Embedding(24, 32, dtype=torch.bfloat16, embed_norm=norm)
    emb._buffers["qweight"] = qw
    emb._buffers["weight_scale"] = ws
    emb._buffers["weight_scale_2"] = ws2
    ids = torch.tensor([[0, 5, 23], [12, 1, 7]], dtype=torch.long)
    ref_emb = norm(exp_w.to(torch.bfloat16)[ids])
    assert torch.equal(emb(ids), ref_emb)


def test_is_modelopt_nvfp4_config_variants(tmp_path: Path):
    assert is_modelopt_nvfp4_config(
        SimpleNamespace(quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4"})
    )
    assert not is_modelopt_nvfp4_config(
        SimpleNamespace(quantization_config={"quant_method": "modelopt", "quant_algo": "FP8"})
    )
    assert not is_modelopt_nvfp4_config(
        SimpleNamespace(
            quantization_config={
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"model.layers.0.mlp.gate_proj": {"quant_algo": "FP8"}},
            }
        )
    )

    # Check fallback to sibling hf_quant_config.json when config.json only sets quant_method="modelopt".
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "NVFP4"}}), encoding="utf-8"
    )
    minimal_cfg = SimpleNamespace(quantization_config={"quant_method": "modelopt"})
    assert is_modelopt_nvfp4_config(minimal_cfg, model_id=tmp_path)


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
    tensors: dict[str, torch.Tensor] = {}
    quantized_layers: dict[str, dict[str, object]] = {}

    for name, mod in ref_decoder.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            rows, cols = mod.weight.shape
            codes = torch.randint(0, 16, (rows, cols))
            bscales = torch.ones((rows, cols // 16), dtype=torch.float32) * 2.0
            qw, ws, ws2, exact_w = _pack_exact_fp4_codes(codes, bscales, global_scale=0.02)
            with torch.no_grad():
                mod.weight.copy_(exact_w.to(torch.bfloat16))
            key_base = f"model.language_model.{name}"
            tensors[f"{key_base}.weight"] = qw
            tensors[f"{key_base}.weight_scale"] = ws
            tensors[f"{key_base}.weight_scale_2"] = ws2
            is_mlp = ".mlp." in name
            if is_mlp:
                tensors[f"{key_base}.input_scale"] = torch.tensor(0.5, dtype=torch.float32)
            quantized_layers[key_base] = {
                "quant_algo": "NVFP4" if is_mlp else "W4A16_NVFP4",
                "group_size": 16,
            }
        else:
            for pname, param in mod.named_parameters(recurse=False):
                tensors[f"model.language_model.{name}.{pname}"] = param.detach().to(torch.bfloat16).clone()

    # Add quantized lm_head plus a vision MXFP8 dummy tensor to verify multimodal vision weights are ignored.
    lm_codes = torch.randint(0, 16, (64, 32))
    lm_qw, lm_ws, lm_ws2, lm_exact = _pack_exact_fp4_codes(lm_codes, torch.ones(64, 2) * 2.0, 0.02)
    tensors["lm_head.weight"] = lm_qw
    tensors["lm_head.weight_scale"] = lm_ws
    tensors["lm_head.weight_scale_2"] = lm_ws2
    quantized_layers["lm_head"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}

    tensors["model.vision_tower.layers.0.attn.q_proj.weight"] = torch.zeros((32, 32), dtype=torch.float8_e4m3fn)
    tensors["model.vision_tower.layers.0.attn.q_proj.weight_scale_inv"] = torch.ones((32, 1), dtype=torch.uint8)
    quantized_layers["model.vision_tower.layers.0.attn.q_proj"] = {"quant_algo": "MXFP8", "group_size": 32}

    full_cfg.quantization_config = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": quantized_layers,
    }
    assert is_modelopt_nvfp4_config(full_cfg)
    full_cfg.save_pretrained(tmp_path)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quantization": full_cfg.quantization_config}), encoding="utf-8"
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

    causal = load_modelopt_nvfp4_model(str(tmp_path), device_map="cpu", include_lm_head=True)
    with torch.no_grad():
        out_logits = causal(input_ids=torch.tensor([ids], dtype=torch.long)).logits
        ref_out = ref_decoder(input_ids=torch.tensor([ids], dtype=torch.long)).last_hidden_state
        exp_logits = torch.nn.functional.linear(ref_out, lm_exact.to(torch.bfloat16))
    assert torch.allclose(out_logits, exp_logits, atol=1e-3, rtol=1e-3)
