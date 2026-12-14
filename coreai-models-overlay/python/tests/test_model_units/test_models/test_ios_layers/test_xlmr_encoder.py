# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tiny-config parity and export checks for the re-authored XLM-R encoder.

No weights are downloaded: a local ``XLMRobertaConfig`` (64 hidden / 1 layer /
4 heads / seq 32) is instantiated with random weights and copied into
``XLMRobertaEncoderForiOS``. The suite covers the contract pinned by #15:

* HF position ids (``cumsum`` rule, first real token id = 2);
* post-LN layer order and token-type embedding;
* key-only additive mask ``(1, S, 1, 1)`` for ``BlockedSDPA``;
* padding invariance, CLS + L2 normalization;
* export rank <= 4, no ``matmul`` / ``reshape`` / ``unflatten`` residue and no
  Float32 tensors in the fp16 graph;
* a ``TorchConverter`` smoke conversion (runtime round-trip is #17).
"""

import math

import pytest
import torch
from transformers import XLMRobertaConfig, XLMRobertaModel

from coreai_models.models.ios.xlmr_encoder import (
    FP16_NEG_INF,
    XLMRobertaEmbeddingsWithTableForiOS,
    XLMRobertaEncoderForiOS,
    XLMRobertaMaskForiOS,
    build_key_only_additive_mask,
    position_ids_from_input_ids,
)


def _tiny_config() -> XLMRobertaConfig:
    return XLMRobertaConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=1,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )


def _models(gelu_variant: str = "reauthored"):
    torch.manual_seed(0)
    config = _tiny_config()
    hf_model = XLMRobertaModel(config, add_pooling_layer=False).eval()
    model = XLMRobertaEncoderForiOS.from_source_model(
        hf_model, gelu_variant=gelu_variant
    ).eval()
    return config, hf_model, model


def _inputs(fully_valid: bool = False):
    # 24 real tokens (CLS + content + SEP) followed by 8 right-pad tokens.
    # S=32 is the smallest ANE width that is one 64-byte fp16 row.
    real = [0, 7, 21, 9, 33, 4, 12, 18, 25, 3, 31, 5, 8, 14, 19, 22, 27, 30, 36, 41, 44, 47, 2]
    padding = [1] * (32 - len(real))
    if fully_valid:
        padding = list(range(50, 50 + len(padding)))
    input_ids = torch.tensor([real + padding], dtype=torch.int32)
    attention_mask = input_ids.ne(1).to(torch.int32)
    position_ids = position_ids_from_input_ids(input_ids)
    return input_ids, position_ids, attention_mask


def _hf_forward(hf_model: XLMRobertaModel, input_ids, position_ids, attention_mask):
    return hf_model(
        input_ids=input_ids.long(),
        attention_mask=attention_mask.long(),
        position_ids=position_ids.long(),
        token_type_ids=torch.zeros_like(input_ids).long(),
    ).last_hidden_state


def _to_bsd(bc1s: torch.Tensor) -> torch.Tensor:
    """(1, D, 1, S) -> (1, S, D)."""
    return bc1s.squeeze(2).permute(0, 2, 1)


def _psnr(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    diff = (reference.float() - candidate.float()).abs()
    mse = (diff * diff).mean().item()
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def test_position_ids_follow_hf_cumsum_rule():
    input_ids = torch.tensor([[0, 7, 2, 1, 1]], dtype=torch.int32)
    position_ids = position_ids_from_input_ids(input_ids)
    assert position_ids.tolist() == [[2, 3, 4, 1, 1]]
    # Negative cases: NEITHER arange(0..) NOR arange(1..) is the RoBERTa rule.
    arange = torch.arange(5, dtype=torch.int32).unsqueeze(0)
    assert not torch.equal(position_ids, arange)
    assert not torch.equal(position_ids, arange + 1)


def test_mask_is_key_only_blocked_sdpa_layout():
    _, _, model = _models()
    attention_mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.int32)
    mask = build_key_only_additive_mask(
        attention_mask, dtype=torch.float16, neg_fill=model.layers[0]._neg_fill
    )
    assert mask.shape == (1, 5, 1, 1)
    assert mask.dtype == torch.float16
    assert mask.tolist() == [[[[0.0]], [[0.0]], [[0.0]], [[FP16_NEG_INF]], [[FP16_NEG_INF]]]]


def test_architecture_matches_hf_snapshot():
    """Embeddings LN present, post-LN layers, and no final LayerNorm."""
    _, hf_model, model = _models()
    assert hasattr(model.embeddings, "layer_norm")
    assert model.embeddings.layer_norm._eps == hf_model.embeddings.LayerNorm.eps
    hf_layer = hf_model.encoder.layer[0]
    for layer in model.layers:
        assert layer.attention_layer_norm._eps == hf_layer.attention.output.LayerNorm.eps
        assert layer.output_layer_norm._eps == hf_layer.output.LayerNorm.eps
    assert not hasattr(model, "final_layer_norm")


def test_embeddings_parity_with_hf():
    """Explicitly cover the embeddings segment, including its post-LN."""
    _, hf_model, model = _models()
    input_ids, position_ids, attention_mask = _inputs()
    with torch.no_grad():
        reference = hf_model.embeddings(
            input_ids=input_ids.long(),
            position_ids=position_ids.long(),
            token_type_ids=torch.zeros_like(input_ids).long(),
        )
        output = _to_bsd(model.embeddings(input_ids, position_ids))
    assert _psnr(reference, output) >= 90.0
    assert (reference - output).abs().max().item() <= 1e-5


def test_embed_graph_int8_node_is_dead_zero_point_not_table():
    """The embedding table input is f16; the only int8 node is a dead scalar."""
    embeddings = XLMRobertaEmbeddingsWithTableForiOS(64, 64).half().eval()
    input_ids, position_ids, _ = _inputs()
    table = torch.zeros(100, 1, 64, dtype=torch.float16)
    with torch.no_grad():
        program = torch.export.export(
            embeddings, args=(input_ids, position_ids, table)
        ).run_decompositions()
    placeholders = {
        node.name: node for node in program.graph.nodes if node.op == "placeholder"
    }
    table_node = placeholders["embedding_table"]
    assert table_node.meta["val"].dtype == torch.float16
    assert tuple(table_node.meta["val"].shape) == (100, 1, 64)
    int8_nodes = [
        node
        for node in program.graph.nodes
        if getattr(node.meta.get("val"), "dtype", None) == torch.int8
    ]
    assert len(int8_nodes) == 1
    zero_point = int8_nodes[0]
    assert zero_point.name == "p_gather_embeddings_zero_point"
    assert tuple(zero_point.meta["val"].shape) == ()
    assert len(zero_point.users) == 0


def _bidi_layer(query_tile_size: int) -> "XLMRobertaEncoderLayerForiOS":
    from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS

    return (
        XLMRobertaEncoderLayerForiOS(
            64,
            4,
            128,
            mask_mode="int32",
            attention_mode="bidi_tiled",
            query_tile_size=query_tile_size,
        )
        .half()
        .eval()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_bidi_tiled_q256_matches_full_query_bidi(dtype):
    """Splitting Q into 256-row tiles is algebraically identical to one Bidi call."""
    torch.manual_seed(0)
    tiled = _bidi_layer(256).to(dtype).eval()
    full = _bidi_layer(1024).to(dtype).eval()
    full.load_state_dict(tiled.state_dict())
    seq_len = 512  # exactly two 256-row tiles
    hidden = torch.randn(1, 64, 1, seq_len, dtype=dtype)
    attention_mask = torch.ones(1, seq_len, dtype=torch.int32)
    attention_mask[:, -64:] = 0  # right padding
    with torch.no_grad():
        tiled_out = tiled(hidden, attention_mask)
        full_out = full(hidden, attention_mask)
    threshold = 70.0 if dtype == torch.float32 else 55.0
    assert _psnr(full_out, tiled_out) >= threshold
    assert (full_out.float() - tiled_out.float()).abs().max().item() <= (
        1e-5 if dtype == torch.float32 else 1e-3
    )


def test_bidi_tiled_padding_invariance():
    layer = _bidi_layer(256).float().eval()
    seq_len = 512
    hidden = torch.randn(1, 64, 1, seq_len)
    attention_mask = torch.ones(1, seq_len, dtype=torch.int32)
    attention_mask[:, 448:] = 0
    randomized = hidden.clone()
    randomized[:, :, :, 448:] = torch.randn(1, 64, 1, 64)
    with torch.no_grad():
        base = layer(hidden, attention_mask)
        other = layer(randomized, attention_mask)
    assert (base[..., :448] - other[..., :448]).abs().max().item() <= 1e-6


def test_bidi_tiled_export_structure():
    layer = _bidi_layer(256)
    hidden = torch.zeros(1, 64, 1, 512, dtype=torch.float16)
    mask = torch.ones(1, 512, dtype=torch.int32)
    with torch.no_grad():
        program = torch.export.export(layer, args=(hidden, mask)).run_decompositions()
    max_rank, residues, float32_tensors = _graph_report(program)
    assert max_rank <= 4
    assert residues == []
    assert float32_tensors == 0


def test_additive_f16_mask_mode_matches_int32_layer():
    """F16 additive-mask entrypoint path equals the in-graph int32-cast path."""
    _, hf_model, _ = _models()
    int32_model = XLMRobertaEncoderForiOS.from_source_model(hf_model).half().eval()
    additive_model = XLMRobertaEncoderForiOS.from_source_model(
        hf_model, mask_mode="additive_f16"
    ).half().eval()
    mask_module = XLMRobertaMaskForiOS().half().eval()
    input_ids, position_ids, attention_mask = _inputs()
    with torch.no_grad():
        additive_mask = mask_module(attention_mask)
        reference = int32_model(input_ids, position_ids, attention_mask)
        output = additive_model(input_ids, position_ids, additive_mask)
    assert additive_mask.shape == (1, 32, 1, 1)
    assert additive_mask.dtype == torch.float16
    assert (reference - output).abs().max().item() <= 1e-5


def test_external_embedding_table_parity_with_hf():
    """The external word-table path (GatherEmbeddings) matches HF embeddings."""
    _, hf_model, _ = _models()
    embeddings = XLMRobertaEmbeddingsWithTableForiOS.from_source_model(hf_model)
    embeddings = embeddings.half().eval()
    table = hf_model.embeddings.word_embeddings.weight.data.half().unsqueeze(1)
    assert table.shape == (100, 1, 64)
    input_ids, position_ids, _ = _inputs()
    with torch.no_grad():
        reference = hf_model.embeddings(
            input_ids=input_ids.long(),
            position_ids=position_ids.long(),
            token_type_ids=torch.zeros_like(input_ids).long(),
        )
        output = _to_bsd(embeddings(input_ids, position_ids, table))
    # Both sides are fp16 (the real external-table path), so this is a
    # stricter setup than the fp32 embeddings test above; 60 dB is the gate.
    assert _psnr(reference, output) >= 60.0
    assert (reference.float() - output.float()).abs().max().item() <= 5e-3


@pytest.mark.parametrize("fully_valid", [False, True])
def test_fp32_parity_with_hf(fully_valid):
    """Right-padded and fully-valid masks must both match HF fp32."""
    _, hf_model, model = _models()
    input_ids, position_ids, attention_mask = _inputs(fully_valid=fully_valid)
    with torch.no_grad():
        reference = _hf_forward(hf_model, input_ids, position_ids, attention_mask)
        output = _to_bsd(model(input_ids, position_ids, attention_mask))
    assert _psnr(reference, output) >= 70.0
    assert (reference - output).abs().max().item() <= 1e-4


@pytest.mark.parametrize("gelu_variant", ["reauthored", "exact"])
def test_fp16_parity_with_hf(gelu_variant):
    _, hf_model, model = _models(gelu_variant=gelu_variant)
    model = model.half().eval()
    hf_model = hf_model.half().eval()
    input_ids, position_ids, attention_mask = _inputs()
    with torch.no_grad():
        reference = _hf_forward(hf_model, input_ids, position_ids, attention_mask)
        output = _to_bsd(model(input_ids, position_ids, attention_mask))
    assert _psnr(reference, output) >= 55.0
    assert (reference.float() - output.float()).abs().max().item() <= 5e-3


def test_cls_pooling_matches_hf_cls_and_is_normalized():
    _, hf_model, model = _models()
    input_ids, position_ids, attention_mask = _inputs()
    with torch.no_grad():
        reference = _hf_forward(hf_model, input_ids, position_ids, attention_mask)
        hidden = model(input_ids, position_ids, attention_mask)
        cls = model.cls_pooling(hidden)

    reference_cls = reference[:, 0]
    reference_cls = reference_cls / torch.clamp(
        reference_cls.norm(dim=-1, keepdim=True), min=1e-6
    )
    cosine = torch.nn.functional.cosine_similarity(cls, reference_cls, dim=-1)
    assert cosine.item() >= 0.9999
    assert torch.allclose(cls.norm(dim=-1), torch.ones(1), atol=1e-3)
    assert (cls - reference_cls).abs().max().item() <= 1e-3


def test_padding_token_ids_do_not_change_valid_positions():
    _, _, model = _models()
    input_ids, position_ids, attention_mask = _inputs()
    pad_positions = attention_mask[0] == 0
    valid_positions = attention_mask[0] == 1
    randomized = input_ids.clone()
    randomized[0, pad_positions] = torch.arange(
        50, 50 + int(pad_positions.sum()), dtype=torch.int32
    )
    with torch.no_grad():
        base = _to_bsd(model(input_ids, position_ids, attention_mask))
        other = _to_bsd(model(randomized, position_ids, attention_mask))
    max_delta = (base[:, valid_positions] - other[:, valid_positions]).abs().max().item()
    assert max_delta <= 1e-6


def _graph_report(exported_program):
    forbidden = {
        "matmul",
        "reshape",
        "unflatten",
        "tensor_split",
        "einsum",
    }
    max_rank = 0
    float32_tensors = 0
    residues: list[str] = []
    for node in exported_program.graph.nodes:
        if node.op == "call_function":
            target = str(node.target)
            if any(name in target for name in forbidden):
                residues.append(target)
        value = node.meta.get("val")
        values = value if isinstance(value, (list, tuple)) else [value]
        for tensor in values:
            shape = getattr(tensor, "shape", None)
            if shape is not None:
                max_rank = max(max_rank, len(shape))
            if getattr(tensor, "dtype", None) == torch.float32:
                float32_tensors += 1
    return max_rank, residues, float32_tensors


def test_export_graph_structure_for_each_entrypoint():
    _, _, model = _models()
    model = model.half().eval()
    input_ids, position_ids, attention_mask = _inputs()
    with torch.no_grad():
        hidden = model.embeddings(input_ids, position_ids)
        programs = {
            "embed": torch.export.export(model.embeddings, args=(input_ids, position_ids)),
            "layer": torch.export.export(model.layers[0], args=(hidden, attention_mask)),
            "cls": torch.export.export(model.cls_pooling, args=(hidden,)),
            "main": torch.export.export(model, args=(input_ids, position_ids, attention_mask)),
        }

    for name, exported_program in programs.items():
        exported_program = exported_program.run_decompositions()
        max_rank, residues, float32_tensors = _graph_report(exported_program)
        assert max_rank <= 4, f"{name}: max rank {max_rank}"
        assert residues == [], f"{name}: forbidden ops {residues}"
        assert float32_tensors == 0, f"{name}: {float32_tensors} Float32 tensors"


def test_torch_converter_smoke():
    from coreai_torch import TorchConverter

    from coreai_models.export.mlir_ops import (
        register_custom_torch_lowering,
        remove_functionalization,
    )

    _, _, model = _models()
    model = model.half().eval()
    input_ids, position_ids, attention_mask = _inputs()
    with torch.no_grad():
        exported_program = torch.export.export(
            model, args=(input_ids, position_ids, attention_mask)
        ).run_decompositions()
        remove_functionalization(exported_program)
        importer = TorchConverter().add_exported_program(
            exported_program,
            input_names=["input_ids", "position_ids", "attention_mask"],
        )
        register_custom_torch_lowering(importer)
        coreai_program = importer.to_coreai()
    assert coreai_program is not None
