#!/usr/bin/env python3
"""Task #10 parity gate: reference embeddings + single XLM-R layer vs HF.

Strategy: tiny XLMRobertaConfig with random weights (seeded), one state dict loaded
into BOTH the HF model and our RefModel (identical key names). Compares:
  - position_ids against HF's own create_position_ids_from_input_ids (5 cases)
  - embedding output, every layer hidden state, every attention probability tensor
  - layer-0 intra-layer intermediates captured by forward hooks (q/k/v, dense, LNs, FFN)
  - right-padded batch, and the exact fp16 mask value (-65504)
  - fp32 and fp16 runs
  - a negative control: arange(0..L-1) position ids must diverge measurably
  - tokenizer fast/slow ids for the documented samples

No model weights are downloaded. Evidence: results/parity_tiny.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bge_m3_ref import (  # noqa: E402
    BgeM3RefModel,
    RefConfig,
    build_additive_attention_mask,
    create_position_ids_from_input_ids,
    functional_attention,
    functional_embeddings,
    functional_layer,
)

from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel  # noqa: E402
from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaEmbeddings  # noqa: E402

EVIDENCE_DIR = HERE.parent
HF_CONFIG_DIR = EVIDENCE_DIR / "hf-config"
TOKENIZER_PROBE = EVIDENCE_DIR / "tokenizer-probe.json"
RESULTS = HERE / "results"


def tiny_config() -> XLMRobertaConfig:
    return XLMRobertaConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=37,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=1,
        layer_norm_eps=1e-5,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )


def ref_config_from_hf(cfg: XLMRobertaConfig) -> RefConfig:
    return RefConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        intermediate_size=cfg.intermediate_size,
        max_position_embeddings=cfg.max_position_embeddings,
        type_vocab_size=cfg.type_vocab_size,
        layer_norm_eps=cfg.layer_norm_eps,
        hidden_act=cfg.hidden_act,
        pad_token_id=cfg.pad_token_id,
    )


def diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.detach().float()
    b = b.detach().float()
    d = (a - b).abs()
    denom = b.abs().clamp_min(1e-12)
    return {
        "max_abs": float(d.max().item()),
        "mean_abs": float(d.mean().item()),
        "max_rel": float((d / denom).max().item()),
        "cosine": float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()),
    }


def position_id_cases() -> dict:
    cases = {
        "no_pad": [0, 100, 2],
        "right_pad": [0, 100, 2, 1, 1],
        "left_pad": [1, 1, 0, 100, 2],
        "single": [0, 2],
        "pad_middle": [0, 5, 1, 6, 2, 1],
    }
    out = {}
    for name, ids in cases.items():
        t = torch.tensor([ids])
        ours = create_position_ids_from_input_ids(t)
        hf = XLMRobertaEmbeddings.create_position_ids_from_input_ids(t, 1)
        out[name] = {
            "input_ids": ids,
            "ours": ours.tolist()[0],
            "hf": hf.tolist()[0],
            "match": torch.equal(ours, hf),
        }
    # The canonical full-buffer case: token 0 (CLS) then 8191 content tokens.
    full_canonical = torch.cat([torch.tensor([[0]]), torch.arange(4, 4 + 8191).unsqueeze(0)], dim=1)
    pos = create_position_ids_from_input_ids(full_canonical)
    hf_pos = XLMRobertaEmbeddings.create_position_ids_from_input_ids(full_canonical, 1)
    out["full_8192_canonical"] = {
        "shape": list(full_canonical.shape),
        "min": int(pos.min()),
        "max": int(pos.max()),
        "first3": pos[0, :3].tolist(),
        "last3": pos[0, -3:].tolist(),
        "match_hf": torch.equal(pos, hf_pos),
    }
    return out


def layer0_intermediates_hf(hf_model, input_ids, attention_mask):
    """Capture HF layer-0 intermediates with hooks; returns dict of tensors."""
    layer = hf_model.encoder.layer[0]
    cap: dict[str, torch.Tensor] = {}

    def grab(name):
        def hook(module, inputs, output):
            cap[name] = output.detach() if isinstance(output, torch.Tensor) else output[0].detach()

        return hook

    handles = [
        layer.attention.self.query.register_forward_hook(grab("q")),
        layer.attention.self.key.register_forward_hook(grab("k")),
        layer.attention.self.value.register_forward_hook(grab("v")),
        layer.attention.output.dense.register_forward_hook(grab("attn_dense")),
        layer.attention.output.register_forward_hook(grab("attn_ln")),
        layer.intermediate.dense.register_forward_hook(grab("ffn_dense")),
        layer.intermediate.register_forward_hook(grab("ffn_gelu")),
        layer.output.dense.register_forward_hook(grab("ffn_out_dense")),
        layer.output.register_forward_hook(grab("ffn_ln")),
    ]
    emb = hf_model.embeddings(input_ids)
    additive = build_additive_attention_mask(attention_mask, emb.dtype)
    out = hf_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, output_attentions=True)
    for h in handles:
        h.remove()
    return emb.detach(), layer, cap, out


def layer0_intermediates_ref(layer, emb, additive, num_heads):
    """Run our functional layer step by step and return the same intermediate names."""
    b, l, c = emb.shape
    head_dim = c // num_heads
    q = layer.attention.self.query(emb)
    k = layer.attention.self.key(emb)
    v = layer.attention.self.value(emb)
    qh = q.view(b, l, num_heads, head_dim).transpose(1, 2)
    kh = k.view(b, l, num_heads, head_dim).transpose(1, 2)
    vh = v.view(b, l, num_heads, head_dim).transpose(1, 2)
    scores = torch.matmul(qh, kh.transpose(2, 3)) * (head_dim**-0.5) + additive
    probs = F.softmax(scores, dim=-1)
    ctx = torch.matmul(probs, vh).transpose(1, 2).contiguous().view(b, l, c)
    attn_dense = layer.attention.output.dense(ctx)
    attn_ln = layer.attention.output.LayerNorm(attn_dense + emb)
    ffn_dense = layer.intermediate.dense(attn_ln)
    ffn_gelu = F.gelu(ffn_dense)
    ffn_out_dense = layer.output.dense(ffn_gelu)
    ffn_ln = layer.output.LayerNorm(ffn_out_dense + attn_ln)
    return {
        "q": q,
        "k": k,
        "v": v,
        "probs": probs,
        "attn_dense": attn_dense,
        "attn_ln": attn_ln,
        "ffn_dense": ffn_dense,
        "ffn_gelu": ffn_gelu,
        "ffn_out_dense": ffn_out_dense,
        "ffn_ln": ffn_ln,
    }


def run_suite(dtype: torch.dtype) -> dict:
    torch.manual_seed(1234)
    hf_cfg = tiny_config()
    hf = XLMRobertaModel._from_config(hf_cfg, attn_implementation="eager")
    hf.eval()
    ref = BgeM3RefModel(ref_config_from_hf(hf_cfg))
    missing, unexpected = ref.load_state_dict(hf.state_dict(), strict=False)
    ref.eval()

    if dtype != torch.float32:
        hf = hf.to(dtype)
        ref = ref.to(dtype)

    # Batch with right padding, batch size 2. ids stay inside tiny vocab (100).
    input_ids = torch.tensor([[0, 5, 6, 7, 2, 1, 1], [0, 8, 9, 2, 1, 1, 1]])
    attention_mask = (input_ids != 1).long()

    with torch.no_grad():
        emb_hf, layer0, cap, hf_out = layer0_intermediates_hf(hf, input_ids, attention_mask)
        emb_ref, pos_ref = functional_embeddings(ref.embeddings, input_ids)
        additive_ref = build_additive_attention_mask(attention_mask, emb_ref.dtype)
        intra_ref = layer0_intermediates_ref(layer0, emb_ref, additive_ref, hf_cfg.num_attention_heads)

        ref_out = ref(input_ids=input_ids, attention_mask=attention_mask)

    cmp = {
        "state_dict_missing": list(missing),
        "state_dict_unexpected": list(unexpected),
        "embeddings": diff(emb_ref, emb_hf),
        "layer0": {name: diff(intra_ref[name], cap[name]) for name in intra_ref if name != "probs"},
        "layer0_probs": diff(intra_ref["probs"], hf_out.attentions[0]),
        "hidden_states": [diff(a, b) for a, b in zip(ref_out["hidden_states"], hf_out.hidden_states)],
        "last_hidden_state": diff(ref_out["last_hidden_state"], hf_out.last_hidden_state),
    }

    # Mask sensitivity: attention probabilities on pad keys must be exactly zero.
    probs = hf_out.attentions[0]
    pad_keys = attention_mask[0] == 0
    cmp["pad_key_prob_hf_max"] = float(probs[0, :, :, pad_keys].max().item())
    cmp["mask_fill_value"] = float(additive_ref.min().item())
    cmp["mask_expected_fill"] = float(torch.finfo(dtype).min)

    # Negative control: arange position ids must change the embedding output measurably.
    wrong_pos = torch.arange(input_ids.shape[1]).unsqueeze(0).expand_as(input_ids)
    emb_wrong, _ = functional_embeddings(ref.embeddings, input_ids, position_ids=wrong_pos)
    cmp["wrong_arange_position_control"] = diff(emb_wrong, emb_hf)

    # Same content, different padding length -> identical CLS (mask blocks pad keys).
    ids_a = torch.tensor([[0, 5, 6, 2]])
    ids_b = torch.tensor([[0, 5, 6, 2, 1, 1, 1]])
    with torch.no_grad():
        a = ref(ids_a, torch.ones_like(ids_a))["last_hidden_state"][:, 0]
        b = ref(ids_b, (ids_b != 1).long())["last_hidden_state"][:, 0]
    cmp["padding_length_invariance_cls"] = diff(a, b)
    return cmp


def tokenizer_checks() -> dict:
    expected = json.loads(TOKENIZER_PROBE.read_text())
    fast = AutoTokenizer.from_pretrained(str(HF_CONFIG_DIR), use_fast=True)
    out: dict = {
        "class": type(fast).__name__,
        "is_fast": bool(getattr(fast, "is_fast", False)),
        "samples": [],
    }
    try:
        from transformers import XLMRobertaTokenizer

        slow = XLMRobertaTokenizer(vocab_file=str(HF_CONFIG_DIR / "sentencepiece.bpe.model"))
        slow_ok = True
    except Exception as exc:  # record failure, do not fail the gate
        slow = None
        slow_ok = False
        out["slow_error"] = f"{type(exc).__name__}: {exc}"
    out["slow_available"] = slow_ok
    out["note"] = (
        "transformers 5.12.1 no longer ships a pure-Python SentencePiece slow tokenizer: "
        "XLMRobertaTokenizer subclasses TokenizersBackend. Loading sentencepiece.bpe.model "
        "through it yields <unk> for every piece (checked below), so it is not a usable "
        "slow path in this environment. FlagEmbedding's AutoTokenizer default (fast, "
        "tokenizer.json) is the authoritative path and matches the probe."
    )

    for sample in expected["samples"]:
        text = sample["text"]
        ids_fast = fast(text, add_special_tokens=True)["input_ids"]
        entry = {
            "text": text,
            "expected_ids": sample["ids"],
            "fast_ids": ids_fast,
            "fast_match": ids_fast == sample["ids"],
        }
        if slow is not None:
            # Not a usable SentencePiece path in 5.12.1; recorded for the record.
            ids_slow = slow(text, add_special_tokens=True)["input_ids"]
            entry["slow_ids"] = ids_slow
            entry["slow_match"] = ids_slow == sample["ids"]
        out["samples"].append(entry)
    if slow is not None:
        # Samples that contain literal special-token markup are not plain text; the
        # broken slow path may still emit raw ids for those. Characterize on plain text.
        plain = [
            s
            for s in out["samples"]
            if s["text"].strip()
            and "<s>" not in s["text"]
            and "</s>" not in s["text"]
            and "<mask>" not in s["text"]
            and s.get("slow_ids")
        ]
        out["slow_plaintext_all_unk"] = bool(plain) and all(
            all(tok_id == 3 for tok_id in s["slow_ids"][1:-1]) for s in plain
        )

    # Position ids over a tokenized PADDED batch (the form the graph will consume).
    batch = fast(
        ["Hello world", "你好，世界"],
        padding="max_length",
        max_length=8,
        truncation=True,
        return_tensors="pt",
    )
    pos = create_position_ids_from_input_ids(batch["input_ids"])
    pos_hf = XLMRobertaEmbeddings.create_position_ids_from_input_ids(batch["input_ids"], 1)
    out["padded_batch"] = {
        "input_ids": batch["input_ids"].tolist(),
        "attention_mask": batch["attention_mask"].tolist(),
        "position_ids": pos.tolist(),
        "match_hf": torch.equal(pos, pos_hf),
        # CLS sits at index 0 and is never padding, so its position id must be 2.
        "cls_position_is_2": bool(torch.all(pos[:, 0] == 2)),
        # Pad tokens use position id 1 (the padding row), never the last valid position.
        "pad_positions_are_1": bool(torch.all(pos[batch["attention_mask"] == 0] == 1)),
    }
    return out


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = {
        "description": "Task #10 tiny-config HF parity for BGE-M3 reference encoder",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "position_ids": position_id_cases(),
        "fp32": run_suite(torch.float32),
        "fp16": run_suite(torch.float16),
        "tokenizer": tokenizer_checks(),
    }
    # Fail loudly on real mismatches; allow fp16 slightly looser.
    def maxdiff(d):
        return max(v["max_abs"] for v in d.values()) if isinstance(d, dict) and all(isinstance(v, dict) for v in d.values()) else None

    f32 = report["fp32"]
    f16 = report["fp16"]
    checks = {
        "pos_ids_all_match": all(v["match"] for k, v in report["position_ids"].items() if k in ("no_pad", "right_pad", "left_pad", "single", "pad_middle")),
        "fp32_embeddings_lt_1e-5": f32["embeddings"]["max_abs"] < 1e-5,
        "fp32_hidden_lt_1e-4": max(h["max_abs"] for h in f32["hidden_states"]) < 1e-4,
        "fp32_layer0_probs_lt_1e-6": f32["layer0_probs"]["max_abs"] < 1e-6,
        "fp32_layer0_intermediates_lt_1e-4": max(v["max_abs"] for v in f32["layer0"].values()) < 1e-4,
        "fp16_hidden_lt_2e-2": max(h["max_abs"] for h in f16["hidden_states"]) < 2e-2,
        "fp16_cosine_gt_0.999": min(h["cosine"] for h in f16["hidden_states"]) > 0.999,
        "mask_is_dtype_finfo_min_fp32": f32["mask_fill_value"] == f32["mask_expected_fill"],
        "mask_is_dtype_finfo_min_fp16": f16["mask_fill_value"] == f16["mask_expected_fill"],
        "pad_key_probs_zero_fp32": f32["pad_key_prob_hf_max"] == 0.0,
        "pad_key_probs_zero_fp16": f16["pad_key_prob_hf_max"] == 0.0,
        "wrong_arange_control_detects": f32["wrong_arange_position_control"]["max_abs"] > 1e-3,
        "padding_length_invariance_cls": f32["padding_length_invariance_cls"]["max_abs"] < 1e-5,
        "tokenizer_fast_match": all(s["fast_match"] for s in report["tokenizer"]["samples"]),
        # Slow path is unusable in transformers 5.12.1 (TokenizersBackend, all <unk>);
        # pass only if it is either matching or explicitly characterized as broken.
        "tokenizer_slow_ok_or_documented_broken": (
            (not report["tokenizer"]["slow_available"])
            or all(s.get("slow_match") for s in report["tokenizer"]["samples"])
            or bool(report["tokenizer"].get("slow_plaintext_all_unk"))
        ),
        "tokenizer_padded_positions_match": report["tokenizer"]["padded_batch"]["match_hf"],
    }
    report["checks"] = checks
    report["all_pass"] = all(checks.values())
    out_path = RESULTS / "parity_tiny.json"
    out_path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(checks, indent=1))
    print("evidence:", out_path)
    if not report["all_pass"]:
        # Print a condensed view of failures for quick diagnosis.
        print(json.dumps({k: v for k, v in report.items() if k in ("fp32", "fp16")}, indent=1)[:12000])
        sys.exit(1)


if __name__ == "__main__":
    main()
