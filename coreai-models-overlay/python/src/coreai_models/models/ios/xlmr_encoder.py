# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Re-authored XLM-RoBERTa / BGE-M3 encoder in BC1S layout for iOS.

Architecture facts pinned by the HF 4.33 source snapshot and the #11 reference:

* embeddings: ``word + token_type + position`` then one LayerNorm (post-LN);
* 24 encoder layers, each ``LN -> q/k/v -> attention -> out -> residual`` and
  ``LN -> fc1 -> GELU -> fc2 -> residual`` (post-LN, dropout off at inference);
* **no final LayerNorm**: ``last_hidden_state`` is the output of the last layer;
* bidirectional attention with a key-only additive padding mask;
* RoBERTa position ids are ``(cumsum(input_ids != pad) + past) * mask + pad``,
  i.e. the first real token has id 2 and pad positions have id 1. The graph
  takes ``position_ids`` as an int32 input; it never builds them internally.

ANE layout is BC1S ``(B, C, 1, S)``. Attention uses ``BlockedSDPA`` with a
key-only additive mask of shape ``(1, S, 1, 1)`` (dim1 is the key axis). The
``(1, 1, 1, S)`` layout belongs to ``BidirectionalSDPA`` and is *not*
interchangeable: ``BlockedSDPA`` slices dim1 per key block and would see an
empty mask from the second block on.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from coreai_models.primitives.ios.bidirectional_sdpa import BidirectionalSDPA
from coreai_models.primitives.ios.embedding import GatherEmbeddings
from coreai_models.primitives.ios.gelu import GELUReauthored
from coreai_models.primitives.ios.layer_norm import LayerNormReauthored
from coreai_models.primitives.ios.sdpa import BlockedSDPA

#: fp16-safe stand-in for ``-inf``; matches ``BlockedSDPA`` / ``SDPA``.
FP16_NEG_INF = -40000.0

#: Default LayerNorm epsilon for XLM-R / BGE-M3.
DEFAULT_LAYER_NORM_EPS = 1e-5

#: Default L2-normalization floor for the CLS embedding.
DEFAULT_NORMALIZE_EPS = 1e-6


class GELUExact(nn.Module):
    """Exact (erf) GELU, kept as an opt-in fallback variant.

    BGE-M3's ``hidden_act`` is ``gelu`` (exact). The default recipe stays on
    ``GELUReauthored`` because #8 measured its ANE lowering at a lower peak
    liveness; the exact variant is available for real-weight parity decisions.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate="none")


def build_key_only_additive_mask(
    attention_mask: torch.Tensor,
    dtype: torch.dtype,
    neg_fill: torch.Tensor,
) -> torch.Tensor:
    """Convert an int32 ``(1, S)`` 1/0 mask to ``BlockedSDPA``'s ``(1, S, 1, 1)``.

    ``neg_fill`` is a registered fp16 buffer holding ``-40000``; the ``.to``
    keeps the model's dtype for fp32 parity tests. ``torch.ones_like`` is used
    instead of a Python ``1 - mask`` so the graph does not gain an int64
    constant.
    """
    mask = attention_mask.to(dtype)
    neg = neg_fill.to(dtype=dtype, device=mask.device)
    additive = (torch.ones_like(mask) - mask) * neg
    return additive.unsqueeze(2).unsqueeze(3)


def position_ids_from_input_ids(
    input_ids: torch.Tensor, padding_idx: int = 1
) -> torch.Tensor:
    """HF RoBERTa/XLM-R position ids: ``cumsum(ids != pad) * mask + pad``.

    With ``pad=1``: ``[0, id, 2, 1, 1] -> [2, 3, 4, 1, 1]``. 8192 valid tokens
    produce ids ``2..8193`` and need a 8194-row position table.
    """
    mask = input_ids.ne(padding_idx).to(torch.int32)
    return (torch.cumsum(mask, dim=1) * mask + padding_idx).to(torch.int32)


class XLMRobertaEmbeddingsForiOS(nn.Module):
    """Word + position + constant token-type embeddings, then post-LN.

    The token-type table has a single row but is **not** zero in BGE-M3
    (``abs_max`` ≈ 0.1996); it is registered as a ``(1, 1, D)`` constant and
    added before the LayerNorm, never folded into the word table.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        max_position_embeddings: int,
        layer_norm_eps: float = DEFAULT_LAYER_NORM_EPS,
    ) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.register_buffer(
            "token_type_embedding",
            torch.zeros(1, 1, hidden_size, dtype=torch.float32),
            persistent=False,
        )
        self.layer_norm = LayerNormReauthored(hidden_size, eps=layer_norm_eps)

    def forward(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        word = self.word_embeddings(input_ids)  # (1, S, D)
        position = self.position_embeddings(position_ids)  # (1, S, D)
        hidden_states = word + position + self.token_type_embedding
        # (1, S, D) -> BC1S (1, D, 1, S) *before* LayerNormReauthored, which
        # normalizes dim=1; normalizing (1, S, D) would normalize S instead.
        hidden_states = hidden_states.permute(0, 2, 1).unsqueeze(2)
        return self.layer_norm(hidden_states)


class XLMRobertaEmbeddingsWithTableForiOS(nn.Module):
    """Embeddings with the word table supplied as a graph input.

    The BGE-M3 vocabulary table is 250002 x 1024 (512 MB fp16 / 256 MB int8),
    so the full asset keeps it external. ``GatherEmbeddings`` handles fp16
    tables directly and int8 tables through ``coreai::fused_dequant_gather_reshape``
    with a per-tensor ``scale``. ``position_embeddings``, the token-type
    constant and the embedding LayerNorm stay in the graph.

    Inputs: ``input_ids`` int32 (1,S), ``position_ids`` int32 (1,S),
    ``embedding_table`` (V,1,D) contiguous. Output: BC1S (1,D,1,S).
    """

    def __init__(
        self,
        hidden_size: int,
        max_position_embeddings: int,
        layer_norm_eps: float = DEFAULT_LAYER_NORM_EPS,
    ) -> None:
        super().__init__()
        self.gather_embeddings = GatherEmbeddings()
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.register_buffer(
            "token_type_embedding",
            torch.zeros(1, 1, 1, hidden_size, dtype=torch.float32),
            persistent=False,
        )
        self.layer_norm = LayerNormReauthored(hidden_size, eps=layer_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        embedding_table: torch.Tensor,
    ) -> torch.Tensor:
        word = self.gather_embeddings(input_ids, embedding_table)  # (1, S, 1, D)
        position = self.position_embeddings(position_ids).unsqueeze(2)  # (1, S, 1, D)
        hidden_states = word + position + self.token_type_embedding
        hidden_states = hidden_states.permute(0, 3, 2, 1)  # BC1S (1, D, 1, S)
        return self.layer_norm(hidden_states)

    @classmethod
    def from_source_model(
        cls, source_model: nn.Module, num_layers: int | None = None
    ) -> XLMRobertaEmbeddingsWithTableForiOS:
        """Copy position/token-type weights and LN from a HF XLMRobertaModel."""
        base = getattr(source_model, "roberta", source_model)
        config = base.config
        embeddings = cls(
            hidden_size=config.hidden_size,
            max_position_embeddings=config.max_position_embeddings,
            layer_norm_eps=config.layer_norm_eps,
        )
        hf_embeddings = base.embeddings
        embeddings.position_embeddings.weight.data = (
            hf_embeddings.position_embeddings.weight.data.clone()
        )
        embeddings.token_type_embedding.data = (
            hf_embeddings.token_type_embeddings.weight.data.reshape(
                1, 1, 1, config.hidden_size
            ).clone()
        )
        embeddings.layer_norm = LayerNormReauthored.from_torch_layer_norm(
            hf_embeddings.LayerNorm
        )
        return embeddings

    @staticmethod
    def hf_state_dict_keys(prefix: str = "embeddings.") -> tuple[str, ...]:
        """Checkpoint keys consumed by this module (word table included).

        ``prefix`` is the full embeddings prefix (``"embeddings."`` or
        ``"roberta.embeddings."``). The word table is returned even though it
        is external to the graph: the builder extracts it to a separate FP16
        buffer, so a complete inventory must account for it here.
        """
        prefix = prefix if prefix.endswith(".") else prefix + "."
        return (
            prefix + "word_embeddings.weight",
            prefix + "position_embeddings.weight",
            prefix + "token_type_embeddings.weight",
            prefix + "LayerNorm.weight",
            prefix + "LayerNorm.bias",
        )

    def load_hf_state_dict(self, state_dict, prefix: str = "embeddings.") -> None:
        """Copy embedding-block tensors from a HF-named state dict.

        The word table is intentionally not copied; the caller extracts it to
        the external FP16 buffer. Values are copied (not referenced) so a
        lazily mmapped FP32 checkpoint is released tensor by tensor.

        ``prefix`` is the full embeddings prefix (e.g. ``"embeddings."``).
        """
        prefix = prefix if prefix.endswith(".") else prefix + "."

        def value(name: str) -> torch.Tensor:
            return state_dict[prefix + name].detach()

        position = self.position_embeddings.weight
        position.data.copy_(value("position_embeddings.weight").to(dtype=position.dtype))
        token_type = self.token_type_embedding
        token_type.data.copy_(
            value("token_type_embeddings.weight")
            .reshape(1, 1, 1, -1)
            .to(dtype=token_type.dtype)
        )
        self.layer_norm.weight.data.copy_(
            value("LayerNorm.weight").reshape(1, -1, 1, 1).to(self.layer_norm.weight.dtype)
        )
        self.layer_norm.bias.data.copy_(
            value("LayerNorm.bias").reshape(1, -1, 1, 1).to(self.layer_norm.bias.dtype)
        )


class XLMRobertaSelfAttentionForiOS(nn.Module):
    """Multi-head bidirectional self-attention with BC1S Conv2d projections.

    ``mask_mode`` selects the layer boundary contract:

    * ``"int32"`` (default, #15): input is an int32 1/0 mask ``(1,S)`` and the
      additive f16 ``(1,S,1,1)`` mask is built inside the graph. This is the
      contract used by the current bundle, but the int32->f16 ``_to_copy``
      produces an ANE-partition F32 I/O warning (quantified in #18).
    * ``"additive_f16"``: input is already the f16 ``(1,S,1,1)`` additive mask;
      the cast is removed from the layer graph so the mask entrypoint/runtime
      owns it. This is the candidate elimination path for the F32 warning.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        block_size: int = 1024,
        mask_mode: str = "int32",
        attention_mode: str = "blocked",
        query_tile_size: int = 256,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            msg = f"hidden_size {hidden_size} is not divisible by num_heads {num_heads}"
            raise ValueError(msg)
        if mask_mode not in ("int32", "additive_f16"):
            msg = f"mask_mode must be 'int32' or 'additive_f16', got {mask_mode!r}"
            raise ValueError(msg)
        if attention_mode not in ("blocked", "bidi_tiled"):
            msg = f"attention_mode must be 'blocked' or 'bidi_tiled', got {attention_mode!r}"
            raise ValueError(msg)
        if query_tile_size <= 0:
            raise ValueError(f"query_tile_size must be positive, got {query_tile_size}")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.mask_mode = mask_mode
        self.attention_mode = attention_mode
        self.query_tile_size = query_tile_size
        self.query = nn.Conv2d(hidden_size, hidden_size, kernel_size=1, bias=True)
        self.key = nn.Conv2d(hidden_size, hidden_size, kernel_size=1, bias=True)
        self.value = nn.Conv2d(hidden_size, hidden_size, kernel_size=1, bias=True)
        self.output_dense = nn.Conv2d(hidden_size, hidden_size, kernel_size=1, bias=True)
        if attention_mode == "bidi_tiled":
            # q tile 256 <= the 576 chunk threshold, so each tile takes
            # BidirectionalSDPA._standard_forward and never hits its chunk bug.
            self.sdpa = BidirectionalSDPA(
                num_heads=num_heads,
                head_dim=self.head_dim,
                query_chunk_size=576,
            )
        else:
            self.sdpa = BlockedSDPA(head_dim=self.head_dim, block_size=block_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        neg_fill: torch.Tensor,
    ) -> torch.Tensor:
        if self.mask_mode == "additive_f16":
            mask = attention_mask
        else:
            mask = build_key_only_additive_mask(
                attention_mask, dtype=hidden_states.dtype, neg_fill=neg_fill
            )
        query = self.query(hidden_states)
        key = self.key(hidden_states)
        value = self.value(hidden_states)
        if self.attention_mode == "bidi_tiled":
            # Boundary additive mask is (1,S,1,1); Bidi expects (1,1,1,S).
            bidi_mask = mask.permute(0, 2, 3, 1)
            seq_len = query.shape[3]
            tiles = []
            for start in range(0, seq_len, self.query_tile_size):
                end = min(start + self.query_tile_size, seq_len)
                tiles.append(self.sdpa(query[:, :, :, start:end], key, value, bidi_mask))
            context = torch.cat(tiles, dim=3)
        else:
            context = self.sdpa(query, key, value, mask)
        return self.output_dense(context)


class XLMRobertaMaskForiOS(nn.Module):
    """Tiny entrypoint: int32 (1,S) 1/0 mask -> f16 additive (1,S,1,1).

    Isolating the int32->f16 cast here keeps the large layer graphs free of
    the mask-cast partition that triggers the F32 I/O / MPSGraph fallback.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "_neg_fill", torch.tensor([FP16_NEG_INF], dtype=torch.float16), persistent=False
        )

    def forward(self, attention_mask: torch.Tensor) -> torch.Tensor:
        return build_key_only_additive_mask(
            attention_mask, dtype=torch.float16, neg_fill=self._neg_fill
        )


class XLMRobertaEncoderLayerForiOS(nn.Module):
    """One post-LN XLM-R encoder layer in BC1S layout.

    Computation order matches HF ``XLMRobertaLayer``::

        ln1 -> attn -> out -> residual
        ln2 -> fc1 -> gelu -> fc2 -> residual

    There is no ``dropout`` module: iOS inference is eval-only.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        block_size: int = 1024,
        layer_norm_eps: float = DEFAULT_LAYER_NORM_EPS,
        gelu_variant: str = "reauthored",
        mask_mode: str = "int32",
        attention_mode: str = "blocked",
        query_tile_size: int = 256,
    ) -> None:
        super().__init__()
        if gelu_variant not in ("reauthored", "exact"):
            msg = f"gelu_variant must be 'reauthored' or 'exact', got {gelu_variant!r}"
            raise ValueError(msg)
        self.self_attention = XLMRobertaSelfAttentionForiOS(
            hidden_size,
            num_heads,
            block_size=block_size,
            mask_mode=mask_mode,
            attention_mode=attention_mode,
            query_tile_size=query_tile_size,
        )
        self.attention_layer_norm = LayerNormReauthored(hidden_size, eps=layer_norm_eps)
        self.intermediate = nn.Conv2d(hidden_size, intermediate_size, kernel_size=1, bias=True)
        self.activation = GELUReauthored() if gelu_variant == "reauthored" else GELUExact()
        self.output = nn.Conv2d(intermediate_size, hidden_size, kernel_size=1, bias=True)
        self.output_layer_norm = LayerNormReauthored(hidden_size, eps=layer_norm_eps)
        self.register_buffer(
            "_neg_fill", torch.tensor([FP16_NEG_INF], dtype=torch.float16), persistent=False
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # HF XLMRobertaLayer is post-LN. In particular there is no LayerNorm
        # before attention; the attention LN applies after the residual add.
        residual = hidden_states
        attended = self.self_attention(hidden_states, attention_mask, self._neg_fill)
        hidden_states = self.attention_layer_norm(residual + attended)

        residual = hidden_states
        hidden_states = self.intermediate(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.output(hidden_states)
        return self.output_layer_norm(residual + hidden_states)

    @classmethod
    def from_hf_layer(
        cls,
        hf_layer: nn.Module,
        block_size: int = 1024,
        gelu_variant: str = "reauthored",
        mask_mode: str = "int32",
        attention_mode: str = "blocked",
        query_tile_size: int = 256,
    ) -> XLMRobertaEncoderLayerForiOS:
        """Build from a HF ``XLMRobertaLayer`` (transformers 4.33 / 5.x layout)."""
        attention = hf_layer.attention
        self_attn = attention.self
        hidden_size = self_attn.query.in_features
        num_heads = hf_layer.attention.self.num_attention_heads
        intermediate_size = hf_layer.intermediate.dense.out_features

        layer = cls(
            hidden_size=hidden_size,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            block_size=block_size,
            layer_norm_eps=attention.output.LayerNorm.eps,
            gelu_variant=gelu_variant,
            mask_mode=mask_mode,
            attention_mode=attention_mode,
            query_tile_size=query_tile_size,
        )

        for name, hf_linear in (
            ("query", self_attn.query),
            ("key", self_attn.key),
            ("value", self_attn.value),
            ("output_dense", attention.output.dense),
        ):
            conv = getattr(layer.self_attention, name)
            conv.weight.data = hf_linear.weight.data.reshape(
                hf_linear.out_features, hf_linear.in_features, 1, 1
            )
            conv.bias.data = hf_linear.bias.data.clone()

        layer.attention_layer_norm = LayerNormReauthored.from_torch_layer_norm(
            attention.output.LayerNorm
        )

        layer.intermediate.weight.data = hf_layer.intermediate.dense.weight.data.reshape(
            intermediate_size, hidden_size, 1, 1
        )
        layer.intermediate.bias.data = hf_layer.intermediate.dense.bias.data.clone()

        layer.output.weight.data = hf_layer.output.dense.weight.data.reshape(
            hidden_size, intermediate_size, 1, 1
        )
        layer.output.bias.data = hf_layer.output.dense.bias.data.clone()

        layer.output_layer_norm = LayerNormReauthored.from_torch_layer_norm(
            hf_layer.output.LayerNorm
        )
        return layer

    @staticmethod
    def hf_state_dict_keys(prefix: str = "encoder.layer.0.") -> tuple[str, ...]:
        """All checkpoint keys consumed by one layer (16 tensors).

        ``prefix`` is the full layer prefix, e.g. ``"encoder.layer.7."`` or
        ``"roberta.encoder.layer.7."``.
        """
        prefix = prefix if prefix.endswith(".") else prefix + "."
        return tuple(
            prefix + name
            for name in (
                "attention.self.query.weight",
                "attention.self.query.bias",
                "attention.self.key.weight",
                "attention.self.key.bias",
                "attention.self.value.weight",
                "attention.self.value.bias",
                "attention.output.dense.weight",
                "attention.output.dense.bias",
                "attention.output.LayerNorm.weight",
                "attention.output.LayerNorm.bias",
                "intermediate.dense.weight",
                "intermediate.dense.bias",
                "output.dense.weight",
                "output.dense.bias",
                "output.LayerNorm.weight",
                "output.LayerNorm.bias",
            )
        )

    def load_hf_state_dict(self, state_dict, prefix: str = "encoder.layer.0.") -> None:
        """Copy one HF ``XLMRobertaLayer`` from a flat state dict.

        Mirrors :meth:`from_hf_layer` (Linear -> 1x1 Conv2d reshape, post-LN
        names) but takes plain tensors, so a lazily mmapped FP32 checkpoint is
        cast to the module dtype tensor by tensor instead of building a full
        HF model.
        """
        prefix = prefix if prefix.endswith(".") else prefix + "."

        def value(name: str) -> torch.Tensor:
            return state_dict[prefix + name].detach()

        def copy_conv(conv: nn.Conv2d, name: str) -> None:
            weight = value(name + ".weight")
            if weight.shape != torch.Size(conv.weight.shape[:2]):
                msg = (
                    f"{prefix}{name}.weight has shape {tuple(weight.shape)}, "
                    f"expected {tuple(conv.weight.shape[:2])}"
                )
                raise ValueError(msg)
            conv.weight.data.copy_(
                weight.reshape(*conv.weight.shape).to(dtype=conv.weight.dtype)
            )
            conv.bias.data.copy_(
                value(name + ".bias").reshape(*conv.bias.shape).to(dtype=conv.bias.dtype)
            )

        def copy_layer_norm(norm: LayerNormReauthored, name: str) -> None:
            norm.weight.data.copy_(
                value(name + ".weight")
                .reshape(1, -1, 1, 1)
                .to(dtype=norm.weight.dtype)
            )
            norm.bias.data.copy_(
                value(name + ".bias")
                .reshape(1, -1, 1, 1)
                .to(dtype=norm.bias.dtype)
            )

        copy_conv(self.self_attention.query, "attention.self.query")
        copy_conv(self.self_attention.key, "attention.self.key")
        copy_conv(self.self_attention.value, "attention.self.value")
        copy_conv(
            self.self_attention.output_dense, "attention.output.dense"
        )
        copy_layer_norm(
            self.attention_layer_norm, "attention.output.LayerNorm"
        )
        copy_conv(self.intermediate, "intermediate.dense")
        copy_conv(self.output, "output.dense")
        copy_layer_norm(self.output_layer_norm, "output.LayerNorm")


class XLMRobertaClsPoolingForiOS(nn.Module):
    """CLS pooling + L2 normalization for the dense BGE-M3 embedding.

    ``max(norm, eps)`` is used instead of ``F.normalize(eps=1e-12)``: 1e-12
    underflows to zero in fp16 and would divide by zero for an all-zero CLS.
    """

    def __init__(self, normalize_eps: float = DEFAULT_NORMALIZE_EPS) -> None:
        super().__init__()
        self.register_buffer(
            "_normalize_eps",
            torch.tensor([normalize_eps], dtype=torch.float16),
            persistent=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # (1, D, 1, S) -> CLS row at position 0 -> (1, D, 1, 1) -> (1, D).
        # Use slices (not integer indices) to keep the intermediate rank-4:
        # an integer index would drop the dim before the squeeze.
        cls = hidden_states[:, :, 0:1, 0:1]
        norm = torch.sqrt(torch.sum(cls * cls, dim=1, keepdim=True))
        eps = self._normalize_eps.to(dtype=hidden_states.dtype, device=hidden_states.device)
        normalized = cls / torch.maximum(norm, eps)
        return normalized.squeeze(2).squeeze(2)


class XLMRobertaEncoderForiOS(nn.Module):
    """Full XLM-R / BGE-M3 encoder (24 layers in the real model).

    Inputs are int32 and static for one export shape:
    ``input_ids (1, S)``, ``position_ids (1, S)``, ``attention_mask (1, S)``.
    ``position_ids`` must already follow the HF cumsum rule; the graph does
    not build them. The output is ``last_hidden_state`` in BC1S ``(1, D, 1, S)``
    and includes padding positions (downstream code applies the mask).

    Note: HF XLM-R has **no final LayerNorm**; don't add one. The last layer's
    post-LN output is the model output.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        intermediate_size: int,
        max_position_embeddings: int,
        block_size: int = 1024,
        layer_norm_eps: float = DEFAULT_LAYER_NORM_EPS,
        gelu_variant: str = "reauthored",
        normalize_eps: float = DEFAULT_NORMALIZE_EPS,
        mask_mode: str = "int32",
        attention_mode: str = "blocked",
        query_tile_size: int = 256,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embeddings = XLMRobertaEmbeddingsForiOS(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_position_embeddings=max_position_embeddings,
            layer_norm_eps=layer_norm_eps,
        )
        self.layers = nn.ModuleList(
            [
                XLMRobertaEncoderLayerForiOS(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    intermediate_size=intermediate_size,
                    block_size=block_size,
                    layer_norm_eps=layer_norm_eps,
                    gelu_variant=gelu_variant,
                    mask_mode=mask_mode,
                    attention_mode=attention_mode,
                    query_tile_size=query_tile_size,
                )
                for _ in range(num_layers)
            ]
        )
        self.cls_pooling = XLMRobertaClsPoolingForiOS(normalize_eps=normalize_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embeddings(input_ids, position_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        return hidden_states

    def forward_with_cls(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(last_hidden_state, cls_embedding)`` for the dense path."""
        hidden_states = self.forward(input_ids, position_ids, attention_mask)
        return hidden_states, self.cls_pooling(hidden_states)

    @classmethod
    def from_source_model(
        cls,
        source_model: nn.Module,
        *,
        num_layers: int | None = None,
        block_size: int = 1024,
        gelu_variant: str = "reauthored",
        mask_mode: str = "int32",
        attention_mode: str = "blocked",
        query_tile_size: int = 256,
    ) -> XLMRobertaEncoderForiOS:
        """Copy weights from a HF ``XLMRobertaModel`` (or a wrapped ``.roberta``).

        The caller decides dtype: pass a fp16 source model or call ``.half()``
        afterwards. No dropout is carried over.
        """
        base = getattr(source_model, "roberta", source_model)
        if not hasattr(base, "embeddings") or not hasattr(base, "encoder"):
            msg = (
                "expected a HF XLMRobertaModel-like object with .embeddings and "
                f".encoder, got {type(source_model).__name__}"
            )
            raise TypeError(msg)
        config = base.config
        hf_layers = list(base.encoder.layer)
        if num_layers is not None:
            hf_layers = hf_layers[:num_layers]
        else:
            num_layers = len(hf_layers)

        encoder = cls(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            num_layers=num_layers,
            num_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            max_position_embeddings=config.max_position_embeddings,
            block_size=block_size,
            layer_norm_eps=config.layer_norm_eps,
            gelu_variant=gelu_variant,
            mask_mode=mask_mode,
            attention_mode=attention_mode,
            query_tile_size=query_tile_size,
        )

        hf_embeddings = base.embeddings
        encoder.embeddings.word_embeddings.weight.data = (
            hf_embeddings.word_embeddings.weight.data.clone()
        )
        encoder.embeddings.position_embeddings.weight.data = (
            hf_embeddings.position_embeddings.weight.data.clone()
        )
        encoder.embeddings.token_type_embedding.data = (
            hf_embeddings.token_type_embeddings.weight.data.reshape(
                1, 1, config.hidden_size
            ).clone()
        )
        encoder.embeddings.layer_norm = LayerNormReauthored.from_torch_layer_norm(
            hf_embeddings.LayerNorm
        )

        for index, hf_layer in enumerate(hf_layers):
            encoder.layers[index] = XLMRobertaEncoderLayerForiOS.from_hf_layer(
                hf_layer,
                block_size=block_size,
                gelu_variant=gelu_variant,
                mask_mode=mask_mode,
                attention_mode=attention_mode,
                query_tile_size=query_tile_size,
            )
        return encoder
