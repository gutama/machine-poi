"""Collect per-head attention weights, queries and values for transport diagnostics.

``workspace_diagnostics`` holds the mathematics; this module extracts its inputs
from a loaded model, including models that share key/value states across layers.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn

from .activation_hooks import forward_hooks
from .workspace_diagnostics import summarize_attention_transport_heads

if TYPE_CHECKING:
    from .llm_wrapper import SteeredLLM

logger = logging.getLogger("machine_poi.attention_transport")


def kv_share_source_map(
    layer_types: List[str], num_layers: int, num_kv_shared_layers: int
) -> Dict[int, int]:
    """
    Map each KV-shared layer index to the layer whose key/value states it
    reuses.

    Architectures with cross-layer KV sharing (Gemma 4 / Gemma 3n) compute
    no k/v projections in their last num_kv_shared_layers layers; each such
    layer attends over the KV states produced by the LAST non-shared layer
    of the same attention type (mirrors store_full_length_kv in the
    transformers Gemma 4 implementation).

    Returns an empty dict when the model has no shared layers.
    """
    first_shared = num_layers - num_kv_shared_layers
    if num_kv_shared_layers <= 0 or first_shared <= 0:
        return {}
    # Configs are untrusted: bound the scan to the layer types actually
    # provided, and precompute each type's last non-shared occurrence.
    last_seen = {
        layer_type: idx
        for idx, layer_type in enumerate(layer_types[:first_shared])
    }
    return {
        layer_idx: last_seen[layer_types[layer_idx]]
        for layer_idx in range(first_shared, min(num_layers, len(layer_types)))
        if layer_types[layer_idx] in last_seen
    }


def _attention_module(llm: "SteeredLLM", layer_idx: int) -> Optional[nn.Module]:
    layer = llm._get_layer_module(layer_idx)
    return getattr(layer, "self_attn", None) or getattr(layer, "attention", None)


def _projection_modules(
    llm: "SteeredLLM", layer_indices: List[int]
) -> Tuple[Dict[int, nn.Module], Dict[int, nn.Module], Dict[int, int]]:
    """Find the query and value projections each measurable layer uses.

    Returns q_proj modules by layer, v_proj modules by source layer, and the
    map from measured layer to value source layer. The two differ only with
    cross-layer KV sharing. Layers without usable projections are skipped.
    """
    share_sources = llm._kv_share_sources()
    q_modules: Dict[int, nn.Module] = {}
    v_modules: Dict[int, nn.Module] = {}
    v_source: Dict[int, int] = {}
    for layer_idx in layer_indices:
        attention = _attention_module(llm, layer_idx)
        q_proj = getattr(attention, "q_proj", None)
        v_proj = getattr(attention, "v_proj", None)
        source_idx = layer_idx
        if v_proj is None:
            # Cross-layer KV sharing: use the value projections of the layer
            # whose KV states this layer attends over.
            source_idx = share_sources.get(layer_idx)
            if source_idx is not None:
                v_proj = getattr(_attention_module(llm, source_idx), "v_proj", None)
        if q_proj is None or v_proj is None:
            logger.warning(
                f"Layer {layer_idx}: could not resolve q_proj/v_proj, "
                "either directly or through a KV-share source layer; "
                "skipping transport diagnostics for this layer"
            )
            continue
        q_modules[layer_idx] = q_proj
        v_modules[source_idx] = v_proj
        v_source[layer_idx] = source_idx
    return q_modules, v_modules, v_source


def _split_heads(
    q: torch.Tensor, v: torch.Tensor, num_heads: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reshape [seq, heads * head_dim] projections to [num_heads, seq, head_dim].

    Raises:
        ValueError: If the dimensions do not describe a supported head layout
    """
    if q.shape[-1] % num_heads != 0:
        raise ValueError(
            f"q_proj dim {q.shape[-1]} not divisible by num_attention_heads {num_heads}"
        )
    head_dim = q.shape[-1] // num_heads
    if v.shape[-1] % head_dim != 0:
        raise ValueError(f"v_proj dim {v.shape[-1]} not divisible by head_dim {head_dim}")
    num_kv_heads = v.shape[-1] // head_dim
    q_heads = q.view(-1, num_heads, head_dim).transpose(0, 1)
    v_heads = v.view(-1, num_kv_heads, head_dim).transpose(0, 1)
    if num_kv_heads != num_heads:
        if num_kv_heads == 0 or num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads {num_heads} not a multiple of "
                f"num_key_value_heads {num_kv_heads}"
            )
        # Grouped-query attention: each KV head serves several query heads
        v_heads = v_heads.repeat_interleave(num_heads // num_kv_heads, dim=0)
    return q_heads, v_heads


def attention_transport_diagnostics(
    llm: "SteeredLLM",
    prompt: str,
    layers: Optional[List[int]] = None,
    eta: float = 1.0,
    max_loop_positions: int = 8,
) -> Dict[int, Dict[int, Any]]:
    """Per-layer, per-head transport diagnostics for one prompt.

    Implements :meth:`SteeredLLM.get_attention_transport_diagnostics`, which
    documents the arguments and holds the model lock around this call.
    """
    layer_indices = list(layers) if layers is not None else list(range(llm.num_layers))
    q_modules, v_modules, v_source = _projection_modules(llm, layer_indices)
    if not q_modules:
        return {}

    queries: Dict[int, torch.Tensor] = {}
    values: Dict[int, torch.Tensor] = {}

    def capture(store: Dict[int, torch.Tensor], layer_idx: int):
        def hook(module: nn.Module, inputs: Tuple, output: torch.Tensor):
            store[layer_idx] = output.detach()
        return hook

    hooks = [(module, capture(queries, idx)) for idx, module in q_modules.items()]
    hooks += [(module, capture(values, idx)) for idx, module in v_modules.items()]
    with forward_hooks(hooks), torch.no_grad():
        inputs = llm.tokenizer(prompt, return_tensors="pt").to(llm.model.device)
        outputs = llm.model(**inputs, output_attentions=True)

    if outputs.attentions is None:
        logger.warning(
            "Model returned no attention weights (attention implementation "
            "may not support output_attentions); try loading with "
            "attn_implementation='eager'"
        )
        return {}

    num_heads = llm._text_config_attr("num_attention_heads")
    diagnostics: Dict[int, Dict[int, Any]] = {}
    for layer_idx, source_idx in v_source.items():
        try:
            q_heads, v_heads = _split_heads(
                queries[layer_idx][0].float().cpu(),
                values[source_idx][0].float().cpu(),
                num_heads,
            )
        except ValueError as exc:
            logger.warning(f"Layer {layer_idx}: {exc}; skipping transport diagnostics")
            continue
        diagnostics[layer_idx] = summarize_attention_transport_heads(
            outputs.attentions[layer_idx][0].float().cpu(),  # [heads, seq, seq]
            q_heads,
            v_heads,
            eta=eta,
            max_loop_positions=max_loop_positions,
        )
    return diagnostics
