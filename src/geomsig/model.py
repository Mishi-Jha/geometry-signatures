"""Model loading and architecture introspection.

Different decoder-only families name their sub-modules differently. Instead of assuming a
layout, ``locate_modules`` searches the known layouts and fails loudly if none matches, so a
new model is never silently hooked at the wrong place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

# (path to decoder-layer list, name of the MLP sub-module inside a layer, path to final norm)
_KNOWN_LAYOUTS = [
    ("model.layers", "mlp", "model.norm"),                # Llama, Qwen2/3, Mistral, Gemma, Phi-3
    ("transformer.h", "mlp", "transformer.ln_f"),         # GPT-2, GPT-J, Falcon
    ("gpt_neox.layers", "mlp", "gpt_neox.final_layer_norm"),  # Pythia / GPT-NeoX
    ("model.decoder.layers", "fc2", "model.decoder.final_layer_norm"),  # OPT (fc2 = MLP out)
]


def _get(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass
class ModelModules:
    layers: nn.ModuleList
    mlps: list[nn.Module]
    final_norm: nn.Module
    lm_head: nn.Module
    layout: dict[str, str]

    @property
    def n_layers(self) -> int:
        return len(self.layers)


def locate_modules(model: nn.Module) -> ModelModules:
    for layers_path, mlp_name, norm_path in _KNOWN_LAYOUTS:
        try:
            layers = _get(model, layers_path)
            mlps = [getattr(layer, mlp_name) for layer in layers]
            norm = _get(model, norm_path)
        except AttributeError:
            continue
        head = model.get_output_embeddings()
        return ModelModules(layers, mlps, norm, head, {
            "decoder_layers": layers_path,
            "mlp_submodule": f"{layers_path}[i].{mlp_name}",
            "final_norm": norm_path,
            "layer_class": type(layers[0]).__name__,
            "mlp_class": type(mlps[0]).__name__,
            "norm_class": type(norm).__name__,
        })
    raise ValueError(
        f"Unsupported architecture {type(model).__name__}: add its layout to _KNOWN_LAYOUTS "
        "after inspecting print(model)."
    )


def load_model(model_cfg: dict[str, Any]):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_cfg.get("num_threads"):
        torch.set_num_threads(int(model_cfg["num_threads"]))
    dtype = getattr(torch, model_cfg.get("dtype", "float32"))
    tok = AutoTokenizer.from_pretrained(model_cfg["name"])
    model = AutoModelForCausalLM.from_pretrained(model_cfg["name"], dtype=dtype)
    model.to(model_cfg.get("device", "cpu")).eval()
    return model, tok


def answer_token_ids(tokenizer, answer_tokens: list[str]) -> list[int]:
    """Map answer strings (e.g. " A") to single token ids; refuse multi-token answers because
    scoring would then depend on more than one forward position."""
    ids = []
    for s in answer_tokens:
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"answer string {s!r} is not a single token for this tokenizer: {enc}")
        ids.append(enc[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"answer tokens collide: {dict(zip(answer_tokens, ids))}")
    return ids


def describe_model(model: nn.Module, mods: ModelModules) -> dict[str, Any]:
    cfg = model.config
    return {
        "model_class": type(model).__name__,
        "n_layers": mods.n_layers,
        "hidden_size": getattr(cfg, "hidden_size", None),
        "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        **mods.layout,
    }
