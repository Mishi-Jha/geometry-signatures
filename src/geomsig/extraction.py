"""Hidden-representation extraction with forward hooks.

Extracted activations (last prompt token only), for every decoder layer i = 1..L:

* ``residual`` - the output of decoder block i, i.e. the residual stream after the block's
  attention and MLP updates have been added:  h_i = h_{i-1} + attn_i(...) + mlp_i(...).
  (For pre-norm models such as Qwen2/Llama this is *not* normalised. Note that HF's
  ``output_hidden_states`` returns the final-norm-applied state for the last layer; our hook
  returns the raw block output for every layer, including the last.)
* ``mlp`` - the output of block i's MLP sub-module (for Qwen2: ``down_proj(act(gate) * up)``),
  i.e. the update the MLP writes into the residual stream, before the addition.

The embedding output is not stored: at the last position every prompt ends with the same
token (":" of "Answer:"), so all embedding vectors are identical and ID is undefined there.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .model import ModelModules

SITES = ("residual", "mlp")


def _last_token(output) -> torch.Tensor:
    t = output[0] if isinstance(output, (tuple, list)) else output
    if t.dim() == 3:   # (batch, seq, d) - batch size is always 1 here
        return t[0, -1]
    if t.dim() == 2:   # (seq, d) e.g. flattened OPT fc2 output
        return t[-1]
    raise ValueError(f"unexpected activation shape {tuple(t.shape)}")


class ActivationRecorder:
    """Registers hooks that capture the last-token vector at each requested site and layer."""

    def __init__(self, mods: ModelModules, sites=SITES):
        unknown = set(sites) - set(SITES)
        if unknown:
            raise ValueError(f"unknown extraction sites {unknown}; valid: {SITES}")
        self.mods, self.sites = mods, tuple(sites)
        self.buffers: dict[str, list[torch.Tensor | None]] = {}
        self._handles = []

    def _hook(self, site: str, layer: int):
        def fn(module, inputs, output):
            self.buffers[site][layer] = _last_token(output).detach().float().cpu()
        return fn

    @contextmanager
    def attached(self):
        targets = {"residual": self.mods.layers, "mlp": self.mods.mlps}
        try:
            for site in self.sites:
                for i, module in enumerate(targets[site]):
                    self._handles.append(module.register_forward_hook(self._hook(site, i)))
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles.clear()

    def reset(self) -> None:
        self.buffers = {s: [None] * self.mods.n_layers for s in self.sites}

    def collect(self) -> dict[str, np.ndarray]:
        out = {}
        for site, vecs in self.buffers.items():
            if any(v is None for v in vecs):
                raise RuntimeError(f"hook for site {site!r} did not fire on every layer")
            out[site] = torch.stack(vecs).numpy()  # (L, d)
        return out


@torch.inference_mode()
def logit_lens_letters(mods: ModelModules, residual: np.ndarray, answer_ids: list[int]) -> np.ndarray:
    """Project each layer's residual vector through the final norm and unembedding, keeping only
    the answer-letter logits. residual: (L, d) -> (L, n_answers). For the last layer this equals
    the model's actual output logits (verified in tests)."""
    param = next(mods.lm_head.parameters())
    r = torch.from_numpy(residual).to(param.device, param.dtype)
    normed = mods.final_norm(r)
    w = mods.lm_head.weight[answer_ids]
    logits = normed @ w.T
    if getattr(mods.lm_head, "bias", None) is not None:
        logits = logits + mods.lm_head.bias[answer_ids]
    return logits.float().cpu().numpy()
