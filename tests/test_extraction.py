import numpy as np
import pytest
import torch

from geomsig.extraction import ActivationRecorder, logit_lens_letters
from geomsig.model import locate_modules

PROMPT = "Q: which?\nAnswer:"


def _run(model, tok, sites=("residual", "mlp")):
    mods = locate_modules(model)
    rec = ActivationRecorder(mods, sites)
    rec.reset()
    with rec.attached():
        with torch.inference_mode():
            out = model(**tok(PROMPT, return_tensors="pt"), output_hidden_states=True)
    return mods, rec.collect(), out


def test_residual_hook_matches_hidden_states(tiny_qwen, char_tok):
    mods, acts, out = _run(tiny_qwen, char_tok)
    L = mods.n_layers
    assert acts["residual"].shape == (L, 32) and acts["mlp"].shape == (L, 32)
    # hidden_states[i+1] is the output of block i, except the last which has the final norm applied
    for i in range(L - 1):
        np.testing.assert_allclose(acts["residual"][i], out.hidden_states[i + 1][0, -1].numpy(), rtol=1e-5, atol=1e-6)
    normed_last = mods.final_norm(torch.from_numpy(acts["residual"][-1])).detach().numpy()
    np.testing.assert_allclose(normed_last, out.hidden_states[-1][0, -1].numpy(), rtol=1e-4, atol=1e-5)


def test_mlp_output_is_the_residual_update(tiny_qwen, char_tok):
    """block output = (residual after attention) + mlp output  -> verifies the MLP hook site."""
    mods = locate_modules(tiny_qwen)
    mid = {}
    handles = [layer.post_attention_layernorm.register_forward_pre_hook(
        (lambda i: lambda m, inp: mid.__setitem__(i, inp[0][0, -1].detach().clone()))(i))
        for i, layer in enumerate(mods.layers)]
    try:
        _, acts, _ = _run(tiny_qwen, char_tok)
    finally:
        for h in handles:
            h.remove()
    for i in range(mods.n_layers):
        np.testing.assert_allclose(acts["residual"][i], mid[i].numpy() + acts["mlp"][i], rtol=1e-5, atol=1e-6)


def test_logit_lens_last_layer_equals_model_logits(tiny_qwen, char_tok):
    mods, acts, out = _run(tiny_qwen, char_tok)
    ids = [65, 66, 67, 68]
    lens = logit_lens_letters(mods, acts["residual"], ids)
    assert lens.shape == (mods.n_layers, 4)
    np.testing.assert_allclose(lens[-1], out.logits[0, -1, ids].numpy(), rtol=1e-4, atol=1e-5)


def test_hooks_removed_after_context(tiny_qwen, char_tok):
    # transformers itself installs persistent output-capturing hooks when output_hidden_states
    # is used, so check specifically that none of *our* hooks survive.
    _run(tiny_qwen, char_tok)
    mods = locate_modules(tiny_qwen)
    for module in list(mods.layers) + mods.mlps:
        assert not any("ActivationRecorder" in fn.__qualname__ for fn in module._forward_hooks.values())


def test_unknown_site_rejected(tiny_qwen):
    with pytest.raises(ValueError):
        ActivationRecorder(locate_modules(tiny_qwen), ["attn"])
