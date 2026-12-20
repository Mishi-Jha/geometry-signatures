import numpy as np
import pytest
import torch

from geomsig.inference import forward_last_token, score_answers
from geomsig.model import answer_token_ids, describe_model, locate_modules


def test_locate_modules_qwen2(tiny_qwen):
    mods = locate_modules(tiny_qwen)
    assert mods.n_layers == 3
    assert mods.layout["mlp_class"] == "Qwen2MLP"
    assert describe_model(tiny_qwen, mods)["hidden_size"] == 32


def test_locate_modules_rejects_unknown():
    with pytest.raises(ValueError):
        locate_modules(torch.nn.Linear(2, 2))


def test_answer_token_ids_single_token(char_tok):
    assert answer_token_ids(char_tok, ["A", "B"]) == [65, 66]
    with pytest.raises(ValueError):
        answer_token_ids(char_tok, [" A"])  # two characters -> two tokens


def test_scoring_matches_full_forward(tiny_qwen, char_tok):
    prompt = "Q: hi\nAnswer:"
    out = forward_last_token(tiny_qwen, char_tok, prompt)
    ids = answer_token_ids(char_tok, list("ABCD"))
    s = score_answers(out["logits"], ids)
    full = tiny_qwen(**char_tok(prompt, return_tensors="pt")).logits[0, -1]
    np.testing.assert_allclose(s["letter_logits"], full[ids].detach().numpy(), rtol=1e-5)
    assert 0.0 < s["letter_mass"] < 1.0
    assert out["n_tokens"] == len(prompt)
