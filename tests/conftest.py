"""Shared fixtures: a tiny randomly-initialised Qwen2 model (no download needed)."""

import pytest
import torch


@pytest.fixture(scope="session")
def tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg).eval()
    return model


class CharTokenizer:
    """Minimal tokenizer stand-in: one token per character (ord % 128)."""

    def __call__(self, text, return_tensors=None):
        ids = [ord(c) % 128 for c in text]
        if return_tensors == "pt":
            ids_t = torch.tensor([ids])
            return _Enc({"input_ids": ids_t, "attention_mask": torch.ones_like(ids_t)})
        return {"input_ids": ids}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 128 for c in text]


class _Enc(dict):
    def to(self, device):
        return _Enc({k: v.to(device) for k, v in self.items()})


@pytest.fixture(scope="session")
def char_tok():
    return CharTokenizer()
