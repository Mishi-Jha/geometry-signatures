"""Forward passes and answer scoring.

Answer scoring strategy (no free-text parsing): the prompt ends with ``Answer:``; we run a
single forward pass and read the next-token logits of the answer-letter tokens (" A".." D")
at the last prompt position. The predicted answer is the arg-max over those letters only.

Limitations (documented in the README/report):
* this measures the model's preference among the letters, which can differ from what it would
  generate if left free (the generated token might not be a letter at all) - we record the
  share of total next-token probability that falls on the letters (``letter_mass``) to monitor
  this;
* letter scoring is sensitive to option order / letter priors.
"""

from __future__ import annotations

from typing import Any

import torch


@torch.inference_mode()
def forward_last_token(model, tokenizer, prompt: str, device: str = "cpu") -> dict[str, Any]:
    """Run one un-padded forward pass. Returns last-position logits and the token count.
    Prompts are processed one at a time (no padding) so that position ids and attention are
    exactly those of a standalone prompt."""
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    try:  # only the last position's logits are needed: skip the vocabulary projection elsewhere
        out = model(**enc, use_cache=False, logits_to_keep=1)
    except TypeError:  # architectures without logits_to_keep
        out = model(**enc, use_cache=False)
    return {"logits": out.logits[0, -1].float(), "n_tokens": int(enc["input_ids"].shape[1])}


def score_answers(last_logits: torch.Tensor, answer_ids: list[int]) -> dict[str, Any]:
    """Letter logits, and the fraction of the full next-token distribution on the letters."""
    full_logprobs = torch.log_softmax(last_logits, dim=-1)
    letter_logits = last_logits[answer_ids]
    letter_mass = float(full_logprobs[answer_ids].exp().sum())
    return {"letter_logits": letter_logits.cpu().numpy(), "letter_mass": letter_mass}
