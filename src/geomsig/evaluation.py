"""Prediction evaluation: correctness and confidence metrics from answer-letter logits.

Confidence measures (all computed from the softmax restricted to the answer letters):
* ``confidence``  - probability of the predicted letter (max prob)
* ``margin``      - difference between the top-2 letter probabilities
* ``entropy``     - entropy (nats) of the letter distribution; max = ln(n_choices)
* ``p_true``      - probability assigned to the ground-truth letter
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import LETTERS


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def evaluate_letter_logits(letter_logits: np.ndarray, answer_idx: np.ndarray) -> pd.DataFrame:
    """letter_logits: (N, C); answer_idx: (N,). Returns one row of metrics per sample."""
    probs = softmax(letter_logits.astype(np.float64), axis=-1)
    pred = probs.argmax(axis=-1)
    sorted_p = np.sort(probs, axis=-1)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=-1)
    return pd.DataFrame({
        "pred_idx": pred,
        "pred_letter": [LETTERS[i] for i in pred],
        "correct": pred == answer_idx,
        "confidence": sorted_p[:, -1],
        "margin": sorted_p[:, -1] - sorted_p[:, -2],
        "entropy": entropy,
        "p_true": probs[np.arange(len(pred)), answer_idx],
    })


def layerwise_accuracy(layer_letter_logits: np.ndarray, answer_idx: np.ndarray) -> np.ndarray:
    """layer_letter_logits: (N, L, C) logit-lens letter logits -> accuracy per layer (L,)."""
    pred = layer_letter_logits.argmax(axis=-1)
    return (pred == answer_idx[:, None]).mean(axis=0)


def summarize(pred_df: pd.DataFrame, n_choices: int = 4) -> dict:
    """Headline numbers, including expected calibration error (10 equal-width bins)."""
    out = {
        "n": int(len(pred_df)),
        "accuracy": float(pred_df["correct"].mean()),
        "chance_accuracy": 1.0 / n_choices,
        "n_correct": int(pred_df["correct"].sum()),
        "n_incorrect": int((~pred_df["correct"]).sum()),
        "mean_confidence_correct": float(pred_df.loc[pred_df.correct, "confidence"].mean()),
        "mean_confidence_incorrect": float(pred_df.loc[~pred_df.correct, "confidence"].mean()),
        "pred_letter_distribution": pred_df["pred_letter"].value_counts(normalize=True).sort_index().to_dict(),
    }
    if "letter_mass" in pred_df:
        out["letter_mass_median"] = float(pred_df["letter_mass"].median())
        out["letter_mass_min"] = float(pred_df["letter_mass"].min())
    bins = np.linspace(1.0 / n_choices, 1.0, 11)
    idx = np.clip(np.digitize(pred_df["confidence"], bins) - 1, 0, 9)
    ece = 0.0
    for b in range(10):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(pred_df["correct"][m].mean() - pred_df["confidence"][m].mean())
    out["ece"] = float(ece)
    if "category" in pred_df:
        out["accuracy_by_category"] = pred_df.groupby("category")["correct"].mean().round(4).to_dict()
    return out
