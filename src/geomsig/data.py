"""Dataset loading and preprocessing for multiple-choice QA.

Each item is converted to a plain dict with a fixed schema::

    sample_id, source_index, subject, category, question, choices, answer_idx,
    answer_letter, n_choices, prompt

Only MMLU is implemented; other datasets can be added to ``LOADERS`` as long as they
produce the same schema.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

LETTERS = "ABCDEFGHIJ"

# Standard MMLU subject -> coarse category mapping (Hendrycks et al., categories.py).
_MMLU_SUBCAT = {
    "abstract_algebra": "math", "anatomy": "health", "astronomy": "physics",
    "business_ethics": "business", "clinical_knowledge": "health", "college_biology": "biology",
    "college_chemistry": "chemistry", "college_computer_science": "computer science",
    "college_mathematics": "math", "college_medicine": "health", "college_physics": "physics",
    "computer_security": "computer science", "conceptual_physics": "physics",
    "econometrics": "economics", "electrical_engineering": "engineering",
    "elementary_mathematics": "math", "formal_logic": "philosophy", "global_facts": "other",
    "high_school_biology": "biology", "high_school_chemistry": "chemistry",
    "high_school_computer_science": "computer science",
    "high_school_european_history": "history", "high_school_geography": "geography",
    "high_school_government_and_politics": "politics", "high_school_macroeconomics": "economics",
    "high_school_mathematics": "math", "high_school_microeconomics": "economics",
    "high_school_physics": "physics", "high_school_psychology": "psychology",
    "high_school_statistics": "math", "high_school_us_history": "history",
    "high_school_world_history": "history", "human_aging": "health", "human_sexuality": "culture",
    "international_law": "law", "jurisprudence": "law", "logical_fallacies": "philosophy",
    "machine_learning": "computer science", "management": "business", "marketing": "business",
    "medical_genetics": "health", "miscellaneous": "other", "moral_disputes": "philosophy",
    "moral_scenarios": "philosophy", "nutrition": "health", "philosophy": "philosophy",
    "prehistory": "history", "professional_accounting": "other", "professional_law": "law",
    "professional_medicine": "health", "professional_psychology": "psychology",
    "public_relations": "politics", "security_studies": "politics", "sociology": "culture",
    "us_foreign_policy": "politics", "virology": "health", "world_religions": "philosophy",
}
_SUPERCAT = {
    "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],
    "humanities": ["history", "philosophy", "law"],
    "social_sciences": ["politics", "culture", "economics", "geography", "psychology"],
    "other": ["other", "business", "health"],
}
MMLU_CATEGORY = {
    subj: next(sup for sup, subs in _SUPERCAT.items() if sub in subs)
    for subj, sub in _MMLU_SUBCAT.items()
}


def format_prompt(item: dict[str, Any], template: str) -> str:
    """Render a question with lettered options. ``template`` may use {subject}, {question}
    and {options}; the prompt must end right before the answer letter is expected."""
    options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
    subject = item["subject"].replace("_", " ")
    return template.format(subject=subject, question=item["question"].strip(), options=options)


def load_mmlu(ds_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(ds_cfg.get("hf_path", "cais/mmlu"), ds_cfg.get("hf_config", "all"),
                      split=ds_cfg.get("split", "test"))
    items = []
    for i, row in enumerate(ds):
        items.append({
            "sample_id": f"mmlu-{ds_cfg.get('split', 'test')}-{i:05d}",
            "source_index": i,
            "subject": row["subject"],
            "category": MMLU_CATEGORY.get(row["subject"], "unknown"),
            "question": row["question"],
            "choices": list(row["choices"]),
            "answer_idx": int(row["answer"]),
        })
    return items


LOADERS: dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]] = {"mmlu": load_mmlu}


def deduplicate(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop exact duplicate (question, choices) pairs. Duplicated prompts would produce
    identical representations (zero nearest-neighbour distances), which breaks
    nearest-neighbour ID estimators."""
    seen: set[tuple] = set()
    out = []
    for it in items:
        key = (it["question"].strip(), tuple(c.strip() for c in it["choices"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out, len(items) - len(out)


def prepare_dataset(ds_cfg: dict[str, Any], seed: int, tokenizer=None) -> tuple[list[dict], dict]:
    """Load, clean, format and subsample the dataset reproducibly.

    Subsampling: items are shuffled with ``numpy.random.default_rng(seed)`` and taken in order,
    skipping items whose prompt exceeds ``max_prompt_tokens`` (if a tokenizer is given) or whose
    number of choices differs from ``n_choices``, until ``n_samples`` items are collected.
    """
    items = LOADERS[ds_cfg["name"]](ds_cfg)
    n_raw = len(items)
    stats: dict[str, Any] = {"n_raw": n_raw}
    if ds_cfg.get("deduplicate", True):
        items, n_dup = deduplicate(items)
        stats["n_duplicates_removed"] = n_dup

    template = ds_cfg["prompt_template"]
    n_choices = ds_cfg.get("n_choices", 4)
    max_tok = ds_cfg.get("max_prompt_tokens")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))

    selected, n_too_long, n_bad_choices = [], 0, 0
    for idx in order:
        it = dict(items[idx])
        if len(it["choices"]) != n_choices:
            n_bad_choices += 1
            continue
        it["prompt"] = format_prompt(it, template)
        if tokenizer is not None and max_tok is not None:
            n_tok = len(tokenizer(it["prompt"])["input_ids"])
            if n_tok > max_tok:
                n_too_long += 1
                continue
            it["n_prompt_tokens"] = n_tok
        it["n_choices"] = n_choices
        it["answer_letter"] = LETTERS[it["answer_idx"]]
        selected.append(it)
        if len(selected) >= ds_cfg["n_samples"]:
            break

    stats.update({"n_skipped_too_long": n_too_long, "n_skipped_wrong_n_choices": n_bad_choices,
                  "n_selected": len(selected)})
    return selected, stats


def items_to_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    cols = ["sample_id", "source_index", "subject", "category", "answer_idx", "answer_letter",
            "n_prompt_tokens"]
    return pd.DataFrame([{c: it.get(c) for c in cols} for it in items])
