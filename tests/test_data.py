from geomsig.config import load_config
from geomsig.data import MMLU_CATEGORY, deduplicate, format_prompt


def _item(q="What is 2+2?", choices=("3", "4", "5", "6"), ans=1):
    return {"question": q, "choices": list(choices), "answer_idx": ans, "subject": "elementary_mathematics"}


def test_prompt_format_ends_at_answer_slot():
    cfg = load_config("configs/default.yaml")
    p = format_prompt(_item(), cfg["dataset"]["prompt_template"])
    assert p.endswith("Answer:")
    assert "A. 3\nB. 4\nC. 5\nD. 6" in p
    assert "elementary mathematics" in p


def test_deduplicate_removes_exact_duplicates_only():
    items = [_item(), _item(), _item(q="Other?")]
    out, n = deduplicate(items)
    assert n == 1 and len(out) == 2


def test_all_57_subjects_have_a_category():
    assert len(MMLU_CATEGORY) == 57
    assert set(MMLU_CATEGORY.values()) == {"STEM", "humanities", "social_sciences", "other"}


def test_smoke_config_inherits_default():
    cfg = load_config("configs/smoke.yaml")
    assert cfg["run_name"] == "smoke"
    assert cfg["model"]["name"] == load_config("configs/default.yaml")["model"]["name"]
    assert cfg["dataset"]["n_samples"] == 120
