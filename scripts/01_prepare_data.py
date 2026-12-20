"""Stage 1: load the MCQA dataset, format prompts, draw a seeded subset, save it."""

from _common import setup

import json

from transformers import AutoTokenizer

from geomsig.config import save_config_snapshot
from geomsig.data import items_to_frame, prepare_dataset
from geomsig.utils import environment_info, write_json

cfg, dirs, log = setup(__doc__)
tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
items, stats = prepare_dataset(cfg["dataset"], cfg["seed"], tokenizer=tok)
log.info("dataset stats: %s", stats)

with open(dirs["data"] / "questions.jsonl", "w", encoding="utf-8") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
frame = items_to_frame(items)
frame.to_csv(dirs["results"] / "samples.csv", index=False)
write_json(stats, dirs["results"] / "dataset_stats.json")
save_config_snapshot(cfg, dirs["results"] / "config_used.yaml")
write_json(environment_info(), dirs["results"] / "environment.json")
log.info("category counts:\n%s", frame["category"].value_counts().to_string())
log.info("example prompt:\n%s", items[0]["prompt"])
