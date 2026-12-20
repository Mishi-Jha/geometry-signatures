"""Stage 2: run the model on every question, score answers, extract layer-wise activations.

Outputs
  data/<run>/activations_<site>.npy   float32 (N, L, d)  - git-ignored
  data/<run>/layer_letter_logits.npy  float32 (N, L, C)  - logit-lens letter logits
  results/<run>/predictions.csv       one row per sample (ids, answer, prediction, confidence ...)
  results/<run>/layer_accuracy.csv    logit-lens accuracy per layer
  results/<run>/inference_summary.json, model_info.json

The loop checkpoints every ``CHECKPOINT_EVERY`` samples and resumes from the checkpoint if the
script is restarted with the same config.
"""

from _common import setup

import hashlib
import json
import time

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from geomsig.evaluation import evaluate_letter_logits, layerwise_accuracy, summarize
from geomsig.extraction import ActivationRecorder, logit_lens_letters
from geomsig.inference import forward_last_token, score_answers
from geomsig.model import answer_token_ids, describe_model, load_model, locate_modules
from geomsig.utils import read_json, write_json

CHECKPOINT_EVERY = 50

cfg, dirs, log = setup(__doc__)
items = [json.loads(line) for line in open(dirs["data"] / "questions.jsonl", encoding="utf-8")]
N = len(items)

model, tok = load_model(cfg["model"])
mods = locate_modules(model)
ans_ids = answer_token_ids(tok, cfg["model"]["answer_tokens"])
info = describe_model(model, mods)
info["answer_token_ids"] = dict(zip(cfg["model"]["answer_tokens"], ans_ids))
write_json(info, dirs["results"] / "model_info.json")
log.info("model: %s", info)
L, D, C = mods.n_layers, info["hidden_size"], len(ans_ids)
sites = cfg["extraction"]["sites"]

state_path = dirs["data"] / "inference_state.npz"
progress_path = dirs["data"] / "inference_progress.json"
# A checkpoint is reused only if it was produced by the same model on the same questions with
# the same extraction settings; anything else starts from scratch.
run_key = {"N": N, "model": cfg["model"]["name"], "dtype": cfg["model"].get("dtype", "float32"),
           "sites": list(sites), "L": L, "D": D, "C": C,
           "sample_ids_hash": hashlib.sha256("|".join(it["sample_id"] for it in items).encode()).hexdigest()}
resume = progress_path.exists() and read_json(progress_path).get("run_key") == run_key
if progress_path.exists() and not resume:
    log.info("existing checkpoint does not match this run (model/questions/settings) - starting fresh")
mode = "r+" if resume else "w+"
acts = {s: open_memmap(dirs["data"] / f"activations_{s}.npy", mode=mode, dtype=np.float32, shape=(N, L, D))
        for s in sites}
if resume:
    st = np.load(state_path)
    letter_logits, lens, mass, ntok = (st[k] for k in ("letter_logits", "lens", "mass", "ntok"))
    start = read_json(progress_path)["n_done"]
    log.info("resuming at sample %d / %d", start, N)
else:
    letter_logits = np.zeros((N, C), np.float32)
    lens = np.zeros((N, L, C), np.float32)
    mass = np.zeros(N, np.float32)
    ntok = np.zeros(N, np.int32)
    start = 0


def checkpoint(n_done: int) -> None:
    for a in acts.values():
        a.flush()
    np.savez(state_path, letter_logits=letter_logits, lens=lens, mass=mass, ntok=ntok)
    write_json({"run_key": run_key, "n_done": n_done}, progress_path)


rec = ActivationRecorder(mods, sites)
t0 = time.time()
with rec.attached():
    for i in range(start, N):
        rec.reset()
        out = forward_last_token(model, tok, items[i]["prompt"], cfg["model"].get("device", "cpu"))
        s = score_answers(out["logits"], ans_ids)
        layer_acts = rec.collect()
        for site in sites:
            acts[site][i] = layer_acts[site]
        letter_logits[i], mass[i], ntok[i] = s["letter_logits"], s["letter_mass"], out["n_tokens"]
        lens[i] = logit_lens_letters(mods, layer_acts["residual"], ans_ids) if "residual" in layer_acts else np.nan
        if (i + 1) % CHECKPOINT_EVERY == 0 or i + 1 == N:
            checkpoint(i + 1)
            rate = (time.time() - t0) / (i + 1 - start)
            log.info("%d/%d done (%.2f s/sample, ~%.0f min left)", i + 1, N, rate, rate * (N - i - 1) / 60)

# sanity check: logit lens at the last layer must reproduce the model's own letter logits
max_dev = float(np.abs(lens[:, -1] - letter_logits).max())
log.info("logit-lens last-layer max deviation from model logits: %.2e", max_dev)

np.save(dirs["data"] / "layer_letter_logits.npy", lens)
answer_idx = np.array([it["answer_idx"] for it in items])
pred = evaluate_letter_logits(letter_logits, answer_idx)
meta = pd.DataFrame({k: [it[k] for it in items] for k in
                     ("sample_id", "source_index", "subject", "category", "answer_idx", "answer_letter")})
pred = pd.concat([meta, pred], axis=1)
pred["letter_mass"] = mass
pred["n_prompt_tokens"] = ntok
for c in range(C):
    pred[f"logit_{'ABCDEFGHIJ'[c]}"] = letter_logits[:, c]
pred.to_csv(dirs["results"] / "predictions.csv", index=False)

acc_layers = layerwise_accuracy(lens, answer_idx)
pd.DataFrame({"layer": np.arange(1, L + 1), "logit_lens_accuracy": acc_layers}).to_csv(
    dirs["results"] / "layer_accuracy.csv", index=False)

summary = summarize(pred, n_choices=C)
summary["logit_lens_last_layer_max_dev"] = max_dev
summary["activation_shape"] = [N, L, D]
summary["sites"] = sites
write_json(summary, dirs["results"] / "inference_summary.json")
log.info("summary: %s", json.dumps(summary, indent=1))
