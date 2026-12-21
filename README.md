# Geometric Signatures of Correct and Incorrect Decisions in Language Models

**Research question.** Do the hidden representations behind *correct* and *incorrect*
multiple-choice predictions of a language model have different intrinsic-dimension (ID)
profiles across transformer layers?

The project extends the analysis of *"Geometry of Decision Making in Language Models"*,
which tracks how the ID of hidden representations changes across layers while a model answers
multiple-choice questions. Here the representations are split by whether the model's answer
was correct, and the two groups are compared layer by layer with balanced sampling,
permutation tests and controls for confidence, subject category and prompt length.

Results, interpretation and limitations are in **[REPORT.md](REPORT.md)**. A 4-page summary for sharing is
[docs/research_brief.pdf](docs/research_brief.pdf) (rebuild with `python docs/build_brief.py`). This README covers
setup and reproduction.

**Headline (details and caveats in the report):** for Qwen2.5-0.5B on 2000 MMLU questions,
correct and incorrect predictions show *no* FDR-significant ID difference at any layer. A
weak late-layer pattern (correct < incorrect from layer 16, where the answer becomes decodable)
is consistent in sign but not significant and depends on the estimator's neighbourhood scale.
The main methodological finding is that subject composition, especially one templated MMLU
subject, can create large spurious group differences in k-NN ID estimates.

| | |
|---|---|
| Model (default) | `Qwen/Qwen2.5-0.5B` (base, 24 layers, d = 896), float32, CPU |
| Dataset | MMLU test (`cais/mmlu`, `all`), 2000 questions drawn with seed 1234 |
| Representations | last prompt token; residual stream (block outputs) and MLP outputs, every layer |
| ID estimators | GRIDE (primary, n1 = 4, plus a scale sweep), TwoNN, MLE (k = 20) |
| Statistics | 50 balanced subsampling repeats; 1000-permutation tests; BH-FDR across layers |

## Installation

Python 3.10+ (tested with 3.13 on Windows 11, CPU only, 16 GB RAM). The default 0.5B model
needs ~4.5 GB free RAM during inference; stage 3 needs ~150 MB per worker (`analysis.n_jobs`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps dadapy      # optional: reference GRIDE implementation used in tests
pip install -e .                   # makes `geomsig` importable (scripts also work without it)
```

The model (~1 GB) and MMLU are downloaded from the Hugging Face Hub on first use and cached
outside the repository (`~/.cache/huggingface`).

## Reproducing the experiments

Everything is driven by a YAML config. To run the whole pipeline from scratch:

```bash
python scripts/run_pipeline.py --config configs/default.yaml
```

or stage by stage:

| Stage | Command | What it does | Time* |
|---|---|---|---|
| 1 | `python scripts/01_prepare_data.py` | load MMLU, deduplicate, seeded subset, prompts | < 1 min |
| 2 | `python scripts/02_run_inference.py` | score answers, extract activations (resumable) | ~45 min |
| 3 | `python scripts/03_estimate_id.py` | ID for all comparisons x sites x layers + permutation tests | ~30 min (12 workers) |
| 4 | `python scripts/04_analyze.py` | summaries, FDR, divergence layers, consistency | < 1 min |
| 5 | `python scripts/05_plot.py` | figures | < 1 min |

\*18-core laptop CPU, no GPU. Each script accepts `--config <file>`; defaults to `configs/default.yaml`.
`run_pipeline.py --from 3` re-runs only the analysis on existing activations.

Quick end-to-end check (120 questions, a few minutes; **not** for conclusions):

```bash
python scripts/run_pipeline.py --config configs/smoke.yaml
```

Tests (unit tests on a tiny random model and on synthetic data with known ID; no downloads):

```bash
python -m pytest -q
```

To test another model, copy `configs/qwen2.5-1.5b.yaml`, change `model.name` and `run_name`,
and run the pipeline. The architecture is inspected (`geomsig/model.py`); unsupported layouts
raise an error instead of being hooked at a guessed location. Answer letters must be single
tokens for the tokenizer (checked).

### Configuration

`configs/default.yaml` documents every option: dataset size and prompt template, model and
answer tokens, extraction sites, estimator parameters (TwoNN discard fraction, MLE k, GRIDE
n1 and scales), subsample size, number of repeats and permutations, FDR level, minimum group
size and parallelism. Configs can inherit from another with `base:`.

## Outputs

`results/<run_name>/` (committed; small):

| File | Contents |
|---|---|
| `samples.csv`, `dataset_stats.json` | the exact question subset and filtering counts |
| `predictions.csv` | per question: id, subject, category, true/predicted letter, correctness, confidence, margin, entropy, p(true), letter mass, letter logits, prompt length |
| `inference_summary.json`, `model_info.json` | accuracy, calibration (ECE), hooked module paths |
| `layer_accuracy.csv` | logit-lens accuracy per layer |
| `comparisons.csv` | every comparison: groups, sizes, per-group subsample size, status |
| `id_summary.csv` | ID mean / sd / 95% interval per comparison x site x layer x group x estimator (+ full-group estimate, failure counts) |
| `id_differences.csv` | paired-repeat differences, permutation p-values, BH q-values |
| `divergence_layers.csv`, `trajectory_features.csv`, `subset_consistency.csv` | derived results |
| `id_gride_scales.csv`, `id_failures.csv`, `permutation_tests.csv` | scale sweep, non-ok estimates, raw tests |
| `figures/` | fig1-fig8 (see REPORT) |
| `config_used.yaml`, `environment.json` | exact config, package versions, git commit |

`data/<run_name>/` (git-ignored; large): `questions.jsonl`, `activations_{residual,mlp}.npy`
(float32, N x L x d), `layer_letter_logits.npy`, `id_subsamples.csv.gz` (every individual ID
estimate).

## What exactly is extracted

For every question the prompt is

```
The following is a multiple choice question about {subject}.

{question}
A. ...
B. ...
C. ...
D. ...
Answer:
```

One forward pass, without padding, is run per prompt. At the **last prompt token** (":" of
"Answer:"), forward hooks record, for every decoder layer i = 1..L:

* **residual**: the output of `model.layers[i]` (a `Qwen2DecoderLayer`), i.e. the residual
  stream after the block, `h_i = h_{i-1} + attn_i(norm(h_{i-1})) + mlp_i(norm(.))`. It is the
  raw block output (for the last layer, *before* the final RMSNorm, unlike HF's
  `output_hidden_states`).
* **mlp**: the output of `model.layers[i].mlp` (`down_proj(silu(gate_proj(x)) * up_proj(x))`),
  i.e. the update the MLP writes into the residual stream, before the addition.

Tests verify that the residual hook equals HF's hidden states and that
`residual_i = (residual after attention)_i + mlp_i` exactly. The embedding layer is not
analysed: every prompt ends in the same token, so all embedding vectors are identical.

**Answer scoring.** No text generation or string matching is used. The prediction is the
arg-max of the next-token logits over the four tokens `" A" " B" " C" " D"`. Confidence is the
maximum of the softmax over those four logits. The share of the full next-token distribution
that falls on the four letters (`letter_mass`) is recorded to check that the model is
actually answering in the expected format.

## Project structure

```
configs/            default.yaml, smoke.yaml, qwen2.5-1.5b.yaml
src/geomsig/
  config.py         YAML loading (inheritance), run directories
  data.py           MMLU loading, dedup, category map, prompt formatting, seeded subset
  model.py          model loading, architecture introspection, answer-token ids
  inference.py      single-prompt forward pass, answer-letter scoring
  evaluation.py     correctness, confidence metrics, ECE, layer-wise accuracy
  extraction.py     forward hooks (residual / MLP), logit lens
  id_estimators.py  TwoNN, MLE, GRIDE, fast within-subset kNN
  analysis.py       comparisons, balanced/matched subsampling, permutation tests, FDR, summaries
  plotting.py       figures
  utils.py          seeding, IO, environment capture
scripts/            01-05 pipeline stages, run_pipeline.py
tests/              unit tests (pytest)
notebooks/          exploration.ipynb
results/<run>/      CSV/JSON results and figures
REPORT.md           methodology, findings, limitations, next steps
```
