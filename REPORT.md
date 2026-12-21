# Do correct and incorrect predictions differ in intrinsic dimension across layers?

*Qwen2.5-0.5B on 2000 MMLU questions. All numbers below come from
`results/qwen2.5-0.5b_mmlu/` (produced by `scripts/run_pipeline.py`) and can be checked there.
Nothing here is an expected outcome. Statements that go beyond the data are marked
**hypothesis**.*

## Summary

* **Overall profile (RQ1).** Last-token ID is roughly flat (GRIDE ~8-9) over layers 1-13, then
  rises in a step at layers 14-16 and again at 22-24 (~15). The first step coincides with the
  layer at which the answer becomes linearly decodable (logit-lens accuracy jumps from ~0.27 to
  0.47 between layers 16 and 17). In this model and setup we do **not** see a late-layer ID
  decline: the peak is at layer 23-24.
* **Correct vs incorrect (RQ2, RQ3).** No layer shows a statistically significant
  correct-vs-incorrect ID difference after FDR correction, for any estimator, at either site.
  The **primary estimator (GRIDE)** has the following descriptive pattern:
  * difference ≈ 0 in layers 1-15 (mean +0.07);
  * correct below incorrect in layers 16-24 (mean -0.95; smallest raw p = 0.024, smallest q = 0.42);
  * the same sign under every control and in every disjoint subset;
  * not robust to the GRIDE neighbourhood scale.

  This is a weak, **unconfirmed** pattern, not an established effect.
* **Confounding by subject (main methodological finding).** Templated questions dominate
  nearest-neighbour geometry. All 119 `moral_scenarios` items share one long template, and the
  model answers "A" to every one of them, so 89 of them land in the incorrect group. This single
  subject produced:
  * an apparent large MLE effect (correct − incorrect ≈ −1 to −5 at all layers);
  * a split-half disagreement (MLE significant at all 24 layers in one half and at none in the other);
  * most of the strong confidence–ID association.

  All three largely disappear under subject matching or when the subject is excluded.
* **Confidence (RQ5).** Unmatched, high-confidence questions have higher ID than low-confidence
  ones (GRIDE significant at 16/24 layers). After matching on subject the difference is near 0
  (GRIDE: no significant layers). The association is therefore largely explained by subject
  composition.
* **Consistency (RQ4).** The sign of the late-layer GRIDE difference agrees across the four
  categories and both halves, but magnitudes vary (-0.4 to -3.9). Significance appears only
  sporadically in individual subsets, so the evidence is not consistent enough to call
  replicated.

## 1. Setup

| | |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B` (base), 24 decoder layers, d = 896, float32, CPU |
| Data | MMLU test, 14,042 items → 105 exact duplicates removed → seeded random sample of 2000 (17 prompts > 512 tokens skipped). Category mix: humanities 647, other 484, social sciences 452, STEM 417 |
| Prompt | zero-shot, `The following is a multiple choice question about {subject}. … Answer:` |
| Prediction | arg-max of next-token logits over `" A" " B" " C" " D"`; confidence = max of their softmax |
| Representations | last prompt token; *residual* = output of each decoder block, *mlp* = output of each block's MLP (verified by tests: residual = post-attention stream + mlp) |
| ID estimators | **GRIDE** (n1 = 4, n2 = 8; scale sweep n1 = 1…32), **TwoNN** (linear fit, 10% discarded), **MLE** (Levina–Bickel, k = 20, MacKay–Ghahramani averaging). Our implementations agree with skdim (TwoNN, exact) and dadapy (GRIDE, all scales) in tests |
| Group comparison | 50 repeats of balanced subsampling *without replacement* (m = 500 per group unless the group is smaller; equal m within every comparison); the 95% interval is over repeats |
| Inference | 1000-permutation label-shuffle test on the full groups (stratified within strata for matched comparisons); Benjamini–Hochberg FDR across the 24 layers, per comparison × site × estimator; α = 0.05 |
| Controls | matched on confidence (5 quantile bins), coarse category (4), prompt length (5 bins), subject (57); exclusion of `moral_scenarios`; disjoint halves; per category |

Choices worth knowing when reading the results:

* **Why the 0.5B model.** Qwen2.5-1.5B was the first choice. In float32 it needs ~8 GB of
  private memory and was paged out on the 16 GB machine. In bf16 it was ~4× slower on this CPU
  and changed 1 in 8 predictions. Qwen3-0.6B-Base was rejected because only a median 58% of its
  next-token probability fell on the answer letters (the rest went to merged tokens such as
  `" ABC"`). For Qwen2.5-0.5B the median letter mass is 0.977: 184/2000 questions are below 0.9
  and 6 are below 0.5.
* **Why subsampling without replacement.** Bootstrap resampling *with* replacement duplicates
  points, giving zero nearest-neighbour distances that break all three estimators.
* **What the intervals mean.** Repeats draw 500 of ~1000 points, so they overlap heavily. The
  bands show how sensitive an estimate is to *which* points are used. They are **not**
  confidence intervals for a population difference. Significance statements rely only on the
  permutation tests.
* **Null calibration (post-hoc check).** Random correct/incorrect labels (same group sizes) were
  assigned to the real activations; 8 labelings × 5 layers × 3 estimators, 199 permutations
  each. 0.8% of the 120 null p-values fell below 0.05 (expected 5%) and the mean p was 0.56. The
  test does not produce spurious differences and is, if anything, slightly conservative, so a
  small true effect could be missed.
* **Permutation resolution.** With 1000 permutations the smallest two-sided p is ≈ 0.002. A
  difference confined to a single layer therefore cannot pass BH over 24 layers
  (threshold 0.05/24 ≈ 0.0021); effects spanning ≥ 2 layers can.

## 2. Predictions

| | |
|---|---|
| Accuracy | **0.483** (966 correct / 1034 incorrect; chance 0.25) |
| Mean confidence | correct 0.62, incorrect 0.46 |
| ECE | 0.054 |
| Accuracy by category | social sciences 0.60, other 0.52, STEM 0.43, humanities 0.41 |
| Accuracy by confidence tertile | low 0.32, mid 0.39, high 0.74 |
| Predicted-letter shares | A 0.26, B 0.23, C 0.28, D 0.24 |

As a rough illustration only: if the model either knew an answer or guessed uniformly, about
36% of "correct" answers would be lucky guesses. This dilutes any geometric difference between
the groups.

`moral_scenarios` (119 questions): the model answers **A** to all of them, so its 25% accuracy
is exactly the share of items whose key is A. 103 of the 119 are in the lowest confidence
tertile.

**Logit lens** (fig5): applying the final norm and unembedding to each layer's residual stream
gives near-chance letter accuracy up to layer 16 (0.25–0.29), then 0.47 at layer 17, and 0.48
at layer 24 (equal to the model output; verified to 1e-5). The answer becomes decodable
abruptly at layers 16–17.

## 3. Results

### RQ1: ID across layers (all samples; fig5 bottom, `id_summary.csv`, comparison `overall`)

Residual stream, mean of 50 subsamples of 500:

| layer | 1 | 5 | 9 | 13 | 15 | 17 | 21 | 23 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| GRIDE | 8.7 | 9.4 | 8.1 | 9.5 | 11.7 | 12.0 | 11.9 | 15.1 | 15.2 |
| TwoNN | 11.9 | 11.5 | 10.1 | 11.5 | 14.7 | 14.8 | 14.4 | 19.4 | 19.2 |
| MLE | 7.5 | 8.2 | 7.2 | 8.4 | 10.2 | 10.7 | 11.2 | 12.8 | 13.2 |

* The three estimators agree on the shape but not the level (TwoNN highest, MLE lowest). Levels
  also depend strongly on the GRIDE scale: at layer 1 the estimate is 11.6 at n1 = 1 and 5.4 at
  n1 = 32. Absolute ID values should not be compared across estimators or scales.
* The ID of a set of 500 last-token vectors in R^896 is ~8–15. For comparison, the linear
  dimension (number of PCs for 90% variance, notebook §4) is 14–175, so the representations lie
  near a much lower-dimensional curved set.
* The MLP outputs show the same profile (fig3, bottom row).
* The peak is at the last layers (GRIDE peak layer ≈ 23.5 for both groups), and the drop from
  the peak to layer 24 is small (0.5–0.7 in the residual stream). We therefore do not observe a
  "rise then fall" profile in this setup. Possible reasons, none tested: the model, the
  last-token position (identical ":" token for every prompt), the zero-shot prompt, or the
  dataset. This is a difference in setting, not evidence against other work.

### RQ2/RQ3: correct vs incorrect (fig1–fig4, `id_differences.csv`, `divergence_layers.csv`)

Mean of the paired-repeat differences ID(correct) − ID(incorrect):

| comparison | GRIDE resid. L1–15 | GRIDE resid. L16–24 | GRIDE mlp L16–24 | FDR-significant layers (any estimator) |
|---|---|---|---|---|
| unmatched | +0.07 | −0.95 | −0.98 | none |
| confidence-matched | −0.31 | −1.70 | −1.33 | none |
| category-matched | +0.13 | −1.13 | −1.02 | MLE resid. 16 |
| length-matched | +0.14 | −0.92 | −0.90 | MLE resid. 16; MLE mlp 16, 18 |
| subject-matched | +0.15 | −1.21 | −1.33 | MLE resid. 16; MLE mlp 16–19, 23 (differences −0.2 to −0.5) |
| excluding moral_scenarios | +0.21 | −0.89 | −0.89 | MLE resid. 16 |

* **No GRIDE or TwoNN layer is significant in any whole-sample comparison.** The few
  significant layers are MLE, all at or after layer 16, with small differences.
* **Divergence layer.** Descriptively, the GRIDE curves separate at layer 16, the same layer at
  which ID steps up and one layer before the answer becomes decodable. The data do not establish
  divergence statistically; we cannot name a "divergence layer" with confidence.
* **Peak ID** (`trajectory_features.csv`, GRIDE, residual): correct 15.3 [13.9, 16.5],
  incorrect 16.8 [15.3, 17.8] (intervals over repeats). The late-layer drop does not differ
  (0.5 vs 0.7).
* **Scale dependence (fig7, `id_gride_scales.csv`).** Mean late-layer difference by GRIDE n1:
  +0.54 (n1 = 1), −0.51 (2), −0.95 (4), −3.80 (8), −1.16 (16), +6.82 (32). The sign is
  negative only at intermediate scales. Any statement about "lower ID for correct answers" is
  therefore conditional on the neighbourhood scale.
* **TwoNN** (n1 = 1) shows no late-layer difference (≈ +0.2 to +0.5), consistent with the
  n1 = 1 GRIDE result.

### The MLE artefact

Unmatched, MLE puts the correct group 1–5 ID units *below* the incorrect group at every layer
(fig4, right). This difference is not significant, and it flips or shrinks to ±0.4 in early
layers once `moral_scenarios` is removed or subjects are matched. **Hypothesised mechanism**
(consistent with the data, not directly tested): the 119 templated questions form a very tight
cluster with identical stems. At layers 1, 5, 12, 16, 20 and 24, 96–100% of the 50 smallest
nearest-neighbour distances in the dataset belong to `moral_scenarios` items, and their median
nearest-neighbour distance is 0.12–0.29× the dataset median.
* A correct-group subsample holds only ~15 of these points, fewer than MLE's k = 20. Their k-th
  neighbour therefore lies outside the cluster while the near neighbours lie inside, so the log
  distance ratios become large and the estimated ID drops.
* The incorrect group holds ~43 such points, so their neighbourhoods stay inside the cluster.

The same mechanism plausibly explains the split-half disagreement: MLE significant at all 24
layers in half 2 and at none in half 1. **Practical lesson:** k-NN ID comparisons between
groups are sensitive to small tight clusters and to how many cluster members each group holds
relative to k. Composition must be controlled.

### RQ4: consistency across subsets (fig8, `subset_consistency.csv`)

Mean GRIDE difference, layers 16–24, residual stream (m per group in brackets):

| subset | Δ | FDR-significant GRIDE layers |
|---|---|---|
| STEM [162] | −2.48 | none |
| humanities [236] | −1.33 | 7, 16 (mlp: 6) |
| other [208] | −1.43 | none (mlp: 16) |
| social sciences [163] | −3.87 | none (mlp: 16–19, 22) |
| half 1 [436] | −0.41 | none |
| half 2 [432] | −1.18 | none |

The sign is negative in all six disjoint subsets. Assuming independent subsets and a symmetric
null, all four categories being negative would happen with probability 1/16. The magnitudes
differ by a factor of ~10, though, and per-subset significance is sporadic. Humanities contains
`moral_scenarios`, so its MLE results (significant at 2–4 and 16–19) are affected by the
artefact above.

### RQ5: confidence, correctness and ID (fig6)

* **High vs low confidence tertile, unmatched:** high-confidence questions have higher ID (GRIDE
  +1.6 in layers 1–15, +3.7 in layers 16–24; FDR-significant at 16/24 layers with GRIDE and 21
  with MLE).
* **The same comparison, subject-matched** (286 per group): GRIDE +0.2 / +0.4, no significant
  GRIDE layers; MLE significant only at residual layers 1–3 (+0.5 to +0.9) and MLP layers 1–4
  and 15. The low-confidence tertile
  contains 103 of the 119 `moral_scenarios` items, a very low-ID cluster, so most of the
  unmatched association is explained by subject composition.
* **Correctness at fixed confidence:** confidence-matched correct-vs-incorrect differences are
  slightly *more* negative in late layers (−1.7) than unmatched ones (−0.95). Whatever
  late-layer difference exists is therefore not a by-product of the confidence difference
  between the groups. It is not significant either.
* All of this is correlational. Nothing here shows that geometry causes correctness or
  confidence, or the reverse.

## 4. What the experiments establish and what they do not

Established, for this model, prompt and sample:
1. Last-token ID rises across depth, with a step at layers 14–16 that coincides with the
   emergence of a decodable answer.
2. With equal-size samples and permutation tests, correct and incorrect predictions show **no
   FDR-significant ID difference** at any layer with GRIDE or TwoNN.
3. Group ID comparisons on MMLU are strongly confounded by subject composition, especially
   templated subjects. Unmatched analyses, MLE in particular, can produce large spurious
   differences and unreliable split-half results.
4. The apparent association between confidence and ID is largely a subject-composition effect.

Not established (hypotheses for follow-up):
* that correct predictions have lower ID than incorrect ones in late layers (consistent sign,
  but not significant, scale-dependent, and the layer boundary was chosen after seeing the
  curves);
* any specific "divergence layer";
* that any result generalises to other models, prompts or datasets.

## 5. Limitations

* **One model, one dataset, one prompt.** The model is small and close to chance (48%); an
  estimated third of correct answers may be guesses. Zero-shot prompting only; no few-shot or
  chat formatting.
* **Last-token position only.** Every prompt ends with the same ":" token, so early-layer
  differences come only from attention to earlier context.
* **Answer scoring.** Restricted to four letter tokens. The letter mass is high (median 0.977)
  but below 0.5 for 6 questions. The scoring is sensitive to letter priors and option order
  (no option-permutation control).
* **ID estimation.** Estimates depend on estimator, scale and sample size; only equal-size
  comparisons are meaningful. Euclidean distances on raw activations are used, with no
  normalisation, and the residual stream contains high-norm outlier dimensions that are not
  specially handled. GRIDE n1 = 4 was fixed a priori, but the sign of the late-layer difference
  changes with n1.
* **Statistics.** The permutation p-value floor (≈ 0.002) limits detection of single-layer
  effects. Subsampling intervals are not population confidence intervals. Several comparisons
  share data, so their agreement is not independent evidence. The "layers 16–24" summaries are
  post hoc.
* **Confounds** beyond subject, confidence and length were not controlled (e.g. question type,
  numeric vs verbal answers, answer letter). Subject matching is coarse for heterogeneous
  subjects such as `professional_law` (212 items, accuracy 0.32).
* **Prompt-length filter.** 17 questions over 512 tokens were excluded, slightly biasing against
  long questions.
* **Compute.** CPU only, so the sample was limited to 2000 questions and 1000 permutations.

## 6. Next experiments

1. **Confirmatory test of the late-layer hypothesis.** Fix in advance: GRIDE n1 ∈ {2, 4, 8},
   layers ≥ 16, the mean difference as a single statistic, and subject-stratified permutation.
   Run it on a *fresh* set of MMLU questions that excludes the 2000 used here.
2. **A stronger model.** Run `configs/qwen2.5-1.5b.yaml` on a machine with ≥ 12 GB free RAM, or
   on a GPU; 1.5B reached 60% on the 120-question smoke subset, with median letter mass
   0.999. Also a model
   from another family, to see whether the profile and the null result hold.
3. **Remove guess contamination.** Compare *high-confidence correct* answers with *incorrect*
   ones, or use option-permutation consistency (correct under all orderings) to define
   "knows the answer".
4. **Templated-cluster robustness.** Add per-subject ID (where n permits), or estimators and
   preprocessing less sensitive to tight clusters (denoising, cosine distance, normalised
   activations, outlier-dimension removal). Report how conclusions change.
5. **Other token positions and datasets.** The mean over answer-option tokens; datasets without
   templated subjects (ARC, CommonsenseQA) and with difficulty annotations.
6. **Local ID.** Point-wise (neighbourhood) ID as an exploratory per-sample quantity, related to
   confidence with appropriate caution. ID remains a property of a neighbourhood, not of a
   prediction.

## Figure index (`results/qwen2.5-0.5b_mmlu/figures/`)

| file | content |
|---|---|
| fig1_id_correct.png / fig2_id_incorrect.png | ID across layers per group, 3 estimators × 2 sites |
| fig3_id_correct_vs_incorrect.png | both groups plus the all-samples curve |
| fig4_id_difference.png | correct − incorrect with repeat intervals; dots = FDR-significant layers (none) |
| fig5_layer_accuracy.png | logit-lens accuracy (top) and overall GRIDE profile (bottom) |
| fig6_confidence_id.png | confidence distributions, ID by confidence tertile, differences under each control |
| fig7_variability.png | per-repeat GRIDE distributions; GRIDE scale dependence |
| fig8_subsets*.png | per-category / split-half / exclusion differences (GRIDE resid.; MLE, TwoNN, MLP variants) |
