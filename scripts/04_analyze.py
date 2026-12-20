"""Stage 4: statistical summaries of the ID estimates.

Outputs (results/<run>/)
  id_summary.csv            mean/sd/95% interval of ID per comparison, site, layer, group, estimator
  id_differences.csv        paired-repeat differences + permutation p-values + BH q-values
  divergence_layers.csv     first significant / first sustained divergence layer
  trajectory_features.csv   peak ID, peak layer, last-layer ID, late drop per group
  subset_consistency.csv    agreement of each subset's difference curve with the full sample
  id_gride_scales.csv       GRIDE estimates across neighbourhood scales (correct vs incorrect)
  id_failures.csv           every failed / at-bound estimate (never silently discarded)
  analysis_summary.json     headline numbers
"""

from _common import setup

import numpy as np
import pandas as pd

from geomsig.analysis import (
    build_comparisons, consistency_table, divergence_layers, summarize_differences, summarize_groups,
    trajectory_features,
)
from geomsig.utils import write_json

cfg, dirs, log = setup(__doc__)
R = dirs["results"]
pred = pd.read_csv(R / "predictions.csv")
comps = build_comparisons(pred, cfg)
sub = pd.read_csv(dirs["data"] / "id_subsamples.csv.gz")
perm = pd.read_csv(R / "permutation_tests.csv")
alpha = cfg["analysis"]["alpha"]

main_est = cfg["id"]["estimators"]
is_scale = sub["estimator"].str.startswith("gride_n1=")
sub[~sub["status"].eq("ok")].to_csv(R / "id_failures.csv", index=False)

groups = summarize_groups(sub[~is_scale])
groups.to_csv(R / "id_summary.csv", index=False)
summarize_groups(sub[is_scale]).to_csv(R / "id_gride_scales.csv", index=False)

diff = summarize_differences(sub[~is_scale], perm, comps, alpha)
diff.to_csv(R / "id_differences.csv", index=False)
div = divergence_layers(diff, min_run=2)
div.to_csv(R / "divergence_layers.csv", index=False)
feats = trajectory_features(sub[~is_scale])
feats.to_csv(R / "trajectory_features.csv", index=False)
cons = consistency_table(diff)
cons.to_csv(R / "subset_consistency.csv", index=False)

main = diff[diff["comparison"] == "correct_vs_incorrect"]
summary = {
    "n_estimates": int(len(sub)),
    "n_failed_estimates": int((sub["status"] == "failed").sum()),
    "n_at_bound_estimates": int((sub["status"] == "at_bound").sum()),
    "correct_vs_incorrect": {
        f"{site}/{est}": {
            "n_significant_layers": int(d["significant"].sum()),
            "mean_delta_correct_minus_incorrect": float(d["delta_mean"].mean()),
            "layers_delta_positive": int((d["delta_mean"] > 0).sum()),
            "layers_delta_negative": int((d["delta_mean"] < 0).sum()),
        } for (site, est), d in main.groupby(["site", "estimator"])},
}
write_json(summary, R / "analysis_summary.json")
log.info("divergence:\n%s", div[div.comparison == "correct_vs_incorrect"].to_string())
log.info("summary: %s", summary)
