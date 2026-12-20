"""Stage 5: research figures, saved to results/<run>/figures/."""

from _common import setup

import numpy as np
import pandas as pd

from geomsig import plotting as P
from geomsig.analysis import _quantile_bins
from geomsig.utils import read_json

cfg, dirs, log = setup(__doc__)
R, F = dirs["results"], dirs["figures"]
summary = pd.read_csv(R / "id_summary.csv")
diff = pd.read_csv(R / "id_differences.csv")
scales = pd.read_csv(R / "id_gride_scales.csv")
comps = pd.read_csv(R / "comparisons.csv")
pred = pd.read_csv(R / "predictions.csv")
layer_acc = pd.read_csv(R / "layer_accuracy.csv")
inf = read_json(R / "inference_summary.json")
sub = pd.read_csv(dirs["data"] / "id_subsamples.csv.gz")
sites, ests = cfg["extraction"]["sites"], cfg["id"]["estimators"]

kb = cfg["analysis"].get("confidence_bins", 3)
names = {3: ["low", "mid", "high"]}.get(kb, [f"q{i + 1}" for i in range(kb)])
pred["confidence_bin"] = np.array(names)[_quantile_bins(pred["confidence"].to_numpy(), kb)]

out = [
    P.plot_group_trajectory(summary, "correct", sites, ests, "Intrinsic dimension across layers - CORRECT predictions",
                            F / "fig1_id_correct.png"),
    P.plot_group_trajectory(summary, "incorrect", sites, ests,
                            "Intrinsic dimension across layers - INCORRECT predictions", F / "fig2_id_incorrect.png"),
    P.plot_comparison(summary, sites, ests, F / "fig3_id_correct_vs_incorrect.png"),
    P.plot_difference(diff, sites, ests, F / "fig4_id_difference.png"),
    P.plot_layer_accuracy(layer_acc, summary[summary.comparison == "overall"], inf["chance_accuracy"],
                          inf["accuracy"], F / "fig5_layer_accuracy.png"),
    P.plot_confidence(summary, diff, pred, F / "fig6_confidence_id.png"),
    P.plot_variability(sub[~sub.estimator.str.startswith("gride_n1=")], scales, F / "fig7_variability.png"),
    P.plot_subsets(diff, comps, F / "fig8_subsets.png"),
]
for est in ests:
    if est != "gride":
        out.append(P.plot_subsets(diff, comps, F / f"fig8_subsets_{est}.png", est=est))
out.append(P.plot_subsets(diff, comps, F / "fig8_subsets_mlp.png", site="mlp"))
for p in out:
    log.info("wrote %s", p)
