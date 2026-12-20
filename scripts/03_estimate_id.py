"""Stage 3: intrinsic-dimension estimation for every comparison, site and layer.

For each (site, layer) the full pairwise distance matrix of last-token vectors is computed once;
every comparison then runs repeated balanced subsampling and (for contrasts) a permutation test.
(site, layer) jobs run in parallel with joblib.

Outputs
  data/<run>/id_subsamples.csv.gz   every individual estimate (incl. failures)  - git-ignored
  results/<run>/permutation_tests.csv
  results/<run>/comparisons.csv     groups, sizes, subsample size, status of every comparison
"""

from _common import setup

import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from geomsig.analysis import analyze_layer, build_comparisons, comparisons_table


def job(path, layer, comps, id_cfg, an_cfg, seed, site):
    X = np.load(path, mmap_mode="r")[:, layer, :].astype(np.float64)
    return analyze_layer(X, comps, id_cfg, an_cfg, seed, site, layer + 1)  # layers reported 1-based


cfg, dirs, log = setup(__doc__)
pred = pd.read_csv(dirs["results"] / "predictions.csv")
comps = build_comparisons(pred, cfg)
table = comparisons_table(comps)
table.to_csv(dirs["results"] / "comparisons.csv", index=False)
log.info("comparisons:\n%s", table.to_string())

sites = cfg["extraction"]["sites"]
n_layers = np.load(dirs["data"] / f"activations_{sites[0]}.npy", mmap_mode="r").shape[1]
tasks = [(dirs["data"] / f"activations_{s}.npy", l, s) for s in sites for l in range(n_layers)]
n_jobs = cfg["analysis"].get("n_jobs") or max(1, (os.cpu_count() or 2) - 2)
log.info("running %d (site, layer) jobs on %d workers", len(tasks), n_jobs)
t0 = time.time()
results = Parallel(n_jobs=n_jobs, verbose=5)(
    delayed(job)(p, l, comps, cfg["id"], cfg["analysis"], cfg["seed"], s) for p, l, s in tasks)
log.info("ID estimation took %.1f min", (time.time() - t0) / 60)

sub = pd.DataFrame([r for s, _ in results for r in s])
perm = pd.DataFrame([r for _, p in results for r in p])
sub.to_csv(dirs["data"] / "id_subsamples.csv.gz", index=False)
perm.to_csv(dirs["results"] / "permutation_tests.csv", index=False)
bad = sub[sub["status"] != "ok"]
log.info("%d estimates, %d not ok (%s)", len(sub), len(bad), bad["status"].value_counts().to_dict())
