"""Layer-wise comparative ID analysis.

Design
------
ID is a property of a *set* of representations, so groups of samples (e.g. correct vs incorrect
predictions) are compared by estimating ID on each group's set of last-token vectors.

* Effect sizes / variability: repeated subsampling *without replacement* (bootstrap with
  replacement would create duplicate points, which breaks nearest-neighbour estimators). In each
  repeat every group contributes the same number ``m`` of points, because ID estimates depend on
  sample size. Repeat r of group A is paired with repeat r of group B to form a distribution of
  differences.
* Matched comparisons: when a comparison has ``strata`` (confidence bins, category, prompt-length
  bins), each repeat draws the same number of points per stratum from every group, so the groups
  have identical stratum composition.
* Significance: label-permutation test on the *full* groups. Under H0 (labels exchangeable) the
  permuted groups have the observed sizes, so any sample-size bias of the estimator is present in
  both the observed statistic and the null; the test is exact up to Monte-Carlo error. With
  ``strata``, labels are permuted within strata, so the null preserves each group's stratum
  composition and the test asks whether the label matters *beyond* the stratifying variable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .id_estimators import NeighborIndex, estimate_all, pairwise_distances, required_neighbors


@dataclass
class Comparison:
    name: str
    labels: np.ndarray                 # group label per pooled sample
    pool: np.ndarray                   # sample indices (rows of the activation array)
    pair: tuple[str, str] | None       # groups to contrast (first minus second)
    strata: np.ndarray | None = None   # stratum per pooled sample, for matching / permutation
    m: int = 0                         # points per group per repeat
    include_scales: bool = False
    status: str = "ok"
    message: str = ""
    sizes: dict = field(default_factory=dict)

    @property
    def groups(self) -> list[str]:
        """Contrasted groups first (in contrast order), then any others alphabetically."""
        present = set(self.labels.tolist())
        lead = list(self.pair) if self.pair else []
        return lead + sorted(present - set(lead))


def _quantile_bins(x: np.ndarray, k: int) -> np.ndarray:
    edges = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


def _matched_capacity(labels, strata, groups) -> dict:
    caps = {}
    for s in np.unique(strata):
        in_s = strata == s
        caps[s] = min(int((in_s & (labels == g)).sum()) for g in groups)
    return caps


def finalize(comp: Comparison, an_cfg: dict, k_needed: int) -> Comparison:
    """Choose the per-group subsample size and flag insufficient comparisons."""
    groups = comp.groups
    comp.sizes = {g: int((comp.labels == g).sum()) for g in groups}
    if comp.strata is not None:
        avail = sum(_matched_capacity(comp.labels, comp.strata, groups).values())
    else:
        avail = min(comp.sizes.values())
    m = an_cfg.get("n_per_group") or int(0.9 * avail)
    m = min(m, an_cfg["max_per_group"], avail)
    comp.m = int(m)
    min_size = max(an_cfg["min_group_size"], k_needed + 2)
    if comp.m < min_size:
        comp.status = "insufficient"
        comp.message = f"per-group subsample {comp.m} < minimum {min_size} (sizes {comp.sizes})"
    return comp


def build_comparisons(pred: pd.DataFrame, cfg: dict) -> list[Comparison]:
    an, seed = cfg["analysis"], cfg["seed"]
    k_needed = required_neighbors(cfg["id"])
    n = len(pred)
    idx = np.arange(n)
    corr = np.where(pred["correct"].to_numpy(), "correct", "incorrect")
    ci = ("correct", "incorrect")
    comps = [
        Comparison("overall", np.array(["all"] * n), idx, None),
        Comparison("correct_vs_incorrect", corr, idx, ci, include_scales=True),
        Comparison("confidence_matched", corr, idx, ci,
                   strata=_quantile_bins(pred["confidence"].to_numpy(), an.get("matching_bins", 5))),
        Comparison("category_matched", corr, idx, ci, strata=pred["category"].to_numpy()),
        Comparison("length_matched", corr, idx, ci,
                   strata=_quantile_bins(pred["n_prompt_tokens"].to_numpy(), an.get("matching_bins", 5))),
    ]
    kb = an.get("confidence_bins", 3)
    names = {3: ["low", "mid", "high"]}.get(kb, [f"q{i + 1}" for i in range(kb)])
    conf_lab = np.array(names)[_quantile_bins(pred["confidence"].to_numpy(), kb)]
    comps.append(Comparison("confidence_bins", conf_lab, idx, (names[-1], names[0])))
    # RQ4: consistency across question subsets
    for cat in sorted(pred["category"].unique()):
        sel = idx[pred["category"].to_numpy() == cat]
        comps.append(Comparison(f"category={cat}", corr[sel], sel, ci))
    half = np.random.default_rng(seed).permutation(n) % 2
    for h in (0, 1):
        sel = idx[half == h]
        comps.append(Comparison(f"half={h + 1}", corr[sel], sel, ci))
    # Subject-level controls (appended last so earlier comparisons keep their random streams).
    # Subjects differ strongly in accuracy and in how templated their questions are, so subject
    # composition can drive group differences in geometry; matching on the 4 coarse categories
    # does not remove this.
    if "subject" in pred:
        subj = pred["subject"].to_numpy()
        comps.append(Comparison("subject_matched", corr, idx, ci, strata=subj))
        hl = conf_lab != names[len(names) // 2] if kb == 3 else np.isin(conf_lab, [names[0], names[-1]])
        comps.append(Comparison("confidence_bins_subject_matched", conf_lab[hl], idx[hl], (names[-1], names[0]),
                                strata=subj[hl]))
        for s in an.get("sensitivity_exclude_subjects", []) or []:
            sel = idx[subj != s]
            comps.append(Comparison(f"excl={s}", corr[sel], sel, ci))
    return [finalize(c, an, k_needed) for c in comps]


def sample_groups(comp: Comparison, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One repeat: ``m`` pooled-sample indices per group (stratum-matched if strata are set)."""
    out = {}
    if comp.strata is None:
        for g in comp.groups:
            members = comp.pool[comp.labels == g]
            out[g] = rng.choice(members, size=comp.m, replace=False)
        return out
    caps = _matched_capacity(comp.labels, comp.strata, comp.groups)
    total = sum(caps.values())
    # allocate m across strata proportionally to the matched capacity (largest remainder)
    raw = {s: c * comp.m / total for s, c in caps.items()}
    alloc = {s: int(np.floor(v)) for s, v in raw.items()}
    for s in sorted(raw, key=lambda s: raw[s] - alloc[s], reverse=True)[: comp.m - sum(alloc.values())]:
        alloc[s] += 1
    for g in comp.groups:
        parts = []
        for s, a in alloc.items():
            if a:
                members = comp.pool[(comp.labels == g) & (comp.strata == s)]
                parts.append(rng.choice(members, size=a, replace=False))
        out[g] = np.concatenate(parts)
    return out


def _estimates(index: NeighborIndex, rows: np.ndarray, id_cfg: dict, k: int, scales: bool):
    return estimate_all(index.subset(rows, k), id_cfg, include_scales=scales)


def _permute(labels: np.ndarray, strata: np.ndarray | None, rng) -> np.ndarray:
    if strata is None:
        return rng.permutation(labels)
    out = labels.copy()
    for s in np.unique(strata):
        pos = np.flatnonzero(strata == s)
        out[pos] = labels[rng.permutation(pos)]
    return out


def analyze_layer(X: np.ndarray, comps: list[Comparison], id_cfg: dict, an_cfg: dict,
                  seed: int, site: str, layer: int) -> tuple[list[dict], list[dict]]:
    """All comparisons for one (site, layer). X: (N, d) activations of that layer."""
    D = NeighborIndex(pairwise_distances(X))
    k_main = required_neighbors({**id_cfg, "gride": {**id_cfg["gride"], "scales": []}})
    k_all = required_neighbors(id_cfg)
    site_code = {"residual": 0, "mlp": 1}.get(site, 9)
    sub_rows, perm_rows = [], []
    for ci, comp in enumerate(comps):
        if comp.status != "ok":
            continue
        rng = np.random.default_rng([seed, site_code, layer, ci])
        base = {"comparison": comp.name, "site": site, "layer": layer}
        # unbalanced full-group estimates (rep = -1), for reference only
        for g in comp.groups:
            members = comp.pool[comp.labels == g]
            for r in _estimates(D, members, id_cfg, k_main, False):
                sub_rows.append({**base, "group": g, "rep": -1, "n_points": len(members), **r.as_dict()})
        # balanced repeated subsampling
        k = k_all if comp.include_scales else k_main
        for rep in range(an_cfg["n_repeats"]):
            for g, rows in sample_groups(comp, rng).items():
                for r in _estimates(D, rows, id_cfg, k, comp.include_scales):
                    sub_rows.append({**base, "group": g, "rep": rep, "n_points": len(rows), **r.as_dict()})
        # permutation test on full groups
        if comp.pair is None or an_cfg.get("n_permutations", 0) <= 0:
            continue
        a, b = comp.pair
        in_pair = np.isin(comp.labels, comp.pair)
        labels, pool = comp.labels[in_pair], comp.pool[in_pair]
        strata = comp.strata[in_pair] if comp.strata is not None else None

        def stat(lab):
            ea = _estimates(D, pool[lab == a], id_cfg, k_main, False)
            eb = _estimates(D, pool[lab == b], id_cfg, k_main, False)
            return {x.estimator: x.id - y.id for x, y in zip(ea, eb)}

        obs = stat(labels)
        null = {e: [] for e in obs}
        for _ in range(an_cfg["n_permutations"]):
            for e, v in stat(_permute(labels, strata, rng)).items():
                null[e].append(v)
        for e, t in obs.items():
            nv = np.asarray(null[e], dtype=float)
            nv = nv[np.isfinite(nv)]
            if not np.isfinite(t) or nv.size == 0:
                p = np.nan
            else:
                ge = (1 + (nv >= t).sum()) / (nv.size + 1)
                le = (1 + (nv <= t).sum()) / (nv.size + 1)
                p = min(1.0, 2 * min(ge, le))
            perm_rows.append({**base, "estimator": e, "contrast": f"{a}-{b}", "stat_full_groups": t,
                              "null_mean": float(nv.mean()) if nv.size else np.nan,
                              "null_sd": float(nv.std()) if nv.size else np.nan,
                              "n_perm_valid": int(nv.size), "p_value": p,
                              "stratified": strata is not None})
    return sub_rows, perm_rows


def comparisons_table(comps: list[Comparison]) -> pd.DataFrame:
    return pd.DataFrame([{
        "comparison": c.name, "groups": "|".join(c.groups), "contrast": "-".join(c.pair) if c.pair else "",
        "sizes": "; ".join(f"{g}={n}" for g, n in c.sizes.items()), "m_per_group": c.m,
        "matched_on_strata": c.strata is not None, "status": c.status, "message": c.message,
    } for c in comps])


# ----------------------------------------------------------------------------- summaries

def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values (NaNs preserved)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    if pv.size == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * pv.size / np.arange(1, pv.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def summarize_groups(sub: pd.DataFrame) -> pd.DataFrame:
    """Mean / sd / 95% percentile interval of ID per comparison, site, layer, group, estimator
    over balanced repeats; failure counts are kept, not hidden."""
    bal = sub[sub["rep"] >= 0]
    g = bal.groupby(["comparison", "site", "layer", "group", "estimator"])
    out = g["id"].agg(id_mean="mean", id_sd="std",
                      id_lo=lambda x: np.nanpercentile(x, 2.5), id_hi=lambda x: np.nanpercentile(x, 97.5))
    out["n_repeats"] = g.size()
    out["n_failed"] = g["status"].agg(lambda s: int((s == "failed").sum()))
    out["n_at_bound"] = g["status"].agg(lambda s: int((s == "at_bound").sum()))
    out["n_points"] = g["n_points"].first()
    full = sub[sub["rep"] == -1].set_index(["comparison", "site", "layer", "group", "estimator"])
    out["id_full_group"] = full["id"].reindex(out.index)
    out["n_full_group"] = full["n_points"].reindex(out.index)
    return out.reset_index()


def summarize_differences(sub: pd.DataFrame, perm: pd.DataFrame, comps: list[Comparison],
                          alpha: float) -> pd.DataFrame:
    """Paired-repeat ID differences (group a - group b) with percentile intervals, joined with the
    permutation p-values and BH q-values (corrected across layers within comparison/site/estimator)."""
    bal = sub[sub["rep"] >= 0]
    rows = []
    for c in comps:
        if c.pair is None or c.status != "ok":
            continue
        a, b = c.pair
        s = bal[bal["comparison"] == c.name]
        piv = s.pivot_table(index=["site", "layer", "estimator", "rep"], columns="group", values="id")
        diff = (piv[a] - piv[b]).rename("delta").reset_index()
        g = diff.groupby(["site", "layer", "estimator"])["delta"]
        d = g.agg(delta_mean="mean", delta_sd="std",
                  delta_lo=lambda x: np.nanpercentile(x, 2.5), delta_hi=lambda x: np.nanpercentile(x, 97.5),
                  frac_positive=lambda x: float((x > 0).mean())).reset_index()
        d.insert(0, "comparison", c.name)
        d.insert(1, "contrast", f"{a}-{b}")
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    if perm is not None and len(perm):
        out = out.merge(perm.drop(columns=["contrast"]), on=["comparison", "site", "layer", "estimator"], how="left")
        out["q_value"] = np.nan
        for _, idx in out.groupby(["comparison", "site", "estimator"]).groups.items():
            out.loc[idx, "q_value"] = bh_fdr(out.loc[idx, "p_value"].to_numpy())
        out["significant"] = out["q_value"] < alpha
    return out


def divergence_layers(diff: pd.DataFrame, min_run: int = 2) -> pd.DataFrame:
    """First layer with an FDR-significant difference, and first layer that starts a run of at
    least ``min_run`` consecutive significant layers."""
    rows = []
    for (comp, site, est), d in diff.groupby(["comparison", "site", "estimator"]):
        d = d.sort_values("layer")
        sig = d["significant"].fillna(False).to_numpy().astype(bool)
        layers = d["layer"].to_numpy()
        first = int(layers[sig][0]) if sig.any() else None
        sustained = None
        for i in range(len(sig) - min_run + 1):
            if sig[i:i + min_run].all():
                sustained = int(layers[i])
                break
        rows.append({"comparison": comp, "site": site, "estimator": est,
                     "n_significant_layers": int(sig.sum()), "n_layers": len(sig),
                     "first_significant_layer": first, f"first_sustained_layer_run{min_run}": sustained,
                     "significant_layers": ",".join(map(str, layers[sig]))})
    return pd.DataFrame(rows)


def trajectory_features(sub: pd.DataFrame, comparison: str = "correct_vs_incorrect") -> pd.DataFrame:
    """Per group: peak ID, peak layer, last-layer ID and the late-layer drop (peak - last), each
    computed within every balanced repeat and summarised by mean and 95% percentile interval."""
    bal = sub[(sub["rep"] >= 0) & (sub["comparison"] == comparison)]
    rows = []
    for (site, est, grp), d in bal.groupby(["site", "estimator", "group"]):
        piv = d.pivot_table(index="rep", columns="layer", values="id").sort_index(axis=1)
        vals = piv.to_numpy()
        last_layer = piv.columns.max()
        feats = {
            "peak_id": np.nanmax(vals, axis=1),
            "peak_layer": piv.columns.to_numpy()[np.nanargmax(vals, axis=1)],
            "last_layer_id": piv[last_layer].to_numpy(),
        }
        feats["late_drop"] = feats["peak_id"] - feats["last_layer_id"]
        for name, v in feats.items():
            rows.append({"comparison": comparison, "site": site, "estimator": est, "group": grp, "feature": name,
                         "mean": float(np.mean(v)), "lo": float(np.percentile(v, 2.5)),
                         "hi": float(np.percentile(v, 97.5))})
    return pd.DataFrame(rows)


def consistency_table(diff: pd.DataFrame, reference: str = "correct_vs_incorrect") -> pd.DataFrame:
    """How similar each subset's difference curve is to the full-sample curve (Pearson r across
    layers, fraction of layers with the same sign) - descriptive, for RQ4."""
    keys = ["site", "estimator", "layer"]
    ref = diff.loc[diff["comparison"] == reference, keys + ["delta_mean"]].rename(columns={"delta_mean": "ref"})
    rows = []
    for (comp, site, est), d in diff[diff["comparison"] != reference].groupby(["comparison", "site", "estimator"]):
        m = d.merge(ref, on=keys).dropna(subset=["delta_mean", "ref"])
        if len(m) < 3:
            continue
        rows.append({"comparison": comp, "site": site, "estimator": est,
                     "pearson_r_vs_full": float(np.corrcoef(m["ref"], m["delta_mean"])[0, 1]),
                     "sign_agreement": float((np.sign(m["ref"]) == np.sign(m["delta_mean"])).mean()),
                     "mean_delta": float(m["delta_mean"].mean()),
                     "n_sig_layers": int(d["significant"].fillna(False).sum()) if "significant" in d else np.nan})
    return pd.DataFrame(rows)
