import numpy as np
import pandas as pd

from geomsig.analysis import (
    Comparison, analyze_layer, bh_fdr, build_comparisons, divergence_layers, finalize, sample_groups,
    summarize_differences, summarize_groups,
)

ID_CFG = {"estimators": ["gride", "twonn", "mle"], "twonn": {"discard_fraction": 0.1},
          "mle": {"k": 10}, "gride": {"n1": 2, "scales": [1, 2, 4], "d_max": 100}}
AN_CFG = {"n_per_group": None, "max_per_group": 200, "n_repeats": 6, "n_permutations": 99,
          "min_group_size": 20, "alpha": 0.05}


def _two_groups(d_a, d_b, n=300, D=40, seed=0):
    rng = np.random.default_rng(seed)
    def emb(d):
        Q, _ = np.linalg.qr(rng.normal(size=(D, d)))
        return rng.normal(size=(n, d)) @ Q.T
    X = np.vstack([emb(d_a), emb(d_b)])
    labels = np.array(["a"] * n + ["b"] * n)
    return X, labels


def test_bh_fdr_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.2, np.nan])
    q = bh_fdr(p)
    np.testing.assert_allclose(q[:4], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2], rtol=1e-12)
    assert np.isnan(q[4])


def test_matched_sampling_equalises_strata():
    labels = np.array(["a"] * 60 + ["b"] * 40)
    strata = np.r_[np.repeat([0, 1], [45, 15]), np.repeat([0, 1], [10, 30])]
    comp = finalize(Comparison("t", labels, np.arange(100), ("a", "b"), strata=strata), {**AN_CFG, "min_group_size": 5}, 4)
    assert comp.m == int(0.9 * (10 + 15))
    s = sample_groups(comp, np.random.default_rng(0))
    for g in ("a", "b"):
        assert len(s[g]) == comp.m and len(set(s[g])) == comp.m
        assert np.all(labels[s[g]] == g)
    assert np.bincount(strata[s["a"]], minlength=2).tolist() == np.bincount(strata[s["b"]], minlength=2).tolist()


def test_insufficient_groups_are_flagged():
    labels = np.array(["a"] * 100 + ["b"] * 15)
    comp = finalize(Comparison("t", labels, np.arange(115), ("a", "b")), AN_CFG, 8)
    assert comp.status == "insufficient" and "minimum" in comp.message


def _run(X, labels):
    comp = finalize(Comparison("t", labels, np.arange(len(labels)), ("a", "b")), AN_CFG, 8)
    sub, perm = analyze_layer(X, [comp], ID_CFG, AN_CFG, seed=0, site="residual", layer=1)
    sub, perm = pd.DataFrame(sub), pd.DataFrame(perm)
    return comp, sub, perm


def test_detects_real_difference_and_not_a_null_one():
    X, lab = _two_groups(3, 9)
    comp, sub, perm = _run(X, lab)
    g = perm.set_index("estimator")
    assert (g["p_value"] < 0.05).all()
    assert (g["stat_full_groups"] < 0).all()  # a (d=3) - b (d=9) < 0
    # null: both groups drawn from the same distribution
    X0, _ = _two_groups(6, 6)
    rng = np.random.default_rng(1)
    X0 = X0[rng.permutation(len(X0))]
    _, _, perm0 = _run(X0, lab)
    assert (perm0["p_value"] > 0.01).all()


def test_summaries_and_divergence():
    X, lab = _two_groups(3, 9)
    comp, sub, perm = _run(X, lab)
    gs = summarize_groups(sub)
    assert set(gs["group"]) == {"a", "b"} and (gs["n_repeats"] == AN_CFG["n_repeats"]).all()
    assert (gs["n_failed"] == 0).all()
    diff = summarize_differences(sub, perm, [comp], alpha=0.05)
    assert (diff["delta_hi"] < 0).all() and diff["significant"].all()
    div = divergence_layers(diff, min_run=1)
    assert (div["first_significant_layer"] == 1).all()


def test_build_comparisons_from_predictions():
    rng = np.random.default_rng(0)
    n = 600
    pred = pd.DataFrame({"correct": rng.uniform(size=n) < 0.6, "confidence": rng.uniform(0.25, 1, n),
                         "category": rng.choice(["STEM", "humanities", "other", "social_sciences"], n),
                         "n_prompt_tokens": rng.integers(50, 400, n),
                         "subject": rng.choice(["s1", "s2", "s3"], n)})
    cfg = {"seed": 0, "id": ID_CFG, "analysis": {**AN_CFG, "confidence_bins": 3,
                                                 "sensitivity_exclude_subjects": ["s3"]}}
    comps = {c.name: c for c in build_comparisons(pred, cfg)}
    assert {"overall", "correct_vs_incorrect", "confidence_matched", "category_matched", "length_matched",
            "confidence_bins", "category=STEM", "half=1", "half=2"} <= set(comps)
    c = comps["correct_vs_incorrect"]
    assert c.groups == ["correct", "incorrect"] and c.m == min(200, int(0.9 * c.sizes["incorrect"]))
    assert comps["confidence_bins"].pair == ("high", "low")
    assert comps["subject_matched"].strata is not None
    hl = comps["confidence_bins_subject_matched"]
    assert set(hl.labels) == {"high", "low"} and hl.pair == ("high", "low")
    assert not np.isin(comps["excl=s3"].pool, np.flatnonzero(pred.subject == "s3")).any()
    names = list(comps)
    assert names.index("half=2") < names.index("subject_matched")  # appended last: earlier streams unchanged
    h1, h2 = comps["half=1"].pool, comps["half=2"].pool
    assert len(np.intersect1d(h1, h2)) == 0 and len(h1) + len(h2) == n
