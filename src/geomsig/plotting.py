"""Research figures (matplotlib, static PNG).

Colour roles follow a validated categorical palette (first three slots are colour-blind safe
for all pairs): blue = correct, orange = incorrect, aqua = a third series. Ordered groups
(confidence bins) use a single-hue sequential ramp. No dual axes; every multi-series panel has
a legend; shaded bands are 95% percentile intervals over balanced subsampling repeats.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET, GREEN = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#008a17"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#a9cdf5", "#5a9fea", "#1659a8"]  # light -> dark, for ordered bins
GROUP_COLORS = {"correct": BLUE, "incorrect": ORANGE, "all": INK2}
EST_LABEL = {"gride": "GRIDE", "twonn": "TwoNN", "mle": "MLE"}
SITE_LABEL = {"residual": "residual stream (block output)", "mlp": "MLP output"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "legend.frameon": False,
})


def _save(fig, path: Path) -> Path:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _band(ax, d, color, label, ls="-", marker=None):
    d = d.sort_values("layer")
    ax.fill_between(d["layer"], d["id_lo"], d["id_hi"], color=color, alpha=0.18, linewidth=0)
    ax.plot(d["layer"], d["id_mean"], color=color, label=label, ls=ls, marker=marker, markersize=3)


def _grid_axes(sites, estimators, sharey="row", height=2.6):
    fig, axes = plt.subplots(len(sites), len(estimators), figsize=(3.4 * len(estimators), height * len(sites)),
                             squeeze=False, sharex=True, sharey=sharey)
    for i, s in enumerate(sites):
        for j, e in enumerate(estimators):
            axes[i, j].set_title(f"{EST_LABEL.get(e, e)} - {SITE_LABEL.get(s, s)}", fontsize=9)
            if i == len(sites) - 1:
                axes[i, j].set_xlabel("layer")
            if j == 0:
                axes[i, j].set_ylabel("intrinsic dimension")
    return fig, axes


def plot_group_trajectory(summary, group, sites, estimators, title, path, m=None):
    """Plots 1 & 2: ID across layers for a single group, one panel per estimator x site."""
    s = summary[(summary.comparison == "correct_vs_incorrect") & (summary.group == group)]
    fig, axes = _grid_axes(sites, estimators)
    for i, site in enumerate(sites):
        for j, est in enumerate(estimators):
            _band(axes[i, j], s[(s.site == site) & (s.estimator == est)], GROUP_COLORS[group],
                  f"{group} (mean, 95% interval)")
    axes[0, 0].legend(loc="best")
    n = s["n_points"].iloc[0] if len(s) else m
    fig.suptitle(f"{title}\n{n} points per repeat, {int(s['n_repeats'].max())} subsampling repeats", y=1.02)
    return _save(fig, path)


def plot_comparison(summary, sites, estimators, path):
    """Plot 3: correct vs incorrect trajectories, with the whole-sample trajectory for reference."""
    fig, axes = _grid_axes(sites, estimators)
    for i, site in enumerate(sites):
        for j, est in enumerate(estimators):
            ax = axes[i, j]
            sel = (summary.site == site) & (summary.estimator == est)
            ov = summary[sel & (summary.comparison == "overall")]
            ax.plot(ov["layer"], ov["id_mean"], color=INK2, ls="--", lw=1.2, label="all samples")
            for g in ("correct", "incorrect"):
                _band(ax, summary[sel & (summary.comparison == "correct_vs_incorrect") & (summary.group == g)],
                      GROUP_COLORS[g], g)
    axes[0, 0].legend(loc="best")
    fig.suptitle("Intrinsic dimension of last-token representations: correct vs incorrect predictions\n"
                 "(equal-size balanced subsamples; bands = 95% interval over repeats)", y=1.02)
    return _save(fig, path)


def _diff_panel(ax, d, color=INK, label=None, show_sig=True):
    d = d.sort_values("layer")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.fill_between(d["layer"], d["delta_lo"], d["delta_hi"], color=color, alpha=0.15, linewidth=0)
    ax.plot(d["layer"], d["delta_mean"], color=color, label=label)
    if show_sig and "significant" in d:
        sig = d[d["significant"].fillna(False).astype(bool)]
        ax.scatter(sig["layer"], sig["delta_mean"], s=22, color=color, edgecolor="white", linewidth=1.2, zorder=3,
                   label="FDR q < 0.05 (permutation)" if label is None else None)


def plot_difference(diff, sites, estimators, path, comparison="correct_vs_incorrect"):
    """Plot 4: layer-wise ID difference (correct - incorrect)."""
    d = diff[diff.comparison == comparison]
    fig, axes = _grid_axes(sites, estimators)
    for i, site in enumerate(sites):
        for j, est in enumerate(estimators):
            _diff_panel(axes[i, j], d[(d.site == site) & (d.estimator == est)])
            if j == 0:
                axes[i, j].set_ylabel("ID(correct) - ID(incorrect)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(loc="best")
    fig.suptitle("Layer-wise ID difference, correct minus incorrect\n"
                 "line = mean paired-repeat difference, band = 95% interval; dots = layers significant "
                 "after BH-FDR across layers", y=1.03)
    return _save(fig, path)


def plot_layer_accuracy(layer_acc, overall, chance, final_acc, path, est="gride", site="residual"):
    """Plot 5: logit-lens accuracy across layers (top) above the overall ID trajectory (bottom).
    Two separate y-axes in two stacked panels - never a dual-axis chart."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    a1.plot(layer_acc["layer"], layer_acc["logit_lens_accuracy"], color=BLUE, marker="o", markersize=3,
            label="logit-lens accuracy")
    a1.axhline(chance, color=INK2, ls=":", lw=1, label=f"chance ({chance:.2f})")
    a1.axhline(final_acc, color=INK2, ls="--", lw=1, label=f"model output ({final_acc:.3f})")
    a1.set_ylabel("accuracy")
    a1.set_title("Answer accuracy decoded from each layer (final norm + unembedding on residual stream)")
    a1.legend(loc="upper left")
    o = overall[(overall.estimator == est) & (overall.site == site)]
    _band(a2, o, INK2, f"all samples, {EST_LABEL[est]}")
    a2.set_ylabel(f"ID ({EST_LABEL[est]})")
    a2.set_xlabel("layer")
    a2.set_title(f"Intrinsic dimension of all samples - {SITE_LABEL[site]}")
    a2.legend(loc="best")
    return _save(fig, path)


def plot_confidence(summary, diff, pred, path, est="gride", sites=("residual", "mlp")):
    """Plot 6: (a) confidence distributions by correctness; (b,c) ID by confidence tertile; (d,e)
    correct-incorrect difference raw vs matched on confidence / category / prompt length."""
    fig = plt.figure(figsize=(11, 6.6))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[:, 0])
    bins = np.linspace(0.25, 1, 26)
    for g, c in (("correct", BLUE), ("incorrect", ORANGE)):
        v = pred.loc[pred.correct == (g == "correct"), "confidence"]
        ax.hist(v, bins=bins, color=c, alpha=0.55, label=f"{g} (n={len(v)}, mean={v.mean():.2f})",
                edgecolor="white", linewidth=0.5)
    ax.set_xlabel("confidence (max letter probability)")
    ax.set_ylabel("number of questions")
    ax.set_title("(a) Confidence by correctness")
    ax.legend(loc="upper left")
    cb = summary[(summary.comparison == "confidence_bins") & (summary.estimator == est)]
    order = [g for g in ("low", "mid", "high") if g in set(cb.group)] or sorted(cb.group.unique())
    acc = {}
    if "confidence_bin" in pred:
        acc = pred.groupby("confidence_bin")["correct"].mean().to_dict()
    for k, site in enumerate(sites):
        a = fig.add_subplot(gs[0, k + 1])
        for g, c in zip(order, SEQ_BLUE[-len(order):] if len(order) <= 3 else plt.cm.Blues(np.linspace(.35, .9, len(order)))):
            lab = f"{g} confidence" + (f" (acc {acc[g]:.2f})" if g in acc else "")
            _band(a, cb[(cb.site == site) & (cb.group == g)], c, lab)
        a.set_title(f"({'bc'[k]}) ID by confidence tertile - {site}", fontsize=9)
        a.set_ylabel(f"ID ({EST_LABEL[est]})")
        a.legend(loc="best")
        a2 = fig.add_subplot(gs[1, k + 1], sharex=a)
        styles = [("correct_vs_incorrect", INK, "-", "unmatched"), ("confidence_matched", BLUE, "-", "confidence-matched"),
                  ("category_matched", AQUA, "--", "category-matched"), ("length_matched", VIOLET, ":", "length-matched"),
                  ("subject_matched", GREEN, "-.", "subject-matched")]
        a2.axhline(0, color=INK2, lw=0.8)
        for comp, c, ls, lab in styles:
            d = diff[(diff.comparison == comp) & (diff.site == site) & (diff.estimator == est)].sort_values("layer")
            if len(d):
                a2.plot(d["layer"], d["delta_mean"], color=c, ls=ls, label=lab, lw=1.6)
                sig = d[d["significant"].fillna(False).astype(bool)] if "significant" in d else d.iloc[:0]
                a2.scatter(sig["layer"], sig["delta_mean"], s=16, color=c, edgecolor="white", linewidth=1, zorder=3)
        a2.set_title(f"({'de'[k]}) correct - incorrect, with controls - {site}", fontsize=9)
        a2.set_xlabel("layer")
        a2.set_ylabel("ID difference")
        a2.legend(loc="best", fontsize=7)
    fig.suptitle(f"Confidence, correctness and intrinsic dimension ({EST_LABEL[est]}); dots = FDR-significant layers",
                 y=1.01)
    fig.tight_layout()
    return _save(fig, path)


def plot_variability(sub, scales, path, est="gride", site="residual"):
    """Plot 7: spread of individual subsample estimates per layer (top) and GRIDE scale
    dependence (bottom) for correct vs incorrect."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.4))
    s = sub[(sub.comparison == "correct_vs_incorrect") & (sub.estimator == est) & (sub.site == site) & (sub.rep >= 0)]
    layers = sorted(s.layer.unique())
    for off, g, c in ((-0.18, "correct", BLUE), (0.18, "incorrect", ORANGE)):
        data = [s[(s.layer == l) & (s.group == g)]["id"].dropna().to_numpy() for l in layers]
        bp = a1.boxplot(data, positions=np.array(layers) + off, widths=0.32, patch_artist=True, showfliers=False,
                        manage_ticks=False)
        for b in bp["boxes"]:
            b.set(facecolor=c, alpha=0.5, edgecolor=c)
        for part in ("whiskers", "caps", "medians"):
            for ln in bp[part]:
                ln.set(color=c, linewidth=1)
        a1.plot([], [], color=c, lw=6, alpha=0.5, label=g)
    a1.set_xlabel("layer")
    a1.set_ylabel(f"ID ({EST_LABEL[est]})")
    a1.set_title(f"Distribution of {EST_LABEL[est]} estimates over subsampling repeats - {SITE_LABEL[site]}")
    a1.legend(loc="best")
    sc = scales[(scales.comparison == "correct_vs_incorrect") & (scales.site == site)]
    if len(sc):
        sc = sc.assign(n1=sc.estimator.str.extract(r"n1=(\d+)")[0].astype(int))
        n1s = sorted(sc.n1.unique())
        pick = [layers[0], layers[len(layers) // 2], layers[-1]]
        for li, (l, ls) in enumerate(zip(pick, ("-", "--", ":"))):
            for g, c in (("correct", BLUE), ("incorrect", ORANGE)):
                d = sc[(sc.layer == l) & (sc.group == g)].sort_values("n1")
                a2.plot(d.n1, d.id_mean, color=c, ls=ls, marker="o", markersize=3,
                        label=f"{g}, layer {l}")
        a2.set_xscale("log", base=2)
        a2.set_xticks(n1s, [str(n) for n in n1s])
        a2.set_xlabel("GRIDE neighbourhood scale n1 (ratio of 2*n1-th to n1-th neighbour distance)")
        a2.set_ylabel("ID (GRIDE)")
        a2.set_title("Scale dependence of GRIDE estimates (mean over repeats)")
        a2.legend(loc="best", ncol=3, fontsize=7)
    fig.tight_layout()
    return _save(fig, path)


def plot_subsets(diff, comparisons_df, path, est="gride", site="residual"):
    """Plot 8: small multiples of the correct-incorrect difference in each question subset."""
    subs = [c for c in diff.comparison.unique() if c.split("=")[0] in ("category", "half", "excl")]
    subs = sorted(subs, key=lambda c: (c.split("=")[0] != "category", c))
    insufficient = comparisons_df[(comparisons_df.status != "ok") & comparisons_df.comparison.str.contains("=")]
    n = len(subs) + 1
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.6 * nrow), sharex=True, sharey=True, squeeze=False)
    ref = diff[(diff.comparison == "correct_vs_incorrect") & (diff.site == site) & (diff.estimator == est)]
    panels = ["correct_vs_incorrect"] + subs
    for ax, comp in zip(axes.flat, panels):
        d = diff[(diff.comparison == comp) & (diff.site == site) & (diff.estimator == est)]
        if comp != "correct_vs_incorrect":
            ax.plot(ref.sort_values("layer")["layer"], ref.sort_values("layer")["delta_mean"], color=INK2, lw=1,
                    ls="--", label="full sample")
        _diff_panel(ax, d, color=BLUE if comp != "correct_vs_incorrect" else INK)
        row = comparisons_df[comparisons_df.comparison == comp]
        m = int(row["m_per_group"].iloc[0]) if len(row) else 0
        ax.set_title(f"{comp.replace('_', ' ')}  (m={m}/group)", fontsize=9)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("ID(correct) - ID(incorrect)")
    for ax in axes[-1, :]:
        ax.set_xlabel("layer")
    axes.flat[1].legend(loc="best") if len(panels) > 1 else None
    note = ""
    if len(insufficient):
        note = "\nnot estimated (too few samples): " + ", ".join(insufficient.comparison)
    fig.suptitle(f"Consistency across question subsets - {EST_LABEL[est]}, {SITE_LABEL[site]}; "
                 f"dots = FDR-significant layers{note}", y=1.02)
    fig.tight_layout()
    return _save(fig, path)
