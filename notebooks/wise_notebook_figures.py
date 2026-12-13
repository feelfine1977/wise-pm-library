"""Detail figures for the notebook WISE_BPIC19_Evaluation_Story.ipynb.

These figures go beyond the paper: they show the flow types, the slices, the scales of the deviation scores,
where each constraint applies, and the distributions behind the findings. The figures of the paper itself are
drawn in wise_paper_figures.py. Needs numpy, pandas and matplotlib.
"""
import functools
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import wise_paper_figures as wp
from wise_paper_figures import GRID, INK, INK2, MUTED, NAVY, OTHER, PANEL, SEQ, SURFACE, W

LIGHT = "#7fa3d6"
FLOWS = ["DF1", "DF2", "2W", "CON"]
FLOW_NAME = {"DF1": "DF1", "DF2": "DF2", "2W": "2-way", "CON": "consignment"}


def _styled(draw):
    """Draw with the style of the paper figures and leave the notebook's own style as it was."""
    @functools.wraps(draw)
    def wrapper(*args, **kwargs):
        with plt.rc_context():
            wp.style()
            return draw(*args, **kwargs)
    return wrapper


def _bare(ax, left=False):
    for side in ("top", "right") + (() if left else ("left",)):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


@_styled
def fig_flow_types():
    """The steps the challenge description expects for each flow type."""
    steps = ["Create item", "Receipt", "Invoice receipt", "Clearing"]
    rows = [("DF1", "3-way match, invoice after receipt", [1, 1, 1, 1], "The receipt comes before the invoice receipt."),
            ("DF2", "3-way match, invoice before receipt allowed", [1, 1, 1, 1], "The invoice receipt may come first. Clearing waits for the receipt."),
            ("2-way", "no receipt expected", [1, 0, 1, 1], "The invoice is compared with the order."),
            ("Consignment", "invoiced in a separate process", [1, 1, 0, 0], "No invoice appears on the item.")]
    fig, ax = plt.subplots(figsize=(W, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(rows) * 10 + 4)
    ax.axis("off")
    x0, bw, gap = 37, 13, 2.8
    for k, s in enumerate(steps):
        ax.text(x0 + k * (bw + gap) + bw / 2, len(rows) * 10 + 1.5, s, ha="center", va="center", fontsize=8.5, weight="bold")
    for r, (name, sub, expected, note) in enumerate(rows):
        y = (len(rows) - 1 - r) * 10 + 2
        ax.text(0, y + 4.4, name, fontsize=9, weight="bold", va="center")
        ax.text(0, y + 1.9, "\n".join(textwrap.wrap(sub, 30)), fontsize=7.2, color=INK2, va="center", linespacing=1.1)
        last = None
        for k, e in enumerate(expected):
            x = x0 + k * (bw + gap)
            if e:
                ax.add_patch(FancyBboxPatch((x, y + 1.2), bw, 5, boxstyle="round,pad=0,rounding_size=0.8", fc=NAVY, ec="none"))
                ax.text(x + bw / 2, y + 3.7, "expected", ha="center", va="center", fontsize=7.4, color=SURFACE)
                if last is not None and last == x - (bw + gap):
                    ax.add_patch(FancyArrowPatch((last + bw, y + 3.7), (x, y + 3.7), arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.9))
                last = x
            else:
                ax.add_patch(FancyBboxPatch((x, y + 1.2), bw, 5, boxstyle="round,pad=0,rounding_size=0.8", fc=SURFACE, ec=OTHER, lw=0.9, ls=(0, (3, 2))))
                ax.text(x + bw / 2, y + 3.7, "not expected", ha="center", va="center", fontsize=7.4, color=INK2)
        ax.text(x0, y - 0.6, note, fontsize=7.2, color=INK2, va="center")
    return fig


@_styled
def fig_slice_sizes(cases, n=14):
    """Number of cases per slice: spend area by flow type. The n largest spend areas are shown."""
    spend = cases.spend.fillna("(missing spend area)")
    t = pd.crosstab(spend, cases.flow).reindex(columns=FLOWS, fill_value=0)
    t = t.loc[t.sum(axis=1).sort_values(ascending=False).index]
    shown = t.head(n)
    M = shown.to_numpy().astype(float)
    fig, ax = plt.subplots(figsize=(W, 0.27 * len(shown) + 1.0))
    ax.imshow(np.where(M > 0, M, np.nan), cmap=SEQ, norm=LogNorm(vmin=1, vmax=M.max()), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{int(M[i, j]):,}" if M[i, j] else "–", ha="center", va="center", fontsize=7.8,
                    color=SURFACE if M[i, j] > 8000 else INK)
        ax.text(M.shape[1] - 0.42, i, f"{int(M[i].sum()):,}", ha="left", va="center", fontsize=7.8, color=INK2)
    ax.text(M.shape[1] - 0.42, -0.85, "all flows", ha="left", va="center", fontsize=7.8, color=INK2)
    ax.set_xticks(range(len(FLOWS)), [FLOW_NAME[f] for f in FLOWS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(shown)), shown.index, fontsize=7.8)
    ax.set_xlim(-0.5, M.shape[1] + 0.35)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for e in np.arange(-0.5, M.shape[1], 1):
        ax.axvline(e, color=SURFACE, lw=2)
    for e in np.arange(-0.5, M.shape[0], 1):
        ax.axhline(e, color=SURFACE, lw=2)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.86, bottom=0.03)
    return fig


@_styled
def fig_scales(ramp, tolerance=0.01, full=1.0, K=3, days=None):
    """How a measured deviation becomes a deviation score between 0 and 1.

    ramp(z, lo, hi) is the scale function of the notebook; days=(lo, hi) adds the scale of the Timeliness constraint."""
    panels = 3 if days else 2
    fig, axes = plt.subplots(1, panels, figsize=(W, 2.3))
    ax = axes[0]
    z = np.linspace(0, 1.3, 400)
    ax.plot(z * 100, ramp(pd.Series(z), tolerance, full), color=NAVY, lw=2)
    ax.set_xlabel("Disagreement of two amounts (%)")
    ax.set_title("Balance (B)", fontsize=8.8, loc="left", weight="bold")
    ax.annotate("50% apart\nscores about 0.5", (50, float(np.asarray(ramp(pd.Series([0.5]), tolerance, full))[0])), (62, 0.18), fontsize=7.4,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax = axes[1]
    n = np.arange(0, 6)
    score = np.minimum(n / K, 1)
    ax.vlines(n, 0, score, color=NAVY, lw=2)
    ax.scatter(n, score, s=36, color=NAVY, zorder=3)
    ax.set_xlabel("Corrections on a case")
    ax.set_title("Singularity (C)", fontsize=8.8, loc="left", weight="bold")
    if days:
        ax = axes[2]
        lo, hi = days
        x = np.linspace(0, hi * 1.35, 400)
        ax.plot(x, ramp(pd.Series(x), lo, hi), color=NAVY, lw=2)
        ax.axvline(lo, color=MUTED, lw=0.8, ls=(0, (3, 2)))
        ax.axvline(hi, color=MUTED, lw=0.8, ls=(0, (3, 2)))
        ax.text(lo, 1.07, f"median\n{lo:.0f} d", ha="right", fontsize=7.2, color=INK2)
        ax.text(hi, 1.07, f"90th pct.\n{hi:.0f} d", ha="left", fontsize=7.2, color=INK2)
        ax.set_xlabel("Days to clearing")
        ax.set_title("Lag (T1)", fontsize=8.8, loc="left", weight="bold")
    for ax in axes:
        ax.set_ylim(-0.04, 1.3 if days else 1.08)
        ax.set_yticks([0, 0.5, 1])
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _bare(ax, left=True)
    axes[0].set_ylabel("Deviation score")
    fig.tight_layout()
    return fig


@_styled
def fig_applicability(A, flow):
    """For each constraint and flow type: share of cases to which it applies, and share for which it can be evaluated."""
    flow = np.asarray(flow)
    S = np.array([[A.S[flow == f, k].mean() for f in FLOWS] for k in range(len(A.names))])
    E = np.array([[A.E[flow == f, k].mean() for f in FLOWS] for k in range(len(A.names))])
    fig, axes = plt.subplots(1, 2, figsize=(W, 0.27 * len(A.names) + 1.1), sharey=True)
    for ax, M, title in ((axes[0], S, "The constraint applies"), (axes[1], E, "It applies and can be evaluated")):
        ax.imshow(M, cmap=SEQ, vmin=0, vmax=1.25, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0%}" if M[i, j] > 0 else "–", ha="center", va="center", fontsize=7.6,
                        color=SURFACE if M[i, j] > 0.75 else INK)
        ax.set_xticks(range(len(FLOWS)), [FLOW_NAME[f] for f in FLOWS], fontsize=7.8)
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=8.6, weight="bold", pad=18, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for e in np.arange(-0.5, M.shape[1], 1):
            ax.axvline(e, color=SURFACE, lw=2)
        for e in np.arange(-0.5, M.shape[0], 1):
            ax.axhline(e, color=SURFACE, lw=2)
    axes[0].set_yticks(range(len(A.names)), [f"{c}  ({l})" for c, l in zip(A.names, A.lay)], fontsize=7.8)
    fig.tight_layout()
    return fig


@_styled
def fig_states(A):
    """For each constraint: how many cases it does not apply to, lack the data needed, are evaluated without and with a deviation."""
    na = (~A.S).sum(0)
    missing = (A.S & ~A.E).sum(0)
    dev = (A.E & (A.NU > 0)).sum(0)
    ok = A.E.sum(0) - dev
    parts = [("does not apply", na, GRID), ("applies, data missing", missing, OTHER),
             ("evaluated, no deviation", ok, LIGHT), ("evaluated, deviation", dev, NAVY)]
    y = np.arange(len(A.names))[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.27 * len(A.names) + 1.0))
    left = np.zeros(len(A.names))
    for label, v, colour in parts:
        ax.barh(y, v, left=left, height=0.62, color=colour, edgecolor=SURFACE, lw=1.2, label=label)
        left = left + v
    for yi, d in zip(y, dev):
        ax.text(left.max() * 1.01, yi, f"{int(d):,}", va="center", fontsize=7.6)
    ax.text(left.max() * 1.01, len(A.names) - 0.35, "with a\ndeviation", fontsize=7.2, color=INK2, va="bottom", linespacing=1.0)
    ax.set_yticks(y, [f"{c}  ({l})" for c, l in zip(A.names, A.lay)], fontsize=7.8)
    ax.set_xlim(0, left.max() * 1.12)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel("Cases")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False, fontsize=7.4, handlelength=1.2, columnspacing=1.0)
    _bare(ax)
    fig.tight_layout()
    return fig


@_styled
def fig_layer_parts(contrib, xlabel="Mean contribution to the case deviation score, equal layer weights"):
    """One bar per layer; the bars add up to the mean case deviation score."""
    contrib = pd.Series(contrib)
    y = np.arange(len(contrib))[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.36 * len(contrib) + 0.9))
    colours = [NAVY if v == contrib.max() else OTHER for v in contrib]
    ax.barh(y, contrib.to_numpy(), height=0.58, color=colours)
    for yi, v in zip(y, contrib):
        ax.text(v + contrib.max() * 0.015, yi, f"{v:.3f}  ({v / contrib.sum():.0%})", va="center", fontsize=8)
    ax.set_yticks(y, contrib.index)
    ax.set_xlim(0, contrib.max() * 1.25)
    ax.set_xlabel(f"{xlabel}  (total {contrib.sum():.3f})")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _bare(ax)
    fig.tight_layout()
    return fig


@_styled
def fig_hist(values, xlabel, bins=30, log_x=False, mark=None, mark_label=None, ylabel="Cases"):
    """Histogram of one measure for the cases behind a finding."""
    v = pd.Series(values).dropna().to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if log_x:
        v = v[v > 0]
        bins = np.logspace(np.log10(v.min()), np.log10(v.max()), bins)
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ax.hist(v, bins=bins, color=NAVY, edgecolor=SURFACE, lw=0.8)
    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
    if mark is not None:
        ax.axvline(mark, color=wp.AMBER, lw=1.4)
        ax.text(mark, ax.get_ylim()[1] * 1.02, mark_label, color=INK, fontsize=7.8, va="bottom", ha="center")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _bare(ax, left=True)
    fig.tight_layout()
    return fig


@_styled
def fig_counts(counts, xlabel, highlight=0):
    """A few labelled counts as horizontal bars; `highlight` names the position that is emphasised."""
    counts = pd.Series(counts)
    y = np.arange(len(counts))[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.36 * len(counts) + 0.9))
    ax.barh(y, counts.to_numpy(), height=0.58, color=[NAVY if k == highlight else OTHER for k in range(len(counts))])
    for yi, v in zip(y, counts):
        ax.text(v + counts.max() * 0.015, yi, f"{int(v):,}  ({v / counts.sum():.0%})", va="center", fontsize=8)
    ax.set_yticks(y, counts.index)
    ax.set_xlim(0, counts.max() * 1.22)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _bare(ax)
    fig.tight_layout()
    return fig


@_styled
def fig_cumulative(priority, share=0.8, unit="documents"):
    """Cumulative share of the total Priority Index over the ranked list; marks how many entries hold `share` of it."""
    p = pd.Series(priority)
    p = p[p > 0].sort_values(ascending=False).to_numpy()
    cum = np.cumsum(p) / p.sum()
    k = int((cum < share).sum() + 1)
    fig, ax = plt.subplots(figsize=(W, 2.4))
    ax.plot(np.arange(1, len(p) + 1), cum * 100, color=NAVY, lw=2)
    ax.plot([k, k], [0, share * 100], color=wp.AMBER, lw=1.2)
    ax.plot([0, k], [share * 100, share * 100], color=wp.AMBER, lw=1.2)
    ax.scatter([k], [share * 100], s=36, color=NAVY, zorder=3)
    ax.text(k * 1.04, share * 100 - 9, f"the first {k:,} {unit}\nhold {share:.0%} of the priority", fontsize=7.8, va="top")
    ax.set_xlim(0, len(p))
    ax.set_ylim(0, 103)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel(f"Ranked {unit} with a positive Priority Index")
    ax.set_ylabel("Share of total priority (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _bare(ax, left=True)
    fig.tight_layout()
    return fig
