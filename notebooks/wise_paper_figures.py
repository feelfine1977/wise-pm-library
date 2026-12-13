"""Figures for the evaluation section of the WISE paper (Section 4).

The module adds three figures to the ones in wise_story.py and changes nothing there:

    fig_workflow          the two passes through the WISE workflow, with the step names of Figure 2
    fig_explanation_path  ranked list -> layer breakdown -> constraints -> one case (Section 3.5)
    fig_findings          share of evaluated cases with a deviation, slice against all other cases

`collect` derives everything the figures show from the objects the notebook already holds
(features F, evaluation A, layer deviation scores P, views, case deviation scores, priorities).
Needs numpy, pandas and matplotlib.
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NAVY, GREEN, RED, AMBER, BLUE = "#13264B", "#12845B", "#C13D56", "#B57A00", "#1C58AA"
INK, INK2, MUTED, GRID, SURFACE, PANEL = "#0b0b0b", "#4a4d55", "#8a8d94", "#e3e5ea", "#ffffff", "#f3f5f9"
OTHER = "#aab3c2"
SEQ = LinearSegmentedColormap.from_list("wise_seq", ["#f6f8fb", "#c9d7ee", "#7fa3d6", BLUE, NAVY])
W = 7.0

REQUIREMENT = {
    "A1": "A1  Receipt recorded", "A2": "A2  Invoice receipt recorded", "A3": "A3  Recorded invoice cleared",
    "A4": "A4  Invoice receipt from receipt onward", "A5": "A5  Clearing from receipt onward",
    "A6": "A6  No invoice on consignment item", "B1": "B1  Recorded amounts agree", "T1": "T1  Time to clearing",
    "C1": "C1  No invoice cancellation", "C2": "C2  No debit memo or later correction",
    "C3": "C3  No price or quantity change", "C4": "C4  No cancelled receipt",
}


def style():
    plt.rcParams.update({"font.size": 8.5, "font.family": ["DejaVu Sans"], "axes.edgecolor": MUTED,
                         "axes.linewidth": 0.6, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "figure.dpi": 110,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def _nice(s):
    return s.replace(" | ", ", ").replace("2W", "2-way").replace("CON", "consignment")


def _num(x):
    return f"{x:,.0f}"


# ------------------------------------------------------------------------------------------------ data
def rate(A, cid, mask):
    """(cases with a deviation, evaluated cases, share) for one constraint within `mask`."""
    j = A.names.index(cid)
    e = A.E[:, j] & np.asarray(mask)
    v = int((A.NU[e, j] > 0).sum())
    return v, int(e.sum()), (v / e.sum() if e.sum() else np.nan)


def collect(F, A, P, views, dev, pi, key, family, view="Compliance", lead="Logistics | DF1", n_slices=6,
            case=None, findings=()):
    """Numbers for the three figures.

    F features per case, A result of wise_story.assess, P layer deviation scores, views {name: layer weights},
    dev {view: case deviation score}, pi {view: priority table}, key slice label per case, family flow family per case.
    findings: (label, slice key, constraint id) triples for fig_findings.
    """
    key, family = np.asarray(key), np.asarray(family)
    layers = [l for l in P.columns if views[view].get(l, 0) > 0]
    import wise_story as ws
    contrib = ws.layer_contributions(A, views[view])
    scored = ~np.isnan(np.asarray(dev[view]))
    rows = list(pi[view].head(n_slices).index)
    by_slice = contrib[scored].groupby(key[scored])[layers].mean().loc[rows]
    lead_family = pd.Series(family[key == lead]).mode()[0]
    reference = contrib[scored & (family == lead_family)][layers].mean()
    inside = key == lead
    outside = ~inside & (family == lead_family)
    constraints = []
    for c in A.names:
        if A.lay[A.names.index(c)] not in layers:
            continue
        v, n, a = rate(A, c, inside)
        v2, n2, b = rate(A, c, outside)
        if n:
            constraints.append(dict(id=c, violated=v, evaluated=n, rate=a, other=b, other_evaluated=n2))
    d = dict(view=view, lead=_nice(lead), layers=layers, slices=[_nice(r) for r in rows],
             n=[int(pi[view].n[r]) for r in rows], PI=[float(pi[view].PI[r]) for r in rows],
             contributions=by_slice.to_numpy().tolist(), reference=reference.tolist(), constraints=constraints,
             scored={v: int(np.isfinite(np.asarray(dev[v])).sum()) for v in views},
             leaders={v: (_nice(pi[v].index[0]), float(pi[v].PI.iloc[0])) for v in views})
    if case is not None:
        j = list(F.idx).index(case)
        ev = F.df[F.df.case == case][["act", "ts"]]
        state = lambda k: "evaluated" if A.E[j, k] else ("no evidence" if A.S[j, k] else "outside scope")
        d["case"] = dict(id=case.replace("_", "/"), events=[(a, pd.Timestamp(t)) for a, t in ev.values],
                         states={c: (state(k), float(A.NU[j, k])) for k, c in enumerate(A.names)},
                         flow=float(P["Flow"].iloc[j]))
    rows_f = []
    for label, skey, cid in findings:
        m = key == skey
        fam = pd.Series(family[m]).mode()[0]
        v, n, a = rate(A, cid, m)
        v2, n2, b = rate(A, cid, ~m & (family == fam))
        rows_f.append(dict(label=label, slice=_nice(skey), constraint=cid, violated=v, evaluated=n, rate=a, other=b))
    d["findings"] = rows_f
    return d


# ------------------------------------------------------------------------------------------------ figures
def _panel_title(ax, step, question, sub, x=None):
    b = ax.get_position()
    x = b.x0 if x is None else x
    f = ax.figure
    f.text(x, b.y1 + 0.088, step, fontsize=7.5, color=SURFACE, weight="bold", va="center", ha="left",
           bbox=dict(boxstyle="round,pad=0.28", fc=NAVY, ec="none"))
    f.text(x + 0.03, b.y1 + 0.088, question, fontsize=9.5, weight="bold", va="center", ha="left")
    f.text(x, b.y1 + 0.058, sub, fontsize=7.6, color=INK2, va="center", ha="left")


def fig_explanation_path(d, end=pd.Timestamp("2019-01-28")):
    """Four panels that follow Section 3.5: ranked list, layer breakdown, constraints, one case."""
    style()
    fig = plt.figure(figsize=(W, 6.3))
    gs = fig.add_gridspec(2, 2, left=0.215, right=0.985, top=0.885, bottom=0.07, hspace=0.62, wspace=0.62,
                          width_ratios=[1, 1.02])
    k = len(d["slices"])
    y = np.arange(k)[::-1]

    # 1 ranked list ------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    colours = [NAVY] + [OTHER] * (k - 1)
    ax.barh(y, d["PI"], height=0.56, color=colours, zorder=3)
    for yi, v in zip(y, d["PI"]):
        ax.text(v + max(d["PI"]) * 0.02, yi, _num(v), va="center", fontsize=8, weight="bold" if yi == y[0] else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s}\n{_num(n)} scored cases" for s, n in zip(d["slices"], d["n"])], fontsize=7.6, linespacing=1.05)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(d["PI"]) * 1.2)
    ax.set_xlabel("Priority Index")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.spines["left"].set_visible(False)
    _panel_title(ax, "1", "Which slice first?", f"Ranked list of slices, {d['view']} view")

    # 2 layer breakdown ---------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    M = np.vstack([np.array(d["contributions"]), np.array(d["reference"])[None, :]])
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=np.nanmax(M), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if M[i, j] > 0.55 * np.nanmax(M) else INK)
        ax.text(M.shape[1] - 0.38, i, f"{M[i].sum():.3f}", ha="left", va="center", fontsize=8,
                weight="bold" if i == 0 else "normal")
    ax.text(M.shape[1] - 0.38, -0.78, "Mean", ha="left", va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(d["layers"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(d["slices"] + ["Comparison reference"], fontsize=7.6)
    ax.tick_params(length=0)
    ax.axhline(k - 0.5, color=SURFACE, lw=5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(-0.5, M.shape[1] + 0.25)
    for e in np.arange(-0.5, M.shape[1], 1):
        ax.axvline(e, color=SURFACE, lw=2)
    for e in np.arange(-0.5, M.shape[0], 1):
        ax.axhline(e, color=SURFACE, lw=2)
    _panel_title(ax, "2", "Which business concern?", "Layer breakdown of the mean case deviation score", x=0.565)

    # 3 constraints ------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    cs = d["constraints"]
    yy = np.arange(len(cs))[::-1]
    for yi, c in zip(yy, cs):
        big = abs(c["rate"] - c["other"]) > 0.2
        ax.plot([c["other"] * 100, c["rate"] * 100], [yi, yi], color=NAVY if big else GRID, lw=2.2 if big else 1.4, zorder=2,
                solid_capstyle="round")
        ax.scatter(c["other"] * 100, yi, s=34, facecolor=SURFACE, edgecolor=INK2, lw=1.1, zorder=3)
        ax.scatter(c["rate"] * 100, yi, s=40, color=NAVY, edgecolor=SURFACE, lw=0.8, zorder=4)
        if big:
            ax.text(c["rate"] * 100 + 4.5, yi, f"{c['rate']:.1%}  ({_num(c['violated'])} of {_num(c['evaluated'])})",
                    va="center", fontsize=7.8, weight="bold")
    ax.set_yticks(yy)
    ax.set_yticklabels([REQUIREMENT.get(c["id"], c["id"]) for c in cs], fontsize=7.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-3, 132)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Evaluated cases with a deviation (%)", x=0.40)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(cs) - 0.3)
    ax.scatter([], [], s=40, color=NAVY, label=d["lead"])
    ax.scatter([], [], s=34, facecolor=SURFACE, edgecolor=INK2, lw=1.1, label="all other cases")
    ax.legend(loc="lower right", frameon=False, fontsize=7.4, handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(1.0, 0.0))
    _panel_title(ax, "3", "Which constraint?", f"Drill-down into {d['lead']}")

    # 4 one case ---------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    c = d["case"]
    _panel_title(ax, "4", "Which events?", f"Item {c['id']}")
    t0 = c["events"][0][1]
    days = (end - c["events"][-1][1]).days
    ax.plot([0.03, 0.97], [0.90, 0.90], color=MUTED, lw=1.0)
    ax.plot([0.10, 0.97], [0.90, 0.90], color=AMBER, lw=3.2, solid_capstyle="butt", alpha=0.85)
    for x in (0.03, 0.10):
        ax.scatter(x, 0.90, s=42, color=NAVY, zorder=4, edgecolor=SURFACE, lw=0.8)
    ax.text(0.535, 0.965, f"{days} days observed, no invoice receipt", fontsize=7.6, va="center", ha="center")
    ax.text(0.0, 0.835, f"{t0:%d %b %Y}", fontsize=7.4, color=INK2, va="center")
    ax.text(0.97, 0.835, f"{end:%d %b %Y}, end of log", fontsize=7.4, color=INK2, va="center", ha="right")
    ax.text(0.0, 0.775, "\n".join(f"{t:%H:%M}  {a}" for a, t in c["events"]), fontsize=7.6, va="top", linespacing=1.25)
    rows = [("A1", "satisfied", GREEN, "o", True), ("A2", "violated", RED, "X", True)]
    for cid, (st, nu) in c["states"].items():
        if cid == "B1" and st == "no evidence":
            rows.append((cid, "not evaluated", MUTED, "o", False))
        if cid == "A3" and st == "outside scope":
            rows.append((cid, "does not apply", MUTED, "o", False))
    ax.plot([0, 1], [0.60, 0.60], color=GRID, lw=0.8)
    for i, (cid, label, col, mk, filled) in enumerate(rows):
        yy_ = 0.52 - i * 0.092
        ax.scatter(0.025, yy_, s=44, marker=mk, color=col if filled else SURFACE, edgecolor=col, lw=1.1, zorder=3)
        ax.text(0.07, yy_, {"A1": "A1 Receipt present", "A2": "A2 Invoice present", "A3": "A3 Invoice cleared", "B1": "B1 Amounts agree"}[cid], fontsize=7.6, va="center")
        ax.text(1.0, yy_, label, fontsize=7.6, va="center", ha="right", color=INK if filled else INK2,
                weight="bold" if cid == "A2" else "normal")
    ax.add_patch(FancyBboxPatch((0.0, 0.015), 1.0, 0.115, boxstyle="round,pad=0.0,rounding_size=0.02", fc=PANEL, ec="none"))
    ax.text(0.5, 0.099, "Case deviation score, Flow view", fontsize=7.3, va="center", ha="center")
    ax.text(0.5, 0.043, f"(0 + 1) / 2 = {c['flow']:.1f}", fontsize=8.6, va="center", ha="center", weight="bold")
    return fig


def fig_findings(rows):
    """Share of evaluated cases with a deviation: the slice against all other evaluated cases."""
    style()
    fig, ax = plt.subplots(figsize=(W, 0.62 * len(rows) + 0.95))
    fig.subplots_adjust(left=0.40, right=0.80, top=0.84, bottom=0.2)
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.plot([r["other"] * 100, r["rate"] * 100], [yi, yi], color=NAVY, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter(r["other"] * 100, yi, s=40, facecolor=SURFACE, edgecolor=INK2, lw=1.1, zorder=3)
        ax.scatter(r["rate"] * 100, yi, s=46, color=NAVY, edgecolor=SURFACE, lw=0.8, zorder=4)
        ax.text(r["other"] * 100, yi + 0.3, f"{r['other']:.1%}", ha="center", fontsize=7.6, color=INK2)
        ax.text(r["rate"] * 100, yi + 0.3, f"{r['rate']:.1%}", ha="center", fontsize=7.8, weight="bold")
        ax.text(1.03, yi, f"{_num(r['violated'])} of {_num(r['evaluated'])}\nevaluated cases", transform=ax.get_yaxis_transform(),
                fontsize=7.6, va="center", color=INK2, linespacing=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['label']}\n{r['slice']}" for r in rows], fontsize=8, linespacing=1.15)
    for lab in ax.get_yticklabels():
        lab.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-4, 100)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel("Evaluated cases with a deviation (%)")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.scatter([], [], s=46, color=NAVY, label="slice")
    ax.scatter([], [], s=40, facecolor=SURFACE, edgecolor=INK2, lw=1.1, label="all other evaluated cases")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=7.8, handletextpad=0.2,
              columnspacing=1.4, borderaxespad=0)
    return fig


def _box(ax, x, y, w, h, text, fc=PANEL, ec="none", size=7.6, weight="normal", colour=INK, wrap=26, align="left"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.012", fc=fc, ec=ec, lw=0.8))
    body = "\n".join(textwrap.fill(p, wrap) for p in text.split("\n"))
    ax.text(x + (0.012 if align == "left" else w / 2), y + h / 2, body, fontsize=size, weight=weight, color=colour,
            va="center", ha=align, linespacing=1.22)


def fig_workflow(d, first=None):
    """The two passes through the WISE workflow. Column names repeat the steps of Figure 2.

    first: texts for the pass with the first process norm; the defaults quote Section 3 of the notebook."""
    style()
    f = dict(norm="12 constraints\n3 layers: Flow, Value, Invoice rework\n4 views",
             score="Constraint deviation scores, case deviation scores per view and layer contributions",
             rank="Logistics, DF1 has the highest Priority Index",
             review="16 of the 20 highest-ranked documents consist mostly of deleted or recently created items")
    f.update(first or {})
    lead = d["leaders"]
    groups = {}
    for v, (s, _) in lead.items():
        groups.setdefault(s, []).append(v)
    rank2 = "\n".join(f"{s}: first under {', '.join(vs)}" for s, vs in groups.items())
    second = dict(norm="12 constraints\n4 layers: Flow, Value, Timeliness, Rework\n6 views",
                  score=f"Up to {_num(max(d['scored'].values()))} scored cases, depending on the view. Unevaluated constraints do not enter a case score.",
                  rank=rank2,
                  review="Five findings, each traced to constraints, cases and events, each with a next step")
    fig = plt.figure(figsize=(W, 5.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    cols = [("Phase 1", "Define the\nprocess norm"), ("Phase 2", "Score cases"), ("Phase 3", "Compare and\nrank slices"),
            ("Review", "Review the\npriorities")]
    x0, gap, cw = 0.115, 0.014, 0.2085
    xs = [x0 + i * (cw + gap) for i in range(4)]
    for x, (a, b) in zip(xs, cols):
        ax.add_patch(FancyBboxPatch((x, 0.832), cw, 0.105, boxstyle="round,pad=0.0,rounding_size=0.012", fc=NAVY, ec="none"))
        ax.text(x + 0.012, 0.916, a, fontsize=7.4, color="#c9d7ee", va="center")
        ax.text(x + 0.012, 0.870, b, fontsize=7.8, color=SURFACE, weight="bold", va="center", linespacing=1.05)
    ax.text(0.012, 0.975, "Preparation: Q3; one case per PO item (251,734 cases); slices by spend area and flow type", fontsize=7.3, color=INK2, va="center")
    rows = [(0.585, 0.215, "First\nprocess\nnorm", f), (0.03, 0.30, "Refined\nprocess\nnorm", second)]
    for y, h, name, t in rows:
        ax.text(0.012, y + h / 2, name, fontsize=8.6, weight="bold", va="center", linespacing=1.2)
        for x, kcol, wrap in zip(xs, ("norm", "score", "rank", "review"), (24, 24, 24, 24)):
            _box(ax, x, y, cw, h, t[kcol], wrap=wrap, size=6.9)
    # refine band
    yb, hb = 0.39, 0.135
    ax.add_patch(FancyBboxPatch((xs[0], yb), xs[3] + cw - xs[0], hb, boxstyle="round,pad=0.0,rounding_size=0.012",
                                fc=SURFACE, ec=AMBER, lw=1.1))
    ax.text(xs[0] + 0.012, yb + hb - 0.028, "Refine the process norm", fontsize=8.6, weight="bold", va="center", color=INK)
    ax.text(xs[0] + 0.012, yb + 0.042, "No constraint applies to deleted items.  A step counts as missing only after 90 days of observation.\n"
            "The Rework layer also covers order changes and cancelled receipts.  The Timeliness layer is added.", fontsize=7.5, va="center", color=INK, linespacing=1.25)
    arrow = dict(arrowstyle="-|>", mutation_scale=11, color=NAVY, lw=1.3)
    for y, h, *_ in rows:
        for i in range(3):
            ax.add_artist(FancyArrowPatch((xs[i] + cw - 0.002, y + h / 2), (xs[i + 1] + 0.002, y + h / 2), **arrow))
    ax.add_artist(FancyArrowPatch((xs[3] + cw / 2, 0.585), (xs[3] + cw / 2, yb + hb), **{**arrow, "color": AMBER}))
    ax.add_artist(FancyArrowPatch((xs[0] + cw / 2, yb), (xs[0] + cw / 2, 0.33), **{**arrow, "color": AMBER}))
    return fig


def save(fig, path_stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
