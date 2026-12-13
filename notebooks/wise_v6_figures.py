"""BPIC'19 evaluation, paper Figures 4–9.

All quantities come from the case features and assessments in the calling
notebook. The only item IDs in this module identify the three paper examples.
The public tables retain unrounded values, with rates given as fractions.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import wise_story as ws

VIEWS = ("Flow", "Value", "Timeliness", "Rework", "Compliance", "Payment performance")
LOGISTICS = "Logistics | DF1"
ALL = "All invoiced flows"
INK, TEAL, MUTED = "#152F49", "#006862", "#435967"
PALE, RULE, ZERO = "#E8F5F3", "#C4D0D6", "#F3F6F7"
SCALE = LinearSegmentedColormap.from_list("wise_teal", [PALE, TEAL])


def priority_table(F, pi):
    """Figure 5. Take the union of the top two positive priorities per invoiced view.

    Put the winners first, then the runners-up. Within each set, preserve
    Compliance rank (including its tie rule). The PI scores already use the
    comparison reference for the slice's own flow family.
    """
    invoiced = pd.unique(F.key["spend_flow"][np.asarray(F.family) == "INV"])
    ranks = {v: pi[v].loc[pi[v].index.isin(invoiced)] for v in VIEWS}
    first = {t.index[0] for t in ranks.values()}
    top_two = {s for t in ranks.values() for s in ws.leading(t, 2).index}
    rows = [s for group in (first, top_two - first) for s in ranks["Compliance"].index if s in group]
    return pd.DataFrame({v: t.PI.reindex(rows) for v, t in ranks.items()}).rename_axis("Slice")


def rate_table(F, N2, pi):
    """Figure 6. Status counts and unrounded rates for each displayed cell.

    Each constraint has its own evaluated set. A dash in the plot is a
    zero denominator. 'Elsewhere' subtracts the named slice from the total
    for the same constraint, never from a pooled denominator.
    """
    priorities = priority_table(F, pi)
    winners = set(priorities.idxmax())
    slices = [s for s in priorities.index if s in winners]
    invoiced = np.asarray(F.family) == "INV"
    masks = [(s, invoiced & (F.key["spend_flow"] == s)) for s in slices] + [(ALL, invoiced)]
    constraints = [c for c in N2.names if c != "A6"]  # consignment only
    totals = {c: ws.share(N2, c, invoiced)[:2] for c in constraints}
    records = []
    for s, mask in masks:
        for c in constraints:
            n, d, rate = ws.share(N2, c, mask)
            other_n, other_d = totals[c][0] - n, totals[c][1] - d
            records.append((s, c, n, d, rate, other_n, other_d, other_n / other_d if other_d else np.nan))
    return pd.DataFrame(records, columns=[
        "Slice", "Constraint", "Deviations", "Evaluated", "Rate",
        "Elsewhere deviations", "Elsewhere evaluated", "Elsewhere rate"
    ]).set_index(["Slice", "Constraint"])


def _grid(values):
    rows, cols = (values.index.get_level_values(i).unique() for i in (0, 1))
    return values.unstack().reindex(index=rows, columns=cols)


def rate_counts(rates):
    """Figure 6 companion table. Every cell gives deviations / evaluated items."""
    counts = [f"{n:,} / {d:,}" if d else "–" for n, d in zip(rates.Deviations, rates.Evaluated)]
    return _grid(pd.Series(counts, index=rates.index))


def _with_totals(table):
    result = table.copy()
    result["Total"] = result.sum(axis=1)
    result.loc["Total"] = result.sum(axis=0)
    return result


def _service_comparison(F, N2):
    j = N2.names.index("B1")
    evaluated = (F.key["spend_flow"] == LOGISTICS) & N2.E[:, j]
    entries = F.df.loc[F.df.act == "Record Service Entry Sheet"]
    totals = entries.groupby("case").val.sum(min_count=1).reindex(F.idx)
    comparable = evaluated & ((F.cases.itemtype == "Service") & F.v_ir.notna() & totals.notna()).to_numpy()
    revised = N2.NU[:, j].copy()
    revised[comparable] = ws.ramp(ws.rel(F.v_ir, totals), .01, 1.).to_numpy()[comparable]
    return evaluated, comparable, revised


def service_scores(F, N2):
    """B1 sensitivity test. Preserve the evaluation mask and all other scores."""
    return _service_comparison(F, N2)[2]


def service_table(F, N2):
    """Figure 8. Original B1 against revised B1 for the same evaluated items."""
    evaluated, comparable, revised = _service_comparison(F, N2)
    original = N2.NU[evaluated, N2.names.index("B1")] > 0
    alternative = revised[evaluated] > 0
    table = pd.crosstab(original, alternative).reindex(index=[True, False], columns=[True, False], fill_value=0)
    table.index = pd.Index(["Deviation", "No deviation"], name="Refined B1")
    table.columns = pd.Index(["Deviation", "No deviation"], name="Revised comparison")
    result = _with_totals(table)
    result.attrs["replaced"] = int(comparable.sum())
    return result


def cancellation_table(F):
    """Figure 9. Count each non-deleted item once, including both residual groups."""
    affected = (~F.deleted & (F.n_gr == 0) & (F.n_ir == 0) & (F.n_rev > 0) & (F.n_canc > 0)).to_numpy()
    source = pd.DataFrame({"Slice": F.key["spend_flow"][affected], "Vendor": F.key["vendor"][affected]})
    for key, keep, label in [("Slice", 6, "{} remaining slices"), ("Vendor", 8, "Other {}")]:
        order = source[key].value_counts().sort_index().sort_values(ascending=False, kind="stable").index
        tail = label.format(len(order) - keep)
        source[key] = pd.Categorical(source[key].where(source[key].isin(order[:keep]), tail),
                                     categories=[*order[:keep], tail], ordered=True)
    table = _with_totals(pd.crosstab(source.Slice, source.Vendor))
    table.attrs.update(documents=int(F.cases.po[affected].nunique()), vendors=len(pd.unique(F.key["vendor"][affected])))
    return table


# Draw in typographic points. A fixed width keeps labels legible in both notebooks.
def _canvas(height):
    fig = plt.figure(figsize=(10, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 720), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def _text(ax, x, y, label, size=11, bold=False, align="left", colour=INK):
    ax.text(x, y, label, ha=align, va="center", color=colour, fontsize=size,
            fontfamily="DejaVu Sans", weight="bold" if bold else "normal", linespacing=1.16)


def _heading(ax, y, title, note=""):
    _text(ax, 6, y, title, 13, True)
    if note:
        _text(ax, 714, y, note, 10.5, align="right", colour=MUTED)


def _rule(ax, y, left=6, right=714):
    ax.plot([left, right], [y, y], color=RULE, lw=.9, zorder=0)


def _block(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))


def _cell(ax, x, y, width, text, strength, height=23):
    # Square-root shading makes infrequent deviations visible. Labels carry the exact display value.
    strong = np.isfinite(strength) and strength >= .68
    if np.isfinite(strength):
        _block(ax, x - width / 2 + 1, y - height / 2, width - 2, height,
               SCALE(float(strength)) if strength > 0 else ZERO)
    _text(ax, x, y, text, 11, strong, "center", "white" if strong else (MUTED if not strength else INK))


def _label(ax, y, name, end=191):
    spend, _, flow = name.partition(" | ")
    _text(ax, 6, y, spend, 10.9, name == "Total")
    _text(ax, end, y, flow, 10.5, align="right", colour=MUTED)


def fig_priorities(table):
    """Figure 5. Compare slices within each view, using a separate colour scale per column."""
    bottom = 78 + 26 * len(table)
    fig, ax = _canvas(bottom + 32)
    _heading(ax, 14, "Priority Index of the leading slices under six views")
    edges = [201, 269, 337, 431, 506, 605, 715]
    for lo, hi, label in [(201, 505, "Single-layer views"), (509, 714, "Combined views")]:
        _text(ax, (lo + hi) / 2, 34, label, 10.5, align="center", colour=MUTED)
        _rule(ax, 43, lo, hi)
    _text(ax, 6, 65, "Slice", 11, True)
    for j, view in enumerate(table.columns):
        x = (edges[j] + edges[j+1]) / 2
        _text(ax, x, 63, view.replace(" ", "\n"), 10.7, True, "center")
        for i, value in enumerate(table[view]):
            _cell(ax, x, 92 + i * 26, edges[j+1] - edges[j],
                  f"{value:,.0f}" if np.isfinite(value) else "–", np.sqrt(value / table[view].max()))
    for i, label in enumerate(table.index):
        _label(ax, 92 + i * 26, label)
    _text(ax, 6, bottom + 16, "Read down each column. A slice at or below its comparison reference has a Priority Index of zero.",
          10.6, colour=MUTED)
    return fig


def _percent(rate):
    if pd.isna(rate):
        return "–"
    p = rate * 100
    if p > 0 and round(p, 1) == 0:
        return "<0.1"
    return f"{p:.1f}" if p < 10 else f"{p:.0f}"


def fig_rates(rates):
    """Figure 6. Each cell has the same percentage scale and its own denominator."""
    grid = _grid(rates.Rate)
    fig, ax = _canvas(216)
    _heading(ax, 14, "Share of evaluated items with a deviation (%)")
    positions = [217, 260, 303, 346, 389, 439, 501, 561, 604, 647, 690]
    for lo, hi, label in [(195, 410, "Flow"), (417, 461, "Value"), (465, 537, "Timeliness"), (540, 712, "Rework")]:
        _text(ax, (lo + hi) / 2, 38, label, 10.2, align="center", colour=MUTED)
        _rule(ax, 48, lo, hi)
    _text(ax, 6, 63, "Slice", 11, True)
    for x, c in zip(positions, grid.columns):
        _text(ax, x, 63, c, 11, True, "center")
    for i, (name, row) in enumerate(grid.iterrows()):
        y = 87 + 26 * i + (8 if name == ALL else 0)
        if name == ALL:
            _rule(ax, y - 17)
        _label(ax, y, name, 188)
        for x, rate in zip(positions, row):
            _cell(ax, x, y, 43, _percent(rate), np.sqrt(rate))
    _text(ax, 6, 201, "A dash marks an inapplicable constraint. The last row includes the three slices above.", 10.6, colour=MUTED)
    return fig


def fig_cancellations(table):
    """Figure 9. The six largest slices and eight largest vendors, with complete margins."""
    fig, ax = _canvas(311)
    _heading(ax, 14, "Affected items by vendor",
             f"{table.iloc[-1, -1]:,} items across {table.attrs['documents']:,} documents and {table.attrs['vendors']:,} vendors")
    _text(ax, 6, 49, "Spend area and flow", 11, True)
    xs = [220 + 50 * i for i in range(8)] + [627, 688]
    for x, name in zip(xs, table.columns):
        _text(ax, x, 48, name.replace(" ", "\n"), 10.8, True, "center")
    maximum = table.iloc[:-1, :-1].to_numpy().max()
    for i, (label, row) in enumerate(table.iterrows()):
        y = 79 + 26 * i + (5 if i >= 6 else 0) + (4 if label == "Total" else 0)
        if i >= 6:
            _rule(ax, y - 15)
        _label(ax, y, label, end=187)
        for x, (vendor, count) in zip(xs, row.items()):
            if label == "Total" or vendor == "Total":
                _text(ax, x, y, f"{count:,}", 11, True, "center")
            else:
                _cell(ax, x, y, 50 if x != 627 else 58, f"{count:,}", np.sqrt(count / maximum))
    _text(ax, 6, 297, "Each item has both cancellations and neither original posting. The margins count each item once.", 10.6, colour=MUTED)
    return fig


def compliance_table(F, N2, pi, views):
    """Figure 7. Mean layer contributions, restricted to scored invoiced cases."""
    weights = views["Compliance"]
    layers = [layer for layer in N2.layers if weights.get(layer, 0) > 0]
    parts = ws.layer_contributions(N2, weights)[layers]
    invoiced = (F.family == "INV") & parts.notna().any(axis=1).to_numpy()
    keys = F.key["spend_flow"]
    leading = pi["Compliance"].loc[pi["Compliance"].index.isin(pd.unique(keys[invoiced]))].head(2)
    result = parts[invoiced].groupby(keys[invoiced]).mean().loc[leading.index]
    result.loc["Comparison reference"] = parts[invoiced].mean()
    result["Mean"] = result.sum(axis=1)
    result.insert(0, "Scored cases", [*leading.n, invoiced.sum()])
    return result.rename_axis("Slice")


def fig_invoice_trail(F, N2, pi, views):
    """Figure 7. From Compliance to the A2 population shares and two item histories."""
    table = compliance_table(F, N2, pi, views)
    fig, ax = _canvas(469)
    _heading(ax, 15, "Layer breakdown under the Compliance view")
    _text(ax, 6, 43, "Slice", 11, True)
    xs = [266, 370, 460, 550, 661]
    maximum = table.iloc[:, 1:-1].to_numpy().max()
    for x, label in zip(xs, table.columns):
        _text(ax, x, 43, label, 11, True, "center")
    for (name, row), y in zip(table.iterrows(), (69, 95, 129)):
        _label(ax, y, name)
        _text(ax, xs[0], y, f"{row.iloc[0]:,.0f}", 11, align="center")
        for x, weight in zip(xs[1:-1], row.iloc[1:-1]):
            _cell(ax, x, y, 90, f"{weight:.3f}", np.sqrt(weight / maximum))
        _text(ax, xs[-1], y, f"{row.iloc[-1]:.3f}", 11, True, "center")
    _rule(ax, 112)
    _text(ax, 6, 153, "Layer contributions sum to the mean case deviation score before rounding.", 10.6, colour=MUTED)
    _rule(ax, 169)

    inv = F.family == "INV"
    inside = F.key["spend_flow"] == LOGISTICS
    missed, evaluated, _ = ws.share(N2, "A2", inside)
    all_missed, all_evaluated, _ = ws.share(N2, "A2", inv)
    _heading(ax, 190, "Logistics DF1 as a share of all invoiced flows", "Logistics DF1 / all")
    for y, label, count, total in [(220, "Items evaluated for A2", evaluated, all_evaluated),
                                    (248, "Missing invoice receipts", missed, all_missed)]:
        _text(ax, 6, y, label)
        # Both rows use the same zero-to-30% axis.
        length = 284 * (count / total) / .30
        _block(ax, 199, y-8, 284, 16, ZERO)
        _block(ax, 199, y-8, length, 16, TEAL)
        _text(ax, 206 + length, y, f"{count / total:.1%}", 11, True, colour=TEAL)
        _text(ax, 714, y, f"{count:,} / {total:,}", 11, align="right")
    for p in (0, 10, 20, 30):
        _text(ax, 199 + 284*p/30, 269, f"{p}%", 9.5, align="center", colour=MUTED)
    _rule(ax, 287)
    _heading(ax, 307, f"Two of the {missed:,} items without an invoice receipt", f"Observed to {ws.END:%d %b %Y}")
    for y, case in [(337, "4508046750_00010"), (408, "4507003051_00001")]:
        if not (inside[F.idx.get_loc(case)] and N2.NU[F.idx.get_loc(case), N2.names.index("A2")] > 0):
            raise ValueError(f"{case} is outside the A2 finding")
        events = F.df.loc[F.df.case == case]
        created = events.loc[events.act == "Create Purchase Order Item", "ts"].iloc[0]
        receipts = events.loc[events.act.isin(ws.GR), "ts"]
        gap = (ws.END - events.ts.max()).days
        _text(ax, 6, y, case.replace("_", "/"), 11, True)
        date = created.strftime("%d %b %Y").lstrip("0")
        if receipts.iloc[-1].date() != created.date():
            date = f"{created.day}–{receipts.iloc[-1]:%d %b %Y}"
        _text(ax, 204, y, date, 10.5, colour=MUTED)
        _text(ax, 714, y, f"{gap} days without another event", 10.5, align="right", colour=MUTED)
        _block(ax, 6, y + 13, 708, 34, PALE)
        stamp = created.strftime("%H:%M" if len(receipts) == 1 else "%d %b")
        _text(ax, 16, y + 30, f"{stamp}   Item created")
        if len(receipts) == 1:
            label = f"{receipts.iloc[0]:%H:%M}   Goods receipt"
        else:
            by_day = receipts.groupby(receipts.dt.normalize()).size()
            label = "Receipt entries    " + ", then ".join(f"{n} on {d:%d %b}" for d, n in by_day.items())
        _text(ax, 204, y + 30, label)
    return fig


def fig_service_amounts(F, N2, case="4507028866_00001"):
    """Figure 8. Selected recorded values and the paired results of the B1 sensitivity test."""
    table = service_table(F, N2)
    events = F.df.loc[F.df.case == case]
    fig, ax = _canvas(379)
    _heading(ax, 15, f"Selected postings for item {case.replace('_', '/')}", "Rescaled euros")
    _rule(ax, 32)
    activities = [("Create Purchase Order Item", "Order item created", MUTED),
                  ("Record Service Entry Sheet", "Service entries", TEAL),
                  ("Record Invoice Receipt", "Invoice receipt", INK),
                  ("Clear Invoice", "Clearing", MUTED)]
    unit = 350 / F.v_ir.loc[case]
    for i, (activity, name, colour) in enumerate(activities):
        posts = events.loc[events.act == activity]
        y = 50 + 27 * i
        _text(ax, 6, y, posts.ts.iloc[0].strftime("%d %b"), 10.5, colour=MUTED)
        _text(ax, 90, y, name)
        left = 243
        for amount in posts.val:
            w = amount * unit
            _block(ax, left, y-10, w - (1 if len(posts) > 1 else 0), 20, colour)
            if len(posts) > 1:
                _text(ax, left + w/2, y, f"{amount:,.0f}", 11, align="center", colour="white")
            left += w
        _text(ax, 714, y, f"{posts.val.sum():,.0f}", 11, True, "right", colour)
    gr = events.loc[events.act == "Record Goods Receipt"].iloc[0]
    _text(ax, 6, 158, f"The service total excludes a separate goods receipt of {gr.val:,.0f} on {gr.ts:%d %b %Y}.",
          10.6, colour=MUTED)
    _rule(ax, 177)
    _heading(ax, 197, f"B1 results for the same {table.loc['Total', 'Total']:,} Logistics DF1 items")
    _text(ax, 6, 221, f"Only the {table.attrs['replaced']:,} service items with comparable amounts use the sum of service entries.",
          10.6, colour=MUTED)
    _text(ax, 384, 247, "Revised comparison", 11, True, "center")
    _rule(ax, 257, 230, 538)
    _text(ax, 6, 272, "B1, refined norm", 11, True)
    xs = [307, 461, 665]
    for x, label in zip(xs, table.columns):
        _text(ax, x, 272, label, 11, True, "center")
    for i, (label, row) in enumerate(table.iterrows()):
        y = 300 + 29*i
        _text(ax, 6, y, label, 11, i == 2)
        for j, (x, count) in enumerate(zip(xs, row)):
            changed = i + j == 1
            if changed:
                _block(ax, x-76, y-13, 152, 26, PALE)
            _text(ax, x, y, f"{count:,}", 11, changed or i == 2 or j == 2, "center", TEAL if changed else INK)
    _rule(ax, 285)
    _rule(ax, 343)
    return fig


def fig_workflow(F, N1, N2, pi1, dev, pi, docs1):
    """Figure 4. Use the same retained histories for the two assessments."""
    top = docs1.head(20)
    mix = pd.DataFrame({"document": F.key["document"], "deleted": F.deleted,
                        "recent": F.t_cre >= pd.Timestamp("2018-09-01")}).groupby("document").mean().loc[top.index]
    flagged = ((mix.deleted > .5) | (mix.recent > .5)).sum()
    first = pi1["Overall"].index[0]
    wins = sum(r.index[0] == first for r in pi1.values())
    scope = "all four" if wins == len(pi1) == 4 else f"{wins} of {len(pi1)}"
    scored = max(np.isfinite(scores).sum() for scores in dev.values())
    fig, ax = _canvas(440)
    _heading(ax, 15, "Preparation")
    _text(ax, 132, 15, "Q3 asks which purchasing documents stand out and where deviations occur.")
    _text(ax, 6, 39, f"Each of {len(F.idx):,} order items is one case. Spend area and flow type define "
                     f"{len(pd.unique(F.key['spend_flow'])):,} slices.")
    steps = [("Phase 1", "Define the\nprocess norm"), ("Phase 2", "Score cases"),
             ("Phase 3", "Compare and\nrank slices"), ("Review", "Review the\npriorities")]
    first_row = [(f"{len(N1.names)} constraints", f"Flow, Value and\nInvoice rework\n{len(pi1)} views"),
                 (f"{pi1['Overall'].n.sum():,} cases", f"scored per view.\nA2: {N1.table.violated['A2']:,} items\nwithout an invoice receipt."),
                 (first.replace(" | ", " "), f"ranks first by\nPriority Index\nin {scope} views."),
                 (f"{flagged} of the {len(top)}", "leading documents\nconsist mostly of deleted\nor recently created items.")]
    second_row = [(f"{len(N2.names)} constraints", f"Flow, Value, Rework\nand Timeliness\n{len(pi)} views"),
                  (f"Up to {scored:,}", f"scored cases per view.\nA2: {N2.table.violated['A2']:,} items without\nan invoice receipt."),
                  (pi["Compliance"].index[0].replace(" | ", " "), "leads Compliance.\n"
                   + pi["Payment performance"].index[0].replace(" | ", " ") + " leads\nPayment performance."),
                  ("Five findings", "Each names a group of\nitems, a constraint and\na next step.")]
    for i, (step, action) in enumerate(steps):
        x = 6 + 181*i
        _block(ax, x, 57, 165, 59, INK)
        _text(ax, x+8, 70, step, 10.5, colour="#DCE7F1")
        _text(ax, x+8, 96, action, 11, True, colour="white")
        for y, entries in [(148, first_row), (348, second_row)]:
            label, details = entries[i]
            _block(ax, x, y, 165, 84, ZERO)
            _text(ax, x+8, y+15, label, 11, True)
            _text(ax, x+8, y+52, details, 10.6)
            if i < 3:
                ax.annotate("", (x+181, y+42), (x+165, y+42), arrowprops=dict(arrowstyle="-|>", color=INK))
    _heading(ax, 132, "First pass: the first process norm")
    _block(ax, 6, 251, 708, 61, PALE)
    _text(ax, 14, 265, "Refine the process norm and repeat on the same log", 12, True, colour=TEAL)
    _text(ax, 14, 291, "No constraint applies to deleted items. A1–A3 are evaluated after 90 days of observation.\n"
                       "One Value constraint replaces four, Rework covers order changes, Timeliness is added.", 10.8)
    for x, y0, y1 in [(631, 232, 251), (88, 312, 348)]:
        ax.annotate("", (x, y1), (x, y0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.5))
    _text(ax, 114, 330, "Second pass: the refined process norm", 13, True)
    return fig
