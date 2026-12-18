"""BPIC'19 evaluation, paper Figures 4–9.

All quantities come from the case features and evaluated constraints in the calling
notebook. The only item IDs in this module identify the three paper examples.
The public tables retain unrounded values, with rates given as fractions.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

import wise_story as ws

VIEWS = ("Flow", "Value", "Timeliness", "Rework", "Compliance", "Payment performance")
LOGISTICS = "Logistics | DF1"
ALL = "All items that require an invoice"
INK, ACCENT, MUTED = "#152F49", "#174EA6", "#435967"   # the accent blue of the paper figures
PALE, RULE, ZERO = "#EDF2FB", "#C4D0D6", "#F3F6F7"
TEAL = ACCENT                                          # earlier name of the accent colour, kept for callers
SCALE = LinearSegmentedColormap.from_list("wise_blue", [PALE, ACCENT])
# The cells of Figure 6 that the findings trace to events.
FRAMED = (("Logistics | DF1", "A2"), ("Logistics | DF1", "B1"),
          ("Trading & End Products | DF2", "C3"), ("Packaging | DF2", "T1"))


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
    table.index = pd.Index(["Violated", "Satisfied"], name="B1")
    table.columns = pd.Index(["Violated", "Satisfied"], name="Revised comparison")
    result = _with_totals(table)
    result.attrs["replaced"] = int(comparable.sum())
    return result


def cancellation_table(F):
    """Figure 9. Count each non-deleted item once, including both residual groups."""
    affected = (~F.deleted & (F.n_gr == 0) & (F.n_ir == 0) & (F.n_rev > 0) & (F.n_canc > 0)).to_numpy()
    source = pd.DataFrame({"Slice": F.key["spend_flow"][affected], "Vendor": F.key["vendor"][affected]})
    for key, keep, label in [("Slice", 6, "{} remaining slices"), ("Vendor", 8, "{} others")]:
        order = source[key].value_counts().sort_index().sort_values(ascending=False, kind="stable").index
        tail = label.format(len(order) - keep)
        source[key] = pd.Categorical(source[key].where(source[key].isin(order[:keep]), tail),
                                     categories=[*order[:keep], tail], ordered=True)
    table = _with_totals(pd.crosstab(source.Slice, source.Vendor))
    table.attrs.update(documents=int(F.cases.po[affected].nunique()), vendors=len(pd.unique(F.key["vendor"][affected])))
    return table


# Draw in typographic points. Compact panels use a narrower canvas for print.
def _canvas(height, width=720):
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def _text(ax, x, y, label, size=11, bold=False, align="left", colour=INK):
    ax.text(x, y, label, ha=align, va="center", color=colour, fontsize=size,
            fontfamily="DejaVu Sans", weight="bold" if bold else "normal", linespacing=1.16)


def _heading(ax, y, title, note="", badge=None, colour=INK):
    x = 6
    if badge:
        ax.add_patch(FancyBboxPatch((6, y - 11), 22, 22, boxstyle="round,pad=0,rounding_size=3", facecolor=ACCENT, edgecolor="none"))
        _text(ax, 17, y, badge, 12, True, "center", "white")
        x = 36
    _text(ax, x, y, title, 13, True, colour=colour)
    if note:
        _text(ax, 714, y, note, 10.5, align="right", colour=MUTED)


def _rule(ax, y, left=6, right=714):
    ax.plot([left, right], [y, y], color=RULE, lw=.9, zorder=0)


def _block(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))


def _cell(ax, x, y, width, text, strength, height=23, neutral=False, frame=False):
    # Square-root shading makes infrequent deviations visible. Labels carry the exact display value.
    # neutral: the comparison row keeps the zero fill whatever its value. frame: outline a traced cell.
    strong = np.isfinite(strength) and strength >= .68 and not neutral
    if np.isfinite(strength):
        _block(ax, x - width / 2 + 1, y - height / 2, width - 2, height,
               SCALE(float(strength)) if strength > 0 and not neutral else ZERO)
    if frame:
        ax.add_patch(Rectangle((x - width / 2 + 1, y - height / 2), width - 2, height, facecolor="none", edgecolor=INK, lw=1.4))
    _text(ax, x, y, text, 11, strong, "center", "white" if strong else (INK if neutral or strength else MUTED))


def _label(ax, y, name, end=191):
    spend, _, flow = name.partition(" | ")
    _text(ax, 6, y, spend, 10.9, name == "Total")
    _text(ax, end, y, flow, 10.5, align="right", colour=MUTED)


def fig_priorities(table):
    """Figure 5. Compare slices within each view, using a separate colour scale per column."""
    bottom = 78 + 26 * len(table)
    fig, ax = _canvas(bottom + 32)
    _heading(ax, 14, "Priority Index of the highest-ranked slices under six views")
    edges = [201, 269, 337, 431, 506, 605, 715]
    for lo, hi, label in [(201, 505, "Single-layer views"), (509, 714, "Combined views")]:
        _text(ax, (lo + hi) / 2, 34, label, 10.5, align="center", colour=MUTED)
        _rule(ax, 43, lo, hi)
    _text(ax, 6, 65, "Slice (spend area, flow type)", 11, True)
    for j, view in enumerate(table.columns):
        x = (edges[j] + edges[j+1]) / 2
        _text(ax, x, 63, view.replace(" ", "\n"), 10.7, True, "center")
        for i, value in enumerate(table[view]):
            _cell(ax, x, 92 + i * 26, edges[j+1] - edges[j],
                  f"{value:,.0f}" if np.isfinite(value) else "–", np.sqrt(value / table[view].max()))
    for i, label in enumerate(table.index):
        _label(ax, 92 + i * 26, label)
    _text(ax, 6, bottom + 16, "Colours are scaled within each column. Zero: at or below the comparison reference.",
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
    _heading(ax, 14, "Share of evaluated items that violate each constraint (%)")
    positions = [217, 260, 303, 346, 389, 439, 501, 561, 604, 647, 690]
    for lo, hi, label in [(195, 410, "Flow"), (417, 461, "Value"), (465, 537, "Timel."), (540, 712, "Rework")]:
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
        for x, (c, rate) in zip(positions, row.items()):
            _cell(ax, x, y, 43, _percent(rate), np.sqrt(rate), neutral=name == ALL, frame=(name, c) in FRAMED)
    _text(ax, 6, 201, "A dash: the constraint does not apply to the slice. T1 is 50% in the last row by construction.", 10.6, colour=MUTED)
    return fig


def fig_cancellations(table):
    """Figure 9. The six largest slices and eight largest vendors, with complete margins."""
    fig, ax = _canvas(289)
    _heading(ax, 14, "Items by vendor and slice",
             f"{table.iloc[-1, -1]:,} items across {table.attrs['documents']:,} documents and {table.attrs['vendors']:,} vendors")
    _text(ax, 6, 49, "Slice (spend area, flow type)", 11, True)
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
    ax.plot([597, 597], [36, 281], color=RULE, lw=.9, zorder=0)        # separates the named vendors from the remaining ones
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


def _heatmap_key(ax, x, y, low, high):
    """Linear colour key built from vector swatches, with units in the labels."""
    _text(ax, x - 6, y, low, 10.5, align="right", colour=MUTED)
    for i, level in enumerate(np.linspace(0, 1, 10)):
        _block(ax, x + i * 6, y - 5, 6, 10, SCALE(level) if level else ZERO)
    _text(ax, x + 66, y, high, 10.5, colour=MUTED)


def fig_compliance_heatmaps(compliance, rates):
    """Figure 7a–b. Layer contributions and Logistics DF1's share of each A2 population."""
    layers = ["Flow", "Value", "Rework"]
    score_limit = max(.01, np.ceil(compliance[layers].to_numpy().max() * 100) / 100)
    fig, ax = _canvas(321, width=456)
    _heading(ax, 15, "Layer contributions under the Compliance view", badge="a")
    _text(ax, 6, 47, "Slice", 11, True)
    _text(ax, 195, 47, "Scored\ncases", 10.5, True, "center")
    xs = [256, 312, 368]
    for x, label in zip(xs + [426], layers + ["Mean"]):
        _text(ax, x, 47, label, 11, True, "center")
    for y, (name, row) in zip((77, 103, 134), compliance.iterrows()):
        _label(ax, y, name, end=158)
        _text(ax, 195, y, f"{row['Scored cases']:,.0f}", 11, align="center")
        for x, layer in zip(xs, layers):
            _cell(ax, x, y, 56, f"{row[layer]:.3f}", row[layer] / score_limit)
        _text(ax, 426, y, f"{row['Mean']:.3f}", 11, True, "center")
    _rule(ax, 118, right=450)
    _text(ax, 6, 160, "Contribution to the mean score before rounding", 10.5, colour=MUTED)
    _heatmap_key(ax, 344, 160, "0.00", f"{score_limit:.2f}")

    _rule(ax, 177, right=450)
    _heading(ax, 197, "Missing invoice receipts in Logistics DF1", badge="b")
    _text(ax, 6, 224, "A2 population", 11, True)
    _text(ax, 268, 224, "Logistics DF1 / all slices", 10.5, True, "center")
    _text(ax, 410, 224, "Share", 11, True, "center")
    # Each row has its own denominator. The slice's violation rate is a different quantity.
    counts = rates.loc[(LOGISTICS, "A2"), ["Evaluated", "Deviations"]]
    totals = rates.loc[(ALL, "A2"), ["Evaluated", "Deviations"]]
    shares = counts / totals.replace(0, np.nan)
    share_limit = max(.1, np.ceil(shares.max() * 10) / 10)
    for y, label, key in [(249, "Items evaluated for A2", "Evaluated"),
                          (275, "Items that violate A2", "Deviations")]:
        _text(ax, 6, y, label)
        _text(ax, 268, y, f"{counts[key]:,.0f} / {totals[key]:,.0f}", 11, align="center")
        share = shares[key]
        _cell(ax, 410, y, 80, f"{share:.1%}" if pd.notna(share) else "–", share / share_limit)
    _text(ax, 6, 305, "Logistics DF1 share of each A2 population", 10.5, colour=MUTED)
    _heatmap_key(ax, 344, 305, "0%", f"{share_limit:.0%}")
    return fig


def fig_service_heatmap(table):
    """Figure 8b. Paired B1 outcomes, with changed status outlined and totals unshaded."""
    statuses = ["Violated", "Satisfied"]
    peak = table.loc[statuses, statuses].to_numpy().max()
    limit = max(100, np.ceil(peak / 100) * 100)
    fig, ax = _canvas(211, width=456)
    _heading(ax, 15, f"B1 results for {table.loc['Total', 'Total']:,} Logistics DF1 items", badge="b")
    _text(ax, 6, 40, f"The revised comparison sums service entries for {table.attrs['replaced']:,} items.",
          10.5, colour=MUTED)
    _text(ax, 246, 65, "Revised comparison", 11, True, "center")
    _rule(ax, 76, 142, 350)
    _text(ax, 6, 89, "Original B1", 11, True)
    for x, status in zip((194, 298, 407), statuses + ["Total"]):
        _text(ax, x, 89, status, 11, True, "center")
    for y, before in zip((113, 141, 170), statuses + ["Total"]):
        _text(ax, 6, y, before, 11, before == "Total")
        for x, after in zip((194, 298, 407), statuses + ["Total"]):
            count = table.loc[before, after]
            if "Total" in (before, after):
                _text(ax, x, y, f"{count:,}", 11, True, "center")
            else:
                _cell(ax, x, y, 104, f"{count:,}", count / limit, frame=before != after)
    _rule(ax, 156, right=450)
    ax.add_patch(Rectangle((6, 191), 14, 10, facecolor="none", edgecolor=INK, lw=1.4))
    _text(ax, 27, 196, "Changed status", 10.5, colour=MUTED)
    _text(ax, 300, 196, "Items", 10.5, align="right", colour=MUTED)
    _heatmap_key(ax, 344, 196, "0", f"{limit:,.0f}")
    return fig


def fig_invoice_trail(F, N2, pi, views):
    """Figure 7. From Compliance to the A2 population shares and two item histories."""
    table = compliance_table(F, N2, pi, views)
    fig, ax = _canvas(469)
    _heading(ax, 15, "Layer breakdown under the Compliance view", badge="a")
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
    _text(ax, 6, 153, "Layer contributions sum to the mean case deviation score. We round each value separately.", 10.6, colour=MUTED)
    _rule(ax, 169)

    inv = F.family == "INV"
    inside = F.key["spend_flow"] == LOGISTICS
    missed, evaluated, _ = ws.share(N2, "A2", inside)
    all_missed, all_evaluated, _ = ws.share(N2, "A2", inv)
    _heading(ax, 190, "Constraint A2: the share of Logistics DF1", "Logistics DF1 / all", badge="b")
    for y, label, count, total, colour in [(220, "Items evaluated for A2", evaluated, all_evaluated, MUTED),
                                            (248, "Items that violate A2", missed, all_missed, ACCENT)]:
        _text(ax, 6, y, label)
        # Both rows use the same zero-to-30% axis. The first bar is grey, the second in the accent colour.
        length = 284 * (count / total) / .30
        _block(ax, 199, y-8, 284, 16, ZERO)
        _block(ax, 199, y-8, length, 16, colour)
        _text(ax, 206 + length, y, f"{count / total:.1%}", 11, True, colour=INK if colour == MUTED else ACCENT)
        _text(ax, 714, y, f"{count:,} / {total:,}", 11, align="right")
    for p in (0, 10, 20, 30):
        _text(ax, 199 + 284*p/30, 269, f"{p}%", 9.5, align="center", colour=MUTED)
    _rule(ax, 287)
    _heading(ax, 307, f"Two of the {missed:,} items that violate A2", f"To {ws.END:%H:%M} on {ws.END:%d %b %Y}", badge="c")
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
        _text(ax, 714, y, f"{gap} full days without another event", 10.5, align="right", colour=MUTED)
        _block(ax, 6, y + 13, 708, 34, PALE)
        stamp = created.strftime("%H:%M" if len(receipts) == 1 else "%d %b")
        _text(ax, 16, y + 30, f"{stamp}   Item created")
        if len(receipts) == 1:
            label = f"{receipts.iloc[0]:%H:%M}   Receipt"
        else:
            by_day = receipts.groupby(receipts.dt.normalize()).size()
            label = ", then ".join(f"{n} on {d:%d %b}" for d, n in by_day.items()).replace(" on ", " receipts on ", 1)
        _text(ax, 204, y + 30, label)
    return fig


def fig_service_amounts(F, N2, case="4507028866_00001"):
    """Figure 8. Selected recorded values and the paired results of the B1 sensitivity test."""
    table = service_table(F, N2)
    events = F.df.loc[F.df.case == case]
    fig, ax = _canvas(352)
    _heading(ax, 15, f"Selected values for item {case.replace('_', '/')}", "Anonymised values", badge="a")
    _rule(ax, 32)
    n_entries = int((events.act == "Record Service Entry Sheet").sum())
    words = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}
    activities = [("Create Purchase Order Item", "PO item created", MUTED),
                  ("Record Service Entry Sheet", f"{words.get(n_entries, n_entries)} service entries", ACCENT),
                  ("Record Invoice Receipt", "Invoice receipt", INK)]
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
    _rule(ax, 150)
    o = -27                                                             # panel (b) moves up by the row that panel (a) lost
    _heading(ax, 197 + o, f"B1 results for the {table.loc['Total', 'Total']:,} evaluated Logistics DF1 items", badge="b")
    _text(ax, 6, 221 + o, f"Only the {table.attrs['replaced']:,} service items with comparable data use the sum of service entries.",
          10.6, colour=MUTED)
    _text(ax, 384, 247 + o, "Revised comparison", 11, True, "center")
    _rule(ax, 257 + o, 230, 538)
    _text(ax, 6, 272 + o, "B1", 11, True)
    xs = [307, 461, 665]
    for x, label in zip(xs, table.columns):
        _text(ax, x, 272 + o, label, 11, True, "center")
    for i, (label, row) in enumerate(table.iterrows()):
        y = 300 + o + 29*i
        _text(ax, 6, y, label, 11, i == 2)
        for j, (x, count) in enumerate(zip(xs, row)):
            changed = i + j == 1
            if changed:
                _block(ax, x-76, y-13, 152, 26, PALE)
            _text(ax, x, y, f"{count:,}", 11, changed or i == 2 or j == 2, "center", ACCENT if changed else INK)
    _rule(ax, 285 + o)
    _rule(ax, 343 + o)
    return fig


def fig_workflow(F, N1, N2, pi1, dev, pi, docs1):
    """Figure 4. Use the same retained histories for the two passes."""
    top = docs1.head(20)
    mix = pd.DataFrame({"document": F.key["document"], "deleted": F.deleted,
                        "recent": F.t_cre >= pd.Timestamp("2018-09-01")}).groupby("document").mean().loc[top.index]
    flagged = ((mix.deleted > .5) | (mix.recent > .5)).sum()
    first = pi1["Overall"].index[0]
    wins = sum(r.index[0] == first for r in pi1.values())
    scope = "all four" if wins == len(pi1) == 4 else f"{wins} of {len(pi1)}"
    scored = max(np.isfinite(scores).sum() for scores in dev.values())
    fig, ax = _canvas(440)
    _heading(ax, 15, "Preparation", colour=ACCENT)
    _text(ax, 132, 15, "Q3 asks which purchasing documents stand out and where deviations occur.")
    _text(ax, 6, 39, f"Each of {len(F.idx):,} PO items is one case. Spend area and flow type define "
                     f"{len(pd.unique(F.key['spend_flow'])):,} slices.")
    steps = [("Phase 1", "Define the\nprocess norm"), ("Phase 2", "Score cases"),
             ("Phase 3", "Compare and\nrank slices"), ("Review", "Review the\npriorities")]
    invoiced = np.asarray(F.family) == "INV"
    firsts = {pi[v].loc[pi[v].index.isin(pd.unique(F.key["spend_flow"][invoiced]))].index[0] for v in pi}
    count = {1: "One slice has", 2: "Two slices have", 3: "Three slices have", 4: "Four slices have"}.get(len(firsts), f"{len(firsts)} slices have")
    first_row = [(f"{len(N1.names)} constraints", f"Flow, Value and\nInvoice rework\n{len(pi1)} views"),
                 (f"{pi1['Overall'].n.sum():,} cases", f"scored per view.\nA2: {N1.table.violated['A2']:,} items\nviolate it."),
                 (first.replace(" | ", " "), f"has the highest\nPriority Index\nunder {scope} views."),
                 (f"{flagged} of the {len(top)}", "documents at the top\nconsist mainly of deleted\nor recent items.")]
    second_row = [(f"{len(N2.names)} constraints", f"Flow, Value, Timeliness\nand Rework\n{len(pi)} views"),
                  (f"Up to {scored:,}", f"cases scored per view.\nA2: {N2.table.violated['A2']:,} items\nviolate it."),
                  (count.rsplit(" ", 1)[0], count.rsplit(" ", 1)[1] + " the highest\nPriority Index,\ndepending on the view."),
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
    _heading(ax, 132, "First pass: the first process norm", colour=ACCENT)
    ax.add_patch(Rectangle((6, 251), 708, 61, facecolor="#F3F6FC", edgecolor=ACCENT, lw=.8))
    _text(ax, 14, 265, "Refine the process norm and repeat on the same log", 12, True, colour=ACCENT)
    _text(ax, 14, 291, "No constraint applies to deleted items. A1 to A3 are evaluated after 90 days of observation.\n"
                       "Merge four Value constraints. Rework gains two. Add Timeliness. Six views replace four.", 10.8)
    for x, y0, y1 in [(631, 232, 251), (88, 312, 348)]:
        ax.annotate("", (x, y1), (x, y0), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.5))
    _text(ax, 114, 330, "Second pass: the refined process norm", 13, True, colour=ACCENT)
    return fig
