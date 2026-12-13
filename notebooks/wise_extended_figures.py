"""Figures for the notebook WISE_BPIC19_Extended_Story.ipynb.

The extended notebook tells the BPIC 2019 evaluation of the paper for readers who know neither process mining nor
WISE. This module draws its additional figures: the purchase-to-pay process, the event log as it is, WISE by hand,
both passes through the phases, the five findings and the next steps. It adds to wise_story.py,
wise_paper_figures.py and wise_notebook_figures.py and changes nothing there. Every WISE number shown in a figure
is computed with wise_story.py in the notebook and handed to the functions below.

Conventions of all figures: one hue from light to dark for amounts (blue) and for shares with a deviation (red);
blue and red with a neutral middle for values below and above a reference; one highlighted element among grey
ones where one slice, vendor or document is the subject. Colour never carries a meaning alone: every mark that
is told apart by colour also has a label, a position or a marker shape of its own.
Needs numpy, pandas and matplotlib.
"""
import functools
import textwrap

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

NAVY, GREEN, RED, AMBER, BLUE = "#13264B", "#12845B", "#C13D56", "#B57A00", "#1C58AA"
INK, INK2, MUTED, GRID, SURFACE, PANEL = "#0b0b0b", "#4a4d55", "#8a8d94", "#e3e5ea", "#ffffff", "#f3f5f9"
HALO = [patheffects.withStroke(linewidth=2.6, foreground=SURFACE)]      # keeps a label readable where it lies on a line or a mark
OTHER, LIGHT = "#aab3c2", "#7fa3d6"
SEQ_BLUE = LinearSegmentedColormap.from_list("x_blue", ["#f5f7fb", "#c9d7ee", "#7fa3d6", BLUE, NAVY])
SEQ_RED = LinearSegmentedColormap.from_list("x_red", ["#fbf5f6", "#f1ccd3", "#de8d9b", RED, "#7a1d31"])
DIVERGING = LinearSegmentedColormap.from_list("x_div", [BLUE, "#a9c0e2", "#ededed", "#e6a9b4", RED])

_HAVE = {f.name for f in font_manager.fontManager.ttflist}
SANS = next((f for f in ("Calibri", "Carlito") if f in _HAVE), "DejaVu Sans")
SERIF = next((f for f in ("Cambria", "Caladea") if f in _HAVE), "DejaVu Serif")
W = 9.4

FLOWS = ["DF1", "DF2", "2W", "CON"]
FLOW_NAME = {"DF1": "DF1", "DF2": "DF2", "2W": "2-way", "CON": "consignment"}
FLOW_HEAD = {"DF1": "DF1", "DF2": "DF2", "2W": "2-way", "CON": "Consignment"}
FLOW_LONG = {"DF1": "DF1: 3-way match,\ninvoice after receipt", "DF2": "DF2: 3-way match,\ninvoice before receipt allowed",
             "2W": "2-way match", "CON": "Consignment"}

# activities of the log, grouped by what they do to an item; each family has a colour and a marker of its own
FAMILY = {
    "Order": ["Create Purchase Requisition Item", "Create Purchase Order Item", "Receive Order Confirmation",
              "Release Purchase Order", "Release Purchase Requisition", "Change Approval for Purchase Order",
              "Update Order Confirmation"],
    "Receipt": ["Record Goods Receipt", "Record Service Entry Sheet"],
    "Invoice": ["Vendor creates invoice", "Record Invoice Receipt", "Record Subsequent Invoice"],
    "Clearing": ["Clear Invoice", "Remove Payment Block", "Set Payment Block"],
    "Change or cancellation": ["Change Quantity", "Change Price", "Delete Purchase Order Item", "Cancel Invoice Receipt",
                               "Vendor creates debit memo", "Cancel Goods Receipt", "Cancel Subsequent Invoice",
                               "Change Delivery Indicator", "Reactivate Purchase Order Item", "Block Purchase Order Item",
                               "Change Storage Location", "Change Currency", "Change Final Invoice Indicator",
                               "Change payment term", "Change Rejection Indicator"],
}
FAMILY_STYLE = {"Order": (NAVY, "s"), "Receipt": (GREEN, "o"), "Invoice": (BLUE, "D"), "Clearing": (AMBER, "^"),
                "Change or cancellation": (RED, "X"), "Other": (OTHER, "P")}
FAMILY_OF = {a: f for f, acts in FAMILY.items() for a in acts}

CONSTRAINT = {
    "A1": "A1  Receipt recorded", "A2": "A2  Invoice receipt recorded", "A3": "A3  Recorded invoice cleared",
    "A4": "A4  Invoice receipt from receipt onward", "A5": "A5  Clearing from receipt onward",
    "A6": "A6  No invoice on consignment item", "B1": "B1  Recorded amounts agree", "B2": "B2  Invoice equals value at creation",
    "B3": "B3  Invoice within value at creation", "B4": "B4  Cleared equals invoice value", "T1": "T1  Time to clearing",
    "C1": "C1  No invoice cancellation", "C2": "C2  No debit memo or later correction",
    "C3": "C3  No price or quantity change", "C4": "C4  No cancelled receipt",
}


def _cname(c, names=()):
    """Name of a constraint in a figure. B1 of the first norm, recognised by B2 beside it, compares the receipt with the invoice only."""
    return "B1  Receipt equals invoice value" if c == "B1" and "B2" in list(names) else CONSTRAINT[c]


def family_of(activity):
    """Family of an activity of the log; SRM activities and everything unlisted are 'Other'."""
    return FAMILY_OF.get(activity, "Other")


def nice(s):
    return str(s).replace(" | ", ", ").replace("2W", "2-way").replace("CON", "consignment")


def style():
    plt.rcParams.update({
        "font.family": SANS, "font.size": 9.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "axes.labelsize": 9.5, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "figure.dpi": 100, "legend.frameon": False, "legend.fontsize": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "hatch.linewidth": 0.6,
    })


def compact_figures(colours=256):
    """Makes Jupyter store every figure as a PNG with a palette of at most `colours` colours.

    The figures of this notebook consist of flat colours, so they look the same, and the notebook stays small enough to be shown on GitHub.
    The palette of a figure holds the named colours of this module that occur in it, and then the colours that fill the most pixels, with
    coloured marks counted more than the grey shades at the edges of text. Every other pixel takes the nearest palette colour.
    Outside Jupyter the call does nothing."""
    import io
    try:
        from IPython import get_ipython
        from PIL import Image
    except ImportError:
        return
    shell = get_ipython()
    if shell is None:
        return
    named = [int(c[1:], 16) for c in (NAVY, GREEN, RED, AMBER, BLUE, INK, INK2, MUTED, GRID, SURFACE, PANEL, OTHER, LIGHT)]

    def png(fig):
        raw = io.BytesIO()
        fig.savefig(raw, format="png", dpi=fig.dpi, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor=fig.get_edgecolor())
        image = Image.open(raw).convert("RGB")
        pixels = np.asarray(image)
        rgb = pixels.reshape(-1, 3).astype(np.uint32)
        values, where, counts = np.unique((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2], return_inverse=True, return_counts=True)
        split = lambda v: np.column_stack([(v >> 16) & 255, (v >> 8) & 255, v & 255]).astype(np.int32)
        shades = split(values)
        chroma = (shades.max(axis=1) - shades.min(axis=1)).astype(float)
        weight = counts * (1 + chroma / 32) + np.where(np.isin(values, named), 1e12, 0)
        scales = [np.round(a.get_cmap()(np.linspace(0, 1, 48))[:, :3] * 255).astype(np.int32)       # 48 shades of every colour scale that has a colour bar
                  for ax in fig.axes for a in list(ax.images) + list(ax.collections) if getattr(a, "colorbar", None) is not None]
        fixed = np.unique(np.vstack(scales), axis=0) if scales else np.zeros((0, 3), dtype=np.int32)
        keep = np.vstack([fixed, split(values[np.argsort(-weight)[:colours - len(fixed)]])])
        nearest = np.empty(len(values), dtype=np.uint8)         # every colour of the figure takes the nearest palette colour; a palette colour keeps itself
        for i in range(0, len(values), 2048):
            nearest[i:i + 2048] = ((shades[i:i + 2048, None, :] - keep[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        table = np.zeros((256, 3), dtype=np.uint8)
        table[:len(keep)] = keep
        table[len(keep):] = table[0]
        small = Image.fromarray(nearest[np.ravel(where)].reshape(pixels.shape[:2]))
        small.putpalette(table.flatten().tolist())
        out = io.BytesIO()
        small.save(out, format="PNG", compress_level=9)
        return out.getvalue()

    from matplotlib.figure import Figure
    shell.display_formatter.formatters["image/png"].for_type(Figure, png)


def _styled(draw):
    """Draw with the style of this module and leave the style of the notebook as it was."""
    @functools.wraps(draw)
    def wrapper(*args, **kwargs):
        with plt.rc_context():
            style()
            return draw(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------------------------- building blocks
def _title(ax, title, sub=None, pad=8):
    """Question the figure answers, flush left above `ax`; `sub` says what is plotted and in which unit."""
    fig = ax.figure
    at = lambda pts: blended_transform_factory(fig.transFigure, ax.transAxes) + ScaledTranslation(0, pts / 72, fig.dpi_scale_trans)
    if sub:
        n = sub.count("\n") + 1
        fig.text(0.0, 1, sub, transform=at(pad), ha="left", va="bottom", fontsize=9.5, color=INK2, linespacing=1.25)
        pad += 13.5 * n + 2
    fig.text(0.0, 1, title, transform=at(pad), ha="left", va="bottom", fontsize=13.5, fontweight="bold", fontfamily=SERIF, color=INK)


def _bare(ax, keep=("bottom",)):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)
    ax.tick_params(axis="y", length=0 if "left" not in keep else 3)
    ax.tick_params(axis="x", length=0 if "bottom" not in keep else 3)


def _grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def _num(x, digits=0):
    return f"{x:,.{digits}f}"


def _ink_on(colour):
    r, g, b = to_rgb(colour)
    return SURFACE if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


def _heat(ax, M, rows, cols, cmap=None, vmin=0.0, vmax=None, fmt="{:,.0f}", log=False, label=None, na="", size=8.5,
          top=True, cells=True, cbar=True, ticks=None, shrink=0.7, row_size=9, col_size=9, aspect="auto", pad=0.015, floor=0.0):
    """Heat map with its numbers in the cells, white gaps between cells and a labelled colour bar. NaN cells stay empty."""
    cmap = cmap or SEQ_BLUE
    if floor:                                                # start the scale at a visible tint, so that the smallest value differs from an empty cell
        cmap = LinearSegmentedColormap.from_list("x_floor", cmap(np.linspace(floor, 1, 64)))
    M = np.asarray(M, dtype=float)
    finite = M[np.isfinite(M)]
    vmax = vmax if vmax is not None else (finite.max() if finite.size else 1.0)
    norm = LogNorm(vmin=max(vmin, 1), vmax=max(vmax, 2)) if log else Normalize(vmin=vmin, vmax=vmax)
    shown = np.where(M > 0, M, np.nan) if log else M
    im = ax.imshow(shown, cmap=cmap, norm=norm, aspect=aspect, interpolation="nearest")
    if cells:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if not np.isfinite(v):
                    if na:
                        ax.text(j, i, na, ha="center", va="center", fontsize=size, color=MUTED)
                    continue
                colour = cmap(norm(v)) if (not log or v > 0) else SURFACE
                ax.text(j, i, fmt(v) if callable(fmt) else fmt.format(v), ha="center", va="center", fontsize=size, color=_ink_on(colour))
    ax.set_xticks(range(len(cols)), cols, fontsize=col_size)
    ax.set_yticks(range(len(rows)), rows, fontsize=row_size)
    if top:
        ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for e in np.arange(0.5, M.shape[1] - 1, 1):
        ax.axvline(e, color=SURFACE, lw=2)
    for e in np.arange(0.5, M.shape[0] - 1, 1):
        ax.axhline(e, color=SURFACE, lw=2)
    ax.set_xlim(-0.5, M.shape[1] - 0.5)
    ax.set_ylim(M.shape[0] - 0.5, -0.5)
    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, shrink=shrink, pad=pad, aspect=22)
        cb.set_label(label or "", fontsize=9, color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8.5, length=2, color=MUTED)
        if ticks is not None:
            cb.set_ticks(ticks)
        return cb
    return im


def _layer_names(ax, lay, ys, x=0.012):
    """Writes the name of each layer at the left edge of the figure, beside the rows of its constraints. ys: vertical position of each row."""
    lay = np.asarray(lay)
    tr = blended_transform_factory(ax.figure.transFigure, ax.transData)
    starts = [0] + list(np.flatnonzero(lay[1:] != lay[:-1]) + 1) + [len(lay)]
    for a, b in zip(starts[:-1], starts[1:]):
        ax.text(x, (ys[a] + ys[b - 1]) / 2, str(lay[a]).replace(" ", "\n"), transform=tr, fontsize=8.8, fontweight="bold", va="center", ha="left", linespacing=1.1)


def _legend_marks(ax, entries, **kw):
    """entries: [(label, colour, marker)] drawn as markers; text stays in ink."""
    handles = [plt.Line2D([], [], ls="", marker=m, ms=7, mfc=c, mec=SURFACE if c != SURFACE else INK2, mew=0.8, label=l) for l, c, m in entries]
    opts = dict(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(entries), handletextpad=0.3, columnspacing=1.4, borderaxespad=0.2)
    opts.update(kw)
    return ax.legend(handles=handles, **opts)


def _legend_patches(ax, entries, **kw):
    """entries: [(label, colour)], [(label, colour, hatch)] or [(label, colour, hatch, colour of the hatch lines)] drawn as swatches."""
    handles = [Rectangle((0, 0), 1, 1, fc=e[1], ec=(e[3] if len(e) > 3 else MUTED) if len(e) > 2 else "none", lw=0.5 if len(e) == 3 else 0, hatch=e[2] if len(e) > 2 else None, label=e[0])
               for e in entries]
    opts = dict(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(entries), handlelength=1.1, handletextpad=0.4, columnspacing=1.4, borderaxespad=0.2)
    opts.update(kw)
    return ax.legend(handles=handles, **opts)


def _box(ax, x, y, w, h, text="", fc=PANEL, ec="none", size=8.8, weight="normal", colour=INK, wrap=None, align="center",
         lw=0.9, ls="-", r=0.9, va="center", pad=1.2, spacing=1.2):
    """Rounded box in data coordinates with centred or left-aligned text."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        body = "\n".join(textwrap.fill(p, wrap) for p in text.split("\n")) if wrap else text
        tx = x + w / 2 if align == "center" else x + pad
        ty = y + h / 2 if va == "center" else y + h - pad
        ax.text(tx, ty, body, fontsize=size, fontweight=weight, color=colour, ha=align, va=va, linespacing=spacing)


def _arrow(ax, p, q, colour=MUTED, lw=1.1, style="-|>", scale=10, rad=0.0, ls="-", z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=scale, color=colour, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def _canvas(w, h, xmax=100.0, ymax=None):
    """Empty drawing area in which 1 unit is the same length in both directions."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ymax = ymax if ymax is not None else xmax * h / w
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def _ribbon(ax, x0, x1, a0, a1, b0, b1, colour, alpha=0.55, z=1):
    """Band from the interval [a0, a1] at x0 to the interval [b0, b1] at x1, drawn with smooth edges."""
    xm = (x0 + x1) / 2
    verts = [(x0, a0), (xm, a0), (xm, b0), (x1, b0), (x1, b1), (xm, b1), (xm, a1), (x0, a1), (x0, a0)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=colour, ec="none", alpha=alpha, zorder=z))


def _alluvial(ax, stages, flows, colours, labels=None, gap=0.03, width=0.035, fmt=_num, size=8.5, min_label=0.0, value_line=True, boxed=False):
    """Alluvial diagram. stages: list of ordered {node: value}; flows: list (one per pair of neighbouring stages) of
    {(source, target): value}; colours: {node: colour}. Node heights are shares of the total of the first stage."""
    total = float(sum(stages[0].values()))
    pos = []
    for k, st in enumerate(stages):
        room = 1.0 - gap * (len(st) - 1)
        y, p = 1.0, {}
        for name, v in st.items():
            h = v / total * room
            p[name] = (y - h, y)
            y -= h + gap
        pos.append(p)
    for k, st in enumerate(stages):
        for name, v in st.items():
            lo, hi = pos[k][name]
            ax.add_patch(Rectangle((k - width / 2, lo), width, hi - lo, fc=colours.get(name, OTHER), ec="none", zorder=3))
            if (hi - lo) >= min_label:
                text = (labels or {}).get(name, name)
                text = f"{text}\n{fmt(v)}" if value_line else f"{text}  {fmt(v)}"
                side = -1 if k == 0 else 1
                ax.text(k + side * (width / 2 + 0.012), (lo + hi) / 2, text, ha="right" if k == 0 else "left", va="center", fontsize=size, linespacing=1.1, zorder=6,
                        bbox=dict(fc=SURFACE, ec="none", alpha=0.8, pad=1.2) if (boxed and 0 < k < len(stages) - 1) else None)
    for k, fl in enumerate(flows):
        room0 = 1.0 - gap * (len(stages[k]) - 1)
        room1 = 1.0 - gap * (len(stages[k + 1]) - 1)
        out = {n: pos[k][n][1] for n in stages[k]}
        inn = {n: pos[k + 1][n][1] for n in stages[k + 1]}
        for src in stages[k]:
            for dst in stages[k + 1]:
                v = fl.get((src, dst), 0)
                if v <= 0:
                    continue
                h0, h1 = v / total * room0, v / total * room1
                _ribbon(ax, k + width / 2, k + 1 - width / 2, out[src] - h0, out[src], inn[dst] - h1, inn[dst], colours.get(src, OTHER))
                out[src] -= h0
                inn[dst] -= h1
    ax.set_xlim(-0.5, len(stages) - 0.5)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")


def _box_stats(values, label=""):
    """Five numbers of a box plot: quartiles, median, and the 5th and 95th percentile as whisker ends."""
    v = np.asarray(pd.Series(values).dropna(), dtype=float)
    q = np.percentile(v, [5, 25, 50, 75, 95]) if len(v) else [np.nan] * 5
    return {"label": label, "whislo": q[0], "q1": q[1], "med": q[2], "q3": q[3], "whishi": q[4], "fliers": [], "n": len(v)}


def _boxes(ax, stats, colour=NAVY, horizontal=True, width=0.55, highlight=None, value=None):
    """Box plots from _box_stats. Box: middle half of the values; line: median; whiskers: 5th to 95th percentile."""
    b = ax.bxp(stats, vert=not horizontal, widths=width, showfliers=False, patch_artist=True, manage_ticks=False,
               positions=np.arange(len(stats)),
               boxprops=dict(facecolor=OTHER, edgecolor="none"), medianprops=dict(color=SURFACE, lw=2.2),
               whiskerprops=dict(color=MUTED, lw=1.1), capprops=dict(color=MUTED, lw=1.1))
    for k, patch in enumerate(b["boxes"]):
        patch.set_facecolor(colour if (highlight is None or k in highlight) else OTHER)
    for k, st in enumerate(stats):                           # a median on the edge of its box would be invisible: draw it as a tick that overhangs the box
        if np.isfinite(st["med"]) and st["q3"] > st["q1"] and (st["med"] <= st["q1"] or st["med"] >= st["q3"]):
            span = [k - width * 0.72, k + width * 0.72]
            ax.plot([st["med"]] * 2, span, color=INK, lw=1.8, zorder=5) if horizontal else ax.plot(span, [st["med"]] * 2, color=INK, lw=1.8, zorder=5)
    if value:
        for k, s in enumerate(stats):
            if np.isfinite(s["med"]):
                (ax.text(s["whishi"], k, "  " + value(s), va="center", ha="left", fontsize=8.5) if horizontal
                 else ax.text(k, s["whishi"], value(s), va="bottom", ha="center", fontsize=8.5))
    return b


def _refline(ax, v, text, horizontal=False, y=1.0, ha="center", va="bottom", dx=0):
    """Dashed reference line with its name and number."""
    if horizontal:
        ax.axhline(v, color=INK2, lw=1.3, ls=(0, (6, 4)), zorder=2)
        ax.text(y, v, text, transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK2, ha=ha, va=va)
    else:
        ax.axvline(v, color=INK2, lw=1.3, ls=(0, (6, 4)), zorder=2)
        ax.text(v + dx, y, text, transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK2, ha=ha, va=va, linespacing=1.15)


def _dumbbell(ax, rows, label_a="slice", label_b="all other evaluated cases", unit="%", count=True, xmax=None, digits=1):
    """rows: dicts with label, rate (filled dot), other (hollow dot), and optionally violated and evaluated."""
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        a, b = r["rate"], r["other"]
        strong = abs(a - b) >= 10
        ax.plot([b, a], [yi, yi], color=NAVY if strong else OTHER, lw=2.2 if strong else 1.4, solid_capstyle="round", zorder=2)
        ax.scatter(b, yi, s=46, facecolor=SURFACE, edgecolor=INK2, lw=1.2, zorder=3)
        ax.scatter(a, yi, s=52, color=NAVY, edgecolor=SURFACE, lw=1.0, zorder=4)
        if strong or r.get("always"):
            right, left = (a, b) if a >= b else (b, a)
            ax.text(right + 1.8, yi, f"{right:.{digits}f}{unit}", va="center", ha="left", fontsize=8.8, fontweight="bold" if right == a else "normal")
            ax.text(left - 1.8, yi, f"{left:.{digits}f}{unit}", va="center", ha="right", fontsize=8.8, fontweight="bold" if left == a else "normal", color=INK if left == a else INK2)
        if count and "violated" in r:
            ax.text(1.01, yi, f"{_num(r['violated'])} of {_num(r['evaluated'])}", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center", color=INK2)
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(-7, xmax or 100)
    _grid(ax, "x")
    _bare(ax)
    return y


# ---------------------------------------------------------------------------------------------- the route and the process
ROUTE = [
    ("Event log", "Every posting on a purchase order item is one event with an activity name, a time and a value."),
    ("Cases", "All events of one purchase order item form one case. Items belong to purchasing documents."),
    ("Process norm", "What the company expects of an item, written as constraints and grouped into layers."),
    ("Scored cases", "Each item receives a case deviation score between 0 and 1 under every view for which at least one of its constraints is evaluated."),
    ("Slices and views", "Items are grouped into slices by spend area and flow type. Each view ranks the slices by Priority Index."),
    ("Findings", "Each leading slice is followed to one constraint, to vendors, documents and single items."),
    ("Next steps", "For each finding: who can take the next step, and what is measured afterwards."),
]


@_styled
def fig_route(counts=None, parts=None, title="Which stations lie between 1.6 million events and five next steps?", held="What we will hold"):
    """The route of the notebook as seven stations. counts: {station: text}; a station without a count is drawn hollow."""
    counts = counts or {}
    parts = parts or ["Part 2", "Parts 2 and 5", "Parts 6 and 7", "Parts 6 to 8", "Parts 5, 6 and 8", "Part 9", "Part 10"]
    fig, ax = _canvas(W, 4.45)
    ymax = ax.get_ylim()[1]
    step = (ymax - 5) / len(ROUTE)
    x_line = 3.0
    ys = [ymax - 6.5 - k * step for k in range(len(ROUTE))]
    ax.plot([x_line, x_line], [ys[-1], ys[0]], color=OTHER, lw=2.2, zorder=1)
    ax.text(7, ymax - 1.2, "Station", fontsize=8.5, color=INK2, va="center")
    ax.text(27, ymax - 1.2, "What happens there", fontsize=8.5, color=INK2, va="center")
    ax.text(88, ymax - 1.2, held, fontsize=8.5, color=INK2, va="center", ha="right")
    ax.text(100, ymax - 1.2, "Where", fontsize=8.5, color=INK2, va="center", ha="right")
    ax.plot([0, 100], [ymax - 2.6, ymax - 2.6], color=GRID, lw=0.8)
    for k, ((name, what), y) in enumerate(zip(ROUTE, ys)):
        known = name in counts
        ax.scatter(x_line, y, s=150, facecolor=NAVY if known else SURFACE, edgecolor=NAVY, lw=1.6, zorder=3)
        ax.text(x_line, y, str(k + 1), fontsize=8.5, fontweight="bold", color=SURFACE if known else NAVY, ha="center", va="center", zorder=4)
        ax.text(7, y, name, fontsize=10.5, fontweight="bold", va="center")
        ax.text(27, y, textwrap.fill(what, 62), fontsize=9, color=INK2, va="center", linespacing=1.2)
        if known:
            ax.text(88, y, counts[name], fontsize=10, fontweight="bold", va="center", ha="right", linespacing=1.15)
        else:
            ax.text(88, y, "still open", fontsize=9, color=MUTED, va="center", ha="right", style="italic")
        ax.text(100, y, parts[k], fontsize=8.8, color=INK2, va="center", ha="right")
        if k < len(ROUTE) - 1:
            ax.plot([7, 100], [y - step / 2, y - step / 2], color=GRID, lw=0.6)
    _title(ax, title, "The route of this notebook, read from top to bottom. A filled dot marks a station whose result is known at this point.", pad=4)
    return fig


def _elbow(ax, p, q, colour=MUTED, lw=1.1):
    """Connector that leaves p to the right, turns once and enters q from the left."""
    xm = (p[0] + q[0]) / 2
    ax.plot([p[0], xm, xm], [p[1], p[1], q[1]], color=colour, lw=lw, solid_capstyle="round", zorder=2)
    _arrow(ax, (xm, q[1]), q, colour=colour, lw=lw, scale=9)


@_styled
def fig_swimlane():
    """Who records which step between an order and its payment. The lowest row gives the activity name in the log."""
    lanes = ["Purchasing\n(the buyer)", "Vendor", "Receiving\n(warehouse or the\nperson who ordered)", "Accounts payable", "Treasury"]
    steps = [  # (lane, text, activity in the log)
        (0, "Request the\npurchase\n(optional)", "Create Purchase\nRequisition Item"),
        (0, "Place the\norder", "Create Purchase\nOrder Item"),
        (1, "Deliver goods\nor perform\nthe service", "not in the log"),
        (2, "Record the\nreceipt", "Record Goods Receipt,\nRecord Service\nEntry Sheet"),
        (1, "Send the\ninvoice", "Vendor creates\ninvoice"),
        (3, "Record the\ninvoice\nreceipt", "Record Invoice\nReceipt"),
        (3, "Compare order,\nreceipt and\ninvoice", "Set Payment Block,\nRemove Payment\nBlock"),
        (4, "Clear the\ninvoice\n(pay)", "Clear Invoice"),
    ]
    fig, ax = _canvas(W, 4.72)
    ymax = ax.get_ylim()[1]
    x0, pitch, bw, lane_h = 17.0, 10.4, 8.8, 7.6
    top = ymax - 1.0
    for k, name in enumerate(lanes):
        y = top - (k + 1) * lane_h
        ax.add_patch(Rectangle((0, y), 100, lane_h, fc=PANEL if k % 2 == 0 else SURFACE, ec="none", zorder=0))
        ax.text(1.2, y + lane_h / 2, name, fontsize=9, fontweight="bold", va="center", linespacing=1.15)
    y_log = top - (len(lanes) + 1) * lane_h + 0.6
    ax.plot([0, 100], [top - len(lanes) * lane_h, top - len(lanes) * lane_h], color=MUTED, lw=0.8)
    ax.text(1.2, y_log + lane_h / 2 - 0.3, "Activity name\nin the event log", fontsize=9, color=INK2, va="center", linespacing=1.15, style="italic")
    centres = []
    for j, (lane, text, act) in enumerate(steps):
        x = x0 + j * pitch
        y = top - (lane + 1) * lane_h + 0.8
        optional = "optional" in text
        _box(ax, x, y, bw, lane_h - 1.6, text, fc=SURFACE if optional else NAVY, ec=NAVY, colour=NAVY if optional else SURFACE,
             size=8.5, ls=(0, (3, 2)) if optional else "-", spacing=1.12)
        centres.append((x, y + (lane_h - 1.6) / 2))
        ax.text(x + bw / 2, y_log + lane_h / 2 - 0.3, act, fontsize=7.9, color=INK2, ha="center", va="center", linespacing=1.12, style="italic")
        ax.plot([x + bw / 2, x + bw / 2], [top - len(lanes) * lane_h + 0.2, y - 0.3], color=GRID, lw=0.7, zorder=1)
    for (xa, ya), (xb, yb) in zip(centres[:-1], centres[1:]):
        _elbow(ax, (xa + bw, ya), (xb, yb))
    _title(ax, "Who does what between an order and its payment?",
           "Purchase-to-pay in eight steps, from left to right. Each row is one party; the lowest row names the event that the step leaves in the log.", pad=4)
    return fig


@_styled
def fig_three_way_match():
    """What is compared before an invoice may be cleared: 3-way match on the left, 2-way match on the right."""
    fig, ax = _canvas(W, 3.95)
    ymax = ax.get_ylim()[1]

    def card(x, y, w, head, lines, colour):
        _box(ax, x, y, w, 13.5, fc=SURFACE, ec=colour, lw=1.4)
        ax.add_patch(Rectangle((x, y + 10.2), w, 3.3, fc=colour, ec="none"))
        ax.text(x + w / 2, y + 11.85, head, fontsize=9.3, fontweight="bold", color=SURFACE, ha="center", va="center")
        ax.text(x + 1.4, y + 5.1, "\n".join(lines), fontsize=8.8, va="center", linespacing=1.35)

    def link(xa, xb, y, text, ok=True):
        ax.annotate("", (xb, y), (xa, y), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.1, shrinkA=0, shrinkB=0))
        ax.text((xa + xb) / 2, y + 1.1, text, fontsize=8.3, ha="center", va="bottom", color=INK2, linespacing=1.1)

    ax.text(0, ymax - 2.2, "3-way match", fontsize=11, fontweight="bold")
    ax.text(0, ymax - 5.0, "for goods and services that are received", fontsize=8.8, color=INK2)
    y = ymax - 22.5
    card(0, y, 17, "Order item", ["100 pieces", "10 EUR each", "1,000 EUR"], NAVY)
    card(24, y, 17, "Receipt", ["100 pieces", "received", ""], GREEN)
    card(48, y, 17, "Invoice", ["100 pieces", "10 EUR each", "1,000 EUR"], BLUE)
    link(17, 24, y + 6.5, "quantity")
    link(41, 48, y + 6.5, "quantity")
    ax.plot([8.5, 8.5, 56.5, 56.5], [y - 1.0, y - 3.4, y - 3.4, y - 1.0], color=INK2, lw=1.1)
    _arrow(ax, (8.5, y - 1.2), (8.5, y - 0.1), colour=INK2, scale=8)
    _arrow(ax, (56.5, y - 1.2), (56.5, y - 0.1), colour=INK2, scale=8)
    ax.text(32.5, y - 4.2, "price and amount", fontsize=8.3, ha="center", va="top", color=INK2)
    yb = y - 15.5
    _box(ax, 0, yb, 31.5, 7, "All three agree:\nthe invoice may be cleared", fc=PANEL, size=8.8)
    ax.scatter(2.6, yb + 3.5, s=70, marker="o", color=GREEN, zorder=3)
    _box(ax, 33.5, yb, 31.5, 7, "They disagree: the invoice is\nblocked until someone resolves it", fc=PANEL, size=8.8)
    ax.scatter(35.6, yb + 3.5, s=80, marker="X", color=RED, zorder=3)
    ax.plot([70, 70], [yb, ymax - 1], color=GRID, lw=1)
    ax.text(74, ymax - 2.2, "2-way match", fontsize=11, fontweight="bold")
    ax.text(74, ymax - 5.0, "where no receipt is expected", fontsize=8.8, color=INK2)
    card(74, y, 11.5, "Order item", ["12 months", "rent", "12,000 EUR"], NAVY)
    card(88.5, y, 11.5, "Invoice", ["1 month", "", "1,000 EUR"], BLUE)
    link(85.5, 88.5, y + 6.5, "")
    ax.text(87, y - 1.6, "the invoices together may use up\nthe value of the order, no more", fontsize=8.3, ha="center", va="top", color=INK2, linespacing=1.15)
    _box(ax, 74, yb, 26, 7, "No receipt is recorded,\nso only two documents are compared", fc=PANEL, size=8.8)
    _title(ax, "What is compared before an invoice may be cleared?",
           "A made-up order item with its receipt and its invoice. Arrows connect the fields that have to agree.", pad=4)
    return fig


@_styled
def fig_flow_paths(shares=None):
    """The steps the company expects for each of the four flow types, with the activity names of the log."""
    heads = ["Create Purchase\nOrder Item", "Record Goods Receipt or\nRecord Service Entry Sheet", "Record Invoice\nReceipt", "Clear Invoice"]
    rows = [
        ("DF1", "3-way match,\ninvoice after receipt", [1, 1, 1, 1], "The receipt has to be recorded before the invoice receipt.", "strict"),
        ("DF2", "3-way match, invoice\nbefore receipt allowed", [1, 1, 1, 1], "Receipt and invoice receipt may come in either order. Clearing waits for the receipt.", "either"),
        ("2-way", "2-way match,\nno receipt expected", [1, 0, 1, 1], "The invoice is compared with the order only.", "strict"),
        ("Consignment", "invoiced in a\nseparate process", [1, 1, 0, 0], "The goods are received. No invoice and no clearing appear on the item.", "strict"),
    ]
    fig, ax = _canvas(W, 4.6)
    ymax = ax.get_ylim()[1]
    x0, bw, gap, rh = 24.0, 15.0, 4.2, 10.3
    xs = [x0 + k * (bw + gap) for k in range(4)]
    for x, h in zip(xs, heads):
        ax.text(x + bw / 2, ymax - 3.4, h, ha="center", va="center", fontsize=8.6, fontweight="bold", linespacing=1.15)
    ax.plot([0, 100], [ymax - 6.6, ymax - 6.6], color=GRID, lw=0.8)
    for r, (name, sub, expected, note, order) in enumerate(rows):
        y = ymax - 8.2 - (r + 1) * rh + 1.2
        ax.text(0, y + 6.3, name, fontsize=10.5, fontweight="bold", va="center")
        ax.text(0, y + 2.9, sub, fontsize=8.3, color=INK2, va="center", linespacing=1.12)
        if shares:
            ax.text(100, y + 5.0, shares[r], fontsize=8.6, color=INK2, va="center", ha="right", linespacing=1.15)
        last = None
        for k, e in enumerate(expected):
            if e:
                _box(ax, xs[k], y + 2.6, bw, 5.2, "expected", fc=NAVY, colour=SURFACE, size=8.6)
                if last is not None and last == k - 1:
                    if order == "either" and k == 2:
                        ax.annotate("", (xs[k], y + 5.2), (xs[last] + bw, y + 5.2), arrowprops=dict(arrowstyle="<|-|>", color=AMBER, lw=1.3, shrinkA=0, shrinkB=0, mutation_scale=9))
                    else:
                        _arrow(ax, (xs[last] + bw, y + 5.2), (xs[k], y + 5.2))
                elif last is not None:
                    _arrow(ax, (xs[last] + bw, y + 5.2), (xs[k], y + 5.2), z=0.5)
                last = k
            else:
                _box(ax, xs[k], y + 2.6, bw, 5.2, "not expected", fc=SURFACE, ec=OTHER, colour=INK2, size=8.6, ls=(0, (3, 2)))
        ax.text(x0, y + 0.9, note, fontsize=8.4, color=INK2, va="center")
        if r < len(rows) - 1:
            ax.plot([0, 100], [y - 0.6, y - 0.6], color=GRID, lw=0.6)
    _title(ax, "Which steps does the company expect for each flow type?",
           "One row per flow type. A filled box is a step the challenge description expects; the double arrow in DF2 marks two steps that may come in either order.", pad=4)
    return fig


@_styled
def fig_problem_points():
    """Five places at which purchase-to-pay typically goes wrong, drawn on the chain of the four main steps."""
    fig, ax = _canvas(W, 3.75)
    ymax = ax.get_ylim()[1]
    yc, bw, bh = ymax / 2 - 3.2, 15.0, 6.4
    xs = [6, 31, 56, 81]
    names = ["Order", "Receipt", "Invoice receipt", "Clearing"]
    for x, n in zip(xs, names):
        _box(ax, x, yc, bw, bh, n, fc=NAVY, colour=SURFACE, size=10, weight="bold")
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, (a + bw, yc + bh / 2), (b, yc + bh / 2), lw=1.4, scale=12)

    def callout(n, x_anchor, y_anchor, x_text, y_text, head, body, up):
        ax.plot([x_anchor, x_anchor], [y_anchor, y_text + (-1.4 if up else 1.4)], color=RED, lw=1.1, zorder=1)
        ax.scatter(x_anchor, y_anchor, s=190, color=RED, zorder=4, edgecolor=SURFACE, lw=1.2)
        ax.text(x_anchor, y_anchor, str(n), fontsize=9.5, fontweight="bold", color=SURFACE, ha="center", va="center", zorder=5)
        va = "bottom" if up else "top"
        ax.text(x_text, y_text + (3.5 if up else 0), head, fontsize=9.3, fontweight="bold", ha="center", va=va)
        ax.text(x_text, y_text + (0 if up else -2.3), body, fontsize=8.5, color=INK2, ha="center", va=va, linespacing=1.18)

    callout(1, 51, yc + bh / 2, 46, yc + bh + 5.0, "No invoice after the receipt",
            "The cost is booked at the receipt\nand waits for an invoice.", True)
    callout(2, 66, yc + bh, 78, yc + bh + 5.0, "Amounts do not agree",
            "Order, receipt and invoice name\ndifferent values.", True)
    callout(3, 13.5, yc, 13.5, yc - 5.0, "Order changed afterwards",
            "Price or quantity is corrected\nafter the order was placed.", False)
    callout(4, 76, yc + bh / 2, 73, yc - 5.0, "Clearing takes long",
            "The invoice is recorded and\nstays open for weeks.", False)
    callout(5, 41, yc, 43.5, yc - 5.0, "Booking cancelled",
            "A receipt or an invoice is recorded\nand then taken back.", False)
    _title(ax, "Where does purchase-to-pay typically go wrong?",
           "The four main steps of an order item with five typical problems. The numbers return in the findings at the end of the notebook.", pad=4)
    return fig


# ---------------------------------------------------------------------------------------------- the event log as it is
COLUMN_INFO = {  # column of the CSV file: (group, meaning, unit or format); meanings follow the challenge description
    "eventID ": ("event", "running number that identifies the event", "integer, unique"),
    "case concept:name": ("item", "identifier of the purchase order item, which is the case: document number and item number", "text"),
    "case Purchasing Document": ("item", "number of the purchasing document (the order) that contains the item", "text"),
    "case Item": ("item", "number of the item within its purchasing document", "text"),
    "case Spend area text": ("what is bought", "what is bought, on the coarsest level", "text; empty for some items"),
    "case Sub spend area text": ("what is bought", "what is bought, one level finer than the spend area", "text; empty for some items"),
    "case Spend classification text": ("what is bought", "class of the purchase: PR (product related), NPR (not product related) or OTHER", "text; empty for some items"),
    "case Item Type": ("what is bought", "kind of item: Standard, Service, Consignment, Third-party, Subcontracting or Limit", "text"),
    "case Vendor": ("from whom, for whom", "anonymised identifier of the vendor", "text"),
    "case Name": ("from whom, for whom", "anonymised name of the vendor", "text"),
    "case Company": ("from whom, for whom", "anonymised subsidiary in which the purchase originated", "text"),
    "case Source": ("from whom, for whom", "anonymised source system", "text; one value"),
    "case Item Category": ("how it is handled", "flow type of the item: one of the four ways of matching", "text; four values"),
    "case GR-Based Inv. Verif.": ("how it is handled", "whether the invoice may only be entered after the goods receipt (true for DF1)", "true or false"),
    "case Goods Receipt": ("how it is handled", "whether a goods receipt is expected (false for the 2-way match)", "true or false"),
    "case Document Type": ("how it is handled", "type of the purchasing document: Standard PO, Framework order or EC Purchase order", "text"),
    "case Purch. Doc. Category name": ("how it is handled", "category of the document", "text; one value"),
    "event concept:name": ("event", "activity: what was recorded", "text; 42 values"),
    "event time:timestamp": ("event", "when the event was recorded", "day-month-year hour:minute:second"),
    "event User": ("event", "anonymised user who recorded the event: a person (user_...), an automatic job (batch_...) or NONE", "text"),
    "event org:resource": ("event", "the same content as event User", "text"),
    "event Cumulative net worth (EUR)": ("event", "a value attached to the event, for most items the value of the item repeated on every event (Section 2.10); rescaled by the organisers so that zero stays zero and sums stay sums", "euros after rescaling"),
}


def read_columns(path):
    """The CSV file with all of its 22 columns, as they are named in the file. Text columns are stored as categories to save memory."""
    text = [c for c in COLUMN_INFO if c not in ("eventID ", "event Cumulative net worth (EUR)", "event time:timestamp")]
    raw = pd.read_csv(path, encoding="cp1252", dtype={**{c: "category" for c in text}, "eventID ": "int64"})
    raw["event time:timestamp"] = pd.to_datetime(raw["event time:timestamp"], format="%d-%m-%Y %H:%M:%S.%f")
    return raw


def column_table(raw):
    """One row per column of the file: what it describes, its meaning and unit, the number of distinct values, rows without a value, and the most frequent value."""
    rows = []
    for col, (group, meaning, unit) in COLUMN_INFO.items():
        s = raw[col]
        top = s.value_counts().index[0]
        if col == "event time:timestamp":
            top = f"{s.min():%d %b %Y} to {s.max():%d %b %Y}"
        elif col == "eventID ":
            top = str(s.iloc[0])
        elif col == "event Cumulative net worth (EUR)":
            top = f"median {s.median():,.0f}"
        rows.append({"column in the file": col.strip(), "describes": group, "meaning": meaning, "unit or format": unit,
                     "distinct values": f"{s.nunique():,}", "rows without a value": f"{int(s.isna().sum()):,}", "most frequent value (or range)": str(top)})
    return pd.DataFrame(rows).set_index("column in the file")


@_styled
def fig_log_anatomy(raw, case_id):
    """The rows of one item as they stand in the file: 16 columns that describe the item, 6 that describe the single event."""
    ev = raw[raw["case concept:name"] == case_id].sort_values("event time:timestamp", kind="stable")
    first = ev.iloc[0]
    groups = ["item", "what is bought", "from whom, for whom", "how it is handled"]
    heads = {"item": "Which item", "what is bought": "What is bought", "from whom, for whom": "From whom and for whom", "how it is handled": "How it is handled"}
    n_lines = sum(1 for c, v in COLUMN_INFO.items() if v[0] in groups) + len(groups)
    fig, ax = _canvas(W, 0.245 * n_lines + 1.3)
    ymax = ax.get_ylim()[1]
    lh = (ymax - 9.0) / n_lines
    ax.text(0, ymax - 1.8, "16 columns describe the item", fontsize=10.5, fontweight="bold")
    ax.text(0, ymax - 4.4, "They repeat the same value on every row of the item.", fontsize=8.8, color=INK2)
    y = ymax - 7.0
    for g in groups:
        ax.text(0, y - lh / 2, heads[g], fontsize=8.8, fontweight="bold", color=NAVY, va="center")
        ax.plot([0, 40], [y - lh + 0.25, y - lh + 0.25], color=GRID, lw=0.7)
        y -= lh
        for col, (group, _, _) in COLUMN_INFO.items():
            if group != g:
                continue
            ax.text(1.0, y - lh / 2, col.replace("case ", ""), fontsize=8.5, color=INK2, va="center")
            ax.text(40, y - lh / 2, str(first[col]), fontsize=8.5, va="center", ha="right")
            y -= lh
    x0 = 45.5
    ax.text(x0, ymax - 1.8, "6 columns describe one event", fontsize=10.5, fontweight="bold")
    ax.text(x0, ymax - 4.4, f"One row per event. This item has {len(ev)} events.", fontsize=8.8, color=INK2)
    cols = [("eventID", 0, "left"), ("time:timestamp", 10.2, "left"), ("concept:name (the activity)", 23.4, "left"), ("User", 39.6, "left"), ("Cumulative net\nworth (EUR)", 54.0, "right")]
    yh = ymax - 9.3
    ax.add_patch(Rectangle((x0 - 0.6, yh - 1.9), 55.1, 3.8, fc=NAVY, ec="none"))
    for name, dx, ha in cols:
        ax.text(x0 + dx, yh, name, fontsize=8.3, fontweight="bold", color=SURFACE, va="center", ha=ha, linespacing=1.0)
    rh = 3.1
    for k, (_, r) in enumerate(ev.iterrows()):
        yy = yh - 1.9 - (k + 0.5) * rh
        if k % 2 == 0:
            ax.add_patch(Rectangle((x0 - 0.6, yy - rh / 2), 55.1, rh, fc=PANEL, ec="none"))
        vals = [str(r["eventID "]), f"{r['event time:timestamp']:%d-%m-%Y %H:%M}", str(r["event concept:name"]), str(r["event User"]),
                f"{r['event Cumulative net worth (EUR)']:,.0f}"]
        for (name, dx, ha), v in zip(cols, vals):
            ax.text(x0 + dx, yy, v, fontsize=8.3, va="center", ha=ha)
        colour, marker = FAMILY_STYLE[family_of(str(r["event concept:name"]))]
        ax.scatter(x0 + 21.9, yy, s=30, marker=marker, color=colour, zorder=3)
    yn = yh - 1.9 - len(ev) * rh - 2.2
    notes = ["The sixth event column, org:resource, repeats the content of User.",
             "User NONE: the system recorded no user. Names starting with batch_ are automatic jobs.",
             "The time 23:59 on a vendor event stands for a date without a time of day.",
             "The value is in euros after the rescaling by the organisers of the challenge."]
    ax.text(x0, yn, "\n".join(notes), fontsize=8.5, color=INK2, va="top", linespacing=1.45)
    _title(ax, "What does the log say about one purchase order item?",
           f"All rows of item {case_id.replace('_', ' / ')} as they stand in the file, split into the columns that describe the item and those that describe an event.", pad=4)
    return fig


@_styled
def fig_activity_counts(df):
    """Number of events per activity, all 42 activities, in two halves by rank. Logarithmic axis: each grid line is ten times the one before."""
    counts = df.act.value_counts()
    half = int(np.ceil(len(counts) / 2))
    fig, axes = plt.subplots(1, 2, figsize=(W, 0.215 * half + 1.0), sharex=True)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.9, bottom=0.11, wspace=0.92)
    for ax, part, start in ((axes[0], counts.iloc[:half], 1), (axes[1], counts.iloc[half:], half + 1)):
        y = np.arange(len(part))[::-1]
        for yi, (a, v) in zip(y, part.items()):
            colour, marker = FAMILY_STYLE[family_of(a)]
            ax.plot([1, v], [yi, yi], color=GRID, lw=1.4, zorder=1)                      # guide line; the position of the mark carries the number
            ax.scatter(v, yi, s=44, marker=marker, color=colour, edgecolor=SURFACE, lw=0.5, zorder=3)
            ax.text(v * 1.75, yi, _num(v), va="center", fontsize=8.3)
        ax.set_yticks(y, [f"{a}  {start + k}" for k, a in enumerate(part.index)], fontsize=8.4)
        ax.set_xscale("log")
        ax.set_xlim(1, counts.max() * 12)
        ax.minorticks_off()
        ax.set_xticks([1, 10, 100, 1000, 10000, 100000], ["1", "10", "100", "1,000", "10,000", "100,000"], fontsize=7.6)
        ax.set_ylim(-0.7, len(part) - 0.3)
        ax.set_xlabel("Events (logarithmic axis)")
        _grid(ax, "x")
        _bare(ax)
    _legend_marks(axes[0], [(f, FAMILY_STYLE[f][0], FAMILY_STYLE[f][1]) for f in list(FAMILY) + ["Other"]], bbox_to_anchor=(-0.72, 1.0), columnspacing=1.1)
    cum = counts.cumsum() / counts.sum()
    _title(axes[0], "Which activities fill the log?",
           f"Events per activity, ranks 1 to {half} on the left and {half + 1} to {len(counts)} on the right. The first six activities hold {cum.iloc[5]:.0%} of all events.", pad=26)
    return fig


@_styled
def fig_calendar(df, t_cre, end, last_days=90):
    """Events per week and items created per month, on one time axis, with the end of the log."""
    lo, hi = pd.Timestamp("2018-01-01"), pd.Timestamp("2019-02-04")
    booked = ["Record Goods Receipt", "Record Service Entry Sheet", "Record Invoice Receipt", "Clear Invoice"]
    inside = df.ts[(df.ts >= lo) & (df.ts < hi)]
    weeks = inside.dt.to_period("W-SUN").dt.start_time.value_counts().sort_index()
    months = t_cre[(t_cre >= lo) & (t_cre < hi)].dt.to_period("M").dt.start_time.value_counts().sort_index()
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 4.7), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.32))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.1)
    a.bar(weeks.index + pd.Timedelta(days=3.5), weeks.to_numpy(), width=5.6, color=NAVY, zorder=2)
    a.set_ylabel("Events per week")
    a.yaxis.set_major_formatter(lambda v, _: _num(v))
    b.bar(months.index + pd.Timedelta(days=15), months.to_numpy(), width=25, color=LIGHT, zorder=2)
    for x, v in zip(months.index, months.to_numpy()):
        b.annotate(_num(v), (x + pd.Timedelta(days=15), v), (0, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=8.2)
    b.set_ylabel("Items created per month")
    b.yaxis.set_major_formatter(lambda v, _: _num(v))
    b.set_ylim(0, months.max() * 1.2)
    last = df.ts[df.act.isin(booked) & (df.ts < hi)].max()
    for ax in (a, b):
        ax.axvspan(end - pd.Timedelta(days=last_days), end, color=AMBER, alpha=0.16, lw=0, zorder=0)
        ax.axvline(end, color=INK2, lw=1.3, ls=(0, (6, 4)), zorder=3)
        _grid(ax, "y")
        _bare(ax)
    right = end + pd.Timedelta(days=4)
    a.text(right, 0.97, f"{end:%d %b %Y}\nthe log is published", transform=a.get_xaxis_transform(), ha="left", va="top", fontsize=8.6, linespacing=1.15)
    a.text(right, 0.62, f"{last:%d %b %Y}\nlast receipt, invoice\nreceipt or clearing", transform=a.get_xaxis_transform(), ha="left", va="top", fontsize=8.6, color=INK2, linespacing=1.15)
    b.text(right, 0.97, f"shaded: the last {last_days} days\nbefore the end", transform=b.get_xaxis_transform(), ha="left", va="top", fontsize=8.6, color=INK2, linespacing=1.15)
    ticks = pd.date_range("2018-01-01", "2019-02-01", freq="MS")
    b.set_xticks(ticks, [f"{t:%b}\n{t:%Y}" if t.month == 1 else f"{t:%b}" for t in ticks])
    b.set_xlim(lo - pd.Timedelta(days=4), end + pd.Timedelta(days=62))
    before, after = int((df.ts < lo).sum()), int((df.ts >= pd.Timestamp("2019-02-01")).sum())
    _title(a, "When were the events recorded, and where does the log end?",
           f"Top: events per calendar week. Bottom: items by the month of their creation. Not shown: {before} events dated before 2018 "
           f"(earliest {df.ts.min():%Y}) and {after} dated after January 2019 (latest {df.ts.max():%Y}).", pad=22)
    return fig


@_styled
def fig_events_per_item(n_events, flow):
    """Box plots of the number of events per item, for all items and per flow type, on a logarithmic axis."""
    groups = [("All items", np.ones(len(flow), bool))] + [(FLOW_NAME[f].capitalize() if f in ("2W", "CON") else f, np.asarray(flow == f)) for f in ["DF2", "DF1", "CON", "2W"]]
    stats = [_box_stats(n_events[m], g) for g, m in groups][::-1]
    fig, ax = plt.subplots(figsize=(W, 3.3))
    fig.subplots_adjust(left=0.2, right=0.8, top=0.8, bottom=0.17)
    _boxes(ax, stats, highlight=[len(stats) - 1])
    for k, ((g, m), s) in enumerate(zip(groups[::-1], stats)):
        v = np.asarray(n_events[m])
        ax.scatter(v.max(), k, marker="|", s=90, color=INK2, lw=1.4, zorder=3)
        ax.text(1.02, k, f"median {s['med']:.0f},  95th pct. {s['whishi']:.0f},  longest {_num(v.max())}", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center", color=INK2)
    ax.set_yticks(range(len(stats)), [f"{s['label']}\n{_num(s['n'])} items" for s in stats], linespacing=1.1)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 1200)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], ["1", "2", "5", "10", "20", "50", "100", "200", "500", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Events per item (logarithmic axis)")
    _grid(ax, "x")
    _bare(ax)
    _title(ax, "How many events does one item have?",
           "Box: the middle half of the items. White line: the median (a black tick where the median lies on an edge of the box).\nWhiskers: 5th to 95th percentile. Tick on the right: the item with the most events.")
    return fig


def sequences(df):
    """The sequence of activities of every item, and a table of the distinct sequences with their number of items."""
    cats = pd.Categorical(df.act)
    seq = pd.Series(cats.codes.astype(str), index=df.case.to_numpy()).groupby(level=0, sort=False).agg("-".join)
    table = seq.value_counts().rename("items").to_frame()
    table["activities"] = [[cats.categories[int(c)] for c in s.split("-")] for s in table.index]
    table["share"] = table["items"] / table["items"].sum()
    table["cumulative share"] = table["share"].cumsum()
    return seq, table.reset_index(drop=True)


SHORT = {"Create Purchase Order Item": "Create item", "Vendor creates invoice": "Vendor invoice", "Record Goods Receipt": "Goods receipt",
         "Record Invoice Receipt": "Invoice receipt", "Clear Invoice": "Clear invoice", "Remove Payment Block": "Remove block",
         "Create Purchase Requisition Item": "Requisition", "Receive Order Confirmation": "Confirmation", "Record Service Entry Sheet": "Service entry",
         "Change Quantity": "Change quantity", "Change Price": "Change price", "Delete Purchase Order Item": "Delete item",
         "Cancel Invoice Receipt": "Cancel invoice", "Cancel Goods Receipt": "Cancel receipt", "Vendor creates debit memo": "Debit memo",
         "Change Approval for Purchase Order": "Change approval", "Change Delivery Indicator": "Delivery indicator",
         "Record Subsequent Invoice": "Subsequent invoice", "Cancel Subsequent Invoice": "Cancel subs. invoice", "Set Payment Block": "Set block",
         "Reactivate Purchase Order Item": "Reactivate item", "Block Purchase Order Item": "Block item", "Change Storage Location": "Storage location",
         "Release Purchase Order": "Release order", "Release Purchase Requisition": "Release requisition", "Update Order Confirmation": "Update confirmation",
         "SRM: In Transfer to Execution Syst.": "SRM In transfer", "SRM: Document Completed": "SRM Document done", "SRM: Awaiting Approval": "SRM Awaiting approval",
         "SRM: Change was Transmitted": "SRM Change sent", "SRM: Transfer Failed (E.Sys.)": "SRM Transfer failed", "SRM: Transaction Completed": "SRM Transaction done"}


def short(activity):
    return SHORT.get(activity, activity.replace("SRM: ", "SRM "))


@_styled
def fig_sequences(table, top=8):
    """Left: share of the items covered by the k most frequent sequences. Right: the most frequent sequences, one row each."""
    n = len(table)
    cum = table["cumulative share"].to_numpy()
    fig = plt.figure(figsize=(W, 6.6))
    a = fig.add_axes([0.085, 0.63, 0.895, 0.25])
    a.plot(np.arange(1, n + 1), cum * 100, color=NAVY, lw=2)
    for share, dx, ha in ((0.5, 1.25, "left"), (0.8, 1.25, "left"), (0.9, 1.25, "left")):
        k = int((cum < share).sum() + 1)
        a.scatter(k, cum[k - 1] * 100, s=46, color=NAVY, edgecolor=SURFACE, lw=1.2, zorder=3)
        a.text(k * dx, cum[k - 1] * 100 - 5.5, f"{_num(k)} sequences cover {share:.0%} of the items", fontsize=8.6, ha=ha, va="top")
    once = int((table["items"] == 1).sum())
    a.annotate(f"{_num(once)} sequences belong to one item each", (n, 100), (n * 0.55, 62), fontsize=8.6, ha="right",
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    a.set_xscale("log")
    a.set_xlim(0.9, n * 1.15)
    a.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    a.set_ylim(0, 104)
    a.set_xlabel("Number of distinct sequences, most frequent first (logarithmic axis)")
    a.set_ylabel("Items covered (%)")
    _grid(a, "y")
    _bare(a, keep=("bottom", "left"))
    b = fig.add_axes([0.0, 0.0, 1.0, 0.5])
    b.set_xlim(0, 100)
    b.set_ylim(0, 50)
    b.axis("off")
    rh, cw = 46.0 / (top + 1), 13.3
    b.text(0, 47.8, f"The {top} most frequent sequences", fontsize=10, fontweight="bold")
    b.text(100, 47.8, "first event on the left", fontsize=8.5, color=INK2, ha="right")
    for r in range(top):
        row = table.iloc[r]
        y = 44.5 - (r + 1) * rh
        b.text(0, y + rh / 2 - 0.3, f"{row['share']:.1%}", fontsize=10, fontweight="bold", va="center")
        b.text(6.3, y + rh / 2 - 0.3, f"{_num(row['items'])}\nitems", fontsize=8.2, color=INK2, va="center", linespacing=1.05)
        for k, act in enumerate(row["activities"]):
            colour, marker = FAMILY_STYLE[family_of(act)]
            x = 13.5 + k * (cw + 1.15)
            _box(b, x, y + 0.6, cw, rh - 1.4, short(act), fc=colour, colour=SURFACE, size=8.3, r=0.6)
    _legend_patches(b, [(f, FAMILY_STYLE[f][0]) for f in ["Order", "Receipt", "Invoice", "Clearing"]], loc="lower left", bbox_to_anchor=(0.13, -0.02))
    _title(a, "How many different event sequences are there?",
           f"The log holds {_num(n)} distinct sequences of activities for {_num(table['items'].sum())} items. Top: how many sequences are needed to cover a given share of the items.")
    return fig


def follows(df):
    """How often one activity directly follows another within an item (rows: the earlier activity), and the mean relative position of each activity."""
    nxt_same = df.case.to_numpy()[1:] == df.case.to_numpy()[:-1]
    a, b = df.act.to_numpy()[:-1][nxt_same], df.act.to_numpy()[1:][nxt_same]
    pairs = pd.crosstab(pd.Series(a, name="from"), pd.Series(b, name="to"))
    acts = sorted(set(df.act))
    pairs = pairs.reindex(index=acts, columns=acts, fill_value=0)
    pos = df.groupby("case").cumcount()
    size = df.groupby("case").act.transform("size")
    rel = (pos / (size - 1).clip(lower=1)).groupby(df.act).mean()
    return pairs, rel


@_styled
def fig_follows_matrix(pairs, rel, counts, top=22):
    """Direct successions between the most frequent activities. Rows and columns are ordered by where an activity typically stands in an item."""
    keep = list(counts.index[:top])
    order = sorted(keep, key=lambda a: rel[a])
    M = pairs.loc[order, order].to_numpy().astype(float)
    fig, ax = plt.subplots(figsize=(W, 7.0))
    fig.subplots_adjust(left=0.215, right=1.0, top=0.76, bottom=0.02)
    fmt = lambda v: "" if v < 2000 else (f"{v / 1000:.0f}k" if v >= 9500 else f"{v / 1000:.1f}k")
    cb = _heat(ax, M, [short(a) for a in order], [short(a) for a in order], log=True, fmt=fmt, size=7.4, label="Direct successions (logarithmic colour scale)", shrink=0.6, row_size=8.6, col_size=8.6, floor=0.14)
    plt.setp(ax.get_xticklabels(), rotation=90, ha="center", va="bottom")
    for k, a in enumerate(order):
        colour, marker = FAMILY_STYLE[family_of(a)]
        ax.scatter(-0.95, k, s=22, marker=marker, color=colour, clip_on=False, zorder=4)
    ax.tick_params(axis="y", pad=17)
    ax.set_ylabel("Earlier activity", labelpad=8)
    ax.set_xlabel("Activity that follows directly")
    ax.xaxis.set_label_position("top")
    used = int((pairs.to_numpy() > 0).sum())
    _title(ax, "Which activity follows which?",
           f"Cell: how often the activity of the column directly follows the activity of the row within one item. Numbers from 2,000 upward are printed (k = thousand).\n"
           f"Shown are the {top} most frequent of the 42 activities, ordered by their typical position in an item. In the whole log, {used} of {len(pairs) ** 2:,} possible pairs occur.", pad=118)
    return fig


@_styled
def fig_follows_graph(pairs, counts):
    """All activities on a circle and every direct succession as a line. The picture is unreadable on purpose."""
    acts = list(counts.index)
    n = len(acts)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    xy = {a: (np.cos(t), np.sin(t)) for a, t in zip(acts, ang)}
    fig = plt.figure(figsize=(W, 7.6))
    ax = fig.add_axes([0.14, 0.02, 0.72, 0.93 * 7.0 / 7.6])
    ax.set_aspect("equal")
    ax.axis("off")
    P = pairs.loc[acts, acts].to_numpy()
    mx = np.log10(P.max())
    for i, a in enumerate(acts):
        for j, b in enumerate(acts):
            v = P[i, j]
            if v <= 0 or i == j:
                continue
            w = np.log10(v + 1) / mx
            ax.add_patch(FancyArrowPatch(xy[a], xy[b], connectionstyle="arc3,rad=0.18", arrowstyle="-", lw=0.25 + 2.4 * w ** 3, color=NAVY, alpha=0.12 + 0.5 * w ** 3, zorder=1))
    for a, t in zip(acts, ang):
        colour, marker = FAMILY_STYLE[family_of(a)]
        ax.scatter(*xy[a], s=20 + 26 * np.log10(counts[a] + 1), marker=marker, color=colour, edgecolor=SURFACE, lw=0.8, zorder=3)
        deg = np.degrees(t)
        flip = np.cos(t) < 0
        ax.text(1.06 * np.cos(t), 1.06 * np.sin(t), short(a), rotation=deg + (180 if flip else 0), rotation_mode="anchor",
                ha="right" if flip else "left", va="center", fontsize=7.8, color=INK2)
    ax.set_xlim(-1.52, 1.52)
    ax.set_ylim(-1.52, 1.52)
    _legend_marks(ax, [(f, FAMILY_STYLE[f][0], FAMILY_STYLE[f][1]) for f in list(FAMILY) + ["Other"]], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=6, columnspacing=1.0)
    lines = int(((P > 0) & ~np.eye(n, dtype=bool)).sum())
    _title(ax, "Can the whole log be read in one picture?",
           f"Every activity is a mark on the circle, starting at the top with the most frequent one. Every line is a direct succession that occurs at least once: {lines} lines\n"
           "between different activities. Thicker and darker lines occur more often. The picture is shown to make a point, and nobody is expected to read it.", pad=24)
    return fig


@_styled
def fig_item_strips(df, t_cre, n=60, seed=7, max_days=200):
    """n items drawn at random; each row is one item, each mark one event, placed by the days since the first event of the item."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(np.asarray(t_cre.index), size=n, replace=False)
    d = df[df.case.isin(ids) & df.ok][["case", "act", "ts"]].copy()
    start = d.groupby("case").ts.transform("min")
    d["day"] = (d.ts - start).dt.total_seconds() / 86400
    span = d.groupby("case").day.max().sort_values()
    row = {c: k for k, c in enumerate(span.index)}
    d["row"] = d.case.map(row)
    fig, ax = plt.subplots(figsize=(W, 0.092 * n + 1.5))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.085)
    for c, k in row.items():
        ax.plot([0, min(span[c], max_days)], [k, k], color=GRID, lw=0.8, zorder=1)
    for fam, (colour, marker) in FAMILY_STYLE.items():
        m = d.act.map(family_of) == fam
        if m.any():
            ax.scatter(d.day[m].clip(upper=max_days), d.row[m], s=20, marker=marker, color=colour, edgecolor=SURFACE, lw=0.4, zorder=3, label=fam)
    late = span[span > max_days]
    for c in late.index:
        ax.text(max_days + 2, row[c], f"{span[c]:.0f} d", fontsize=7, va="center", color=INK2)
    ax.set_ylim(-1, n)
    ax.set_xlim(-3, max_days + 12)
    ax.set_yticks([0, n - 1], ["shortest", "longest"])
    ax.set_ylabel(f"{n} items, ordered by the time between first and last event")
    ax.set_xlabel(f"Days since the first event of the item (events after day {max_days} are drawn at the right edge)")
    _legend_marks(ax, [(f, c, m) for f, (c, m) in FAMILY_STYLE.items()], bbox_to_anchor=(0.0, 1.0))
    _bare(ax)
    _title(ax, "What do sixty items picked at random look like?",
           "One row per item, one mark per event. Colour and shape give the family of the activity.", pad=26)
    return fig


@_styled
def fig_itemtype_flow(cases):
    """Number of items per item type and flow type."""
    t = pd.crosstab(cases.itemtype, cases.flow).reindex(columns=FLOWS, fill_value=0)
    t = t.loc[t.sum(axis=1).sort_values(ascending=False).index]
    M = t.to_numpy().astype(float)
    fig, ax = plt.subplots(figsize=(W, 3.2))
    fig.subplots_adjust(left=0.16, right=0.93, top=0.74, bottom=0.04)
    _heat(ax, M, [f"{k}  ({_num(v)})" for k, v in t.sum(axis=1).items()], [f"{FLOW_HEAD[f]}\n({_num(v)})" for f, v in t.sum(axis=0).items()],
          log=True, fmt=lambda v: _num(v) if v else "", label="Items (logarithmic colour scale)", size=9, shrink=0.85)
    _title(ax, "Which kinds of items follow which flow type?",
           "Number of purchase order items per item type (rows, with totals) and flow type (columns, with totals). An empty cell means that the combination does not occur.", pad=40)
    return fig


def one_value_share(df, cases):
    """Per item type: number of items, and share of items whose events all carry the same value."""
    nu = df.groupby("case").val.nunique().reindex(cases.index)
    t = pd.DataFrame({"itemtype": cases.itemtype, "one": nu == 1}).groupby("itemtype").one.agg(items="size", share="mean")
    return t.sort_values("items", ascending=False), nu


@_styled
def fig_value_column(v_cre, share_table):
    """Left: distribution of the item value at creation (logarithmic axis). Right: share of items with one and the same value on all events, per item type."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.5), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.5))
    fig.subplots_adjust(left=0.075, right=0.95, top=0.74, bottom=0.17)
    v = np.asarray(v_cre.dropna(), dtype=float)
    zero = int((v <= 0).sum())
    q = np.percentile(v, [25, 50, 75])
    v = v[v > 0]
    bins = np.logspace(0, np.log10(v.max()) + 0.01, 46)
    a.hist(v, bins=bins, color=NAVY, edgecolor=SURFACE, lw=0.5)
    a.set_xscale("log")
    top = a.get_ylim()[1]
    a.set_ylim(0, top * 1.22)
    for qq in q:
        a.axvline(qq, color=INK2, lw=1.3, ls=(0, (6, 4)), zorder=2)
    a.text(0.985, 0.97, f"dashed lines, from the left:\nfirst quartile  {_num(q[0])}\nmedian  {_num(q[1])}\nthird quartile  {_num(q[2])}", transform=a.transAxes,
           ha="right", va="top", fontsize=8.5, color=INK2, linespacing=1.3)
    a.set_xticks([1, 10, 100, 1000, 10000, 100000, 1000000, 10000000], ["1", "10", "100", "1,000", "10,000", "100,000", "1 million", "10 million"], fontsize=8.3)
    a.minorticks_off()
    a.set_xlabel(f"Value of the item at creation, euros after rescaling (logarithmic axis)")
    a.set_ylabel("Items")
    a.yaxis.set_major_formatter(lambda x, _: _num(x))
    a.set_title(f"How large are the items?", pad=8)
    _grid(a, "y")
    _bare(a, keep=("bottom", "left"))
    t = share_table
    y = np.arange(len(t))[::-1]
    b.barh(y, t.share.to_numpy() * 100, height=0.55, color=[RED if s < 0.9 else NAVY for s in t.share])
    for yi, (k, r) in zip(y, t.iterrows()):
        b.text(r.share * 100 + 1.5, yi, f"{r.share:.1%}", va="center", fontsize=8.8, fontweight="bold" if r.share < 0.9 else "normal")
    b.set_yticks(y, [f"{k}\n{_num(r['items'])} items" for k, r in t.iterrows()], fontsize=8.5, linespacing=1.05)
    b.set_xlim(0, 118)
    b.set_xticks([0, 25, 50, 75, 100])
    b.set_xlabel("Items with one value on all events (%)")
    b.set_title("Does an item keep its value?", pad=8)
    _grid(b, "x")
    _bare(b)
    _title(a, "What does the value column contain?",
           f"Left: one count per item, in bins of equal width on the logarithmic axis; {_num(zero)} items with value 0 are left out. Right: per item type, "
           "the share of items\nwhose events all carry the same value. The item type that differs is drawn in red and printed in bold.", pad=30)
    return fig


def path_states(F):
    """For every item: flow type and whether a receipt, an invoice receipt and a clearing are recorded, and whether the item was deleted."""
    return pd.DataFrame({"flow": F.cases.flow.to_numpy(), "receipt": (F.n_gr > 0).to_numpy(), "invoice": (F.n_ir > 0).to_numpy(),
                         "cleared": (F.n_clr > 0).to_numpy(), "deleted": np.asarray(F.deleted)}, index=F.idx)


@_styled
def fig_item_alluvial(st):
    """All items from their flow type through three steps: receipt recorded, invoice receipt recorded, cleared."""
    flow_names = {"DF2": "DF2", "DF1": "DF1", "CON": "Consignment", "2W": "2-way"}
    s0 = {flow_names[f]: int((st.flow == f).sum()) for f in ["DF2", "DF1", "CON", "2W"]}
    names = [("receipt", "Receipt recorded", "No receipt"), ("invoice", "Invoice receipt recorded", "No invoice receipt"), ("cleared", "Cleared", "Not cleared")]
    stages, flows = [s0], []
    prev = st.flow.map(flow_names)
    for col, yes, no in names:
        cur = np.where(st[col], yes, no)
        stages.append({yes: int(st[col].sum()), no: int((~st[col]).sum())})
        flows.append(pd.Series(1, index=pd.MultiIndex.from_arrays([prev, cur])).groupby(level=[0, 1]).sum().to_dict())
        prev = pd.Series(cur, index=st.index)
    colours = {**{n: BLUE for n in s0}, **{y: NAVY for _, y, _ in names}, **{n: OTHER for _, _, n in names}}
    fig = plt.figure(figsize=(W, 4.6))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.84])
    _alluvial(ax, stages, flows, colours, gap=0.05, width=0.05, min_label=0.0)
    ax.set_xlim(-0.42, 3.62)
    for k, head in enumerate(["Flow type", "Receipt", "Invoice receipt", "Clearing"]):
        ax.text(k, 1.06, head, ha="center", fontsize=9.5, fontweight="bold")
    _title(ax, "How far do the items get?",
           f"All {_num(len(st))} items, from their flow type on the left through three steps. The height of a block and the width of a band are numbers of items.\n"
           "A band that ends in a grey block has not reached the step. Deleted items are included.", pad=24)
    return fig


def user_kinds(raw):
    """Events per activity and kind of user: a person, an automatic job, or no user recorded."""
    u = raw["event User"].astype(str)
    kind = np.where(u.str.startswith("batch"), "automatic job", np.where(u.str.startswith("user"), "person", "no user recorded"))
    t = pd.crosstab(raw["event concept:name"].astype(str), kind)
    return t.reindex(columns=["person", "automatic job", "no user recorded"], fill_value=0), kind


@_styled
def fig_user_kinds(t, top=14):
    """Share of the events of an activity recorded by persons, by automatic jobs and without a user, for the most frequent activities."""
    t = t.loc[t.sum(axis=1).sort_values(ascending=False).index[:top]]
    share = t.div(t.sum(axis=1), axis=0) * 100
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.3 * top + 1.2))
    fig.subplots_adjust(left=0.25, right=0.87, top=0.8, bottom=0.11)
    left = np.zeros(len(t))
    for k, (col, colour) in enumerate(zip(t.columns, [NAVY, AMBER, OTHER])):
        ax.barh(y, share[col].to_numpy(), left=left, height=0.62, color=colour, edgecolor=SURFACE, lw=1.5, label=col, hatch="////" if k == 2 else None)
        for yi, l, v in zip(y, left, share[col].to_numpy()):
            if v >= 9:
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8.3, color=_ink_on(colour), path_effects=HALO if k == 2 else None)
        left = left + share[col].to_numpy()
    for yi, n in zip(y, t.sum(axis=1)):
        ax.text(1.01, yi, f"{_num(n)} events", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center", color=INK2)
    ax.set_yticks(y, list(t.index), fontsize=8.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the events of the activity (%)")
    _legend_patches(ax, [(c, col, "////", SURFACE) if k == 2 else (c, col) for k, (c, col) in enumerate(zip(t.columns, [NAVY, AMBER, OTHER]))])
    _bare(ax)
    _title(ax, "Who records the events?", f"The {top} most frequent activities, split by the kind of user in the column User. Shares below 9% carry no number.", pad=26)
    return fig


# ---------------------------------------------------------------------------------------------- questions and WISE by hand
@_styled
def fig_question_map(rows):
    """rows: [(label, question of the owner, kind of answer, WISE output, where in the notebook)]."""
    fig, ax = _canvas(W, 0.62 * len(rows) + 1.0)
    ymax = ax.get_ylim()[1]
    xs, ws_ = [0, 9.5, 37.5, 61.5, 90.5], [8.3, 26.5, 22.5, 27.5, 9.5]
    heads = ["", "The process owner asks", "A useful answer is", "WISE output that gives it", "Where"]
    for x, h in zip(xs, heads):
        ax.text(x + 1.0, ymax - 1.6, h, fontsize=9, fontweight="bold", va="center")
    ax.plot([0, 100], [ymax - 3.2, ymax - 3.2], color=MUTED, lw=0.8)
    rh = (ymax - 4.2) / len(rows)
    for k, (label, q, kind, out, where) in enumerate(rows):
        y = ymax - 3.9 - (k + 1) * rh
        _box(ax, xs[0], y + 0.5, ws_[0], rh - 1.0, label, fc=NAVY, colour=SURFACE, size=9, weight="bold")
        _box(ax, xs[1], y + 0.5, ws_[1], rh - 1.0, q, fc=PANEL, size=8.6, wrap=38, align="left", spacing=1.15)
        _box(ax, xs[2], y + 0.5, ws_[2], rh - 1.0, kind, fc=SURFACE, ec=OTHER, size=8.6, wrap=31, align="left", spacing=1.15)
        _box(ax, xs[3], y + 0.5, ws_[3], rh - 1.0, out, fc=PANEL, size=8.6, wrap=39, align="left", spacing=1.15)
        ax.text(xs[4] + 1.0, y + rh / 2, where, fontsize=8.6, color=INK2, va="center", linespacing=1.15)
        for a, b in ((1, 2), (2, 3)):
            _arrow(ax, (xs[a] + ws_[a], y + rh / 2), (xs[b], y + rh / 2), scale=8)
    _title(ax, "What does each question need as an answer?",
           "One row per question of the challenge. The column on the WISE output quotes the outputs that the paper names for each part of Question 3 (its Table 4).", pad=4)
    return fig


@_styled
def fig_wise_chain():
    """WISE as five rows: preparation, the three phases and the review, each with the question it answers in plain words."""
    rows = [
        ("Preparation", "analysts and\nstakeholders", "What is the question, what is one case, and how are cases grouped?",
         "business requirements, the case, the slicing scheme"),
        ("Phase 1\nDefine the\nprocess norm", "analysts and\nstakeholders", "What does the company expect of a case, and how much does each expectation count for whom?",
         "constraints grouped into layers, their applicability conditions, views with weights"),
        ("Phase 2\nScore cases", "WISE", "How far is each case from what is expected?",
         "a deviation score from 0 to 1 per constraint, and a case deviation score per view"),
        ("Phase 3\nCompare and\nrank slices", "WISE", "In which groups of cases is the deviation larger than in the log as a whole, and for how many cases?",
         "slice mean, comparison reference, underperformance gap, Priority Index"),
        ("Review the\npriorities", "analysts and\nstakeholders", "What is behind a priority, and is it a problem?",
         "layer breakdown and drill-down to constraints, cases and events; if needed, a refined norm"),
    ]
    fig, ax = _canvas(W, 4.9)
    ymax = ax.get_ylim()[1]
    heads = [(0, "Step"), (19, "Who"), (32, "The question, in plain words"), (67.5, "What comes out (terms of the paper)")]
    for x, h in heads:
        ax.text(x + 1.0, ymax - 1.6, h, fontsize=9, fontweight="bold", va="center")
    ax.plot([0, 100], [ymax - 3.2, ymax - 3.2], color=MUTED, lw=0.8)
    rh = (ymax - 4.4) / len(rows)
    for k, (step, who, q, out) in enumerate(rows):
        y = ymax - 4.0 - (k + 1) * rh
        phase = step.startswith("Phase")
        _box(ax, 0, y + 0.6, 17.5, rh - 1.2, step, fc=NAVY if phase else SURFACE, ec=NAVY, colour=SURFACE if phase else NAVY, size=9, weight="bold", spacing=1.15)
        ax.text(20, y + rh / 2, who, fontsize=8.6, color=INK2, va="center", linespacing=1.15)
        _box(ax, 32, y + 0.6, 33.5, rh - 1.2, q, fc=PANEL, size=8.8, wrap=46, align="left", spacing=1.18)
        _box(ax, 67.5, y + 0.6, 32.5, rh - 1.2, out, fc=SURFACE, ec=OTHER, size=8.8, wrap=44, align="left", spacing=1.18)
        _arrow(ax, (65.5, y + rh / 2), (67.5, y + rh / 2), scale=8)
        if k < len(rows) - 1:
            _arrow(ax, (8.75, y + 0.6), (8.75, y - 0.6), colour=NAVY, lw=1.3, scale=9)
    y_first, y_last = ymax - 4.0 - 2 * rh + rh / 2, ymax - 4.0 - 5 * rh + rh / 2
    _title(ax, "How does WISE get from business requirements to a ranked list?",
           "The steps of WISE, from top to bottom. The column on the right says who carries out a step: analysts and stakeholders, or the computation of WISE.", pad=4)
    return fig


@_styled
def fig_scales(ramp, lag=(10, 30), balance=(0.05, 0.25), sing=(2, 3), marks=None):
    """How a measured deviation becomes a deviation score between 0 and 1, for the three graded constraint types.

    ramp(z, lo, hi) is the scale function of wise_story; lag, balance: (threshold, saturation point); sing: (allowed count, width).
    marks: {panel index: [(value, label)]} for example values."""
    marks = marks or {}
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.3))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.66, bottom=0.18, wspace=0.28)
    x = np.linspace(0, lag[1] * 1.3, 300)
    axes[0].plot(x, ramp(pd.Series(x), *lag), color=NAVY, lw=2.2)
    axes[0].set_xlabel("Days between the two events")
    axes[0].set_title("Lag: time between two events", pad=34)
    z = np.linspace(0, balance[1] * 1.4, 300)
    axes[1].plot(z * 100, ramp(pd.Series(z), *balance), color=NAVY, lw=2.2)
    axes[1].set_xlabel("Disagreement of two amounts (%)")
    axes[1].set_title("Balance: two amounts agree", pad=34)
    n = np.arange(0, sing[0] + sing[1] + 3)
    s = np.minimum(np.maximum(n - sing[0], 0) / sing[1], 1)
    axes[2].vlines(n, 0, s, color=NAVY, lw=2.2)
    axes[2].scatter(n, s, s=44, color=NAVY, zorder=3, edgecolor=SURFACE, lw=1)
    axes[2].set_xlabel("Occurrences of the activity")
    axes[2].set_title("Singularity: an activity is not repeated", pad=34)
    axes[2].set_xticks(n)
    spans = [(lag[0], lag[1], "d"), (balance[0] * 100, balance[1] * 100, "%"), (sing[0], sing[0] + sing[1], "")]
    for k, (ax, (lo, hi, unit)) in enumerate(zip(axes, spans)):
        ax.axvline(lo, color=INK2, lw=1.2, ls=(0, (6, 4)))
        ax.axvline(hi, color=INK2, lw=1.2, ls=(0, (6, 4)))
        ax.text(lo, 1.02, f"threshold\n{lo:g}{unit} ", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=8.3, color=INK2, linespacing=1.1)
        ax.text(hi, 1.02, f" saturation\n {hi:g}{unit}", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=8.3, color=INK2, linespacing=1.1)
        for v, label in marks.get(k, []):
            sc = float(np.asarray(ramp(pd.Series([v / (100 if k == 1 else 1)]), *(lag if k == 0 else balance)))[0]) if k < 2 else float(min(max(v - sing[0], 0) / sing[1], 1))
            ax.scatter(v, sc, s=70, facecolor=SURFACE, edgecolor=RED, lw=1.8, zorder=5)
            ax.annotate(label, (v, sc), (-9, 7), textcoords="offset points", fontsize=8.5, ha="right", va="bottom", linespacing=1.1, path_effects=HALO, zorder=6)
        ax.set_ylim(-0.05, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        _grid(ax, "y")
        _bare(ax, keep=("bottom", "left"))
    axes[0].set_ylabel("Deviation score")
    _title(axes[0], "How does a measured deviation become a number between 0 and 1?",
           "The scales of the three graded constraint types, with the settings of the small example. Up to the threshold the score is 0; from the saturation point on it is 1.\n"
           "Red rings mark the items of the example.", pad=64)
    return fig


@_styled
def fig_toy_item(events, rows, title, sub, note=None):
    """One item of the small example. Left: its events on a time axis. Right: every constraint with its state and deviation score.

    events: [(day, label, family)]; rows: [(id, text, measured, state, score or None)]."""
    fig = plt.figure(figsize=(W, 0.36 * len(rows) + 1.75))
    a = fig.add_axes([0.03, 0.2, 0.36, 0.5])
    days = [e[0] for e in events]
    a.plot([min(days) - 1, max(days) + 1], [0, 0], color=MUTED, lw=1.2, zorder=1)
    for k, (d, label, fam) in enumerate(events):
        colour, marker = FAMILY_STYLE[fam]
        a.scatter(d, 0, s=95, marker=marker, color=colour, edgecolor=SURFACE, lw=1.2, zorder=3)
        up = k % 2 == 0
        a.annotate(f"{label}\nday {d:g}", (d, 0), (0, 15 if up else -15), textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=8.5, linespacing=1.15)
    a.set_ylim(-1, 1)
    a.set_xlim(min(days) - 3, max(days) + 3)
    a.axis("off")
    a.text(0.0, 1.18, "Events of the item", transform=a.transAxes, fontsize=10, fontweight="bold")
    if note:
        a.text(0.5, -0.32, note, transform=a.transAxes, fontsize=8.6, color=INK2, ha="center", va="top", linespacing=1.2)
    b = fig.add_axes([0.44, 0.02, 0.56, 0.84])
    b.set_xlim(0, 100)
    b.set_ylim(0, len(rows) + 1.2)
    b.axis("off")
    heads = [(0, "Constraint", "left"), (44, "Measured on the item", "left"), (72, "State", "left"), (100, "Deviation\nscore", "right")]
    for x, h, ha in heads:
        b.text(x, len(rows) + 0.55, h, fontsize=8.8, fontweight="bold", ha=ha, va="center", linespacing=1.05)
    b.plot([0, 100], [len(rows) + 0.05, len(rows) + 0.05], color=MUTED, lw=0.8)
    for k, (cid, text, measured, state, score) in enumerate(rows):
        y = len(rows) - k - 0.5
        if k % 2 == 0:
            b.add_patch(Rectangle((-1, y - 0.5), 102, 1, fc=PANEL, ec="none"))
        b.text(0, y, cid, fontsize=8.8, fontweight="bold", va="center")
        b.text(6.5, y, text, fontsize=8.6, va="center")
        b.text(44, y, measured, fontsize=8.6, va="center", color=INK2)
        evaluated = score is not None
        b.text(72, y, state, fontsize=8.6, va="center", color=INK if evaluated else INK2)
        if evaluated:
            b.scatter(90.5, y, s=60, marker="X" if score > 0 else "o", color=RED if score > 0 else GREEN, zorder=3)
            b.text(100, y, f"{score:.2f}", fontsize=9.3, fontweight="bold" if score > 0 else "normal", ha="right", va="center")
        else:
            b.scatter(90.5, y, s=50, marker="o", facecolor=SURFACE, edgecolor=MUTED, lw=1.2, zorder=3)
            b.text(100, y, "none", fontsize=8.6, color=INK2, ha="right", va="center")
    _title(b, title, sub, pad=6)
    return fig


@_styled
def fig_view_bars(items, views, weights, scores, layer_of, layer_colours, title, sub, xmax=None):
    """Case deviation score of a few items under several views, as stacked bars of the layer contributions.

    weights: {view: {constraint: renormalised weight}}; scores: {item: {constraint: deviation score}}."""
    fig, axes = plt.subplots(1, len(views), figsize=(W, 0.62 * len(items) + 1.9), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.6, bottom=0.22, wspace=0.12)
    layers = list(layer_colours)
    y = np.arange(len(items))[::-1]
    top = 0
    for ax, v in zip(np.atleast_1d(axes), views):
        left = np.zeros(len(items))
        for layer in layers:
            part = np.array([sum(weights[v][c] * scores[i].get(c, 0) for c in weights[v] if layer_of[c] == layer) for i in items])
            ax.barh(y, part, left=left, height=0.5, color=layer_colours[layer], edgecolor=SURFACE, lw=1.5)
            for yi, l, p in zip(y, left, part):
                if p > 0.06:
                    ax.text(l + p / 2, yi, f"{p:.4f}".rstrip("0").rstrip("."), ha="center", va="center", fontsize=8.3, color=_ink_on(layer_colours[layer]))
            left += part
        for yi, t in zip(y, left):
            ax.text(t + 0.012, yi, f"{t:.4f}", va="center", fontsize=9.3, fontweight="bold")
        top = max(top, left.max())
        ax.set_title(f"{v} view", pad=8)
        ax.set_xlabel("Case deviation score")
        _grid(ax, "x")
        _bare(ax)
    for ax in np.atleast_1d(axes):
        ax.set_xlim(0, xmax or top * 1.25)
    np.atleast_1d(axes)[0].set_yticks(y, items)
    _legend_patches(np.atleast_1d(axes)[0], [(l, c) for l, c in layer_colours.items()], bbox_to_anchor=(-0.12, 1.16), columnspacing=1.2)
    _title(np.atleast_1d(axes)[0], title, sub, pad=50)
    return fig


@_styled
def fig_slice_by_hand(scores, group, title, sub, order=None, digits=4, labels=True, xlabel="Case deviation score", xmax=None, reference=None, n_all=None):
    """Every scored case of a few slices as a dot, with the slice mean, the comparison reference, the gap and the Priority Index.

    scores: Series (case label -> case deviation score); group: Series (case label -> slice)."""
    s = pd.Series(scores, dtype=float)
    g = pd.Series(group).reindex(s.index)
    ref = s.mean() if reference is None else reference
    n_all = len(s) if n_all is None else n_all
    order = order or list(g.unique())
    fig, ax = plt.subplots(figsize=(W, 0.95 * len(order) + 1.75))
    fig.subplots_adjust(left=0.13, right=0.69, top=0.66, bottom=0.24)
    for k, name in enumerate(order[::-1]):
        v = s[g == name]
        mu, gap = v.mean(), v.mean() - ref
        jitter = np.zeros(len(v))
        if not labels:      # spread cases that share a score vertically, so that every case stays visible
            rank = v.round(4).groupby(v.round(4)).cumcount()
            size = v.round(4).groupby(v.round(4)).transform('size')
            jitter = ((rank - (size - 1) / 2) * min(0.085, 0.56 / max(size.max(), 1))).to_numpy()
        ax.scatter(v, k + jitter, s=64, color=OTHER, edgecolor=SURFACE, lw=1, zorder=3)
        if labels:
            for lab, x in v.items():
                ax.text(x, k + 0.21, str(lab), ha="center", va="bottom", fontsize=8.6)
        ax.plot([mu, mu], [k - 0.3, k + 0.3], color=NAVY, lw=3, zorder=4, solid_capstyle="round")
        ax.annotate("", (mu, k - 0.36), (ref, k - 0.36), arrowprops=dict(arrowstyle="<|-|>", color=RED if gap > 0 else BLUE, lw=1.3, shrinkA=0, shrinkB=0, mutation_scale=8))
        pi = len(v) * max(gap, 0)
        ax.text(1.03, k + 0.16, f"mean {mu:.{digits}f},  gap {gap:+.{digits}f}", transform=ax.get_yaxis_transform(), fontsize=9, va="center")
        ax.text(1.03, k - 0.2, f"Priority Index = {len(v)} \u00d7 {max(gap, 0):.{digits + 1}f} = {pi:.{digits}f}" if gap > 0 else "below the reference: Priority Index 0",
                transform=ax.get_yaxis_transform(), fontsize=9, va="center", fontweight="bold" if gap > 0 else "normal", color=INK if gap > 0 else INK2)
    _refline(ax, ref, f"comparison reference {ref:.{digits}f}\n(mean of all {_num(n_all)} scored cases)", y=1.02, ha="center")
    ax.set_yticks(range(len(order)), [f"{n}\n{int((g == n).sum())} scored cases" for n in order[::-1]], linespacing=1.15)
    ax.set_ylim(-0.75, len(order) - 0.35)
    ax.set_xlim(-0.03, xmax or max(1.0, s.max() * 1.08))
    ax.set_xlabel(xlabel)
    ax.scatter([], [], s=64, color=OTHER, label="one scored case")
    ax.plot([], [], color=NAVY, lw=3, label="mean of the slice")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=2, columnspacing=1.5, handletextpad=0.5)
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=46)
    return fig


@_styled
def fig_iso_priority(points, levels=(1, 5, 10, 33.6, 100), xmax=0.42, ymax=1500):
    """Lines of equal Priority Index over gap (horizontal) and number of scored cases (vertical, logarithmic).

    points: [(label, gap, scored cases)]."""
    fig, ax = plt.subplots(figsize=(W, 4.1))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.8, bottom=0.14)
    g = np.linspace(0.002, xmax, 400)
    for lv in levels:
        n = lv / g
        ax.plot(g, n, color=OTHER, lw=1.1, zorder=1)
        gx = min(0.255, lv / 5.4)
        ax.text(gx, lv / gx, f" {lv:g} ", fontsize=8.5, color=INK2, ha="center", va="center", bbox=dict(fc=SURFACE, ec="none", pad=0.6), zorder=2)
    ax.axvspan(-0.12, 0, color=PANEL, lw=0, zorder=0)
    ax.axvline(0, color=INK2, lw=1.3, ls=(0, (6, 4)))
    ax.text(-0.004, 4.6, "comparison reference", rotation=90, ha="right", va="bottom", fontsize=8.5, color=INK2)
    for label, gap, n in points:
        pi = n * max(gap, 0)
        ax.scatter(gap, n, s=40 + 9 * pi, color=NAVY if pi > 0 else OTHER, edgecolor=SURFACE, lw=1.2, zorder=4, alpha=0.92)
        if gap > 0:
            ax.annotate(f"{label}\n{n} \u00d7 {gap:.2f} = {pi:g}", (gap, n), (9 + 0.5 * np.sqrt(40 + 9 * pi), 0), textcoords="offset points", fontsize=8.8, va="center", linespacing=1.2,
                        bbox=dict(fc=SURFACE, ec="none", pad=1.0, alpha=0.85))
        else:
            ax.annotate(f"{textwrap.fill(label, 20)}\nPriority Index 0", (gap, n), (0, -10), textcoords="offset points", fontsize=8.8, ha="center", va="top", linespacing=1.2)
    ax.set_yscale("log")
    ax.set_ylim(4, ymax)
    ax.set_xlim(-0.12, xmax)
    ax.set_yticks([5, 10, 20, 50, 100, 200, 500, 1000], ["5", "10", "20", "50", "100", "200", "500", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Underperformance gap: mean case deviation score of the slice minus the comparison reference")
    ax.set_ylabel("Scored cases in the slice (logarithmic axis)")
    _grid(ax, "both")
    _bare(ax, keep=("bottom", "left"))
    _title(ax, "Why can a large slice with a small gap rank above a small slice with a large gap?",
           "Each grey line connects all combinations of gap and number of scored cases that give the same Priority Index (the number on the line).\n"
           "The area of a dot grows with its Priority Index.", pad=22)
    return fig


@_styled
def fig_slice_sizes(cases):
    """Number of items per slice: spend area (rows) by flow type (columns)."""
    spend = cases.spend.fillna("(missing spend area)")
    t = pd.crosstab(spend, cases.flow).reindex(columns=FLOWS, fill_value=0)
    t = t.loc[t.sum(axis=1).sort_values(ascending=False).index]
    M = t.to_numpy().astype(float)
    fig, ax = plt.subplots(figsize=(W, 0.285 * len(t) + 1.25))
    fig.subplots_adjust(left=0.24, right=0.9, top=0.86, bottom=0.02)
    _heat(ax, M, [f"{k}  ({_num(v)})" for k, v in t.sum(axis=1).items()], [f"{FLOW_HEAD[f]}\n({_num(v)})" for f, v in t.sum(axis=0).items()],
          log=True, fmt=lambda v: _num(v) if v else "", label="Items in the slice (logarithmic colour scale)", size=8.6, shrink=0.75)
    n_slices = int((M > 0).sum())
    _title(ax, "How large are the slices?",
           f"Number of items per spend area (rows, with totals) and flow type (columns, with totals). Each filled cell is one slice: {n_slices} in all. Rows are ordered by their total.", pad=40)
    return fig


# ---------------------------------------------------------------------------------------------- the process norm and its review
STATE_NAME = ["does not apply", "applies, data needed missing", "evaluated, no deviation", "evaluated, deviation"]
STATE_COLOUR = [GRID, OTHER, LIGHT, RED]
LAYER_COLOUR = {"Flow": NAVY, "Value": BLUE, "Timeliness": AMBER, "Rework": GREEN, "Invoice rework": GREEN}
SLICE_COLOUR = {"Logistics | DF1": NAVY, "Packaging | DF2": AMBER, "Trading & End Products | DF2": BLUE}
SLICE_MARK = {"Logistics | DF1": "s", "Packaging | DF2": "D", "Trading & End Products | DF2": "o"}      # outline shapes that go with the slice colours


def state_codes(A):
    """State of every constraint on every case: 0 does not apply, 1 applies but the data needed are missing, 2 evaluated without a deviation, 3 evaluated with a deviation."""
    return np.where(~A.S, 0, np.where(~A.E, 1, np.where(A.NU > 0, 3, 2)))


def state_table(A):
    """Number of cases in each of the four states, per constraint."""
    codes = state_codes(A)
    t = pd.DataFrame({name: (codes == k).sum(axis=0) for k, name in enumerate(STATE_NAME)}, index=A.names)
    t.insert(0, "layer", A.lay)
    t["rate"] = t["evaluated, deviation"] / (t["evaluated, no deviation"] + t["evaluated, deviation"]).clip(lower=1)
    return t


def rate(A, cid, mask):
    """(cases with a deviation, evaluated cases, share) for one constraint among the cases in `mask`."""
    j = A.names.index(cid)
    e = A.E[:, j] & np.asarray(mask)
    v = int((A.NU[e, j] > 0).sum())
    return v, int(e.sum()), (v / e.sum() if e.sum() else np.nan)


@_styled
def fig_applicability(A, flow):
    """Per constraint and flow type: share of the items to which the constraint applies, and share for which it is also evaluated."""
    flow = np.asarray(flow)
    S = np.array([[A.S[flow == f, k].mean() * 100 for f in FLOWS] for k in range(len(A.names))])
    E = np.array([[A.E[flow == f, k].mean() * 100 for f in FLOWS] for k in range(len(A.names))])
    fig, axes = plt.subplots(1, 2, figsize=(W, 0.3 * len(A.names) + 1.75), gridspec_kw=dict(wspace=0.08, width_ratios=[1, 1.2]))
    fig.subplots_adjust(left=0.325, right=0.95, top=0.72, bottom=0.03)
    labels = [_cname(c, A.names) for c in A.names]
    fmt = lambda v: f"{v:.0f}%" if v >= 0.5 else ""
    _heat(axes[0], S, labels, [FLOW_HEAD[f] for f in FLOWS], vmax=125, fmt=fmt, cbar=False, size=8.6)
    _layer_names(axes[0], A.lay, list(range(len(labels))))
    cb = _heat(axes[1], E, [""] * len(labels), [FLOW_HEAD[f] for f in FLOWS], vmax=125, fmt=fmt, label="Share of the items of the flow type (%)", size=8.6, ticks=[0, 25, 50, 75, 100], shrink=0.8, pad=0.03)
    cb.ax.set_ylim(0, 100)
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    axes[0].set_title("The constraint applies", pad=26)
    axes[1].set_title("It applies and is evaluated", pad=26)
    edges = np.flatnonzero(A.lay[1:] != A.lay[:-1]) + 0.5
    for ax in axes:
        for e in edges:
            ax.axhline(e, color=INK2, lw=0.9)
    _title(axes[0], "To which items does each constraint apply, and for which can it be evaluated?",
           "Rows: the constraints, grouped by layer (lines). Columns: the flow types. Left: share of the items of a flow type to which the constraint applies.\n"
           "Right: share for which the data needed are also available. Empty cell: the constraint does not apply to this flow type.", pad=52)
    return fig


@_styled
def fig_states(A, title, sub):
    """Per constraint: the number of items in each of the four states."""
    t = state_table(A)
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.3 * len(t) + 1.55))
    fig.subplots_adjust(left=0.325, right=0.83, top=0.76, bottom=0.14)
    left = np.zeros(len(t))
    for name, colour in zip(STATE_NAME, STATE_COLOUR):
        ax.barh(y, t[name].to_numpy(), left=left, height=0.64, color=colour, edgecolor=SURFACE, lw=1.2, hatch="////" if name == STATE_NAME[1] else None)
        left = left + t[name].to_numpy()
    for yi, (cid, r) in zip(y, t.iterrows()):
        ax.text(1.012, yi, f"{_num(r['evaluated, deviation'])}", transform=ax.get_yaxis_transform(), fontsize=8.8, va="center", ha="left", fontweight="bold")
        ax.text(1.115, yi, f"{r['rate']:.1%}", transform=ax.get_yaxis_transform(), fontsize=8.8, va="center", ha="left", color=INK2)
    ax.text(1.012, len(t) - 0.35, "with a\ndeviation", transform=ax.get_yaxis_transform(), fontsize=8.3, color=INK2, va="bottom", linespacing=1.05)
    ax.text(1.115, len(t) - 0.35, "share of\nevaluated", transform=ax.get_yaxis_transform(), fontsize=8.3, color=INK2, va="bottom", linespacing=1.05)
    ax.set_yticks(y, [_cname(c, t.index) for c in t.index])
    _layer_names(ax, A.lay, list(y))
    ax.set_xlim(0, left.max())
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: _num(v))
    ax.set_xlabel("Items")
    edges = np.flatnonzero(A.lay[1:] != A.lay[:-1])
    for e in edges:
        ax.axhline(len(t) - 1.5 - e, color=INK2, lw=0.8, xmin=-0.42, clip_on=False)
    _legend_patches(ax, [(n, c, "////", SURFACE) if n == STATE_NAME[1] else (n, c) for n, c in zip(STATE_NAME, STATE_COLOUR)], bbox_to_anchor=(-0.42, 1.0), columnspacing=1.1)
    _bare(ax)
    _title(ax, title, sub, pad=28)
    return fig


def _constraint_table(b, rows):
    """Table of constraints with what was measured, the state and the deviation score, drawn into the axes b."""
    b.set_xlim(0, 100)
    b.set_ylim(0, len(rows) + 1.2)
    b.axis("off")
    heads = [(0, "Constraint", "left"), (44, "Measured on the item", "left"), (72, "State", "left"), (100, "Deviation\nscore", "right")]
    for x, h, ha in heads:
        b.text(x, len(rows) + 0.55, h, fontsize=8.8, fontweight="bold", ha=ha, va="center", linespacing=1.05)
    b.plot([0, 100], [len(rows) + 0.05, len(rows) + 0.05], color=MUTED, lw=0.8)
    for k, (cid, text, measured, state, score) in enumerate(rows):
        y = len(rows) - k - 0.5
        if k % 2 == 0:
            b.add_patch(Rectangle((-1, y - 0.5), 102, 1, fc=PANEL, ec="none"))
        b.text(0, y, cid, fontsize=8.8, fontweight="bold", va="center")
        b.text(5.5, y, text, fontsize=8.6, va="center")
        b.text(44, y, measured, fontsize=8.6, va="center", color=INK2)
        evaluated = score is not None
        b.text(72, y, state, fontsize=8.6, va="center", color=INK if evaluated else INK2)
        if evaluated:
            b.scatter(91.5, y, s=60, marker="X" if score > 0 else "o", color=RED if score > 0 else GREEN, zorder=3)
            b.text(100, y, f"{score:.2f}", fontsize=9.3, fontweight="bold" if score > 0 else "normal", ha="right", va="center")
        else:
            b.scatter(91.5, y, s=50, marker="o", facecolor=SURFACE, edgecolor=MUTED, lw=1.2, zorder=3)
            b.text(100, y, "none", fontsize=8.6, color=INK2, ha="right", va="center")


def item_rows(A, F, case, text=None, measured=None):
    """Rows for the constraint table of one real item: (id, text, measured, state, deviation score or None)."""
    i = F.idx.get_loc(case)
    text, measured = text or {}, measured or {}
    rows = []
    for k, c in enumerate(A.names):
        state = "does not apply" if not A.S[i, k] else ("data needed missing" if not A.E[i, k] else "evaluated")
        rows.append((c, text.get(c, _cname(c, A.names)[4:]), measured.get(c, "") if A.S[i, k] else "", state, float(A.NU[i, k]) if A.E[i, k] else None))
    return rows


@_styled
def fig_item_card(events, rows, title, sub, end=None, head="Events of the item", foot=None):
    """One real item. Left: its events from top to bottom with date and value. Right: every constraint with its state and deviation score.

    events: DataFrame with ts, act and val."""
    n = max(len(events) + (1 if end is not None else 0), 1)
    fig = plt.figure(figsize=(W, max(0.36 * len(rows), 0.33 * n) + 1.65))
    a = fig.add_axes([0.0, 0.02, 0.4, 0.84])
    a.set_xlim(0, 100)
    a.set_ylim(0, len(rows) + 1.2)
    a.axis("off")
    a.text(0, len(rows) + 0.55, head, fontsize=8.8, fontweight="bold", va="center")
    a.text(100, len(rows) + 0.55, "Value (rescaled EUR)", fontsize=8.8, fontweight="bold", va="center", ha="right")
    a.plot([0, 100], [len(rows) + 0.05, len(rows) + 0.05], color=MUTED, lw=0.8)
    step = min(len(rows) / n, 1.15)
    ys = [len(rows) - (k + 0.5) * step for k in range(n)]
    a.plot([4, 4], [ys[-1], ys[0]], color=OTHER, lw=1.6, zorder=1)
    t0 = events.ts.iloc[0]
    for y, (_, r) in zip(ys, events.iterrows()):
        colour, marker = FAMILY_STYLE[family_of(r.act)]
        a.scatter(4, y, s=70, marker=marker, color=colour, edgecolor=SURFACE, lw=1, zorder=3)
        a.text(9, y, f"{r.ts:%d %b %Y}", fontsize=8.6, va="center", color=INK2)
        a.text(31, y, r.act, fontsize=8.6, va="center")
        a.text(100, y, _num(r.val), fontsize=8.6, va="center", ha="right", color=INK2)
    if end is not None:
        a.scatter(4, ys[-1], s=60, marker="|", color=INK2, zorder=3, lw=1.6)
        a.text(9, ys[-1], f"{end:%d %b %Y}", fontsize=8.6, va="center", color=INK2)
        a.text(31, ys[-1], f"end of the log, {(end - events.ts.iloc[-1]).days} days after the last event", fontsize=8.6, va="center", color=INK2, style="italic")
    if foot:
        a.text(0, ys[-1] - step * 0.9, foot, fontsize=8.6, color=INK2, va="top", linespacing=1.25)
    b = fig.add_axes([0.44, 0.02, 0.56, 0.84])
    _constraint_table(b, rows)
    _title(b, title, sub, pad=6)
    return fig


def rank_table(tables, top=None):
    """Rank of every slice under every view (1 = largest Priority Index). Slices at or below the reference get no rank."""
    r = pd.DataFrame({v: t.PI.where(t.PI > 0).rank(ascending=False, method="first") for v, t in tables.items()})
    return r


@_styled
def fig_bump(ranks, title, sub, top=8, highlight=None, heads=None, groups=None, height=None, name_mid=3):
    """Bump chart: the rank of each slice (rows of `ranks`) under each view (columns). Rank 1 is at the top.

    Slices without a rank (at or below the comparison reference) or with a rank beyond `top` are drawn in the band at the bottom.
    groups: [(first column, last column, name)] puts a name above neighbouring columns and a gap between groups."""
    highlight = highlight or SLICE_COLOUR
    cols = list(ranks.columns)
    x = np.arange(len(cols), dtype=float)
    for a, b, _ in (groups or [])[1:]:
        x[a:] += 0.35
    shown = [s for s in ranks.index if (ranks.loc[s] <= top).any() or s in highlight]
    order = sorted(shown, key=lambda s: (s not in highlight))
    followed = [s for s in highlight if s in shown]
    low = top + 1.3                                          # row of the slices that are not followed
    band_y = {s: low + 0.55 * (j + 1) for j, s in enumerate(followed)}                           # each followed slice has a row of its own beneath it
    foot = low + 0.55 * len(followed) + 0.45
    fig, ax = plt.subplots(figsize=(W, height or (0.36 * top + 2.3 + 0.2 * len(followed))))
    fig.subplots_adjust(left=0.235, right=0.765, top=0.74, bottom=0.03)
    ax.axhspan(top + 0.75, foot, color=PANEL, lw=0, zorder=0)
    ax.text(x[0] - 0.16, (top + 0.75 + foot) / 2, f"below rank {top}, or at or\nbelow the reference", fontsize=8.3, color=INK2, va="center", ha="right", linespacing=1.1, clip_on=False)
    slots = {}
    for s in order[::-1]:
        y = ranks.loc[s].to_numpy(dtype=float)
        on = np.isfinite(y) & (y <= top)
        yy = np.where(on, y, band_y.get(s, low))
        strong = s in highlight
        colour = highlight.get(s, OTHER)
        ax.plot(x, yy, color=colour, lw=2.6 if strong else 0.9, zorder=4 if strong else 2, solid_capstyle="round", alpha=1 if strong else 0.75)
        ax.scatter(x[on], yy[on], s=74 if strong else 30, color=colour, edgecolor=SURFACE, lw=1.2, zorder=5 if strong else 3)
        if strong:
            ax.scatter(x[~on], yy[~on], s=40, color=colour, edgecolor=SURFACE, lw=1.0, zorder=5, marker="s")
            for xi, yi in zip(x[on], yy[on]):
                ax.text(xi, yi, f"{yi:.0f}", ha="center", va="center", fontsize=6.8, color=SURFACE, fontweight="bold", zorder=6)
            if not on[-1]:
                ax.text(x[-1] + 0.16, band_y[s], nice(s), ha="left", va="center", fontsize=8.8, fontweight="bold", clip_on=False)
        for side, xi, ha in ((0, x[0] - 0.16, "right"), (-1, x[-1] + 0.16, "left")):
            if on[side] and (side, yy[side]) not in slots:
                slots[(side, yy[side])] = s
                text = f"{nice(s)}   {yy[side]:.0f}" if side == 0 else f"{yy[side]:.0f}   {nice(s)}"
                ax.text(xi, yy[side], text, ha=ha, va="center", fontsize=8.8, fontweight="bold" if strong else "normal", color=INK if strong else INK2, clip_on=False)
    named = set(slots.values()) | set(highlight)
    for s in order:                                          # a slice that holds a high rank only under a view in the middle is named there
        y = ranks.loc[s].to_numpy(dtype=float)
        mid = [k for k in range(1, len(cols) - 1) if np.isfinite(y[k]) and y[k] <= name_mid]
        if s not in named and mid:
            k = mid[0]
            above = k % 2 == 0                                   # names in neighbouring columns alternate above and below their dot
            ax.text(x[k], y[k] - 0.3 if above else y[k] + 0.3, f"{y[k]:.0f}  {nice(s)}", ha="center", va="bottom" if above else "top", fontsize=7.4, color=INK2, zorder=7, path_effects=HALO)
    ax.set_xticks(x, heads or [c.replace(" ", "\n") if len(c) > 10 else c for c in cols])
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.set_ylim(foot + 0.05, 0.4)
    ax.set_xlim(x[0] - 0.25, x[-1] + 0.25)
    ax.tick_params(axis="x", length=0)
    for xi in x:
        ax.axvline(xi, color=GRID, lw=0.8, zorder=1)
    for s in ax.spines.values():
        s.set_visible(False)
    pad = 34
    if groups:
        tr = ax.get_xaxis_transform()
        for a, b, name in groups:
            ax.plot([x[a] - 0.2, x[b] + 0.2], [1.13, 1.13], color=MUTED, lw=0.7, transform=tr, clip_on=False)
            ax.text((x[a] + x[b]) / 2, 1.145, name, transform=tr, ha="center", va="bottom", fontsize=8.8, color=INK2)
        pad = 60
    _title(ax, title, sub, pad=pad)
    return fig


def document_mix(docs, F, recent, n=20):
    """For the n purchasing documents at the top of the ranking `docs`: number of items and the shares that are deleted, recently created, or neither."""
    d = pd.DataFrame({"po": F.cases.po.to_numpy(), "deleted": np.asarray(F.deleted), "recent": np.asarray(recent) & ~np.asarray(F.deleted)})
    g = d.groupby("po").agg(items=("deleted", "size"), deleted=("deleted", "mean"), recent=("recent", "mean")).reindex(docs.head(n).index)
    g["remaining"] = 1 - g.deleted - g.recent
    g["Priority Index"] = docs.PI.head(n).to_numpy()
    return g


def measured_first(F, case):
    """What the constraints of the first norm measure on one item, as short texts for the constraint table."""
    d = lambda t: "none" if pd.isna(t) else f"{t:%d %b}"
    v = lambda x: "none" if pd.isna(x) else _num(x)
    g = lambda s: s[case]
    return {"A1": f"{int(g(F.n_gr))} recorded", "A2": f"{int(g(F.n_ir))} recorded", "A3": f"{int(g(F.n_clr))} clearing" + ("s" if g(F.n_clr) != 1 else ""),
            "A4": f"receipt {d(g(F.t_gr))}", "A5": f"receipt {d(g(F.t_gr))},\nclearing {d(g(F.t_clr))}", "A6": "",
            "B1": f"{v(g(F.v_gr))} and {v(g(F.v_ir))}", "B2": f"{v(g(F.v_ir))} and {v(g(F.v_cre))}", "B3": "", "B4": f"{v(g(F.v_clr))} and {v(g(F.v_ir))}",
            "C1": f"{int(g(F.n_canc))} cancellation" + ("s" if g(F.n_canc) != 1 else ""), "C2": f"{int(g(F.n_memo))} corrections"}


def measured_refined(F, case):
    """What the constraints of the refined norm measure on one item."""
    m = measured_first(F, case)
    g = lambda s: s[case]
    days = g(F.days)
    m.update({"B1": m["B1"] if not pd.isna(g(F.v_ir)) else "no invoice amount", "T1": "no clearing interval" if pd.isna(days) else f"{days:.0f} days",
              "C3": f"{int(g(F.n_edit))} changes", "C4": f"{int(g(F.n_rev))} cancelled"})
    return m


@_styled
def fig_leading_documents(g, flagged):
    """One row per leading purchasing document: the shares of its items that are deleted, recently created, or neither."""
    y = np.arange(len(g))[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.27 * len(g) + 1.5))
    fig.subplots_adjust(left=0.2, right=0.8, top=0.8, bottom=0.11)
    parts = [("deleted", "deleted items", OTHER, None), ("recent", "other items created from September 2018", GRID, "////"), ("remaining", "earlier non-deleted items", NAVY, None)]
    left = np.zeros(len(g))
    for col, label, colour, hatch in parts:
        ax.barh(y, g[col].to_numpy() * 100, left=left, height=0.66, color=colour, edgecolor=SURFACE if hatch is None else MUTED, lw=1.0 if hatch is None else 0.4, hatch=hatch)
        left = left + g[col].to_numpy() * 100
    for yi, (po, r), f in zip(y, g.iterrows(), flagged):
        ax.text(1.02, yi, f"{int(r['items'])} items" if r["items"] > 1 else "1 item", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center", color=INK2)
        majority = "mostly deleted" if r.deleted > .5 else "mostly recent"
        ax.text(1.14, yi, majority if f else "", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center")
    ax.set_yticks(y, [f"{k + 1}.  {po}" for k, po in enumerate(g.index)], fontsize=8.6)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(g) - 0.3)
    ax.set_xlabel("Share of the items of the document (%)")
    _legend_patches(ax, [(l, c) if h is None else (l, c, h) for _, l, c, h in parts], bbox_to_anchor=(-0.25, 1.0))
    _bare(ax)
    _title(ax, "What would a reviewer find in the twenty leading documents?",
           "First norm, equal layer weights. Each row shows all items of one purchasing document in rank order.\n"
           f"{int((g.deleted > .5).sum())} documents have a majority of deleted items. In {int(np.sum(flagged & (g.deleted.to_numpy() <= .5)))} others, most items were created from September 2018 onwards.", pad=28)
    return fig


def month_rates(A, month, min_n=30):
    """Per constraint (rows) and creation month of 2018 (columns): share of evaluated cases with a deviation in %, and share of applicable cases that are evaluated."""
    month = np.asarray(month)
    months = [f"2018-{m:02d}" for m in range(1, 13)]
    R = np.full((len(A.names), 12), np.nan)
    Ev = np.full((len(A.names), 12), np.nan)
    for j in range(len(A.names)):
        for k, m in enumerate(months):
            inm = month == m
            e, s = A.E[inm, j], A.S[inm, j]
            if s.sum():
                Ev[j, k] = e.sum() / s.sum()
            if e.sum() >= min_n:
                R[j, k] = (A.NU[inm, j][e] > 0).mean() * 100
    return pd.DataFrame(R, index=A.names, columns=months), pd.DataFrame(Ev, index=A.names, columns=months)


@_styled
def fig_month_constraint(R, Ev, lay, title, sub, held=0.5, vmax=100, band=None):
    """Heat map of the rate per constraint and creation month. Cells in which less than `held` of the applicable cases are evaluated are hatched."""
    from matplotlib.colors import PowerNorm
    M = R.to_numpy()
    fig, ax = plt.subplots(figsize=(W, 0.33 * len(R) + 1.75))
    fig.subplots_adjust(left=0.295, right=0.98, top=0.74, bottom=0.03)
    norm = PowerNorm(0.5, vmin=0, vmax=vmax)
    im = ax.imshow(M, cmap=SEQ_RED, norm=norm, aspect="auto", interpolation="nearest")
    blocked = Ev.to_numpy() < held
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if blocked[i, j] or not np.isfinite(v):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=PANEL, ec=OTHER, lw=0, hatch="////" if blocked[i, j] else None, zorder=2))
                if np.isfinite(v) and not blocked[i, j]:
                    pass
                continue
            ax.text(j, i, f"{v:.1f}" if v < 9.95 else f"{v:.0f}", ha="center", va="center", fontsize=8.5, color=_ink_on(SEQ_RED(norm(v))), zorder=3)
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticks(range(12), names)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(R)), [_cname(c, R.index) for c in R.index])
    _layer_names(ax, lay, list(range(len(R))))
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for e in np.arange(0.5, 11, 1):
        ax.axvline(e, color=SURFACE, lw=2, zorder=4)
    for e in np.arange(0.5, len(R) - 1, 1):
        ax.axhline(e, color=SURFACE, lw=2, zorder=4)
    for e in np.flatnonzero(np.asarray(lay)[1:] != np.asarray(lay)[:-1]) + 0.5:
        ax.axhline(e, color=INK2, lw=0.9, zorder=5)
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.015, aspect=22, ticks=[0, 1, 5, 10, 25, 50, 100])
    cb.set_label("Evaluated cases with a deviation (%)", fontsize=9, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, length=2, color=MUTED)
    ax.set_xlabel("Month of 2018 in which the item was created", labelpad=8)
    ax.xaxis.set_label_position("top")
    _title(ax, title, sub, pad=50)
    return fig


@_styled
def fig_deleted(rows, comp):
    """Left: share of items without a step, deleted items against all other items. Right: the first-norm deviations by kind of item.

    rows: [(label, share among deleted, share among others, n deleted, n others)]; comp: [(label, {'deleted': n, 'recent': n, 'remaining': n})]."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.75))
    fig.subplots_adjust(left=0.19, right=0.985, top=0.6, bottom=0.17)
    y = np.arange(len(rows))[::-1]
    for yi, (label, d, o, nd, no) in zip(y, rows):
        a.plot([o * 100, d * 100], [yi, yi], color=NAVY, lw=2.2, solid_capstyle="round", zorder=2)
        a.scatter(o * 100, yi, s=46, facecolor=SURFACE, edgecolor=INK2, lw=1.2, zorder=3)
        a.scatter(d * 100, yi, s=52, color=NAVY, edgecolor=SURFACE, lw=1, zorder=4)
        hi_, lo_ = max(d, o) * 100, min(d, o) * 100
        a.text(hi_ + 3, yi, f"{max(d, o):.1%}", va="center", ha="left", fontsize=8.8, fontweight="bold" if d >= o else "normal", color=INK if d >= o else INK2)
        a.text(lo_ - 3, yi, f"{min(d, o):.1%}", va="center", ha="right", fontsize=8.8, fontweight="bold" if d < o else "normal", color=INK if d < o else INK2)
    a.set_yticks(y, [r[0] for r in rows], linespacing=1.1)
    a.set_ylim(-0.6, len(rows) - 0.25)
    a.set_xlim(-16, 120)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("Share of the items (%)")
    a.set_title("Deleted items lack the steps", pad=30)
    _legend_marks(a, [("deleted items", NAVY, "o"), ("all other items", SURFACE, "o")], bbox_to_anchor=(-0.02, 1.0))
    _grid(a, "x")
    _bare(a)
    parts = [("deleted", "deleted", OTHER, None), ("recent", "created from Sept 2018", GRID, "////"), ("remaining", "all other items", NAVY, None)]
    yb = np.arange(len(comp))[::-1]
    for yi, (label, d) in zip(yb, comp):
        left = 0
        for k, _, colour, hatch in parts:
            b.barh(yi, d[k], left=left, height=0.5, color=colour, edgecolor=SURFACE if hatch is None else MUTED, lw=1.5 if hatch is None else 0.4, hatch=hatch)
            if d[k] > 4500 and k != "remaining":
                b.text(left + d[k] / 2, yi, _num(d[k]), ha="center", va="center", fontsize=8.6, color=_ink_on(colour),
                       bbox=dict(fc=colour, ec="none", pad=1.0) if hatch else None)
            left += d[k]
        b.text(left * 1.015, yi, f"{_num(d['remaining'])}\nother items", va="center", fontsize=8.6, linespacing=1.1, fontweight="bold")
    b.set_yticks(yb, [c[0] for c in comp], linespacing=1.1)
    b.set_ylim(-0.6, len(comp) - 0.25)
    b.xaxis.set_major_formatter(lambda v, _: _num(v))
    b.set_xlim(0, max(sum(d.values()) for _, d in comp) * 1.24)
    b.set_xlabel("Items with the deviation in the first norm")
    b.set_title("Who is behind the two largest counts", pad=30)
    _legend_patches(b, [(l, c) if h is None else (l, c, h) for _, l, c, h in parts], bbox_to_anchor=(-0.3, 1.0), columnspacing=0.9)
    _bare(b)
    _title(a, "Are deleted items counted as deviations?",
           "Left: share of the items without a receipt, an invoice receipt or a clearing, among deleted items and among all others.\n"
           "Right: the items without invoice receipt and without clearing in the first norm, split by kind of item.", pad=58)
    return fig


@_styled
def fig_value_overlap(combos, names=("B1", "B2", "B4"), total=None):
    """Bars: number of items with each combination of violated value constraints. Dots below: which constraints are violated in the combination.

    combos: {tuple of bools: count}."""
    items = sorted(combos.items(), key=lambda kv: -kv[1])
    fig = plt.figure(figsize=(W, 3.6))
    a = fig.add_axes([0.2, 0.42, 0.6, 0.36])
    b = fig.add_axes([0.2, 0.06, 0.6, 0.3], sharex=a)
    x = np.arange(len(items))
    vals = [v for _, v in items]
    a.bar(x, vals, width=0.5, color=[NAVY if all(k) else OTHER for k, _ in items])
    for xi, v in zip(x, vals):
        a.annotate(_num(v), (xi, v), (0, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold" if v == max(vals) else "normal")
    a.set_ylabel("Items")
    a.set_ylim(0, max(vals) * 1.18)
    a.yaxis.set_major_formatter(lambda v, _: _num(v))
    a.tick_params(axis="x", bottom=False, labelbottom=False)
    _grid(a, "y")
    _bare(a, keep=("left",))
    for r, n in enumerate(names):
        b.plot([-0.5, len(items) - 0.5], [r, r], color=GRID, lw=0.8, zorder=1)
        for xi, (k, _) in zip(x, items):
            b.scatter(xi, r, s=120, color=NAVY if k[r] else SURFACE, edgecolor=NAVY if k[r] else OTHER, lw=1.3, zorder=3)
    for xi, (k, _) in zip(x, items):
        on = [r for r in range(len(names)) if k[r]]
        if len(on) > 1:
            b.plot([xi, xi], [min(on), max(on)], color=NAVY, lw=2, zorder=2)
    b.set_yticks(range(len(names)), [_cname(n, names) for n in names])
    b.set_ylim(len(names) - 0.5, -0.5)
    b.set_xlim(-0.6, len(items) - 0.4)
    b.tick_params(axis="x", bottom=False, labelbottom=False)
    b.tick_params(axis="y", length=0)
    for s in b.spines.values():
        s.set_visible(False)
    _title(a, "Does one wrong amount count three times?",
           f"3-way items with all amounts recorded and at least one violated value constraint of the first norm ({_num(total or sum(vals))} items).\n"
           "Each column is one combination: a filled dot means that the constraint in this row is violated.", pad=22)
    return fig


@_styled
def fig_count_bars(rows, title, sub, xlabel, legend=None, note=None, width=0.55):
    """Horizontal bars for a few labelled counts. rows: [(label, value, highlighted)]."""
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.5 * len(rows) + 1.55))
    fig.subplots_adjust(left=0.37, right=0.9, top=0.68 if legend else 0.74, bottom=0.2)
    vals = [r[1] for r in rows]
    ax.barh(y, vals, height=width, color=[NAVY if r[2] else OTHER for r in rows])
    for yi, (label, v, strong) in zip(y, rows):
        ax.text(v + max(vals) * 0.012, yi, _num(v), va="center", fontsize=9, fontweight="bold" if strong else "normal")
    ax.set_yticks(y, [r[0] for r in rows], linespacing=1.12)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.xaxis.set_major_formatter(lambda v, _: _num(v))
    ax.set_xlabel(xlabel)
    if legend:
        _legend_patches(ax, legend, bbox_to_anchor=(-0.6, 1.0))
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=28 if legend else 8)
    return fig


@_styled
def fig_alluvial_steps(stages, flows, colours, heads, title, sub, height=3.4, xpad=(0.55, 0.75), min_label=0.0):
    """A small alluvial diagram with headed columns."""
    fig = plt.figure(figsize=(W, height))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.78])
    _alluvial(ax, stages, flows, colours, gap=0.05, width=0.045, min_label=min_label)
    ax.set_xlim(-xpad[0], len(stages) - 1 + xpad[1])
    for k, h in enumerate(heads):
        ax.text(k, 1.07, h, ha="center", fontsize=9.3, fontweight="bold")
    _title(ax, title, sub, pad=26)
    return fig


@_styled
def fig_state_alluvial(A1, A2, ids, title, sub):
    """For each constraint in `ids`: the four states under the first norm (left) and under the refined norm (right), connected by bands of items."""
    c1, c2 = state_codes(A1), state_codes(A2)
    fig, axes = plt.subplots(len(ids), 1, figsize=(W, 2.35 * len(ids) + 0.9))
    fig.subplots_adjust(left=0.02, right=0.98, top=1 - 0.95 / (2.35 * len(ids) + 0.9), bottom=0.01, hspace=0.3)
    colours = dict(zip(STATE_NAME, STATE_COLOUR))
    for ax, cid in zip(np.atleast_1d(axes), ids):
        a, b = c1[:, A1.names.index(cid)], c2[:, A2.names.index(cid)]
        left = {STATE_NAME[k]: int((a == k).sum()) for k in (3, 2, 1, 0) if (a == k).any()}
        right = {STATE_NAME[k]: int((b == k).sum()) for k in (3, 2, 1, 0) if (b == k).any()}
        fl = {(STATE_NAME[i], STATE_NAME[j]): int(((a == i) & (b == j)).sum()) for i in range(4) for j in range(4)}
        _alluvial(ax, [left, right], [fl], colours, gap=0.06, width=0.03, value_line=False, size=8.6)
        ax.set_xlim(-0.62, 1.62)
        short = {"A1": "A1  Receipt", "A2": "A2  Invoice receipt", "A3": "A3  Clearing"}
        ax.text(-0.62, 1.06, short.get(cid, CONSTRAINT[cid]), fontsize=10, fontweight="bold", va="bottom")
        ax.text(0, 1.06, "first norm", fontsize=8.8, color=INK2, ha="center", va="bottom")
        ax.text(1, 1.06, "refined norm", fontsize=8.8, color=INK2, ha="center", va="bottom")
    _title(np.atleast_1d(axes)[0], title, sub, pad=30)
    return fig


def month_gaps(dev, key, month, family=None, min_n=30):
    """Per creation month of 2018 and slice with at least `min_n` scored cases in that month: mean gap to the comparison reference."""
    g = pd.DataFrame({"dev": np.asarray(dev), "key": np.asarray(key), "m": np.asarray(month), "fam": "all" if family is None else np.asarray(family)})
    g = g[g.dev.notna()]
    g["gap"] = g.dev - g.groupby("fam").dev.transform("mean")
    g = g[(g.m >= "2018-01") & (g.m <= "2018-12")]
    t = g.groupby(["m", "key"]).agg(n=("dev", "size"), gap=("gap", "mean")).reset_index()
    return t[t.n >= min_n]


@_styled
def fig_dot_matrix(panels, title, sub, vlim=0.06, band=None, highlight=None):
    """One dot per slice and creation month, stacked upward where the slice lies above the comparison reference and downward where it lies below.

    panels: [(name, table of month_gaps)]; band: {panel name: (first month index, last month index, text)}."""
    highlight = highlight or SLICE_COLOUR
    months = [f"2018-{m:02d}" for m in range(1, 13)]
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, axes = plt.subplots(len(panels), 1, figsize=(W, 3.25 * len(panels) + 0.9), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.9, top=1 - 1.0 / (3.25 * len(panels) + 0.9), bottom=0.06, hspace=0.2)
    norm = Normalize(-vlim, vlim)
    span = 0
    for ax, (name, t) in zip(np.atleast_1d(axes), panels):
        for k, m in enumerate(months):
            d = t[t.m == m]
            up = d[d.gap > 0].sort_values("gap")
            down = d[d.gap <= 0].sort_values("gap", ascending=False)
            for sign, part in ((1, up), (-1, down)):
                ys = sign * (np.arange(len(part)) + 0.75)
                ax.scatter(np.full(len(part), k), ys, s=56, c=part.gap.clip(-vlim, vlim), cmap=DIVERGING, norm=norm, edgecolor=MUTED, lw=0.45, zorder=3)
                for yi, (_, r) in zip(ys, part.iterrows()):
                    if r.key in highlight:
                        ax.scatter(k, yi, s=190, marker=SLICE_MARK.get(r.key, "o"), facecolor="none", edgecolor=highlight[r.key], lw=2.2, zorder=4)
                span = max(span, len(part) + 1)
            ax.text(k, len(up) + 2.0, str(len(up)), ha="center", va="bottom", fontsize=8.3, color=INK2)
        ax.axhline(0, color=INK2, lw=1.1)
        ax.set_title(name, pad=6)
        ax.set_yticks([])
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.text(-0.75, 1.2, "above the\nreference", fontsize=8.3, color=INK2, ha="right", va="bottom", linespacing=1.1)
        ax.text(-0.75, -1.2, "at or below the\nreference", fontsize=8.3, color=INK2, ha="right", va="top", linespacing=1.1)
        if band and name in band:
            a, b, text = band[name]
            ax.axvspan(a - 0.5, b + 0.5, color=AMBER, alpha=0.14, lw=0, zorder=0)
            ax.text((a + b) / 2, 0.02, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.3, color=INK2, linespacing=1.1)
    for ax in np.atleast_1d(axes):
        ax.set_ylim(-span - 1.2, span + 3.2)
        ax.set_xlim(-2.1, 11.6)
    np.atleast_1d(axes)[-1].set_xticks(range(12), names)
    np.atleast_1d(axes)[-1].set_xlabel("Month of 2018 in which the items were created")
    cax = fig.add_axes([0.925, 0.3, 0.014, 0.4])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING), cax=cax, ticks=[-vlim, -vlim / 2, 0, vlim / 2, vlim])
    cb.ax.set_yticklabels([f"{-vlim:+.2f} or less", f"{-vlim / 2:+.2f}", "0", f"{vlim / 2:+.2f}", f"{vlim:+.2f} or more"], fontsize=8.3)
    first = np.atleast_1d(axes)[0]
    first.legend(handles=[plt.Line2D([], [], ls="", marker=SLICE_MARK.get(k, "o"), ms=10, mfc="none", mec=c, mew=2.2, label=nice(k)) for k, c in highlight.items()],
                 loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(highlight), handletextpad=0.2, columnspacing=1.2, borderaxespad=0.1)
    cb.set_label("Gap of the slice to the comparison reference", fontsize=9, color=INK2)
    cb.outline.set_visible(False)
    _title(np.atleast_1d(axes)[0], title, sub, pad=24)
    return fig


def clearing_stats(days, group, min_n=300):
    """Box-plot numbers of the days from readiness to clearing per group with at least `min_n` values, slowest group first."""
    d = pd.DataFrame({"g": np.asarray(group), "days": np.asarray(days)}).dropna()
    stats = [_box_stats(v.days, g) for g, v in d.groupby("g") if len(v) >= min_n]
    return sorted(stats, key=lambda s: -s["med"])


@_styled
def fig_clearing_boxes(stats, lo, hi, title, sub, highlight=("Packaging",), xmax=150, unit="spend area", colour=AMBER):
    """Box plots of the days from readiness to clearing per group, with the median and the 90th percentile of all evaluated items."""
    stats = stats[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.31 * len(stats) + 1.75))
    fig.subplots_adjust(left=0.27, right=0.87, top=1 - 1.05 / (0.31 * len(stats) + 1.75), bottom=0.5 / (0.31 * len(stats) + 1.75))
    _boxes(ax, stats, colour=colour, highlight=[k for k, s in enumerate(stats) if s["label"] in highlight])
    for k, s in enumerate(stats):
        ax.text(1.015, k, f"median {s['med']:.0f} days", transform=ax.get_yaxis_transform(), fontsize=8.6, va="center", fontweight="bold" if s["label"] in highlight else "normal")
    _refline(ax, lo, f"median of the log\n{lo:.1f} days", y=1.01, ha="right", dx=-1)
    _refline(ax, hi, f"90th percentile of the log\n{hi:.1f} days", y=1.01, ha="left", dx=1)
    ax.set_yticks(range(len(stats)), [f"{s['label']}  ({_num(s['n'])})" for s in stats])
    ax.set_ylim(-0.7, len(stats) - 0.3)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Days from readiness to clearing")
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=36)
    return fig


@_styled
def fig_clearing_scale(days, lo, hi, ramp, marks, bins=None):
    """Top: histogram of the days from readiness to clearing, with the items above the median in a second colour. Bottom: the scale of T1 on the same axis.

    marks: [(days, label, position of the label on the axis)] names of spend areas, pointing at their median."""
    d = np.asarray(pd.Series(days).dropna(), dtype=float)
    bins = bins if bins is not None else np.arange(0, 161, 4)
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1], hspace=0.12))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.8, bottom=0.11)
    h, e = np.histogram(d, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    a.bar(c, h, width=np.diff(e) * 0.9, color=[LIGHT if x < lo else NAVY for x in c])
    top = h.max()
    a.set_ylim(0, top * 1.42)
    for x, label, xt in marks:
        hx = h[np.searchsorted(e, x, side="right") - 1]
        a.annotate(label, (x, hx), (xt, top * 1.13), ha="center", va="bottom", fontsize=8.6, linespacing=1.15, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=1))
    a.set_ylabel("Items")
    a.yaxis.set_major_formatter(lambda v, _: _num(v))
    _legend_patches(a, [(f"up to the median: {_num((d <= lo).sum())} items, deviation score 0", LIGHT), (f"above the median: {_num((d > lo).sum())} items, deviation score above 0", NAVY)], bbox_to_anchor=(0.0, 1.0))
    _grid(a, "y")
    _bare(a, keep=("left", "bottom"))
    x = np.linspace(0, bins[-1], 400)
    b.plot(x, ramp(pd.Series(x), lo, hi), color=RED, lw=2.2)
    b.set_ylim(-0.08, 1.15)
    b.set_yticks([0, 0.5, 1])
    b.set_ylabel("Deviation\nscore of T1")
    b.set_xlabel(f"Days from readiness to clearing (the {_num((d > bins[-1]).sum())} items above {bins[-1]} days are left out)")
    b.set_xlim(0, bins[-1])
    _grid(b, "y")
    _bare(b, keep=("left", "bottom"))
    for ax in (a, b):
        ax.axvline(lo, color=INK2, lw=1.3, ls=(0, (6, 4)), zorder=4)
        ax.axvline(hi, color=INK2, lw=1.3, ls=(0, (6, 4)), zorder=4)
    b.text(lo - 1.5, 0.62, f"median\n{lo:.1f} days", ha="right", va="center", fontsize=8.5, color=INK2, linespacing=1.15)
    b.text(hi + 1.5, 0.45, f"90th percentile\n{hi:.1f} days", ha="left", va="center", fontsize=8.5, color=INK2, linespacing=1.15)
    _title(a, "Which clearing intervals receive a deviation score?",
           f"Top: number of items per interval of {bins[1] - bins[0]:g} days, for the {_num(len(d))} items for which T1 is evaluated. Labels name spend areas at their median.\n"
           "Bottom: the deviation score that T1 gives to an interval of this length.", pad=26)
    return fig


@_styled
def fig_waterfall(steps, title, sub, start=None, start_label="", total_label="", xlabel="", digits=3, colours=None, groups=None, height=None, share=True):
    """Bars that add up. steps: [(label, value)]; start: value of the first full bar (or None to start at zero); the last bar is the total."""
    rows = ([(start_label, start, "full")] if start is not None else []) + [(l, v, "step") for l, v in steps]
    total = (start or 0) + sum(v for _, v in steps)
    rows.append((total_label, total, "full"))
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(W, height or (0.42 * len(rows) + 1.45)))
    fig.subplots_adjust(left=0.33, right=0.9, top=1 - 0.95 / (height or (0.42 * len(rows) + 1.45)), bottom=0.55 / (height or (0.42 * len(rows) + 1.45)))
    at = start or 0
    span = max(total, at) or 1
    for yi, (label, v, kind) in zip(y, rows):
        if kind == "full":
            ax.barh(yi, v, height=0.56, color=OTHER if label == start_label and start is not None else INK2)
            ax.text(v + span * 0.012, yi, f"{v:.{digits}f}", va="center", fontsize=9.3, fontweight="bold")
        else:
            colour = (colours or {}).get(label, RED if v >= 0 else BLUE)
            ax.barh(yi, v, left=at, height=0.56, color=colour)
            end = at + v
            ax.plot([end, end], [yi - 0.28, yi - 0.72], color=MUTED, lw=0.8)
            txt = f"{v:+.{digits}f}" if start is not None else f"{v:.{digits}f}"
            if share and start is None:
                txt += f"  ({v / total:.0%})"
            ax.text(max(end, at) + span * 0.012, yi, txt, va="center", fontsize=9)
            at = end
    ax.set_yticks(y, [r[0] for r in rows], linespacing=1.12)
    ax.set_xlim(0, span * 1.2)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(xlabel)
    if groups:
        for (a, b, text) in groups:
            ax.text(-0.52, (y[a] + y[b]) / 2, text, transform=ax.get_yaxis_transform(), fontsize=8.8, color=INK2, va="center", ha="left", rotation=90)
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=8)
    return fig


# ---------------------------------------------------------------------------------------------- six views
def _spread(fig, notes, gap=3):
    """Moves annotations of one panel apart vertically until their boxes no longer overlap (the leader line keeps the link to the mark)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = 72 / fig.dpi
    boxes = []
    for a in sorted(notes, key=lambda a: -a.get_window_extent(renderer).y1):
        b = a.get_window_extent(renderer)
        shift = 0.0
        for _ in range(40):
            hit = [o for o in boxes if not (b.x1 < o[0] or b.x0 > o[2]) and (b.y0 - shift) < o[3] + gap and (b.y1 - shift) > o[1] - gap]
            if not hit:
                break
            shift = max(shift + 1, b.y1 - min(o[1] for o in hit) + gap)
        if shift:
            x, y = a.xyann
            a.xyann = (x, y - shift * px)
        boxes.append((b.x0, b.y0 - shift, b.x1, b.y1 - shift))


def gap_table(t):
    """Adds the mean gap of each group to a priority table of wise_story.priority (gap = slice mean minus comparison reference)."""
    out = t.copy()
    out["gap"] = out.signed / out.n
    return out


@_styled
def fig_bubbles(tables, title, sub, highlight=None, levels=(10, 100, 1000, 10000), label_top=2, min_n=20, ncols=2, unit="slice", label=nice, panel=3.25):
    """One panel per view: every group as a dot at its gap (horizontal) and its number of scored cases (vertical, logarithmic); area = Priority Index.

    tables: {view: priority table}. Grey lines connect combinations with the same Priority Index."""
    highlight = highlight or SLICE_COLOUR
    names = list(tables)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, panel * nrows + 0.95), squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.95, top=1 - 0.95 / (panel * nrows + 0.95), bottom=0.45 / (panel * nrows + 0.95) + 0.03, hspace=0.5, wspace=0.36)
    placed = []
    for ax, name in zip(axes.ravel(), names):
        t = gap_table(tables[name])
        t = t[t.n >= min_n]
        pmax = max(t.PI.max(), 1)
        size = lambda p: 26 + 1150 * p / pmax
        xmax = max(t.gap.max() * 1.18, 0.02)
        xmin = min(t.gap.min() * 1.3, -0.05 * xmax)          # room at the left for the dots at or below the reference
        g = np.linspace(xmax / 500, xmax, 300)
        nmax = t.n.max() * 4
        for lv in levels:
            if lv / xmax < nmax and lv / g[0] > min_n:
                ax.plot(g, lv / g, color=GRID, lw=1.0, zorder=1)
                if min_n < lv / xmax < nmax:                 # the curve is named where it leaves the panel on the right
                    ax.text(xmax * 1.012, lv / xmax, f"{lv:,}", fontsize=7.6, color=INK2, ha="left", va="center", clip_on=False)
        ax.axvspan(xmin, 0, color=PANEL, lw=0, zorder=0)
        ax.axvline(0, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=2)
        rest = t[~t.index.isin(highlight)]
        ax.scatter(rest.gap, rest.n, s=size(rest.PI), color=OTHER, edgecolor=SURFACE, lw=0.8, zorder=3, alpha=0.9)
        for key, colour in highlight.items():
            if key in t.index:
                r = t.loc[key]
                ax.scatter(r.gap, r.n, s=size(r.PI), color=colour, edgecolor=SURFACE, lw=1.0, zorder=4)
        top = t[t.PI >= 0.5].sort_values("PI", ascending=False).head(label_top)
        lab = list(top.index) + [k for k in highlight if k in t.index and k not in top.index]
        notes = []
        for key in lab:
            r = t.loc[key]
            right = r.gap < xmax * 0.55
            text = f"{label(key)}\n{r.PI:,.0f}" if r.PI >= 0.5 else f"{label(key)}\n0"
            notes.append(ax.annotate(text, (r.gap, r.n), ((7 + 0.5 * np.sqrt(size(r.PI))) * (1 if right else -1), 0), textcoords="offset points",
                                     ha="left" if right else "right", va="center", fontsize=8.3, linespacing=1.1, fontweight="bold" if key in highlight else "normal",
                                     zorder=6, path_effects=HALO, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=1, shrinkB=2)))
        placed.append(notes)
        ax.set_yscale("log")
        marks = [v for v in (100, 1000, 10000, 100000) if min_n * 0.8 <= v <= nmax]
        ax.set_yticks(marks, [f"{v:,}" for v in marks])
        ax.minorticks_off()
        ax.set_ylim(min_n * 0.8, nmax)
        ax.set_xlim(xmin, xmax)
        ax.set_title(f"{name} view", pad=6)
        _grid(ax, "y")
        _bare(ax, keep=("bottom", "left"))
    for ax in axes.ravel()[:len(names)]:
        ax.set_xlabel("Underperformance gap of the " + unit)
    for ax in axes.ravel()[:len(names)]:
        ax.set_ylabel("Scored cases (logarithmic axis)")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    _title(axes[0, 0], title, sub, pad=24)
    for notes in placed:
        _spread(fig, notes)
    return fig


def rate_matrix(A, key, rows, min_n=30):
    """Share of evaluated cases with a deviation (%), per slice in `rows` and constraint. NaN where fewer than `min_n` cases are evaluated."""
    key = np.asarray(key)
    R = np.full((len(rows), len(A.names)), np.nan)
    for i, s in enumerate(rows):
        m = key == s
        for j in range(len(A.names)):
            e = A.E[m, j]
            if e.sum() >= min_n:
                R[i, j] = (A.NU[m, j][e] > 0).mean() * 100
    return pd.DataFrame(R, index=rows, columns=A.names)


@_styled
def fig_rate_heat(R, lay, row_labels, title, sub, col_labels=None, mark=None, row_groups=None, width=W, cell=0.33, left=0.3, vmax=100, label="Evaluated cases with a deviation (%)"):
    """Heat map of rates (rows of R by its columns, usually slices or vendors by constraints) with the numbers in the cells.

    mark: list of (row label, column label) cells to frame. row_groups: [(first row, last row, name)] with a line between groups."""
    from matplotlib.colors import PowerNorm
    M = R.to_numpy()
    fig, ax = plt.subplots(figsize=(width, cell * len(R) + 1.85))
    fig.subplots_adjust(left=left, right=0.98, top=1 - 1.25 / (cell * len(R) + 1.85), bottom=0.02)
    norm = PowerNorm(0.5, vmin=0, vmax=vmax)
    im = ax.imshow(np.where(np.isfinite(M), M, np.nan), cmap=SEQ_RED, norm=norm, aspect="auto", interpolation="nearest")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if not np.isfinite(v):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=PANEL, ec="none", zorder=2))
                continue
            ax.text(j, i, f"{v:.1f}" if v < 9.95 else f"{v:.0f}", ha="center", va="center", fontsize=8.5, color=_ink_on(SEQ_RED(norm(v))), zorder=3)
    ax.set_xticks(range(M.shape[1]), col_labels or list(R.columns))
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(R)), row_labels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for e in np.arange(0.5, M.shape[1] - 1, 1):
        ax.axvline(e, color=SURFACE, lw=2, zorder=4)
    for e in np.arange(0.5, len(R) - 1, 1):
        ax.axhline(e, color=SURFACE, lw=2, zorder=4)
    lay = np.asarray(lay)
    starts = [0] + list(np.flatnonzero(lay[1:] != lay[:-1]) + 1)
    narrow_before = False
    for k, st in enumerate(starts):
        end = (starts[k + 1] if k + 1 < len(starts) else len(lay)) - 1
        if st:
            ax.axvline(st - 0.5, color=INK2, lw=0.9, zorder=5)
        raised = end == st and narrow_before                     # the second of two neighbouring one-column layers is set one line higher
        ax.text((st + end) / 2, -1.25 - (0.62 if raised else 0), lay[st], ha="center", va="bottom", fontsize=9, fontweight="bold")
        narrow_before = end == st and not raised
    if row_groups:
        for a, b, name in row_groups:
            if a:
                ax.axhline(a - 0.5, color=INK2, lw=0.9, zorder=5)
    for r, c in (mark or []):
        i, j = list(R.index).index(r), list(R.columns).index(c)
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="none", ec=INK, lw=1.8, zorder=6))
    cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.015, aspect=22, ticks=[0, 1, 5, 10, 25, 50, 100])
    cb.set_label(label, fontsize=9, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, length=2, color=MUTED)
    _title(ax, title, sub, pad=52)
    return fig


@_styled
def fig_profiles(by_slice, reference, n, title, sub, ncols=4, colours=None):
    """Small multiples: for each slice the mean contribution of each layer (bars) beside the comparison reference (tick).

    by_slice: DataFrame slices x layers; reference: Series per layer; n: scored cases per slice."""
    colours = colours or LAYER_COLOUR
    layers = list(by_slice.columns)
    nrows = int(np.ceil(len(by_slice) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, 1.95 * nrows + 1.2), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.105, right=0.985, top=1 - 1.15 / (1.95 * nrows + 1.2), bottom=0.5 / (1.95 * nrows + 1.2), hspace=0.62, wspace=0.12)
    y = np.arange(len(layers))[::-1]
    top = float(by_slice.to_numpy().max())
    for ax, (s, row) in zip(axes.ravel(), by_slice.iterrows()):
        ax.barh(y, row.to_numpy(), height=0.6, color=[colours[l] for l in layers])
        for yi, l in zip(y, layers):
            ax.plot([reference[l], reference[l]], [yi - 0.42, yi + 0.42], color=SURFACE, lw=3.4, zorder=4)
            ax.plot([reference[l], reference[l]], [yi - 0.42, yi + 0.42], color=INK, lw=1.6, zorder=5)
            ax.text(top * 1.48, yi, f"{row[l]:.3f}", va="center", ha="right", fontsize=8.3)       # all values in one column at the right, clear of bars and ticks
        ax.set_title(f"{nice(s)}\n", fontsize=9, pad=1)
        ax.text(0, 1.03, f"{_num(n[s])} scored cases, mean {row.sum():.3f}", transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
        ax.set_yticks(y, layers, fontsize=8.6)
        ax.set_xticks(np.arange(0, top * 1.2, 0.05 if top >= 0.08 else 0.02 if top >= 0.03 else 0.01))        # no tick under the column of numbers
        ax.set_xlim(0, top * 1.5)
        _grid(ax, "x")
        _bare(ax)
    for ax in axes.ravel()[len(by_slice):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Mean layer contribution", fontsize=8.8)
    axes[0, 0].plot([], [], color=INK, lw=1.6, label="comparison reference")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(-0.42, 1.34), handlelength=1.0, handletextpad=0.5)
    _title(axes[0, 0], title, sub, pad=52)
    return fig


@_styled
def fig_priority_heat(M, row_labels, title, sub, row_groups=None, col_labels=None, left=0.36, cell=0.31, label="Priority Index (logarithmic colour scale)"):
    """Heat map of Priority Index values (rows by views) with the numbers in the cells; the colour follows the Priority Index on a logarithmic scale."""
    V = M.to_numpy().astype(float)
    fig, ax = plt.subplots(figsize=(W, cell * len(M) + 1.6))
    fig.subplots_adjust(left=left, right=0.98, top=1 - 0.95 / (cell * len(M) + 1.6), bottom=0.02)
    cb = _heat(ax, np.where(V >= 0.5, V, 0), row_labels, col_labels or list(M.columns), vmin=1, vmax=max(V.max(), 10), log=True, label=label, shrink=0.7,
               fmt=lambda v: _num(v) if v >= 0.5 else "0")
    marks = [t for t in (1, 10, 100, 1000, 10000, 100000) if t <= max(V.max(), 10)]
    cb.set_ticks(marks, labels=[f"{t:,}" for t in marks])
    cb.ax.minorticks_off()
    groups = row_groups or []
    for a, b, name in groups:
        if a:
            ax.axhline(a - 0.5, color=INK2, lw=0.9, zorder=5)
        if name:
            ax.text(0.012, (a + b) / 2, name, transform=blended_transform_factory(ax.figure.transFigure, ax.transData),
                    fontsize=9, fontweight="bold", va="center", ha="left", linespacing=1.15)
    _title(ax, title, sub, pad=30)
    return fig


@_styled
def fig_overlap(ov, title, sub, group_at=None):
    """Number of slices that the shortlists of two views share."""
    M = ov.to_numpy().astype(float)
    fig, ax = plt.subplots(figsize=(W, 3.5))
    fig.subplots_adjust(left=0.24, right=0.86, top=0.66, bottom=0.03)
    labels = [c.replace(" ", "\n") if len(c) > 10 else c for c in ov.columns]
    n = len(M)
    below = np.where(np.tril(np.ones((n, n), dtype=bool), -1), M, np.nan)       # each pair of views once; the diagonal holds the length of the shortlist
    _heat(ax, below, list(ov.index), labels, vmax=5, fmt="{:.0f}", label="Slices shared by the two shortlists", shrink=0.8, ticks=[0, 1, 2, 3, 4, 5], size=9.5)
    for k in range(n):
        ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fc=PANEL, ec=SURFACE, lw=2, zorder=2))
        ax.text(k, k, f"{M[k, k]:.0f} in the\nshortlist", ha="center", va="center", fontsize=7.8, color=INK2, linespacing=1.1, zorder=3)
    if group_at:
        ax.axvline(group_at - 0.5, color=INK2, lw=0.9)
        ax.axhline(group_at - 0.5, color=INK2, lw=0.9)
    _title(ax, title, sub, pad=44)
    return fig


# ---------------------------------------------------------------------------------------------- findings
@_styled
def fig_waffles(rows, title, sub):
    """For each finding two grids of 100 squares: the rate in the slice and the rate among the other evaluated cases.

    rows: dicts with label, slice, rate, other (shares between 0 and 1), violated, evaluated."""
    n = len(rows)
    fig = plt.figure(figsize=(W, 3.75))
    cell, gap, pair_gap = 0.103, 0.012, 0.028
    left = (1 - n * (2 * cell + gap) - (n - 1) * pair_gap) / 2
    main = None
    for k, r in enumerate(rows):
        x0 = left + k * (2 * cell + gap + pair_gap)
        for h, (share, who, colour) in enumerate([(r["rate"], "in the slice", RED), (r["other"], "elsewhere", INK2)]):
            ax = fig.add_axes([x0 + h * (cell + gap), 0.19, cell, cell * W / 3.75])
            main = main or ax
            filled = int(round(share * 100))
            for q in range(100):
                i, j = divmod(q, 10)
                ax.add_patch(Rectangle((j + 0.08, 9 - i + 0.08), 0.84, 0.84, fc=colour if q < filled else GRID, ec="none"))
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.axis("off")
            shown = f"{filled} of 100" if share >= 0.005 else "fewer than 1 of 100"
            ax.text(5, -0.9, shown, ha="center", va="top", fontsize=9, fontweight="bold" if h == 0 else "normal")
            ax.text(5, -2.5, f"{who}\n({share:.1%})", ha="center", va="top", fontsize=8.4, color=INK2, linespacing=1.15)
            if h == 0:
                ax.text(0, 14.2, r["label"], fontsize=9.2, fontweight="bold", va="bottom", ha="left", linespacing=1.12)
                ax.text(0, 10.6, f"{r['slice']}\n{_num(r['violated'])} of {_num(r['evaluated'])} evaluated items", fontsize=8.4, color=INK2, va="bottom", ha="left", linespacing=1.15)
    back = fig.add_axes([0, 0, 1, 1], zorder=-1)
    back.axis("off")
    back.text(0.012, 0.975, title, fontsize=13.5, fontweight="bold", family=SERIF, va="top", ha="left")
    back.text(0.012, 0.9, sub, fontsize=9.5, color=INK2, va="top", ha="left", linespacing=1.25)
    return fig


def box_stats(values, label=""):
    """Numbers of a box plot for the figures of this module: quartiles, median, and the 5th and 95th percentile as whisker ends."""
    return _box_stats(values, label)


def constraint_rates(A, inside, outside, rate):
    """Rate of every constraint among the cases in `inside` and among those in `outside`, in percent; constraints not evaluated inside are left out."""
    rows = []
    for c in A.names:
        v, n, a = rate(A, c, inside)
        v2, n2, b = rate(A, c, outside)
        if n:
            rows.append(dict(id=c, label=c, rate=a * 100, other=b * 100, violated=v, evaluated=n))
    return rows


@_styled
def fig_rate_dumbbells(panels, names, lay, title, sub):
    """One panel per slice: for every constraint the rate in the slice (filled dot) and among the other evaluated cases (hollow dot).

    panels: [(slice name, rows from constraint_rates)]; names and lay: constraint ids and their layers."""
    fig, axes = plt.subplots(1, len(panels), figsize=(W, 0.3 * len(names) + 1.9), sharey=True)
    fig.subplots_adjust(left=0.325, right=0.98, top=1 - 1.3 / (0.3 * len(names) + 1.9), bottom=0.5 / (0.3 * len(names) + 1.9), wspace=0.08)
    y = {c: k for k, c in enumerate(names[::-1])}
    for ax, (name, rows) in zip(axes, panels):
        for r in rows:
            yi, a, b = y[r["id"]], r["rate"], r["other"]
            strong = abs(a - b) >= 10
            ax.plot([b, a], [yi, yi], color=NAVY if strong else OTHER, lw=2.4 if strong else 1.4, solid_capstyle="round", zorder=2)
            ax.scatter(b, yi, s=40, facecolor=SURFACE, edgecolor=INK2, lw=1.1, zorder=3)
            ax.scatter(a, yi, s=46, color=NAVY, edgecolor=SURFACE, lw=0.9, zorder=4)
            if strong:
                hi_, lo_ = max(a, b), min(a, b)
                ax.text(hi_ + 6, yi, f"{hi_:.0f}%", va="center", ha="left", fontsize=8.8, fontweight="bold" if a >= b else "normal")
                ax.text(lo_ - 6, yi, f"{lo_:.1f}%" if lo_ < 9.95 else f"{lo_:.0f}%", va="center", ha="right", fontsize=8.6, color=INK2)
        missing = [c for c in names if c not in [r["id"] for r in rows]]
        for c in missing:
            ax.text(2, y[c], "not evaluated in this slice", fontsize=8.3, color=INK2, va="center")
        ax.set_xlim(-28, 120)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(name, pad=8)
        ax.set_xlabel("Evaluated cases with a deviation (%)")
        _grid(ax, "x")
        _bare(ax)
        lay_ = np.asarray(lay)
        for k in np.flatnonzero(lay_[1:] != lay_[:-1]) + 1:
            ax.axhline(len(names) - k - 0.5, color=GRID, lw=1.0)
    axes[0].set_yticks(range(len(names)), [CONSTRAINT.get(c, c) for c in names[::-1]])
    axes[0].set_ylim(-0.7, len(names) - 0.3)
    lay_ = np.asarray(lay)
    starts = [0] + list(np.flatnonzero(lay_[1:] != lay_[:-1]) + 1) + [len(names)]
    for a, b in zip(starts[:-1], starts[1:]):
        axes[0].text(-1.5, len(names) - (a + b) / 2 - 0.5, lay_[a], transform=axes[0].get_yaxis_transform(), fontsize=8.8, fontweight="bold", va="center", ha="left")
    _legend_marks(axes[0], [("the slice", NAVY, "o"), ("all other evaluated items of the invoiced flows", SURFACE, "o")], bbox_to_anchor=(-1.52, 1.085))
    _title(axes[0], title, sub, pad=46)
    return fig


def constraint_parts(A, layer_weights):
    """Contribution of every constraint to the case deviation score under a view (cases by constraints).

    Same rule as wise_story.layer_contributions, kept per constraint: raw weight = layer weight / constraints in the layer,
    renormalised over the constraints that are evaluated for the case. A row adds up to the case deviation score."""
    w = np.array([layer_weights.get(l, 0) / (A.lay == l).sum() for l in A.lay], dtype=float)
    Z = (A.E * w).sum(axis=1)
    parts = np.divide(A.NU * A.E * w, Z[:, None], out=np.zeros_like(A.NU, dtype=float), where=Z[:, None] > 0)
    out = pd.DataFrame(parts, columns=A.names)
    out.loc[Z == 0, :] = np.nan
    return out


@_styled
def fig_mass_alluvial(parts, lay, vendor, head, title, sub, keep=("A2", "B1", "C4"), n_vendors=13, heads=None, wording=None):
    """Where the summed case deviation scores of one slice come from: slice, layer, constraint, vendor.

    parts: constraint contributions of the scored cases of the slice (cases by constraints); vendor: vendor of each of these cases."""
    lay = np.asarray(lay)
    names = list(parts.columns)
    layers = [l for l in dict.fromkeys(lay) if parts.loc[:, lay == l].to_numpy().sum() > 0]
    group = {}
    for c, l in zip(names, lay):
        group[c] = c if c in keep else f"other {l}"
    g = parts.T.groupby([group[c] for c in names]).sum().T
    order = []
    for l in layers:
        order += [c for c in keep if c in g.columns and lay[names.index(c)] == l] + ([f"other {l}"] if f"other {l}" in g.columns and g[f"other {l}"].sum() > 0 else [])
    g = g[order]
    layer_of = {c: (lay[names.index(c)] if c in names else c.replace("other ", "")) for c in order}
    total = float(g.to_numpy().sum())
    by_vendor = g.groupby(np.asarray(vendor)).sum()
    top = by_vendor.sum(axis=1).sort_values(ascending=False)
    shown = list(top.index[:n_vendors])
    dominant = by_vendor.loc[shown].idxmax(axis=1)
    shown = sorted(shown, key=lambda v: (order.index(dominant[v]), -top[v]))
    rest = f"{len(top) - len(shown)} other vendors"
    by_vendor.index = [v if v in shown else rest for v in by_vendor.index]
    by_vendor = by_vendor.groupby(level=0).sum().loc[shown + [rest]]
    s0 = {head: total}
    s1 = {l: float(g[[c for c in order if layer_of[c] == l]].to_numpy().sum()) for l in layers}
    s2 = {c: float(g[c].sum()) for c in order}
    s3 = {f"vendor {v}" if v != rest else rest: float(by_vendor.loc[v].sum()) for v in by_vendor.index}
    f0 = {(head, l): v for l, v in s1.items()}
    f1 = {(layer_of[c], c): s2[c] for c in order}
    f2 = {(c, f"vendor {v}" if v != rest else rest): float(by_vendor.loc[v, c]) for c in order for v in by_vendor.index}
    colours = {head: INK2, **{l: LAYER_COLOUR[l] for l in layers}, **{c: LAYER_COLOUR[layer_of[c]] for c in order}, **{k: OTHER for k in s3}}
    labels = {c: ((wording or {}).get(c, CONSTRAINT[c]) if c in CONSTRAINT else f"other {layer_of[c]} constraints") for c in order}
    fig = plt.figure(figsize=(W, 6.2))
    ax = fig.add_axes([0.01, 0.015, 0.98, 0.83])
    _alluvial(ax, [s0, s1, s2, s3], [f0, f1, f2], colours, labels=labels, gap=0.012, width=0.03, fmt=lambda v: f"{v:,.0f}", size=8.3, min_label=0.012, value_line=False, boxed=True)
    ax.set_xlim(-0.62, 3.5)
    for k, h in enumerate(heads or ["Slice", "Layer", "Constraint", "Vendor"]):
        ax.text(k, 1.045, h, ha="center", fontsize=9.3, fontweight="bold")
    _title(ax, title, sub, pad=30)
    return fig


@_styled
def fig_box_groups(stats, title, sub, xlabel, log=True, highlight=(0,), value=None, left=0.42, xlim=None, ticks=None):
    """Horizontal box plots of one quantity for a few groups (first group at the top)."""
    stats = stats[::-1]
    n = len(stats)
    fig, ax = plt.subplots(figsize=(W, 0.5 * n + 1.55))
    fig.subplots_adjust(left=left, right=0.86, top=1 - 0.9 / (0.5 * n + 1.55), bottom=0.55 / (0.5 * n + 1.55))
    _boxes(ax, stats, highlight=[n - 1 - k for k in highlight], width=0.5)
    for k, s in enumerate(stats):
        if s["q3"] - s["q1"] < 1e-9:                        # the middle half of the values is one number: draw it as a tick
            ax.plot([s["med"]] * 2, [k - 0.25, k + 0.25], color=INK2, lw=3, solid_capstyle="butt", zorder=4)
        ax.text(1.015, k, value(s) if value else f"median {s['med']:,.0f}", transform=ax.get_yaxis_transform(), fontsize=8.8, va="center",
                fontweight="bold" if (n - 1 - k) in highlight else "normal")
    if log:
        ax.set_xscale("log")
        ax.minorticks_off()
    if ticks:
        ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_yticks(range(n), [f"{s['label']}\n{_num(s['n'])} items" for s in stats], linespacing=1.15)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(xlabel)
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=10)
    return fig


@_styled
def fig_item_timelines(items, end, title, sub, zoom_hours=48):
    """Events of single items. Left: the first hours after creation, one mark per event, events of the same hour stacked.
    Right: the days from creation to the end of the log.

    items: dicts with name, events (DataFrame with act and ts), note."""
    n = len(items)
    fig, axes = plt.subplots(n, 2, figsize=(W, 2.35 * n + 1.35), gridspec_kw=dict(width_ratios=[1, 1.55], wspace=0.07), squeeze=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=1 - 1.2 / (2.35 * n + 1.35), bottom=0.5 / (2.35 * n + 1.35), hspace=0.95)
    for (a, b), item in zip(axes, items):
        ev = item["events"].sort_values("ts").reset_index(drop=True)
        t0 = ev.ts.iloc[0]
        hours = (ev.ts - t0).dt.total_seconds() / 3600
        days = hours / 24
        level = ev.groupby(ev.ts.dt.floor("h")).cumcount()
        top = max(int(level.max()) + 1, 4)
        here = [f for f in FAMILY_STYLE if (ev.act.map(family_of) == f).any()]
        for j, fam in enumerate(here):
            colour, marker = FAMILY_STYLE[fam]
            m = (ev.act.map(family_of) == fam).to_numpy()
            row = (j - (len(here) - 1) / 2) * 0.34                                               # on the scale of days the events coincide: one row per kind of event
            a.scatter(hours[m], level[m], s=34, marker=marker, color=colour, edgecolor=SURFACE, lw=0.5, zorder=3)
            b.scatter(days[m], np.full(m.sum(), row), s=40, marker=marker, color=colour, edgecolor=SURFACE, lw=0.5, zorder=3)
        for hour, size in ev.groupby(ev.ts.dt.floor("h")).size().items():
            if size > 2:
                a.text((hour - t0).total_seconds() / 3600 + zoom_hours * 0.025, size - 1, f"{size} events", fontsize=8.3, color=INK2, va="center")
        a.set_xlim(-zoom_hours * 0.05, zoom_hours)
        a.set_ylim(-0.9, top + 0.6)
        a.set_yticks([])
        a.set_xticks(np.arange(0, zoom_hours + 1, 12))
        a.set_xlabel("Hours since the item was created")
        a.set_title(f"{item['name']}: the first {zoom_hours} hours", pad=20)
        a.text(0, 1.03, item["counts"], transform=a.transAxes, fontsize=8.4, color=INK2, va="bottom")
        _bare(a)
        total_days = (end - t0).total_seconds() / 86400
        last = float(days.max())
        b.plot([0, total_days], [0, 0], color=GRID, lw=1.2, zorder=1)
        b.axvspan(last, total_days, ymin=0.3, ymax=0.7, color=PANEL, lw=0, zorder=0)
        b.annotate("", (total_days, 0.55), (last, 0.55), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
        b.text((last + total_days) / 2, 0.75, item["note"], ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        b.axvline(total_days, color=INK2, lw=1.3, ls=(0, (6, 4)))
        b.text(total_days * 0.992, -0.62, f"the log ends\n{end:%d %b %Y}", ha="right", va="top", fontsize=8.4, color=INK2, linespacing=1.15)
        b.text(0, -0.62, f"created\n{t0:%d %b %Y}", ha="left", va="top", fontsize=8.4, color=INK2, linespacing=1.15)
        b.set_xlim(-total_days * 0.03, total_days * 1.035)
        b.set_ylim(-1.6, 1.6)
        b.set_yticks([])
        b.set_xlabel("Days since the item was created")
        b.set_title("The same item until the end of the log", pad=20)
        _bare(b)
    used = [f for f in FAMILY_STYLE if any((it["events"].act.map(family_of) == f).any() for it in items)]
    _legend_marks(axes[0, 0], [(f, FAMILY_STYLE[f][0], FAMILY_STYLE[f][1]) for f in used], bbox_to_anchor=(-0.02, 1.27))
    _title(axes[0, 0], title, sub, pad=66)
    return fig


@_styled
def fig_share_bars(rows, title, sub, xlabel, highlight=(0,), left=0.36):
    """Horizontal bars of shares with the counts behind them. rows: [(label, numerator, denominator)]."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(W, 0.4 * n + 1.5))
    fig.subplots_adjust(left=left, right=0.8, top=1 - 0.9 / (0.4 * n + 1.5), bottom=0.55 / (0.4 * n + 1.5))
    y = np.arange(n)[::-1]
    for k, (yi, (label, a, b)) in enumerate(zip(y, rows)):
        share = a / b * 100 if b else 0
        ax.barh(yi, share, height=0.56, color=NAVY if k in highlight else OTHER)
        ax.text(share + 1.2, yi, "0%" if a == 0 else (f"{share:.1f}%" if share >= 0.05 else f"{share:.2f}%"), va="center", fontsize=9, fontweight="bold" if k in highlight else "normal")
        ax.text(1.02, yi, f"{_num(a)} of {_num(b)}", transform=ax.get_yaxis_transform(), fontsize=8.6, color=INK2, va="center")
    ax.set_yticks(y, [r[0] for r in rows], linespacing=1.12)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel)
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=10)
    return fig


@_styled
def fig_ratio(stats, near, title, sub, band=0.01):
    """Left: box plots of the invoice value divided by the value at creation for a few groups (logarithmic axis).
    Right: histogram of the invoice value divided by the sum of the service entry values for the first group.

    near: Series of that second ratio."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.28))
    fig.subplots_adjust(left=0.24, right=0.985, top=0.62, bottom=0.17)
    st = stats[::-1]
    _boxes(a, st, highlight=[len(st) - 1], width=0.5)
    for k, s in enumerate(st):
        if s["q3"] - s["q1"] < 1e-9:                        # all of the middle half has one value: draw it as a tick
            a.plot([s["med"]] * 2, [k - 0.25, k + 0.25], color=INK2, lw=3, solid_capstyle="butt", zorder=4)
        a.text(max(s["whishi"], s["med"]) * 1.14, k, f"median {s['med']:.1f}" if s["med"] < 10 else f"median {s['med']:.0f}", va="center", fontsize=8.8, fontweight="bold" if k == len(st) - 1 else "normal")
    a.set_xscale("log")
    a.minorticks_off()
    a.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    a.set_xlim(0.7, 400)
    a.axvline(1, color=INK2, lw=1.3, ls=(0, (6, 4)), zorder=1)
    a.text(1, 1.02, "equal amounts", transform=a.get_xaxis_transform(), fontsize=8.5, color=INK2, ha="center", va="bottom")
    a.set_yticks(range(len(st)), [f"{s['label']}\n{_num(s['n'])} items" for s in st], linespacing=1.15)
    a.set_ylim(-0.6, len(st) - 0.4)
    a.set_xlabel("Invoice value divided by value at creation\n(logarithmic axis)")
    a.set_title("Against the value at creation", pad=22)
    _grid(a, "x")
    _bare(a)
    v = np.asarray(near.dropna(), dtype=float)
    edges = np.logspace(-1, 1, 41)
    near_one = np.abs(v - 1) <= band
    h, _ = np.histogram(np.clip(v[~near_one], edges[0], edges[-1]), bins=edges)           # ratios beyond the axis are counted in the outer bars
    h_near, _ = np.histogram(v[near_one], bins=edges)
    b.bar(edges[:-1], h, width=np.diff(edges), align="edge", color=OTHER, edgecolor=SURFACE, lw=0.6)
    b.bar(edges[:-1], h_near, bottom=h, width=np.diff(edges), align="edge", color=NAVY, edgecolor=SURFACE, lw=0.6)
    h = h + h_near
    b.set_xscale("log")
    b.minorticks_off()
    b.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    k_near = int((np.abs(v - 1) <= band).sum())
    b.annotate(f"navy: {_num(k_near)} of {_num(len(v))} items\nwithin 1% of equal amounts", (1.1, h.max() * 0.6), (1.9, h.max() * 0.8), fontsize=8.8, va="center",
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    b.yaxis.set_major_formatter(lambda x, _: _num(x))
    b.set_ylabel("Items")
    b.set_xlabel("Invoice value divided by the sum of the service\nentry values (logarithmic axis)")
    b.set_title("Against the sum of the service entries", pad=22)
    _grid(b, "y")
    _bare(b, keep=("bottom", "left"))
    _title(a, title, sub, pad=60)
    return fig


@_styled
def fig_value_trace(ev, title, sub, lines, cap=None):
    """The events of one item in their order, each with the value recorded on it.

    ev: DataFrame with act, ts, val; lines: [(value, text)] reference lines; cap: values above it are cut and labelled."""
    ev = ev.reset_index(drop=True)
    n = len(ev)
    cap = cap or float(ev.val.max()) * 1.15
    fig, ax = plt.subplots(figsize=(W, 3.9))
    fig.subplots_adjust(left=0.085, right=0.8, top=0.76, bottom=0.3)
    for k, r in ev.iterrows():
        colour = FAMILY_STYLE[family_of(r.act)][0]
        shown = min(r.val, cap)
        ax.bar(k, shown, width=0.62, color=colour)
        if r.val > cap:
            ax.plot([k - 0.36, k + 0.36], [cap * 0.93, cap * 0.97], color=SURFACE, lw=3)
            ax.text(k, cap * 1.02, f"{r.val:,.0f}\n(bar cut)", ha="center", va="bottom", fontsize=8.4, linespacing=1.1)
        else:
            ax.text(k, shown + cap * 0.015, f"{r.val:,.0f}", ha="center", va="bottom", fontsize=8.8)
    for v, text in lines:
        ax.axhline(v, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=0)
        ax.text(1.012, v, text, transform=ax.get_yaxis_transform(), fontsize=8.6, color=INK2, va="center", linespacing=1.15)
    ax.set_xticks(range(n), [f"{short(a)}\n{t:%d %b}" for a, t in zip(ev.act, ev.ts)], fontsize=8.3, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, cap * 1.12)
    ax.yaxis.set_major_formatter(lambda x, _: _num(x))
    ax.set_ylabel("Value recorded on the event\n(euros after rescaling)")
    used = list(dict.fromkeys(family_of(a) for a in ev.act))
    _legend_patches(ax, [(f, FAMILY_STYLE[f][0]) for f in used], bbox_to_anchor=(-0.02, 1.0))
    _grid(ax, "y")
    _bare(ax, keep=("bottom", "left"))
    _title(ax, title, sub, pad=32)
    return fig


@_styled
def fig_change_timing(days, kinds, no_invoice, title, sub, lo=-200, hi=100, step=5, colour=NAVY):
    """Histogram of the days between a change of an order item and the first invoice receipt of the item, one panel per kind of change."""
    names = list(dict.fromkeys(kinds))
    fig, axes = plt.subplots(len(names), 1, figsize=(W, 1.75 * len(names) + 1.5), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=1 - 0.95 / (1.75 * len(names) + 1.5), bottom=0.55 / (1.75 * len(names) + 1.5), hspace=0.42)
    edges = np.arange(lo, hi + step, step)
    days, kinds = np.asarray(days, dtype=float), np.asarray(kinds)
    for ax, name in zip(np.atleast_1d(axes), names):
        d = days[(kinds == name) & np.isfinite(days)]
        h, _ = np.histogram(np.clip(d, lo, hi - 1e-9), bins=edges)
        ax.bar(edges[:-1], h, width=step, align="edge", color=[colour if e < 0 else OTHER for e in edges[:-1]], edgecolor=SURFACE, lw=0.5)
        ax.axvline(0, color=INK2, lw=1.3, ls=(0, (6, 4)))
        before, after = int((d < 0).sum()), int((d >= 0).sum())
        ax.text(lo + 4, 0.93, f"{_num(before)} changes before the first invoice receipt", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8.8, fontweight="bold")
        ax.text(hi - 2, 0.93, f"{_num(after)} at or after it", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=8.8, color=INK2)
        ax.text(1, 1.02, "first invoice receipt", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=8.3, color=INK2)
        ax.set_title(f"{name}: {_num(len(d))} changes on items with an invoice receipt, median {abs(np.median(d)):.0f} days {'before' if np.median(d) < 0 else 'after'} it", pad=6)
        ax.yaxis.set_major_formatter(lambda x, _: _num(x))
        ax.set_ylabel("Changes")
        _grid(ax, "y")
        _bare(ax, keep=("bottom", "left"))
    ax.set_xlabel("Days from the first invoice receipt of the item to the change (negative: the change came first)")
    ax.text(0.0, -0.42, f"Bars of {step} days; changes beyond the axis are counted in the outer bars. Not shown: {_num(no_invoice)} changes on items without an invoice receipt.",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK2)
    _title(np.atleast_1d(axes)[0], title, sub, pad=30)
    return fig


@_styled
def fig_day_hists(groups, lo, hi, title, sub, ncols=3, xmax=150, step=4, highlight=None, colour=NAVY):
    """Small multiples: distribution of the days from readiness to clearing for several groups, as shares of the items of the group.

    groups: [(name, values)]."""
    nrows = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, 1.85 * nrows + 1.3), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.985, top=1 - 1.05 / (1.85 * nrows + 1.3), bottom=0.5 / (1.85 * nrows + 1.3), hspace=0.62, wspace=0.08)
    edges = np.arange(0, xmax + step, step)
    for k, (ax, (name, v)) in enumerate(zip(axes.ravel(), groups)):
        v = np.asarray(pd.Series(v).dropna(), dtype=float)
        h, _ = np.histogram(np.clip(v, 0, xmax - 1e-9), bins=edges)
        ax.bar(edges[:-1], h / len(v) * 100, width=step, align="edge", color=colour if (highlight is None or k in highlight) else OTHER, edgecolor=SURFACE, lw=0.4)
        for x in (lo, hi):
            ax.axvline(x, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=3)
        ax.set_title(f"{name}\n", fontsize=9, pad=1)
        ax.text(0, 1.03, f"{_num(len(v))} items, median {np.median(v):.0f} days", transform=ax.transAxes, fontsize=8.2, color=INK2, va="bottom")
        _grid(ax, "y")
        _bare(ax, keep=("bottom", "left"))
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Days from readiness to clearing", fontsize=8.8)
    for row in axes:
        row[0].set_ylabel("Share of the items (%)", fontsize=8.8)
    _title(axes[0, 0], title, sub, pad=44)
    return fig


@_styled
def fig_median_pairs(rows, title, sub, xlabel, label_a, label_b, xmax=None, colour=NAVY, others=None):
    """Dumbbells of two medians per group. rows: [(label, value a, value b, note)]. The first row is drawn in `colour`, the further rows in `others` (default: `colour`)."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(W, 0.62 * n + 1.75))
    fig.subplots_adjust(left=0.2, right=0.66, top=1 - 1.12 / (0.62 * n + 1.75), bottom=0.55 / (0.62 * n + 1.75))
    y = np.arange(n)[::-1]
    for k, (yi, (label, a, b, note)) in enumerate(zip(y, rows)):
        shade = colour if k == 0 else (others or colour)
        ax.plot([b, a], [yi, yi], color=shade, lw=2.4, solid_capstyle="round", zorder=2)
        ax.scatter(b, yi, s=52, facecolor=SURFACE, edgecolor=INK2, lw=1.2, zorder=3)
        ax.scatter(a, yi, s=58, color=shade, edgecolor=SURFACE, lw=1.0, zorder=4)
        hi_, lo_ = max(a, b), min(a, b)
        ax.text(hi_ + 2, yi, f"{hi_:.0f}", va="center", ha="left", fontsize=9, fontweight="bold" if a >= b else "normal")
        ax.text(lo_ - 2, yi, f"{lo_:.0f}", va="center", ha="right", fontsize=9, color=INK2 if a >= b else INK)
        ax.text(1.04, yi, note, transform=ax.get_yaxis_transform(), fontsize=8.6, color=INK2, va="center", linespacing=1.15)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, xmax or max(max(r[1], r[2]) for r in rows) * 1.25)
    ax.set_xlabel(xlabel)
    _legend_marks(ax, [(label_a, colour if others is None else INK2, "o"), (label_b, SURFACE, "o")], bbox_to_anchor=(-0.02, 1.0))
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=32)
    return fig


@_styled
def fig_cumulative(pi_values, title, sub, unit, share=0.8, log=False, points=(), n_all=None, note_at=None, colour=NAVY):
    """Cumulative share of the total Priority Index held by the first k groups, groups in descending order of their Priority Index."""
    p = np.sort(np.asarray(pi_values, dtype=float))[::-1]
    p = p[p > 0]
    cum = np.cumsum(p) / p.sum() * 100
    k80 = int((cum < share * 100).sum() + 1)
    x = np.arange(1, len(p) + 1)
    fig, ax = plt.subplots(figsize=(W, 3.5))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.77, bottom=0.17)
    ax.plot(x, cum, color=colour, lw=2.2, zorder=3)
    ax.fill_between(x[:k80], cum[:k80], color=PANEL, zorder=1)
    ax.plot([x[0] if log else 0, k80], [cum[k80 - 1]] * 2, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=2)
    ax.plot([k80, k80], [0, cum[k80 - 1]], color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=2)
    ax.scatter([k80], [cum[k80 - 1]], s=46, color=colour, edgecolor=SURFACE, lw=1, zorder=4)
    of = f" of {_num(len(p))} with a positive Priority Index" + (f" ({_num(n_all)} {unit} scored)" if n_all else "")
    ax.annotate(f"{share:.0%} of the total Priority Index is passed with the {_num(k80)}{'th' if k80 > 3 else ['st', 'nd', 'rd'][k80 - 1]} of the {unit}:\n"
                f"the first {_num(k80)} hold {cum[k80 - 1]:.0f}%,{of}", (k80, cum[k80 - 1]), note_at or ((0.03, 0.72) if log else (0.2, 0.5)),
                textcoords="axes fraction", fontsize=8.8, va="top", ha="left", linespacing=1.2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, relpos=(1, 0.5) if log else (0, 1)))
    for k in points:
        if k < len(p) and k != k80:
            ax.scatter([k], [cum[k - 1]], s=30, facecolor=SURFACE, edgecolor=colour, lw=1.3, zorder=4)
            text = f"first {_num(k)}: {cum[k - 1]:.0f}%" if k > 1 else f"first: {cum[0]:.0f}%"
            if log:                                          # the curve bends upwards: the label stands above it, to the left of its point
                ax.annotate(text, (k, cum[k - 1]), (6, 8) if k == 1 else (-7, 6), textcoords="offset points", fontsize=8.5, ha="left" if k == 1 else "right", va="bottom")
            elif k < k80:                                    # the label stands to the right of the dashed line and is joined to its point
                ax.annotate(text, (k, cum[k - 1]), (k80 + 0.013 * len(p), cum[k - 1]), textcoords="data", fontsize=8.5, ha="left", va="center",
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=2, shrinkB=5))
            else:
                ax.annotate(text, (k, cum[k - 1]), (7, -9), textcoords="offset points", fontsize=8.5, ha="left", va="top")
    if log:
        ax.set_xscale("log")
        ax.minorticks_off()
        marks = [t for t in (1, 10, 100, 1000, 10000, 100000) if t <= len(p)]
        ax.set_xticks(marks, [f"{t:,}" for t in marks])
        ax.set_xlim(0.8, len(p) * 1.15)
    else:
        ax.set_xlim(0, len(p) * 1.02)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(f"Number of {unit}, in descending order of their Priority Index" + (" (logarithmic axis)" if log else ""))
    ax.set_ylabel("Cumulative share of the\ntotal Priority Index (%)")
    _grid(ax, "y")
    _bare(ax, keep=("bottom", "left"))
    _title(ax, title, sub, pad=26)
    return fig


@_styled
def fig_document_events(ev, names, title, sub):
    """Events of all items of one purchasing document by day and activity. Circle area: number of events on the day.

    ev: DataFrame with act and ts; names: activities in the order to draw. An activity without an event gets an empty row."""
    y = {a: k for k, a in enumerate(names[::-1])}
    g = ev.groupby([ev.ts.dt.floor("D"), "act"]).size().rename("n").reset_index()
    fig, ax = plt.subplots(figsize=(W, 0.62 * len(names) + 1.5))
    fig.subplots_adjust(left=0.24, right=0.975, top=1 - 0.95 / (0.62 * len(names) + 1.5), bottom=0.52 / (0.62 * len(names) + 1.5))
    for a in names:
        d = g[g.act == a].sort_values("ts")
        if d.empty:
            ax.axhspan(y[a] - 0.4, y[a] + 0.4, color=PANEL, lw=0, zorder=0)
            ax.text(0.5, y[a], "no event in the log", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=9.3, color=INK2, fontweight="bold")
            continue
        colour = FAMILY_STYLE[family_of(a)][0]
        big = d.sort_values("n", ascending=False)                                              # small circles are drawn last and stay visible on large ones
        ax.scatter(big.ts, [y[a]] * len(big), s=40 + big.n * 4.0, color=colour, edgecolor=SURFACE, lw=1.0, zorder=3)
        text = ";  ".join(f"{t:%d %b}: {n}" for t, n in zip(d.ts, d.n))
        ax.annotate(text, (d.ts.iloc[-1], y[a]), (20, 0), textcoords="offset points", fontsize=8.8, va="center", ha="left")
    ax.set_yticks(range(len(names)), names[::-1])
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_xlim(ev.ts.min() - pd.Timedelta(days=12), ev.ts.max() + pd.Timedelta(days=75))
    ax.set_xlabel("Day of the events")
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=10)
    return fig


@_styled
def fig_count_heat(table, title, sub, label, row_labels=None, col_labels=None, left=0.3, cell=0.36, pad=30, xlabel=None):
    """Heat map of counts with the numbers in the cells. table: DataFrame rows by columns."""
    fig, ax = plt.subplots(figsize=(W, cell * len(table) + 1.7))
    fig.subplots_adjust(left=left, right=0.98, top=1 - 1.1 / (cell * len(table) + 1.7), bottom=0.03)
    _heat(ax, table.to_numpy().astype(float), row_labels or list(table.index), col_labels or list(table.columns), label=label, shrink=0.8,
          fmt=lambda v: _num(v))
    if xlabel:
        ax.set_xlabel(xlabel)
        ax.xaxis.set_label_position("top")
    _title(ax, title, sub, pad=pad)
    return fig


# ---------------------------------------------------------------------------------------------- next steps, robustness, close
@_styled
def fig_action_board(rows, heads, widths, title, sub, size=8.7):
    """A board with one row per finding and one column per head. rows: lists of texts; widths: column widths that add up to 100."""
    per_unit = 1.78 * 8.7 / size                                       # characters that fit into one unit of width
    fit = lambda k, w: max(int((w - 2.4) * per_unit * (0.87 if k == 0 else 0.94)), 8)        # the first column is set in bold and holds fewer characters
    wrapped = [["\n".join(textwrap.fill(part, fit(k, w)) for part in t.split("\n")) for k, (t, w) in enumerate(zip(r, widths))] for r in rows]
    line = size * 1.24 / 72 / (W / 100)                               # height of one line of text in units
    heights = [max(c.count("\n") + 1 for c in r) * line + 2.6 for r in wrapped]
    gap, head_h, top = 0.9, 3.6, 8.0
    total = top + head_h + gap + sum(heights) + gap * len(rows) + 0.6
    fig, ax = _canvas(W, total * W / 100)
    ymax = ax.get_ylim()[1]
    xs = np.concatenate([[0], np.cumsum(widths)])
    y = ymax - top - head_h
    for k, h in enumerate(heads):
        ax.add_patch(FancyBboxPatch((xs[k] + 0.25, y), widths[k] - 0.5, head_h, boxstyle="round,pad=0,rounding_size=0.6", fc=NAVY, ec="none"))
        ax.text(xs[k] + 1.3, y + head_h / 2, h, fontsize=9.2, fontweight="bold", color=SURFACE, va="center")
    y -= gap
    for r, hh in zip(wrapped, heights):
        y -= hh
        for k, text in enumerate(r):
            ax.add_patch(FancyBboxPatch((xs[k] + 0.25, y), widths[k] - 0.5, hh, boxstyle="round,pad=0,rounding_size=0.6", fc=PANEL, ec="none"))
            ax.text(xs[k] + 1.3, y + hh - 1.3, text, fontsize=size, va="top", ha="left", linespacing=1.24, fontweight="bold" if k == 0 else "normal")
        y -= gap
    ax.text(0.3, ymax - 1.2, title, fontsize=13.5, fontweight="bold", family=SERIF, va="top")
    ax.text(0.3, ymax - 4.8, sub, fontsize=9.5, color=INK2, va="top", linespacing=1.25)
    return fig


@_styled
def fig_what_if(rows, title, sub, xlabel="Priority Index of the slice under the view (logarithmic axis)"):
    """Priority Index of a slice before and after the deviations of one finding are set to zero.

    rows: dicts with label, before, after, then (text about the slice that leads afterwards)."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(W, 0.74 * n + 1.75))
    fig.subplots_adjust(left=0.27, right=0.66, top=1 - 1.12 / (0.74 * n + 1.75), bottom=0.55 / (0.74 * n + 1.75))
    y = np.arange(n)[::-1]
    floor = 1.0
    for yi, r in zip(y, rows):
        b, a = max(r["before"], floor), max(r["after"], floor)
        colour = r.get("colour", NAVY)                       # the colour of the slice
        ax.annotate("", (a, yi), (b, yi), arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.0, shrinkA=4, shrinkB=5, mutation_scale=11), zorder=2)
        ax.scatter(b, yi, s=58, color=colour, edgecolor=SURFACE, lw=1.0, zorder=4)
        ax.scatter(a, yi, s=52, facecolor=SURFACE, edgecolor=colour, lw=1.5, zorder=4)
        ax.text(b, yi + 0.3, _num(r["before"]), va="bottom", ha="center", fontsize=9, fontweight="bold")
        ax.text(a, yi + 0.3, _num(r["after"]) if r["after"] >= 0.5 else "0", va="bottom", ha="center", fontsize=9)
        if r.get("next"):
            ax.scatter(r["next"], yi - 0.3, s=54, marker="D", color=OTHER, edgecolor=SURFACE, lw=1.0, zorder=3)     # drawn below the arrow: it belongs to another slice
            ax.text(r["next"] * 1.3, yi - 0.3, _num(r["next"]), va="center", ha="left", fontsize=8.6, color=INK2)
        ax.text(1.04, yi, r["then"], transform=ax.get_yaxis_transform(), fontsize=8.6, color=INK2, va="center", linespacing=1.15)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xlim(floor * 0.6, max(r["before"] for r in rows) * 3.2)
    marks = [t for t in (1, 10, 100, 1000, 10000) if t <= max(r["before"] for r in rows) * 3]
    ax.set_xticks(marks, ["0 to 1"] + [f"{t:,}" for t in marks[1:]])
    ax.set_yticks(y, [r["label"] for r in rows], linespacing=1.15)
    ax.set_ylim(-0.7, n - 0.2)
    ax.set_xlabel(xlabel)
    _legend_marks(ax, [("the slice as evaluated, in its colour", INK, "o"), ("the slice after the change", SURFACE, "o"), ("the largest other slice of the view after the change", OTHER, "D")],
                  bbox_to_anchor=(-0.6, 1.0))
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=32)
    return fig


@_styled
def fig_schemes(ss, views, title, sub, mark="spend x flow", ncols=3):
    """One panel per view: every slicing scheme as a dot at its number of slices and its concentration.

    ss: DataFrame with view, scheme, slices, concentration."""
    nrows = int(np.ceil(len(views) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, 2.05 * nrows + 1.45), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.985, top=1 - 1.15 / (2.05 * nrows + 1.45), bottom=0.5 / (2.05 * nrows + 1.45), hspace=0.42, wspace=0.08)
    for ax, v in zip(axes.ravel(), views):
        s = ss[ss.view == v]
        ax.scatter(s.slices, s.concentration * 100, s=20, color=OTHER, edgecolor=SURFACE, lw=0.4, zorder=2)
        r = s[s.scheme == mark].iloc[0]
        ax.scatter([r.slices], [r.concentration * 100], s=64, color=NAVY, edgecolor=SURFACE, lw=1.0, zorder=4)
        best = s.loc[s.concentration.idxmax()]
        if best.scheme != mark:
            ax.scatter([best.slices], [best.concentration * 100], s=64, facecolor="none", edgecolor=INK, lw=1.3, zorder=3)
        rank = int((s.concentration > r.concentration).sum()) + 1
        ax.set_title(f"{v}\n", fontsize=9, pad=1)
        ax.text(0, 1.03, f"spend area by flow type: {r.concentration:.0%}, place {rank} of {len(s)}", transform=ax.transAxes, fontsize=8.2, color=INK2, va="bottom")
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_ylim(0, 100)
        ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
        _grid(ax, "y")
        _bare(ax, keep=("bottom", "left"))
    for ax in axes.ravel()[len(views):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Slices of the scheme (logarithmic axis)", fontsize=8.8)
    for row in axes:
        row[0].set_ylabel("Concentration (%)", fontsize=8.8)
    axes[0, 0].legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=7.5, color=NAVY, label="spend area by flow type"),
                               plt.Line2D([], [], ls="", marker="o", ms=5.5, color=OTHER, label="other slicing schemes"),
                               plt.Line2D([], [], ls="", marker="o", ms=8.5, mfc="none", mec=INK, mew=1.3, label="scheme with the highest concentration")],
                      loc="lower left", bbox_to_anchor=(-0.02, 1.22), ncol=3, handletextpad=0.3, columnspacing=1.4, borderaxespad=0.1)
    _title(axes[0, 0], title, sub, pad=58)
    return fig


@_styled
def fig_settings(grid, star, rows, cols, title, sub, sizes=None):
    """Slices of the base shortlist of each view that are still on the shortlist under a changed setting.

    sizes: length of the base shortlist per view (default five). A star: the first three slices or their order differ."""
    grid = np.asarray(grid, dtype=float)
    sizes = np.asarray(sizes if sizes is not None else [5] * grid.shape[1], dtype=float)
    fig, ax = plt.subplots(figsize=(W, 0.36 * len(rows) + 1.75))
    fig.subplots_adjust(left=0.36, right=0.97, top=1 - 1.15 / (0.36 * len(rows) + 1.75), bottom=0.03)
    kept = grid / sizes * 100
    _heat(ax, kept, rows, [c.replace(" ", "\n") for c in cols], vmax=100, cells=False, label="Share of the base shortlist that is kept (%)", shrink=0.8, ticks=[0, 20, 40, 60, 80, 100])
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.0f} of {sizes[j]:.0f}" + ("*" if star[i][j] else ""), ha="center", va="center", fontsize=9, color=_ink_on(SEQ_BLUE(kept[i, j] / 100)))
    _title(ax, title, sub, pad=40)
    return fig


def group_priority(dev, labels, family, n_groups=None):
    """Priority Index of every group for integer group labels, computed as in wise_story.priority: the sum of the gaps of the
    scored cases of a group to the comparison reference of their set of cases (invoiced flows or consignment), where this sum is positive."""
    dev = np.asarray(dev, dtype=float)
    fam = pd.factorize(np.asarray(family))[0]
    ok = np.isfinite(dev)
    ref = np.array([dev[ok & (fam == f)].mean() if (ok & (fam == f)).any() else 0.0 for f in range(fam.max() + 1)])
    gap = np.where(ok, dev - ref[fam], 0.0)
    return np.clip(np.bincount(np.asarray(labels), weights=gap, minlength=n_groups or 0), 0, None)


def random_leaders(dev, sizes, family, runs=200, seed=11):
    """Largest Priority Index among groups of the given sizes when the cases are assigned to the groups at random, for `runs` assignments."""
    dev = np.asarray(dev, dtype=float)
    fam = pd.factorize(np.asarray(family))[0]
    ok = np.isfinite(dev)
    ref = np.array([dev[ok & (fam == f)].mean() if (ok & (fam == f)).any() else 0.0 for f in range(fam.max() + 1)])
    gap = np.where(ok, dev - ref[fam], 0.0)
    labels = np.repeat(np.arange(len(sizes)), np.asarray(sizes))
    rng = np.random.default_rng(seed)
    return np.array([np.bincount(rng.permutation(labels), weights=gap, minlength=len(sizes)).max() for _ in range(runs)])


@_styled
def fig_random(rows, title, sub):
    """Per view: the leading Priority Index of the real slices (diamond) and of groups of the same sizes with items assigned at random (box).

    rows: [(view, real leading Priority Index, name of the leading slice, array of leading values under random assignment)]."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(W, 0.52 * n + 1.75))
    fig.subplots_adjust(left=0.17, right=0.72, top=1 - 1.12 / (0.52 * n + 1.75), bottom=0.55 / (0.52 * n + 1.75))
    y = np.arange(n)[::-1]
    stats = [_box_stats(r[3], r[0]) for r in rows][::-1]
    _boxes(ax, stats, colour=OTHER, width=0.42)
    for yi, (view, real, name, rnd) in zip(y, rows):
        ax.scatter(real, yi, s=70, marker="D", color=SLICE_COLOUR.get(name, NAVY), edgecolor=SURFACE, lw=1.0, zorder=4)
        ax.text(real * 1.25, yi, _num(real), va="center", ha="left", fontsize=9, fontweight="bold")
        ax.plot([rnd.max()] * 2, [yi - 0.16, yi + 0.16], color=INK2, lw=1.6, zorder=3)                 # the largest of the runs
        ax.text(np.percentile(rnd, 95) * 1.2, yi + 0.3, f"median {np.median(rnd):.0f}, largest {rnd.max():.0f}", va="bottom", ha="center", fontsize=8.4, color=INK2)
        ax.text(1.04, yi, f"{nice(name)}\n{real / np.median(rnd):,.0f} times the median of the random groupings", transform=ax.get_yaxis_transform(), fontsize=8.6, color=INK2, va="center", linespacing=1.15)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax.set_xlim(1, max(r[1] for r in rows) * 4)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_ylim(-0.6, n - 0.25)
    ax.set_xlabel("Leading Priority Index (logarithmic axis)")
    _legend_marks(ax, [("the leading slice of the view, in its colour", INK, "D"), ("leading group under random assignment (box: middle half of the runs; whiskers: 5th to 95th percentile; tick: largest run)", OTHER, "s")],
                  bbox_to_anchor=(-0.02, 1.0))
    _grid(ax, "x")
    _bare(ax)
    _title(ax, title, sub, pad=32)
    return fig
