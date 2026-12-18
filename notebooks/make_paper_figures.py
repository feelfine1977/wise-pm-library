"""Draws the Section 4 figures of the WISE paper from the BPIC'19 log.

    python make_paper_figures.py <path to BPI_Challenge_2019.csv> [output folder]

The two norms mirror Sections 4.2 and 4.3 of WISE_BPIC19_Evaluation_Story.ipynb.
Both notebooks and this script draw Figures 4–9 with wise_v6_figures.
The script also writes finding_rates_paper for callers of the previous release.
"""
import pathlib
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wise_v6_figures as v6
import wise_story as ws
from wise_notebook_display import save_heatmap_pdf

PAPER = {"Flow": ("Logistics, DF1", 986.4), "Value": ("Logistics, DF1", 1200.0), "Timeliness": ("Packaging, DF2", 15465.1),
         "Rework": ("Trading & End Products, DF2", 458.3), "Compliance": ("Logistics, DF1", 690.6),
         "Payment performance": ("Packaging, DF2", 3940.8)}


def first_norm(F):
    """First pass for the document review and the two-pass workflow."""
    excess = (F.v_ir - F.v_cre).clip(lower=0) / np.maximum(F.v_cre.abs(), 1e-9)
    return {
        "A1": ("Flow", F.threeway | F.con, None, F.n_gr == 0),
        "A2": ("Flow", F.invoiced, None, F.n_ir == 0),
        "A3": ("Flow", F.invoiced & (F.n_ir > 0), None, F.n_clr == 0),
        "A4": ("Flow", F.df1, F.t_ir.notna() & F.t_gr.notna(), F.t_ir < F.t_gr),
        "A5": ("Flow", F.threeway & (F.n_clr > 0), F.t_clr.notna() & ((F.n_gr == 0) | F.t_gr.notna()),
               (F.n_gr == 0) | (F.t_clr < F.t_gr)),
        "A6": ("Flow", F.con, None, (F.n_ir > 0) | (F.n_clr > 0)),
        "B1": ("Value", F.threeway, F.v_gr.notna() & F.v_ir.notna(), ws.ramp(ws.rel(F.v_gr, F.v_ir), .01, 1.)),
        "B2": ("Value", F.threeway, F.v_ir.notna() & F.v_cre.notna(), ws.ramp(ws.rel(F.v_ir, F.v_cre), .01, 1.)),
        "B3": ("Value", F.two_way, F.v_ir.notna() & F.v_cre.notna(), ws.ramp(excess, .01, 1.)),
        "B4": ("Value", F.invoiced, F.v_ir.notna() & F.v_clr.notna(), ws.ramp(ws.rel(F.v_clr, F.v_ir), .01, 1.)),
        "C1": ("Invoice rework", F.invoiced, None, (F.n_canc / 3).clip(upper=1)),
        "C2": ("Invoice rework", F.invoiced, None, (F.n_memo / 3).clip(upper=1)),
    }


def refined_norm(F, H=90, ramp_quantiles=(0.5, 0.9), tolerance=0.01, K=3):
    live = ~F.deleted
    mature = lambda anchor, days=H: anchor.notna() & (anchor + pd.Timedelta(days=days) <= ws.END)
    excess = (F.v_ir - F.v_cre).clip(lower=0) / np.maximum(F.v_cre.abs(), 1e-9)
    pairs = pd.concat([ws.rel(F.v_gr, F.v_ir).where(F.threeway), ws.rel(F.v_ir, F.v_cre).where(F.threeway),
                       ws.rel(F.v_clr, F.v_ir), excess.where(F.two_way)], axis=1)
    t_scope = live & F.invoiced & F.ready.notna()
    t_eval = F.days.notna() & mature(F.ready, max(H, 100))
    lo, hi = tuple(F.days[(t_scope & t_eval).to_numpy()].quantile(list(ramp_quantiles)))
    return {
        "A1": ("Flow", live & (F.threeway | F.con), mature(F.t_cre), F.n_gr == 0),
        "A2": ("Flow", live & F.invoiced & (~F.df1 | (F.n_gr > 0)), mature(F.t_gr.where(F.df1, F.t_cre)), F.n_ir == 0),
        "A3": ("Flow", live & F.invoiced & (F.n_ir > 0) & (F.two_way | (F.n_gr > 0)), mature(F.ready), F.n_clr == 0),
        "A4": ("Flow", live & F.df1, F.t_ir.notna() & F.t_gr.notna(), F.t_ir < F.t_gr),
        "A5": ("Flow", live & F.threeway & (F.n_clr > 0) & (F.n_ir > 0), F.t_clr.notna() & ((F.n_gr == 0) | F.t_gr.notna()),
               (F.n_gr == 0) | (F.t_clr < F.t_gr)),
        "A6": ("Flow", live & F.con, None, (F.n_ir > 0) | (F.n_clr > 0)),
        "B1": ("Value", live & F.invoiced, pairs.notna().any(axis=1), ws.ramp(pairs.max(axis=1), tolerance, 1.0)),
        "T1": ("Timeliness", t_scope, t_eval, ws.ramp(F.days, lo, hi)),
        "C1": ("Rework", live & F.invoiced, None, (F.n_canc / K).clip(upper=1)),
        "C2": ("Rework", live & F.invoiced, None, (F.n_memo / K).clip(upper=1)),
        "C3": ("Rework", live, None, (F.n_edit / K).clip(upper=1)),
        "C4": ("Rework", live & (F.threeway | F.con), None, (F.n_rev / K).clip(upper=1)),
    }


def save(figure, stem, dpi=300, pad=.04, *, heatmap=False, png=True):
    try:
        if heatmap:
            save_heatmap_pdf(figure, stem.with_suffix(".pdf"), pad_inches=pad)
        else:
            figure.savefig(stem.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight", pad_inches=pad)
        if png:
            figure.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=pad)
    finally:
        plt.close(figure)


def main(src, out):
    if ws.sha256(src) != ws.SHA256:
        raise ValueError("The input differs from the published BPIC'19 CSV. See README.md for the expected file.")
    ws.style()
    F = ws.load(src)
    initial = ws.assess(first_norm(F))
    equal = dict.fromkeys(initial.layers, 1)
    first_views = {"Overall": equal, **{layer: {**equal, layer: 3} for layer in initial.layers}}
    scores = {v: ws.case_deviation(initial, w) for v, w in first_views.items()}
    pi1 = {v: ws.priority(p, F.key["spend_flow"]) for v, p in scores.items()}
    docs1 = ws.priority(scores["Overall"], F.key["document"])

    A = ws.assess(refined_norm(F))
    layers = A.layers
    views = {**{l: {l: 1} for l in layers}, "Compliance": {"Flow": 1, "Value": 1, "Rework": 1},
             "Payment performance": dict.fromkeys(layers, 1)}
    dev = {v: ws.case_deviation(A, w) for v, w in views.items()}
    key = F.key["spend_flow"]
    pi = {v: ws.priority(dev[v], key, F.family) for v in views}
    for v, (s, value) in PAPER.items():
        got = (ws.nice(pi[v].index[0]), round(float(pi[v].PI.iloc[0]), 1))
        assert got == (s, value), f"{v}: computed {got}, paper {(s, value)}"
    priorities = v6.priority_table(F, pi)
    rates = v6.rate_table(F, A, pi)
    counts = v6.cancellation_table(F)
    assert initial.table.at["A2", "violated"] == 25857 and A.table.at["A2", "violated"] == 7931
    assert priorities.shape == (7, 6) and len(rates) == 44
    service = v6.service_table(F, A)
    assert service.to_numpy().tolist() == [[437, 956, 1393], [262, 170, 432], [699, 1126, 1825]]
    assert counts.at["Total", "Total"] == 817 and counts.attrs["documents"] == 170

    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save(v6.fig_workflow(F, initial, A, pi1, dev, pi, docs1), out / "evaluation_workflow")
    save(v6.fig_priorities(priorities), out / "slice_priorities", dpi=220, pad=.1, heatmap=True)
    save(v6.fig_rates(rates), out / "finding_rates", dpi=220, pad=.1, heatmap=True)
    save(v6.fig_invoice_trail(F, A, pi, views), out / "explanation_path")
    save(v6.fig_service_amounts(F, A), out / "service_amounts")
    save(v6.fig_cancellations(counts), out / "cancellations", dpi=220, pad=.1, heatmap=True)
    compliance = v6.compliance_table(F, A, pi, views)
    save(v6.fig_compliance_heatmaps(compliance, rates), out / "compliance_heatmaps", heatmap=True, png=False)
    save(v6.fig_service_heatmap(service), out / "service_heatmap", heatmap=True, png=False)
    # Keep the older Figure 6 filename without generating a second chart.
    for suffix in (".pdf", ".png"):
        shutil.copyfile(out / ("finding_rates" + suffix), out / ("finding_rates_paper" + suffix))

    for view, constraint in [("Flow", "A2"), ("Value", "B1"), ("Rework", "C3"), ("Timeliness", "T1")]:
        leader = priorities[view].idxmax()
        row = rates.loc[(leader, constraint)]
        print(f"{constraint}  {ws.nice(leader):30s} {row['Deviations']:,.0f} of {row['Evaluated']:,.0f}  "
              f"{row['Rate']:.1%} vs {row['Elsewhere rate']:.1%} elsewhere")
    print("Figures 4–9 written to", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else HERE / "figures")
