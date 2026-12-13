"""Draws the Section 4 figures of the WISE paper from the BPIC'19 log.

    python make_paper_figures.py <path to BPI_Challenge_2019.csv> [output folder]

`refined_norm` repeats the refined process norm of WISE_BPIC19_Evaluation_Story.ipynb (Section 5 there).
The run stops if the leading priorities differ from the values quoted in the paper, so a change in the
notebook that is not repeated here is noticed.
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wise_paper_figures as wp
import wise_story as ws

PAPER = {"Flow": ("Logistics, DF1", 986.4), "Value": ("Logistics, DF1", 1200.0), "Timeliness": ("Packaging, DF2", 15465.1),
         "Rework": ("Trading & End Products, DF2", 458.3), "Compliance": ("Logistics, DF1", 690.6),
         "Payment performance": ("Packaging, DF2", 3940.8)}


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


def main(src, out):
    F = ws.load(src)
    A = ws.assess(refined_norm(F))
    P = ws.layer_deviation(A)
    layers = list(P.columns)
    views = {**{l: {l: 1} for l in layers}, "Compliance": {"Flow": 1, "Value": 1, "Rework": 1},
             "Payment performance": dict.fromkeys(layers, 1)}
    dev = {v: ws.case_deviation(A, w) for v, w in views.items()}
    key = F.key["spend_flow"]
    pi = {v: ws.priority(dev[v], key, F.family) for v in views}
    for v, (s, value) in PAPER.items():
        got = (ws.nice(pi[v].index[0]), round(float(pi[v].PI.iloc[0]), 1))
        assert got == (s, value), f"{v}: computed {got}, paper {(s, value)}"
    findings = [("Invoice receipt missing (A2)", "Logistics | DF1", "A2"),
                ("Recorded amounts disagree (B1)", "Logistics | DF1", "B1"),
                ("Price or quantity changed (C3)", "Trading & End Products | DF2", "C3"),
                ("Clearing slower than the log median (T1)", "Packaging | DF2", "T1")]
    case = next(c for c in F.idx if c.startswith("4508046750_00010"))
    d = wp.collect(F, A, P, views, dev, pi, key, F.family, case=case, findings=findings)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wp.save(wp.fig_workflow(d), out / "evaluation_workflow")
    wp.save(wp.fig_explanation_path(d), out / "explanation_path")
    wp.save(wp.fig_findings(d["findings"]), out / "finding_rates_paper")
    for r in d["findings"]:
        print(f"{r['label']:45s} {r['slice']:30s} {r['violated']:>7,} of {r['evaluated']:>7,}  {r['rate']:.1%} vs {r['other']:.1%}")
    print("figures written to", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else HERE / "figures")
