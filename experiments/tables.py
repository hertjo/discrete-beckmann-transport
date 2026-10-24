"""LaTeX tables for the trained experiments (Table 2 and Table 3) from results/runs/*.json.

Table 2, schedule rule on flat DBTM: three seeds of standard training (Algorithm 1 at k = 1, 4) and seed 0 with
refinement-in-loop training (token-level sampler at k = 4, 8). Table 3: coarse-to-fine against flat DBTM at
matched parameters (seed 0). Writes results/tab_schedule.tex and results/tab_trained.tex and prints the headline
numbers of Section 7.2.

Usage: python experiments/tables.py
"""
import json

import numpy as np

import _paths

R = _paths.RESULTS / "runs"
pct = lambda x: 100 * x
ident = lambda x: x


def J(stem):
    return json.load(open(R / f"{stem}.json"))


def ms(vals, scale=pct, nd=1):
    v = np.array([scale(x) for x in vals])
    if len(v) == 1:
        return f"${v[0]:.{nd}f}$"
    return f"${v.mean():.{nd}f}\\pm{v.std(ddof=1):.{nd}f}$"


std = {a: [f"flat_a{a}_V1024_d64_L8_s{s}_std" for s in (0, 1, 2)] for a in ("1", "1.497")}
ril = {a: f"flat_a{a}_V1024_d64_L8_s0_ril" for a in ("1", "1.497")}
rows, runs = [], {}
for a, lab in (("1", r"linear, $a=1$ \cite{tang2026dbtm}"), ("1.497", r"\cref{cor:arule}, $a^\star=1.50$")):
    rs = [J(f) for f in std[a] if (R / f"{f}.json").exists()]
    runs[a] = rs
    t = J(ril[a])["eval_token"]
    rows.append(f"{lab} & {ms([r['eval']['1']['valid_transition'] for r in rs])} & "
                f"{ms([r['eval']['4']['valid_transition'] for r in rs])} & {ms([r['eval']['4']['nll'] for r in rs], ident, 2)} & "
                f"${pct(t['4']['valid_transition']):.1f}$ & ${pct(t['8']['valid_transition']):.1f}$ & "
                f"${pct(t['8']['valid_sequence']):.1f}$ & ${t['8']['nll']:.2f}$\\\\")
nseed = len(runs["1"])
tab1 = (r"""\begin{table}[t]
  \centering
  \caption{\textbf{The schedule rule on flat DBTM} ($V=1{,}024$, width $64$, $233$k parameters, $\sigma=1$, $30$k steps). Left:
  without refinement-in-loop training, mean $\pm$ standard deviation over """ + str(nseed) + r""" seeds; samples from \cref{alg:refine} after
  $1$ and $4$ evaluations. Right: with refinement-in-loop training (seed $0$), token-level sampler after $4$ and $8$ evaluations.
  Valid transitions and sequences in \%, NLL in nats per token under the true chain (data: $1.89$).}
  \label{tab:schedule}
  \small
  \setlength{\tabcolsep}{4.5pt}
  \begin{tabular}{lccc|cccc}
    \toprule
    & \multicolumn{3}{c|}{standard training} & \multicolumn{4}{c}{refinement in the loop}\\
    schedule & trans.\ $k{=}1$ & trans.\ $k{=}4$ & NLL $k{=}4$ & trans.\ $k{=}4$ & trans.\ $k{=}8$ & seq.\ $k{=}8$ & NLL $k{=}8$\\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")

cases = [(r"flat DBTM, $a=1$", "flat_a1_V1024_d64_L8_s0_std", "flat_a1_V1024_d64_L8_s0_ril"),
         (r"flat DBTM, $a^\star=1.50$", "flat_a1.497_V1024_d64_L8_s0_std", "flat_a1.497_V1024_d64_L8_s0_ril"),
         (r"coarse-to-fine, $a=(1,1)$", "c2f_a1-1_V1024_d96_L8_s0_std", "c2f_a1-1_V1024_d96_L8_s0_ril"),
         (r"coarse-to-fine, $a=(1.92,1.09)$", "c2f_a1.924-1.091_V1024_d96_L8_s0_std", "c2f_a1.924-1.091_V1024_d96_L8_s0_ril")]
rows = []
for lab, f0, f1 in cases:
    r0, r1 = J(f0), J(f1)
    e0, e1, t1 = r0["eval"], r1["eval"], r1["eval_token"]
    rows.append(f"{lab} & {r0['nparam'] / 1000:.0f}k & ${pct(e0['1']['valid_transition']):.1f}$ & ${pct(e0['4']['valid_transition']):.1f}$ & "
                f"${pct(e1['4']['valid_transition']):.1f}$ & ${pct(t1['4']['valid_transition']):.1f}$ & ${pct(t1['8']['valid_transition']):.1f}$ & "
                f"${pct(t1['8']['valid_sequence']):.1f}$\\\\")
tab2 = (r"""\begin{table}[t]
  \centering
  \caption{\textbf{Coarse-to-fine against flat DBTM at matched parameters} ($V=1{,}024=32\times32$, seed $0$, $30$k steps; flat
  width $64$, coarse-to-fine width $96$, energy-matched). Valid transitions (trans.) and sequences (seq.) in \%. Standard
  training: \cref{alg:refine}. Refinement in the loop: \cref{alg:refine} at $k=4$, and the token-level rule at $k=4,8$.}
  \label{tab:trained}
  \small
  \setlength{\tabcolsep}{3.4pt}
  \begin{tabular}{lc|cc|cccc}
    \toprule
    & & \multicolumn{2}{c|}{standard training} & \multicolumn{4}{c}{refinement in the loop}\\
    model & params & trans.\ $k{=}1$ & trans.\ $k{=}4$ & blocks $k{=}4$ & tokens $k{=}4$ & tokens $k{=}8$ & seq.\ $k{=}8$\\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
(_paths.RESULTS / "tab_schedule.tex").write_text(tab1)
(_paths.RESULTS / "tab_trained.tex").write_text(tab2)
print(tab1)
print(tab2)

v4 = lambda rs: 100 * np.mean([r["eval"]["4"]["valid_transition"] for r in rs])
rl, ro = J(ril["1"])["eval_token"]["8"], J(ril["1.497"])["eval_token"]["8"]
lower = all(o["eval"]["4"]["nll"] < l["eval"]["4"]["nll"] for o, l in zip(runs["1.497"], runs["1"]))
print(f"valid transitions at k=4: {v4(runs['1']):.1f}% (a=1) -> {v4(runs['1.497']):.1f}% (a*); NLL lower in every seed: {lower}")
print(f"valid sequences at k=8 with RIL: {100 * rl['valid_sequence']:.1f}% -> {100 * ro['valid_sequence']:.1f}%, "
      f"removes {100 * (ro['valid_sequence'] - rl['valid_sequence']) / (1 - rl['valid_sequence']):.0f}% of invalid sequences")
