# Discrete Beckmann Transport on Products of Simplices

Code for the paper **"Discrete Beckmann Transport on Products of Simplices: Convergence, Sharp Commitment and a Schedule
Rule"** by Johannes Herter (2026). [Read the paper](https://johannesherter.com/papers/coarse-to-fine-beckmann).

Discrete Beckmann Transport Models (DBTM) generate a sequence in one step. A time-independent field on the probability
simplex carries every point to a vertex, and the end point of its flow is learned from data through a conservation
equation. The paper develops this theory on products of simplices with a separate schedule per block. This covers flat
DBTM and also *coarse-to-fine* codes, which write a token as a tuple of vertices of small simplices. The paper proves
the following:

- The flow converges for every block structure and every schedule.
- Commitment to a vertex has a sharp, non-asymptotic threshold.
- A closed-form schedule exponent `a*` maximises the training time spent on that decision.

This repository has the exact fields and posteriors, the Monte Carlo checks of the theorems, the training code and
the scripts for every figure and table.

![Beckmann transport on a product of simplices](assets/hero.webp)

*Figure 1 of the paper.* Top: the exact coarse-to-fine field on `Δ² × Δ²` and the training objective. Bottom: the
posterior entropy of a flat token and of the three levels of a coarse-to-fine code. The levels commit one after another
at the predicted times `t_k*`.

## Install

```bash
git clone https://github.com/hertjo/discrete-beckmann-transport.git
cd discrete-beckmann-transport
python -m venv .venv && source .venv/bin/activate
pip install -e .            # numpy, scipy, matplotlib: exact computations and figures
pip install -e ".[train]"   # adds torch: training, diagnostics and the cost benchmark
```

Python 3.10 or later. The scripts also run without installation; they add `src/` to the path themselves. Training
picks CUDA, then Apple MPS, then the CPU (override with `--device`).

## Layout

```
src/beckmann/
  fields.py        exact autonomous field on prod_k Δ^{v_k-1} (any sizes, exponents, data weights)
  posterior.py     exact block posterior, commitment threshold s_n = sqrt(2 log(n-1)), commitment time t*
  schedules.py     schedule rule a* and the z-ordered window packing of power schedules
  language.py      synthetic (cluster, word) Markov language with exact likelihood
  model.py         transformer transport map (one softmax per block)
  training.py      transport, boundary, level-wise anchor and refinement-in-loop losses; training loop
  sampling.py      coarse-to-fine refinement (Algorithm 1) and the token-level sampler
experiments/       one script per result; writes JSON/NPZ/TeX to results/
figures/           plotting scripts; read results/ and write PDFs to figures/out/
assets/            README image
```

## Paper results and scripts

Run every script from the repository root. Timings were measured on an Apple M-series laptop (CPU for the exact
computations, MPS GPU for training).

| Paper | Compute | Plot | Time |
|---|---|---|---|
| Fig. 1, top: exact field on Δ²×Δ² | `experiments/exact_fields.py` | `figures/fig_field.py` | 20 s |
| Fig. 1, bottom: staggered commitment of a 3-level code | `experiments/commitment_entropy.py` | `figures/fig_entropy.py` | 5 s |
| Fig. 2 and Remark on Γ: commitment under correlation | `experiments/correlated.py` | `figures/fig_correlated.py` | 20 s |
| Fig. 3: the threshold sharpens with n | `experiments/threshold_mc.py` | `figures/fig_threshold.py` | 30 s |
| Fig. 4: dynamics of the coarse-to-fine flow on Δ²×Δ¹ | `experiments/flow_dynamics.py` | `figures/fig_dynamics.py` | 25 s |
| Fig. 5: flat DBTM field on Δ² | `experiments/exact_fields.py` | `figures/fig_simplex.py` | (above) |
| Fig. 6: refinement with exact posteriors | uses `results/field_duoprism.json` | `figures/fig_refine.py` | 5 s |
| Fig. 7 (app.): flow order and arrival times | `experiments/flow_order.py` | `figures/fig_flow_order.py` | 16 min |
| Table 1: window shares of packed schedules | `experiments/tab_packing.py` | printed | 2 s |
| Table 2: schedule rule on flat DBTM | `experiments/run_trained.sh` + `experiments/tables.py` | `results/tab_schedule.tex` | about 3 h for all runs (2 in parallel) |
| Table 3: coarse-to-fine vs flat DBTM | same runs as Table 2 | `results/tab_trained.tex` | (above) |
| Sec. 7.2: cluster validity and gap filling | `experiments/level_diagnostics.py` (after the runs) | printed | 1 min |
| Table 4: cost of a training step | `experiments/run_cost.sh` (`cost_benchmark.py`) | `results/cost.jsonl` | 5 min |
| Table 5 (app.): tightness of the embedding bottleneck | `experiments/tab_bottleneck.py` | printed | 5 s |
| Exponents `a* = 1.50` and `a = (1.92, 1.09)` | `experiments/schedule_exponents.py` | printed | 1 s |
| Convergence theorem: numerical checks | `experiments/convergence_checks.py` | `results/convergence.json` | 4 min |
| Noise-memory identity (app.) | `experiments/noise_memory_check.py` | `results/noise_memory.json` | 40 s |

Most scripts have a `--quick` flag (or `--n`) for a smaller run that finishes in seconds.

### Exact computations and figures

```bash
python experiments/threshold_mc.py
python experiments/commitment_entropy.py
python experiments/exact_fields.py
python experiments/flow_dynamics.py
python experiments/correlated.py
python experiments/flow_order.py
for f in figures/fig_*.py; do python "$f"; done     # PDFs in figures/out/
```

### Trained models (Tables 2 and 3)

The language has 32 clusters × 32 words (`V = 1,024`), two valid successors per cluster and per (cluster, previous
word), and sequences of length 8. Its entropy rate is 1.89 nats per token. `run_trained.sh` trains 12 models for 30k
steps each:

- flat DBTM with `a = 1` and `a* = 1.497`, width 64, seeds 0 to 2;
- the coarse-to-fine code with `a = (1, 1)` and `a = (1.924, 1.091)`, width 96, matching the parameter count
  (238k against 233k);
- each of the four codes again with refinement-in-loop training.

After the runs, `run_trained.sh` writes both tables. Runs that are already finished are skipped.

```bash
PY=python JOBS=2 bash experiments/run_trained.sh      # results/runs/*.json, *.pt, results/tab_*.tex
python experiments/level_diagnostics.py               # cluster/word validity, gap filling, refinement trace
```

A single run, or a smoke test of the whole pipeline with a few steps, goes into a separate directory:

```bash
python experiments/train.py --config flat:a=1.497 --d 64 --steps 30000 --tag _std --save
STEPS=100 NSAMP=200 DBT_RESULTS=/tmp/dbt-smoke bash experiments/run_trained.sh
```

Codes are given as `flat:a=<a>` or `c2f:a=<a1>,<a2>`. The two-level code is energy-matched, with vertex scale
`2^{-1/2}`.

### Cost benchmark (Table 4)

```bash
PY=python bash experiments/run_cost.sh     # one process per configuration, results/cost.jsonl
```

The benchmark reports parameters, the median step time, peak memory (MPS or CUDA) and the time of one evaluation of
the map. It covers `V` in {4,096, 16,384, 50,257} and the flat, `K = 2` and `K = 3` codes, each with a small trunk and
a GPT-2-small-sized trunk.

## Reproducibility notes

- Nothing generated is checked in: no run JSONs, checkpoints, figures or tables. Every script above recreates its
  output. Checkpoints (`*.pt`, 0.5 to 1 MB each) are written by `run_trained.sh --save` and read by
  `level_diagnostics.py`.
- The exact computations are seeded and deterministic. Training is seeded, but GPU kernels are not bitwise
  deterministic, so trained numbers can differ from the paper in the last digit.
- The final layouts of Figure 1, Figure 4 and Figure 5 in the paper were drawn with
  [Splinx](https://github.com/hertjo/splinx), the author's figure tool ([docs](https://splinx-docs.vercel.app/docs)).
  The data behind them comes from the scripts in `experiments/`. The scripts in `figures/`
  plot the same data with matplotlib alone, so you do not need Splinx to reproduce anything.

## Citation

```bibtex
@misc{herter2026beckmann,
  author = {Johannes Herter},
  title  = {Discrete {B}eckmann Transport on Products of Simplices: Convergence, Sharp Commitment and a Schedule Rule},
  year   = {2026},
  url    = {https://johannesherter.com/papers/coarse-to-fine-beckmann}
}
```

## License

MIT, see [LICENSE](LICENSE).
