"""Commitment under correlated data (Figure 2 and Remark "What the window share does not show").

Part 1 (weighted threshold): one block with n = 1000 vertices and a Zipf marginal p_j ~ 1/j,
    pi_star = 1 / (1 + sum_{j != i*} w_j exp(rho (g_j - g_*) - rho^2)),  w_j = p_j / p_{i*}.
Estimates E[pi_star] for a frequent, a middle and a rare true symbol, the predicted crossover rho_w solving
rho (rho - s) = log wbar, and counts violations of the probabilistic bound.

Part 2 (correlated hierarchical code): K = 2 levels, 3 clusters with 3, 3 and 2 words (V = 8), L = 3 positions
drawn from a token Markov chain with positive transitions, a = (5, 1), sigma = 0.55. At each t the exact posterior
over all 8^3 sequences is computed by enumeration, and for the middle position the script checks
  - the sandwich |Delta_j| <= log Gamma + D_F for the coarse block,
  - the mixture inequality 1 - pi*_tok <= (1 - pi*_c) + max_o (1 - P(i* | o, x)) for the token,
  - the two-level bounds with the realised evidence range (u = 3, u' = 4).

Usage: python experiments/correlated.py [--quick]   -> results/correlated.json
"""
import argparse
import itertools
import json

import numpy as np

import _paths

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="60 draws per point")
args = ap.parse_args()
rng = np.random.default_rng(1)


def lse(z, axis=None):
    m = np.max(z, axis=axis, keepdims=True)
    out = m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))
    return out.squeeze(axis) if axis is not None else float(out.ravel()[0])


# ------------------------------------------------------------------ part 1: Zipf weights
N = 1000
p = 1.0 / np.arange(1, N + 1)
p /= p.sum()
RANKS = [1, 30, 1000]
S1 = np.sqrt(2 * np.log(N - 1))
R = np.linspace(0.0, 2.2, 45)
T1 = 60 if args.quick else 400
U, UP = 1.5, 2.0
part1 = {}
for rk in RANKS:
    i_star = rk - 1
    w = np.delete(p / p[i_star], i_star)
    lw = np.log(w)
    wbar = w.mean()
    rows, viol, cnt = [], 0, 0
    for r in R:
        rho = r * S1
        G = rng.standard_normal((T1, N))
        z = rho * (np.delete(G, i_star, axis=1) - G[:, [i_star]]) - rho**2 + lw
        L = lse(z, axis=1)
        pis = 1.0 / (1.0 + np.exp(np.minimum(L, 700)))
        one_minus = np.exp(L - np.logaddexp(0.0, L))
        if rho >= S1 + 2 * U:
            bound = wbar * np.exp(UP - rho * (rho - S1 - 2 * U))
            viol += int((one_minus > bound).sum())
            cnt += T1
        rows.append([float(r), float(pis.mean()), float(np.quantile(pis, 0.1)), float(np.quantile(pis, 0.9))])
    disc = S1**2 + 4 * np.log(wbar)
    rho_w = (S1 + np.sqrt(disc)) / 2 if disc >= 0 else float("nan")
    part1[str(rk)] = {"p_star": float(p[i_star]), "wbar": float(wbar), "rho_w_over_s": float(rho_w / S1), "rows": rows,
                      "violations": viol, "trials_above": cnt, "allowed_rate": float(2 * np.exp(-U**2 / 2) + np.exp(-UP))}
    print(f"rank {rk}: p*={p[i_star]:.2e} wbar={wbar:.3g} rho_w/s={rho_w / S1:.3f} viol {viol}/{cnt} (allowed rate {2*np.exp(-U**2/2)+np.exp(-UP):.3f})")

# ------------------------------------------------------------------ part 2: correlated hierarchical code
CLUSTERS = [3, 3, 2]                      # words per cluster; cluster 3 has an unused fine index
TOK = [(c, w) for c, n in enumerate(CLUSTERS) for w in range(n)]
V, V1, V2, LPOS = len(TOK), 3, 3, 3
P_tr = 0.5 * rng.dirichlet(np.full(V, 2.0), size=V) + 0.5 / V   # positive transitions
evals, evecs = np.linalg.eig(P_tr.T)
pi0 = np.real(evecs[:, np.argmin(abs(evals - 1))]); pi0 /= pi0.sum()
SEQ = np.array(list(itertools.product(range(V), repeat=LPOS)))          # 512 x 3
logpi = np.log(pi0[SEQ[:, 0]]) + sum(np.log(P_tr[SEQ[:, l], SEQ[:, l + 1]]) for l in range(LPOS - 1))
CL = np.array([t[0] for t in TOK]); WD = np.array([t[1] for t in TOK])
SEQ_C, SEQ_W = CL[SEQ], WD[SEQ]
MID = 1

# exact constants for the middle position
# Gamma_c: max over contexts r (tokens at other positions) of max_{c,c'} P(c_mid = c | r) / P(c_mid = c' | r)
joint = np.exp(logpi).reshape(V, V, V)
Pc_r = np.zeros((V, V, V1))
for c in range(V1):
    Pc_r[:, :, c] = joint[:, CL == c, :].sum(axis=1)
Gamma_c = float((Pc_r.max(axis=2) / Pc_r.min(axis=2)).max())
# Gamma_f: max over (c, r) of max_{w,w' in S(c)} P(w | c, r) / P(w' | c, r)
Gamma_f = 1.0
for c in range(V1):
    idx = np.where(CL == c)[0]
    sub = joint[:, idx, :]
    Gamma_f = max(Gamma_f, float((sub.max(axis=1) / sub.min(axis=1)).max()))
print(f"Gamma_c = {Gamma_c:.3f}, Gamma_f = {Gamma_f:.3f}")

UU, UUP = 3.0, 4.0
A = (5.0, 1.0)
SIG = 0.55
TS = np.linspace(0.02, 0.96, 40)
T2 = 60 if args.quick else 400


def rho_of(t, a):
    return ((1 - t) ** (-a) - 1) / SIG


rows2, sandwich_ok, mixture_ok, total = [], 0, 0, 0
wviol_c = wcnt_c = wviol_f = wcnt_f = 0
for t in TS:
    al = [(1 - t) ** a for a in A]
    be = [(1 - x) / (x**2 * SIG**2) for x in al]
    rc, rf = rho_of(t, A[0]), rho_of(t, A[1])
    om_c, om_f = [], []
    for _ in range(T2):
        k = rng.choice(len(SEQ), p=np.exp(logpi) / np.exp(logpi).sum())
        true_c, true_w = SEQ_C[k], SEQ_W[k]
        xc = (1 - al[0]) * np.eye(V1)[true_c] + al[0] * SIG * rng.standard_normal((LPOS, V1))
        xf = (1 - al[1]) * np.eye(V2)[true_w] + al[1] * SIG * rng.standard_normal((LPOS, V2))
        ll = logpi + sum(be[0] * xc[l, SEQ_C[:, l]] + be[1] * xf[l, SEQ_W[:, l]] for l in range(LPOS))
        post = np.exp(ll - lse(ll))
        cs, ws = true_c[MID], true_w[MID]
        pc = np.array([post[SEQ_C[:, MID] == c].sum() for c in range(V1)])
        lpc = np.array([lse(ll[SEQ_C[:, MID] == c]) for c in range(V1)])     # log posterior (unnormalised), no underflow
        pf_tok = post[(SEQ_C[:, MID] == cs) & (SEQ_W[:, MID] == ws)].sum()     # token correct
        pw = post[SEQ_W[:, MID] == ws].sum()                                      # fine index correct
        om_c.append(1 - pc[cs]); om_f.append(1 - pf_tok)
        # sandwich for the coarse block: Delta_c = log-odds - beta_c (x_c - x_c*)
        Df = be[1] * (xf[MID].max() - xf[MID].min())
        for c in range(V1):
            if c == cs:
                continue
            delta = (lpc[c] - lpc[cs]) - be[0] * (xc[MID, c] - xc[MID, cs])
            total += 1
            sandwich_ok += int(abs(delta) <= np.log(Gamma_c) + Df + 1e-9)
        # mixture inequality for the token (fine given the committed cluster): G = {o : c_mid = c*}
        inG = SEQ_C[:, MID] == cs
        pG = post[inG].sum()
        # conditional posterior of the fine index given o in G: group by context o = (other positions)
        worst, log_worst = 0.0, -np.inf
        ctx = SEQ[inG][:, [0, 2]]
        sub, lsub = post[inG], ll[inG]
        for o in np.unique(ctx, axis=0):
            msk = (ctx == o).all(axis=1)
            q = sub[msk] / sub[msk].sum()
            worst = max(worst, 1 - q[SEQ_W[inG][msk][:, MID] == ws].sum())
            comp = lsub[msk][SEQ_W[inG][msk][:, MID] != ws]
            if comp.size:
                log_worst = max(log_worst, lse(comp) - lse(lsub[msk]))
        mixture_ok += int(1 - pf_tok <= (1 - pG) + worst + 1e-9)
        # Theorem W(a) with u = 3, u' = 4, compared in log space
        s_c = np.sqrt(2 * np.log(V1 - 1))
        if rc >= s_c + 2 * UU:
            log_err_c = lse(np.delete(lpc, cs)) - lse(lpc)
            wcnt_c += 1
            wviol_c += int(log_err_c > np.log(Gamma_c) + Df + UUP - rc * (rc - s_c - 2 * UU))
        n_c = CLUSTERS[cs]
        if n_c >= 2:
            s_f = np.sqrt(2 * np.log(n_c - 1))
            if rf >= s_f + 2 * UU:
                wcnt_f += 1
                wviol_f += int(log_worst > np.log(Gamma_f) + UUP - rf * (rf - s_f - 2 * UU))
    om_c, om_f = np.array(om_c), np.array(om_f)
    rows2.append([float(t), float(rc), float(rf), float(np.median(om_c)), float(np.quantile(om_c, 0.1)), float(np.quantile(om_c, 0.9)),
                  float(np.median(om_f)), float(np.quantile(om_f, 0.1)), float(np.quantile(om_f, 0.9))])

allowed = 2 * np.exp(-UU**2 / 2) + np.exp(-UUP)
print(f"sandwich holds {sandwich_ok}/{total}; mixture inequality holds {mixture_ok}/{len(TS) * T2}")
print(f"Thm W(a) coarse violations {wviol_c}/{wcnt_c}, fine-given-cluster violations {wviol_f}/{wcnt_f} (allowed rate {allowed:.3f})")


def t_of(rho, a):
    return 1 - (1 + SIG * rho) ** (-1 / a)


def rho_shift(s, lg):
    d = s**2 + 4 * lg
    return (s + np.sqrt(max(d, 0))) / 2


s_c, s_f = np.sqrt(2 * np.log(V1 - 1)), np.sqrt(2 * np.log(V2 - 1))
times = {"t_c_indep": t_of(s_c, A[0]), "t_c_corr": t_of(rho_shift(s_c, np.log(Gamma_c)), A[0]),
         "t_f_indep": t_of(s_f, A[1]), "t_f_corr": t_of(rho_shift(s_f, np.log(Gamma_f)), A[1])}
print({k: round(v, 3) for k, v in times.items()})
json.dump({"part1": part1, "part2": {"Gamma_c": Gamma_c, "Gamma_f": Gamma_f, "rows": rows2, "times": times,
           "sandwich": [sandwich_ok, total], "mixture": [mixture_ok, len(TS) * T2],
           "W_coarse": [wviol_c, wcnt_c], "W_fine": [wviol_f, wcnt_f], "allowed_rate": allowed}},
          open(_paths.RESULTS / "correlated.json", "w"), indent=1)
print("wrote", _paths.RESULTS / "correlated.json")
