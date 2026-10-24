"""Synthetic hierarchical language with known likelihood.

V = C * W tokens written as (cluster, word), token = c * W + u. The sequence is a first-order Markov chain whose
transition factorises as

    P(w_t | w_{t-1}) = P(c_t | c_{t-1}) * P(u_t | c_t, u_{t-1}),

with sparse supports: every cluster has S successor clusters and every pair (cluster, previous word) admits S
words, each drawn without replacement with Dirichlet(2) weights. The first token is uniform. Exact
log-likelihood, entropy rate and transition validity are therefore available for every sample.
"""

from __future__ import annotations

import numpy as np


def _draw(cum, r):
    return np.minimum((r[:, None] > cum).sum(1), cum.shape[1] - 1)


class Language:
    def __init__(self, C: int = 32, W: int = 32, S: int = 2, L: int = 8, seed: int = 0):
        self.C, self.W, self.S, self.L = C, W, S, L
        self.V = C * W
        rng = np.random.default_rng(1000 + seed)
        Pc = np.zeros((C, C))
        for c in range(C):
            succ = rng.choice(C, min(S, C), replace=False)
            Pc[c, succ] = rng.dirichlet(np.ones(len(succ)) * 2.0)
        Pu = np.zeros((C, W, W))
        for c in range(C):
            for u in range(W):
                succ = rng.choice(W, min(S, W), replace=False)
                Pu[c, u, succ] = rng.dirichlet(np.ones(len(succ)) * 2.0)
        self.Pc, self.Pu = Pc, Pu
        self.p0 = np.ones(self.V) / self.V

    # ------------------------------------------------------------------------------------------------------------
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        W, L = self.W, self.L
        x = np.zeros((n, L), dtype=np.int64)
        x[:, 0] = rng.integers(0, self.V, n)
        cPc, cPu = np.cumsum(self.Pc, 1), np.cumsum(self.Pu, 2)
        for l in range(1, L):
            c0, u0 = x[:, l - 1] // W, x[:, l - 1] % W
            c1 = _draw(cPc[c0], rng.random(n))
            u1 = _draw(cPu[c1, u0], rng.random(n))
            x[:, l] = c1 * W + u1
        return x

    def trans_prob(self, a, b):
        W = self.W
        return self.Pc[a // W, b // W] * self.Pu[b // W, a % W, b % W]

    def step_marginal(self, m):
        M = m.reshape(self.C, self.W)
        return np.einsum("ab,ac,cbd->cd", M, self.Pc, self.Pu).ravel()

    def evaluate(self, x: np.ndarray) -> dict:
        """Valid transitions, valid sequences, NLL per token, unigram TV distance and distinct fraction."""
        L = x.shape[1]
        tr = self.trans_prob(x[:, :-1], x[:, 1:])
        nll = -(np.log(self.p0[x[:, 0]]) + np.log(np.maximum(tr, 1e-6)).sum(1)) / L
        m, marg = self.p0.copy(), np.zeros(self.V)
        for _ in range(L):
            marg += m
            m = self.step_marginal(m)
        marg /= L
        emp = np.bincount(x.ravel(), minlength=self.V) / x.size
        return dict(valid_transition=float((tr > 0).mean()), valid_sequence=float((tr > 0).all(1).mean()),
                    nll=float(nll.mean()), unigram_tv=float(0.5 * np.abs(emp - marg).sum()),
                    distinct=float(len({tuple(r) for r in x}) / len(x)))

    def split_validity(self, x: np.ndarray) -> dict:
        """Per transition: cluster transition valid, word transition valid given the sampled clusters, both."""
        W = self.W
        c0, u0, c1, u1 = x[:, :-1] // W, x[:, :-1] % W, x[:, 1:] // W, x[:, 1:] % W
        cv = self.Pc[c0, c1] > 0
        wv = self.Pu[c1, u0, u1] > 0
        return dict(cluster=float(cv.mean()), word_given_cluster=float(wv.mean()), both=float((cv & wv).mean()))

    def entropy_rate(self) -> float:
        Pc, Pu = self.Pc, self.Pu
        with np.errstate(divide="ignore", invalid="ignore"):
            hc = -np.nansum(np.where(Pc > 0, Pc * np.log(Pc), 0.0), 1)
            hu = -np.nansum(np.where(Pu > 0, Pu * np.log(Pu), 0.0), 2)
        m = self.p0.copy()
        h = -(self.p0 * np.log(self.p0)).sum()
        for _ in range(self.L - 1):
            M = m.reshape(self.C, self.W)
            h += M.sum(1) @ hc + np.einsum("ab,ac,cb->", M, Pc, hu)
            m = self.step_marginal(m)
        return float(h / self.L)
