"""Exact Beckmann fields on products of simplices.

A state is a concatenation of K blocks x = (x^(1) | ... | x^(K)), block k living in R^{v_k} with the simplex
Delta^{v_k - 1} as its target. The interpolant of block k is

    I_t^(k) = alpha_k(t) x0^(k) + (1 - alpha_k(t)) x1^(k),    alpha_k(t) = (1 - t)^{a_k},

with prior x0^(k) ~ N(0, sigma_k^2 I) and data mu_1 supported on vertex tuples (e_{j_1}, ..., e_{j_K}).
The autonomous field is b(x) = E[d/dt I_t | I_t = x] with t ~ U[0, 1]. Conditioned on I_t = x, the velocity of
block k is a_k (e^(k) - x^(k)) / (1 - t), and the posterior over (t, j) is

    w(t, j | x) ∝ pi_j prod_k alpha_k(t)^{-v_k} exp(-|x^(k) - (1 - alpha_k(t)) e_j^(k)|^2 / (2 sigma_k^2 alpha_k(t)^2)).

`ProductField` evaluates this on a time grid with log-sum-exp weights. `product_uniform_field` is the
version for product-uniform data on a logarithmic grid in tau = 1 - t, which also returns the scalar M(x) and
the tilted block posteriors used in the structure lemma b^(k) = a_k M (pbar^(k) - x^(k)).
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np


class ProductField:
    """Exact autonomous field on prod_k Delta^{v_k - 1}.

    sizes:   block sizes v_k
    a:       schedule exponents a_k (alpha_k(t) = (1 - t)^{a_k})
    sigma:   prior scale (scalar or one per block)
    atoms:   data support as tuples of vertex indices (default: every tuple)
    weights: data weights pi_j (default: uniform)
    ts:      time grid on [0, 1) for the t-integral
    """

    def __init__(self, sizes: Sequence[int], a: Sequence[float], sigma=0.55, atoms=None, weights=None,
                 ts: np.ndarray | None = None):
        self.sizes = list(sizes)
        self.a = [float(x) for x in a]
        self.sigma = [float(sigma)] * len(self.sizes) if np.isscalar(sigma) else [float(s) for s in sigma]
        self.atoms = list(atoms) if atoms is not None else list(itertools.product(*[range(v) for v in self.sizes]))
        self.pi = np.ones(len(self.atoms)) / len(self.atoms) if weights is None else np.asarray(weights, float)
        self.ts = np.linspace(0.0, 0.995, 400) if ts is None else ts
        self.offsets = np.cumsum([0] + self.sizes)
        self.E = np.array([np.concatenate([np.eye(v)[j] for v, j in zip(self.sizes, atom)]) for atom in self.atoms])

    @property
    def dim(self) -> int:
        return int(self.offsets[-1])

    def block(self, x, k):
        return x[..., self.offsets[k]:self.offsets[k + 1]]

    def b(self, x: np.ndarray) -> np.ndarray:
        """Field at x (shape (D,) or (P, D)); returns (P, D)."""
        x = np.atleast_2d(x)
        one_m = 1.0 - self.ts
        logw = np.log(self.pi)[None, None, :]
        vel = []
        for k, (v, a, sg) in enumerate(zip(self.sizes, self.a, self.sigma)):
            al = one_m ** a
            xk = self.block(x, k)[:, None, None, :]
            ek = self.block(self.E, k)[None, None]
            d2 = ((xk - (1 - al)[None, :, None, None] * ek) ** 2).sum(-1) / (2 * (al[None, :, None] * sg) ** 2)
            logw = logw - v * np.log(al)[None, :, None] - d2
            vel.append(a * (ek - xk) / one_m[None, :, None, None])
        logw = logw - logw.max(axis=(1, 2), keepdims=True)
        w = np.exp(logw)
        w /= w.sum(axis=(1, 2), keepdims=True)
        return (w[..., None] * np.concatenate(vel, axis=-1)).sum(axis=(1, 2))

    def tangent(self, v: np.ndarray) -> np.ndarray:
        """Remove the component normal to the affine hull (each block's coordinates sum to a constant)."""
        v = np.atleast_2d(v).copy()
        for k in range(len(self.sizes)):
            sl = slice(self.offsets[k], self.offsets[k + 1])
            v[:, sl] -= v[:, sl].mean(1, keepdims=True)
        return v

    def project(self, x: np.ndarray) -> np.ndarray:
        """Orthogonal projection onto the affine hull (each block sums to one)."""
        x = np.atleast_2d(x).copy()
        for k, v in enumerate(self.sizes):
            sl = slice(self.offsets[k], self.offsets[k + 1])
            x[:, sl] += (1 - x[:, sl].sum(1, keepdims=True)) / v
        return x


# ------------------------------------------------------------------------------------------------------------------
# product-uniform data, logarithmic time grid
TAU = np.logspace(-9, 0, 1800)
_DLT = np.gradient(np.log(TAU))
_DT = TAU * _DLT


def _block_terms(xk, a, sig):
    """Per-time softmax and log normaliser of one block for uniform data on its vertices."""
    al = TAU ** a
    v = xk.shape[-1]
    d = ((xk[None, :] - (1 - al)[:, None, None] * np.eye(v)[None]) ** 2).sum(-1)  # (T, v)
    e = -d / (2 * al[:, None] ** 2 * sig ** 2)
    mx = e.max(1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(e - mx).sum(1))
    logZ = -v * np.log(al * sig) + lse - np.log(v) - 0.5 * v * np.log(2 * np.pi)
    soft = np.exp(e - lse[:, None])
    return logZ, soft


def product_uniform_field(x, v, a, sig):
    """Exact field at one state x for product-uniform data.

    x: concatenated blocks; v, a, sig: per-block sizes, exponents and prior scales.
    Returns (b, M, [pbar_k], log q) with b^(k) = a_k M (pbar^(k) - x^(k)).
    """
    blocks, i0 = [], 0
    for vk in v:
        blocks.append(x[i0:i0 + vk])
        i0 += vk
    logZ, softs = 0.0, []
    for xk, ak, sk in zip(blocks, a, sig):
        lz, so = _block_terms(xk, ak, sk)
        logZ = logZ + lz
        softs.append(so)
    lw = logZ + np.log(_DT)
    lwt = logZ - np.log(TAU) + np.log(_DT)
    m1, m2 = lw.max(), lwt.max()
    logq = m1 + np.log(np.exp(lw - m1).sum())
    logMq = m2 + np.log(np.exp(lwt - m2).sum())
    M = np.exp(logMq - logq)
    nu = np.exp(lwt - m2)
    nu /= nu.sum()
    pbar = [nu @ so for so in softs]
    b = np.concatenate([ak * M * (pb - xk) for ak, pb, xk in zip(a, pbar, blocks)])
    return b, M, pbar, logq
