"""Samplers: coarse-to-fine refinement (Algorithm 1) and the token-level variant.

Both start from prior noise and apply the map k times. After every evaluation a block is committed when its
confidence q = max_i T^(k)_i / c reaches kappa (a block only after every coarser block of its position), and a
floor rule commits at least n_r = ceil(|R_r| / (k - r + 1)) of the remaining blocks R_r, so that everything is
committed after k rounds. Committed blocks are set to their vertex; the rest are renoised.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .training import decode


@torch.no_grad()
def refine(net, cfg, n, k, L, device, kappa=0.9, gen=None):
    """Algorithm 1 (block-level commits, coarse first) with k evaluations of T. Returns tokens (n, L)."""
    sizes, K = cfg["sizes"], len(cfg["sizes"])
    noise = lambda: [sg * torch.randn(n, L, m, generator=gen, device=device) for m, sg in zip(sizes, cfg["sigma"])]
    blocks = noise()
    committed = torch.zeros(n, L, K, dtype=torch.bool, device=device)
    commit_sym = torch.zeros(n, L, K, dtype=torch.long, device=device)
    for r in range(1, k + 1):
        outs = torch.split(net(torch.cat(blocks, -1)), sizes, -1)
        q = torch.stack([o.max(-1).values / cfg["c"] for o in outs], -1)  # (n, L, K)
        am = torch.stack([o.argmax(-1) for o in outs], -1)
        R = (~committed).sum((1, 2))
        n_r = torch.ceil(R.float() / (k - r + 1)).long()
        delta = torch.zeros_like(committed)
        for kk in range(K):  # threshold rule, coarse first
            coarser_ok = ((committed | delta)[:, :, :kk].all(-1) if kk > 0
                          else torch.ones(n, L, dtype=torch.bool, device=device))
            delta[:, :, kk] |= (~committed[:, :, kk]) & coarser_ok & (q[:, :, kk] >= kappa)
        for _ in range(L * K):  # floor rule over the frontier (first open block of every position)
            need = delta.sum((1, 2)) < n_r
            if not need.any():
                break
            cd = committed | delta
            lvl = (~cd).float().argmax(-1)
            has = (~cd).any(-1)
            qf = torch.gather(q, 2, lvl.unsqueeze(-1)).squeeze(-1)
            qf = torch.where(has, qf, torch.full_like(qf, -1.0))
            pos = qf.argmax(-1)
            ok = need & (qf.max(-1).values > -1)
            rows = torch.nonzero(ok).squeeze(-1)
            delta[rows, pos[rows], lvl[rows, pos[rows]]] = True
        newly = delta & ~committed
        commit_sym = torch.where(newly, am, commit_sym)
        committed = committed | delta
        fresh = noise()
        for kk, m in enumerate(sizes):
            vert = cfg["c"] * nn.functional.one_hot(commit_sym[:, :, kk], m).float()
            cm = committed[:, :, kk].unsqueeze(-1).float()
            blocks[kk] = cm * vert + (1 - cm) * fresh[kk]
        last_am = am
    final = torch.where(committed, commit_sym, last_am)
    return decode([final[:, :, kk] for kk in range(K)], cfg).cpu().numpy()


@torch.no_grad()
def token_commit_step(net, cfg, blocks, committed, sym, r, k, kappa=0.9):
    """One round of token-level refinement: commit whole positions (every block at once), ranked by the joint
    confidence prod_k q^(k); threshold rule on the joint confidence and floor rule on positions."""
    sizes = cfg["sizes"]
    outs = torch.split(net(torch.cat(blocks, -1)), sizes, -1)
    q = torch.stack([o.max(-1).values / cfg["c"] for o in outs], -1).prod(-1)
    am = torch.stack([o.argmax(-1) for o in outs], -1)
    n, L = q.shape
    n_r = torch.ceil((~committed).sum(1).float() / (k - r + 1)).long()
    qm = torch.where(committed, torch.full_like(q, -1.0), q)
    order = qm.argsort(1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(L, device=q.device).expand(n, L))
    delta = (~committed) & ((q >= kappa) | (rank < n_r.unsqueeze(1)))
    return delta, am


@torch.no_grad()
def refine_tokens(net, cfg, n, k, L, device, kappa=0.9, gen=None):
    """Token-level refinement sampler with k evaluations of T. Returns tokens (n, L)."""
    sizes, K = cfg["sizes"], len(cfg["sizes"])
    noise = lambda: [sg * torch.randn(n, L, m, generator=gen, device=device) for m, sg in zip(sizes, cfg["sigma"])]
    blocks = noise()
    committed = torch.zeros(n, L, dtype=torch.bool, device=device)
    sym = torch.zeros(n, L, K, dtype=torch.long, device=device)
    for r in range(1, k + 1):
        delta, am = token_commit_step(net, cfg, blocks, committed, sym, r, k, kappa)
        sym = torch.where((delta & ~committed).unsqueeze(-1), am, sym)
        committed = committed | delta
        last = am
        fresh = noise()
        for kk, m in enumerate(sizes):
            blocks[kk] = torch.where(committed.unsqueeze(-1), cfg["c"] * nn.functional.one_hot(sym[:, :, kk], m).float(),
                                     fresh[kk])
    final = torch.where(committed.unsqueeze(-1), sym, last)
    return decode([final[:, :, kk] for kk in range(K)], cfg).cpu().numpy()
