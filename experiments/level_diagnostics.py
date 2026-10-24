"""Level diagnostics of the trained V = 1,024 models (Section 7.2, "Coarse-to-fine against flat DBTM").

Uses the saved standard-training models of run_trained.sh (flat a = 1, width 64; coarse-to-fine a = (1, 1) and
a = (1.92, 1.09), width 96) and reports
  one_step         validity of one-step samples split into the cluster transition P(c'|c) > 0 and the word
                   transition P(u'|c', u) > 0
  gap_fill         the true tokens of the even positions are pinned as committed vertices, the odd positions start
                   from prior noise, one evaluation of the map: fraction of exact tokens at the odd positions
  oracle_clusters  (coarse-to-fine only) true clusters given at every position, words from noise
  refine           Algorithm 1 at k = 4 with per-round confidence, commits and validity per level

Usage: python experiments/level_diagnostics.py [--device auto]   -> results/level_diagnostics.json
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

import _paths
from beckmann.language import Language
from beckmann.model import default_device
from beckmann.training import decode, encode, load_model, make_config, run_name

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="auto")
ap.add_argument("--n", type=int, default=2000, help="samples per probe")
args = ap.parse_args()
dev = default_device() if args.device == "auto" else torch.device(args.device)
lang = Language(32, 32, 2, 8, seed=0)
C, W, L = lang.C, lang.W, lang.L
data = lang.sample(4000, np.random.default_rng(0))


def gen(seed):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    return g


@torch.no_grad()
def one_step(net, cfg, n):
    g = gen(1)
    x0 = torch.cat([sg * torch.randn(n, L, m, generator=g, device=dev) for m, sg in zip(cfg["sizes"], cfg["sigma"])], -1)
    outs = torch.split(net(x0), cfg["sizes"], -1)
    conf = [float((o.max(-1).values / cfg["c"]).mean()) for o in outs]
    return decode([o.argmax(-1) for o in outs], cfg).cpu().numpy(), conf


@torch.no_grad()
def gap_fill(net, cfg, n):
    """Pin the true tokens of the even positions (every block), prior noise at the odd positions, one evaluation."""
    x = torch.tensor(data[:n], device=dev)
    syms = encode(x, cfg)
    keep = torch.zeros(n, L, dtype=torch.bool, device=dev)
    keep[:, 0::2] = True
    g = gen(4)
    blocks = []
    for s_, m, sg in zip(syms, cfg["sizes"], cfg["sigma"]):
        v = cfg["c"] * nn.functional.one_hot(s_, m).float()
        z = sg * torch.randn(n, L, m, generator=g, device=dev)
        blocks.append(torch.where(keep[..., None], v, z))
    outs = torch.split(net(torch.cat(blocks, -1)), cfg["sizes"], -1)
    pred = decode([o.argmax(-1) for o in outs], cfg)
    filled = torch.where(keep, x, pred).cpu().numpy()
    ev = lang.evaluate(filled)
    return dict(exact_token=float((pred == x)[~keep].float().mean()), valid_transition=ev["valid_transition"],
                valid_sequence=ev["valid_sequence"])


@torch.no_grad()
def oracle_clusters(net, cfg, n):
    x = torch.tensor(data[:n], device=dev)
    cl, wd = x // W, x % W
    xc = cfg["c"] * nn.functional.one_hot(cl, C).float()
    xw = cfg["sigma"][1] * torch.randn(n, L, W, generator=gen(2), device=dev)
    outs = torch.split(net(torch.cat([xc, xw], -1)), cfg["sizes"], -1)
    u1, c = outs[1].argmax(-1).cpu().numpy(), cl.cpu().numpy()
    wv = lang.Pu[c[:, 1:], u1[:, :-1], u1[:, 1:]] > 0
    return dict(word_valid_given_true_clusters=float(wv.mean()), word_exact=float((u1 == wd.cpu().numpy()).mean()),
                cluster_kept=float((outs[0].argmax(-1) == cl).float().mean()))


@torch.no_grad()
def refine_trace(net, cfg, n, k=4, kappa=0.9):
    """Algorithm 1 with per-round statistics: confidence, threshold commits, commits and validity per level."""
    sizes, K = cfg["sizes"], len(cfg["sizes"])
    g = gen(3)
    noise = lambda: [sg * torch.randn(n, L, m, generator=g, device=dev) for m, sg in zip(sizes, cfg["sigma"])]
    blocks = noise()
    committed = torch.zeros(n, L, K, dtype=torch.bool, device=dev)
    commit_sym = torch.zeros(n, L, K, dtype=torch.long, device=dev)
    trace = []
    for r in range(1, k + 1):
        outs = torch.split(net(torch.cat(blocks, -1)), sizes, -1)
        q = torch.stack([o.max(-1).values / cfg["c"] for o in outs], -1)
        am = torch.stack([o.argmax(-1) for o in outs], -1)
        n_r = torch.ceil((~committed).sum((1, 2)).float() / (k - r + 1)).long()
        delta = torch.zeros_like(committed)
        for kk in range(K):
            ok = (committed | delta)[:, :, :kk].all(-1) if kk > 0 else torch.ones(n, L, dtype=torch.bool, device=dev)
            delta[:, :, kk] |= (~committed[:, :, kk]) & ok & (q[:, :, kk] >= kappa)
        thr = delta.clone()
        for _ in range(L * K):
            need = delta.sum((1, 2)) < n_r
            if not need.any():
                break
            cd = committed | delta
            lvl = (~cd).float().argmax(-1)
            has = (~cd).any(-1)
            qf = torch.where(has, torch.gather(q, 2, lvl.unsqueeze(-1)).squeeze(-1), torch.full_like(q[..., 0], -1.0))
            pos = qf.argmax(-1)
            rows = torch.nonzero(need & (qf.max(-1).values > -1)).squeeze(-1)
            delta[rows, pos[rows], lvl[rows, pos[rows]]] = True
        commit_sym = torch.where(delta & ~committed, am, commit_sym)
        committed = committed | delta
        cur = torch.where(committed, commit_sym, am)
        x = decode([cur[:, :, kk] for kk in range(K)], cfg).cpu().numpy()
        trace.append(dict(round=r, by_threshold=[round(float(thr[..., kk].float().mean()), 3) for kk in range(K)],
                          committed=[round(float(committed[..., kk].float().mean()), 3) for kk in range(K)],
                          valid=lang.split_validity(x)))
        fresh = noise()
        for kk, m in enumerate(sizes):
            vert = cfg["c"] * nn.functional.one_hot(commit_sym[:, :, kk], m).float()
            cm = committed[:, :, kk].unsqueeze(-1).float()
            blocks[kk] = cm * vert + (1 - cm) * fresh[kk]
    return trace


out = {}
for name, d in (("flat:a=1", 64), ("c2f:a=1,1", 96), ("c2f:a=1.924,1.091", 96)):
    path = _paths.RESULTS / "runs" / f"{run_name(name, lang.V, d, L, 0, '_std')}.pt"
    if not path.exists():
        print("missing", path, "(run experiments/run_trained.sh first)")
        continue
    cfg = make_config(name, lang)
    net = load_model(path, cfg, L, d, dev)
    x, conf = one_step(net, cfg, args.n)
    r = dict(one_step=lang.split_validity(x), one_step_confidence=conf, gap_fill=gap_fill(net, cfg, args.n),
             refine=refine_trace(net, cfg, args.n))
    if len(cfg["sizes"]) == 2:
        r["oracle_clusters"] = oracle_clusters(net, cfg, args.n)
    out[f"{name}|d{d}"] = r
    print(f"\n=== {name}, width {d}")
    print(" one step:", r["one_step"])
    print(" gap fill:", r["gap_fill"])
    if "oracle_clusters" in r:
        print(" true clusters given:", r["oracle_clusters"])
    for t in r["refine"]:
        print(" round", t["round"], "threshold-committed", t["by_threshold"], "committed", t["committed"], "valid", t["valid"])
json.dump(out, open(_paths.RESULTS / "level_diagnostics.json", "w"), indent=1)
