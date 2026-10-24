"""Training of flat DBTM and coarse-to-fine Beckmann maps on the synthetic language.

Loss = transport + boundary + level-wise anchor (+ optional refinement-in-loop term):

  transport  || T(I_t) - sg(T(I_t) + J_T(I_t) dI_t/dt) ||^2, with the JVP computed by forward-mode AD
  boundary   cross-entropy of T at the data vertices (T = id on the data)
  anchor     cross-entropy of block k of T(I_t) against x1^(k) for t > t_k^*, the commitment time of block k
  ril        cross-entropy on the states visited by the token-level refinement sampler (see `ril_loss`)

Codes are dicts with block sizes, schedule exponents a_k, prior scales sigma_k and the vertex scale c; the
energy-matched two-level code uses c = 2^{-1/2} so that a token has unit norm.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, jvp

from .language import Language
from .model import MapNet
from .posterior import tstar


# --------------------------------------------------------------------------------------------------- codes
def named_configs(lang: Language) -> dict:
    C, W, V = lang.C, lang.W, lang.V
    c = 2 ** -0.5  # energy matching, K = 2
    cfg = {f"flat_a{a}": dict(sizes=[V], a=[a], sigma=[1.0], c=1.0) for a in (1, 3, 5)}
    cfg["c2f_a51"] = dict(sizes=[C, W], a=[5, 1], sigma=[1.0, 1.0], c=c)
    cfg["c2f_a33"] = dict(sizes=[C, W], a=[3, 3], sigma=[1.0, 1.0], c=c)
    cfg["c2f_sigma"] = dict(sizes=[C, W], a=[1, 1], sigma=[0.35, 1.0], c=c)  # noise staggering, linear schedule
    cfg["c2f_a11"] = dict(sizes=[C, W], a=[1, 1], sigma=[1.0, 1.0], c=c)
    return cfg


def parse_custom(name: str, lang: Language) -> dict:
    """'flat:a=1.497' -> flat code; 'c2f:a=1.924,1.091' -> two-level energy-matched code (C, W)."""
    code, spec = name.split(":")
    a = [float(x) for x in spec.split("=")[1].split(",")]
    if code == "flat":
        return dict(sizes=[lang.V], a=a, sigma=[1.0], c=1.0)
    if code == "c2f":
        return dict(sizes=[lang.C, lang.W], a=a, sigma=[1.0, 1.0], c=2 ** -0.5)
    raise ValueError(f"unknown code {code!r}")


def make_config(name: str, lang: Language) -> dict:
    cfg = dict(parse_custom(name, lang) if ":" in name else named_configs(lang)[name])
    cfg.setdefault("sigma", [1.0] * len(cfg["sizes"]))
    cfg["tstar"] = [tstar(n, a, sg, cfg["c"]) for n, a, sg in zip(cfg["sizes"], cfg["a"], cfg["sigma"])]
    return cfg


def encode(tokens, cfg):
    """tokens (B, L) -> list of per-block symbol tensors (B, L)."""
    if len(cfg["sizes"]) == 1:
        return [tokens]
    W = cfg["sizes"][1]
    return [tokens // W, tokens % W]


def decode(symbols, cfg):
    if len(cfg["sizes"]) == 1:
        return symbols[0]
    return symbols[0] * cfg["sizes"][1] + symbols[1]


def run_name(config: str, V: int, d: int, L: int, seed: int, tag: str = "") -> str:
    return f"{config.replace(':', '_').replace('=', '').replace(',', '-')}_V{V}_d{d}_L{L}_s{seed}{tag}"


# --------------------------------------------------------------------------------------------------- training
def build_batch(tokens, cfg, gen, device, commit_p=0.5):
    """Interpolant with per-block schedules, one shared t per sequence, and random hierarchical commit masks:
    in a fraction commit_p of the sequences each position has a random number of its leading blocks pinned to
    the data vertex (zero velocity), as in the partial-context interpolant of DBTM."""
    B, L = tokens.shape
    syms = encode(tokens, cfg)
    t = torch.rand(B, 1, 1, generator=gen, device=device)
    xs, vs, masks = [], [], []
    K = len(cfg["sizes"])
    aug = torch.rand(B, 1, generator=gen, device=device) < commit_p
    depth = torch.randint(0, K + 1, (B, L), generator=gen, device=device) * aug
    if K == 1:
        depth = (torch.rand(B, L, generator=gen, device=device) < 0.5).long() * aug
    for k, (n, a, sg) in enumerate(zip(cfg["sizes"], cfg["a"], cfg["sigma"])):
        x1 = cfg["c"] * nn.functional.one_hot(syms[k], n).float()
        x0 = sg * torch.randn(B, L, n, generator=gen, device=device)
        al = (1 - t) ** a
        dal = -a * (1 - t) ** (a - 1)
        I = al * x0 + (1 - al) * x1
        Id = dal * (x0 - x1)
        com = (depth > k).unsqueeze(-1).float()
        xs.append(com * x1 + (1 - com) * I)
        vs.append((1 - com) * Id)
        masks.append(com.squeeze(-1))
    return torch.cat(xs, -1), torch.cat(vs, -1), syms, masks, t.view(B)


def ril_loss(net, cfg, tok, gen, device, k=4, kappa=0.9):
    """Refinement-in-loop objective: roll out the token-level sampler without gradients to get the commit sets it
    visits, pin committed positions to the data x1, renoise the rest, and train T to recover x1 on the uncommitted
    positions of every intermediate state (one batched forward/backward)."""
    from .sampling import token_commit_step

    sizes, K = cfg["sizes"], len(cfg["sizes"])
    syms = encode(tok, cfg)
    B, L = tok.shape
    x1 = [cfg["c"] * nn.functional.one_hot(s_, m).float() for s_, m in zip(syms, sizes)]
    noise = lambda: [sg * torch.randn(B, L, m, generator=gen, device=device) for m, sg in zip(sizes, cfg["sigma"])]
    blocks = noise()
    committed = torch.zeros(B, L, dtype=torch.bool, device=device)
    sym = torch.zeros(B, L, K, dtype=torch.long, device=device)
    states, masks = [], []
    for r in range(1, k + 1):
        states.append(torch.cat(blocks, -1))
        masks.append(~committed)
        delta, _ = token_commit_step(net, cfg, blocks, committed, sym, r, k, kappa)
        committed = committed | delta
        fresh = noise()
        blocks = [torch.where(committed.unsqueeze(-1), x1[kk], fresh[kk]) for kk in range(K)]
    X = torch.cat(states, 0)
    Mk = torch.cat(masks, 0).float()
    loss = 0.0
    for z, s_ in zip(net.logits(X), syms):
        ce = nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), s_.repeat(k, 1).reshape(-1), reduction="none").view(-1, L)
        loss = loss + (ce * Mk).sum() / Mk.sum().clamp(min=1.0)
    return loss


def train(cfg, lang: Language, seed: int, steps: int, device, batch=256, lr=1e-3, lam_bnd=1.0, lam_anchor=1.0,
          d=128, ril=0.0, ril_batch=64, n_data=200_000, log_every=200, verbose=True):
    """Returns (net, number of parameters, training log)."""
    L = lang.L
    rng = np.random.default_rng(seed)
    data = torch.tensor(lang.sample(n_data, rng), device=device)
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    net = MapNet(cfg["sizes"], cfg["c"], L, d=d).to(device)
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    params = dict(net.named_parameters())
    log, t0 = [], time.time()
    for it in range(steps):
        idx = torch.randint(0, data.shape[0], (batch,), generator=gen, device=device)
        tok = data[idx]
        I, Id, syms, masks, t = build_batch(tok, cfg, gen, device)
        detached = {k: v.detach() for k, v in params.items()}
        out, jv = jvp(lambda x: functional_call(net, detached, (x,)), (I,), (Id,))
        l_tr = ((net(I) - (out + jv).detach()) ** 2).sum(-1).mean()
        x1 = torch.cat([cfg["c"] * nn.functional.one_hot(s, n).float() for s, n in zip(syms, cfg["sizes"])], -1)
        l_bnd = sum(nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), s.reshape(-1))
                    for z, s in zip(net.logits(x1), syms))
        l_anc = 0.0
        for k, (z, s) in enumerate(zip(net.logits(I), syms)):
            w = (t > cfg["tstar"][k]).float().view(-1, 1).expand(-1, L)
            ce = nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), s.reshape(-1), reduction="none").view(-1, L)
            l_anc = l_anc + (ce * w).sum() / w.numel()
        loss = l_tr + lam_bnd * l_bnd + lam_anchor * l_anc
        l_ril = 0.0
        if ril > 0:
            net.eval()
            l_ril = ril_loss(net, cfg, tok[:ril_batch], gen, device)
            net.train()
            loss = loss + ril * l_ril
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % log_every == 0 or it == steps - 1:
            f = lambda v: float(v.detach()) if torch.is_tensor(v) else float(v)
            log.append(dict(it=it, loss=f(loss), transport=f(l_tr), bnd=f(l_bnd), anchor=f(l_anc), ril=f(l_ril),
                            sec=time.time() - t0))
            if verbose:
                print(json.dumps(log[-1]), flush=True)
    return net, nparam, log


def load_model(path, cfg, L, d, device):
    net = MapNet(cfg["sizes"], cfg["c"], L, d=d).to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    net.eval()
    return net


__all__ = ["named_configs", "parse_custom", "make_config", "encode", "decode", "run_name", "build_batch", "ril_loss",
           "train", "load_model"]
