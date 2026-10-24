"""Cost of one training step (Table 4).

One step = transport loss with a forward-mode JVP through the network + boundary and anchor losses + backward +
AdamW update, sequence length 128, random interpolants (the cost does not depend on the data). Same transformer
trunk for every code; flat DBTM uses D = V coordinates per position, the codes K = 2, 3 use v_k = ceil(V^(1/K)).
Reports parameters, the median of 8 timed steps after 3 warm-up steps, the peak memory and the time of one
evaluation of the map. Run each configuration in its own process for clean memory numbers (run_cost.sh does).

Usage: python experiments/cost_benchmark.py V WIDTH LAYERS BATCH CODE [--device auto]
       e.g. python experiments/cost_benchmark.py 50257 768 12 4 K=3      (prints one JSON line)
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn
from torch.func import functional_call, jvp

import _paths
from beckmann.model import MapNet, default_device

ap = argparse.ArgumentParser()
ap.add_argument("V", type=int)
ap.add_argument("width", type=int)
ap.add_argument("layers", type=int)
ap.add_argument("batch", type=int)
ap.add_argument("code", choices=["flat", "K=2", "K=3"])
ap.add_argument("--device", default="auto")
ap.add_argument("--seq", type=int, default=128)
args = ap.parse_args()
dev = default_device() if args.device == "auto" else torch.device(args.device)
L, B = args.seq, args.batch


def sync():
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def peak_memory():
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory()
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated()
    return float("nan")


def sizes_of(V, code):
    if code == "flat":
        return [V]
    K = int(code[-1])
    v = math.ceil(V ** (1 / K)) if K == 3 else math.ceil(math.sqrt(V))
    return [v] * K


def step(net, opt, sizes, c):
    syms = [torch.randint(0, n, (B, L), device=dev) for n in sizes]
    t = torch.rand(B, 1, 1, device=dev)
    xs, vs, x1s = [], [], []
    for k, n in enumerate(sizes):
        x1 = c * nn.functional.one_hot(syms[k], n).float()
        x0 = torch.randn(B, L, n, device=dev)
        a = 5.0 if (k == 0 and len(sizes) > 1) else 1.0
        al, dal = (1 - t) ** a, -a * (1 - t) ** (a - 1)
        xs.append(al * x0 + (1 - al) * x1)
        vs.append(dal * (x0 - x1))
        x1s.append(x1)
    I, Id, X1 = torch.cat(xs, -1), torch.cat(vs, -1), torch.cat(x1s, -1)
    params = {k: v.detach() for k, v in net.named_parameters()}
    out, jv = jvp(lambda x: functional_call(net, params, (x,)), (I,), (Id,))
    l_tr = ((net(I) - (out + jv).detach()) ** 2).sum(-1).mean()
    l_b = sum(nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), s.reshape(-1)) for z, s in zip(net.logits(X1), syms))
    l_a = sum(nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), s.reshape(-1)) for z, s in zip(net.logits(I), syms))
    loss = l_tr + l_b + l_a
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach())


sizes = sizes_of(args.V, args.code)
c = 1.0 if args.code == "flat" else len(sizes) ** -0.5
net = MapNet(sizes, c, L, d=args.width, layers=args.layers, heads=max(4, args.width // 64)).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
npar = sum(p.numel() for p in net.parameters())
r = dict(V=args.V, code=args.code, sizes=sizes, D=sum(sizes), d=args.width, layers=args.layers, B=B, params=npar,
         device=dev.type)
try:
    for _ in range(3):
        step(net, opt, sizes, c)
    sync()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ts, peak = [], 0
    for _ in range(8):
        t0 = time.perf_counter()
        step(net, opt, sizes, c)
        sync()
        ts.append(time.perf_counter() - t0)
        peak = max(peak, peak_memory())
    with torch.no_grad():
        x = torch.randn(B, L, sum(sizes), device=dev)
        for _ in range(3):
            net(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(8):
            net(x)
        sync()
        sample_s = (time.perf_counter() - t0) / 8
    ts.sort()
    r.update(step_s=ts[len(ts) // 2], peak_gb=peak / 2 ** 30, sample_s=sample_s)
except RuntimeError as e:  # out of memory
    r.update(error=str(e)[:200])
print(json.dumps(r), flush=True)
