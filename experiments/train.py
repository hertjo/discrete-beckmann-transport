"""Train one flat DBTM or coarse-to-fine model on the synthetic language and evaluate its samples (Section 7.2).

Evaluates 2,000 samples (kappa = 0.9) from Algorithm 1 after k = 1, 2, 4 evaluations and from the token-level
sampler after k = 1, 2, 4, 8 evaluations, and writes results/runs/<name>.json (and <name>.pt with --save).

Examples
  python experiments/train.py --config flat:a=1 --d 64 --steps 30000 --tag _std --save
  python experiments/train.py --config flat:a=1.497 --d 64 --steps 30000 --ril 1 --tag _ril
  python experiments/train.py --config c2f:a=1,1 --d 96 --steps 30000 --tag _std --save
  python experiments/train.py --config c2f:a=1,1 --C 4 --W 4 --d 32 --steps 200 --nsamp 200 --tag _smoke
Codes: 'flat:a=<a>', 'c2f:a=<a1>,<a2>' (energy-matched), or a named code (flat_a1, c2f_a51, c2f_sigma, ...).
"""
import argparse
import json

import torch

import _paths
from beckmann.language import Language
from beckmann.model import default_device
from beckmann.sampling import refine, refine_tokens
from beckmann.training import make_config, run_name, train

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--C", type=int, default=32)
ap.add_argument("--W", type=int, default=32)
ap.add_argument("--S", type=int, default=2)
ap.add_argument("--L", type=int, default=8)
ap.add_argument("--d", type=int, default=64, help="transformer width")
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--ril", type=float, default=0.0, help="weight of the refinement-in-loop loss")
ap.add_argument("--nsamp", type=int, default=2000)
ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
ap.add_argument("--tag", default="")
ap.add_argument("--save", action="store_true", help="also save the weights (.pt)")
a = ap.parse_args()

dev = default_device() if a.device == "auto" else torch.device(a.device)
lang = Language(a.C, a.W, a.S, a.L, seed=0)
cfg = make_config(a.config, lang)
print(f"device {dev}  V={lang.V}  code {cfg}", flush=True)
net, nparam, log = train(cfg, lang, a.seed, a.steps, dev, batch=a.batch, d=a.d, ril=a.ril)
net.eval()
gen = torch.Generator(device=dev)
gen.manual_seed(10_000 + a.seed)
res = dict(d=a.d, config=a.config, seed=a.seed, steps=a.steps, nparam=nparam, cfg=cfg, log=log,
           entropy_rate=lang.entropy_rate(), eval={}, eval_token={}, ril=a.ril,
           C=lang.C, W=lang.W, S=lang.S, L=lang.L, V=lang.V)
for k in (1, 2, 4):
    res["eval"][str(k)] = lang.evaluate(refine(net, cfg, a.nsamp, k, lang.L, dev, gen=gen))
    print("blocks", k, json.dumps(res["eval"][str(k)]), flush=True)
for k in (1, 2, 4, 8):
    res["eval_token"][str(k)] = lang.evaluate(refine_tokens(net, cfg, a.nsamp, k, lang.L, dev, gen=gen))
    print("tokens", k, json.dumps(res["eval_token"][str(k)]), flush=True)
runs = _paths.RESULTS / "runs"
runs.mkdir(exist_ok=True)
name = run_name(a.config, lang.V, a.d, lang.L, a.seed, a.tag)
json.dump(res, open(runs / f"{name}.json", "w"), indent=1)
if a.save:
    torch.save(net.state_dict(), runs / f"{name}.pt")
print("wrote", runs / f"{name}.json")
