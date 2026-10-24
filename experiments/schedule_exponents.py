"""Exponents used in the trained experiments (Section 7.2).

  a* for flat DBTM: the schedule rule (best single window) for n = V and sigma = 1.
  (a_1, a_2) for the two-level code (C = W = v): the z-ordered packing at the effective prior scale
  sigma / c = sqrt(2) of the energy-matched code (vertex scale c = 2^{-1/2}).
Also reports the window shares of the default schedules a = 1 and a = (1, 1), a = (5, 1).

Usage: python experiments/schedule_exponents.py   -> results/schedule_exponents.json
"""
import json

import numpy as np

import _paths
from beckmann.schedules import best_flat_exponent, packed_exponents, s_of, window_share

out = {}
for V in (64, 256, 1024, 4096):
    v = int(round(np.sqrt(V)))
    a_flat, m_flat = best_flat_exponent(V, 1.0)
    se = np.sqrt(2.0)
    a_c2f, m_c2f = packed_exponents(v, 2, se)
    out[V] = dict(v=v, flat_a=a_flat, flat_share=m_flat, flat_a1_share=window_share(1, 1.0, s_of(V)),
                  c2f_a=a_c2f, c2f_share=m_c2f, c2f_a11_share=window_share(1, se, s_of(v)),
                  c2f_a51_shares=[window_share(5, se, s_of(v)), window_share(1, se, s_of(v))])
    print(f"V={V:5d}: flat a*={a_flat:.3f} (share {m_flat:.3f}, linear {out[V]['flat_a1_share']:.3f})   "
          f"two-level v={v}: a=({a_c2f[0]:.3f}, {a_c2f[1]:.3f}) (share {m_c2f:.3f})")
json.dump(out, open(_paths.RESULTS / "schedule_exponents.json", "w"), indent=1)
