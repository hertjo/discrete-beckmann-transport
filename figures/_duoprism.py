"""2D drawing of the duoprism Delta^2 x Delta^2.

The 4D affine hull is mapped to 3D by (p, q) -> (p^T Theta, 0) + beta (q^T Theta) [u1 u2]^T, with Theta the vertices
of an equilateral triangle and u1, u2 fixed tilted directions, and then viewed from azimuth -90 deg, elevation 72 deg.
"""
import numpy as np

TRI = np.array([[0.0, 1.0], [-0.866, -0.5], [0.866, -0.5]])
BETA = 0.55
CLUSTERS = ["flow", "map", "model"]
WORDS = {(0, 0): "flow", (0, 1): "stream", (0, 2): "current",
         (1, 0): "map", (1, 1): "chart", (1, 2): "atlas",
         (2, 0): "model", (2, 1): "network", (2, 2): "graph"}
ATOMS = [(a, b) for a in range(3) for b in range(3)]
E = np.array([np.r_[np.eye(3)[a], np.eye(3)[b]] for a, b in ATOMS])


def to3(x, phi=0.4, tilt=0.45, beta=BETA):
    x = np.atleast_2d(x)
    X4 = np.c_[x[:, :3] @ TRI, x[:, 3:] @ TRI]
    c, s = np.cos(phi), np.sin(phi)
    u1 = np.array([0.7 * c, 0.7 * s, tilt])
    u2 = np.array([-0.7 * s, 0.7 * c, tilt * 0.35])
    return np.c_[X4[:, 0], X4[:, 1], np.zeros(len(X4))] + beta * (X4[:, 2:3] * u1 + X4[:, 3:4] * u2)


_az, _el = np.radians(-90.0), np.radians(72.0)
_CD = np.array([np.cos(_el) * np.cos(_az), np.cos(_el) * np.sin(_az), np.sin(_el)])
_CR = np.cross([0, 0, 1.0], _CD)
_CR /= np.linalg.norm(_CR)
_CU = np.cross(_CD, _CR)
_q = np.c_[to3(E) @ _CR, to3(E) @ _CU]
_c, _s = (_q.max(0) + _q.min(0)) / 2, (_q.max(0) - _q.min(0)).max()


def view(x6, cx=0.0, cy=0.0, size=1.0, aspect=1.0):
    """Ambient points in R^6 -> 2D drawing coordinates, centred at (cx, cy) with the given size."""
    P = to3(np.atleast_2d(x6))
    q = (np.c_[P @ _CR, P @ _CU] - _c) / _s
    return np.c_[cx + q[:, 0] * size, cy + q[:, 1] * size * aspect]
