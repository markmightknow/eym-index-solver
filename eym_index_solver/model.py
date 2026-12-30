"""The interface between a model and the numerics: `Model`, and building blocks for potentials.

A model of m real gauge fields w = (w_1, ..., w_m) enters the static, spherically symmetric equations only through the
density in xi = ln rho

    W(w, w') = sum_ab G_ab(w) w_a' w_b' + V(w),

with G = diag(g) constant (`Model.g`) or given by `Model.kin(w)` -> (G, dG, ddG).  `Model.pot(w)` returns (V, dV, ddV) for
w of shape (..., m).  Normalisation: 2 V(0) = 1, so that the uncharged towers accumulate at M = 1; `mass_unit` multiplies
M to give the mass in the units of the literature.  `vac` is the value of w at a regular origin.  `J` generates a
continuous symmetry; the solver removes its zero modes with a pin (System.set_pin).

Relation to the Lie data (G = (1/2) |Lambda_+'|^2, P = (1/8) |Lambda_0 - [Lambda_+, Lambda_-]|^2, inner product
2 k Re Tr(X^H Y)): with q^2 = 2 P(0) and fields u = s w,   g = a s^2 / (2 q^2),  V(w) = P(s w) / q^2,  mass_unit = q.
`lie.from_matrices` applies it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class InconsistentSliceWarning(UserWarning):
    """The fields of a model span a slice, or a face, that is not a consistent truncation: the gradient of the full
    potential has a part normal to it, so critical points of the model need not solve the full equations."""


@dataclass
class Model:
    """A model of m real gauge fields: the density W = sum_a g_a w_a'^2 + V(w) in xi = ln rho, or
    W = sum_{a,b} G_ab(w) w_a' w_b' + V(w) when `kin` is given, with the regular-origin value `vac`, the `mass_unit`,
    the symmetry generators `J` and free-form `info`.

    `pot(w)` returns (V, dV, ddV) for w of shape (..., m).
    If `kin` is not None, `kin(w)` returns (G, dG, ddG) of shapes (..., m, m), (..., m, m, m) and (..., m, m, m, m),
    with G[..., a, b] = G_ab(w), dG[..., c, a, b] = dG_ab/dw_c, ddG[..., c, d, a, b] = d^2 G_ab/(dw_c dw_d).
    `J` is None, an (m, m) or (k_sym, m, m) generator array, or a callable `J(w_ref)` returning (m,) or (k_sym, m).
    """
    name: str
    g: np.ndarray
    pot: object
    vac: np.ndarray                      # vacuum used at the origin
    mass_unit: float = 1.0               # multiply M by this to get the mass in the units of the literature
    J: object | None = None              # generator(s) of a continuous symmetry, or None
    info: dict = field(default_factory=dict)
    kin: object | None = None            # optional state-dependent kinetic matrix G(w) -> (G, dG, ddG)

    @property
    def m(self):
        """The number of fields m, len(g)."""
        return len(self.g)


def _quadratic_in_x(C):
    """V = (1/2) x^T C x with x_a = 1 - w_a^2 (sum-of-squares form: no cancellation near the vacuum)."""
    C = np.asarray(C, float)
    m = len(C)

    def pot(w):
        x = 1.0 - w * w
        y = x @ C
        V = 0.5 * np.sum(x * y, axis=-1)
        dV = -2.0 * w * y
        ddV = 4.0 * w[..., :, None] * w[..., None, :] * C
        ddV[..., np.arange(m), np.arange(m)] += -2.0 * y
        return V, dV, ddV
    return pot


quadratic_in_x = _quadratic_in_x


def sum_of_squares(Q, a, c=1.0):
    """V = c sum_j (a_j - w^T Q_j w)^2 (Q of shape (k, m, m)): a sum of squares of quadratics, the form of every
    Yang-Mills potential P = (1/8) |Lambda_0 - [Lambda_+, Lambda_-]|^2 on a real slice (see lie.py).  Only the
    symmetric part of each Q_j enters V; a Q_j that is not symmetric is replaced by it."""
    Q = np.asarray(Q, float)
    Q = 0.5 * (Q + np.swapaxes(Q, -1, -2))
    a = np.asarray(a, float)

    def pot(w):
        Qw = np.einsum('jab,...b->...ja', Q, w)                  # (..., k, m)
        r = a - np.einsum('...ja,...a->...j', Qw, w)             # (..., k)
        V = c * np.sum(r * r, axis=-1)
        dV = -4.0 * c * np.einsum('...j,...ja->...a', r, Qw)
        ddV = 8.0 * c * np.einsum('...ja,...jb->...ab', Qw, Qw) - 4.0 * c * np.einsum('...j,jab->...ab', r, Q)
        return V, dV, ddV
    return pot


def check_model(model, points=None, h=1e-5, seed=0):
    """Consistency of a model, as a dict of the largest errors found:

        dV, ddV         derivatives of V against central differences, relative to the size of the derivative
        dG, ddG         the same for the kinetic matrix of `kin` (0 without one)
        normalisation   |2 V(0) - 1|
        vacuum          V(vac) + |dV(vac)|
        symmetry        |dV . J w| and the change of the kinetic matrix along J w: G J + (G J)^T for a constant matrix,
                        with the derivative of G along J w added for a field-dependent one (0 without a symmetry or
                        for a callable J)
        kinetic         0 where the kinetic matrix is symmetric and positive definite at the points and at the vacuum;
                        else its asymmetry, or 1 - (smallest eigenvalue) / (largest), which is 1 or more
        slice           the largest defect recorded when the model was built on a slice (lie.slice_defect) or on a face
                        (charts.face_defect); 0 if none was recorded, which says nothing about a model written by hand,
                        and NaN if the test of the face had no point to test
    `points` (shape (n, m)) defaults to 20 random points in [-1.5, 1.5]^m."""
    m = model.m
    rng = np.random.default_rng(seed)
    W = rng.uniform(-1.5, 1.5, (20, m)) if points is None else np.atleast_2d(np.asarray(points, float))
    V, dV, ddV = model.pot(W)
    E = np.eye(m) * h
    Vp = np.stack([model.pot(W + e)[0] for e in E], -1)
    Vm = np.stack([model.pot(W - e)[0] for e in E], -1)
    dVp = np.stack([model.pot(W + e)[1] for e in E], -1)
    dVm = np.stack([model.pot(W - e)[1] for e in E], -1)
    out = dict(
        dV=float(np.max(np.abs((Vp - Vm) / (2 * h) - dV)) / max(1.0, float(np.max(np.abs(dV))))),
        ddV=float(np.max(np.abs((dVp - dVm) / (2 * h) - ddV)) / max(1.0, float(np.max(np.abs(ddV))))),
        dG=0.0, ddG=0.0,
        normalisation=abs(2.0 * float(model.pot(np.zeros(m))[0]) - 1.0),
    )
    V0, dV0, _ = model.pot(np.asarray(model.vac, float))
    out['vacuum'] = float(V0) + float(np.max(np.abs(dV0)))
    if model.kin is not None:
        G, dG, ddG = model.kin(W)
        Gp = np.stack([model.kin(W + e)[0] for e in E], 1)          # (n, c, m, m)
        Gm = np.stack([model.kin(W - e)[0] for e in E], 1)
        dGp = np.stack([model.kin(W + e)[1] for e in E], 1)         # (n, d, c, m, m)
        dGm = np.stack([model.kin(W - e)[1] for e in E], 1)
        out['dG'] = float(np.max(np.abs((Gp - Gm) / (2 * h) - dG))) / max(1.0, float(np.max(np.abs(dG))))
        out['ddG'] = float(np.max(np.abs((dGp - dGm) / (2 * h) - ddG))) / max(1.0, float(np.max(np.abs(ddG)) if ddG.size else 1.0))
    sym = 0.0
    if model.J is not None and not callable(model.J):
        Js = np.asarray(model.J, float)
        Js = Js if Js.ndim == 3 else Js[None]
        for J in Js:
            sym = max(sym, float(np.max(np.abs(np.einsum('na,ab,nb->n', dV, J, W)))))
            if model.kin is None:
                GJ = model.g[:, None] * J
                sym = max(sym, float(np.max(np.abs(GJ + GJ.T))))
            else:
                GJ = G @ J
                lie = np.einsum('nc,ncab->nab', W @ J.T, dG) + GJ + np.swapaxes(GJ, -1, -2)
                sym = max(sym, float(np.max(np.abs(lie))))
    out['symmetry'] = sym
    pts = np.concatenate([W, np.asarray(model.vac, float)[None]], axis=0)
    Gk = np.broadcast_to(np.diag(np.asarray(model.g, float)), (len(pts), m, m)) if model.kin is None else np.asarray(model.kin(pts)[0], float)
    kinetic = float(np.max(np.abs(Gk - np.swapaxes(Gk, -1, -2)))) / max(1e-300, float(np.max(np.abs(Gk))))
    kinetic = kinetic if kinetic > 1e-12 else 0.0
    ev = np.linalg.eigvalsh(0.5 * (Gk + np.swapaxes(Gk, -1, -2)))
    ratio = float(np.min(ev[:, 0] / np.maximum(ev[:, -1], 1e-300)))
    if not ratio > 1e-12:
        kinetic = max(kinetic, 1.0 - ratio)
    out['kinetic'] = kinetic
    recorded = [model.info.get(key) for key in ('slice_defect', 'face_defect')]
    out['slice'] = float(np.max([0.0] + [x for d in recorded if d is not None
                                         for x in (d.values() if isinstance(d, dict) else [d])]))      # NaN if one is
    return out
