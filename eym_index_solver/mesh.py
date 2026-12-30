"""Spectral-element meshes in xi = ln rho: Gauss-Lobatto nodes of degree p on each element, Gauss quadrature.

    Mesh(edges, p)        nodes `xi`, connectivity `conn`, quadrature `xi_q`, `w_q`, basis `B` and derivatives; `at_q`
                          evaluates nodal fields at the quadrature points, `interp` anywhere
    uniform_mesh          equal elements
    mesh_for              equal elements about xi = 0, wide enough for a given number of half-waves in the throat
    graded_mesh           equal elements between break points, a width for each interval
    refine                every element halved (the degree is kept)
    refine_near           the elements near one point divided
    widen                 the domain extended at either end, fields carried over
    transfer              a finite element function carried to another mesh
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(None)
def _reference(p, nq):
    """Gauss-Lobatto nodes, barycentric Lagrange basis and derivatives at nq Gauss points on [-1, 1]."""
    from numpy.polynomial import legendre as Lg
    cp = np.zeros(p + 1); cp[p] = 1.0
    inner = np.real(Lg.legroots(Lg.legder(cp)))
    x = np.concatenate([[-1.0], np.sort(inner), [1.0]])
    xq, wq = Lg.leggauss(nq)
    V = Lg.legvander(x, p)
    Vinv = np.linalg.inv(V)
    B = Lg.legvander(xq, p) @ Vinv
    dV = np.stack([Lg.legval(xq, Lg.legder(np.eye(p + 1)[i])) if i else np.zeros(nq) for i in range(p + 1)], axis=1)
    return x, xq, wq, B, dV @ Vinv


class Mesh:
    """Spectral-element mesh on the element edges `edges` (in xi), degree p: Gauss-Lobatto nodes `xi` (n = nel p + 1),
    `conn`, p + 3 Gauss points `xi_q` per element, weights `w_q`, reference basis `B` and its derivative `Dref`."""
    def __init__(self, edges, p=6):
        self.edges = np.asarray(edges, float)
        self.p = p
        self.nel = len(self.edges) - 1
        self.x, self.xq, self.wq, self.B, self.Dref = _reference(p, p + 3)
        self.h = np.diff(self.edges)
        mid = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.xi_q = mid[:, None] + 0.5 * self.h[:, None] * self.xq[None, :]
        self.w_q = 0.5 * self.h[:, None] * self.wq[None, :]
        self.n = self.nel * p + 1
        nodes = mid[:, None] + 0.5 * self.h[:, None] * self.x[None, :]
        self.xi = np.concatenate([nodes[:, :-1].ravel(), [self.edges[-1]]])
        self.conn = np.arange(p + 1)[None, :] + p * np.arange(self.nel)[:, None]

    def at_q(self, f):
        """Values and xi-derivatives at the quadrature points of a nodal array f of shape (n, ...)."""
        fe = f[self.conn]
        v = np.einsum('qi,ei...->eq...', self.B, fe)
        d = np.einsum('qi,ei...->eq...', self.Dref, fe)
        return v, d * (2.0 / self.h).reshape((-1,) + (1,) * (d.ndim - 1))

    def interp(self, f, xi_new, derivative=False):
        """Evaluate the finite element function f, or its xi-derivative, at points xi_new (constant outside the mesh)."""
        from numpy.polynomial import legendre as Lg
        xi_new = np.atleast_1d(np.asarray(xi_new, float))
        xc = np.clip(xi_new, self.edges[0], self.edges[-1])
        e = np.clip(np.searchsorted(self.edges, xc, side='right') - 1, 0, self.nel - 1)
        t = 2.0 * (xc - self.edges[e]) / self.h[e] - 1.0
        Vinv = np.linalg.inv(Lg.legvander(self.x, self.p))
        B = Lg.legvander(t, self.p) @ Vinv
        if derivative:
            B = (Lg.legvander(t, self.p - 1) @ (np.array([Lg.legder(c) for c in np.eye(self.p + 1)]).T @ Vinv)) * (2.0 / self.h[e])[:, None]
        return np.einsum('ki,ki...->k...', B, f[self.conn[e]])


def uniform_mesh(a=-12.0, b=14.0, h=0.5, p=6):
    """A `Mesh` of degree p on [a, b] with round((b - a) / h) equal elements (of width h when h divides b - a)."""
    return Mesh(np.linspace(a, b, int(round((b - a) / h)) + 1), p)


def mesh_for(n, half_wave, tail=22.0, h=0.5, p=10):
    """Equal elements of width h and degree p on [-L, L], 2 L = h ceil((2 tail + n half_wave) / h): room about xi = 0
    for n half-waves of length `half_wave` (pi / omega, with omega from `halfwaves.throat`) and a tail on either side.
    Where 2 L / h is a whole number in exact arithmetic, rounding can add one element (tail 1.05, h 0.7, n 0 gives 4
    elements, not 3): the domain is then one element wider than asked, never narrower."""
    L = tail + 0.5 * half_wave * n
    m = int(np.ceil(2 * L / h))
    return uniform_mesh(-0.5 * h * m, 0.5 * h * m, h, p)


def graded_mesh(breaks, widths, p=6):
    """Equal elements on each interval [breaks[i], breaks[i + 1]], at most widths[i] wide: a mesh that is fine where
    the solution needs it (a throat, a horizon, a wall) and coarse elsewhere.  `breaks` increases (at least two points);
    `widths` has one entry less."""
    breaks, widths = np.asarray(breaks, float), np.asarray(widths, float)
    if len(breaks) < 2 or len(widths) != len(breaks) - 1 or np.any(np.diff(breaks) <= 0) or np.any(widths <= 0):
        raise ValueError("graded_mesh needs at least two increasing breaks and one positive width for each interval")
    edges = [breaks[:1]]
    for a, b, h in zip(breaks[:-1], breaks[1:], widths):
        edges.append(np.linspace(a, b, max(1, int(np.ceil((b - a) / h - 1e-9))) + 1)[1:])
    return Mesh(np.concatenate(edges), p)


def refine(mesh):
    """Every element halved; the degree is kept."""
    mids = 0.5 * (mesh.edges[:-1] + mesh.edges[1:])
    edges = np.empty(2 * mesh.nel + 1)
    edges[0::2] = mesh.edges
    edges[1::2] = mids
    return Mesh(edges, mesh.p)


def refine_near(mesh, x0, factor=16, half=1.0):
    """The elements that meet [x0 - half, x0 + half] divided into `factor` (integer >= 1) equal parts each; the degree
    is kept.  Carry the fields over with `transfer`."""
    if not isinstance(factor, (int, np.integer)) or isinstance(factor, bool) or factor < 1:
        raise ValueError("refine_near needs an integer factor >= 1")
    factor = int(factor)
    edges = []
    for a, b in zip(mesh.edges[:-1], mesh.edges[1:]):
        f = factor if (b > x0 - half and a < x0 + half) else 1
        edges.extend(np.linspace(a, b, f + 1)[:-1])
    edges.append(mesh.edges[-1])
    return Mesh(np.array(edges), mesh.p)


def transfer(mesh_old, f, mesh_new):
    """Nodal values on `mesh_new` of the finite element function with nodal values f (shape (n,) or (n, k)) on
    `mesh_old`; constant beyond the ends of the old mesh.  It is exact when the new mesh refines the old one with the same
    or a higher degree, and an interpolation otherwise: solve again on the new mesh (`System.make_state`, then Newton)."""
    return mesh_old.interp(np.asarray(f, float), mesh_new.xi)


def widen(mesh, f, a=None, b=None):
    """The domain extended to [a, b] (an end given as None stays) by elements as wide as the end elements; the nodal
    fields f (shape (n,) or (n, k)) are carried over and continued by their end values.  Returns (new mesh, new f).
    The domain is never cut: an end given inside the present domain is ignored, without notice."""
    e = np.asarray(mesh.edges, float)
    left, right = np.zeros(0), np.zeros(0)
    if a is not None and a < e[0]:
        h = e[1] - e[0]
        left = e[0] - h * np.arange(int(np.ceil((e[0] - a) / h - 1e-9)), 0, -1)
    if b is not None and b > e[-1]:
        h = e[-1] - e[-2]
        right = e[-1] + h * np.arange(1, int(np.ceil((b - e[-1]) / h - 1e-9)) + 1)
    new = Mesh(np.concatenate([left, e, right]), mesh.p)
    return new, mesh.interp(f, np.clip(new.xi, e[0], e[-1]))
