"""Half-wave moves in the throats of any model, and the closure test built on them.

Throat.  Where a soliton runs close to an extremal Reissner-Nordstrom throat, the fields sit near a critical point c of V:
the fields in a set Z vanish there and the others take the values that make the Yang-Mills force vanish.  Linearising the
Yang-Mills equation in the throat (N = (1 - r_c / r)^2, and in isotropic coordinates r - r_c = rho), a field j in Z obeys

    w'' + w' = (V_jj(c) / (2 g_j)) w   in xi = ln rho,   so   w ~ exp(-xi/2) cos(omega_j xi + const),
    omega_j = sqrt(kappa_j - 1/4),   kappa_j = -V_jj(c) / (2 g_j),

oscillating when kappa_j > 1/4, whatever the radius of the throat.  `throat(Z, model)` finds c by Newton from |vac| on the
gradient restricted to the fields not in Z, and returns |c|, omega and 2 V(c).  That is the case where the fields in Z
do not mix; when V_ZZ or the kinetic matrix is not diagonal there, the modes are the eigenvectors of
-(1/2) V_ZZ v = kappa G_ZZ v (`throat_modes`), and `throat` says so instead of returning the diagonal.  For principal
SU(N), V = (1/2) x^T C x with x_j = 1 - u_j^2, this is x_j = 1 (j in Z), (C x)_j = 0 (j not in Z), kappa_j = (C x)_j / gamma_j; for SU(4), Z = {1}, it
gives u_2^2 = 1/2, u_3^2 = 2/3, the values in Section IV A of Kleihaus, Kunz, Sood and Wirschins (1998).

Move.  Pick Z and a place where the profile looks most like that throat (`centres`).  'insert': cut there, move the
halves apart by one half-wave pi / omega, fill the gap with the linear solution and reverse the sign of the fields in Z
on the right.  'remove': cut out one half-wave instead.  Newton then goes to whatever solution is close; the node
numbers are read off afterwards and nothing is assumed about them.

Closure test (`work`, one move for a process pool).  Apply every move to every known solution, add what is new, repeat
until nothing new appears inside a box of node numbers.  This uses neither random starts nor the index, so it tests a
multi-start catalogue independently.  It is not a proof of completeness: a solution that no move reaches stays unseen.
The records are those of `search`: node counts per field, and the mirror w_a -> w_{m+1-a} only for models that have
it (`search.mirror_symmetric`).  The moves (`centres`, `move`) take one frequency for each field, so they apply to
throats whose fields do not mix; for the others `work_report` gives the reason 'no throat: ...' and no record.
"""
from functools import lru_cache

import numpy as np

from . import search as cs
from .mesh import Mesh, uniform_mesh
from .system import System


@lru_cache(None)
def _model(factory, args):
    """The model, built once per process (models hold closures and are not sent to workers)."""
    return factory(*args)


def _throat_point(Z, model, tol=1e-14, maxit=60):
    """The critical point c of V with the fields in Z at zero, by Newton from |vac| on the other fields; raises
    ValueError when Newton does not converge, when c is not a critical point of V in all fields, when c is a vacuum
    (V = 0: the vacuum set meets the plane of Z, and there is no throat), or when V'' or the kinetic matrix at c has
    entries between the fields in Z and the others (the linearised equation of the fields in Z is then not closed)."""
    Z = [int(j) for j in Z]
    Y = [j for j in range(model.m) if j not in Z]
    c = np.abs(np.asarray(model.vac, float)).copy()
    c[Z] = 0.0
    step = np.zeros(1)
    for _ in range(maxit if Y else 0):
        _, dV, ddV = model.pot(c)
        step = np.linalg.lstsq(ddV[np.ix_(Y, Y)], -dV[Y], rcond=None)[0]
        c[Y] += step
        if np.max(np.abs(step)) < tol:
            break
    V, dV, ddV = model.pot(c)
    if Y and not np.max(np.abs(step)) < 1e-10:
        raise ValueError(f"throat {Z}: Newton for the critical point did not converge")
    if np.max(np.abs(dV)) > 1e-9:
        raise ValueError(f"throat {Z}: the point found is not a critical point of V (|dV| = {np.max(np.abs(dV)):.1e})")
    if float(V) < 1e-12:
        raise ValueError(f"throat {Z}: the point found is a vacuum (V = {float(V):.1e}); this model has no throat with "
                         "exactly these fields at zero")
    G = np.diag(np.asarray(model.g, float)) if model.kin is None else np.asarray(model.kin(c)[0], float)
    for name, B in (("V''", ddV), ("the kinetic matrix", G)):
        cross = B[np.ix_(Z, Y)]
        if cross.size and np.max(np.abs(cross)) > 1e-10 * max(1.0, float(np.max(np.abs(B)))):
            raise ValueError(f"throat {Z}: the fields in Z do not separate from the others at the point found ({name} has "
                             f"the entry {np.max(np.abs(cross)):.3g} between them)")
    return Z, c, float(V), ddV, G


def throat_modes(Z, model, tol=1e-14, maxit=60):
    """The throat in which the fields in Z vanish, with the fields in Z allowed to mix: (c, kappa, modes, 2 V(c)).

    The linearised Yang-Mills equation in the throat is  G_ZZ (y'' + y') = (1/2) V_ZZ y  for the fields in Z, so the
    oscillating solutions are the eigenvectors of  -(1/2) V_ZZ v = kappa G_ZZ v  with kappa > 1/4, of frequency
    sqrt(kappa - 1/4).  `kappa` holds the eigenvalues in increasing order and `modes` the eigenvectors as columns, in
    the fields of Z in the order given, orthonormal in G_ZZ.  c has its signs as found (from |vac|)."""
    Z, c, V, ddV, G = _throat_point(Z, model, tol, maxit)
    from scipy.linalg import eigh
    kappa, modes = eigh(-0.5 * ddV[np.ix_(Z, Z)], G[np.ix_(Z, Z)])
    return c, kappa, modes, 2.0 * V


def throat(Z, model, tol=1e-14, maxit=60):
    """(|c|, omega, 2 V(c)) of the throat in which the fields in Z vanish (indices from 0).  Others may vanish there too:
    c is the critical point found with the fields of Z held at 0.

    omega[j] is the frequency of the field j in Z, sqrt(kappa_j - 1/4) with kappa_j = -V_jj(c) / (2 g_j).  It is NaN for a
    field of Z that does not oscillate (kappa_j <= 1/4) and for the fields outside Z, which sit at their values c.

    This form, one frequency for each field, holds when the fields in Z do not mix at the throat: V_ZZ and G_ZZ diagonal,
    as in the principal models.  When they mix (a principal model written in other fields, for example) the function
    raises ValueError: use `throat_modes`, which returns the frequencies of the mixed modes.  It also raises when the
    point found is not a throat (see `_throat_point`)."""
    Z, c, V, ddV, G = _throat_point(Z, model, tol, maxit)
    for name, B in (("V''", ddV[np.ix_(Z, Z)]), ("the kinetic matrix", G[np.ix_(Z, Z)])):
        off = B - np.diag(np.diagonal(B))
        if off.size and np.max(np.abs(off)) > 1e-10 * max(1.0, float(np.max(np.abs(B)))):
            raise ValueError(f"throat {Z}: the fields in Z mix at the throat ({name} has the entry "
                             f"{np.max(np.abs(off)):.3g} between them); use throat_modes")
    om = np.full(model.m, np.nan)
    for j in Z:
        kap = -ddV[j, j] / (2.0 * G[j, j])
        if kap > 0.25:
            om[j] = np.sqrt(kap - 0.25)
    return np.abs(c), om, 2.0 * V


def centres(mesh, w, Z, u0, om, keep=2):
    """Up to `keep` values of xi where the profile w on `mesh` is most like the throat Z, best first: the local minima
    of a distance to the throat, with its values u0 and frequencies om from `throat`."""
    x = np.linspace(mesh.edges[0] + 2, mesh.edges[-1] - 2, 1200)
    v = mesh.interp(w, x)
    d = np.gradient(v, x, axis=0)
    s = np.zeros(len(x))
    for j in range(w.shape[1]):
        s += v[:, j] ** 2 + (d[:, j] / om[j]) ** 2 if j in Z else 2.0 * (np.abs(v[:, j]) - u0[j]) ** 2 + d[:, j] ** 2
    loc = [i for i in range(1, len(x) - 1) if s[i] <= s[i - 1] and s[i] <= s[i + 1]]
    loc.sort(key=lambda i: s[i])
    return [float(x[i]) for i in loc[:keep]]


def move(mesh, w, Z, om, c, kind):
    """Half-wave move at xi = c: 'insert' adds one half-wave (mean pi / om[j], j in Z) of the linear throat solution
    on a new mesh (h = 0.5, p = 7), else one is removed; fields in Z flip sign beyond c. Returns (mesh, w)."""
    half = float(np.mean([np.pi / om[j] for j in Z]))
    if kind == 'insert':
        a, b = mesh.edges[0] - half / 2, mesh.edges[-1] + half / 2
        new = uniform_mesh(a, a + 0.5 * np.ceil((b - a) / 0.5), 0.5, 7)
        xi = new.xi
        left = xi < c
        W = np.where(left[:, None], mesh.interp(w, np.minimum(xi + half / 2, c)), mesh.interp(w, np.maximum(xi - half / 2, c)))
        for j in Z:
            W[~left, j] *= -1.0
        g = np.abs(xi - c) < half / 2
        v0, vp, vm = mesh.interp(w, np.array([c, c + 1e-3, c - 1e-3]))
        y = (xi[g] - c) * np.pi / half
        for j in Z:
            p, q = v0[j], (vp[j] - vm[j]) / 2e-3 / om[j]
            W[g, j] = np.cosh((xi[g] - c) / 2) * np.exp(-half / 4) * (-q * np.cos(y) + p * np.sin(y))
        return new, W
    xi = mesh.xi                                                                  # remove: overlap the halves by one half-wave
    s = 0.5 * (1.0 + np.tanh(2.0 * (xi - c)))
    lo, hi = mesh.edges[0], mesh.edges[-1]
    L, R = mesh.interp(w, np.clip(xi - half / 2, lo, hi)), mesh.interp(w, np.clip(xi + half / 2, lo, hi))
    for j in Z:
        R[:, j] *= -1.0
    return mesh, (1.0 - s)[:, None] * L + s[:, None] * R


def work_report(job):
    """One move on one solution: job = (factory, args, edges, p, w, Z, kind, which, nmax), the model being factory(*args).
    Returns (record, reason): a `search` record with 'how' = (kind, Z counted from 1) and the reason 'ok', or None and why
    the move gave nothing: 'no throat: ...', 'no oscillation', 'no place', 'newton', 'nodes' (none, or more than nmax),
    'polish', or 'error: ...' for an exception.  A run in which every move fails for the same reason is a run that
    tested nothing: read the reasons."""
    factory, args, edges, p, w, Z, kind, which, nmax = job
    MODEL = _model(factory, tuple(args))
    try:
        mesh = Mesh(edges, p)
        try:
            u0, om, _ = throat(Z, MODEL)
        except ValueError as e:
            return None, f"no throat: {e}"
        if not np.all(np.isfinite([om[j] for j in Z])):
            return None, 'no oscillation'
        cen = centres(mesh, w, Z, u0, om)
        if which >= len(cen):
            return None, 'no place'
        new, W = move(mesh, w, Z, om, cen[which], kind)
        sy = System(MODEL, new)
        st, ok = sy.newton(sy.make_state(W), maxit=60, tol=1e-9)
        if not ok:
            return None, 'newton'
        pre = [cs.zeros(st.w[:, a]) for a in range(MODEL.m)]
        if max(pre) > nmax or sum(pre) == 0:
            return None, 'nodes'
        out = cs.polish(MODEL, st, new)
        if out is None:
            return None, 'polish'
        rec = cs.canonical(cs.record(MODEL, *out))
        rec['how'] = (kind, tuple(int(z) + 1 for z in Z))
        return rec, 'ok'
    except Exception as e:
        return None, f"error: {type(e).__name__}: {e}"


def work(job):
    """`work_report` without the reason: the record, or None (for a process pool)."""
    return work_report(job)[0]
