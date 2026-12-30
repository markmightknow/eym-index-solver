r"""Models from Lie data, in NumPy only: any gauge group, any consistent slice of real fields, complex fields realified.

Data.  Matrices of one representation of the complexified Lie algebra: Lambda_0, the element of the Cartan subalgebra
that fixes the spherically symmetric ansatz, and slice generators E_1, ..., E_m, so that Lambda_+ = sum_a w_a E_a for real
fields w.  For complex fields give E_a and i E_a as separate generators (`complexify`).  With Lambda_- = Lambda_+^H (the
involution c(X) = -X^H) and the inner product <X, Y> = 2 k Re Tr(X^H Y):

    G(w')  = (1/2) |Lambda_+'|^2 = k sum_ab Re Tr(E_a^H E_b) w_a' w_b',
    P(w)   = (1/8) |Lambda_0 - [Lambda_+, Lambda_-]|^2 = (k/4) |X(w)|_F^2,     X(w) = Lambda_0 - sum_ab w_a w_b F_ab,
    F_ab   = (1/2) ([E_a, E_b^H] + [E_b, E_a^H]).

X(w) is a quadratic map into the real span of {Lambda_0, F_ab}.  In an orthonormal basis of that span (Frobenius inner
product of the matrices as real vectors) P is a sum of squares of quadratics, (k/4) sum_j (a_j - w^T Q_j w)^2, evaluated by
`model.sum_of_squares`.

Normalisation (model.py): q^2 = 2 P(0) = (k/2) |Lambda_0|_F^2; the kinetic matrix is G / q^2, V = P / q^2 (so 2 V(0) = 1),
and mass_unit = q.  An optional `scale` s makes the solver's fields w the physical ones divided by s (u = s w), for example
unit-origin fields.

Residual symmetry.  An anti-Hermitian Z with [Z, Lambda_0] = 0 acts by Lambda_+ -> [Z, Lambda_+], a unitary change of
basis that leaves Lambda_0, P and G unchanged.  If it maps the slice into itself it is a linear vector field w -> J w on
the fields, a continuous symmetry whose zero modes the solver must pin.  `from_matrices(..., residual=True)` finds all of
them: it solves the linear conditions [Z, E_a] = sum_b J_ba E_b for Z in the centraliser of Lambda_0 in u(n) and J real.
(The centraliser is taken in u(n), not in the gauge algebra: an extra symmetry of the functional has zero modes too.)

Consistent slices.  A critical point of the functional on a slice solves the full equations only if the slice is a
consistent truncation: at every point of the slice the gradient of P over all of V_2, which is -k [X(w), Lambda_+], must
lie in the real span of the E_a.  The fixed set of a symmetry is such a slice; an arbitrary choice of generators is not.  `slice_defect` measures the part of the gradient
normal to the slice, and `from_matrices` warns when it does not vanish.  On a consistent slice the constraint of the
static equations, [Lambda_+', Lambda_-] = [Lambda_+, Lambda_-'], needs no separate treatment: by the Jacobi identity the
second-order equations conserve the difference of its two sides times the metric weight of Lambda_+', and that product
vanishes at a regular origin.

principal(G_S, s).  The principal model of a simple algebra from the symmetrised Cartan matrix (Gram matrix) G_S of its
simple roots: mu = 2 G_S^{-1} 1, q^2 = sum mu, g = mu / q^2, C = mu_a (G_S)_ab mu_b / (2 q^2), V = (1/2) x^T C(s) x with
x = 1 - u^2 and the coupling homotopy C(s) = s C + (1 - s) diag(g).  For A_{N-1} it is sun_principal(N, s).
"""
from __future__ import annotations

import warnings

import numpy as np

from .model import InconsistentSliceWarning, Model, _quadratic_in_x, sum_of_squares


def _vec(X):
    """Complex matrices (..., n, n) as real vectors (..., 2 n^2)."""
    X = np.asarray(X, complex)
    flat = X.reshape(X.shape[:-2] + (-1,))
    return np.concatenate([flat.real, flat.imag], axis=-1)


def complexify(E):
    """Generators of complex fields w_a = x_a + i y_a as real fields (x, y): the list E followed by i E."""
    E = [np.asarray(e, complex) for e in E]
    return E + [1j * e for e in E]


def _null_space(A, rtol=1e-10):
    if A.shape[0] == 0:
        return np.eye(A.shape[1])
    _, s, Vh = np.linalg.svd(A)
    top = s[0] if len(s) else 0.0
    rank = int(np.sum(s > rtol * max(top, 1e-300)))
    return Vh[rank:].T


def centraliser(L0):
    """A basis of the anti-Hermitian matrices Z with [Z, L0] = 0 (real dimension of the centraliser of L0 in u(n)).

    Tolerance: the null space is cut at 1e-10 of the largest singular value, so eigenvalues of L0 closer than about
    1e-10 count as equal (diag(1, 1 + eps, -2) has dimension 3 for eps = 1e-9 and 5 for eps = 1e-11)."""
    L0 = np.asarray(L0, complex)
    n = L0.shape[0]
    basis = []
    for i in range(n):
        for j in range(i, n):
            if i == j:
                Z = np.zeros((n, n), complex); Z[i, i] = 1j; basis.append(Z)
            else:
                Z = np.zeros((n, n), complex); Z[i, j], Z[j, i] = 1.0, -1.0; basis.append(Z)
                Z = np.zeros((n, n), complex); Z[i, j], Z[j, i] = 1j, 1j; basis.append(Z)
    A = np.stack([_vec(Z @ L0 - L0 @ Z) for Z in basis], axis=1)
    N = _null_space(A)
    return [sum(c * Z for c, Z in zip(col, basis)) for col in N.T]


def slice_symmetries(E, Z_list, tol=1e-10):
    """Generators J (k, m, m) of the linear vector fields w -> J w that the Z in `Z_list` induce on the slice spanned by E
    (all real combinations of the Z that map the slice into itself), orthonormalised; None if there are none."""
    E = [np.asarray(e, complex) for e in E]
    m, nz = len(E), len(Z_list)
    if nz == 0:
        return None
    vE = np.stack([_vec(e) for e in E], axis=1)                                    # (2 n^2, m)
    rows = []
    for a in range(m):
        blk = np.zeros((vE.shape[0], nz + m * m))
        for i, Z in enumerate(Z_list):
            blk[:, i] = _vec(Z @ E[a] - E[a] @ Z)
        for b in range(m):
            blk[:, nz + b * m + a] = -vE[:, b]                                      # J[b, a]
        rows.append(blk)
    N = _null_space(np.concatenate(rows, axis=0), rtol=tol)
    Js = [col[nz:].reshape(m, m) for col in N.T]
    Js = [J for J in Js if np.max(np.abs(J)) > tol]
    if not Js:
        return None
    U, s, Vh = np.linalg.svd(np.stack([J.ravel() for J in Js], axis=0), full_matrices=False)
    keep = s > tol * s[0]
    return Vh[keep].reshape(-1, m, m)


_VACUUM_STARTS = 64


def _zeros_of_quadratic_map(a_, Q, pot, count=1, starts=_VACUUM_STARTS, seed=0, tol=1e-8, report=None):
    """Up to `count` distinct zeros of w -> a_ - Q(w, w), the vacua of V = c |a_ - Q(w, w)|^2, in the order found (all
    that the starts reach for count=None).  `report`, a dict, receives 'smallest', the smallest V at the end of any
    start, 'hits', how many starts ended at each zero, and 'starts', how many were made.

    The first start is all ones with plain Gauss-Newton steps (the vacuum of the unit-origin models).  The others are
    random points of [-2, 2]^m (seeded) with Gauss-Newton steps halved until the residual decreases: at a symmetric
    start such as all ones the Jacobian can lose rank and the plain iteration then stalls away from the vacuum."""
    m = Q.shape[-1]
    if count is not None and count <= 0:
        if report is not None:
            report['hits'], report['starts'] = [], 0
        return np.zeros((0, m))
    rng = np.random.default_rng(seed)

    def res(w):
        return a_ - np.einsum('ab,iab->i', np.outer(w, w), Q)

    found, hits, trial = [], [], -1
    for trial in range(starts + 1):
        w = np.ones(m) if trial == 0 else rng.uniform(-2.0, 2.0, m)
        for _ in range(100 if trial == 0 else 300):
            r = res(w)
            Jr = -2.0 * np.einsum('iab,b->ia', Q, w)
            step = np.linalg.lstsq(Jr, -r, rcond=None)[0]
            if trial:
                f, t = float(r @ r), 1.0
                while t > 1e-8 and float(res(w + t * step) @ res(w + t * step)) >= f > 0.0:
                    t *= 0.5
                step = t * step
            w = w + step
            if np.max(np.abs(step)) < 1e-15:
                break
        if np.all(np.isfinite(w)) and pot(w)[0] <= 1e-16:
            # on a continuous orbit of vacua Jr is nearly singular along the orbit, so `rcond=None` stalls near 1e-11;
            # polishing orthogonal to the near-null directions reaches machine precision
            for _ in range(2):
                r = res(w)
                Jr = -2.0 * np.einsum('iab,b->ia', Q, w)
                step = np.linalg.lstsq(Jr, -r, rcond=1e-6)[0]
                if float(res(w + step) @ res(w + step)) < float(r @ r):
                    w = w + step
                else:
                    break
        if report is not None and np.all(np.isfinite(w)):
            report['smallest'] = min(report.get('smallest', np.inf), float(pot(w)[0]))
        if pot(w)[0] <= 1e-20:
            known = next((i for i, v in enumerate(found) if not np.max(np.abs(w - v)) > tol), None)
            if known is not None:
                hits[known] += 1
                continue
            found.append(w)
            hits.append(1)
            if count is not None and len(found) >= count:
                break
    if report is not None:
        report['hits'], report['starts'] = hits, trial + 1
    return np.array(found).reshape(len(found), m)


def vacua(model, count=8, starts=_VACUUM_STARTS, seed=0, report=None):
    """A sample of the vacua (zeros of V) of a model built by `from_matrices`: up to `count`
    distinct ones, all that were found for count=None, as an array (k, m) in the solver's fields, from all ones and
    `starts` seeded random starts.  An empty array means that none was found; ValueError for a model that does not carry
    a quadratic map (the named models in `gauge_models`).

    The list need not be complete.  Principal SU(N) has 2^(N - 1) vacua; the default 64 starts find all 8 of SU(4), 26
    to 30 of the 32 of SU(6) and about 40 of the 64 of SU(7), and 1500 starts find all of them.
    `report`, a dict, receives 'hits', the number of starts that ended at each vacuum returned, and 'starts', the number
    made: with count=None, vacua that were hit only once are a sign that others are missing, so raise `starts`.  With a
    continuous symmetry the vacua form orbits, the points returned are samples of them, and each is hit once."""
    if 'quadratic_map' not in model.info:
        raise ValueError(f"vacua: '{model.name}' has no quadratic map; vacua works only for models built by "
                         "`from_matrices`")
    a_, Q = model.info['quadratic_map']
    return _zeros_of_quadratic_map(a_, Q, model.pot, count=count, starts=starts, seed=seed, report=report)


def slice_defect(L0, E, points=8, seed=0):
    """How far the slice spanned by E is from a consistent truncation (module docstring), as a dict of relative errors,
    all 0 for a slice whose critical points solve the full equations:

        hermitian   |L0 - L0^H| / |L0|: the formulas of this module take Lambda_0 Hermitian
        weight      max_a |[L0, E_a] - 2 E_a| / |E_a|: the generators must lie in V_2
        gradient    the largest part of the gradient of P normal to the slice, relative to the gradient, over `points`
                    random points of the slice (the normal part is a cubic polynomial in w, so it vanishes at random
                    points only if it vanishes identically)
    """
    L0 = np.asarray(L0, complex)
    E = [np.asarray(e, complex) for e in E]
    rng = np.random.default_rng(seed)
    A = np.stack([_vec(e) for e in E], axis=1)
    out = dict(hermitian=float(np.linalg.norm(L0 - L0.conj().T) / np.linalg.norm(L0)),
               weight=max(float(np.linalg.norm(L0 @ e - e @ L0 - 2.0 * e) / np.linalg.norm(e)) for e in E),
               gradient=0.0)
    for _ in range(points):
        w = rng.uniform(-1.5, 1.5, len(E))
        Lp = sum(c * e for c, e in zip(w, E))
        X = L0 - (Lp @ Lp.conj().T - Lp.conj().T @ Lp)
        D = _vec(X @ Lp - Lp @ X)
        size = float(np.linalg.norm(D))
        if size > 0.0:
            normal = D - A @ np.linalg.lstsq(A, D, rcond=None)[0]
            out['gradient'] = max(out['gradient'], float(np.linalg.norm(normal)) / size)
    return out


def from_matrices(L0, E, k, name="model from Lie data", vac=None, scale=None, Z=None, residual=False, info=None,
                  slice_check="warn"):
    """The solver's Model for Lambda_0 = L0, slice generators E (list of n x n matrices) and inner-product factor k.

    E: linearly independent over the reals (ValueError otherwise).
    vac: the fields at a regular origin, a zero of V.  If None it is found by Gauss-Newton from all ones and, failing
    that, from random starts; with a continuous symmetry it is then one point of the orbit of vacua, and where the vacua
    form several orbits it is a point of the orbit found first: give `vac` to choose
    another (`vacua` samples them).  `info['vacuum']` says 'searched' or 'given'.
    scale: u = scale * w, one entry for each generator.
    Z: anti-Hermitian matrices commuting with L0 whose induced symmetries are pinned (ValueError for a Z that is not);
    residual=True takes all of them.
    slice_check: what to do when the slice is not a consistent truncation (`slice_defect` above 1e-9): "warn" (an
    InconsistentSliceWarning), "raise" (a ValueError) or "off".  The defect is kept in `info['slice_defect']`.
    """
    L0 = np.asarray(L0, complex)
    E = [np.asarray(e, complex) for e in E]
    m = len(E)
    gram = np.real(np.einsum('aij,bij->ab', np.conj(np.stack(E)), np.stack(E)))
    if np.linalg.matrix_rank(gram, tol=1e-10 * float(np.max(np.abs(gram)))) < m:
        raise ValueError(f"{name}: the generators are linearly dependent over the reals; the kinetic matrix would be singular")
    if scale is not None and np.size(scale) != m:
        raise ValueError(f"{name}: scale has {np.size(scale)} entries for {m} generators")
    for z in ([] if Z is None else Z):
        z = np.asarray(z, complex)
        size = float(np.max(np.abs(z)))
        if not size > 0 or np.max(np.abs(z + z.conj().T)) > 1e-10 * size:
            raise ValueError(f"{name}: a matrix in Z is not anti-Hermitian (or vanishes)")
        if np.max(np.abs(z @ L0 - L0 @ z)) > 1e-10 * size * float(np.max(np.abs(L0))):
            raise ValueError(f"{name}: a matrix in Z does not commute with Lambda_0")
    defect = None
    if slice_check != "off":
        defect = slice_defect(L0, E)
        if max(defect.values()) > 1e-9:
            text = (f"{name}: the slice is not a consistent truncation ({', '.join(f'{k_} {v:.1e}' for k_, v in defect.items())}); "
                    "its critical points need not solve the full equations")
            if slice_check == "raise":
                raise ValueError(text)
            warnings.warn(text, InconsistentSliceWarning, stacklevel=2)
    s = np.ones(m) if scale is None else np.asarray(scale, float)
    q2 = 0.5 * k * float(np.sum(np.abs(L0) ** 2))
    if not q2 > 0:
        raise ValueError("Lambda_0 must not vanish")
    # kinetic matrix and the quadratic map X(w), both in the solver's fields w (u = s w)
    Gk = k * np.real(np.einsum('aij,bij->ab', np.conj(np.stack(E)), np.stack(E))) * np.outer(s, s) / q2
    F = np.empty((m, m), dtype=object)
    for a in range(m):
        for b in range(m):
            F[a, b] = 0.5 * ((E[a] @ E[b].conj().T - E[b].conj().T @ E[a]) + (E[b] @ E[a].conj().T - E[a].conj().T @ E[b]))
    vF = np.stack([[_vec(F[a, b]) * s[a] * s[b] for b in range(m)] for a in range(m)])     # (m, m, 2 n^2)
    span = np.concatenate([_vec(L0)[None], vF.reshape(m * m, -1)], axis=0).T
    U, sv, _ = np.linalg.svd(span, full_matrices=False)
    U = U[:, sv > 1e-12 * sv[0]]                                                   # orthonormal basis of the span
    a_ = U.T @ _vec(L0)
    Q = np.einsum('ji,abj->iab', U, vF)
    Q = 0.5 * (Q + np.transpose(Q, (0, 2, 1)))
    pot = sum_of_squares(Q, a_, k / (4.0 * q2))
    vacuum = 'given'
    if vac is None:
        vacuum, seen = 'searched', {}
        found = _zeros_of_quadratic_map(a_, Q, pot, count=1, report=seen)
        if not len(found):
            raise ValueError(f"{name}: no zero of V was found on the slice, from all ones and from {_VACUUM_STARTS} random "
                             f"starts (the smallest V reached was {seen.get('smallest', np.nan):.2e}); if "
                             "[Lambda_+, Lambda_-] = Lambda_0 has no solution on the slice, the model has no regular "
                             "origin there; otherwise give vac")
        vac = found[0]
    vac = np.asarray(vac, float)
    if pot(vac)[0] > 1e-20:
        raise ValueError(f"V(vac) = {pot(vac)[0]:.2e}: the given vac is not a vacuum")
    J = None
    Zs = centraliser(L0) if residual else ([] if Z is None else [np.asarray(z, complex) for z in Z])
    if Zs:
        Jphys = slice_symmetries(E, Zs)
        if Jphys is not None:
            J = np.einsum('a,kab,b->kab', 1.0 / s, Jphys, s)
            J = J[0] if len(J) == 1 else J
    diag = np.allclose(Gk, np.diag(np.diag(Gk)), rtol=0.0, atol=1e-14 * np.max(np.abs(Gk)))
    meta = dict(info or {}, q2=q2, k=k, scale=s, kinetic_matrix=Gk, slice_defect=defect, quadratic_map=(a_, Q),
                vacuum=vacuum)
    if diag:
        return Model(name, np.diag(Gk).copy(), pot, vac, mass_unit=float(np.sqrt(q2)), J=J, info=meta)
    zero3, zero4 = np.zeros((m, m, m)), np.zeros((m, m, m, m))

    def kin(w):
        shape = np.shape(w)[:-1]
        return (np.broadcast_to(Gk, shape + (m, m)), np.broadcast_to(zero3, shape + (m, m, m)),
                np.broadcast_to(zero4, shape + (m, m, m, m)))
    return Model(name, np.diag(Gk).copy(), pot, vac, mass_unit=float(np.sqrt(q2)), J=J, info=meta, kin=kin)


def principal(G_S, coupling=1.0, name="principal model"):
    """The principal model of the simple algebra with symmetrised Cartan matrix G_S, with the coupling homotopy.

    G_S must be symmetric and positive definite with all mu_a = 2 (G_S^-1 1)_a positive, as for the Gram matrix of the
    simple roots of a root system (ValueError otherwise).  That it is one is not tested: any such matrix gives a model.

    Mass units.  The normalised mass M is the same however a model is built; `mass_unit` = q is not, because q^2 scales
    with the inner product, so compare normalised masses across constructors:

        principal(G_S)             q^2 = sum mu, inversely proportional to the scale of G_S
        simple_root_gram           long roots of length^2 2 for A, B, C, D, E, F; long root 1 for G_2, whose q^2 = 56 is
                                   twice the 28 of G_2 as the face u_1 = u_3 of B_3
        from_matrices(L0, E, k)    q^2 = (k / 2) |Lambda_0|_F^2, which depends on k and on the representation; with
                                   k = 1 on the defining matrices of SU(4), q is that of principal
    """
    G_S = np.asarray(G_S, float)
    r = len(G_S)
    if G_S.shape != (r, r) or r == 0 or np.max(np.abs(G_S - G_S.T)) > 1e-12 * np.max(np.abs(G_S)):
        raise ValueError("G_S must be a symmetric square matrix")
    if not np.linalg.eigvalsh(G_S)[0] > 1e-12 * np.max(np.abs(G_S)):
        raise ValueError("G_S is not positive definite: not the Gram matrix of the simple roots of a root system")
    mu = 2.0 * np.linalg.solve(G_S, np.ones(r))
    if not np.all(mu > 0):
        raise ValueError(f"a coefficient mu_a = 2 (G_S^-1 1)_a is not positive ({mu.tolist()}): no principal model")
    q2 = float(np.sum(mu))
    g = mu / q2
    C1 = mu[:, None] * G_S * mu[None, :] / (2.0 * q2)
    C = coupling * C1 + (1.0 - coupling) * np.diag(g)
    return Model(name + ("" if coupling == 1.0 else f", coupling {coupling:g}"), g, _quadratic_in_x(C), np.ones(r),
                 mass_unit=float(np.sqrt(q2)), info=dict(coupling=coupling, q2=q2, C1=C1, G_S=G_S))


def simple_root_gram(kind, rank):
    """Gram matrix (alpha_a, alpha_b) of the simple roots of A_n, B_n, C_n, D_n, E_6..8, F_4 and G_2, in Bourbaki's
    numbering except G_2 (long root first).  Long roots have length^2 2, short roots 1 (B, C, F), except G_2, written with
    long root 1 and short root 1/3; the scale changes only `mass_unit` of `principal`.

    Ranks: A from 1, B and C from 2, D from 3 (D_3 is A_3 with the fields in the order 2, 1, 3); B_1, C_1, D_1 and D_2
    are not accepted (ValueError), nor is any other pair that is not in the list."""
    least = {"A": 1, "B": 2, "C": 2, "D": 3}
    if kind in least and not (isinstance(rank, (int, np.integer)) and rank >= least[kind]):
        raise ValueError(f"unsupported root system {kind}_{rank}: the rank of {kind} starts at {least[kind]}")
    n = rank
    G = np.zeros((n, n)) if isinstance(n, (int, np.integer)) and n > 0 else None
    if G is None:
        raise ValueError(f"unsupported root system {kind}_{rank}")
    if kind in ("A", "D", "E"):
        G += 2.0 * np.eye(n)
    if kind == "A":
        for i in range(n - 1):
            G[i, i + 1] = G[i + 1, i] = -1.0
        return G
    if kind == "B":
        for i in range(n - 1):
            G[i, i] = 2.0
            if i + 1 < n - 1:
                G[i, i + 1] = G[i + 1, i] = -1.0
        G[n - 1, n - 1] = 1.0
        G[n - 2, n - 1] = G[n - 1, n - 2] = -1.0
        return G
    if kind == "C":
        for i in range(n - 1):
            G[i, i] = 1.0
            if i + 1 < n - 1:
                G[i, i + 1] = G[i + 1, i] = -0.5
        G[n - 1, n - 1] = 2.0
        G[n - 2, n - 1] = G[n - 1, n - 2] = -1.0
        return G
    if kind == "D":
        for i in range(n - 2):
            G[i, i + 1] = G[i + 1, i] = -1.0
        G[n - 3, n - 1] = G[n - 1, n - 3] = -1.0
        return G
    if kind == "G" and n == 2:
        return np.array([[1.0, -0.5], [-0.5, 1.0 / 3.0]])
    if kind == "F" and n == 4:
        return np.array([[2.0, -1.0, 0.0, 0.0], [-1.0, 2.0, -1.0, 0.0], [0.0, -1.0, 1.0, -0.5], [0.0, 0.0, -0.5, 1.0]])
    if kind == "E" and n in (6, 7, 8):
        edges = [(0, 2), (1, 3), (2, 3), (3, 4), (4, 5)] + ([(5, 6)] if n >= 7 else []) + ([(6, 7)] if n >= 8 else [])
        for u, v in edges:
            G[u, v] = G[v, u] = -1.0
        return G
    raise ValueError(f"unsupported root system {kind}_{n}")
