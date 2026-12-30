"""The spectrum of a solution on the directions that leave a face: transverse, imaginary (chiral) and spin-l blocks.

Setting.  A solution of a model is often a solution of a smaller one, lifted: an SU(2) solution embedded in SU(N), a
solution on a face w = E q of a bigger model, a real solution of a model with complex fields.  At such a solution the
Hessian of the mass splits.  Let T hold constant directions of field space as its columns, and perturb w -> w + T y(xi).
If

    (i)   the face is a consistent truncation (the gradient of W has no component along T on the face:
          `charts.face_defect`, `lie.slice_defect`), and
    (ii)  T is orthogonal to the face in the kinetic matrix G,

then the perturbations T y do not move the metric at first order and do not mix with the perturbations inside the face,
and the Hessian of the bigger model is the direct sum of the Hessian of the face (with the metric) and of the form

    Q[y] = 2 int A { (T y)'^T G (T y)' + (1/2) (T y)^T V_ww (T y) } d xi ,        A = e^-xi chi / phi^3,

with further terms from dG/dw when G depends on the fields.  Consequences: the index of the lifted solution is the index
in the face plus the number of negative eigenvalues of Q, and T itself can be split further into subspaces that Q does
not mix (the multiplets of a residual symmetry), each with its own count.

How it is computed.  Q is not written again for each model: `block` takes the field-field part of the exact Hessian that
`System.grad_hess` assembles for the bigger model (with its pin, if any) and projects it on T.  So it holds for every
model, with a constant or a field-dependent kinetic matrix, and it is the same matrix that `System.index` counts.  The
count of negative eigenvalues is the block LDL^T sweep of `inertia`, exact for the discrete problem.  Eigenvalues are
those of Q[y] = lambda int A (T y)^T G (T y), the normalisation of `System.spectrum`.

`coupling` measures what (i) and (ii) assume: the largest entry of the scaled Hessian between the directions T and
everything else (the metric and the rest of field space).  It is at rounding level when the split is exact; when it is
not small the block is still the Hessian restricted to the perturbations T y, but its count is not a part of the index.

Gauge directions.  A continuous symmetry of the bigger model that moves the solution off the face gives exact null
vectors of Q.  Two ways to deal with them: the pin of `System` (a penalty at the inner node and, for
the directions that it does not hold, the complement terms of pin.py at interior nodes; both are part of the Hessian
that `block` projects, and `pin=False` leaves them out), or the restriction to the weight-orthogonal complement of the
gauge vectors (`gauge_modes`, then `Block.spectrum(remove=...)`).  The second changes no non-zero eigenvalue; the first
gives the right count of negative eigenvalues and moves the eigenvalues themselves.  A count below another number than 0
therefore leaves the complement terms out (`Block.negatives`), as `System.index` does.

    block             the transverse block of a system at a state: element matrices K and M
    Block             .negatives(shift), .spectrum(count, remove, vectors), .assemble()
    coupling          the largest scaled Hessian entry between T and the rest
    complement        the G-orthogonal complement of a face, G-orthonormal
    gauge_modes       the symmetry directions of a state inside span(T), as nodal vectors
    split             negative counts of several subspaces at once, with the coupling
    scalar_negatives  negative eigenvalues of  int A { y'^2 + U y^2 }  for a given U (Sturm count)
    spin_l_negatives  the spin-l multiplets around an embedded SU(2) solution, in any group
"""
from __future__ import annotations

import numpy as np

from .inertia import sweep


class Block:
    """The Hessian of the mass on the perturbations T y (see the module docstring).

    K, M     element matrices of Q and of the weight, shape (nel, (p + 1) k, (p + 1) k), k = number of columns of T; scaled
             at the nodes by `s` = A^(-1/2), which changes no eigenvalue
    K0       K without the complement terms of the pin (pin.py), for the counts below a shift; K itself if none is given
    mesh, k, s"""

    def __init__(self, K, M, mesh, k, s, K0=None):
        self.K, self.M, self.mesh, self.k, self.s = K, M, mesh, k, s
        self.K0 = K if K0 is None else K0

    def negatives(self, shift=0.0):
        """Number of eigenvalues below `shift` (0: the negative ones), by the block LDL^T sweep: exact for the discrete
        problem, no eigenvalue iteration.  Exact null vectors (gauge directions without a pin) are counted with a random
        sign: pin them, or count below a small positive or negative shift.

        For a `shift` other than 0 the complement terms of the pin are left out (`K0`): they hold null vectors, which the
        shifted matrix does not have, and would move the eigenvalues past the shift.  `spectrum` of a block that has such
        terms shows the moved eigenvalues; those counted here are the ones of `block(..., pin=False)`, up to the small
        effect of the penalty at node 0.  A null vector that node 0 does not hold is an eigenvalue 0 among them: it is
        counted below a positive shift and not below a negative one."""
        K = self.K0 - shift * self.M if shift else self.K
        return int(sweep(K, self.k, self.mesh.p)[0])

    def assemble(self):
        """Dense (K, M) of size n k, in the scaled unknowns (node-major: unknown i k + a is component a at node i)."""
        mesh, k = self.mesh, self.k
        N = mesh.n * k
        dof = (mesh.conn[:, :, None] * k + np.arange(k)).reshape(mesh.nel, -1)
        K, M = np.zeros((N, N)), np.zeros((N, N))
        I = np.repeat(dof[:, :, None], dof.shape[1], 2)
        J = np.repeat(dof[:, None, :], dof.shape[1], 1)
        np.add.at(K, (I, J), self.K)
        np.add.at(M, (I, J), self.M)
        return 0.5 * (K + K.T), 0.5 * (M + M.T)

    def spectrum(self, count=6, remove=None, vectors=False):
        """The lowest `count` eigenvalues (all of them for count=None), by a dense symmetric solve.

        `remove` is an array of nodal vectors (shape (n, k, r) or (n k, r), unscaled, as `gauge_modes` returns them): the
        problem is restricted to the weight-orthogonal complement of their span.  For exact null vectors that removes
        the zero eigenvalues and nothing else.  With `vectors`, also the eigenvectors, shape (n, k, count), unscaled and
        weight-orthonormal."""
        from scipy.linalg import eigh, null_space
        K, M = self.assemble()
        n, k = self.mesh.n, self.k
        Z = None
        if remove is not None:
            V = np.asarray(remove, float).reshape(n * k, -1) / np.repeat(self.s, k)[:, None]
            Z = null_space((M @ V).T)
            K, M = Z.T @ K @ Z, Z.T @ M @ Z
        hi = None if count is None else [0, min(count, K.shape[0]) - 1]
        if not vectors:
            return eigh(K, M, eigvals_only=True, subset_by_index=hi)
        lam, y = eigh(K, M, subset_by_index=hi)
        if Z is not None:
            y = Z @ y
        return lam, (np.repeat(self.s, k)[:, None] * y).reshape(n, k, -1)


def _with_pin(sy, st, pin, complement=True):
    """The Hessian element matrices of `sy` at `st` with the pin as asked, without its complement terms if not
    `complement`; the system's own pin setting is restored."""
    ref = sy.ref
    try:
        if not pin:
            sy.clear_pin()
        elif sy.model.J is not None and sy.ref is None:
            sy.set_pin(st)
        return (sy.grad_hess(st) if complement else sy._hessian_without_complement(st))[2]
    finally:
        sy.ref = ref


def _root_scale(mesh, st):
    """A^(-1/2) at the nodes, A = e^-xi chi / phi^3: the scaling of the transverse forms.

    At a regular horizon chi vanishes at node 0, and Newton leaves a rounding error of either sign there, for which this number
    is not finite.  The value of the next node is used instead: any positive
    scaling gives the same counts and the same eigenvalues.  At a regular centre chi is constant near node 0."""
    chi = np.array(st.chi, float)
    horizon = chi[0] <= 1e-10 * chi[1]
    if horizon:
        chi[0] = chi[1]
    s = np.exp(0.5 * mesh.xi) * np.sqrt(st.phi ** 3 / chi)
    if horizon:
        s[0] = s[1]
    return s


def block(sy, st, T, pin=True):
    """The transverse block of the system `sy` (of the bigger model) at its state `st`, on the directions T (shape
    (m, k): constant directions of field space as columns).

    `pin`: with a symmetric model the pin of `sy` is part of the Hessian, set at `st` if none is set (as `System.index`
    does); pin=False leaves it out, and then the gauge directions inside span(T) are exact null vectors."""
    mesh, m, nv = sy.mesh, sy.model.m, sy.nv
    T = np.asarray(T, float).reshape(m, -1)
    k, p = T.shape[1], mesh.p
    s = _root_scale(mesh, st)                                       # A^(-1/2) at the nodes
    sc = s[mesh.conn]

    def project(H, factor):
        H = H.reshape(mesh.nel, p + 1, nv, p + 1, nv)[:, :, 2:, :, 2:]
        P = factor * np.einsum('ca,eicjd,db->eiajb', T, H, T, optimize=True)
        P = P * sc[:, :, None, None, None] * sc[:, None, None, :, None]
        P = P.reshape(mesh.nel, (p + 1) * k, (p + 1) * k)
        return 0.5 * (P + np.transpose(P, (0, 2, 1)))
    K = project(_with_pin(sy, st, pin), 2.0)
    K0 = project(_with_pin(sy, st, pin, complement=False), 2.0) if sy._terms else None      # complement terms in K
    return Block(K, project(sy.mass_elements(st), 1.0), mesh, k, s, K0)


def coupling(sy, st, T, pin=True):
    """The largest entry of the scaled Hessian of `sy` at `st` between the directions T and everything else: the metric
    unknowns and the directions R of field space with R^T G T = 0 at each node, G the kinetic matrix there (condition
    (ii) of the module docstring).  Both the node-0 penalty and the complement terms of the pin (pin.py) use the
    kinetic metric G, so an exact G-orthogonal split stays decoupled whether `pin` is True or False.  The scaled
    Hessian has entries of order one, so this is a relative measure; at rounding level the block of T is an exact
    summand of the Hessian, and its negative count adds to the index of the rest.  The rounding level is 1e-13 for an
    SU(2) solution in the usual fields of principal SU(N), where the components cancel exactly.  In other fields it
    grows like exp(-xi_min) with a deep inner end: for the same solution in two fields of SU(3) that mix in G, 1e-10 on
    a mesh from xi = -14 and 2e-5 from -26, against 0.04 for a direction T that is off by 0.05."""
    mesh, m, nv = sy.mesh, sy.model.m, sy.nv
    T = np.asarray(T, float).reshape(m, -1)
    k, p = T.shape[1], mesh.p
    s = sy.scaling(st)
    H = sy.scaled(_with_pin(sy, st, pin), s).reshape(mesh.nel, p + 1, nv, p + 1, nv)
    sw = s.reshape(mesh.n, nv)[:, 2:]
    # at every node: an orthonormal basis Q of the scaled directions T / s, and of the rest R (metric and complement)
    Tn = T[None, :, :] / sw[:, :, None]
    Qfull = np.linalg.qr(Tn, mode='complete')[0]                    # (n, m, m): first k columns span T / s
    rest = Qfull
    if sy.model.kin is not None:                                    # the scaling makes only the diagonal of G equal to 1
        Gn = sw[:, :, None] * np.asarray(sy.model.kin(st.w)[0], float) * sw[:, None, :]
        rest = np.linalg.qr(Gn @ Tn, mode='complete')[0]            # the last m - k columns: r^T G T = 0
    U_T = np.zeros((mesh.n, nv, k)); U_T[:, 2:, :] = Qfull[:, :, :k]
    U_R = np.zeros((mesh.n, nv, nv - k)); U_R[:, 0, 0] = 1.0; U_R[:, 1, 1] = 1.0; U_R[:, 2:, 2:] = rest[:, :, k:]
    c = np.einsum('eiar,eiajb,ejbt->eirjt', U_R[mesh.conn], H, U_T[mesh.conn], optimize=True)
    return float(np.max(np.abs(c))) if c.size else 0.0


def complement(E, g):
    """Directions orthogonal to the face spanned by the columns of E (shape (m, k)) in the kinetic matrix `g` (the
    vector of a diagonal matrix, shape (m,), or a matrix (m, m)): T of shape (m, m - k) with E^T G T = 0 and
    T^T G T = 1.  For a model with a constant kinetic matrix use g = model.g."""
    E = np.asarray(E, float)
    E = E.reshape(E.shape[0], -1)
    G = np.diag(np.asarray(g, float)) if np.ndim(g) == 1 else np.asarray(g, float)
    L = np.linalg.cholesky(G)                                       # G = L L^T; orthogonality in G = Euclidean for L^T v
    Q = np.linalg.qr(L.T @ E, mode='complete')[0][:, E.shape[1]:]
    return np.linalg.solve(L.T, Q)


def gauge_modes(model, w, T, g=None, tol=1e-9):
    """The symmetry directions J_k w of the nodal fields w (shape (n, m)) that lie in span(T), as nodal vectors of the
    block: shape (n, k, r) with one vector for each generator whose direction does not vanish.  T must be orthonormal in
    the kinetic matrix (`complement` gives that); `g` defaults to model.g.  Pass the result as `remove` to
    `Block.spectrum`.  The model's generators must be constant matrices (model.J of shape (m, m) or (r, m, m))."""
    if model.J is None:
        return np.zeros((w.shape[0], np.asarray(T).reshape(model.m, -1).shape[1], 0))
    if callable(model.J):
        raise ValueError("gauge_modes needs constant generators (model.J as matrices)")
    T = np.asarray(T, float).reshape(model.m, -1)
    g = model.g if g is None else g
    G = np.diag(np.asarray(g, float)) if np.ndim(g) == 1 else np.asarray(g, float)
    out = []
    for J in np.asarray(model.J, float).reshape(-1, model.m, model.m):
        v = (w @ J.T) @ G @ T                                       # components of J w along T, shape (n, k)
        if np.max(np.abs(v)) > tol:
            out.append(v)
    return np.stack(out, axis=-1) if out else np.zeros((w.shape[0], T.shape[1], 0))


def split(sy, st, subspaces, shift=0.0, pin=True):
    """Negative counts (eigenvalues below `shift`) of several subspaces at once.  `subspaces` maps a name to its
    directions T (shape (m, k)).  Returns a dict with a count for each name, and under 'coupling' the largest coupling of
    any of them to the rest (`coupling`): the counts are parts of the index when it is at rounding level."""
    out, worst = {}, 0.0
    for name, T in subspaces.items():
        out[name] = block(sy, st, T, pin).negatives(shift)
        worst = max(worst, coupling(sy, st, T, pin))
    out['coupling'] = worst
    return out


def scalar_negatives(mesh, st, U):
    """Number of negative eigenvalues of  int A { y'^2 + U y^2 } d xi  for one function y, A = e^-xi chi / phi^3, with U
    given at the quadrature points (shape (nel, nq), e.g. from `mesh.at_q` of the fields).  By Sturm's theorem it is the
    number of zeros of the solution that is regular at the origin; here it is the inertia of the finite element matrix."""
    f, _ = mesh.at_q(np.column_stack([st.phi, st.chi]))
    A = np.exp(-mesh.xi_q) * f[..., 1] / f[..., 0] ** 3
    D = mesh.Dref[None] * (2.0 / mesh.h)[:, None, None]
    K = np.einsum('eq,eqi,eqj->eij', mesh.w_q * A, D, D, optimize=True) + \
        np.einsum('eq,qi,qj->eij', mesh.w_q * A * U, mesh.B, mesh.B, optimize=True)
    s = _root_scale(mesh, st)
    K = K * s[mesh.conn][:, :, None] * s[mesh.conn][:, None, :]
    return int(sweep(K, 1, mesh.p)[0])


def spin_l_negatives(mesh, st, l=None, L=None, null=1e-7):
    """Negative modes of spin l around an embedded SU(2) solution, in any group.

    `st` is a solution of `su2_model` (field st.w[:, 0]).  Embedded in a larger group by a homomorphism of su(2), the
    perturbations transverse to the embedding do not move the metric at first order and split into multiplets of spin l;
    a component y of spin l has the form  int A { y'^2 + [l (l + 1) w^2 - (1 - w^2)] y^2 }, which depends on the group
    only through the spins that occur.  So the index of the embedded solution in a model is its SU(2) index plus the sum
    of these counts over the multiplets of the model's fields (principal SU(N): l = 2, ..., N - 1).

    `L` replaces l (l + 1) by any real number (the coupling homotopy of the principal models has L = 2 (1 - s) +
    l (l + 1) s).  For L = 0 the function y = w is an exact null vector (the rotation of w by a gauge angle); `null` is
    added to the potential there to leave it out of the count."""
    L = l * (l + 1) if L is None else L
    w2 = mesh.at_q(st.w[:, 0])[0] ** 2
    return scalar_negatives(mesh, st, L * w2 - (1.0 - w2) + (null if L == 0 else 0.0))
