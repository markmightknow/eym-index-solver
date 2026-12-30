"""Index-exact saddle solver for static, spherically symmetric EYM solitons with several real gauge fields.

Problem.  Isotropic coordinate rho = exp(xi), spatial metric phi^4 (d rho^2 + rho^2 d Omega^2), lapse chi/phi.
The gauge fields w = (w_1, ..., w_m) enter only through

        W(w, w') = sum_a g_a (dw_a/dxi)^2 + V(w)   [or  sum_{a,b} G_ab(w) (dw_a/dxi)(dw_b/dxi) + V(w)  if model.kin],
        m'(r)    = N (kinetic density in r) + V(w)/r^2 .

The equations are the critical points of ONE functional, linear in chi:

    S[phi, chi, w] = int { -e^xi phi' chi' + (1/2) e^-xi chi phi^-3 W(w) } dxi  -  e^L (phi - 1)(chi - 1) |_{xi = L}.

  * d/dchi  : Hamiltonian constraint            (e^xi phi')' = -(1/2) e^-xi W / phi^3,
  * d/dphi  : adjoint (static lapse) equation   (e^xi chi')' = +(3/2) e^-xi W chi / phi^4,
  * d/dw    : Yang-Mills equation               (A G_cb(w) w_b')' = (1/2) A (V_c + (dG_ab/dw_c) w_a' w_b'),
                                                A = e^-xi chi / phi^3,
  * the boundary term gives the exact exterior (Schwarzschild) condition phi' = -(phi - 1) at xi = L,
  * on the constraint  2 S = M  (the ADM mass), so S is the Lagrangian of "extremise the mass at fixed constraint".

Discretisation.  Conforming finite elements of degree p on Gauss-Lobatto nodes, the same space for phi, chi and
every w_a, Gauss quadrature.  Because S itself is discretised, the discrete equations are exactly the gradient of a
discrete S and the Newton matrix K is exactly symmetric.  Two consequences:

  (I1)  Haynsworth inertia additivity.  K = [[K_cc, K_cw], [K_wc, K_ww]] with c = (phi, chi).  K_cc has the form
        [[a, B], [B^T, 0]] with B invertible, so its inertia is (n, n, 0), n = number of nodes.  Hence
            index of the constrained mass Hessian  =  (number of negative eigenvalues of K) - n .
        The number of negative eigenvalues of K comes from a block-tridiagonal LDL^T sweep in O(n): no eigenvalue
        iteration, no tolerance, no subspace that can miss a mode.
  (I2)  The same sweep on K - (s/2) Mass counts the eigenvalues of the constrained Hessian below s (spectrum slicing).

Eigenvalues are those of  delta^2 M v = lambda A g v, the normalisation used throughout.

Solvers.
  * newton()       plain Newton on the full system (accepts saddles of every index).
  * ef_search(k)   eigenvector following: a Newton step whose components along eigenvectors with the wrong sign for
                   index k are reversed.  It is the second-order version of index-k saddle dynamics (i-HiSD).
  * continuation.py  pseudo-arclength continuation in a model parameter (Branch, follow); index changes mark folds and
                   pitchforks.

Gauge zero modes.  A model may have a global continuous symmetry w -> exp(theta J) w (or nonlinear orbit tangents
J(w_ref)).  Its null vectors are removed by the pin (pin.py), which has two parts.  The penalty
(c/2) |T(w_ref) (w - w_ref)|^2 at node 0 is zero at the solution and holds the generators that move the value there.
The complement holds the others (the generators that fix the vacuum value and move the solution further out) by one
term each in the Hessian, chosen for the state at hand; it does not enter S or the gradient.  Together they have as
many terms as the state has symmetry directions, which is the condition for adding nothing to the index.  A direction
gets a complement term only where it is a null vector of the Hessian (within pin.NULL_TOL): near a solution that the
symmetry fixes, the directions in which it moves a nearby state are not null, and a term on them would understate the
index.  Eigenvector following pins with a looser tolerance on its way (pin.SEARCH_TOL), which is a heuristic; what it
returns is checked with the exact one.

Models: model.py (the interface), gauge_models.py, lie.py, charts.py.

What this code does NOT give: no interval bounds, so nothing here is a proof.  Completeness of a list of solutions is
never certified; the signed count (sum of (-1)^index in a node class) is only a consistency test.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh, splu

from . import pin as _pin
from .inertia import sweep

CENTRE_TOL = 1e-2      # `System.centre_slope` above this at a tiny areal radius: the inner end of the mesh is too deep


@dataclass
class State:
    """Nodal fields of one configuration on a mesh: the conformal factor `phi` (n,), `chi` (n,) with lapse chi / phi,
    and the gauge fields `w` (n, m)."""
    phi: np.ndarray
    chi: np.ndarray
    w: np.ndarray          # (n, m)

    def copy(self):
        """A new State holding copies of `phi`, `chi` and `w`."""
        return State(self.phi.copy(), self.chi.copy(), self.w.copy())


def _kin_density(model, w, dw):
    """Kinetic density sum_a g_a dw_a^2 (when model.kin is None) or sum_{a,b} G_ab(w) dw_a dw_b."""
    if model.kin is None:
        return np.sum(model.g * dw * dw, axis=-1)
    G = model.kin(w)[0]
    return np.einsum('...a,...ab,...b->...', dw, G, dw)


def solve_metric(mesh, model, w, phi0=None, tol=1e-13, maxit=60):
    """phi from the Hamiltonian constraint (monotone Newton) and chi from the adjoint equation, for given w."""
    n, p = mesh.n, mesh.p
    wv, wd = mesh.at_q(w)
    W = _kin_density(model, wv, wd) + model.pot(wv)[0]
    ex, emx = np.exp(mesh.xi_q), np.exp(-mesh.xi_q)
    D = mesh.Dref[None] * (2.0 / mesh.h)[:, None, None]
    Kst = np.einsum('eq,eqi,eqj->eij', mesh.w_q * ex, D, D, optimize=True)
    eL = np.exp(mesh.edges[-1])
    sc = np.exp(-0.5 * mesh.xi)                                   # symmetric scaling: unknown = sc * (scaled unknown)

    def band(Ke):
        ab = np.zeros((2 * p + 1, n))
        I = np.repeat(mesh.conn[:, :, None], p + 1, 2)
        J = np.repeat(mesh.conn[:, None, :], p + 1, 1)
        np.add.at(ab, (p + I - J, J), Ke * sc[I] * sc[J])
        ab[p, -1] += eL * sc[-1] ** 2
        return ab

    def load(fq):
        r = np.zeros(n)
        np.add.at(r, mesh.conn, np.einsum('eq,qi->ei', mesh.w_q * fq, mesh.B))
        return r
    a = np.zeros(n) if phi0 is None else phi0 - 1.0               # a = phi - 1
    for it in range(maxit):
        av, ad = mesh.at_q(a)
        ph = 1.0 + av
        res = load(0.5 * emx * W * ph ** -3)
        np.add.at(res, mesh.conn, -np.einsum('eij,ej->ei', Kst, a[mesh.conn]))
        res[-1] -= eL * a[-1]
        Mz = np.einsum('eq,qi,qj->eij', mesh.w_q * 1.5 * emx * W * ph ** -4, mesh.B, mesh.B, optimize=True)
        da = sc * solve_banded((p, p), band(Kst + Mz), sc * res)
        t = 1.0
        while np.min(1.0 + a + t * da) < 0.3 and t > 1e-6:
            t *= 0.5
        a = a + t * da
        if np.max(np.abs(da) / (1.0 + np.abs(a))) < tol:
            break
    av, _ = mesh.at_q(a)
    ph = 1.0 + av
    q = 1.5 * emx * W * ph ** -4
    Mz = np.einsum('eq,qi,qj->eij', mesh.w_q * q, mesh.B, mesh.B, optimize=True)
    rhs = np.zeros(n)
    rhs[-1] = eL
    chi = sc * solve_banded((p, p), band(Kst + Mz), sc * rhs)
    return 1.0 + a, chi


class System:
    """Gradient and Hessian of S, inertia, spectrum and solvers for one model on one mesh.

    `pin` is the stiffness of the penalty at node 0 that removes the null vectors of a continuous symmetry (pin.py);
    0 switches the whole pin off, the complement included.  `complement` (True) says whether the Hessian of a pinned
    system also gets the complement terms, for the symmetry directions that the penalty at node 0 does not hold and
    that are null vectors of the Hessian.  `pin_report(st)` shows what the pin does at a state."""

    def __init__(self, model, mesh, pin=10.0):
        self.model, self.mesh, self.pin = model, mesh, pin
        self.complement = True
        m, p = model.m, mesh.p
        self.nv = m + 2
        self.N = mesh.n * self.nv
        ldof = (mesh.conn[:, :, None] * self.nv + np.arange(self.nv)).reshape(mesh.nel, -1)
        self.ldof = ldof
        k = ldof.shape[1]
        self.I = np.repeat(ldof[:, :, None], k, 2)
        self.Jc = np.repeat(ldof[:, None, :], k, 1)
        self.bw = (p + 1) * self.nv - 1
        self.ref = None                                            # reference value of w at node 0 for the pin
        self._lumped = np.zeros(mesh.n)                            # nodal weights int B_i dxi: the lumped scaled weight
        np.add.at(self._lumped, mesh.conn, np.einsum('eq,qi->ei', mesh.w_q, mesh.B))
        # size of the fields: the limits below (Newton gives up beyond |w| = 4, eigenvector following clips at 3, and
        # the step caps max_dw) were set for fields of unit size at the origin; they grow with the vacuum beyond 2
        self.w_factor = max(1.0, 0.5 * float(np.max(np.abs(np.asarray(model.vac, float)))))

    # --- local quantities --------------------------------------------------------------------------------------------
    def _fields(self, st):
        f = np.column_stack([st.phi, st.chi, st.w])
        return self.mesh.at_q(f)

    def grad_hess(self, st, hess=True, null_tol=None):
        """Returns (S, G, He): the discrete functional S with the boundary
        term and the penalty of the pin at node 0, its gradient G (length
        n (m + 2), node by node (phi, chi, w)) and the element Hessian
        blocks He; only (S, G) if not `hess`.

        The pin (see pin.py) enters in two parts.  The penalty at node 0 is
        in S, G and He, and it vanishes with its gradient at the state where
        the pin was set.  The complement terms are in He only: S and G are
        those of the functional with the node-0 penalty, so a state with
        G = 0 is a critical point whatever the complement is.  A symmetry
        direction that node 0 does not hold gets a complement term if it is
        a null vector of the second variation at `st` within `null_tol`
        (None: pin.NULL_TOL).  Without a pin (`ref` None or `pin` 0) He is
        the plain second variation, which is singular at a solution that
        the symmetry of the model moves."""
        mesh, mod = self.mesh, self.model
        m, nv = mod.m, self.nv
        f, d = self._fields(st)
        ph, ch, w = f[..., 0], f[..., 1], f[..., 2:]
        dph, dch, dw = d[..., 0], d[..., 1], d[..., 2:]
        V, dV, ddV = mod.pot(w)
        if mod.kin is None:
            g = mod.g
            Gdw = g * dw
            W = np.sum(g * dw * dw, axis=-1) + V
            dW_dw = dV
        else:
            Gk, dGk, ddGk = mod.kin(w)
            Gdw = np.einsum('...ab,...b->...a', Gk, dw)
            W = np.sum(dw * Gdw, axis=-1) + V
            dW_dw = dV + np.einsum('...cab,...a,...b->...c', dGk, dw, dw)
        ex, emx = np.exp(mesh.xi_q), np.exp(-mesh.xi_q)
        A = emx * ch * ph ** -3
        S = np.sum(mesh.w_q * (-ex * dph * dch + 0.5 * A * W)) - np.exp(mesh.edges[-1]) * (st.phi[-1] - 1) * (st.chi[-1] - 1)
        Fv = np.zeros(f.shape)                                      # derivative with respect to the values
        Fd = np.zeros(f.shape)                                      # derivative with respect to the slopes
        Fv[..., 0] = -1.5 * A / ph * W
        Fv[..., 1] = 0.5 * emx * ph ** -3 * W
        Fv[..., 2:] = 0.5 * A[..., None] * dW_dw
        Fd[..., 0] = -ex * dch
        Fd[..., 1] = -ex * dph
        Fd[..., 2:] = A[..., None] * Gdw
        B = mesh.B
        D = mesh.Dref[None] * (2.0 / mesh.h)[:, None, None]
        Ge = np.einsum('eq,eqa,qi->eia', mesh.w_q, Fv, B, optimize=True) + \
            np.einsum('eq,eqa,eqi->eia', mesh.w_q, Fd, D, optimize=True)
        G = np.zeros(self.N)
        np.add.at(G, self.ldof, Ge.reshape(mesh.nel, -1))
        eL = np.exp(mesh.edges[-1])
        last = (mesh.n - 1) * nv
        G[last] -= eL * (st.chi[-1] - 1.0)
        G[last + 1] -= eL * (st.phi[-1] - 1.0)
        pinv = None
        if mod.J is not None and self.ref is not None:
            T = _pin._node0_rows(mod, self.ref)
            pinv = T
            Td = T @ (st.w[0] - self.ref)
            S += 0.5 * self.pin * float(Td @ Td)
            G[2:2 + m] += self.pin * (T.T @ Td)
        if not hess:
            return S, G
        Hvv = np.zeros(f.shape + (nv,))
        Hvd = np.zeros(f.shape + (nv,))                             # value (row) with slope (column)
        Hdd = np.zeros(f.shape + (nv,))
        Hvv[..., 0, 0] = 6.0 * A / ph ** 2 * W
        Hvv[..., 0, 1] = Hvv[..., 1, 0] = -1.5 * emx * ph ** -4 * W
        c0 = -1.5 * (A / ph)[..., None] * dW_dw
        c1 = 0.5 * (emx * ph ** -3)[..., None] * dW_dw
        Hvv[..., 0, 2:] = c0; Hvv[..., 2:, 0] = c0
        Hvv[..., 1, 2:] = c1; Hvv[..., 2:, 1] = c1
        if mod.kin is None:
            Hvv[..., 2:, 2:] = 0.5 * A[..., None, None] * ddV
        else:
            ddW_dwdw = ddV + np.einsum('...cdab,...a,...b->...cd', ddGk, dw, dw)
            Hvv[..., 2:, 2:] = 0.5 * A[..., None, None] * ddW_dwdw
            Hvd[..., 2:, 2:] = A[..., None, None] * np.einsum('...cab,...a->...cb', dGk, dw)
        Hvd[..., 0, 2:] = -3.0 * (A / ph)[..., None] * Gdw
        Hvd[..., 1, 2:] = (emx * ph ** -3)[..., None] * Gdw
        Hdd[..., 0, 1] = Hdd[..., 1, 0] = -ex
        if mod.kin is None:
            for a in range(m):
                Hdd[..., 2 + a, 2 + a] = A * g[a]
        else:
            Hdd[..., 2:, 2:] = A[..., None, None] * Gk
        wB = mesh.w_q[:, :, None] * B[None]
        wD = mesh.w_q[:, :, None] * D
        BB = np.einsum('eqi,qj->eqij', wB, B)
        BD = np.einsum('eqi,eqj->eqij', wB, D)
        DD = np.einsum('eqi,eqj->eqij', wD, D)
        H = np.einsum('eqab,eqij->eiajb', Hvv, BB, optimize=True) + np.einsum('eqab,eqij->eiajb', Hdd, DD, optimize=True)
        X = np.einsum('eqab,eqij->eiajb', Hvd, BD, optimize=True)
        H += X + np.transpose(X, (0, 3, 4, 1, 2))
        k = H.shape[1] * H.shape[2]
        He = H.reshape(mesh.nel, k, k)
        He = 0.5 * (He + np.transpose(He, (0, 2, 1)))
        He[-1, k - nv, k - nv + 1] -= eL
        He[-1, k - nv + 1, k - nv] -= eL
        self._terms = 0                                             # complement terms in the Hessian returned last
        if pinv is not None:
            # the complement is chosen on the plain second variation, before the penalty at node 0 enters
            comp = self._complement(st, He, null_tol=null_tol) if self.complement and self.pin > 0 else ()
            self._terms = len(comp)
            if pinv.ndim == 1:
                He[0, 2:2 + m, 2:2 + m] += self.pin * np.outer(pinv, pinv)
            else:
                He[0, 2:2 + m, 2:2 + m] += self.pin * (pinv.T @ pinv)
            if len(comp):
                for j, t in zip(comp.nodes, comp.rows):                 # Hessian only: see pin.py
                    e = min(int(j) // mesh.p, mesh.nel - 1)
                    a = (int(j) - e * mesh.p) * nv + 2
                    He[e, a:a + m, a:a + m] += _pin.STRENGTH * np.outer(t, t)
        self._A = A
        return S, G, He

    def scaling(self, st):
        """Symmetric diagonal scaling that makes all entries of K of order one.

        The reciprocal factors (chi/phi)^(-+1/2) on phi and chi matter in long throats: there the lapse chi/phi is
        exponentially small and without them the chi-w entries grow like its inverse square root, which destroys both
        the Newton step and the inertia count from about 20 nodes on."""
        xi = self.mesh.xi
        s = np.empty((self.mesh.n, self.nv))
        lap = np.sqrt(st.chi / st.phi)
        s[:, 0] = np.exp(-0.5 * xi) / lap
        s[:, 1] = np.exp(-0.5 * xi) * lap
        A = np.exp(-xi) * st.chi * st.phi ** -3
        if self.model.kin is None:
            s[:, 2:] = 1.0 / np.sqrt(A[:, None] * self.model.g)
        else:
            g_diag = np.maximum(np.diagonal(self.model.kin(st.w)[0], axis1=-2, axis2=-1), 1e-12)
            s[:, 2:] = 1.0 / np.sqrt(A[:, None] * g_diag)
        return s.ravel()

    def mass_elements(self, st):
        """Element matrices of  int A g_a v_a^2  (or  int A v^T G(w) v  when model.kin is given; zero on phi, chi)."""
        mesh, m = self.mesh, self.model.m
        f, _ = self._fields(st)
        A = np.exp(-mesh.xi_q) * f[..., 1] * f[..., 0] ** -3
        H = np.zeros((mesh.nel, mesh.p + 1, self.nv, mesh.p + 1, self.nv))
        if self.model.kin is None:
            Mz = np.einsum('eq,qi,qj->eij', mesh.w_q * A, mesh.B, mesh.B, optimize=True)
            for a in range(m):
                H[:, :, 2 + a, :, 2 + a] = Mz * self.model.g[a]
        else:
            Gq = self.model.kin(f[..., 2:])[0]
            H[:, :, 2:, :, 2:] = np.einsum('eq,eqab,qi,qj->eiajb', mesh.w_q * A, Gq, mesh.B, mesh.B, optimize=True)
        k = (mesh.p + 1) * self.nv
        return H.reshape(mesh.nel, k, k)

    def _scaled(self, He, s):
        return He * s[self.I] * s[self.Jc]

    def solve(self, He, rhs, s):
        """Solve H x = rhs for the matrix H assembled from the element blocks He, by a banded solve in the variables
        scaled by `s` (see `scaling`)."""
        ab = np.zeros((2 * self.bw + 1, self.N))
        np.add.at(ab, (self.bw + self.I - self.Jc, self.Jc), self._scaled(He, s))
        return s * solve_banded((self.bw, self.bw), ab, s * rhs, overwrite_ab=True, check_finite=False)

    # --- inertia -----------------------------------------------------------------------------------------------------
    def negative_count(self, He, s, partial=False):
        """Number of negative eigenvalues of the assembled symmetric matrix, by a block LDL^T sweep (inertia.sweep).
        With `partial`, also the raw counts after each element.  They include one negative direction of the metric
        part for every node passed, p (e + 1) after element e: `conjugate_points` removes that."""
        out = sweep(self._scaled(He, s), self.nv, self.mesh.p, partial=partial)
        self.worst_pivot = out[1]
        return (out[0], out[2]) if partial else out[0]

    def _counting_hessian(self, st, shift):
        """The element matrices whose negative directions are the eigenvalues below `shift`: He - (shift / 2) Mass, with
        the pin that is set.

        For shift 0 the complement terms of the pin are in it: they hold null vectors of the matrix that is counted and
        so add nothing to the count (pin.py).  For another shift they are left out.  The symmetry directions are not
        null vectors of the shifted matrix, so that argument is gone, and a term of strength one moves the eigenvalues
        by amounts of the size of their spacing: with it the count was too low by one for each term over long stretches
        between the eigenvalues.  Nor are the terms needed: at a solution a shift separates the null eigenvalues from the
        threshold by itself (for a state near a solution see `index`).  The penalty at node 0 stays, as in
        `spectrum`."""
        if not shift:
            return self.grad_hess(st)[2]
        return self._hessian_without_complement(st)[2] - 0.5 * shift * self.mass_elements(st)

    def conjugate_points(self, st, shift=0.0):
        """The conjugate points of the constrained mass Hessian at `st`, each as the right edge of the element that holds
        it: the points xi at which the number of eigenvalues below `shift`, with the fields held fixed at xi and beyond,
        rises by one.  Their number is the index with the outer end fixed, which is at most `index(st, shift)`.  From
        the partial counts of the sweep with the metric part taken off (`inertia.jumps` with offset p).

        With a continuous symmetry the counts are those of the pinned matrix (pin.py), as for `index`.  A symmetry
        direction that fixes the vacuum vanishes at the inner end; where it also dies out towards the outer end, the
        matrix with the fields held fixed out there is singular to rounding without the pin, and the direction would be
        counted or not by chance.

        So the number of points is right, but those that belong to a symmetry direction are not at the conjugate points
        of the solution: these are the zeros of the null function J w, and the points listed are zeros of a function
        that also feels the pin, displaced by an amount that depends on `System.pin` and pin.STRENGTH and not on the
        mesh.  (SU(2) with a complex field, one zero: J w vanishes at xi = -0.43; listed at 0.85 with the default pin,
        at 0.0 with a pin of 0.1.)  For the positions, look at the zeros of `symmetry_null_vectors`.

        Only the rises that persist are listed, so that the number of points is the count with the outer end fixed.  At
        a solution the counts do not fall, so this is a guard against rounding and for states that
        are not solutions.  For a `shift` other than 0 the complement terms are left out, as in `index`, and a
        RuntimeWarning says when the inner end of the mesh is too deep."""
        from .inertia import jumps
        self._warn_centre(st)
        if self.model.J is not None and self.ref is None:
            self._set_pin(st)
        _, part = self.negative_count(self._counting_hessian(st, shift), self.scaling(st), partial=True)
        metric = self.mesh.p * np.arange(1, len(part) + 1)
        persisting = np.minimum.accumulate((part - metric)[::-1])[::-1]         # what is not taken back further out
        return jumps(self.mesh.edges, persisting + metric, offset=self.mesh.p)

    def index(self, st, shift=0.0):
        """Number of eigenvalues of the constrained mass Hessian below `shift` (exact for the discrete problem).

        With a continuous symmetry the null vectors of the symmetry directions are pinned (pin.py): the penalty at
        node 0, set at the state if no pin is set, and the complement for the state itself.  Without the pin their
        zero eigenvalues would be counted with a random sign.  A pin set earlier is kept: after working on another
        solution call `set_pin(st)` first.

        The count is exact for the matrix; what it means depends on the state.  At a solution the symmetry directions
        that move it are null vectors and all are pinned, and the directions of a symmetry that fixes the solution are
        counted like any other, so the index is that of the solution in all its fields.  At a state that is not a
        solution a symmetry direction is pinned only if it is null within pin.NULL_TOL (`pin_report` shows the
        residuals); one that is not is counted with the sign of its eigenvalue.

        For a `shift` other than 0 the complement terms are left out (`_counting_hessian`), and the number is that of the
        eigenvalues of `spectrum(st)` below the shift, with the penalty at node 0 in both.  Above 0 there is one
        difference: a null vector that node 0 does not hold is an eigenvalue 0 of the matrix and is counted here, while
        `spectrum` leaves it out.  A shift has to be well above the rounding of the eigenvalues (1e-6 is), and the
        state has to be a solution: at a distance d from one the eigenvalues of the symmetry directions are not 0 but
        of the size of d, and with d = 1e-6 one or two of them can already lie below -1e-6.

        On a mesh whose inner end is too deep the count is too high, because of false negative directions next to node 0
        (`centre_slope`); a RuntimeWarning says so."""
        self._warn_centre(st)
        if self.model.J is not None and self.ref is None:
            self._set_pin(st)
        return self.negative_count(self._counting_hessian(st, shift), self.scaling(st)) - self.mesh.n

    def spectrum(self, st, k=6, sigma=-3.0, vectors=False, He=None, remove_symmetry=False):
        """The k eigenvalues of  delta^2 M v = lambda A g v  closest above sigma (choose sigma below the spectrum).

        With a continuous symmetry: the directions that the penalty at node 0 holds appear with the small positive
        eigenvalues that it gives them, as before, and the penalty moves the other eigenvalues a little (more on a
        mesh with a shallow inner end).  The null vectors among the symmetry directions that it does not hold (the
        complement of the pin, pin.py) are removed exactly: the eigenvalues and vectors are those on their
        weight-orthogonal complement, so no eigenvalue is moved by a term at an interior node and none of them is a
        null vector.  The number of negative eigenvalues then agrees with `index`.

        `remove_symmetry`: every null vector of the symmetry at the state (`symmetry_null_vectors`) is removed in that
        exact way and no pin enters, so the eigenvalues do not depend on the pin (constant generators only: ValueError
        for a callable `Model.J`).  At a solution that the symmetry fixes nothing is removed.

        With `He` given, the eigenvalues of that matrix are returned as they are (eigenvector following passes the
        matrix of its own step, complement terms included)."""
        null = None
        if He is None and remove_symmetry and self.model.J is not None:
            if _pin.generators(self.model) is None:
                raise ValueError("remove_symmetry needs constant generators (model.J as matrices)")
            He = self._plain_hessian(st)
            null = self._complement(st, He, node0=False).null
        elif He is None:
            if self.model.J is not None and self.ref is None:
                self._set_pin(st)
            _, _, He = self._hessian_without_complement(st)
            if self._pinned():
                null = self.pin_complement(st).null
        s = self.scaling(st)
        Me = self.mass_elements(st)
        I, J = self.I.ravel(), self.Jc.ravel()
        K = csc_matrix((2.0 * self._scaled(He, s).ravel(), (I, J)), shape=(self.N, self.N))
        M = csc_matrix((self._scaled(Me, s).ravel(), (I, J)), shape=(self.N, self.N))
        lu = splu((K - sigma * M).tocsc())
        from scipy.sparse.linalg import LinearOperator
        solve = lu.solve
        if null is not None and null.shape[2]:
            # (K - sigma M)^-1 restricted to the weight-orthogonal complement of the columns of `null`
            full = np.zeros((self.mesh.n, self.nv, null.shape[2]))
            full[:, 2:, :] = null
            U = M @ (full.reshape(self.N, -1) / s[:, None])
            X = lu.solve(U)
            C = np.linalg.inv(U.T @ X)

            def solve(x):
                y = lu.solve(x)
                return y - X @ (C @ (U.T @ y))
        op = LinearOperator((self.N, self.N), matvec=solve, dtype=float)
        rng = np.random.default_rng(0)
        v0 = solve(M @ rng.normal(size=self.N))
        lam, vec = eigsh(K, k=k, M=M, sigma=sigma, which='LA', OPinv=op, v0=v0)
        o = np.argsort(lam)
        lam, vec = lam[o], vec[:, o]
        if not vectors:
            return lam
        vec = (s[:, None] * vec).reshape(self.mesh.n, self.nv, k)
        return lam, vec

    # --- solvers -----------------------------------------------------------------------------------------------------
    def make_state(self, w, phi0=None):
        """A State for the fields w (reshaped to (n, m)) with phi and chi from `solve_metric` (Newton started at
        phi0); raises ValueError if min phi <= 0.5 or min chi <= 0."""
        w = np.asarray(w, float).reshape(self.mesh.n, self.model.m)
        phi, chi = solve_metric(self.mesh, self.model, w, phi0)
        if not (np.min(phi) > 0.5 and np.min(chi) > 0.0):           # trial fields too rough for this mesh
            raise ValueError("metric not resolved")
        return State(phi, chi, w.copy())

    def mass(self, st):
        """ADM mass as an integral of positive terms: M = int e^-xi W phi^-3."""
        f, d = self._fields(st)
        if self.model.kin is None:
            W = np.sum(self.model.g * d[..., 2:] ** 2, axis=-1) + self.model.pot(f[..., 2:])[0]
        else:
            W = _kin_density(self.model, f[..., 2:], d[..., 2:]) + self.model.pot(f[..., 2:])[0]
        return float(np.sum(self.mesh.w_q * np.exp(-self.mesh.xi_q) * W * f[..., 0] ** -3))

    def residual(self, st):
        """Largest component of the Yang-Mills residual in the scaled variables.

        The metric is solved to rounding; its own residual is not shown because rounding in e^xi phi' makes it grow like
        exp(xi/2) at large radius.  Even the exact vacuum has a non-zero residual, the floor of the mesh, about
        3.2e-14 exp(-xi_min/2) towards a deep inner end (measured on SU(2) with h = 0.5, p = 8 for -30 <= xi_min <= -12;
        the constant need not hold for other models, h or p): state thresholds as multiples of `residual_floor()` of the
        same mesh.  The floor grows without a jump where the inner end becomes too deep for the index: that shows in
        `centre_slope`, not here."""
        _, G = self.grad_hess(st, hess=False)
        return float(np.max(np.abs((G * self.scaling(st)).reshape(self.mesh.n, self.nv)[:, 2:])))

    def centre_slope(self, st):
        """max |d ln phi / d xi| at the nodes of the first unit of xi: 0 up to O(r^2) at a regular centre, where phi is
        constant.  It shows an inner end that is too deep.

        The equations hold e^-xi w'.  Near the centre w is constant, and its slope at the quadrature points is rounding,
        about 1e-14, so for an areal radius r = e^xi phi^2 of about 1e-14 at the first node this term is of order one.
        phi is then no longer constant there, and the Hessian gets false negative directions beside node 0: Newton
        converges, the mass is right to ten digits, and the index is too high.  Measured on the solution of SU(2) with
        one node (h = 0.25 and 0.5, p = 6 to 12, inner ends from -8 to -38): the slope is at most 0.015 in the 40 cases
        with the right index, which reach down to xi_min = -32 or -33 (-34 for p = 6), and 0.036 to 0.95 in the 20 with
        a wrong one.  A solution whose phi is large in the centre can go deeper: only r counts."""
        x = self.mesh.xi[self.mesh.xi <= self.mesh.xi[0] + 1.0]
        phi = self.mesh.interp(st.phi, x)
        return float(np.max(np.abs(self.mesh.interp(st.phi, x, derivative=True) / phi)))

    def _warn_centre(self, st):
        """Warn if phi is not constant at the centre although the areal radius is tiny there (`centre_slope`)."""
        first = self.mesh.xi <= self.mesh.xi[0] + 1.0
        r = float(np.exp(self.mesh.xi[0]) * np.min(st.phi[first]) ** 2)
        if r < 1e-6 and not self.centre_slope(st) < CENTRE_TOL:
            warnings.warn(f"{self.model.name}: phi is not constant at the centre (slope {self.centre_slope(st):.1e}, areal "
                          f"radius {r:.1e} at the first node, xi = {self.mesh.xi[0]:.1f}): the inner end of the mesh is too "
                          f"deep, and the index can be too high; start the mesh further out", RuntimeWarning, stacklevel=3)

    def residual_floor(self, w_vac=None):
        """`residual` of the exact vacuum on this mesh: the floor of the residual measure.

        `w_vac` (shape (m,)) defaults to `model.vac`.  The pin is set at the vacuum, as Newton would, and restored
        afterwards, so the call does not change the residual of any other state."""
        vac = np.asarray(self.model.vac if w_vac is None else w_vac, float)
        st = self.make_state(np.tile(vac, (self.mesh.n, 1)))
        ref = self.ref
        try:
            self._set_pin(st)
            return self.residual(st)
        finally:
            self.ref = ref

    def _set_pin(self, st):
        self.ref = st.w[0].copy() if self.model.J is not None else None

    def _pinned(self):
        """Whether the Hessian carries the complement of the pin: a pin is set, its stiffness is positive and the
        complement is not switched off."""
        return self.model.J is not None and self.ref is not None and self.complement and self.pin > 0

    def _hessian_without_complement(self, st):
        """`grad_hess(st)` with the penalty at node 0 as it is set and without the complement terms."""
        keep = self.complement
        self.complement = False
        try:
            return self.grad_hess(st)
        finally:
            self.complement = keep

    # --- public access to the pin and the assembly ---------------------------------------------------------------------
    def set_pin(self, st):
        """Pin the continuous symmetry at the state `st`: the reference of the penalty at node 0 becomes the value of
        w there.  Newton and eigenvector following do this themselves; `index`, `spectrum` and `conjugate_points` do it
        only if no pin is set.  The complement of the pin (pin.py) needs no setting: with a pin set, every Hessian
        carries the complement terms of the state it is assembled at."""
        self._set_pin(st)

    def pin_at(self, w0):
        """Pin the continuous symmetry at the field value `w0` (shape (m,)) at node 0 (the reference of the penalty
        there; the complement follows the state, as after `set_pin`)."""
        self.ref = np.asarray(w0, float).copy() if self.model.J is not None else None

    def clear_pin(self):
        """Remove the pin: no penalty at node 0 and no complement terms, until a pin is set again."""
        self.ref = None

    def _plain_hessian(self, st):
        """The element blocks of the second variation at `st` without any pin."""
        keep, self.ref = self.ref, None
        try:
            return self.grad_hess(st)[2]
        finally:
            self.ref = keep

    def _complement(self, st, He, node0=True, null_tol=None):
        """`pin.complement` for the state `st`, with the null test made on the element blocks `He` of the second
        variation without any pin.  Without `node0` the penalty at node 0 is left out of account: the result then
        holds every symmetry direction of the state that is a null vector."""
        s = self.scaling(st)
        scale = s.reshape(self.mesh.n, self.nv)[:, 2:]
        Hs = None

        def action(Y):                                              # K = 2 H, scaled, applied to field directions
            nonlocal Hs
            Hs = self._scaled(He, s) if Hs is None else Hs
            full = np.zeros((self.mesh.n, self.nv, Y.shape[2]))
            full[:, 2:, :] = Y
            V = full.reshape(self.N, -1)
            R = np.zeros_like(V)
            np.add.at(R, self.ldof, 2.0 * np.einsum('eij,ejd->eid', Hs, V[self.ldof]))
            return R
        ref = (self.ref if self.ref is not None else st.w[0]) if node0 else None
        return _pin.complement(self.model, st.w, scale, ref, self.pin if node0 else 0.0, action=action,
                               weight=self._lumped, null_tol=null_tol)

    def pin_complement(self, st):
        """The complement of the pin for the state `st` (a `pin.Complement`): the terms that the Hessian gets beside
        the penalty at node 0, with their nodes, and the symmetry directions that they hold.  It is computed for the
        reference of the penalty that is set (the value of `st` at node 0 if none is), and is empty for a model
        without constant generators, where node 0 holds everything, and where no symmetry direction that node 0
        leaves is a null vector of the Hessian (`pin.NULL_TOL`)."""
        return self._complement(st, self._plain_hessian(st))

    def symmetry_null_vectors(self, st):
        """The symmetry directions of the state `st` that are null vectors of the Hessian without any pin, to within
        `pin.NULL_TOL`: an array (n, m, d) in the fields' units, the columns orthonormal in the scaled variables up to
        a triangular change of basis.  At a solution these are all the directions in which the symmetry moves it;
        d = 0 for an invariant solution.  None for a model without constant generators."""
        if _pin.generators(self.model) is None:
            return None
        return self._complement(st, self._plain_hessian(st), node0=False).null

    def pin_report(self, st):
        """What the pin does at the state `st`, as a dict: 'generators' (their number), 'moving' (the dimension of the
        space of symmetry directions of the state), 'held' (the strengths with which the penalty at node 0 holds
        directions: first-order eigenvalues in the scaled variables), 'left' (the strengths below `pin.HOLD_MIN`, one
        for each direction that node 0 leaves), 'residuals' (of the directions that node 0 leaves, as null vectors of
        the Hessian, ascending, in the units of the eigenvalues of `spectrum`: those below `pin.NULL_TOL` get a
        complement term), 'nodes' and 'xi' (where the complement terms sit) and 'pivots' (the share sigma of each
        pinned direction at its node).

        At a solution every residual is at rounding level (1e-13 to 1e-12 measured).  Residuals of order one at a
        state close to a solution say that the solution is fixed by those symmetry directions."""
        report = dict(self.pin_complement(st).report)
        report['xi'] = [float(self.mesh.xi[j]) for j in report['nodes']]
        return report

    def fields(self, st):
        """(values, xi-derivatives) of (phi, chi, w) at the quadrature points, shape (nel, nq, m + 2) each."""
        return self._fields(st)

    def scaled(self, He, s):
        """Element matrices scaled by the diagonal scaling s (see `scaling`)."""
        return self._scaled(He, s)

    def newton(self, st, maxit=40, tol=1e-11, max_dw=0.25, verbose=False, odd=None):
        """Newton for the w-equations with the metric re-solved at every step.  Returns (state, converged).

        The step is capped at `max_dw` and the iteration gives up beyond |w| = 4, both times `w_factor`, which is 1 for
        fields of unit size and half the largest vacuum value beyond 2.

        A RuntimeWarning says when the state it converged to has a mesh with too deep an inner end (`centre_slope`).

        Near a bifurcation the step stalls at (rounding error) / (smallest eigenvalue), often 1e-8 to 1e-7, although the
        residual is at rounding level.  Eight such steps in a row with a small residual therefore also count as converged.

        `odd` is a projector, as in `locate_null`.  If it is given, the symmetry-breaking part of every step is removed.  For
        a solution in the symmetric subspace that is exact, and it removes the null vector of a pitchfork from the problem."""
        self._set_pin(st)
        st = self.make_state(st.w, st.phi)
        small = stalled = 0
        for it in range(maxit):
            S, G, He = self.grad_hess(st)
            s = self.scaling(st)
            try:
                dx = self.solve(He, -G, s).reshape(self.mesh.n, self.nv)
            except Exception:
                return st, False
            dw = dx[:, 2:]
            if odd is not None:
                dw = dw - dw @ odd.T
            big = float(np.max(np.abs(dw)))
            if not np.isfinite(big):
                return st, False
            t = min(1.0, max_dw * self.w_factor / max(big, 1e-300))
            if verbose:
                print(f"   it {it:2d}  M={2*S:.10f}  |dw|={big:.2e}  step {t:.2e}")
            w = st.w + t * dw
            if np.max(np.abs(w)) > 4.0 * self.w_factor:
                return st, False
            st = self.make_state(w, np.maximum(st.phi + t * dx[:, 0], 0.5))
            small = small + 1 if big < 1e-8 else 0
            stalled = stalled + 1 if big < 1e-6 else 0
            if big < tol or small >= 3 or (stalled >= 8 and self.residual(st) < 1e-10):
                self._warn_centre(st)
                return st, True
        return st, False

    def ef_search(self, st, k, maxit=200, max_dw=0.2, lam_floor=0.05, tol=1e-10, verbose=False, sigma=-4.0,
                  search_tol=None):
        """Eigenvector following towards a critical point of index k.  Returns (state, converged, iterations);
        `converged` says that Newton accepted the state and that its index is k.

        With a continuous symmetry, a symmetry direction that the penalty at node 0 does not hold is pinned on the way
        while its residual as a null vector is below `search_tol` (None: pin.SEARCH_TOL, which is much looser than the
        pin.NULL_TOL of `index` and Newton; see pin.py).  That keeps a nearly null direction out of the eigenvectors
        that are followed and leaves the directions near an invariant solution free.  It is a heuristic of the search
        only: the final Newton iteration and the index of the result use the exact tolerance."""
        self._set_pin(st)
        st = self.make_state(st.w, st.phi)
        tr = max_dw = max_dw * self.w_factor
        search_tol = _pin.SEARCH_TOL if search_tol is None else search_tol
        for it in range(maxit):
            S, G, He = self.grad_hess(st, null_tol=search_tol)
            s = self.scaling(st)
            idx = self.negative_count(He, s) - self.mesh.n
            dx = self.solve(He, -G, s)
            hi = max(idx, k)
            if hi > 0 and not (idx == k and np.max(np.abs(dx.reshape(self.mesh.n, self.nv)[:, 2:])) <= max_dw):
                ne = min(hi + 2, 60)
                try:
                    lam, vec = self.spectrum(st, k=ne, sigma=sigma, vectors=True, He=He)
                except Exception:
                    return st, False, it
                # components of the gradient of M along the A-orthonormal eigenvectors.  vec carries the metric response,
                # so G (with the constraint satisfied) pairs with the w-part only.
                Gm = 2.0 * G.reshape(self.mesh.n, self.nv)
                dw_fix = np.zeros((self.mesh.n, self.nv))
                for i in range(ne):
                    gi = float(np.sum(Gm * vec[:, :, i]))
                    if lam[i] == 0.0:                               # an exact null eigenvalue: no Newton part to replace
                        continue
                    newton_i = -gi / lam[i]
                    want = (gi if i < k else -gi) / max(abs(lam[i]), lam_floor)
                    dw_fix += (want - newton_i) * vec[:, :, i]
                dx = dx + dw_fix.ravel()
            dx = dx.reshape(self.mesh.n, self.nv)
            dw = dx[:, 2:]
            big = float(np.max(np.abs(dw)))
            if not np.isfinite(big):
                return st, False, it
            t = min(1.0, tr / max(big, 1e-300))
            if verbose:
                print(f"   it {it:3d}  idx {idx}  M={2*S:.8f}  |dw|={big:.2e}")
            w = np.clip(st.w + t * dw, -3.0 * self.w_factor, 3.0 * self.w_factor)
            st = self.make_state(w, np.maximum(st.phi + t * dx[:, 0], 0.5))
            if big < 1e-4 and idx == k:
                st, ok = self.newton(st, tol=tol)
                return st, ok and self.index(st) == k, it
        return st, False, maxit
