"""Solutions under linear constraints with Lagrange multipliers: scans and arclength continuation in an amplitude, a
true gauge slice, and the index and spectrum on the tangent space of the constraints.

Problem.  Given linear functionals b_1, ..., b_r of the fields and a reference state x_ref, solve

        grad S(x) + sum_j c_j b_j = 0,          b_j . (w - w_ref) = a_j        (j = 1, ..., r).

The c_j are the multipliers.  The solutions for a range of amplitudes a form a path in the space of fields; it is not a
path of solutions, it is a way across the landscape from one solution to others.  Along it  dM / da_j = -2 c_j
(M = 2 S), so a point where the multipliers vanish is a solution of the equations themselves.  No parameter of the model
is changed, which is what makes this a tool for any model: `continuation` follows solutions in a model parameter, this
module finds the solutions that are connected to a given one inside one model.

Uses:

  * The amplitude scan.  b is the weight functional of a soft eigenvector v of a parent solution (b . y = <y, v> in the
    weight A G, `weight_functional`), and the scan leaves the parent along that mode.  For small a the slope
    (dM / da) / a tends to the eigenvalue.  A zero of the multiplier at a != 0 is a daughter solution.
  * A true gauge slice.  For a model with a continuous symmetry the functionals s_k = (weight) J_k w_ref with targets
    zero (`gauge_functionals`) fix the gauge by multipliers.  The pin of `System` is a penalty at one node; the slice
    is a global condition and is exact.  S is gauge invariant, so where the multiplier of the amplitude vanishes those
    of the slice vanish too.
  * Arclength.  `follow` continues the path in (w, a_free), so folds in the amplitude are passed.
  * `index` and `spectrum`: the Hessian of the mass on the tangent space of the constraints.  The index is exact for
    the discrete problem: the inertia sweep of `System` and an r-by-r matrix (see `Constrained.index`).

The pin.  `Constrained` does not touch the pin of the system: set it once at the reference (`sy.set_pin(ref)`) for a
scan with the pin held fixed, or clear it (`sy.clear_pin()`) and pass the gauge functionals for a true slice.
`System.newton` sets the pin at its own start, so pin again after calling it.  A scan with the pin held fixed is for
models whose symmetry directions the penalty at node 0 holds.  Where it does not hold them all (pin.py:
`sy.pin_report(ref)['left']` is not empty), the Hessian of a pinned system carries complement terms that are not part
of the constrained equations, so that Newton here loses its quadratic convergence, and `index` at shift 0 belongs to
another matrix (`index` below another shift and `spectrum` leave the terms out): use the true slice with the pin cleared.

    weight_functional   b = (weight matrix) v for a nodal direction v
    gauge_functionals   the slice functionals of a model's symmetry at a state
    Constrained         .amplitudes, .force, .residual, .solve, .scan, .follow, .crossing, .index, .spectrum
"""
from __future__ import annotations

import numpy as np

from . import pin as _pin


def weight_functional(sy, st, v):
    """The functional y -> int A y^T G v of a nodal direction v (shape (n, m)), as a nodal array b (shape (n, m)) with
    b . y = sum over nodes and fields: the weight matrix of `System.mass_elements` at the state `st`, applied to v.
    If v is an eigenvector normalised in the weight, b . v = 1."""
    mesh, nv = sy.mesh, sy.nv
    full = np.zeros((mesh.n, nv))
    full[:, 2:] = np.asarray(v, float).reshape(mesh.n, sy.model.m)
    out = np.zeros(sy.N)
    np.add.at(out, sy.ldof, np.einsum('eij,ej->ei', sy.mass_elements(st), full.ravel()[sy.ldof]))
    return out.reshape(mesh.n, nv)[:, 2:]


def gauge_functionals(sy, st, tol=1e-12):
    """The slice functionals of the model's continuous symmetry at the state `st`: for each generator J_k whose
    direction J_k w does not vanish, s_k = (weight matrix) J_k w, scaled to unit Euclidean norm.  Shape (r, n, m).  With
    targets zero they select, near `st`, one point on each gauge orbit.  The generators must be constant matrices.

    Where those directions are linearly dependent (the state is invariant under a combination of generators, none of
    which fixes it alone), the functionals of the generators would give a singular system; then one functional is
    returned for each direction of `pin.directions`, which are independent."""
    J = sy.model.J
    if J is None:
        return np.zeros((0, sy.mesh.n, sy.model.m))
    if callable(J):
        raise ValueError("gauge_functionals needs constant generators (model.J as matrices)")
    out = []
    for Jk in np.asarray(J, float).reshape(-1, sy.model.m, sy.model.m):
        d = st.w @ Jk.T
        if np.max(np.abs(d)) > tol:
            b = weight_functional(sy, st, d)
            out.append(b / np.linalg.norm(b))
    scale = sy.scaling(st).reshape(sy.mesh.n, sy.nv)[:, 2:]
    Y = _pin.directions(sy.model, st.w, scale)
    if Y.shape[2] < len(out):
        out = []
        for r in range(Y.shape[2]):
            b = weight_functional(sy, st, scale * Y[:, :, r])
            out.append(b / np.linalg.norm(b))
    return np.array(out).reshape(len(out), sy.mesh.n, sy.model.m)


class Constrained:
    """The system `sy` with the linear constraints b_j . (w - w_ref) = a_j, by Lagrange multipliers.

    sy            a `System` (its pin is used as it is set: see the module docstring)
    ref           the reference state; amplitudes are measured from its fields
    functionals   shape (r, n, m), or (n, m) for one"""

    def __init__(self, sy, ref, functionals):
        self.sy, self.ref = sy, ref
        n, m, nv = sy.mesh.n, sy.model.m, sy.nv
        self.b = np.asarray(functionals, float).reshape(-1, n, m)
        self.r = len(self.b)
        full = np.zeros((self.r, n, nv))
        full[:, :, 2:] = self.b
        self.cols = full.reshape(self.r, sy.N)

    # --- quantities ----------------------------------------------------------------------------------------------------
    def amplitudes(self, st):
        """a_j = b_j . (w - w_ref), shape (r,)."""
        return np.einsum('jna,na->j', self.b, st.w - self.ref.w)

    def force(self, st, c):
        """grad S + sum_j c_j b_j, in the layout of the system (N entries)."""
        _, G = self.sy.grad_hess(st, hess=False)
        return G + np.asarray(c, float) @ self.cols

    def residual(self, st, c):
        """Largest field component of the constrained force in the scaled variables (as `System.residual`)."""
        sy = self.sy
        return float(np.max(np.abs((self.force(st, c) * sy.scaling(st)).reshape(sy.mesh.n, sy.nv)[:, 2:])))

    # --- solves ----------------------------------------------------------------------------------------------------------
    def _bordered(self, st, F, cols, rows, corner, rhs_c):
        """[[K, C], [R^T, corner]] [dx; dc] = [-F; rhs_c] in the scaling of the system, by a sparse LU."""
        from scipy.sparse import bmat, csc_matrix
        from scipy.sparse.linalg import splu
        sy = self.sy
        _, _, He = sy.grad_hess(st)
        s = sy.scaling(st)
        K = csc_matrix((sy.scaled(He, s).ravel(), (sy.I.ravel(), sy.Jc.ravel())), shape=(sy.N, sy.N))
        C = csc_matrix(np.column_stack([s * c_ for c_ in cols]))
        R = csc_matrix(np.column_stack([s * r_ for r_ in rows]).T)
        A = bmat([[K, C], [R, csc_matrix(np.asarray(corner, float))]], format="csc")
        y = splu(A).solve(np.concatenate([-s * F, rhs_c]))
        return s * y[:sy.N], y[sy.N:]

    def _step(self, st, dx, max_dw):
        """The damped update of the state; returns (state or None, damping, size of the field step)."""
        sy = self.sy
        dx = dx.reshape(sy.mesh.n, sy.nv)
        big = float(np.max(np.abs(dx[:, 2:])))
        if not np.isfinite(big):
            return None, 0.0, big
        t = min(1.0, max_dw * sy.w_factor / max(big, 1e-300))
        try:
            return sy.make_state(st.w + t * dx[:, 2:], np.maximum(st.phi + t * dx[:, 0], 0.5)), t, big
        except ValueError:
            return None, t, big

    def solve(self, st, c, a, maxit=80, tol=1e-11, max_dw=0.05):
        """Newton for the constrained equations at the amplitudes a (shape (r,)), from the state `st` and the multipliers
        c.  Returns (state, multipliers, converged, iterations)."""
        c, a = np.array(c, float).reshape(self.r), np.asarray(a, float).reshape(self.r)
        rows = list(self.cols)
        big = np.inf
        for it in range(maxit):
            dx, dc = self._bordered(st, self.force(st, c), rows, rows, np.zeros((self.r, self.r)),
                                    -(self.amplitudes(st) - a))
            new, t, big = self._step(st, dx, max_dw)
            if new is None:
                return st, c, False, it
            st, c = new, c + t * dc
            if big < tol:
                return st, c, True, it
        return st, c, big < 1e-8, maxit

    def scan(self, amps, direction, free=0, start=None):
        """The constrained states at the amplitudes `amps` of the functional `free`, one after the other, the other
        amplitudes held at their values at the start.  `direction` (shape (n, m)) is the predictor: the fields move by
        (a - a_previous) direction before each solve, so it should have b_free . direction = 1 (the eigenvector of
        `weight_functional`).  `start` is a point (state, multipliers, amplitudes); the default is the reference with
        zero multipliers.  Returns the list of points (state, multipliers, amplitudes) reached; it ends early at the
        first solve that does not converge.  A singular matrix, which can be met at a fold, raises RuntimeError."""
        st, c, a = (self.ref, np.zeros(self.r), self.amplitudes(self.ref)) if start is None else start
        a, out = np.array(a, float), []
        direction = np.asarray(direction, float).reshape(self.sy.mesh.n, self.sy.model.m)
        for x in amps:
            target = a.copy()
            target[free] = x
            try:
                guess = self.sy.make_state(st.w + (x - a[free]) * direction, st.phi)
            except ValueError:
                break
            st2, c2, ok, _ = self.solve(guess, c, target)
            if not ok:
                break
            st, c, a = st2, c2, target
            out.append((st, c.copy(), a.copy()))
        return out

    def arc_step(self, st, c, a, free, tau_w, tau_a, w_pred, a_pred, maxit=40, tol=1e-11, max_dw=0.05):
        """Newton for the constrained equations with the amplitude `free` unknown and the arclength condition
        tau . ((w, a_free) - (w_pred, a_pred)) = 0.  Returns (state, multipliers, amplitudes, converged, iterations)."""
        sy, r = self.sy, self.r
        c, a = np.array(c, float).reshape(r), np.array(a, float).reshape(r)
        tx = np.zeros((sy.mesh.n, sy.nv))
        tx[:, 2:] = tau_w
        tx = tx.ravel()
        corner = np.zeros((r + 1, r + 1))
        corner[free, r], corner[r, r] = -1.0, tau_a
        cols, rows = list(self.cols) + [np.zeros(sy.N)], list(self.cols) + [tx]
        big = np.inf
        for it in range(maxit):
            h = float(np.sum(tau_w * (st.w - w_pred)) + tau_a * (a[free] - a_pred))
            dx, dc = self._bordered(st, self.force(st, c), cols, rows, corner,
                                    -np.concatenate([self.amplitudes(st) - a, [h]]))
            new, t, big = self._step(st, dx, max_dw)
            big = max(big, abs(float(dc[r])))
            if new is None or not np.isfinite(big):
                return st, c, a, False, it
            st, c = new, c + t * dc[:r]
            a[free] += t * dc[r]
            if big < tol:
                return st, c, a, True, it
        return st, c, a, big < 1e-8, maxit

    def follow(self, p0, p1, free=0, nmax=300, stop=None, ds_min=1e-7, ds_max=None):
        """Pseudo-arclength continuation of the constrained path from two points p = (state, multipliers, amplitudes),
        in the fields and the amplitude `free`; the other amplitudes stay.  The step grows by 1.3 after an easy step
        (capped at `ds_max` if given; None: no upper limit) and is halved after a failure; nothing tests whether a long
        step has jumped to another piece of the path (cap with `ds_max` or compare a path of small steps where that
        matters).  `stop(state, multipliers, amplitudes)` is called at every new point; a true value ends the run (for a
        zero of the multiplier, stop at its sign change and call `crossing`).

        Returns (points, reason): the new points in order, and 'stopped', 'steps' (nmax reached) or 'step size' (the
        step fell below ds_min)."""
        if ds_max is not None and not ds_max > 0:
            raise ValueError("follow: ds_max must be positive")
        (s0, c0, a0), (s1, c1, a1) = p0, p1
        c0, c1, a0, a1 = (np.asarray(x, float) for x in (c0, c1, a0, a1))
        ds = float(np.sqrt(np.sum((s1.w - s0.w) ** 2) + (a1[free] - a0[free]) ** 2))
        if ds_max is not None:
            ds = min(ds, float(ds_max))
        pts = []
        for _ in range(nmax):
            tw, ta = s1.w - s0.w, a1[free] - a0[free]
            nrm = float(np.sqrt(np.sum(tw ** 2) + ta ** 2))
            tw, ta = tw / nrm, ta / nrm
            while True:
                w_pred, a_pred = s1.w + ds * tw, a1.copy()
                a_pred[free] += ds * ta
                try:
                    start = self.sy.make_state(w_pred, s1.phi)
                    st, c, a, ok, it = self.arc_step(start, c1 + (c1 - c0) * ds / nrm, a_pred, free, tw, ta, w_pred,
                                                     a_pred[free])
                except (ValueError, RuntimeError):
                    ok, it = False, -1
                if ok:
                    break
                ds *= 0.5
                if ds < ds_min:
                    return pts, 'step size'
            pts.append((st, c, a))
            if stop is not None and stop(st, c, a):
                return pts, 'stopped'
            s0, c0, a0, s1, c1, a1 = s1, c1, a1, st, c, a
            if it <= 4:
                ds *= 1.3
                if ds_max is not None:
                    ds = min(ds, float(ds_max))
        return pts, 'steps'

    def crossing(self, pa, pb, free=0, xtol=1e-12):
        """The point between two points of the path where the multiplier `free` vanishes (they must have opposite
        signs there), by Brent's method along the chord between them, in the space of the fields and the amplitude
        `free`: each trial is the point of the path in the hyperplane through the chord point and normal to the chord
        (`arc_step`).  The amplitude is an unknown there, so a fold of the amplitude between the two points does no
        harm.  (At a given amplitude the constrained equations have two solutions or none near a fold, and the
        multiplier jumps along the chord.)  Returns (state, multipliers, amplitudes).  The state solves the equations
        when the other multipliers vanish there too (a gauge slice); polish it with `System.newton`.

        If the multiplier is zero to rounding at one of the two points, that point is returned as it is (`pa` first):
        the sign of its multiplier says nothing then.

        RuntimeError if a solve fails, or if the multiplier found is not zero to rounding: then the two points do not
        lie on one piece of the path near their chord, and the change of sign is a jump.  Take them closer together."""
        from scipy.optimize import brentq
        (sa, ca, aa), (sb, cb, ab) = pa, pb
        ca, cb, aa, ab = (np.asarray(x, float).reshape(self.r) for x in (ca, cb, aa, ab))
        dw, da = sb.w - sa.w, float(ab[free] - aa[free])
        length = float(np.sqrt(np.sum(dw ** 2) + da ** 2))
        cache = {}

        def force_size(st, c):
            # the force that is left, c b in the scaled variables (the measure of `System.residual`)
            return abs(c[free]) * float(np.max(np.abs(self.cols[free] * self.sy.scaling(st))))
        # return an input end point only if its multiplier is already at rounding level (independent of xtol)
        for end in ((sa, ca, aa), (sb, cb, ab)):
            if force_size(end[0], end[1]) <= 1e-9:
                return end

        def point(t):
            if t not in cache:
                w, a = sa.w + t * dw, (1 - t) * aa + t * ab
                st, c, a, ok, _ = self.arc_step(self.sy.make_state(w, sa.phi), (1 - t) * ca + t * cb, a, free,
                                                dw / length, da / length, w, float(a[free]))
                if not ok:
                    raise RuntimeError("crossing: the constrained solve failed between the two points")
                cache[t] = (st, c, a)
            return cache[t]
        t = brentq(lambda t: point(t)[1][free], 0.0, 1.0, xtol=xtol)
        st, c, a = point(t)
        size = float(np.max(np.abs(self.cols[free] * self.sy.scaling(st))))
        if abs(c[free]) * size > 1e-9 + 100.0 * xtol * max(abs(ca[free]), abs(cb[free])) * size:
            raise RuntimeError(f"crossing: the multiplier jumps between the two points (it is {c[free]:.1e} where its sign "
                               f"changes): they are not joined by one piece of the path; take them closer together")
        return st, c, a

    # --- the Hessian on the tangent space of the constraints -----------------------------------------------------------
    def index(self, st, shift=0.0):
        """Number of eigenvalues below `shift` of the mass Hessian restricted to the tangent space of the constraints
        (b_j . v = 0), in the normalisation of `System.index`.  Exact for the discrete problem.

        With K the Hessian (shifted) and B the functionals, the restriction of K to the kernel of B^T has
        n_neg(K) - n_neg(B^T K^-1 B) negative eigenvalues (inertia of the bordered matrix, taken once by K and once by
        the kernel).  n_neg(K) is the sweep of `System`; B^T K^-1 B is r by r and costs r banded solves.  It needs K
        and B^T K^-1 B non-singular: with gauge directions and no pin K is singular, and then count below a small
        negative shift.  As in `System.index`, a count below a shift other than 0 leaves the complement terms of a pin
        out, and a RuntimeWarning says when the inner end of the mesh is too deep."""
        sy = self.sy
        sy._warn_centre(st)
        He = sy._counting_hessian(st, shift)
        s = sy.scaling(st)
        neg = sy.negative_count(He, s) - sy.mesh.n
        if self.r == 0:
            return int(neg)
        Y = np.array([sy.solve(He, col, s) for col in self.cols])
        C = self.cols @ Y.T
        return int(neg - np.sum(np.linalg.eigvalsh(0.5 * (C + C.T)) < 0))

    def spectrum(self, st, k=4, sigma=-2e-3):
        """The k eigenvalues closest above `sigma` of the mass Hessian on the tangent space of the constraints:
        K v + B c = lambda M v, B^T v = 0, with K and M as in `System.spectrum` (sparse shift-invert Lanczos).  The
        complement terms of a pin are left out, so these are the eigenvalues that `index` counts below a shift other
        than 0.  A symmetry direction that neither the penalty at node 0 nor the constraints hold appears as an
        eigenvalue 0."""
        from scipy.sparse import bmat, csc_matrix
        from scipy.sparse.linalg import LinearOperator, eigsh, splu
        sy = self.sy
        He = sy._hessian_without_complement(st)[2]
        s = sy.scaling(st)
        I, J = sy.I.ravel(), sy.Jc.ravel()
        K = csc_matrix((2.0 * sy.scaled(He, s).ravel(), (I, J)), shape=(sy.N, sy.N))
        Me = csc_matrix((sy.scaled(sy.mass_elements(st), s).ravel(), (I, J)), shape=(sy.N, sy.N))
        if self.r == 0:
            A, Mb = K, Me
        else:
            B = csc_matrix(np.column_stack([s * b_ for b_ in self.cols]))
            Z = csc_matrix((self.r, self.r))
            A = bmat([[K, B], [B.T, Z]], format="csc")
            Mb = bmat([[Me, None], [None, Z]], format="csc")
        lu = splu((A - sigma * Mb).tocsc())
        op = LinearOperator(A.shape, matvec=lu.solve, dtype=float)
        v0 = lu.solve(Mb @ np.random.default_rng(0).normal(size=A.shape[0]))
        lam = eigsh(A, k=k, M=Mb, sigma=sigma, which="LA", OPinv=op, v0=v0, return_eigenvectors=False)
        return np.sort(lam)
