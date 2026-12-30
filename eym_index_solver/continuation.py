"""Continuation of critical points in a model parameter, and what happens along a branch.

    Branch(model_of, mesh, w, lam)   pseudo-arclength continuation of the family model_of(lam) on a fixed mesh, with the
                                     exact index recorded at every point
    resolve_jumps, index_changes     where the index changes along a branch
    locate_null, switch_branch       bisection for the null eigenvalue at a pitchfork, and the step onto the new branch
    follow                           a branch from lam0 towards lam1, with its fate: reached, returned, or stopped
"""
from __future__ import annotations

import numpy as np

from .system import State, System


class _Outside(ValueError):
    """model_of refused a parameter value (it raised ValueError): the family is not defined there."""

    def __init__(self, lam, error):
        super().__init__(str(error))
        self.lam, self.error = lam, error


class Branch:
    """Pseudo-arclength continuation of critical points of a one-parameter family  model_of(lam)  on a fixed mesh.

    Points are (w, lam); the metric is always slaved to w.  Inner product: the lumped int A0 v.v' dxi (every field with
    the same weight, no factor g) + weight * lam lam', with the weight function A0 = e^-xi chi / phi^3 frozen from the
    first point.  Folds are passed without special treatment.  Along the way the exact index is recorded; a change of
    index without a turn of lam is a pitchfork (or a transcritical point).

    A family defined on an interval only says so by raising ValueError outside it.  The derivative in lam is then taken
    from one side at an end of the interval, and `run` goes to its target when the family ends before the predicted
    point (see `run`).
    """

    def __init__(self, model_of, mesh, w, lam, weight=1.0, odd=None):
        self.model_of, self.mesh, self.weight = model_of, mesh, weight
        self.pts = []
        sy = System(model_of(lam), mesh)
        st, ok = sy.newton(sy.make_state(w), odd=odd)
        if not ok:
            raise ValueError("no critical point to start from")
        f, _ = sy.fields(st)
        A = np.exp(-mesh.xi_q) * f[..., 1] * f[..., 0] ** -3
        Mz = np.einsum('eq,qi,qj->eij', mesh.w_q * A, mesh.B, mesh.B, optimize=True)
        self.lump = np.zeros(mesh.n)                                # lumped weight is enough for an inner product
        np.add.at(self.lump, mesh.conn, np.sum(Mz, axis=2))
        self.lump = np.maximum(self.lump, 0.0)
        self._push(sy, st, lam)

    def _push(self, sy, st, lam):
        self.pts.append(dict(lam=lam, w=st.w.copy(), phi=st.phi.copy(), chi=st.chi.copy(), M=sy.mass(st), index=sy.index(st)))

    def dot(self, a, la, b, lb):
        """Arclength inner product of (a, la) and (b, lb): sum over nodes of lump_i a_i . b_i, the lumped mass with
        weight A0 = e^-xi chi / phi^3 of the first point, plus `weight` la lb."""
        return float(np.sum(self.lump[:, None] * a * b) + self.weight * la * lb)

    def _model(self, lam):
        try:
            return self.model_of(lam)
        except ValueError as error:
            raise _Outside(lam, error) from error

    def _dG(self, sy, st, lam):
        """d(grad S)/d(lam) at fixed fields: a central difference, or the three-point difference from one side where
        the family is not defined on the other (same order of accuracy)."""
        h = 1e-4

        def grad(x):
            return System(self._model(x), self.mesh).grad_hess(st, hess=False)[1]
        side = {}
        for sgn in (1.0, -1.0):
            try:
                side[sgn] = grad(lam + sgn * h)
            except _Outside as outside:
                side[sgn] = outside
        if not isinstance(side[1.0], _Outside) and not isinstance(side[-1.0], _Outside):
            return (side[1.0] - side[-1.0]) / (2 * h)
        for sgn in (1.0, -1.0):
            if not isinstance(side[sgn], _Outside):
                return sgn * (-3.0 * grad(lam) + 4.0 * side[sgn] - grad(lam + 2.0 * sgn * h)) / (2 * h)
        raise side[1.0].error

    def correct(self, w, lam, tw, tl, w0, l0, ds, maxit=12, tol=1e-9):
        """Solve grad S = 0 together with <(tw, tl), (w - w0, lam - l0)> = ds.

        The elimination uses the Hessian, which is nearly singular next to a bifurcation, so the step can stall above `tol`
        there, as in `System.newton`.  Four steps below 1e-6 with a small residual also count as converged."""
        phi = None
        stalled = 0
        for it in range(maxit):
            sy = System(self._model(lam), self.mesh)
            sy.pin_at(w0[0])
            st = sy.make_state(w, phi)
            _, G, He = sy.grad_hess(st)
            s = sy.scaling(st)
            a = sy.solve(He, -G, s).reshape(self.mesh.n, -1)[:, 2:]
            b = sy.solve(He, -self._dG(sy, st, lam), s).reshape(self.mesh.n, -1)[:, 2:]
            gap = ds - self.dot(tw, tl, w - w0, lam - l0)
            den = self.dot(tw, tl, b, 1.0)
            dl = (gap - self.dot(tw, tl, a, 0.0)) / den
            dw = a + dl * b
            big = max(float(np.max(np.abs(dw))), abs(dl))
            if not np.isfinite(big) or big > 1.5:
                return None
            w, lam, phi = w + dw, lam + dl, st.phi
            stalled = stalled + 1 if big < 1e-6 else 0
            if big < tol or stalled >= 4:
                sy = System(self._model(lam), self.mesh)
                sy.pin_at(w0[0])
                st = sy.make_state(w, phi)
                if big < tol or sy.residual(st) < 1e-9:
                    return sy, st, lam
        return None

    def run(self, target, ds=0.05, tangent=None, nmax=400, ds_max=0.15, ds_min=1e-4, stop=None, verbose=False, back=None):
        """Follow the branch from the last point until lam passes `target`; returns True if it was reached.

        False means: `stop` said so, the step fell below ds_min, the point budget ran out, or the branch crossed the
        target and Newton at the target failed.

        Where the family is not defined (model_of raises ValueError) at the predicted point or during the correction, and
        the predicted lam lies beyond `target`, Newton is tried at the target itself from the predictor cut there; the
        same at `back`, a second parameter value (for `follow`, the starting value, to which a branch returns after a
        fold).  `self.clamped` then says 'target' or 'back' (else None).  If neither applies the step is shortened; if no
        step succeeds, the family's own error is raised, so that the end of a family is not read as the end of a
        branch."""
        self.clamped = None
        p = self.pts[-1]
        if tangent is None:
            sy = System(self._model(p['lam']), self.mesh)
            sy.set_pin(State(p['phi'], p['chi'], p['w']))
            st = State(p['phi'], p['chi'], p['w'])
            _, _, He = sy.grad_hess(st)
            b = sy.solve(He, -self._dG(sy, st, p['lam']), sy.scaling(st)).reshape(self.mesh.n, -1)[:, 2:]
            tw, tl = b, 1.0
            if (target - p['lam']) < 0:
                tw, tl = -tw, -tl
        else:
            tw, tl = tangent
        nrm = np.sqrt(self.dot(tw, tl, tw, tl))
        tw, tl = tw / nrm, tl / nrm
        for step in range(nmax):
            p = self.pts[-1]
            out, refused, tried = None, None, set()
            while ds > ds_min:
                try:
                    out = self.correct(p['w'] + ds * tw, p['lam'] + ds * tl, tw, tl, p['w'], p['lam'], ds)
                except _Outside as outside:                      # the family ends before this point
                    out, refused = None, outside
                    for goal, which in ((target, 'target'), (back, 'back')):
                        gap = None if goal is None else goal - p['lam']
                        if gap is None or which in tried or gap == 0.0 or gap * tl <= 0 or abs(gap) > abs(ds * tl):
                            continue
                        tried.add(which)
                        sy = System(self._model(goal), self.mesh)
                        try:
                            st, ok = sy.newton(sy.make_state(p['w'] + (gap / tl) * tw))
                        except ValueError:
                            ok = False
                        if ok:
                            self._push(sy, st, goal)
                            self.clamped = which
                            return which == 'target'
                except ValueError:                               # the solver's: no metric for this predictor
                    out = None
                if out is not None:
                    break
                ds *= 0.5
            if out is None:
                if refused is not None:
                    raise refused.error
                return False
            sy, st, lam = out
            crossed = (lam - target) * (p['lam'] - target) <= 0
            if crossed:
                sy = System(self._model(target), self.mesh)
                th = (target - p['lam']) / (lam - p['lam'])
                st2, ok = sy.newton(sy.make_state(p['w'] + th * (st.w - p['w'])))
                if ok:
                    self._push(sy, st2, target)
                    return True
                return False
            dw, dl = st.w - p['w'], lam - p['lam']
            self._push(sy, st, lam)
            if verbose:
                q = self.pts[-1]
                print(f"   {step:3d} lam={lam:.6f} M={q['M']:.8f} index {q['index']} ds={ds:.3f}", flush=True)
            if stop is not None and stop(self.pts[-1]):
                return False
            nrm = np.sqrt(self.dot(dw, dl, dw, dl))
            tw, tl = dw / nrm, dl / nrm
            ds = min(ds * 1.4, ds_max)
        return False


def resolve_jumps(br, tol=1e-6):
    """Insert points until consecutive indices differ by at most one (or the parameters by less than tol)."""
    i = 0
    while i < len(br.pts) - 1:
        a, b = br.pts[i], br.pts[i + 1]
        if abs(a['index'] - b['index']) <= 1 or abs(a['lam'] - b['lam']) < tol:
            i += 1
            continue
        lm = 0.5 * (a['lam'] + b['lam'])
        sy = System(br.model_of(lm), br.mesh)
        st, ok = sy.newton(sy.make_state(0.5 * (a['w'] + b['w'])))
        if not ok:
            i += 1
            continue
        br.pts.insert(i + 1, dict(lam=lm, w=st.w.copy(), phi=st.phi.copy(), chi=st.chi.copy(), M=sy.mass(st), index=sy.index(st)))


def index_changes(br):
    """Pairs of consecutive points of a Branch between which the index changes while lam moves monotonically."""
    out = []
    P = br.pts
    for i in range(len(P) - 1):
        if P[i]['index'] != P[i + 1]['index']:
            out.append(i)
    return out


def locate_null(br, i, odd, tol=1e-6, maxit=30):
    """Bisect between points i and i + 1 of the branch for the parameter where an eigenvalue vanishes.

    `odd` is a projector w-perturbation -> its symmetry-breaking part (an (m, m) matrix), used to select the null vector.
    Returns (lam*, state, null vector, system)."""
    a, b = br.pts[i], br.pts[i + 1]
    la, lb, ia = a['lam'], b['lam'], a['index']
    wa, wb = (q['w'] - q['w'] @ odd.T for q in (a, b))
    for _ in range(maxit):
        lm = 0.5 * (la + lb)
        sy = System(br.model_of(lm), br.mesh)
        for start in (0.5 * (wa + wb), wa, wb):
            st, ok = sy.newton(sy.make_state(start), odd=odd)
            if ok:
                break
        if not ok:
            return None
        if sy.index(st) == ia:
            la, wa = lm, st.w
        else:
            lb, wb = lm, st.w
        if abs(lb - la) < tol:
            break
    sy.set_pin(st)
    lam, vec = sy.spectrum(st, k=max(ia, b['index']) + 4, vectors=True)
    frac = [np.sum(br.lump[:, None] * (vec[:, 2:, j] @ odd.T) ** 2) / np.sum(br.lump[:, None] * vec[:, 2:, j] ** 2)
            for j in range(len(lam))]
    cand = [j for j in range(len(lam)) if frac[j] > 0.5]
    j = min(cand, key=lambda j: abs(lam[j]))
    return lm, st, vec[:, 2:, j] @ odd.T, sy


def switch_branch(br, i, odd, eps=0.05, tries=(1.0, 0.5, 2.0, 0.25, 4.0)):
    """Step onto the symmetry-broken branch born at the index change i of `br`.  Returns a Branch of two points."""
    loc = locate_null(br, i, odd)
    if loc is None:
        return None
    lm, st, v, sy = loc
    v = v / np.sqrt(br.dot(v, 0.0, v, 0.0))
    nb = Branch(br.model_of, br.mesh, st.w, lm, odd=odd)
    nb.lump = br.lump
    for f in tries:
        try:
            out = nb.correct(st.w + f * eps * v, lm, v, 0.0, st.w, lm, f * eps)
        except ValueError:
            out = None
        if out is not None:
            s2, st2, l2 = out
            if np.sqrt(np.sum(br.lump[:, None] * (st2.w @ odd.T - st.w @ odd.T) ** 2)) > 0.5 * f * eps:
                nb._push(s2, st2, l2)
                return nb
    return None


def follow(model_of, mesh, w, lam0, lam1, ds=0.02, ds_max=0.12, ds_min=1e-5, nmax=700):
    """Follow the critical point near `w` of model_of(lam0) towards lam1 by pseudo-arclength (Branch on `mesh`).

    Returns (branch, fate, end):
        'reached'   the branch arrives at lam1; end is its state there;
        'returned'  it turns at a fold and comes back past lam0; end is the state at lam0, interpolated from the last two
                    points and polished by Newton (None if Newton fails): another solution of model_of(lam0), or the
                    starting one seen through a symmetry;
        'stopped'   the step fell below ds_min, the point budget ran out, or the branch crossed lam1 and Newton at lam1
                    failed; end is None.
    Long steps can jump between branches that lie closer together than ds_max; the end points are solutions all the
    same, but which branch joins which must then be checked with shorter steps.

    The family may be defined between lam0 and lam1 only (model_of raising ValueError outside): the branch then ends at
    lam1 or, returning, at lam0 itself (`Branch.run`).  If the family ends elsewhere on the way, its error is raised."""
    br = Branch(model_of, mesh, w, lam0)
    sgn = 1.0 if lam1 > lam0 else -1.0
    reached = br.run(lam1, ds=ds, ds_max=ds_max, ds_min=ds_min, nmax=nmax, stop=lambda q: sgn * (q['lam'] - lam0) < 0,
                     back=lam0)
    last = br.pts[-1]
    if reached:
        return br, 'reached', State(last['phi'], last['chi'], last['w'])
    if br.clamped == 'back':
        return br, 'returned', State(last['phi'], last['chi'], last['w'])
    if sgn * (last['lam'] - lam0) < 0:
        a = br.pts[-2]
        th = (lam0 - a['lam']) / (last['lam'] - a['lam'])
        sy = System(model_of(lam0), br.mesh)
        st, ok = sy.newton(sy.make_state(a['w'] + th * (last['w'] - a['w'])))
        return br, 'returned', (st if ok else None)
    return br, 'stopped', None
