"""Independent checks of finite-element solutions in Schwarzschild coordinates: two-sided shooting and collocation.

A second check at the end of the file uses scipy's collocation solver on the same equations; it also works where shooting
is too ill-conditioned, and is the one used for the catalogues.

Nothing here uses the variational functional, the isotropic coordinate or the finite elements of fem.py.
The equations are typed in from the literature:

  * principal SU(N): Kleihaus-Kunz-Sood-Wirschins, Phys. Rev. D 58 (1998) 084006, equations (25), (27), (29).

Method.  With t = ln r, integrate (w, dw/dt, m) outwards from r0 with the regular expansion at the origin and inwards
from R with the decaying expansion at infinity, and match at r = rm.  The unknowns are the amplitudes of the regular
modes at the origin, those of the decaying modes at infinity, and the mass M.  The finite-element solution supplies
only the starting values.  Agreement of M, and a match to about 1e-9, is the test.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


# --- principal SU(N), KKS normalisation -------------------------------------------------------------------------------
def sun_rhs(N):
    """Right-hand side in the deviation e from a vacuum, u_j = s_j (1 + e_j) with constant signs s_j.

    The equations are even in every u_j, so the signs drop out.  With 1 - u_j^2 = -e_j (2 + e_j) =: x_j the functions of
    eq. (16)/(27) are f_j = gamma_{j-1} x_{j-1} - gamma_j x_j, free of cancellation close to the vacuum.
    """
    j = np.arange(1, N)
    gam = j * (N - j) * 1.0

    def rhs(t, y):
        x = np.exp(t)
        e, p, mu = y[:N - 1], y[N - 1:2 * N - 2], y[-1]                          # p = de/dt = x e'
        gx = np.concatenate([[0.0], -gam * e * (2.0 + e), [0.0]])
        f = gx[:-1] - gx[1:]                                                    # f_1 .. f_N
        Nn = 1.0 - 2.0 * mu / x
        ep = p / x
        G = np.sum(gam * ep * ep)
        P = np.sum(f * f) / (4.0 * x * x)
        # (29): x^2 N u'' + 2 (mu - x P) u' + (1/2)(f_{j+1} - f_j) u = 0
        epp = -(2.0 * (mu - x * P) * ep + 0.5 * (f[1:] - f[:-1]) * (1.0 + e)) / (x * x * Nn)
        return np.concatenate([p, x * x * epp + p, [x * (Nn * G + P)]])         # (25)

    # regular / decaying exponents: linearise -(1/2)(f_{j+1} - f_j) about e = 0
    A = np.zeros((N - 1, N - 1))
    for a in range(N - 1):
        for b in range(N - 1):
            A[a, b] = (2 * gam[a] if a == b else 0.0) - (gam[b] if abs(a - b) == 1 else 0.0)
    lam, vec = np.linalg.eig(A)
    o = np.argsort(lam)
    lam, vec = lam[o], vec[:, o]
    k = 0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * lam))                                  # lam = k (k + 1)
    return rhs, k, vec / np.max(np.abs(vec), axis=0), gam


def integrate(rhs, t0, t1, y0, tol=1e-12, dense=False, max_calls=200000):
    """Raises for shots that blow up, approach a horizon or stall there; the caller then shortens its Newton step."""
    calls = [0]

    def guarded(t, y):
        calls[0] += 1
        if calls[0] > max_calls or not np.all(np.abs(y[:-1]) < 50.0) or 1.0 - 2.0 * y[-1] * np.exp(-t) < 1e-9:
            raise FloatingPointError("shot leaves the allowed region")
        return rhs(t, y)
    s = solve_ivp(guarded, (t0, t1), y0, method='DOP853', rtol=tol, atol=1e-30, dense_output=dense)
    if not s.success:
        raise RuntimeError(s.message)
    return s if dense else s.y[:, -1]


def newton_match(res, q0, maxit=25, rel=1e-7, verbose=False):
    """Damped Newton with a central-difference Jacobian in relative steps."""
    q = np.array(q0, float)
    F = res(q)
    for it in range(maxit):
        J = np.empty((len(F), len(q)))
        for i in range(len(q)):
            h = rel * max(abs(q[i]), 1e-3)
            qp, qm = q.copy(), q.copy()
            qp[i] += h; qm[i] -= h
            J[:, i] = (res(qp) - res(qm)) / (2 * h)
        dq = np.linalg.lstsq(J, -F, rcond=1e-14)[0]
        t = 1.0
        for _ in range(12):
            Fn = res(q + t * dq)
            if np.max(np.abs(Fn)) < (1 - 0.1 * t) * np.max(np.abs(F)) or np.max(np.abs(Fn)) < 1e-11:
                break
            t *= 0.5
        else:
            break
        q, F = q + t * dq, Fn
        if verbose:
            print(f"   {it:2d} mismatch {np.max(np.abs(F)):.2e} step {t:.3f}")
        if np.max(np.abs(F)) < 1e-10:
            break
    return q, float(np.max(np.abs(F)))


def check_sun(N, r, u, M, r0=1e-2, rm=None, verbose=False):
    """r, u(r) (columns u_1..u_{N-1}), M: a finite-element solution in KKS units.  Returns (M_shoot, mismatch, data).

    The unknowns are mode amplitudes AT the end points r0 and rend.  Products of slow modes have the same decay as the
    fast modes, so an amplitude read off elsewhere is not a good starting value.  The error of the linear expansion at
    the ends lies in the modes that shrink towards rm, so it is harmless.
    """
    rhs, k, vec, gam = sun_rhs(N)
    nf = N - 1
    sg = np.sign(u[-1])
    vi = np.linalg.inv(vec)
    lr = np.log(r)
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(lr, u)
    if rm is None:                                                              # where the fields are far from the vacua
        rm = float(np.sqrt(N * (N * N - 1) / 6.0)) * 1.3

    def amp(x, sign, pw):
        return (vi @ (sign * cs(np.log(x)) - 1.0)) * x ** pw
    big = r[np.max(np.abs(sg * u - 1.0), axis=1) > 0.02][-1]                    # outermost radius that is not yet vacuum
    rend = 300.0 * big
    ampo = amp(r0, 1.0, -(k + 1))
    ampi = amp(rend, sg, k)
    scale = np.concatenate([np.abs(ampo) + 1e-6, np.abs(ampi) + 1e-3, [1.0]])

    def ends(q):
        a, b, MM = q[:nf] * scale[:nf], q[nf:2 * nf] * scale[nf:2 * nf], q[-1]
        d = vec @ (a * r0 ** (k + 1))
        dp = vec @ (a * (k + 1) * r0 ** (k + 1))
        gx = np.concatenate([[0.0], -2 * gam * d, [0.0]])
        Gq = np.sum(gam * dp * dp) / r0 ** 2
        Pq = np.sum((gx[1:] - gx[:-1]) ** 2) / (4 * r0 ** 2)
        y0 = np.concatenate([d, dp, [(Gq + Pq) * r0 / 3.0]])
        e = vec @ (b * rend ** (-k))
        ep = vec @ (-k * b * rend ** (-k))
        y1 = np.concatenate([e, ep, [MM]])
        return integrate(rhs, np.log(r0), np.log(rm), y0), integrate(rhs, np.log(rend), np.log(rm), y1)

    def res(q):
        try:
            A, B = ends(q)
        except Exception:
            return np.full(2 * nf + 1, 10.0)
        B = np.concatenate([sg * (1.0 + B[:nf]) - 1.0, sg * B[nf:2 * nf], B[-1:]])
        return A - B
    q0 = np.concatenate([ampo / scale[:nf], ampi / scale[nf:2 * nf], [M]])
    q, mis = newton_match(res, q0, verbose=verbose)
    return float(q[-1]), mis, dict(origin=(q[:nf] * scale[:nf]).tolist(), infinity=(q[nf:2 * nf] * scale[nf:2 * nf]).tolist(),
                                   exponents=k.tolist(), r0=r0, rend=rend, rm=rm)


# --- collocation in Schwarzschild coordinates (scipy solve_bvp) --------------------------------------------------------
# Shooting fails when the outer scale of a solution is much larger than its waist: the amplitudes of the fast modes at
# infinity are hidden under squares of the slow ones.  Collocation starts from the whole profile and has no such problem.
# It is equally independent of the finite elements: other coordinate, other equations, other discretisation, other code.

def _collocate(fun, bc, start, tol, retry=((700, 1.0), (3000, 1.0), (8000, 10.0), (12000, 100.0))):
    """start(n) returns the mesh of n points and the starting values.  Long throats need a dense starting mesh, and
    their smallest N limits the tolerance that double precision allows."""
    from scipy.integrate import solve_bvp
    for n, relax in retry:
        t, y = start(n)
        s = solve_bvp(fun, bc, t, y, tol=tol * relax, max_nodes=100000, verbose=0)
        if s.status == 0:
            break
    return s


def _start_mesh(r, N, r0, rend, n):
    """Points crowded where N is small (equidistributed in the proper-distance-like variable int dt / sqrt(N))."""
    t = np.linspace(np.log(r0), np.log(rend), 40001)
    Ni = np.interp(t, np.log(r), N)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (1 / np.sqrt(Ni[1:]) + 1 / np.sqrt(Ni[:-1])) * np.diff(t))])
    return np.interp(np.linspace(0, s[-1], n), s, t)


def collocate_sun(N, r, u, Nr, r0=0.02, far=100.0, tol=1e-9):
    """Equations (25), (27), (29) of KKSW (1998).  r, u, Nr = N(r) from the finite elements only start the iteration.
    Returns (M, largest relative residual, largest change of u, number of mesh points)."""
    from scipy.interpolate import PchipInterpolator
    _, k, vec, gam = sun_rhs(N)
    nf = N - 1
    vi = np.linalg.inv(vec)
    sg = np.sign(u[-1])
    big = r[np.max(np.abs(sg * u - 1.0), axis=1) > 0.02][-1]
    rend = far * big
    sp = PchipInterpolator(np.log(r), u)
    G = gam[:, None]

    def fun(t, y):
        x = np.exp(t)
        v, p, mu = y[:nf], y[nf:2 * nf], y[-1]
        gx = np.concatenate([np.zeros((1, len(t))), G * (1.0 - v) * (1.0 + v), np.zeros((1, len(t)))])
        f = gx[:-1] - gx[1:]
        Nn = 1.0 - 2.0 * mu / x
        P = np.sum(f * f, axis=0) / (4.0 * x * x)
        acc = -(2.0 * (mu - x * P) * p / x + 0.5 * (f[1:] - f[:-1]) * v) / Nn + p
        return np.concatenate([p, acc, (x * (Nn * np.sum(G * (p / x) ** 2, axis=0) + P))[None]])

    def bc(ya, yb):
        a, b = vi @ (ya[:nf] - 1.0), vi @ (sg * yb[:nf] - 1.0)
        pa, pb = vi @ ya[nf:2 * nf], vi @ (sg * yb[nf:2 * nf])
        e, p = ya[:nf] - 1.0, ya[nf:2 * nf]
        gx = np.concatenate([[0.0], -2.0 * gam * e, [0.0]])
        m0 = (np.sum(gam * p * p) + np.sum((gx[1:] - gx[:-1]) ** 2) / 4.0) / r0 / 3.0   # m = (G + P) r / 3, fields ~ r^2
        return np.concatenate([pa - (k + 1) * a, pb + k * b, [ya[-1] - m0]])

    def start(n):
        t = _start_mesh(r, Nr, r0, rend, n)
        mu0 = np.interp(t, np.log(r), 0.5 * r * (1.0 - Nr))
        return t, np.concatenate([sp(t).T, sp(t, 1).T, mu0[None]])
    s = _collocate(fun, bc, start, tol)
    if s.status != 0:
        return None, None, None, s.message
    yb = s.y[:, -1]
    tail = -np.sum(gam * (sg * yb[:nf] - 1.0) * sg * yb[nf:2 * nf]) / rend         # energy of the linear field outside rend
    return float(yb[-1] + tail), float(np.max(s.rms_residuals)), float(np.max(np.abs(s.y[:nf].T - sp(s.x)))), len(s.x)
