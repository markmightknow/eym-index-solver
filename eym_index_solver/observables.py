"""Quantities read off a solution: zero counts and positions, the turns of a complex field, the Schwarzschild
functions and the minimum of N, the origin coefficients, and start profiles.

    zeros                 sign changes of a nodal function
    zero_positions        where a finite element function vanishes
    phase_turns           the turns of a complex field (re + i im), in half turns, and its smallest modulus
    schwarzschild         r, N and the lapse at the nodes
    n_min                 the minimum of N = 1 - 2 m / r
    origin_coefficients   c_a in w_a = vac_a + c_a r^2 + ... at a regular origin
    limit_mass            the mass of the extreme Reissner-Nordstrom solution of a throat, sqrt(2 V(u0))
    mass_defect           limit_mass - M from its own linear equation, without the subtraction
    kink_profile          a product of tanh steps (start profiles)
"""
from __future__ import annotations

import numpy as np

GAP_TOL = 1e-12        # `mass_defect`: agreement of its two forms of V(u0) - V(w), relative to the size of the terms


def zeros(f, xi=None, floor=1e-7):
    """Sign changes of a nodal function, ignoring values below `floor` times the maximum."""
    f = np.asarray(f)
    top = np.max(np.abs(f))
    if top < 1e-9:
        return 0
    s = np.sign(f[np.abs(f) > floor * top])
    return int(np.sum(s[1:] != s[:-1]))


def _element_grid(mesh, per_element):
    """`per_element` equal subintervals inside each element of `mesh`, ending at the outer edge."""
    t = np.linspace(0.0, 1.0, per_element, endpoint=False)
    return np.concatenate([(mesh.edges[:-1, None] + mesh.h[:, None] * t[None, :]).ravel(), [mesh.edges[-1]]])


def zero_positions(mesh, f, per_element=8):
    """The points xi where the finite element function with nodal values f (shape (n,)) vanishes: sign changes on a grid
    of `per_element` points in each element, each refined by bisection of the element polynomial.  Values below 1e-13 of
    the largest magnitude are treated as zero so a zero sitting on a grid point is counted once where the sign changes
    across it, and an identically zero field returns an empty list.  Two zeros closer than a grid cell are missed, and a
    zero without a sign change is not counted."""
    from scipy.optimize import brentq
    f = np.asarray(f, float)
    grid = _element_grid(mesh, per_element)
    v = mesh.interp(f, grid)
    top = max(float(np.max(np.abs(f))), float(np.max(np.abs(v)))) if v.size else 0.0
    if not top > 0.0:
        return []
    nz = np.flatnonzero(np.abs(v) > 1e-13 * top)
    if len(nz) < 2:
        return []
    g = lambda x: float(mesh.interp(f, [x])[0])                    # noqa: E731
    return [float(brentq(g, grid[i], grid[j], xtol=1e-14))
            for i, j in zip(nz[:-1], nz[1:]) if v[i] * v[j] < 0.0]


def phase_turns(mesh, re, im, per_element=8):
    """(turns, smallest modulus) of the complex field re + i im along the mesh: `turns` is the change of its phase from
    the inner to the outer end divided by pi, followed continuously on a grid of `per_element` points in each element.

    A real field changes sign at a zero.  A complex field can pass the zero by, and then its phase turns by about pi
    near the smallest modulus, in a definite direction: `turns` adds these with their signs.  For a field that is real
    (im = 0) the jumps by pi have no direction and can cancel, so use `zeros` there.  The count is reliable while the
    smallest modulus is well above the changes of the field between grid points; the second value shows it."""
    grid = _element_grid(mesh, per_element)
    z = mesh.interp(np.asarray(re, float), grid) + 1j * mesh.interp(np.asarray(im, float), grid)
    ph = np.unwrap(np.angle(z))
    return float((ph[-1] - ph[0]) / np.pi), float(np.min(np.abs(z)))


def n_min(mesh, st, where=False):
    """The minimum over the mesh of N = 1 - 2 m / r = (1 + 2 phi' / phi)^2, with phi' from the element polynomials:
    a grid of 40 points in each element, then a golden-section search about the smallest value.  With `where`, also the
    point xi of the minimum.  N_min -> 0 marks the approach to a horizon (the extreme Reissner-Nordstrom limit of long
    sequences)."""
    def N(x):
        x = np.atleast_1d(x)
        return (1.0 + 2.0 * mesh.interp(st.phi, x, derivative=True) / mesh.interp(st.phi, x)) ** 2
    x = _element_grid(mesh, 40)
    v = N(x)
    j = int(np.argmin(v))
    a, b = x[max(j - 1, 0)], x[min(j + 1, len(x) - 1)]
    g = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(80):
        c, d = b - g * (b - a), a + g * (b - a)
        if N(c)[0] < N(d)[0]:
            b = d
        else:
            a = c
    xm = 0.5 * (a + b)
    vm = float(N(xm)[0])
    val, pos = (vm, float(xm)) if vm < v[j] else (float(v[j]), float(x[j]))
    return (val, pos) if where else val


def origin_coefficients(mesh, st, vac, window=(3e-3, 5e-2), terms=4):
    """c_a in w_a = vac_a + c_a r^2 + O(r^3) at a regular origin, for every field: a least-squares fit of w_a - vac_a
    by r^2 times a polynomial of degree 2 (terms - 1) in r, over the areal radii r in `window`.

    All powers of r are in the fit, not only the even ones.  Near the origin the part of the fields with spin l under
    the su(2) of the vacuum starts with r^(l + 1), so with an even l among them (l = 2 in SU(N) for N >= 3 and in
    models with several weights) the series has a term in r^3, and a fit in r^2 alone puts part of it into c_a.  Where only odd l
    occur (SU(2), SO(5) [3,1,1]) the odd powers come out as zero.  The r^2 terms belong to l = 1: in the principal
    SU(N) models, with the fields scaled to a vacuum of +-1, vac_a c_a is the same number for every field, which tests
    a result.

    `vac` (shape (m,)) is the value of the fields at the origin, in general `st.w[0]` rounded to the vacuum the solution
    starts from.  The window is in the units of the model (r = e^xi phi^2); it has to lie inside the mesh and inside the
    radius of convergence, and the answer should not move when it is changed.  The inner end of the mesh has to lie
    well below it: the condition w' = 0 at the areal radius r_min of the first node leaves a relative error of about
    (r_min / r)^3 at the radius r.  (Second Bartnik-McKinnon solution, r_min = 2e-5 and 5e-8 for meshes that start at
    xi = -14 and -20: the result is off by 2e-7 and by less than 1e-10.)

    The odd powers cost some accuracy where only odd l occur.  On meshes of degree 8 with a step of 0.5 the result was
    off by up to 8e-10 for 14 solutions of SO(5) [3,1,1] with up to 4 nodes in each field, against 1e-10 for a fit in
    even powers; on the meshes of `mesh_for` (degree 10) both were right to 1e-10."""
    vac = np.asarray(vac, float).reshape(-1)
    x = np.linspace(mesh.edges[0], min(4.0, mesh.edges[-1]), 20000)
    r = np.exp(x) * mesh.interp(st.phi, x) ** 2
    sel = (r > window[0]) & (r < window[1])
    count = 2 * terms - 1                                          # the powers r^0, r^1, ..., r^(2 terms - 2)
    if sel.sum() < 4 * count:
        raise ValueError("origin_coefficients: the window of radii holds too few points of the mesh")
    q = r[sel] / window[1]
    A = np.vstack([q ** (2 + k) for k in range(count)]).T
    return np.linalg.lstsq(A, mesh.interp(st.w, x[sel]) - vac, rcond=None)[0][0] / window[1] ** 2


def limit_mass(model, u0=None):
    """sqrt(2 V(u0)): the mass of the extreme Reissner-Nordstrom solution whose gauge field is frozen at the critical
    point u0 of V (default: w = 0).  Sequences of solutions with a growing number of nodes, whose fields stay near u0 in
    a long throat, approach it from below.  With the normalisation 2 V(0) = 1 of the package it is 1 for u0 = 0."""
    u0 = np.zeros(model.m) if u0 is None else np.asarray(u0, float)
    return float(np.sqrt(2.0 * model.pot(u0)[0]))


def _potential_gap(model, u0, w, Vw):
    """V(u0) - V(w) at the field values w (shape (..., m)), with Vw = V(w), for a critical point u0 of V: the integral
    of the docstring of `mass_defect`, by a Gauss rule in t.

    Four points are exact for a polynomial of degree up to 8.  Otherwise the rule has an error that nothing in it
    shows.  So the result is compared with the difference of the two values of V, which is right up to the rounding
    of V, and the number of points is doubled until the two agree within GAP_TOL, relative to the largest sum of the
    terms on the mesh.  Measured with four points: 2e-14 or less for SU(N) up to N = 100 and for E6, E7 and E8; 0.7
    and 0.03 for two solutions of a non-Abelian SU(4) model in polar coordinates, which need 32 and 16 points.  ValueError if 256
    points do not reach it."""
    d, V0 = w - u0, float(model.pot(u0)[0])
    for points in (4, 8, 16, 32, 64, 128, 256):
        nodes, weights = np.polynomial.legendre.leggauss(points)
        gap, size = np.zeros(Vw.shape), V0 + np.abs(Vw)
        for t, wt in zip(0.5 * (nodes + 1.0), 0.5 * weights):
            part = wt * (1.0 - t) * np.einsum('...a,...ab,...b->...', d, model.pot(u0 + t * d)[2], d)
            gap -= part
            size = size + np.abs(part)
        worst = float(np.max(np.abs(gap - (V0 - Vw))) / max(float(np.max(size)), np.finfo(float).tiny))
        if worst <= GAP_TOL:
            return gap
    raise ValueError(f"mass_defect: the second derivatives of V do not add up to V(u0) - V(w) (relative mismatch {worst:.1e} "
                     f"with {points} points): V is not smooth between u0 and the fields, or its derivatives are wrong "
                     f"(`check_model`)")


def mass_defect(model, mesh, st, u0=None):
    """limit_mass(model, u0) - M for a solution `st`, accurate when it is far below the rounding error of M itself.

    The masses of long sequences approach the limit geometrically, so the difference of two rounded masses is lost after
    a few members.  Here the difference comes from a linear equation of its own.  Let phi_0 = sqrt(1 + c e^-xi),
    c = sqrt(2 V(u0)), be the conformal factor of the extreme Reissner-Nordstrom solution, and u = phi_0 - phi.  The two
    constraints give

        -(e^xi u')' + (1/2) e^-xi W K u = (1/2) e^-xi (V(u0) - W) / phi_0^3 ,
        K = 1/(phi_0 phi^3) + 1/(phi_0^2 phi^2) + 1/(phi_0^3 phi) ,

    with the flux of phi_0 at the inner end and the exterior condition at the outer end as boundary terms, and
    limit - M = 2 e^L u(L) + c x / (1 + sqrt(1 + x))^2, x = c e^-L.  Nothing in it is a difference of nearly equal
    numbers, provided the source V(u0) - W is formed without one.  For any model that is done through the second
    derivatives: with d = w - u0 and dV(u0) = 0,

        V(u0) - V(w) = -(1/2) d^T Hbar d ,     Hbar = 2 int_0^1 (1 - t) V_ww(u0 + t d) dt ,

    by a Gauss rule in t.  Four points are exact for polynomial potentials up to degree 8 (those from Lie data have
    degree 4).  In a curved chart (`charts.pullback_model`) V is not a polynomial, and the rule is lengthened until it
    reproduces the difference of the values of V to rounding; if it never does, a ValueError is raised.  The small
    factor d is taken out before anything is added.  This form is used for the source only; W on the left is V(w) from
    the model plus the kinetic term, which is accurate near the vacuum.

    `u0` must be a critical point of V (default w = 0, which is one for every model from Lie data); a throat with other
    values comes from `halfwaves.throat`.  At a vacuum V(u0) = 0, the limit mass is 0 and the result is -M.  The
    equation is solved for e^(xi/2) u, which does not underflow."""
    from scipy.linalg import solve_banded
    from .system import _kin_density
    u0 = np.zeros(model.m) if u0 is None else np.asarray(u0, float).reshape(model.m)
    V0, dV0, _ = model.pot(u0)
    if np.max(np.abs(dV0)) > 1e-9 * max(1.0, float(V0)):
        raise ValueError("mass_defect: u0 is not a critical point of V")
    c = float(np.sqrt(2.0 * V0))
    f, d = mesh.at_q(np.column_stack([st.phi, st.w]))
    ph, w, dw = f[..., 0], f[..., 1:], d[..., 1:]
    x = mesh.xi_q
    kin = _kin_density(model, w, dw)
    Vw = model.pot(w)[0]
    gap = _potential_gap(model, u0, w, Vw)                          # V(u0) - V(w) = -(1/2) d^T Hbar d
    # W / 2 for the term with K: V(w) from the model itself, which is accurate near the vacuum, where V(u0) - gap
    # would cancel (and K is largest there, at the inner end)
    Wh = 0.5 * (kin + Vw)
    src = 0.5 * (gap - kin)                                         # (V(u0) - W) / 2
    p0 = np.sqrt(1.0 + c * np.exp(-x))
    s, s0 = np.exp(-0.5 * x) / ph, np.exp(-0.5 * x) / p0
    K = np.exp(x) * (s0 * s ** 3 + s0 ** 2 * s ** 2 + s0 ** 3 * s)  # e^-xi K
    D = mesh.Dref[None] * (2.0 / mesh.h)[:, None, None]
    sc = np.exp(-0.5 * mesh.xi)
    p, n = mesh.p, mesh.n
    Ke = np.einsum('eq,eqi,eqj->eij', mesh.w_q * np.exp(x), D, D, optimize=True) + \
        np.einsum('eq,qi,qj->eij', mesh.w_q * Wh * K, mesh.B, mesh.B, optimize=True)
    I = np.repeat(mesh.conn[:, :, None], p + 1, 2)
    J = np.repeat(mesh.conn[:, None, :], p + 1, 1)
    ab = np.zeros((2 * p + 1, n))
    np.add.at(ab, (p + I - J, J), Ke * sc[I] * sc[J])
    L, a = mesh.edges[-1], mesh.edges[0]
    ab[p, -1] += np.exp(L) * sc[-1] ** 2
    rhs = np.zeros(n)
    np.add.at(rhs, mesh.conn, np.einsum('eq,qi->ei', mesh.w_q * src * np.exp(0.5 * x) * s0 ** 3, mesh.B))
    rhs[0] += 0.5 * c / np.sqrt(1.0 + c * np.exp(-a))               # the flux of phi_0 at the inner end; phi has none
    xL = c * np.exp(-L)
    pL = np.sqrt(1.0 + xL)
    rhs[-1] += np.exp(L) * xL ** 2 / (2.0 * pL * (1.0 + pL) ** 2)   # e^L (phi_0' + phi_0 - 1) at the outer end
    y = solve_banded((p, p), ab, sc * rhs)                          # u = sc * y
    return float(2.0 * np.exp(0.5 * L) * y[-1] + c * xL / (1.0 + pL) ** 2)


def schwarzschild(mesh, st):
    """r, N(r) = 1 - 2m/r and the lapse at the nodes."""
    _, d = mesh.at_q(st.phi)
    r = np.exp(mesh.xi) * st.phi ** 2
    # N = (1 + 2 phi'/phi)^2, with phi' evaluated at the nodes by element averaging
    from numpy.polynomial import legendre as Lg
    p = mesh.p
    Vinv = np.linalg.inv(Lg.legvander(mesh.x, p))
    dV = np.stack([Lg.legval(mesh.x, Lg.legder(np.eye(p + 1)[i])) if i else np.zeros(p + 1) for i in range(p + 1)], axis=1)
    D = dV @ Vinv
    de = np.einsum('ij,ej->ei', D, st.phi[mesh.conn]) * (2.0 / mesh.h)[:, None]
    dphi, cnt = np.zeros(mesh.n), np.zeros(mesh.n)
    np.add.at(dphi, mesh.conn, de)
    np.add.at(cnt, mesh.conn, 1.0)
    dphi /= cnt
    return r, (1.0 + 2.0 * dphi / st.phi) ** 2, st.chi / st.phi


def kink_profile(xi, centres, width=0.55):
    """A product of tanh factors: +1 on the left, with one sign change at each centre."""
    f = np.ones_like(xi)
    for c in centres:
        f = f * np.tanh((c - xi) / (2 * width))
    return f
