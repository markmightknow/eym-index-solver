"""Checks of the solver.  Usage: python -W ignore tests/unit/checks_fem.py    (a few seconds; prints PASS/FAIL)
(pytest runs it through tests/unit/test_checks.py.)

  1  gradient and Hessian of the discrete functional against central differences, for every model
  2  2 S = M on the constraint
  3  index from the inertia of the Newton matrix = number of negative eigenvalues of the constrained Hessian (Lanczos)
  4  Bartnik-McKinnon masses and lambda_1 against known values; independence of mesh and degree
  7  SU(N): embedded Bartnik-McKinnon solutions for every value of the homotopy parameter
 10  field-dependent kinetic matrix G(w) (curved charts) and the pin with a constant and a state-dependent generator:
     discrete gradient, Hessian and 2 S = M
 11  invariance of mass, index and spectrum under a curved chart
 12  the residual floor of a mesh, and that computing it leaves the pin unchanged
"""
import numpy as np

from eym_index_solver import (Model, State, System, kink_profile, pullback_model, so5_model, su2_model, sun_principal,
                              uniform_mesh)

bad = 0


def check(name, value, tol):
    global bad
    ok = bool(value < tol)
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.2e} (tolerance {tol:.0e})", flush=True)


def o2_model():
    """Two fields with V = (1/2)(1 - |w|^2)^2 and the rotation w -> exp(theta J) w as a symmetry (checks only)."""
    g = np.array([1.0, 1.0])
    Jm = np.array([[0.0, -1.0], [1.0, 0.0]])

    def pot(w):
        x = 1.0 - np.sum(w * w, axis=-1)
        V = 0.5 * x * x
        dV = -2.0 * x[..., None] * w
        ddV = 4.0 * w[..., :, None] * w[..., None, :] - 2.0 * x[..., None, None] * np.eye(2)
        return V, dV, ddV
    return Model("O(2) check model", g, pot, np.array([1.0, 0.0]), J=Jm)


rng = np.random.default_rng(1)
mesh = uniform_mesh(-8.0, 10.0, 1.0, 5)
for mod in (su2_model(), sun_principal(3), sun_principal(4), sun_principal(4, 0.3), so5_model(), o2_model()):
    sy = System(mod, mesh)
    w = np.stack([kink_profile(mesh.xi, rng.uniform(-2, 2, size=k % 3 + 1), 0.9) for k in range(mod.m)], axis=1)
    st = sy.make_state(w)
    S, G, He = sy.grad_hess(st)
    d = rng.normal(size=(mesh.n, sy.nv)) * np.exp(-0.5 * np.abs(mesh.xi))[:, None]
    h = 1e-5
    f = lambda t: sy.grad_hess(State(st.phi + t * d[:, 0], st.chi + t * d[:, 1], st.w + t * d[:, 2:]), hess=False)
    Sp, Gp = f(h)
    Sm, Gm = f(-h)
    Hd = np.zeros(sy.N)
    np.add.at(Hd, sy.ldof, np.einsum('eij,ej->ei', He, d.ravel()[sy.ldof]))
    check(f"1 {mod.name}: gradient", abs((Sp - Sm) / (2 * h) - G @ d.ravel()) / np.linalg.norm(G), 1e-7)
    check(f"1 {mod.name}: Hessian", np.linalg.norm((Gp - Gm) / (2 * h) - Hd) / np.linalg.norm(Hd), 1e-7)
    check(f"2 {mod.name}: 2S - M", abs(2 * S - sy.mass(st)), 1e-11)

mod = su2_model()
known = {1: 0.828646982, 2: 0.971345494, 3: 0.995316472}
bm1 = None
for n, M0 in known.items():
    m = uniform_mesh(-14.0, 22.0, 0.5, 8)
    sy = System(mod, m)
    c = (np.arange(n) - 0.5 * (n - 1)) * 3.6 + 0.3
    st, ok, _ = sy.ef_search(sy.make_state(kink_profile(m.xi, c)[:, None]), n)
    lam = sy.spectrum(st, k=n + 3, sigma=-6.0)
    check(f"3 BM n = {n}: |index - Lanczos count|", abs(sy.index(st) - int(np.sum(lam < 0))), 0.5)
    check(f"4 BM n = {n}: mass", abs(sy.mass(st) - M0), 2e-9)
    if n == 1:
        bm1 = (m, st)
        check("4 BM n = 1: lambda_1 = -0.9557", abs(lam[0] + 0.9557), 1e-3)
        m2 = uniform_mesh(-14.0, 22.0, 0.8, 11)
        s2 = System(mod, m2)
        s, ok = s2.newton(s2.make_state(m.interp(st.w, m2.xi)))
        check("4 BM n = 1: mass on another mesh", abs(s2.mass(s) - sy.mass(st)), 1e-11)
        for N in (3, 4):
            for k in (0.0, 0.37, 1.0):
                sN = System(sun_principal(N, k), m)
                check(f"7 embedded BM in SU({N}), parameter {k}: residual", sN.residual(State(st.phi, st.chi, np.repeat(st.w, N - 1, axis=1))), 1e-10)


# 10-11: field-dependent kinetic matrix G(w) through curved charts, and the pin
def _make_curved_chart(dim, eps=0.22):
    idx = np.arange(1, dim + 1, dtype=float)
    A = np.eye(dim) + 0.14 * np.sin(idx[:, None] + 2.0 * idx[None, :])
    B = np.eye(dim) + 0.12 * np.cos(2.0 * idx[:, None] - idx[None, :])
    Ainv, Binv = np.linalg.inv(A), np.linalg.inv(B)

    def chart(q):
        q = np.asarray(q, float)
        x = q @ A.T
        u = (x + eps * np.sin(x)) @ B.T
        sp1, sp2, sp3 = 1.0 + eps * np.cos(x), -eps * np.sin(x), -eps * np.cos(x)
        Ju = np.einsum('ik,...k,ka->...ia', B, sp1, A)
        Hu = np.einsum('ik,...k,ka,kb->...iab', B, sp2, A, A)
        Tu = np.einsum('ik,...k,ka,kb,kc->...iabc', B, sp3, A, A, A)
        return u, Ju, Hu, Tu

    def chart_inv(u):
        y = np.asarray(u, float) @ Binv.T
        x = y.copy()
        for _ in range(10):
            x = x - (x + eps * np.sin(x) - y) / (1.0 + eps * np.cos(x))
        return x @ Ainv.T

    return chart, chart_inv


ch1, ch1_inv = _make_curved_chart(1)
ch2, ch2_inv = _make_curved_chart(2)
su3_pb = pullback_model(sun_principal(3), ch2, ch2_inv, name="SU(3) curved pullback")
so5_pb = pullback_model(so5_model(), ch2, ch2_inv, name="SO(5) curved pullback")
o2_pb = pullback_model(o2_model(), ch2, ch2_inv, name="O(2) curved pullback")
for mod in (su3_pb, so5_pb, o2_model(), o2_pb):
    sy = System(mod, mesh)
    w = mod.vac[None, :] + 0.35 * np.stack([kink_profile(mesh.xi, rng.uniform(-2, 2, size=k % 3 + 1), 0.9) - 0.5
                                            for k in range(mod.m)], axis=1)
    st = sy.make_state(w)
    sy.set_pin(st)
    # perturb the state after setting the pin, so that the pin's gradient and Hessian are tested as well
    st_test = State(st.phi.copy(), st.chi.copy(), st.w + 0.02 * rng.normal(size=st.w.shape) * np.exp(-0.5 * np.abs(mesh.xi))[:, None])
    S, G, He = sy.grad_hess(st_test)
    d = rng.normal(size=(mesh.n, sy.nv)) * np.exp(-0.5 * np.abs(mesh.xi))[:, None]
    h = 1e-5
    f = lambda t: sy.grad_hess(State(st_test.phi + t * d[:, 0], st_test.chi + t * d[:, 1], st_test.w + t * d[:, 2:]), hess=False)
    Sp, Gp = f(h)
    Sm, Gm = f(-h)
    Hd = np.zeros(sy.N)
    np.add.at(Hd, sy.ldof, np.einsum('eij,ej->ei', He, d.ravel()[sy.ldof]))
    check(f"10 {mod.name}: gradient", abs((Sp - Sm) / (2 * h) - G @ d.ravel()) / np.linalg.norm(G), 1e-7)
    check(f"10 {mod.name}: Hessian", np.linalg.norm((Gp - Gm) / (2 * h) - Hd) / np.linalg.norm(Hd), 1e-7)
    S0, _ = sy.grad_hess(st, hess=False)
    check(f"10 {mod.name}: 2S - M", abs(2 * S0 - sy.mass(st)), 1e-11)

# 11a: ef_search in curved SU(2) pullback chart vs flat SU(2)
m_bm = uniform_mesh(-14.0, 22.0, 0.5, 8)
su2_pb = pullback_model(su2_model(), ch1, ch1_inv, name="SU(2) curved pullback")
sy_pb = System(su2_pb, m_bm)
st_pb, ok_pb, _ = sy_pb.ef_search(sy_pb.make_state(ch1_inv(kink_profile(m_bm.xi, [0.3])[:, None])), 1)
lam_pb = sy_pb.spectrum(st_pb, k=4, sigma=-6.0)
check("11 BM n = 1 curved pullback: converged & |index - Lanczos|",
      float(not ok_pb) + abs(sy_pb.index(st_pb) - int(np.sum(lam_pb < 0))), 0.5)
check("11 BM n = 1 curved pullback: mass", abs(sy_pb.mass(st_pb) - known[1]), 2e-9)
check("11 BM n = 1 curved pullback: lambda_1 = -0.9557", abs(lam_pb[0] + 0.9557), 1e-3)

# 11b: the embedded BM n = 1 in SU(3), flat and in a curved chart: mass, index (2n - 1 = 1) and the negative spectrum
m, st = bm1
sy3 = System(sun_principal(3), m)
st3, ok3 = sy3.newton(sy3.make_state(np.repeat(st.w, 2, axis=1), st.phi))
sy3_pb = System(su3_pb, m)
st3_pb, ok3_pb = sy3_pb.newton(sy3_pb.make_state(ch2_inv(st3.w), st3.phi))
lam3 = sy3.spectrum(st3, k=3, sigma=-6.0)
lam3_pb = sy3_pb.spectrum(st3_pb, k=3, sigma=-6.0)
check("11 SU(3) embedded BM n = 1, curved chart: converged, mass and profile",
      float(not (ok3 and ok3_pb)) + max(abs(sy3_pb.mass(st3_pb) - sy3.mass(st3)), np.max(np.abs(ch2(st3_pb.w)[0] - st3.w))), 1e-10)
check("11 SU(3) embedded BM n = 1, curved chart: index 1 in both, and lambda_1",
      abs(sy3.index(st3) - 1) + abs(sy3_pb.index(st3_pb) - 1) + abs(lam3_pb[0] - lam3[0]), 1e-8)

# 12: the residual floor of a mesh
# Its size is rounding error and depends on the processor and the NumPy build (factors up to 2.7 seen),
# so only the order of magnitude is checked.  Its growth with the depth of the mesh does not depend on them.
floors = {x0: System(su2_model(), uniform_mesh(x0, 30.0, 0.5, 8)).residual_floor() for x0 in (-12.0, -24.0)}
for x0, fl in floors.items():
    check(f"12a SU(2) residual floor on [{x0:.0f}, 30]: |log10(floor / (3.2e-14 exp(-x0/2)))|",
          abs(np.log10(fl / (3.2e-14 * np.exp(-x0 / 2)))), 1.0)
check("12b SU(2) residual floor: growth from [-12, 30] to [-24, 30], relative to exp(6)",
      abs(floors[-24.0] / floors[-12.0] / np.exp(6.0) - 1.0), 0.1)
# 12c can fail only if the start state's w at node 0 (where the pin is set) is not the vacuum's: here the kink's w_1
# there is about 0.99972, 2.8e-4 from the vacuum.  Keep it so if edited.
sy12 = System(o2_model(), uniform_mesh(-8.0, 10.0, 1.0, 5))
st12, _ = sy12.newton(sy12.make_state(np.stack([kink_profile(sy12.mesh.xi, [0.0], 0.9), np.zeros(sy12.mesh.n)], axis=1)))
ref12, res12 = sy12.ref.copy(), sy12.residual(st12)
sy12.residual_floor()
check("12c residual_floor restores the pin: change of ref and of residual(st)",
      float(np.max(np.abs(sy12.ref - ref12)) + abs(sy12.residual(st12) - res12)), 1e-300)

print('all tests passed' if not bad else f'{bad} tests FAILED')
