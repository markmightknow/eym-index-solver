"""Model checks, faces, conjugate points, throats and the parts of the generic search, on SU(N) and SO(5) models."""
import ast
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from eym_index_solver import (InconsistentSliceWarning, Model, System, check_model, face_defect, from_matrices, kink_profile,
                              lift, quadratic_in_x, restrict, schwarzschild, so5_model, solve_metric, su2_model,
                              sun_principal, uniform_mesh, zeros)
from eym_index_solver import search as cs
from eym_index_solver.halfwaves import throat, throat_modes, work_report

ROOT = Path(__file__).resolve().parents[2]
MIRROR = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])          # the face u_1 = u_3 of principal SU(4)


def _e(i, j):
    M = np.zeros((4, 4), complex)
    M[i, j] = 1.0
    return M


def rotation_model():
    """SU(4) with Lambda_0 = diag(1, -1, 1, -1): four fields, and vacua that form circles."""
    return from_matrices(np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex), [_e(0, 1), _e(0, 3), _e(2, 1), _e(2, 3)], 0.5,
                         vac=np.array([1.0, 0.0, 0.0, 1.0]), residual=True)


@pytest.mark.parametrize("model", [su2_model(), sun_principal(3), sun_principal(4, 0.4), so5_model(0.25), so5_model(),
                                   rotation_model()], ids=lambda m: m.name)
def test_check_model_is_clean(model):
    assert max(check_model(model).values()) < 1e-8


def test_check_model_names_each_planted_fault():
    good = rotation_model()

    def broken(kind):
        def pot(w):
            V, dV, ddV = good.pot(w)
            if kind == 'dV':
                dV = dV * (1 + 1e-6)
            if kind == 'ddV':
                ddV = ddV + 1e-6
            if kind == 'V0':
                V, dV, ddV = 1.001 * V, 1.001 * dV, 1.001 * ddV
            return V, dV, ddV
        J = np.asarray(good.J) + 1e-3 * np.eye(4) if kind == 'J' else good.J
        vac = good.vac + [0, 0, 0, 1e-3] if kind == 'vac' else good.vac
        g = {'gJ': good.g * [1, 1.2, 1, 1], 'negative': good.g * [1, -1, 1, 1]}.get(kind, good.g)
        return Model("broken " + kind, g, pot, vac, J=None if kind == 'negative' else J)

    for kind, entry in (('dV', 'dV'), ('ddV', 'ddV'), ('V0', 'normalisation'), ('J', 'symmetry'), ('vac', 'vacuum'),
                        ('gJ', 'symmetry'), ('negative', 'kinetic')):
        assert check_model(broken(kind))[entry] > 1e-7, kind


def test_quadratic_in_x_is_su2():
    pot, w = quadratic_in_x([[1.0]]), np.linspace(-1.4, 1.4, 15)[:, None]
    for a, b in zip(pot(w), su2_model().pot(w)):
        assert np.max(np.abs(a - b)) < 1e-14


def test_faces():
    """u_1 = u_3 is invariant under the equations of principal SU(4), u_1 = u_2 is not."""
    big = sun_principal(4)
    assert max(face_defect(big, MIRROR).values()) < 1e-13
    face = restrict(big, MIRROR)
    assert max(check_model(face).values()) < 1e-8
    q = np.random.default_rng(2).uniform(-1.3, 1.3, (30, 2))
    assert np.allclose(lift(q, MIRROR), q[:, [0, 1, 0]]) and np.allclose(face.pot(q)[0], big.pot(lift(q, MIRROR))[0])
    wrong = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert face_defect(big, wrong)['gradient'] > 1e-2
    with pytest.warns(InconsistentSliceWarning):
        restrict(big, wrong)


def test_solution_on_a_face_solves_the_bigger_model():
    mesh = uniform_mesh(-14.0, 20.0, 0.5, 7)
    big = sun_principal(4)
    small = System(restrict(big, MIRROR), mesh)
    start = np.stack([kink_profile(mesh.xi, [0.3]), np.ones(mesh.n)], 1)
    st, ok, _ = small.ef_search(small.make_state(start), 1)
    assert ok
    sy = System(big, mesh)
    full = sy.make_state(lift(st.w, MIRROR))
    assert sy.residual(full) < 1e-9 and abs(sy.mass(full) - small.mass(st)) < 1e-11 and sy.index(full) >= small.index(st)
    phi, chi = solve_metric(mesh, big, full.w)
    assert np.allclose(phi, st.phi, atol=1e-11) and np.allclose(chi, st.chi, atol=1e-11)
    r, N, lapse = schwarzschild(mesh, full)
    assert np.all(np.diff(r) > 0) and 0 < N.min() < 1 and np.all(lapse > 0)


def test_conjugate_points():
    """As many conjugate points as the index, for one field and for two."""
    mesh = uniform_mesh(-10.0, 14.0, 0.5, 6)
    for model, centres, k in ((su2_model(), [[0.0]], 1), (su2_model(), [[-1.8, 1.8]], 2), (sun_principal(3), [[-1.0], [1.0]], 2)):
        sy = System(model, mesh)
        st, ok, _ = sy.ef_search(sy.make_state(np.stack([kink_profile(mesh.xi, c) for c in centres], 1)), k)
        points = sy.conjugate_points(st)
        assert ok and sy.index(st) == k == len(points) and points == sorted(points)
        assert sy.conjugate_points(st, shift=-9.0) == []


def test_throats():
    """The frequency sqrt(3)/2 of SU(2); fields that mix need `throat_modes`; and what is not a throat is refused."""
    _, omega, v2 = throat([0], su2_model())
    assert abs(omega[0] - np.sqrt(0.75)) < 1e-14 and abs(v2 - 1.0) < 1e-14
    base = sun_principal(4)
    _, omega, v2 = throat([0, 1], base)
    E = np.array([[1.0, 0.5, 0.0], [0.25, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mixed = restrict(base, E)
    with pytest.raises(ValueError, match="mix"):
        throat([0, 1], mixed)
    _, kappa, _, v2x = throat_modes([0, 1], mixed)
    assert np.allclose(np.sqrt(kappa - 0.25), np.sort(omega[:2]), atol=1e-12) and abs(v2x - v2) < 1e-13
    with pytest.raises(ValueError, match="not a critical point"):
        throat([0], mixed)
    assert np.isnan(throat([0], so5_model(0.5))[1][1])                       # a field that does not oscillate
    mesh = uniform_mesh(-14.0, 22.0, 0.5, 7)
    w = np.repeat(kink_profile(mesh.xi, [0.0])[:, None], 2, 1)
    assert work_report((so5_model, (0.5,), mesh.edges, mesh.p, w, [0, 1], 'insert', 9, 9)) == (None, "no place")


def test_parts_of_the_generic_search():
    xi = np.linspace(-10.0, 14.0, 241)
    signs = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]])
    w = cs.chain_start(np.random.default_rng(1), xi, (0, 1, 2), sun_principal(3), 0, vacua=signs)
    assert np.allclose(w[0], 1.0, atol=1e-6) and np.allclose(w[-1], -1.0, atol=1e-6)
    counts = [zeros(cs.chain_start(np.random.default_rng(s), xi, (0, 1, 0), su2_model(), 0)[:, 0]) for s in range(4)]
    assert set(counts) <= {0, 2}
    assert list(cs.node_class_indices((2, 3))) == [2, 3, 4, 5] and list(cs.chain_indices((0, 1, 0))) == [1, 2]
    for spec in (cs.abelian_spec(sun_principal, (3,)), cs.chain_spec(sun_principal, (3,), vacua=signs, maxit=60)):
        back = pickle.loads(pickle.dumps(spec))                              # specs go to worker processes
        assert back.factory is spec.factory and back.args == spec.args and back.maxit == spec.maxit
    assert abs(cs.off_vacuum(su2_model(), [0.0]) - np.sqrt(0.5)) < 1e-15
    up = cs.lift_record(dict(M=1.0, w=np.arange(6.0).reshape(3, 2)), MIRROR)
    assert np.array_equal(up['w'], np.arange(6.0).reshape(3, 2)[:, [0, 1, 0]]) and up['M'] == 1.0
    assert cs.SerialPool().map(abs, [-1, 2], chunksize=1) == [1, 2]


def test_imports():
    """The library needs NumPy and SciPy only (Matplotlib in `plotting`), and the cross-checks do not use the library."""
    def imported(path):
        out = set()
        for x in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(x, ast.Import):
                out |= {a.name.split('.')[0] for a in x.names}
            elif isinstance(x, ast.ImportFrom) and x.level == 0:
                out.add(x.module.split('.')[0])
        return out - set(sys.stdlib_module_names)
    for f in (ROOT / "eym_index_solver").glob("*.py"):
        assert imported(f) <= {'numpy', 'scipy'} | ({'matplotlib'} if f.name == 'plotting.py' else set()), f.name
    for f in (ROOT / "crosscheck").glob("*.py"):
        assert imported(f) <= {'numpy', 'scipy'}, f.name
