"""End-to-end tests: the solver on whole problems, against the literature and the independent algorithms of crosscheck/.

Marked slow and left out of a plain `pytest` run; run them with  python -m pytest tests -m slow  (a few minutes).

    half-wave tower   the generic half-wave insertion takes Bartnik-McKinnon n to n + 1 for n = 2, 3 (from n = 1 it
                      cannot: the extremal-RN throat forms only from n = 2 on)
    mass defect       the same insertion up to n = 16, where 1 - M is 2.7e-13: `mass_defect` against the tower of the
                      article
    search            a multi-start and landscape search in SU(3) finds the classes' solutions with the right signed
                      count, and collocation of the equations of Kleihaus, Kunz, Sood and Wirschins (1998) agrees on
                      every mass (independent equations, coordinate, discretisation and code)
    search specs      `search` with the Abelian spec gives the records of `catalogue`; the spec for any model (chains of vacua, symmetry-invariant
                      records) finds the same SU(3) solutions, and in SU(4) [2,2], whose vacua form a circle and are
                      not at w = 1, the embedded Bartnik-McKinnon solution with its index 4
"""
import numpy as np
import pytest

from crosscheck.collocation import collocate_sun
from eym_index_solver import (System, from_matrices, kink_profile, mass_defect, mesh_for, schwarzschild, su2_model,
    sun_principal, uniform_mesh, zeros)
from eym_index_solver import search as cs
from eym_index_solver.halfwaves import centres, move, throat

pytestmark = pytest.mark.slow

BM = {1: 0.828646982, 2: 0.971345494, 3: 0.995316472,      # Bartnik-McKinnon masses (as in tests/unit/checks_fem.py)
      4: 0.9992361928}                                     # n = 4 from the SU(2) tower of the article (bm_tower_n200.json)


def bm(n):
    mesh = uniform_mesh(-14.0, 22.0, 0.5, 8)
    sy = System(su2_model(), mesh)
    c = (np.arange(n) - 0.5 * (n - 1)) * 3.6 + 0.3
    st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, c)[:, None]), n)
    assert ok
    return sy, st


def test_bm_tower_by_half_wave_insertion():
    model = su2_model()
    sy, st = bm(2)
    u0, om, _ = throat([0], model)
    for n in (2, 3):
        ok = False
        for c in centres(sy.mesh, st.w, [0], u0, om):
            new, W = move(sy.mesh, st.w, [0], om, c, 'insert')
            s2 = System(model, new)
            st2, ok = s2.newton(s2.make_state(W), maxit=60, tol=1e-9)
            if ok and zeros(st2.w[:, 0]) == n + 1:
                break
        assert ok
        sy, st = cs.polish(model, st2, new, tail=1e-7)
        assert zeros(st.w[:, 0]) == n + 1 and sy.index(st) == n + 1
        assert abs(sy.mass(st) - BM[n + 1]) < 1e-8


def test_mass_defect_below_the_rounding_of_the_mass():
    """What `mass_defect` is for.  At n = 16 the subtraction 1 - M is off by a seventh of the defect; the reference values
    are those of article/data/bm_tower_n200.json.  With V(u0) - V(w) formed as a difference the defect would be off by
    4e-9 at n = 12 and by 1e-6 at n = 16, relative."""
    model, half = su2_model(), 2.0 * np.pi / np.sqrt(3.0)
    reference = {12: 3.812617130832241e-10, 16: 2.6935867946836567e-13}
    u0, om, _ = throat([0], model)
    n, mesh = 4, mesh_for(4, half)
    sy = System(model, mesh)
    st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, (np.arange(n) - 0.5 * (n - 1)) * half + 0.3)[:, None]), n)
    assert ok
    while n < 16:
        new, W = move(mesh, st.w, [0], om, centres(mesh, st.w, [0], u0, om)[0], 'insert')
        n, mesh = n + 1, mesh_for(n + 1, half)
        sy = System(model, mesh)
        st, ok = sy.newton(sy.make_state(new.interp(W, np.clip(mesh.xi, new.xi[0], new.xi[-1]))), maxit=60, tol=1e-9)
        assert ok and zeros(st.w[:, 0]) == n
        if n in reference:
            assert abs(mass_defect(model, mesh, st) / reference[n] - 1.0) < 1e-9


class Serial:
    """A stand-in for a process pool: the search's jobs one after the other."""
    @staticmethod
    def map(f, jobs, chunksize=1):
        return [f(j) for j in jobs]


def test_su3_search_signed_count_and_collocation():
    classes = [(1, 1), (2, 1)]
    db = cs.catalogue(Serial(), sun_principal, (3,), classes, seeds=3, rounds=1, log=lambda *a: None)
    model = sun_principal(3)
    for n in classes:
        assert cs.signed_count(db, n) == (-1) ** sum(n), n
    found = [d for d in db if d['nodes'] in classes or d['nodes'][::-1] in classes]
    assert len(found) >= 3
    for d in found:
        from eym_index_solver import Mesh, State
        mesh = Mesh(d['edges'], d['p'])
        st = State(d['phi'], d['chi'], d['w'])
        r, Nr, _ = schwarzschild(mesh, st)
        x = r * model.mass_unit
        sel = np.concatenate([[True], np.diff(x) > 0]) & (x > 1e-4)
        M, res, _, _ = collocate_sun(3, x[sel], st.w[sel], Nr[sel])
        assert M is not None and res < 1e-6, d['nodes']
        assert abs(M - d['M'] * model.mass_unit) < 1e-6 * M, (d['nodes'], M, d['M'] * model.mass_unit)


def _quiet(text):
    pass


def test_abelian_spec_gives_the_records_of_catalogue():
    pool = cs.SerialPool()
    classes = [(1, 0), (1, 1)]
    old = cs.catalogue(pool, sun_principal, (3,), classes, seeds=3, rounds=1, log=_quiet)
    new = cs.search(pool, cs.abelian_spec(sun_principal, (3,)), classes, seeds=3, rounds=1, log=_quiet)
    assert len(old) == len(new) == 3
    for a, b in zip(old, new):
        assert a['nodes'] == b['nodes'] and a['M'] == b['M'] and a['index'] == b['index'] and a['hits'] == b['hits']
        assert np.array_equal(a['w'], b['w']) and np.array_equal(a['edges'], b['edges'])


def test_chain_spec_finds_the_su3_solutions():
    """Starts through chains of the four sign vacua, and records that know nothing of node classes or the mirror."""
    signs = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
    db = cs.search(cs.SerialPool(), cs.chain_spec(sun_principal, (3,), vacua=signs), [(0, 1), (0, 3), (0, 1, 3)], seeds=3,
                   rounds=1, log=_quiet)
    found = sorted((round(d['M'], 7), d['index']) for d in db)
    assert found == [(0.6538907, 1), (0.828647, 1), (0.8476881, 2)], found


def su4_22_model():
    """SU(4) [2,2]: Lambda_0 = diag(1, -1, 1, -1); Lambda_+ is a real 2 x 2 block and the vacua are the orthogonal ones."""
    def gl(i, j):
        E = np.zeros((4, 4), complex)
        E[i, j] = 1.0
        return E
    return from_matrices(np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex), [gl(0, 1), gl(0, 3), gl(2, 1), gl(2, 3)], 0.5,
                         name="SU(4) [2,2]", residual=True, vac=np.array([1.0, 0.0, 0.0, 1.0]))


def test_chain_spec_on_a_model_with_a_circle_of_vacua():
    """From the vacuum 1 to -1 in SU(4) [2,2]: the Bartnik-McKinnon solution embedded twice, with index 4 there (two
    modes of the embedded solution and two transverse ones).  Indices 2 and 3 give nothing."""
    spec = cs.chain_spec(su4_22_model)
    rec = cs.find(spec, (0, 1), 4, seeds=range(2))
    assert rec is not None and abs(rec['M'] - BM[1]) < 2e-8 and rec['index'] == 4 and rec['residual'] < 1e-9
    assert np.max(np.abs(rec['ends'][0] + rec['ends'][1])) < 1e-4 and abs(abs(rec['ends'][0][0]) - 1.0) < 1e-4
    db = cs.search(cs.SerialPool(), spec, [(0, 1)], indices=lambda label: range(2, 5), seeds=2, rounds=0, log=_quiet)
    assert [(round(d['M'], 7), d['index']) for d in db] == [(0.828647, 4)]
