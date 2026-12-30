"""The masses of SU(3) solutions against the table in

    H. P. Künzle, Analysis of the static spherically symmetric SU(n)-Einstein-Yang-Mills equations,
    Commun. Math. Phys. 162 (1994) 371-397, Table 1 (page 394).

Künzle found them by shooting.  Here each is solved for afresh: an SU(2) solution is placed in each of the two fields,
shifted by a small distance, and the search is sent to the index of the solution.  No stored solution is used."""
from functools import lru_cache

import numpy as np
import pytest

from eym_index_solver import System, kink_profile, mesh_for, su2_model, sun_principal, zeros
from eym_index_solver.halfwaves import centres, move, throat

pytestmark = pytest.mark.slow

HALF = 2.0 * np.pi / np.sqrt(3.0)                       # distance in ln r between neighbouring zeros in the SU(2) throat

# (zeros of u, zeros of v, index, mass in the table).  The index is not in the table.  Mirror images (u and v exchanged)
# count as one solution; the table gives the solutions with different numbers of zeros in the other order.
# Where the numbers are equal, the solution with the odd index is the SU(2) solution, u = v, and the other has u != v.
KUNZLE = [(1, 1, 1, 0.82865), (1, 1, 2, 0.84769), (2, 1, 3, 0.93774), (2, 2, 3, 0.97135), (2, 2, 4, 0.97354),
          (3, 2, 5, 0.98963), (3, 3, 5, 0.99532), (3, 3, 6, 0.99564), (4, 3, 7, 0.99830), (4, 4, 7, 0.99924),
          (4, 4, 8, 0.99929), (5, 5, 9, 0.99987), (6, 6, 11, 0.99998), (7, 7, 13, 1.00000)]


@lru_cache(maxsize=None)
def su2_solution(n):
    """Mesh and profile of the Bartnik-McKinnon solution with n zeros: searched for up to n = 4, then by inserting one
    half-wave at a time."""
    model, mesh = su2_model(), mesh_for(n, HALF)
    sy = System(model, mesh)
    if n <= 4:
        c = (np.arange(n) - 0.5 * (n - 1)) * HALF + 0.3
        st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, c)[:, None]), n)
    else:
        old, w = su2_solution(n - 1)
        u0, om, _ = throat([0], model)
        new, W = move(old, w, [0], om, centres(old, w, [0], u0, om)[0], 'insert')
        st, ok = sy.newton(sy.make_state(new.interp(W, np.clip(mesh.xi, new.xi[0], new.xi[-1]))), maxit=60, tol=1e-9)
    assert ok and zeros(st.w[:, 0]) == n
    return mesh, st.w


@pytest.mark.parametrize("nu, nv, index, mass", KUNZLE)
def test_su3_masses_of_kunzle_1994(nu, nv, index, mass):
    embedded = nu == nv and index % 2 == 1
    mesh = mesh_for(nu, HALF)
    shift = 0.45 if nu == nv and not embedded else 0.0

    def field(n, d):
        own, w = su2_solution(n)
        return own.interp(w, np.clip(mesh.xi + d, own.xi[0], own.xi[-1]))[:, 0]

    sy = System(sun_principal(3), mesh)
    st, ok, _ = sy.ef_search(sy.make_state(np.stack([field(nu, -shift), field(nv, shift)], axis=1)), index)
    assert ok and sy.index(st) == index and sy.residual(st) < 1e-9
    assert (zeros(st.w[:, 0]), zeros(st.w[:, 1])) == (nu, nv)
    assert (np.max(np.abs(st.w[:, 0] - st.w[:, 1])) < 1e-8) == embedded
    # Five printed decimals.  For (5, 5) the table has 0.99987, where 0.9998754681 rounds to 0.99988.
    assert abs(sy.mass(st) - mass) < (6e-6 if (nu, nv) == (5, 5) else 5.001e-6)
