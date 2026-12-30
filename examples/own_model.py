"""A model from Lie data: SU(4) with Lambda_0 = diag(1, -1, 1, -1), whose vacua form circles.

    python examples/own_model.py        (a few seconds)

The four fields multiply the matrices E_12, E_14, E_32 and E_34, so Lambda_+ is a real 2 x 2 block B and the potential
vanishes where B is orthogonal.  `from_matrices` works out the potential, the kinetic matrix, a vacuum, the mass unit and
the generators of the continuous symmetries.  Nothing about the symmetries has to be set by hand: the solver holds their
null vectors, so that the index counts only genuine negative modes."""
import numpy as np

from eym_index_solver import System, check_model, from_matrices, kink_profile, uniform_mesh


def E(i, j):
    M = np.zeros((4, 4), complex)
    M[i - 1, j - 1] = 1.0
    return M


Lambda_0 = np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex)
model = from_matrices(Lambda_0, [E(1, 2), E(1, 4), E(3, 2), E(3, 4)], k=0.5, vac=np.array([1.0, 0.0, 0.0, 1.0]),
                      name="SU(4) [2,2]", residual=True)
print(model.name, "with", model.m, "fields and", len(np.reshape(model.J, (-1, 4, 4))), "symmetry generators")
print("largest error in check_model:", f"{max(v for v in check_model(model).values()):.0e}")

# The SU(2) solution with one zero, put into both diagonal entries of B
mesh = uniform_mesh(-14.0, 22.0, 0.5, 8)
sy = System(model, mesh)
w = kink_profile(mesh.xi, [0.3])
start = sy.make_state(np.stack([w, 0 * w, 0 * w, w], 1))
st, ok = sy.newton(start)
assert ok
print(f"mass {sy.mass(st):.9f}, index {sy.index(st)}, residual below 1e-9: {sy.residual(st) < 1e-9}")
print("lowest eigenvalues, symmetry directions removed:", np.round(sy.spectrum(st, k=6, remove_symmetry=True), 4))
