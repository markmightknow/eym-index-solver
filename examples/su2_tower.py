"""The SU(2) solutions of Bartnik and McKinnon with n = 1, ..., 12 zeros, each built from the one before.

    python examples/su2_tower.py        (about ten seconds)

For n = 1 to 4 a start profile with n zeros goes to a saddle of index n by eigenvector following.  From n = 4 on the
solution has a long throat in which w oscillates about 0 with a fixed wavelength in ln r, so that one more half-wave can be
cut in: `halfwaves.move` does it, and Newton's method takes the result to the solution with n + 1 zeros.

The masses crowd towards 1 so fast that 1 - M is soon below the rounding error of M.  `mass_defect` computes 1 - M as an
integral of positive terms and keeps its relative accuracy."""
import numpy as np

from eym_index_solver import System, kink_profile, mass_defect, mesh_for, su2_model, zeros
from eym_index_solver.halfwaves import centres, move, throat

model = su2_model()
u0, omega, _ = throat([0], model)              # the constant field of the throat and the frequency about it
half = np.pi / omega[0]                        # half a wavelength in ln r
print(f"half-wave in ln r: {half:.6f}\n\n n  index          M             1 - M")


def report(n, sy, st):
    assert zeros(st.w[:, 0]) == n and sy.residual(st) < 1e-9
    print(f"{n:2d}  {sy.index(st):4d}   {sy.mass(st):.12f}   {mass_defect(model, sy.mesh, st):.6e}")


for n in range(1, 5):
    mesh = mesh_for(n, half)
    sy = System(model, mesh)
    start = kink_profile(mesh.xi, (np.arange(n) - 0.5 * (n - 1)) * half + 0.3)[:, None]
    st, ok, _ = sy.ef_search(sy.make_state(start), n)
    assert ok
    report(n, sy, st)

while n < 12:
    longer, w = move(mesh, st.w, [0], omega, centres(mesh, st.w, [0], u0, omega)[0], 'insert')
    n, mesh = n + 1, mesh_for(n + 1, half)
    sy = System(model, mesh)
    start = longer.interp(w, np.clip(mesh.xi, longer.xi[0], longer.xi[-1]))
    st, ok = sy.newton(sy.make_state(start), maxit=60, tol=1e-9)
    assert ok
    report(n, sy, st)
