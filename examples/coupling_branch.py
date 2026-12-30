"""Following a solution in a parameter: where the second SU(3) solution with one zero in each field comes from.

    python examples/coupling_branch.py  (a few seconds)

`sun_principal(3, s)` couples the two fields with strength s; s = 1 is SU(3), and at s = 0 only gravity couples them.  The
solution with u1 = u2 exists for every s.  On the way from s = 0 to s = 1 its index falls from 2 to 1, and at that point a
pair of solutions with u1 != u2 branches off.  Followed to s = 1 it is the second solution of SU(3) in this node class."""
import numpy as np

from eym_index_solver import Branch, System, index_changes, kink_profile, locate_null, sun_principal, switch_branch
from eym_index_solver import uniform_mesh

mesh = uniform_mesh(-10.0, 14.0, 0.5, 6)
family = lambda s: sun_principal(3, s)                                                                    # noqa: E731

sy = System(family(0.0), mesh)
st, ok = sy.newton(sy.make_state(np.repeat(kink_profile(mesh.xi, [0.3])[:, None], 2, axis=1)))
assert ok
branch = Branch(family, mesh, st.w, 0.0)
assert branch.run(0.2, ds=0.04, ds_max=0.06)
print("s and index along u1 = u2:", ", ".join(f"{p['lam']:.3f}: {p['index']}" for p in branch.pts))

i, = index_changes(branch)
odd = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]])             # the projection on fields that change sign when u1 <-> u2
s_star = locate_null(branch, i, odd, tol=1e-7)[0]
print(f"the index changes at s = {s_star:.6f}")

second = switch_branch(branch, i, odd)
assert second is not None and second.run(1.0, ds=0.05, ds_max=0.15)
end = second.pts[-1]
print(f"at s = 1: M = {end['M']:.6f}, index {end['index']}, largest |u1 - u2| = {np.max(np.abs(end['w'] @ [1, -1])):.3f}")
