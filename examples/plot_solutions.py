"""Two solutions of SU(3), drawn with `eym_index_solver.plotting`.

    python examples/plot_solutions.py [file.png]          (a few seconds; needs Matplotlib)

Fields above, metric functions below, against the areal radius.  The fields are drawn in the normalisation of the
literature, w_j = sqrt(j (3 - j)) u_j."""
import sys

import numpy as np

from eym_index_solver import System, kink_profile, sun_principal, uniform_mesh
from eym_index_solver.plotting import gallery, profile

model = sun_principal(3)
mesh = uniform_mesh(-14.0, 22.0, 0.5, 8)
sy = System(model, mesh)
curves, titles = [], []
for zeros_1, zeros_2, index in (([0.3], [], 1), ([-0.7], [1.3], 2)):
    start = sy.make_state(np.stack([kink_profile(mesh.xi, zeros_1), kink_profile(mesh.xi, zeros_2)], 1))
    st, ok, _ = sy.ef_search(start, index)
    assert ok and sy.index(st) == index
    P = profile(model, mesh, st.w, st, unit=model.mass_unit)
    P['ym'], P['labels'] = np.sqrt(2.0) * P['w'], ['$w_1$', '$w_2$']
    curves.append(P)
    titles.append(f"{len(zeros_1)} and {len(zeros_2)} zeros,  index {index},  $M$ = {sy.mass(st) * model.mass_unit:.6f}")
file = sys.argv[1] if len(sys.argv) > 1 else "su3_solutions.png"
gallery(curves, titles, file)
print("wrote", file)
