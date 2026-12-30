"""All solutions found in three node classes of SU(3), the signed count, and an independent check of the masses.

    python examples/su3_search.py       (about ten seconds, on 4 processes)

1. Search.  Random start profiles are sent to saddles of each index; from every solution found, steps along its lowest
   modes look for further ones.
2. Signed count.  In a class with node numbers (n1, n2) the sum of (-1)^index over the solutions should be (-1)^(n1 + n2).
   A different sum says that a solution is missing.  The right sum does not prove that the list is complete.
3. Check.  `crosscheck.collocation` solves the equations of Kleihaus, Kunz, Sood and Wirschins (1998) by collocation, in
   other variables and without any code of the solver.  Run the script from the repository, where that folder is."""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from eym_index_solver import Mesh, State, schwarzschild, sun_principal
from eym_index_solver import search

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosscheck.collocation import collocate_sun                                                         # noqa: E402

CLASSES = [(1, 0), (1, 1), (2, 1)]


def main():
    model = sun_principal(3)
    with Pool(4) as pool:
        found = search.search(pool, search.abelian_spec(sun_principal, (3,)), CLASSES, seeds=3, rounds=1)
    print("\n nodes   index   M (literature units)   by collocation   difference")
    for d in sorted((d for d in found if d['nodes'] in CLASSES), key=lambda d: d['M']):
        r, N, _ = schwarzschild(Mesh(d['edges'], d['p']), State(d['phi'], d['chi'], d['w']))
        x = r * model.mass_unit                                       # the radius in the units of the literature
        use = np.concatenate([[True], np.diff(x) > 0]) & (x > 1e-4)
        mass = d['M'] * model.mass_unit
        other = collocate_sun(3, x[use], d['w'][use], N[use])[0]
        print(f"{d['nodes']}   {d['index']:3d}      {mass:.8f}            {other:.8f}      {abs(mass - other):.0e}")
    print()
    for n in CLASSES:
        print(f"class {n}: signed count {search.signed_count(found, n):+d}, expected {(-1) ** sum(n):+d}")


if __name__ == "__main__":
    main()
