# Getting started

This page goes from the installation to a model of your own. The code blocks belong together: run them in order in one Python session. The outputs shown are the ones the code gives, and the tests of the library compare them.

## Install

You need Python 3.11 or later.

```sh
git clone https://github.com/markmightknow/eym-index-solver
cd eym-index-solver
python -m pip install ".[figures]"
```

## A first solution

A computation has three parts: a **model** (which gauge fields, and their potential), a **mesh** in the radius, and a **system** that joins the two and holds the solvers.

```python
import numpy as np
from eym_index_solver import System, kink_profile, su2_model, uniform_mesh, zeros

model = su2_model()                          # SU(2): one field w(r)
mesh = uniform_mesh(-14.0, 22.0, 0.5, 8)     # xi = ln(rho) from -14 to 22, elements of length 0.5, degree 8
sy = System(model, mesh)
```

The radius is used through its logarithm, so one mesh covers the core and the far field together.

Next comes a start profile. `kink_profile` takes a list of positions and returns a profile that changes sign at each of them. The field `w` always has shape (nodes, fields), here with a single field:

```python
w0 = kink_profile(mesh.xi, [0.3])[:, None]
start = sy.make_state(w0)                    # finds the metric that belongs to these fields
st, ok, steps = sy.ef_search(start, 1)       # go to a solution with index 1
print(ok, f"mass {sy.mass(st):.9f}, index {sy.index(st)}, zeros {zeros(st.w[:, 0])}")
```

```text
True mass 0.828646982, index 1, zeros 1
```

This is the first solution of Bartnik and McKinnon. The method is *eigenvector following*: a Newton iteration that goes uphill along the chosen number of modes and downhill along all others, so it ends at a saddle of the index you ask for.

!!! tip
    Always look at `ok`. If it is `False`, the search has stopped without a solution. Move the zeros of the start profile, or try another index.

## Is it a solution?

Three quick checks:

```python
print("equations solved:", sy.residual(st) < 1e-10)

finer = uniform_mesh(-14.0, 22.0, 0.4, 10)                      # another mesh
sy2 = System(model, finer)
st2, ok2 = sy2.newton(sy2.make_state(mesh.interp(st.w, finer.xi)))
print("same mass on a finer mesh:", ok2, abs(sy2.mass(st2) - sy.mass(st)) < 1e-10)

print("lowest eigenvalues:", np.round(sy.spectrum(st, k=2), 4))
```

```text
equations solved: True
same mass on a finer mesh: True True
lowest eigenvalues: [-0.9557  2.1494]
```

One eigenvalue is negative, in agreement with the index. `index` does not use eigenvalues: it counts them by a factorisation of the matrix, which is faster and cannot miss one.

## Several fields

Principal SU(3) has two fields. `sun_principal(N)` gives the model for any N, in fields scaled to 1 at the origin. We give both fields one zero. First the two zeros are at the same place and we ask for index 1; then they are apart and we ask for index 2:

```python
from eym_index_solver import sun_principal

sy = System(sun_principal(3), mesh)
for k, a, b in ((1, 0.3, 0.3), (2, -0.7, 1.3)):
    start = sy.make_state(np.stack([kink_profile(mesh.xi, [a]), kink_profile(mesh.xi, [b])], axis=1))
    st, ok, _ = sy.ef_search(start, k)
    nodes = [zeros(st.w[:, j]) for j in range(2)]
    print(ok, f"index {sy.index(st)}, zeros {nodes}, mass {sy.mass(st) * sy.model.mass_unit:.6f}")
```

```text
True index 1, zeros [1, 1], mass 1.657294
True index 2, zeros [1, 1], mass 1.695376
```

The same numbers of zeros, two different solutions: the numbers of zeros do not label a solution, and the index tells the two apart. The masses are multiplied by `model.mass_unit`, which converts them to the units of the literature (see [Concepts](concepts.md#units)).

To look for *all* solutions with given numbers of zeros, use the module [`search`](api/search.md); the example [`su3_search.py`](examples.md#searching-a-node-class) shows how.

## Your own model

A model of any gauge group follows from its Lie data: the diagonal matrix \(\Lambda_0\) that fixes the action of the rotation group, and one matrix for each real field. Here is SU(3) again, with the fields on the two simple root vectors:

```python
from eym_index_solver import check_model, from_matrices

Lambda_0 = np.diag([2.0, 0.0, -2.0]).astype(complex)
E12, E23 = np.zeros((2, 3, 3), complex)
E12[0, 1] = E23[1, 2] = 1.0

mine = from_matrices(Lambda_0, [E12, E23], k=1.0, scale=np.sqrt([2.0, 2.0]), name="my SU(3)")
print("vacuum:", np.round(np.abs(mine.vac), 6))
print("checks passed:", max(check_model(mine).values()) < 1e-8)

sy3 = System(mine, mesh)
again, ok = sy3.newton(sy3.make_state(st.w))
print(ok, abs(sy3.mass(again) - sy.mass(st)) < 1e-10)
```

```text
vacuum: [1. 1.]
checks passed: True
True True
```

`from_matrices` also tests that your fields form a consistent truncation, so that a solution of the model solves the full equations, and warns if they do not. `scale` only chooses the size of the fields; without it they multiply your matrices directly.

You can also write the potential yourself, as a function that returns its value, gradient and second derivatives; see [`Model`](api/model.md#model). Run `check_model` on it before anything else: it compares the derivatives with finite differences.

## Draw it

```python
from eym_index_solver.plotting import gallery, profile

P = profile(sy.model, mesh, st.w, st, unit=sy.model.mass_unit)
P['ym'], P['labels'] = np.sqrt(2.0) * P['w'], ['$w_1$', '$w_2$']     # the usual normalisation of the SU(3) fields
gallery([P], ["SU(3), index 2"], "su3.png", width=6.0)
```

This writes `su3.png`, with the fields above and the metric functions below. In a script on a machine without a display, set the environment variable `MPLBACKEND=Agg`.

## Common questions

**How far must the mesh reach?**
Solutions with more zeros extend further. `mesh_for(n, half)` gives a mesh for n zeros, where `half` is the distance in ln r between neighbouring zeros (3.6276 for SU(2)). Extend the outer end until the mass stops changing. At the inner end stay near −14 to −20: much deeper meshes lose accuracy at the centre, and the solver then warns.

**The search ends in another solution than I wanted.**
That is normal with several fields. Solutions with the same index compete, and the start profile decides. Change the positions of the zeros, or let `search` try many.

**Which index should I ask for?**
SU(2) with n zeros has index n. For several fields try 1, 2, and so on up to the total number of zeros and a little beyond.
