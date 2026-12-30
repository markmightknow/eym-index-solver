# eym-index-solver

A Python library that computes particle-like (static, spherically symmetric, asymptotically flat) solutions of the Einstein Yang-Mills equations for any gauge group and any consistent set of real fields, and gives the exact Morse index of each: the number of independent directions in which its mass decreases.

- **Any model.** Start from SU(N) or SO(5), or give the matrices of your own model; the potential, a vacuum and the continuous symmetries are worked out for you.
- **Solutions of a chosen index.** You ask for a saddle with *k* negative modes. There is no shooting and no parameter to tune.
- **An index without eigenvalues.** The count comes from an exact factorisation of the Newton matrix, so it cannot miss a mode of the discrete problem.
- **Tools around it.** Searches with a test for missing solutions, continuation in a parameter with bifurcations, towers with many zeros, mass defects far below rounding error, spectra.

```python
import numpy as np
from eym_index_solver import System, kink_profile, su2_model, uniform_mesh

mesh = uniform_mesh(-14, 22, 0.5, 8)                      # ln(rho) from -14 to 22
sy = System(su2_model(), mesh)
start = sy.make_state(kink_profile(mesh.xi, [0.3])[:, None])
st, ok, _ = sy.ef_search(start, 1)                        # a saddle of index 1
print(sy.mass(st), sy.index(st))                          # 0.828646982..., 1: the first Bartnik-McKinnon solution
```

## Installation

Python 3.11 or later, NumPy and SciPy; Matplotlib only for figures.

```
git clone https://github.com/markmightknow/eym-index-solver
cd eym-index-solver
python -m pip install ".[figures]"
```

## Documentation

The documentation is at <https://markmightknow.github.io/eym-index-solver/>. Its sources are here:

- [Getting started](docs/getting-started.md): from the first solution to a model of your own, in about ten minutes.
- [Concepts](docs/concepts.md): the equations, the units, and what the index counts.
- [Examples](docs/examples.md): five short scripts in [examples/](examples/).
- [Accuracy and limits](docs/accuracy.md): what has been checked, and what the code does not prove.

The API pages are generated from the docstrings. To build the site yourself: `python -m pip install ".[docs]"`, then `python -m mkdocs serve`.

## Tests

```
python -m pip install ".[test]"
python -m pytest                # unit tests, one to two minutes
python -m pytest -m slow        # whole problems and the example scripts, a few minutes
```

[crosscheck/](crosscheck/) holds independent algorithms (collocation of the equations in other variables, a dense factorisation). They share no code with the solver and are used by the tests.

## Status

This is a release candidate. The library accompanies the article *Computing particle-like solutions of the Einstein Yang-Mills equations with prescribed Morse index* by Mark Fisher ([doi:10.5281/zenodo.25778039](https://doi.org/10.5281/zenodo.25778039)), whose scripts and catalogues of solutions are published separately ([doi:10.5281/zenodo.25778041](https://doi.org/10.5281/zenodo.25778041)). The code was written with the help of AI assistants, under the author's direction.

Reports of errors are welcome as GitHub issues. [CITATION.cff](CITATION.cff) says how to cite the library. Licence: [MIT](LICENSE).
