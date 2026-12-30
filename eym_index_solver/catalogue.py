"""The released catalogues: one JSON file with the numbers and one NPZ file with the fields, per model.

    catalogue_su<N>.json
        format, model, fields, units, mesh, mirror, solutions: [ {id, nodes, type, M, M_KKSW, index, residual, N_min,
        built_by, ...}, ... ]
    catalogue_su<N>_fields.npz
        for every solution id:  edges_<id> (element edges in xi = ln rho),  p_<id> (degree),  w_<id> (nodes x fields,
        the unit-origin fields u_j = w_j / sqrt(j (N - j))),  phi_<id>,  chi_<id> (conformal factor and lapse numerator)

The nodal values are those of the Gauss-Lobatto nodes of each element, element by element with shared end nodes, in the
order of `Mesh(edges, p).xi`; `state(...)` rebuilds the mesh and the state, so that `System(model, mesh)` evaluates the
mass, the residual and the index of a stored solution directly.
"""
import json
from pathlib import Path

import numpy as np

from .mesh import Mesh
from .system import State

FORMAT = "eym_index_solver catalogue, version 1"


def _plain(x):
    """NumPy scalars and arrays as the numbers and lists JSON knows."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"{type(x).__name__} cannot be written to a catalogue")


def write(stem, header, solutions, fields):
    """Write a catalogue: <stem>.json with the format, `header` and `solutions`, and <stem>_fields.npz with the edges,
    degree, w, phi and chi of every solution in `fields` (`fields[id] = (mesh, state)`).

    `.json` and `_fields.npz` are appended to the whole name of `stem`, dots included (run.v1 gives run.v1.json).  The
    keys 'format' and 'solutions' of `header` are ignored, so the document that `load` returned can be given back as
    the header.  NumPy numbers and arrays in the header and in the records are written as plain numbers and lists."""
    stem = Path(stem)
    arr = {}
    for i, (mesh, st) in fields.items():
        arr.update({f"edges_{i}": np.asarray(mesh.edges, float), f"p_{i}": np.int64(mesh.p), f"w_{i}": st.w,
                    f"phi_{i}": st.phi, f"chi_{i}": st.chi})
    doc = dict(format=FORMAT)
    doc.update({key: value for key, value in header.items() if key not in ('format', 'solutions')})
    doc['solutions'] = solutions
    (stem.parent / (stem.name + ".json")).write_bytes((json.dumps(doc, indent=1, default=_plain) + "\n").encode("utf-8"))
    np.savez_compressed(stem.parent / (stem.name + "_fields.npz"), **arr)


def load(stem):
    """(header with its solutions, the NPZ file of fields)."""
    stem = Path(stem)
    doc = json.loads((stem.parent / (stem.name + ".json")).read_text(encoding="utf-8"))
    return doc, np.load(stem.parent / (stem.name + "_fields.npz"))


def state(z, i):
    """(mesh, state) of solution `i` from the fields file."""
    mesh = Mesh(z[f"edges_{i}"], int(z[f"p_{i}"]))
    return mesh, State(z[f"phi_{i}"], z[f"chi_{i}"], z[f"w_{i}"])
