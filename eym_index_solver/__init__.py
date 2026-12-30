"""eym_index_solver: static, spherically symmetric Einstein Yang-Mills solutions of any model, with their exact Morse index.

The model is the only input (model.py).  Main objects, re-exported here:

    model          Model, quadratic_in_x, sum_of_squares, check_model, InconsistentSliceWarning
    gauge_models   su2_model, sun_principal, so5_model
    lie            from_matrices, principal, simple_root_gram (models from Lie data), slice_defect
    charts         pullback_model, restrict, lift, face_defect
    mesh           Mesh, uniform_mesh, mesh_for, graded_mesh, refine, refine_near, widen, transfer
    system         State, solve_metric, System (Newton, eigenvector following, index, spectrum, mass, residual, pin)
    continuation   Branch, follow, resolve_jumps, index_changes, locate_null, switch_branch
    observables    zeros, zero_positions, phase_turns, schwarzschild, n_min, origin_coefficients, limit_mass,
                   mass_defect, kink_profile

Imported by name: inertia (the block LDL^T sweep), pin (how the null vectors of a continuous symmetry are removed: the
penalty at node 0 and its complement), search (multi-start searches for any model through a SearchSpec,
the Abelian search, the signed count), spectra (the transverse, chiral and spin-l blocks of a lifted
solution), bordered (constraints with multipliers: amplitude scans, a true gauge slice, the constrained index),
landscape (graph search), halfwaves (half-wave moves, closure), catalogue (the released format), plotting
(Matplotlib).
"""
from .charts import face_defect, lift, pullback_model, restrict
from .continuation import Branch, follow, index_changes, locate_null, resolve_jumps, switch_branch
from .gauge_models import so5_model, su2_model, sun_principal
from .lie import from_matrices, principal, simple_root_gram, slice_defect
from .mesh import Mesh, graded_mesh, mesh_for, refine, refine_near, transfer, uniform_mesh, widen
from .model import InconsistentSliceWarning, Model, check_model, quadratic_in_x, sum_of_squares
from .observables import (kink_profile, limit_mass, mass_defect, n_min, origin_coefficients, phase_turns, schwarzschild,
                          zero_positions, zeros)
from .system import State, System, solve_metric

__version__ = "1.0.0rc1"

__all__ = ["Branch", "check_model", "face_defect", "follow", "from_matrices",
           "graded_mesh", "InconsistentSliceWarning", "index_changes", "kink_profile",
           "lift", "limit_mass", "locate_null", "mass_defect", "Mesh", "mesh_for", "Model", "n_min",
           "origin_coefficients", "phase_turns", "principal", "pullback_model", "quadratic_in_x", "refine",
           "refine_near", "resolve_jumps", "restrict", "schwarzschild", "simple_root_gram", "slice_defect",
           "so5_model", "solve_metric", "State", "su2_model", "sum_of_squares",
           "sun_principal", "switch_branch", "System", "transfer", "uniform_mesh", "widen", "zero_positions",
           "zeros"]
