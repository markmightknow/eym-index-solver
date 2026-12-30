"""New models from old: smooth charts, linear faces, and the lift of a solution back to the bigger model.

    pullback_model(base, chart)   the model in coordinates q with u = Phi(q); gives a field-dependent kinetic matrix G(q)
    restrict(base, E)             the model on the linear face w = E q
    face_defect(base, E)          how far that face is from invariant under the equations of the base model
    lift(q, E)                    a profile on the face as a profile of the bigger model
"""
from __future__ import annotations

import warnings

import numpy as np

from .model import InconsistentSliceWarning, Model


def pullback_model(base, chart, chart_inv=None, vac=None, name=None):
    """Pull back `base` along a smooth coordinate diffeomorphism u = Phi(q).

    `chart(q)` takes q of shape (..., m) and returns (u, Ju, Hu, Tu) with
        Ju[..., i, a]       = du_i / dq_a,
        Hu[..., i, a, b]    = d^2 u_i / (dq_a dq_b),
        Tu[..., i, a, b, c] = d^3 u_i / (dq_a dq_b dq_c).
    """
    if vac is None:
        vac = np.asarray(chart_inv(base.vac), float) if chart_inv is not None else base.vac.copy()
    else:
        vac = np.asarray(vac, float)

    def pot(q):
        u, Ju, Hu, _ = chart(q)
        Vu, dVu, ddVu = base.pot(u)
        dVq = np.einsum('...i,...ia->...a', dVu, Ju)
        ddVq = np.einsum('...ij,...ia,...jb->...ab', ddVu, Ju, Ju) + np.einsum('...i,...iab->...ab', dVu, Hu)
        return Vu, dVq, ddVq

    def kin(q):
        u, Ju, Hu, Tu = chart(q)
        if base.kin is None:
            g = base.g
            gJ = g[..., :, None] * Ju
            gH = g[..., :, None, None] * Hu
            Gq = np.einsum('...ia,...ib->...ab', gJ, Ju)
            dGq = (np.einsum('...iac,...ib->...cab', gH, Ju)
                   + np.einsum('...ia,...ibc->...cab', gJ, Hu))
            ddGq = (np.einsum('...i,...iacd,...ib->...cdab', g, Tu, Ju)
                    + np.einsum('...iac,...ibd->...cdab', gH, Hu)
                    + np.einsum('...iad,...ibc->...cdab', gH, Hu)
                    + np.einsum('...ia,...ibcd->...cdab', gJ, Tu))
            return Gq, dGq, ddGq
        Gu, dGu, ddGu = base.kin(u)
        Gu_c = np.einsum('...kij,...kc->...cij', dGu, Ju)
        Gu_cd = (np.einsum('...klij,...kc,...ld->...cdij', ddGu, Ju, Ju)
                 + np.einsum('...kij,...kcd->...cdij', dGu, Hu))
        Gq = np.einsum('...ij,...ia,...jb->...ab', Gu, Ju, Ju)
        dGq = (np.einsum('...cij,...ia,...jb->...cab', Gu_c, Ju, Ju)
               + np.einsum('...ij,...iac,...jb->...cab', Gu, Hu, Ju)
               + np.einsum('...ij,...ia,...jbc->...cab', Gu, Ju, Hu))
        ddGq = (np.einsum('...cdij,...ia,...jb->...cdab', Gu_cd, Ju, Ju)
                + np.einsum('...cij,...iad,...jb->...cdab', Gu_c, Hu, Ju)
                + np.einsum('...cij,...ia,...jbd->...cdab', Gu_c, Ju, Hu)
                + np.einsum('...dij,...iac,...jb->...cdab', Gu_c, Hu, Ju)
                + np.einsum('...dij,...ia,...jbc->...cdab', Gu_c, Ju, Hu)
                + np.einsum('...ij,...iacd,...jb->...cdab', Gu, Tu, Ju)
                + np.einsum('...ij,...iac,...jbd->...cdab', Gu, Hu, Hu)
                + np.einsum('...ij,...iad,...jbc->...cdab', Gu, Hu, Hu)
                + np.einsum('...ij,...ia,...jbcd->...cdab', Gu, Ju, Tu))
        return Gq, dGq, ddGq

    Jq = None
    if base.J is not None:
        def Jq(q_ref):
            # Pull back the gauge-fixing 1-form l(du) = t_u . du along du = Ju dq: l_q(dq) = (Ju^T t_u) . dq.
            # This keeps l_q(J_u^-1 t_u) = |t_u|^2 > 0 and makes the node-0 pin quadratic form strictly chart-invariant.
            u_ref, Ju_ref = chart(q_ref)[:2]
            tu = np.asarray(base.J(u_ref) if callable(base.J) else (base.J @ u_ref), float)
            return Ju_ref.T @ tu if tu.ndim == 1 else tu @ Ju_ref

    g_vac = np.maximum(np.diagonal(kin(vac)[0]), 1e-12)
    info = dict(base.info, base_name=base.name, chart_inv=chart_inv)
    for key in ('face', 'face_step'):                    # they describe the fields of `base`, not the coordinates q
        info.pop(key, None)
    return Model(name or f"{base.name} (pullback)", g_vac, pot, vac, mass_unit=base.mass_unit, J=Jq, info=info, kin=kin)


def face_defect(base, E, points=8, seed=0):
    """How far the linear face w = E q is from invariant under the equations of `base`, as a dict of relative errors,
    both 0 when solutions on the face solve the equations of `base`:

        gradient   the part of G^-1 dV normal to the face, relative to G^-1 dV
        geodesic   the same for the velocity terms of a field-dependent kinetic matrix,
                   G^-1 (dG_ab/dw_c v_c v_b - (1/2) dG_bc/dw_a v_b v_c), with v on the face (0 for a constant G)

    over `points` random points q in [-1.5, 1.5]^k and random velocities.  Points where `base` is not finite or its
    kinetic matrix is singular are skipped.  If all are, nothing was tested and both numbers are NaN: this happens for a
    face that lies in the edge of a curved chart.  The test is relative to `base`: it says nothing about whether `base`
    is itself a consistent slice of a bigger model (`lie.slice_defect`)."""
    E = np.asarray(E, float)
    m, k = E.shape
    rng = np.random.default_rng(seed)
    out, tested = dict(gradient=0.0, geodesic=0.0), 0

    def normal_part(a):
        size = float(np.linalg.norm(a))
        if not np.isfinite(size) or size == 0.0:
            return 0.0
        return float(np.linalg.norm(a - E @ np.linalg.lstsq(E, a, rcond=None)[0])) / size

    for _ in range(points):
        w, v = E @ rng.uniform(-1.5, 1.5, k), E @ rng.uniform(-1.0, 1.0, k)
        with np.errstate(all='ignore'):
            dV = base.pot(w)[1]
            if base.kin is None:
                G, dG = np.diag(np.asarray(base.g, float)), None
            else:
                G, dG, _ = (np.asarray(x, float) for x in base.kin(w))
            if not (np.all(np.isfinite(dV)) and np.all(np.isfinite(G))) or np.linalg.cond(G) > 1e12:
                continue                                           # outside the chart of `base`, or on its edge
            tested += 1
            out['gradient'] = max(out['gradient'], normal_part(np.linalg.solve(G, dV)))
            if dG is not None and np.all(np.isfinite(dG)) and np.any(dG):
                force = np.einsum('cab,c,b->a', dG, v, v) - 0.5 * np.einsum('abc,b,c->a', dG, v, v)
                out['geodesic'] = max(out['geodesic'], normal_part(np.linalg.solve(G, force)))
    return out if tested else dict(gradient=float('nan'), geodesic=float('nan'))


def _inherited(J, E, tol=1e-10):
    """The generators on the face w = E q induced by the constant generators J of the bigger model, as matrices on q
    (E J_face = J E); those that act as zero on the face are left out.  One generator is returned as a (k, k) matrix,
    several as a stack, none as None.

    Where every generator maps the face into itself they are taken one by one, with their scale (the face w = q gives
    back J).  Otherwise the combinations sum_k c_k J_k that do so are found, and returned orthonormalised."""
    Js = np.asarray(J, float)
    Js = Js if Js.ndim == 3 else Js[None]
    Ep = np.linalg.pinv(E)
    size = max(float(np.max(np.abs(Js))), 1e-300)
    off = np.stack([((np.eye(len(E)) - E @ Ep) @ Jk @ E).ravel() for Jk in Js], axis=1)       # (m k, number of J)
    if np.max(np.abs(off)) <= tol * size:
        faces = [Ep @ Jk @ E for Jk in Js]
    else:
        _, s, Vh = np.linalg.svd(off, full_matrices=True)
        faces = [Ep @ np.einsum('k,kab->ab', c, Js) @ E for c in Vh[int(np.sum(s > tol * size)):]]
    faces = [Jf for Jf in faces if np.max(np.abs(Jf)) > tol * size]
    if not faces:
        return None
    out = np.stack(faces)
    flat = out.reshape(len(out), -1)
    if np.linalg.matrix_rank(flat, tol=tol * size) < len(out):          # dependent on the face: an orthonormal basis
        _, s, Vh = np.linalg.svd(flat, full_matrices=False)
        out = Vh[s > tol * s[0]].reshape(-1, E.shape[1], E.shape[1])
    return out[0] if len(out) == 1 else out


def restrict(base, E, vac=None, name=None, J=None, face_check="warn"):
    """The model on the linear face w = E q (E of shape (m, k), full column rank): fields q, potential V(E q), kinetic
    matrix E^T G E.

    Solutions on the face solve the equations of `base` only if the face is invariant (for example the fixed set of a
    symmetry); `lift` maps them back.
    vac: the vacuum on the face; by default the vacuum of `base`, which must then lie on the face.  A given `vac` must
    be a zero of V (ValueError otherwise).
    J: the symmetry generators on the face.  By default (None) they are inherited from constant generators of `base`:
    the combinations that map the face into itself, as matrices on q (none if the face is fixed point by point, or if
    the generators of `base` are given by a function, as for a pullback).  Give matrices to set them, or False for none.
    face_check: what to do when the face is not invariant (`face_defect` above 1e-9) or could not be tested (NaN): "warn"
    (an InconsistentSliceWarning), "raise" (a ValueError) or "off".  The defect is kept in `info['face_defect']`.
    info['face'] maps the fields q to those of the first model that is not itself a face (for a face of a face, the
    product of the two matrices), so that `lift(q, model.info['face'])` is a profile of that model; info['face_step']
    is E, the map to `base`."""
    E = np.asarray(E, float)
    m, k = E.shape
    if m != base.m:
        raise ValueError(f"E has {m} rows for a model of {base.m} fields")
    if np.linalg.matrix_rank(E) < k:
        raise ValueError("E does not have full column rank: the kinetic matrix on the face would be singular")
    if J is None:
        J = None if base.J is None or callable(base.J) else _inherited(base.J, E)
    elif J is False:
        J = None
    total = np.asarray(base.info['face'], float) @ E if base.info.get('face') is not None else E
    first = base.info.get('base_name', base.name) if base.info.get('face') is not None else base.name
    defect = None
    if face_check != "off":
        defect = face_defect(base, E)
        if not max(defect.values()) <= 1e-9:                        # above the tolerance, or NaN
            what = ("could not be tested (the kinetic matrix or potential derivative of the base model was singular or "
                    "non-finite at every sample point)"
                    if np.isnan(defect['gradient']) else
                    f"is not invariant ({', '.join(f'{k_} {v:.1e}' for k_, v in defect.items())})")
            text = f"{base.name}: the face {what}; solutions on it need not solve the equations of the base model"
            if face_check == "raise":
                raise ValueError(text)
            warnings.warn(text, InconsistentSliceWarning, stacklevel=2)
    if vac is None:
        vac = np.linalg.lstsq(E, np.asarray(base.vac, float), rcond=None)[0]
        if np.max(np.abs(E @ vac - base.vac)) > 1e-12:
            raise ValueError("the vacuum of the base model is not on the face: give vac")
    vac = np.asarray(vac, float)
    if vac.shape != (k,) or not float(base.pot(E @ vac)[0]) <= 1e-20:
        raise ValueError(f"vac is not a vacuum of the face: V = {float(base.pot(E @ vac)[0]):.2e}" if vac.shape == (k,)
                         else f"vac has shape {vac.shape} for a face of {k} fields")
    nm = name or f"{base.name} on a face"
    if base.kin is None:
        Gq = E.T @ (base.g[:, None] * E)
        if np.allclose(Gq, np.diag(np.diagonal(Gq)), rtol=0.0, atol=1e-14 * np.max(np.abs(Gq))):
            def pot(q):
                V, dV, ddV = base.pot(q @ E.T)
                return V, dV @ E, np.einsum('...ij,ia,jb->...ab', ddV, E, E)
            return Model(nm, np.diagonal(Gq).copy(), pot, vac, mass_unit=base.mass_unit, J=J,
                         info=dict(base.info, base_name=first, face=total, face_step=E, face_defect=defect))

    def chart(q):
        shape = np.shape(q)[:-1]
        return (np.asarray(q, float) @ E.T, np.broadcast_to(E, shape + (m, k)), np.zeros(shape + (m, k, k)),
                np.zeros(shape + (m, k, k, k)))
    mod = pullback_model(base, chart, vac=vac, name=nm)
    mod.J = J
    mod.info.update(base_name=first, face=total, face_step=E, face_defect=defect)
    return mod


def lift(q, E):
    """A profile q (shape (..., k)) on the face w = E q as a profile of the bigger model."""
    return np.asarray(q, float) @ np.asarray(E, float).T
