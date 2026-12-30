"""One common way to draw a soliton: Yang-Mills fields above, metric functions below, on the same logarithmic radius axis.

Metric functions:  ds^2 = -N S^2 dt^2 + dr^2 / N + r^2 dOmega^2,  N = 1 - 2 m(r) / r.  All three curves
N, S and m(r)/M tend to 1 for an asymptotically flat solution, and N and S' tell whether the centre is regular (N = 1, S flat).

Radius range.  `settled` finds the radii outside which every curve stays within `tol` (1%) of its limit at the centre and at
infinity.  `decades` rounds outwards to whole powers of ten and adds at least one further decade on each side, so that the reader
sees the curves being flat and does not have to take it on trust.

Yang-Mills fields are drawn in their original normalisation, not scaled to 1:
    SU(N) principal   w_j = sqrt(j (N - j)) u_j,  vacuum values +- sqrt(j (N - j))
    SO(5) [3,1,1]     (w_1, w_3) with w_2 = 0, vacuum values +- 1
Faint dotted lines mark the limits.

The conversions of fields to their original normalisation are model-specific and left to the caller.  The module uses the
Matplotlib backend that is set; for scripts without a display set MPLBACKEND=Agg.
"""
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

from .observables import schwarzschild
from .system import System

FIELD = ['#257de0', '#f47230', '#00b894']
METRIC = {'N': '#191919', 'S': '#6a4ce2', 'm': '#008a17'}
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
STYLE = {'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
         'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
         'grid.linewidth': 0.6, 'axes.axisbelow': True, 'lines.linewidth': 1.7, 'figure.facecolor': 'white', 'savefig.dpi': 170}


def profile(model, mesh, w, st=None, unit=1.0, points=9000):
    """Curves of one solution on a fine grid.  `unit` converts radius and mass (limit 1 in the solver) to the wanted units."""
    if st is None:
        st = System(model, mesh).make_state(w)
    r, N, lapse = schwarzschild(mesh, st)
    x = np.linspace(mesh.edges[0], mesh.edges[-1], points)
    phi = mesh.interp(st.phi, x)
    s = mesh.interp(np.sqrt(N), x)                                               # smoother than N where N is tiny
    S = mesh.interp(st.chi, x) / phi / s
    R = np.exp(x) * phi ** 2
    M = System(model, mesh).mass(st)
    # m = r (1 - N) / 2 loses all digits at large r, so the density is integrated: dm/dr = W / r^2, hence dm/dxi = W sqrt(N) / r
    w, dw = mesh.interp(st.w, x), mesh.interp(st.w, x, derivative=True)
    W = np.sum(model.g * dw ** 2, axis=1) + model.pot(w)[0]
    f = W * s / R
    m = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])
    assert abs(m[-1] / M - 1.0) < 1e-3, (m[-1], M)
    return dict(xi=x, rho=np.exp(x) * unit, r=R * unit, N=s ** 2, S=S, m=m / m[-1], M=M * unit, w=w, dw=dw)



def settled(P, axis='r', tol=0.01, keys=('ym', 'X')):
    """(inner, outer) radius beyond which all curves stay within tol of their limits (relative to the size of the fields)."""
    lo, hi = np.inf, 0.0
    curves = [(P['N'], 1.0, 1.0), (P['S'], P['S'][0], None), (P['S'], None, 1.0), (P['m'], None, 1.0)]
    for k in keys:
        if k in P:
            size = np.max(np.abs(P[k]))
            curves += [(c / size, c[0] / size, c[-1] / size) for c in P[k].T]
    for c, a, b in curves:
        if a is not None:
            bad = np.abs(c - a) > tol * max(abs(a), 1e-12) if c is P['S'] else np.abs(c - a) > tol
            if bad.any():
                lo = min(lo, P[axis][np.argmax(bad)])
        if b is not None:
            bad = np.abs(c - b) > tol
            if bad.any():
                hi = max(hi, P[axis][len(bad) - 1 - np.argmax(bad[::-1])])
    return lo, hi


def decades(profiles, axis='r', extra=1.0, tol=0.01):
    """Whole decades that contain the settled radii of all the profiles with at least `extra` decades to spare."""
    s = np.array([settled(P, axis, tol) for P in profiles])
    a, b = np.floor(np.log10(s[:, 0].min()) - extra), np.ceil(np.log10(s[:, 1].max()) + extra)
    a = max(a, np.ceil(np.log10(max(P[axis][0] for P in profiles))))             # never beyond the computed mesh
    b = min(b, np.floor(np.log10(min(P[axis][-1] for P in profiles))))
    return 10.0 ** a, 10.0 ** b


def log_axis(ax, lim, every=2):
    """A grid line for every decade and a label for every second one; every 2nd and 4th beyond 12 decades, 10th and 20th beyond 40."""
    ax.set_xscale('log')
    ax.set_xlim(*lim)
    n = int(round(np.log10(lim[1] / lim[0])))
    e0 = int(round(np.log10(lim[0])))
    grid, every = (1, every) if n <= 12 else (2, 4) if n <= 40 else (10, 20)
    ax.xaxis.set_major_locator(FixedLocator([10.0 ** e for e in range(e0, e0 + n + 1) if e % grid == 0]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'$10^{{{int(round(np.log10(v)))}}}$' if int(round(np.log10(v))) % every == 0 else ''))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10) if n <= 9 else (1.0,), numticks=99))
    ax.xaxis.set_minor_formatter(NullFormatter())


def draw_fields(ax, P, axis='r', key='ym'):
    """Plot the columns of P[key] against P[axis] on `ax`, with dotted lines at their end values and a line at zero;
    four 'ym' fields in two colours and two dash styles; 'ym' curves labelled from P['labels']."""
    x, F = P[axis], P[key]
    four = key == 'ym' and F.shape[1] == 4
    for k in range(F.shape[1]):
        col, ls = (FIELD[k % 2], ('-', (0, (5, 2)))[k // 2]) if four else (FIELD[k], '-')
        same = [j for j in range(k) if np.max(np.abs(F[:, j] - F[:, k])) < 1e-6 * np.max(np.abs(F))]
        ax.plot(x, F[:, k], color=col, ls=(0, (4, 4)) if same and not four else ls, label=P['labels'][k] if key == 'ym' else None)
        for v in (F[0, k], F[-1, k]):
            ax.axhline(v, color=MUTED, lw=0.7, ls=(0, (1, 3)), zorder=1)
    ax.axhline(0, color=MUTED, lw=0.7, zorder=1)


def draw_metric(ax, P, axis='r'):
    """Plot N, S and m(r)/M of the profile P against P[axis] on `ax`, with a dotted line at 1, the values of S(0) and
    min N in the lower right corner, and the y range -0.04 to 1.08."""
    ax.plot(P[axis], P['N'], color=METRIC['N'], label=P.get('Nlabel', '$N$'))
    ax.plot(P[axis], P['S'], color=METRIC['S'], label='$S$')
    ax.plot(P[axis], P['m'], color=METRIC['m'], label='$m(r)/M$')
    ax.axhline(1, color=MUTED, lw=0.7, ls=(0, (1, 3)), zorder=1)
    sci = lambda v: f'{v:#.2g}' if v >= 1e-3 else '%s{\\times}10^{%d}' % tuple(f(x) for f, x in zip((str, int), f'{v:.1e}'.split('e')))
    nmin = P.get('Nlabel', '$N$').strip('$')
    nmin = f'N_{{\\min}}' if nmin == 'N' else f'\\min\\,{nmin}'
    ax.text(0.985, 0.07, f"$S(0) = {sci(P['S'][0])}$\n${nmin} = {sci(P['N'].min())}$", transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8, color=MUTED, linespacing=1.35)
    ax.set_ylim(-0.04, 1.08)
    ax.set_yticks([0, 0.5, 1])


def legend_handles(P, name):
    """Legend handles for the `gallery` row `name`: N, S and m(r)/M for 'metric', the invariants (P['Xlabels']) for
    'X', otherwise the fields labelled by P['labels']."""
    if name == 'metric':
        return [Line2D([], [], color=METRIC[k], label=t) for k, t in (('N', P.get('Nlabel', '$N$')), ('S', '$S$'), ('m', '$m(r)/M$'))]
    if name == 'X':
        return [Line2D([], [], color=FIELD[k], label=t) for k, t in enumerate(P.get('Xlabels', ['$X_1$', '$X_2$', '$X_3$']))]
    if len(P['labels']) == 4:
        return [Line2D([], [], color=FIELD[k % 2], ls=('-', (0, (4, 1.6)))[k // 2], label=t) for k, t in enumerate(P['labels'])]
    return [Line2D([], [], color=FIELD[k], label=t) for k, t in enumerate(P['labels'])]


def gallery(profiles, titles, file, axis='r', rows=('ym', 'metric'), ncol=None, lim=None, width=9.6, extra=1.0):
    """Columns of solutions.  rows: 'ym' original fields, 'X' invariants, 'angle' direction of (w1, w2), 'metric'.
    A profile with an entry 'beyond' gets a light grey band from that radius outwards (beyond the last grid point).

    With more solutions than `ncol` the block of rows is repeated underneath.  All panels share the radius range, unless
    `axis` is a list ('r' areal or 'rho' isotropic radius, one per column), when each column gets its own."""
    with plt.rc_context(STYLE):
        return _gallery(profiles, titles, file, axis, rows, ncol, lim, width, extra)


def _gallery(profiles, titles, file, axis, rows, ncol, lim, width, extra):
    n, nrow = len(profiles), len(rows)
    ncol = ncol or n
    nblock = int(np.ceil(n / ncol))
    axes = [axis] * n if isinstance(axis, str) else list(axis)
    lims = [lim or decades(profiles, axis, extra)] * n if isinstance(axis, str) else [decades([P], a, extra) for P, a in zip(profiles, axes)]
    h = {'ym': 1.9, 'X': 1.7, 'angle': 0.95, 'metric': 1.35}
    ylab = {'ym': 'Yang–Mills fields', 'X': 'invariants', 'angle': 'angle of\n$(w_1,w_2)$ [°]', 'metric': 'metric'}
    fig, axs = plt.subplots(nblock * nrow, ncol, squeeze=False, layout='constrained', height_ratios=[h[k] for k in rows] * nblock,
                            figsize=(width, nblock * (sum(h[k] for k in rows) + 0.7)))
    for b in range(nblock):
        for k, name in enumerate(rows):
            line = axs[b * nrow + k]
            for c, ax in enumerate(line):
                i = b * ncol + c
                if i >= n:
                    ax.axis('off')
                    continue
                P, x = profiles[i], axes[i]
                if name in ('ym', 'X'):
                    draw_fields(ax, P, x, name)
                elif name == 'metric':
                    draw_metric(ax, P, x)
                else:
                    ang = np.unwrap(np.arctan2(P['ym'][:, 1], P['ym'][:, 0]))
                    ax.plot(P[x], np.degrees(ang - ang[0]), color=INK)
                log_axis(ax, lims[i])
                if 'beyond' in P:                                                # no grid points out there: an interpolation only
                    ax.axvspan(P['beyond'], lims[i][1], color='#f3f3f3', lw=0, zorder=0)
                if c == 0:
                    ax.set_ylabel(ylab[name])
                if k == 0:
                    ax.set_title(titles[i], fontsize=9, loc='left')
                if k == nrow - 1:
                    ax.set_xlabel('areal radius $r$' if x == 'r' else 'isotropic radius $\\rho$')
                else:
                    ax.tick_params(labelbottom=False)
            shown = [ax for c, ax in enumerate(line) if b * ncol + c < n]
            if name != 'angle':                                                  # one scale per row, except for the angle
                y = [ax.get_ylim() for ax in shown]
                for c, ax in enumerate(shown):
                    ax.set_ylim(min(v[0] for v in y), max(v[1] for v in y))
                    if c:
                        ax.tick_params(labelleft=False)
                if b == 0:
                    shown[-1].legend(handles=legend_handles(profiles[0], name), frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5),
                                     fontsize=9, handlelength=1.7, borderaxespad=0.3)
    fig.savefig(file)
    plt.close(fig)
    return [tuple(float(f'{v:.0e}') for v in q) for q in (lims[:1] if isinstance(axis, str) else lims)]
