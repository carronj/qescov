"""Demo: rows of the n1 (alternating-ring) matrix n_{LL'} of the TT lensing QE, as contributions to the N1 bias,
from qescov.n_matrix_tt.nMatrixTT.

Since n_{LL'} is symmetric, the row computed at a fixed L gives n_{LL'} for all L', and the N1 bias of the normalized
QE at that L,

    N1_L = sum_L' n_{LL'} C^kk_L' / ((2L + 1) R_L^2),

with R_L the QE response (N0 = 1 / R_L), kappa units. Each row is plotted as the contribution of the lensing modes L'
to N1_L, per ln L' and relative to N1_L,

    L' n_{LL'} C^kk_L' / ((2L + 1) R_L^2 N1_L),

which integrates to 1 over ln L' for every L, and below as the cumulative fraction of N1_L from the modes up to L'.
The legend gives N1_L / C^kk_L; the marker on each curve is at L' = L. n_{LL'} is nonzero up to L' = 2 lmax_ivf, the
default lmax_qlm. A row costs about 0.5 s at L = 30 and 16 s at L = 2000 with the default parameters (all cores).

Usage example:
    python scripts/demo_n_matrix_rows.py -Ls 30 100 300 1000 2000
"""
import argparse
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from qescov.n_matrix_tt import nMatrixTT

# Categorical slots of the dataviz reference palette, in fixed order
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']


def n1_contributions(ntt: nMatrixTT, row: np.ndarray, L: int):
    """n_{LL'} C^kk_L' / ((2L + 1) R_L^2) for 0 <= L' <= lmax_qlm: the terms of N1_L (normalized QE, kappa units)"""
    return row * ntt.cl_kk[:ntt.lmax_qlm + 1] / ((2. * L + 1.) * ntt.response()[L] ** 2)


def main():
    parser = argparse.ArgumentParser(description='Rows of the n1 matrix of the TT lensing QE, as contributions to N1')
    parser.add_argument('-nlev_t', dest='nlev_t', type=float, default=5., help='temperature noise in muK-arcmin')
    parser.add_argument('-beam', dest='beam_fwhm', type=float, default=1., help='beam FWHM in arcmin')
    parser.add_argument('-lmin_ivf', dest='lmin_ivf', type=int, default=500, help='minimum CMB multipole in the QE')
    parser.add_argument('-lmax_ivf', dest='lmax_ivf', type=int, default=3500, help='maximum CMB multipole in the QE')
    parser.add_argument('-lmax_qlm', dest='lmax_qlm', type=int, default=None,
                        help='largest L\' of the rows (default: 2 lmax_ivf, where n_{LL\'} vanishes)')
    parser.add_argument('-Ls', dest='Ls', type=int, nargs='+', default=[30, 100, 300, 1000, 2000],
                        help='the fixed L of the rows, where N1 is evaluated (at most 8)')
    parser.add_argument('-nthreads', dest='nthreads', type=int, default=0, help='threads of the transforms (0: all)')
    args = parser.parse_args()
    if args.lmax_qlm is None:
        args.lmax_qlm = 2 * args.lmax_ivf
    Ls = [L for L in args.Ls if 1 <= L <= args.lmax_qlm][:len(COLORS)]

    ntt = nMatrixTT(nlev_t=args.nlev_t, beam_fwhm=args.beam_fwhm, lmin_ivf=args.lmin_ivf, lmax_ivf=args.lmax_ivf,
                    lmax_qlm=args.lmax_qlm)
    Lps = np.arange(1, args.lmax_qlm + 1)
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.5, 7.5), gridspec_kw={'height_ratios': [3, 2]})
    for L, color in zip(Ls, COLORS):
        start = time.time()
        terms = n1_contributions(ntt, ntt.n_matrix_row(L, nthreads=args.nthreads), L)[1:]
        n1 = np.sum(terms)
        print('row at L = %d: %.1f s, N1_L / C^kk_L = %.4f' % (L, time.time() - start, n1 / ntt.cl_kk[L]))
        per_log_Lp = Lps * terms / n1
        cumulative = np.cumsum(terms) / n1
        label = r'$L = %d$:  $N^{(1)}_L / C^{\kappa\kappa}_L = %.3f$' % (L, n1 / ntt.cl_kk[L])
        top.plot(Lps, per_log_Lp, color=color, lw=2, label=label)
        top.plot([L], [per_log_Lp[L - 1]], marker='o', ms=8, color=color, markeredgecolor='white', markeredgewidth=1.5)
        bottom.plot(Lps, cumulative, color=color, lw=2)
        bottom.plot([L], [cumulative[L - 1]], marker='o', ms=8, color=color, markeredgecolor='white',
                    markeredgewidth=1.5)

    top.set_ylabel(r"$L' \, n_{LL'} C^{\kappa\kappa}_{L'} \,/\, [(2L+1)\,\mathcal{R}^2_L\, N^{(1)}_L]$")
    top.legend(frameon=False, title='row at fixed', alignment='left', fontsize=9)
    top.set_title('Contributions of the lensing modes $L^\\prime$ to the TT N1 bias at $L$ (marker: $L^\\prime = L$)\n'
                  + '%.0f $\\mu$K-arcmin, %.0f\' beam, $\\ell \\in [%d, %d]$, normalized QE' % (
                      args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf))
    bottom.set_ylabel(r"fraction of $N^{(1)}_L$ from $\leq L'$")
    bottom.set_xlabel(r"$L'$")
    bottom.set_xscale('log')
    bottom.axhline(1., color='0.6', lw=0.8)
    for axis in (top, bottom):
        axis.axhline(0., color='0.6', lw=0.8)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(alpha=0.25, lw=0.5)

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'n_matrix_demo')
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.abspath(os.path.join(output_dir, 'n_matrix_rows_n1_nlev%.1f_beam%.1f_lmin%d_lmax%d_lqlm%d.png' % (
        args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf, args.lmax_qlm)))
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('saved ' + filename)


if __name__ == '__main__':
    main()
