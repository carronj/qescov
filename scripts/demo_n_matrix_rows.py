"""Demo: rows of the n1 (alternating-ring) matrix n_{LL'} of the TT lensing QE, from qescov.n_matrix_tt.nMatrixTT.

Each row is n_{LL'} for all L at one fixed L'. It is plotted normalized like the covariances of the normalized QE
spectrum,

    n_{LL'} / ((2L + 1) (2L' + 1) R_L R_L'),

with R_L the QE response (N0 = 1 / R_L), kappa units. This is symmetric in L <-> L'. The marker on each curve is at
L = L'. n_{LL'} is nonzero up to L = 2 lmax_ivf, the default lmax_qlm. A row costs about 0.5 s at L' = 30 and 16 s
at L' = 2000 with the default parameters (all cores).

Usage example:
    python scripts/demo_n_matrix_rows.py -Lps 30 100 300 1000 2000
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


def normalized_row(ntt: nMatrixTT, row: np.ndarray, Lp: int):
    """n_{LL'} / ((2L + 1) (2L' + 1) R_L R_L') for 1 <= L <= lmax_qlm"""
    Ls = np.arange(1, ntt.lmax_qlm + 1)
    response = ntt.response()
    return row[1:] / ((2. * Ls + 1.) * (2. * Lp + 1.) * response[1:] * response[Lp])


def main():
    parser = argparse.ArgumentParser(description='Rows of the n1 matrix of the TT lensing QE')
    parser.add_argument('-nlev_t', dest='nlev_t', type=float, default=5., help='temperature noise in muK-arcmin')
    parser.add_argument('-beam', dest='beam_fwhm', type=float, default=1., help='beam FWHM in arcmin')
    parser.add_argument('-lmin_ivf', dest='lmin_ivf', type=int, default=500, help='minimum CMB multipole in the QE')
    parser.add_argument('-lmax_ivf', dest='lmax_ivf', type=int, default=3500, help='maximum CMB multipole in the QE')
    parser.add_argument('-lmax_qlm', dest='lmax_qlm', type=int, default=None,
                        help='maximum lensing multipole L of the rows (default: 2 lmax_ivf, where n_{LL\'} vanishes)')
    parser.add_argument('-Lps', dest='Lps', type=int, nargs='+', default=[30, 100, 300, 1000, 2000],
                        help='the fixed L\' of the rows (at most 8)')
    parser.add_argument('-nthreads', dest='nthreads', type=int, default=0, help='threads of the transforms (0: all)')
    args = parser.parse_args()
    if args.lmax_qlm is None:
        args.lmax_qlm = 2 * args.lmax_ivf
    Lps = [Lp for Lp in args.Lps if 1 <= Lp <= args.lmax_qlm][:len(COLORS)]

    ntt = nMatrixTT(nlev_t=args.nlev_t, beam_fwhm=args.beam_fwhm, lmin_ivf=args.lmin_ivf, lmax_ivf=args.lmax_ivf,
                    lmax_qlm=args.lmax_qlm)
    Ls = np.arange(1, args.lmax_qlm + 1)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for Lp, color in zip(Lps, COLORS):
        start = time.time()
        row = normalized_row(ntt, ntt.n_matrix_row(Lp, nthreads=args.nthreads), Lp)
        print('row at L\' = %d: %.1f s' % (Lp, time.time() - start))
        ax.plot(Ls, row, color=color, lw=2, label=r"$L' = %d$" % Lp)
        ax.plot([Lp], [row[Lp - 1]], marker='o', ms=8, color=color, markeredgecolor='white', markeredgewidth=1.5)

    ax.set_xscale('log')
    ax.set_xlabel(r'$L$')
    ax.set_ylabel(r"$n_{LL'} \,/\, [(2L+1)(2L'+1)\,\mathcal{R}_L \mathcal{R}_{L'}]$")
    ax.axhline(0., color='0.6', lw=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, title='row at fixed', alignment='left')
    ax.set_title('TT n1-ring matrix rows (marker: $L = L\'$)\n'
                 + '%.0f $\\mu$K-arcmin, %.0f\' beam, $\\ell \\in [%d, %d]$' % (
                     args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf))

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'n_matrix_demo')
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.abspath(os.path.join(output_dir, 'n_matrix_rows_nlev%.1f_beam%.1f_lmin%d_lmax%d_Lmax%d.png' % (
        args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf, args.lmax_qlm)))
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('saved ' + filename)


if __name__ == '__main__':
    main()
