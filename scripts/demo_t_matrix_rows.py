"""Demo: rows of the cross-L n(0) lensing modulation covariance of the TT lensing spectrum, from the reduced triangle
t_{L L' K} of qescov.t_matrix_tt.tMatrixTT.

At fixed L', one call gives t_{L L' K} for all L <= Lmax and all K, and the covariance of the normalized spectra

    Cov^mod(C_L, C_L') = MULTIPLICITY / ((2L + 1)(2L' + 1)) sum_K C^kk_K t_{L L' K}^2 / (R_L^2 R_L'^2),

kappa units, MULTIPLICITY = 2 (qescov.t_matrix_tt). The row of t is reused for the bottom panel, so the covariance
is built here from it rather than with cov_t_matrix_row. Top: each row as a correlation coefficient with the Gaussian
variance, diagonal in L, sigma^2_G,L = 2 (C^kk_L + 1 / R_L)^2 / (2L + 1) (n1 not included), for L >= 2; the marker is
at L = L'. Bottom: for the first L', the contributions of the lensing modes K to Cov^mod(C_L, C_L') at a few L,
C^kk_K t_{L L' K}^2, relative to their sum: only |L - L'| <= K <= L + L' with L + L' + K even contribute, and the
flattened triangles at the two edges of this range dominate.

A row to Lmax = 2000 costs about 1.4 s at L' = 100, 20 s at L' = 1000 and 37 s at L' = 2000 with the default parameters
(all cores); at large L' most of it is the 3j recursions of the sum over M.

Usage example:
    python scripts/demo_t_matrix_rows.py -Lps 30 100 300 1000 -Lmax 2000
"""
import argparse
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from qescov.t_matrix_tt import tMatrixTT, MULTIPLICITY

# Categorical slots of the dataviz reference palette, in fixed order
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']


def gaussian_variance(ttt: tMatrixTT, Lmax: int):
    """sigma^2_G,L = 2 (C^kk_L + N_L)^2 / (2L + 1), N_L = 1 / R_L, for 1 <= L <= Lmax (zero at L = 0)"""
    Ls = np.arange(Lmax + 1, dtype=float)
    R = ttt.response()[:Lmax + 1]
    variance = np.zeros(Lmax + 1)
    variance[1:] = 2. * (ttt.cl_kk[1:Lmax + 1] + 1. / R[1:]) ** 2 / (2. * Ls[1:] + 1.)
    return variance


def main():
    parser = argparse.ArgumentParser(description='Rows of the cross-L lensing modulation covariance of the TT spectrum')
    parser.add_argument('-nlev_t', dest='nlev_t', type=float, default=5., help='temperature noise in muK-arcmin')
    parser.add_argument('-beam', dest='beam_fwhm', type=float, default=1., help='beam FWHM in arcmin')
    parser.add_argument('-lmin_ivf', dest='lmin_ivf', type=int, default=500, help='minimum CMB multipole in the QE')
    parser.add_argument('-lmax_ivf', dest='lmax_ivf', type=int, default=3500, help='maximum CMB multipole in the QE')
    parser.add_argument('-lmax_qlm', dest='lmax_qlm', type=int, default=None,
                        help='largest K of the lensing modes (default: 2 lmax_ivf, where t vanishes)')
    parser.add_argument('-Lmax', dest='Lmax', type=int, default=2000, help='largest L of the rows')
    parser.add_argument('-Lps', dest='Lps', type=int, nargs='+', default=[30, 100, 300, 1000],
                        help='the fixed L\' of the rows (at most 8)')
    parser.add_argument('-nthreads', dest='nthreads', type=int, default=0, help='threads of the transforms (0: all)')
    args = parser.parse_args()
    if args.lmax_qlm is None:
        args.lmax_qlm = 2 * args.lmax_ivf
    Lps = [Lp for Lp in args.Lps if 1 <= Lp <= args.Lmax][:len(COLORS)]

    ttt = tMatrixTT(nlev_t=args.nlev_t, beam_fwhm=args.beam_fwhm, lmin_ivf=args.lmin_ivf, lmax_ivf=args.lmax_ivf,
                    lmax_qlm=args.lmax_qlm)
    R = ttt.response()
    sigma2 = gaussian_variance(ttt, args.Lmax)
    Ls = np.arange(2, args.Lmax + 1)  # L = 1 (no shear response) is left out of the plot

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 7.5), gridspec_kw={'height_ratios': [3, 2]})
    first_t = None
    for Lp, color in zip(Lps, COLORS):
        start = time.time()
        t = ttt.t_matrix_row(Lp, Lmax=args.Lmax, nthreads=args.nthreads)
        Ls_all = np.arange(args.Lmax + 1, dtype=float)
        cov = MULTIPLICITY * (t ** 2 @ ttt.cl_kk) / ((2. * Ls_all + 1.) * (2. * Lp + 1.))  # as cov_t_matrix_row
        cov[1:] /= R[1:args.Lmax + 1] ** 2 * R[Lp] ** 2
        correlation = cov[2:] / np.sqrt(sigma2[2:] * sigma2[Lp])
        print('row at L\' = %d: %.1f s, Cov^mod(C_L\', C_L\') / sigma^2_G,L\' = %.2e' % (
            Lp, time.time() - start, cov[Lp] / sigma2[Lp]))
        top.plot(Ls, correlation, color=color, lw=2, label=r"$L' = %d$" % Lp)
        top.plot([Lp], [correlation[Lp - 2]], marker='o', ms=8, color=color, markeredgecolor='white',
                 markeredgewidth=1.5)
        if first_t is None:
            first_t, first_Lp = t, Lp

    # Contributions of the lensing modes K, for the first row, at a few L
    Ks = np.arange(ttt.lmax_qlm + 1)
    for L, color in zip([first_Lp // 2, first_Lp, 2 * first_Lp, 5 * first_Lp], COLORS):
        if not 1 <= L <= args.Lmax:
            continue
        terms = ttt.cl_kk * first_t[L] ** 2
        bottom.plot(Ks[terms > 0], terms[terms > 0] / np.sum(terms), color=color, lw=1.5, marker='.', ms=3,
                    label=r'$L = %d$' % L)

    top.set_ylabel(r"$\mathrm{Cov}^{\rm mod}(C_L, C_{L'}) \,/\, \sqrt{\sigma^2_{G,L}\,\sigma^2_{G,L'}}$")
    top.set_xlabel(r'$L$')
    top.set_xscale('log')
    top.legend(frameon=False, title='row at fixed', alignment='left', fontsize=9)
    top.set_title('Cross-$L$ $n^{(0)}$ lensing modulation of the TT lensing spectrum (marker: $L = L^\\prime$)\n'
                  + '%.0f $\\mu$K-arcmin, %.0f\' beam, $\\ell \\in [%d, %d]$, normalized QE' % (
                      args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf))
    bottom.set_ylabel(r"$C^{\kappa\kappa}_K t^2_{LL'K} \,/\, \sum_K C^{\kappa\kappa}_K t^2_{LL'K}$")
    bottom.set_xlabel(r"$K$  (row $L' = %d$)" % first_Lp)
    bottom.set_xscale('log')
    bottom.legend(frameon=False, fontsize=9)
    for axis in (top, bottom):
        axis.axhline(0., color='0.6', lw=0.8)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 't_matrix_demo')
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.abspath(os.path.join(output_dir, 't_matrix_rows_nlev%.1f_beam%.1f_lmin%d_lmax%d_Lmax%d.png' % (
        args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf, args.Lmax)))
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('saved ' + filename)


if __name__ == '__main__':
    main()
