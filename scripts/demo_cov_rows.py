"""Demo: rows of the connected covariance terms of the TT lensing spectrum, side by side, at a few fixed L'.

For the spectrum of the normalized QE, after RD-N0 (kappa units), the terms computed by qescov are:

    - the n-like (alternating) ring at orders 0, 1, 2 in the lensing, nMatrixTT.cov_n_matrix_row:
        2 n_LL' [1, 2(x + y), x^2 + y^2] / ((2L + 1)(2L' + 1) R_L^2 R_L'^2);
    - the adjacent ring at order 2, from mMatrixTT.cov_m_matrices (RD-N0 removes its orders 0 and 1):
        8 m_LL' x y / ((2L + 1)(2L' + 1) R_L^2 R_L'^2);
    - the first-order cross-L n(0) lensing modulation, tMatrixTT.cov_t_matrix_row:
        2 sum_K C^kk_K t_LL'K^2 / ((2L + 1)(2L' + 1) R_L^2 R_L'^2),

with x = R_L C^kk_L, y = R_L' C^kk_L'. One panel per L', each term as a correlation coefficient with the Gaussian
variance, sigma^2_G,L = 2 (C^kk_L + 1 / R_L)^2 / (2L + 1), against L; the black curve is their sum. These are the
terms implemented so far, not the full connected covariance.

The n and t rows use lmax_qlm = 2 lmax_ivf (the modulation sums K up to L + L'); the m-ring uses the full matrix to
Lmax. With the defaults (L' = 100 and 1000, Lmax = 2000), about a minute on 18 cores.

Usage example:
    python scripts/demo_cov_rows.py -Lps 100 1000 -Lmax 2000
"""
import argparse
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from qescov import mMatrixTT, tMatrixTT

# Categorical slots of the dataviz reference palette, in fixed order
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']


def gaussian_variance(response: np.ndarray, cl_kk: np.ndarray, Lmax: int):
    """sigma^2_G,L = 2 (C^kk_L + 1 / R_L)^2 / (2L + 1) for 1 <= L <= Lmax (zero at L = 0)"""
    Ls = np.arange(Lmax + 1, dtype=float)
    variance = np.zeros(Lmax + 1)
    variance[1:] = 2. * (cl_kk[1:Lmax + 1] + 1. / response[1:Lmax + 1]) ** 2 / (2. * Ls[1:] + 1.)
    return variance


def covariance_rows(ttt: tMatrixTT, adjacent_order2: np.ndarray, Lp: int, Lmax: int, nthreads: int):
    """The terms of the module docstring at fixed L', for 0 <= L <= Lmax, as a dict label -> row"""
    n_ring = ttt.cov_n_matrix_row(Lp, nthreads=nthreads)
    rows = {
        'n-ring, order 0': n_ring[0][:Lmax + 1],
        'n-ring, order 1': n_ring[1][:Lmax + 1],
        'n-ring, order 2': n_ring[2][:Lmax + 1],
        'adjacent ring, order 2': adjacent_order2[:, Lp],
        'cross-$L$ modulation': ttt.cov_t_matrix_row(Lp, Lmax=Lmax, nthreads=nthreads),
    }
    return rows


def main():
    parser = argparse.ArgumentParser(description='Rows of the connected covariance terms of the TT lensing spectrum')
    parser.add_argument('-nlev_t', dest='nlev_t', type=float, default=5., help='temperature noise in muK-arcmin')
    parser.add_argument('-beam', dest='beam_fwhm', type=float, default=1., help='beam FWHM in arcmin')
    parser.add_argument('-lmin_ivf', dest='lmin_ivf', type=int, default=500, help='minimum CMB multipole in the QE')
    parser.add_argument('-lmax_ivf', dest='lmax_ivf', type=int, default=3500, help='maximum CMB multipole in the QE')
    parser.add_argument('-Lmax', dest='Lmax', type=int, default=2000, help='largest L of the rows')
    parser.add_argument('-Lps', dest='Lps', type=int, nargs='+', default=[100, 1000], help='the fixed L\' (one panel each)')
    parser.add_argument('-nthreads', dest='nthreads', type=int, default=0, help='threads of the transforms (0: all)')
    args = parser.parse_args()
    Lps = [Lp for Lp in args.Lps if 2 <= Lp <= args.Lmax]
    settings = dict(nlev_t=args.nlev_t, beam_fwhm=args.beam_fwhm, lmin_ivf=args.lmin_ivf, lmax_ivf=args.lmax_ivf)

    start = time.time()
    mtt = mMatrixTT(lmax_qlm=args.Lmax, **settings)
    adjacent_order2 = mtt.cov_m_matrices()[2]
    print('adjacent ring, all L, L\' <= %d: %.1f s' % (args.Lmax, time.time() - start))
    ttt = tMatrixTT(lmax_qlm=2 * args.lmax_ivf, **settings)
    sigma2 = gaussian_variance(ttt.response(), ttt.cl_kk, args.Lmax)
    Ls = np.arange(2, args.Lmax + 1)  # L = 1 (no shear response) is left out

    fig, axes = plt.subplots(len(Lps), 1, figsize=(7.5, 3.6 * len(Lps)), squeeze=False)
    for axis, Lp in zip(axes[:, 0], Lps):
        start = time.time()
        rows = covariance_rows(ttt, adjacent_order2, Lp, args.Lmax, args.nthreads)
        print('rows at L\' = %d: %.1f s' % (Lp, time.time() - start))
        normalization = np.sqrt(sigma2[2:] * sigma2[Lp])
        total = sum(row[2:] for row in rows.values()) / normalization
        for (label, row), color in zip(rows.items(), COLORS):
            correlation = row[2:] / normalization
            positive = correlation > 0.  # log axis: the terms are positive here, but keep the plot safe
            axis.plot(Ls[positive], correlation[positive], color=color, lw=1.5, label=label)
        axis.plot(Ls, total, color='black', lw=2, label='sum')
        axis.axvline(Lp, color='0.6', lw=0.8, ls=':')
        axis.set_xscale('log')
        axis.set_yscale('log')
        axis.set_ylabel(r"$\mathrm{Cov}(C_L, C_{L'}) / \sqrt{\sigma^2_{G,L}\sigma^2_{G,L'}}$")
        axis.set_title(r"$L' = %d$  ($x' = \mathcal{R}_{L'} C^{\kappa\kappa}_{L'} = %.2f$)" % (
            Lp, ttt.response()[Lp] * ttt.cl_kk[Lp]), fontsize=10)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(alpha=0.25, lw=0.5)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    axes[-1, 0].set_xlabel(r'$L$')
    fig.suptitle('Connected covariance terms of the TT lensing spectrum, after RD-$N^{(0)}$ (dotted: $L = L^\\prime$)\n'
                 + '%.0f $\\mu$K-arcmin, %.0f\' beam, $\\ell \\in [%d, %d]$, normalized QE' % (
                     args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf), fontsize=10)
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'cov_rows_demo')
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.abspath(os.path.join(output_dir, 'cov_rows_nlev%.1f_beam%.1f_lmin%d_lmax%d_Lmax%d.png' % (
        args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf, args.Lmax)))
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('saved ' + filename)


if __name__ == '__main__':
    main()
