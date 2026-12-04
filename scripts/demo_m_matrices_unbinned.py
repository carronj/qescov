"""Demo: the adjacent-ring covariance of the TT lensing spectrum at orders 0, 1 and 2 in the lensing, unbinned.

Computes cov0, cov1, cov2 with qescov.m_matrix_tt.mMatrixTT and plots each relative to the Gaussian variance of the
normalized QE spectrum, sigma^2_L = 2 (C^kk_L + N_L)^2 / (2L + 1), N_L = 1 / R_L:

    Cov^(k)(C_L, C_L') / sqrt(sigma^2_L sigma^2_L').

This ratio measures the size of each adjacent-ring term against the Gaussian variance alone. It is not a correlation
coefficient and can exceed 1: that would need the total covariance on the diagonal, which also contains the n-like
(alternating) ring and n1 (the n_LL' matrix, not computed here), and survives RD-N0.

RD-N0 removes orders 0 and 1. About 75 s for the default parameters.

Usage example:
    python scripts/demo_m_matrices_unbinned.py -lmin_ivf 500 -lmax_ivf 3500 -lmax_qlm 3500
"""
import argparse
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from qescov.m_matrix_tt import mMatrixTT

ORDER_TITLES = ['Order 0 (removed by RD-N0)', 'Order 1 (removed by RD-N0)', 'Order 2']


def gaussian_variance(mtt: mMatrixTT):
    """2 (C^kk_L + N_L)^2 / (2L + 1) for the normalized QE spectrum, N_L = 1 / R_L; zero at L = 0"""
    Ls = np.arange(mtt.lmax_qlm + 1)
    response = mtt.response()
    variance = np.zeros(mtt.lmax_qlm + 1)
    variance[1:] = 2. * (mtt.cl_kk[1:] + 1. / response[1:]) ** 2 / (2. * Ls[1:] + 1.)
    return variance


def plot_ratios_to_gaussian(ratios, Lmin: int, lmax_qlm: int, title: str, filename: str):
    """One panel per order, log color scale (the coefficients are all positive)"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    extent = (Lmin - 0.5, lmax_qlm + 0.5, Lmin - 0.5, lmax_qlm + 0.5)
    for ax, ratio, order_title in zip(axes, ratios, ORDER_TITLES):
        block = ratio[Lmin:, Lmin:]
        image = ax.imshow(block, origin='lower', extent=extent, norm=LogNorm(vmin=block.max() * 1e-4, vmax=block.max()))
        ax.set_title(order_title)
        ax.set_xlabel(r'$L$')
        ax.set_ylabel(r"$L'$")
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('saved ' + filename)


def main():
    parser = argparse.ArgumentParser(description='Unbinned adjacent-ring covariances of the TT lensing spectrum')
    parser.add_argument('-nlev_t', dest='nlev_t', type=float, default=5., help='temperature noise in muK-arcmin')
    parser.add_argument('-beam', dest='beam_fwhm', type=float, default=1., help='beam FWHM in arcmin')
    parser.add_argument('-lmin_ivf', dest='lmin_ivf', type=int, default=500, help='minimum CMB multipole in the QE')
    parser.add_argument('-lmax_ivf', dest='lmax_ivf', type=int, default=3500, help='maximum CMB multipole in the QE')
    parser.add_argument('-lmax_qlm', dest='lmax_qlm', type=int, default=3500, help='maximum lensing multipole L')
    parser.add_argument('-Lmin', dest='Lmin', type=int, default=2, help='smallest L shown')
    args = parser.parse_args()

    mtt = mMatrixTT(nlev_t=args.nlev_t, beam_fwhm=args.beam_fwhm, lmin_ivf=args.lmin_ivf, lmax_ivf=args.lmax_ivf,
                    lmax_qlm=args.lmax_qlm)
    start = time.time()
    covs = mtt.cov_m_matrices()
    print('cov_m_matrices: %.1f s' % (time.time() - start))

    sigma = np.sqrt(gaussian_variance(mtt))
    inverse_sigma = np.divide(1., sigma, out=np.zeros_like(sigma), where=sigma > 0)
    ratios = [cov * np.outer(inverse_sigma, inverse_sigma) for cov in covs]
    for order, ratio in enumerate(ratios):
        block = ratio[args.Lmin:, args.Lmin:]
        L, Lp = np.unravel_index(np.argmax(block), block.shape)
        print('order %d: max ratio to Gaussian %.2e at (L, L\') = (%d, %d)' % (order, block.max(), L + args.Lmin, Lp + args.Lmin))

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'm_matrix_demo')
    os.makedirs(output_dir, exist_ok=True)
    tag = 'nlev%.1f_beam%.1f_lmin%d_lmax%d_Lmax%d' % (args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf,
                                                      args.lmax_qlm)
    title = ('TT adjacent ring, unbinned, relative to the Gaussian variance (not a correlation)\n'
             + r'Cov$^{(k)}(\hat C_L, \hat C_{L^\prime}) / \sqrt{\sigma^2_L \sigma^2_{L^\prime}}$'
             + '  (%.0f $\\mu$K-arcmin, %.0f\' beam, $\\ell \\in [%d, %d]$)' % (args.nlev_t, args.beam_fwhm,
                                                                               args.lmin_ivf, args.lmax_ivf))
    plot_ratios_to_gaussian(ratios, args.Lmin, args.lmax_qlm, title,
                      os.path.join(output_dir, 'cov_m_unbinned_' + tag + '.png'))


if __name__ == '__main__':
    main()
