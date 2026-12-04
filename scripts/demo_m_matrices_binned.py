"""Demo: the adjacent-ring covariance of TT lensing bandpowers at orders 0, 1 and 2 in the lensing.

Bandpowers average the normalized QE spectrum with inverse Gaussian-variance weights in logarithmic bins,

    C_b = sum_{L in b} w_L C_L / sum_{L in b} w_L,      w_L = 1 / sigma^2_L,      sigma^2_L = 2 (C^kk_L + N_L)^2 / (2L + 1),

with N_L = 1 / R_L. Their Gaussian variance is sigma^2_b = 1 / sum_{L in b} w_L. Computes cov0, cov1, cov2 with
qescov.m_matrix_tt.mMatrixTT.cov_m_matrices_binned (no unbinned matrix needed) and plots each relative to the
Gaussian variance, Cov^(k)(C_b, C_b') / sqrt(sigma^2_b sigma^2_b').

This ratio measures the size of each adjacent-ring term against the Gaussian variance alone. It is not a correlation
coefficient and can exceed 1: that would need the total covariance on the diagonal, which also contains the n-like
(alternating) ring and n1 (the n_LL' matrix, not computed here), and survives RD-N0.

RD-N0 removes orders 0 and 1. A few seconds for the default parameters.

Usage example:
    python scripts/demo_m_matrices_binned.py -lmin_ivf 500 -lmax_ivf 3500 -lmax_qlm 3500 -nbins 20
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


def log_bin_edges(Lmin: int, lmax_qlm: int, nbins: int):
    """Integer edges, logarithmically spaced from Lmin to lmax_qlm + 1 (duplicates at low L removed)"""
    return np.unique(np.int_(np.round(np.geomspace(Lmin, lmax_qlm + 1, nbins + 1))))


def inverse_variance_binning(edges: np.ndarray, variance: np.ndarray):
    """Bin weights binning[b, L] = w_L / sum_{L' in b} w_L', w_L = 1 / variance_L, for edges[b] <= L < edges[b + 1]"""
    binning = np.zeros((edges.size - 1, variance.size))
    for ib, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        weights = 1. / variance[low:high]
        binning[ib, low:high] = weights / weights.sum()
    return binning


def plot_ratios_to_gaussian(ratios, edges: np.ndarray, title: str, filename: str):
    """One panel per order, bins drawn at their L-range on log axes, log color scale (all coefficients positive)"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, ratio, order_title in zip(axes, ratios, ORDER_TITLES):
        mesh = ax.pcolormesh(edges, edges, ratio, norm=LogNorm(vmin=ratio.max() * 1e-4,
                                                                     vmax=ratio.max()))
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_aspect('equal')
        ax.set_title(order_title)
        ax.set_xlabel(r'$L$')
        ax.set_ylabel(r"$L'$")
        fig.colorbar(mesh, ax=ax, shrink=0.85)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('saved ' + filename)


def main():
    parser = argparse.ArgumentParser(description='Binned adjacent-ring covariances of the TT lensing bandpowers')
    parser.add_argument('-nlev_t', dest='nlev_t', type=float, default=5., help='temperature noise in muK-arcmin')
    parser.add_argument('-beam', dest='beam_fwhm', type=float, default=1., help='beam FWHM in arcmin')
    parser.add_argument('-lmin_ivf', dest='lmin_ivf', type=int, default=500, help='minimum CMB multipole in the QE')
    parser.add_argument('-lmax_ivf', dest='lmax_ivf', type=int, default=3500, help='maximum CMB multipole in the QE')
    parser.add_argument('-lmax_qlm', dest='lmax_qlm', type=int, default=3500, help='maximum lensing multipole L')
    parser.add_argument('-nbins', dest='nbins', type=int, default=20, help='number of logarithmic bins')
    parser.add_argument('-Lmin', dest='Lmin', type=int, default=2, help='lower edge of the first bin')
    args = parser.parse_args()

    mtt = mMatrixTT(nlev_t=args.nlev_t, beam_fwhm=args.beam_fwhm, lmin_ivf=args.lmin_ivf, lmax_ivf=args.lmax_ivf,
                    lmax_qlm=args.lmax_qlm)
    variance = gaussian_variance(mtt)
    edges = log_bin_edges(args.Lmin, args.lmax_qlm, args.nbins)
    binning = inverse_variance_binning(edges, variance)
    binned_variance = binning ** 2 @ variance  # = 1 / sum_{L in b} w_L for inverse-variance weights

    start = time.time()
    covs = mtt.cov_m_matrices_binned(binning)
    print('cov_m_matrices_binned, %d bins: %.1f s' % (edges.size - 1, time.time() - start))

    inverse_sigma = 1. / np.sqrt(binned_variance)
    ratios = [cov * np.outer(inverse_sigma, inverse_sigma) for cov in covs]
    for order, ratio in enumerate(ratios):
        b, bp = np.unravel_index(np.argmax(ratio), ratio.shape)
        print('order %d: max ratio to Gaussian %.2e between bins L in [%d, %d) and [%d, %d)' % (
            order, ratio.max(), edges[b], edges[b + 1], edges[bp], edges[bp + 1]))

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'm_matrix_demo')
    os.makedirs(output_dir, exist_ok=True)
    tag = 'nlev%.1f_beam%.1f_lmin%d_lmax%d_Lmax%d_log%d_ivw' % (args.nlev_t, args.beam_fwhm, args.lmin_ivf,
                                                                args.lmax_ivf, args.lmax_qlm, edges.size - 1)
    title = ('TT adjacent ring, %d log bins, inverse-variance weighted, relative to the Gaussian variance (not a correlation)\n' % (edges.size - 1)
             + r'Cov$^{(k)}(\hat C_b, \hat C_{b^\prime}) / \sqrt{\sigma^2_b \sigma^2_{b^\prime}}$'
             + '  (%.0f $\\mu$K-arcmin, %.0f\' beam, $\\ell \\in [%d, %d]$)' % (args.nlev_t, args.beam_fwhm,
                                                                               args.lmin_ivf, args.lmax_ivf))
    plot_ratios_to_gaussian(ratios, edges, title, os.path.join(output_dir, 'cov_m_binned_' + tag + '.png'))


if __name__ == '__main__':
    main()
