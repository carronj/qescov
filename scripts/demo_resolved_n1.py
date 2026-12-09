"""Demo: the two parts of (2L + 1) J^phi_{Ll} = R_L C^kk_L A_L(l) + nu_L(l), the response of the lensed part of the
TT QE spectrum to the CMB power of one line, from qescov.n_matrix_tt.nMatrixTT (_resolved_signal_at and
_resolved_n1_at).

A_L(l) is the resolved response of mMatrixTT, nu_L(l) the n1 bias resolved in the CMB multipole l of one line of its
ring. Top: both parts against l at a few L, each L in units of the maximum of its signal part (solid: R_L C^kk_L
A_L(l); dashed: nu_L(l)). Bottom: their ratio, which is the same for the normalized and unnormalized QE; the dotted
lines are its average over l, N1_L / C^kk_L. A nu_L costs about 1.3 rows of n_{LL'}: 1 s at L = 30 and 13 s at
L = 1000 with the default parameters (18 cores).

Usage example:
    python scripts/demo_resolved_n1.py -Ls 30 100 300 1000 2000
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


def main():
    parser = argparse.ArgumentParser(description='Signal and n1 parts of J^phi_{Ll} for the TT lensing QE')
    parser.add_argument('-nlev_t', dest='nlev_t', type=float, default=5., help='temperature noise in muK-arcmin')
    parser.add_argument('-beam', dest='beam_fwhm', type=float, default=1., help='beam FWHM in arcmin')
    parser.add_argument('-lmin_ivf', dest='lmin_ivf', type=int, default=500, help='minimum CMB multipole in the QE')
    parser.add_argument('-lmax_ivf', dest='lmax_ivf', type=int, default=3500, help='maximum CMB multipole in the QE')
    parser.add_argument('-Ls', dest='Ls', type=int, nargs='+', default=[30, 100, 300, 1000, 2000],
                        help='the lensing multipoles L (at most 8)')
    parser.add_argument('-nthreads', dest='nthreads', type=int, default=0, help='threads of the transforms (0: all)')
    args = parser.parse_args()
    lmax_qlm = 2 * args.lmax_ivf  # the complete sum over K of the n1 ring
    Ls = [L for L in args.Ls if 1 <= L <= lmax_qlm][:len(COLORS)]

    ntt = nMatrixTT(nlev_t=args.nlev_t, beam_fwhm=args.beam_fwhm, lmin_ivf=args.lmin_ivf, lmax_ivf=args.lmax_ivf,
                      lmax_qlm=lmax_qlm)
    ells = np.arange(args.lmin_ivf, args.lmax_ivf + 1)
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.5, 7.5), gridspec_kw={'height_ratios': [3, 2]})
    for L, color in zip(Ls, COLORS):
        start = time.time()
        signal = ntt._resolved_signal_at(L)[args.lmin_ivf:]
        nu = ntt._resolved_n1_at(L, nthreads=args.nthreads)[args.lmin_ivf:]
        n1_over_ckk = nu.sum() / signal.sum()
        print('L = %d: %.1f s, N1_L / C^kk_L = %.4f' % (L, time.time() - start, n1_over_ckk))
        scale = np.max(np.abs(signal))
        top.plot(ells, signal / scale, color=color, lw=1.5, label=r'$L = %d$:  $N^{(1)}_L / C^{\kappa\kappa}_L = %.3f$'
                 % (L, n1_over_ckk))
        top.plot(ells, nu / scale, color=color, lw=1.5, ls='--')
        bottom.plot(ells, nu / signal, color=color, lw=1.5)
        bottom.axhline(n1_over_ckk, color=color, lw=1, ls=':')

    top.plot([], [], color='0.4', lw=1.5, label=r'$\mathcal{R}_LC^{\kappa\kappa}_LA_L(\ell)$')
    top.plot([], [], color='0.4', lw=1.5, ls='--', label=r'$\nu_L(\ell)$')
    top.set_ylabel(r'$(2L+1)J^\phi_{L\ell}$ parts, in units of max of $\mathcal{R}_LC^{\kappa\kappa}_LA_L$')
    top.legend(frameon=False, fontsize=8)
    top.set_title('Signal and $N^{(1)}$ parts of the response $J^\\phi_{L\\ell}$ to the CMB power of one line\n'
                  + '%.0f $\\mu$K-arcmin, %.0f\' beam, $\\ell \\in [%d, %d]$' % (
                      args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf))
    bottom.set_ylabel(r'$\nu_L(\ell) \,/\, \mathcal{R}_LC^{\kappa\kappa}_LA_L(\ell)$')
    bottom.set_xlabel(r'CMB multipole $\ell$ of the line')
    for axis in (top, bottom):
        axis.axhline(0., color='0.6', lw=0.8)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(alpha=0.25, lw=0.5)

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'resolved_n1_demo')
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.abspath(os.path.join(output_dir, 'resolved_n1_nlev%.1f_beam%.1f_lmin%d_lmax%d.png' % (
        args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf)))
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('saved ' + filename)


if __name__ == '__main__':
    main()
