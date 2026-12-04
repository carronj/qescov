"""Demo: the N1 bias of the TT lensing QE from rows of the n1 matrix, with qescov.n_matrix_tt.nMatrixTT.

Since n_{LL'} is symmetric, the row at fixed L' = L gives the N1 bias at that L,

    N1_L = sum_L' n_{LL'} C^kk_L' / ((2L + 1) R_L^2)        (normalized QE, kappa units, N0_L = 1 / R_L),

one row per L. The bias is smooth in L: a few log-spaced L give the curve (the markers; lines join them). Plotted
with N0 and C^kk, and relative to C^kk.

n_{LL'} is nonzero up to L' = 2 lmax_ivf, so the sum over L' runs to lmax_qlm = 2 lmax_ivf by default (the rows are
computed at L <= Lmax, the free index runs to lmax_qlm). Stopping it at 2000 misses about 8% of N1 at L = 100 and 18%
at L = 2000 with the default parameters. The cost grows only through the quadrature: about a minute (all cores).

For comparison (unless -no_lensitbiases), also the flat-sky FFT N1 of lensitbiases with the same filter and spectra
(C^pp up to lmax_qlm), at all multipoles L <= Lmax present in its flat-sky box (lowest multipole lminbox, box
multipoles up to lmaxbox along an axis, default lmax_qlm). It differs from the full-sky result by a few percent at low
L (flat-sky N0 already does), and is noisy there from the box discreteness. lensitbiases
(github.com/carronj/lensitbiases) is optional: without it, only the qescov curve is plotted.

Usage example:
    python scripts/demo_n1_bias.py -nL 20 -lminbox 20
"""
import argparse
import importlib.util
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from qescov.n_matrix_tt import nMatrixTT

# categorical slots 1-4 of the dataviz reference palette
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'


def n1_bias(ntt: nMatrixTT, Ls, nthreads: int):
    """Normalized N1_L in kappa units at each L, from the rows at L' = L"""
    response = ntt.response()
    cl_kk = ntt.cl_kk[:ntt.lmax_qlm + 1]
    n1 = np.zeros(len(Ls))
    for index, L in enumerate(Ls):
        start = time.time()
        n1[index] = ntt.n_matrix_row(L, nthreads=nthreads) @ cl_kk / ((2. * L + 1.) * response[L] ** 2)
        print('L = %4d: N1 / N0 = %+.4f, N1 / C^kk = %+.4f  (%.1f s)' % (
            L, n1[index] * response[L], n1[index] / cl_kk[L], time.time() - start))
    return n1


def lensitbiases_n1_bias(ntt: nMatrixTT, Lmax: int, lminbox: int, lmaxbox: int):
    """Normalized flat-sky N1_L of lensitbiases in kappa units, at the multipoles L <= Lmax of its box, with the
    filter and spectra of ntt and C^pp up to lmax_qlm"""
    from lensitbiases import n0_fft, n1_fft
    Ls_all = np.arange(ntt.lmax_qlm + 1, dtype=float)
    kappa_to_phi = np.zeros(ntt.lmax_qlm + 1)
    kappa_to_phi[1:] = (2. / (Ls_all[1:] * (Ls_all[1:] + 1.))) ** 2
    filters, cls_kernel = {'tt': ntt.filter}, {'tt': ntt.cl_tt_kernel}
    cl_pp = ntt.cl_kk[:ntt.lmax_qlm + 1] * kappa_to_phi
    n1_library = n1_fft.n1_fft(filters, cls_kernel, cls_kernel, cl_pp, lminbox=lminbox, lmaxbox=lmaxbox)
    (response_gradient, _), Ls_response = n0_fft.nhl_fft(filters, cls_kernel, lminbox=lminbox,
                                                         lmaxbox=lmaxbox).get_nhl('ptt')
    Ls, = np.where(n1_library.box.mode_counts() > 0)
    Ls = Ls[(Ls >= 1) & (Ls <= Lmax)]
    response = np.interp(Ls, Ls_response, response_gradient)
    unnormalized_n1 = np.array([n1_library.get_n1('ptt', L, do_n1mat=False) for L in Ls])
    return Ls, unnormalized_n1 / response ** 2 / kappa_to_phi[Ls]


def main():
    parser = argparse.ArgumentParser(description='N1 bias of the TT lensing QE from rows of the n1 matrix')
    parser.add_argument('-nlev_t', dest='nlev_t', type=float, default=5., help='temperature noise in muK-arcmin')
    parser.add_argument('-beam', dest='beam_fwhm', type=float, default=1., help='beam FWHM in arcmin')
    parser.add_argument('-lmin_ivf', dest='lmin_ivf', type=int, default=500, help='minimum CMB multipole in the QE')
    parser.add_argument('-lmax_ivf', dest='lmax_ivf', type=int, default=3500, help='maximum CMB multipole in the QE')
    parser.add_argument('-lmax_qlm', dest='lmax_qlm', type=int, default=None,
                        help='largest L\' in the sum over C^kk_L\' (default: 2 lmax_ivf, where n_{LL\'} vanishes)')
    parser.add_argument('-Lmax', dest='Lmax', type=int, default=2000, help='largest L of the N1 curve')
    parser.add_argument('-Lmin', dest='Lmin', type=int, default=1, help='smallest L of the N1 curve')
    parser.add_argument('-nL', dest='nL', type=int, default=20, help='number of log-spaced L (one row each)')
    parser.add_argument('-nthreads', dest='nthreads', type=int, default=0, help='threads of the transforms (0: all)')
    parser.add_argument('-no_lensitbiases', dest='lensitbiases', action='store_false',
                        help='does not compute the lensitbiases flat-sky N1')
    parser.add_argument('-lminbox', dest='lminbox', type=int, default=20, help='lensitbiases: lowest box multipole')
    parser.add_argument('-lmaxbox', dest='lmaxbox', type=int, default=None,
                        help='lensitbiases: box multipole range along an axis (default: lmax_qlm)')
    args = parser.parse_args()
    if args.lmax_qlm is None:
        args.lmax_qlm = 2 * args.lmax_ivf
    if args.lmaxbox is None:
        args.lmaxbox = args.lmax_qlm
    assert args.Lmax <= args.lmax_qlm, (args.Lmax, args.lmax_qlm)

    ntt = nMatrixTT(nlev_t=args.nlev_t, beam_fwhm=args.beam_fwhm, lmin_ivf=args.lmin_ivf, lmax_ivf=args.lmax_ivf,
                    lmax_qlm=args.lmax_qlm)
    Ls = np.unique(np.int_(np.round(np.geomspace(args.Lmin, args.Lmax, args.nL))))
    start = time.time()
    n1 = n1_bias(ntt, Ls, args.nthreads)
    print('%d rows: %.1f s' % (Ls.size, time.time() - start))
    if args.lensitbiases and importlib.util.find_spec('lensitbiases') is None:
        print('lensitbiases not installed: no flat-sky comparison')
        args.lensitbiases = False
    if args.lensitbiases:
        start = time.time()
        Ls_flat, n1_flat = lensitbiases_n1_bias(ntt, args.Lmax, args.lminbox, args.lmaxbox)
        print('lensitbiases, %d multipoles of the box: %.1f s' % (Ls_flat.size, time.time() - start))

    all_Ls = np.arange(1, args.Lmax + 1)
    cl_kk, n0 = ntt.cl_kk[1:args.Lmax + 1], 1. / ntt.response()[1:args.Lmax + 1]
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.5, 7), gridspec_kw={'height_ratios': [3, 1.5]})
    top.loglog(all_Ls, cl_kk, color=BLUE, lw=2, label=r'$C^{\kappa\kappa}_L$')
    top.loglog(all_Ls, n0, color=ORANGE, lw=2, label=r'$N^{(0)}_L$')
    positive = n1 > 0
    top.loglog(Ls, np.abs(n1), color=AQUA, lw=2, marker='o', ms=6, markeredgecolor='white', zorder=3,
               label=r'$N^{(1)}_L$' + ('' if positive.all() else r' (absolute value; open markers: negative)'))
    if not positive.all():
        top.plot(Ls[~positive], -n1[~positive], ls='none', marker='o', ms=6, color='white', markeredgecolor=AQUA)
    if args.lensitbiases:
        top.loglog(Ls_flat, np.abs(n1_flat), ls='none', marker='.', ms=2, color=YELLOW,
                   label=r'$N^{(1)}_L$ lensitbiases (flat sky, lminbox %d)' % args.lminbox)
        bottom.plot(Ls_flat, n1_flat / ntt.cl_kk[Ls_flat], ls='none', marker='.', ms=2, color=YELLOW)
    top.set_ylabel(r'$\kappa$ spectra')
    top.legend(frameon=False, loc='lower left', fontsize=9)
    top.set_title('TT QE N1 bias from rows of the n1 matrix (normalized QE)\n'
                  + '%.0f $\\mu$K-arcmin, %.0f\' beam, $\\ell \\in [%d, %d]$, $L^\\prime \\leq %d$ in the sum' % (
                      args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf, args.lmax_qlm))
    bottom.plot(Ls, n1 / ntt.cl_kk[Ls], color=AQUA, lw=2, marker='o', ms=6, markeredgecolor='white', zorder=3)
    bottom.axhline(0., color='0.6', lw=0.8)
    bottom.set_ylabel(r'$N^{(1)}_L / C^{\kappa\kappa}_L$')
    bottom.set_xlabel(r'$L$')
    for axis in (top, bottom):
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(alpha=0.25, lw=0.5)

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'n_matrix_demo')
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.abspath(os.path.join(output_dir, 'n1_bias_nlev%.1f_beam%.1f_lmin%d_lmax%d_lqlm%d_Lmax%d.png' % (
        args.nlev_t, args.beam_fwhm, args.lmin_ivf, args.lmax_ivf, args.lmax_qlm, args.Lmax)))
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('saved ' + filename)


if __name__ == '__main__':
    main()
