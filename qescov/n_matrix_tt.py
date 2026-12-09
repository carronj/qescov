"""n1 (alternating-ring) matrix n_{LL'} of the temperature (TT) lensing quadratic estimator on the full sky, one row
(all L at fixed L') at a time, with Wigner transforms.

What is computed
----------------
With the whitened kernel s_{l1 l2 L} = sqrt(F_l1 F_l2) f_{l1 l2 L} of qescov.m_matrix_tt (for optimal weights, the
whitened QE weight and the whitened lensing response; gradient-lensed spectrum in f, lensed spectrum in the filter
F_l = 1 / C^tot_l; kappa units), the n1 matrix is the alternating 4-ring summed over M and M'
(QEfeynman_noClaude.tex, Eq. (n1_6j_nC)):

    n_{LL'} = sum_{MM'} 1/2 Tr(g_L f_L' g_-L f_-L')
            = 1/2 (-1)^(L + L') sum_{l1 l2 l3 l4} {l1 l2 L; l3 l4 L'} s_{l1 l2 L} s_{l2 l3 L'} s_{l3 l4 L} s_{l4 l1 L'}.

It gives the n1 bias, n^(1)_L = sum_L' n_{LL'} C^kk_L' / (2L + 1) (unnormalized QE; divide by R_L^2 for the
normalized one), and the n-like rings of the covariance of the lensing spectrum. n_{LL'} is nonzero up to
L' = 2 lmax_ivf: for the bias, use lmax_qlm = 2 lmax_ivf (truncating at 2000 for lmax_ivf = 3500 misses 8 to 18% of
the bias). Only the free index of a row needs it: the cost grows through the quadrature only.

From n to the covariance of the lensing spectrum
------------------------------------------------
The n-like ring (the four QEs on one loop, alternating between the two spectra) contributes at zeroth, first and second
order in the lensing, all n_{LL'} times per-L factors (QEfeynman_noClaude.tex, Eq. (dressed_noC)). For the
unnormalized QE g_LM, with x = R_L C^kk_L and y = R_L' C^kk_L',

    Cov^n-ring(C_L, C_L') = 2 n_{LL'} [1 + 2(x + y) + x^2 + y^2] / ((2L + 1)(2L' + 1)).

A QE lensed within itself gives x (its 1/2 included), and the insertion at the end of its wavy line, for optimal
weights, acts as that QE in the ring. For the spectrum of the normalized QE (divided by R_L^2 R_L'^2), N_L = 1 / R_L,

    Cov^(0)(C_L, C_L') = MULTIPLICITY[0] n_{LL'} h^N_L h^N_L'
    Cov^(1)(C_L, C_L') = MULTIPLICITY[1] n_{LL'} (h^C_L h^N_L' + h^N_L h^C_L')
    Cov^(2)(C_L, C_L') = MULTIPLICITY[2] n_{LL'} (h^CC_L h^N_L' + h^N_L h^CC_L')

with the per-L factors of qescov.m_matrix_tt, h^N_L = N_L / ((2L + 1) R_L) and h^C_L = C^kk_L / ((2L + 1) R_L), and
h^CC_L = (C^kk_L)^2 / (2L + 1). The multiplicities 2, 4, 2 count the equal diagrams, each ring giving 2 n_{LL'} after
the sums over M and M' (each QE carries 1/2):
    - zeroth order: 1 alternating cyclic order of the four QEs x 16 pairings x (1/2)^4 = 1 ring;
    - first order: 2 QEs (g_L or g_-L) lensed within themselves x 8 pairings of the other three x 1 line on which the
      insertion makes the ring alternating x (1/2)^3 = 2 rings per x, and likewise for y (the other two lines give the
      adjacent ring of qescov.m_matrix_tt);
    - second order: both QEs of one spectrum lensed within themselves x 2 pairings of the maps of the other x 2
      attachments of the two insertions x (1/2)^2 = 1 ring per x^2 (or y^2). One QE of each spectrum lensed within
      itself (the xy terms) gives the adjacent ring instead, in qescov.m_matrix_tt.
None of them is removed by RD-N0: no plain contraction joins the two QEs of a spectrum. The first and second orders
are the signal of one spectrum (one or both of its QEs) times the Gaussian or realized n1 of the other.

Covariance of the realized n1 (QEfeynman.tex, Sec. 'Fluctuations of the realized n1')
-------------------------------------------------------------------------------------
At fixed lensing, the n1 part of the QE spectrum is the ring 1/2 sum_M sum_KK' kappa_K kappa_K' Tr(g_L f_K g_-L f_K'),
with every pair of lensing modes. Summed over M, its kernel is diagonal, (-1)^M_K delta_{K', -K} n_LK / (2K + 1)
(rotational invariance; tested against the trace with a random lensing field), so that the realized n1 depends only on
the realized lensing power hat C^kk_K:

    n^(1)_L[kappa] = sum_K n_LK hat C^kk_K / (2L + 1),
    Cov^n1(C_L, C_L') = 2 / ((2L + 1)(2L' + 1)) sum_K n_LK n_L'K (C^kk_K)^2 / (2K + 1),

for Gaussian lensing, divided by R_L^2 R_L'^2 for the normalized QE (method cov_realized_n1). Here all CMB contractions
stay within one spectrum and only the lensing joins them: second order in C^kk, not removed by RD-N0, and smooth in L
and L'. It needs the two rows at L and L' (n is symmetric), with lmax_qlm = 2 lmax_ivf for the sum over K.

How it is computed (Appendix 'Numerical evaluation of the n1 matrix' of the note)
-------------------------------------------------------------------------------
Each kernel is a sum of four separable terms s_{l1 l2 L} = sum_i c^i_L a^i_l1 b^i_l2 (l1 l2 L; s1^i s2^i sL^i).
Write the four kernels around the ring as s_{12L} (terms i), s_{23L'} (j), s_{34L} (k), s_{41L'} (l). The 3j of the
term i and the 6j combine into a sum over M' of three 3j (DLMF 34.5.23), with s3' = M' + s2^i and s4' = M' - s1^i,
each paired with the 3j of one of the other three kernels into an integral of three d-functions. Then

    n_{LL'} = 1/16 sum_{ik} (-1)^(sL^i) c^i_L c^k_L int dmu d^L_{sL^i sL^k}(mu) sum_M' (-1)^M' xi^{ki}_M'(mu) xit^{ki}_M'(mu),

    xi^{ki}_M'(mu)  = sum_l3 a^k_l3 U^i_M'(l3) d^l3_{M' + s2^i, s1^k}(mu),
    U^i_M'(l3)      = sum_j c^j_L' b^j_l3 int dmu' eta_B^{ij}(mu') d^L'_{M', sL^j}(mu') d^l3_{-(M' + s2^i), s2^j}(mu'),
    eta_B^{ij}(mu') = sum_l2 b^i_l2 a^j_l2 d^l2_{s2^i, s1^j}(mu'),

    xit^{ki}_M'(mu) = sum_l4 b^k_l4 V^i_M'(l4) d^l4_{-(M' - s1^i), s2^k}(mu),
    V^i_M'(l4)      = sum_l c^l_L' a^l_l4 int dmu' eta_A^{il}(mu') d^L'_{-M', sL^l}(mu') d^l4_{M' - s1^i, s1^l}(mu'),
    eta_A^{il}(mu') = sum_l1 a^i_l1 b^l_l1 d^l1_{s1^i, s2^l}(mu').

The prefactor 1/16 is 1/2 (definition of n) x (1/2)^3 (three integrals of three d-functions). The phase
(-1)^(l1 + l2 + L) of the identity is dropped: it multiplies the full kernel s_{12L}, which vanishes for odd
l1 + l2 + L. The eta are computed once. For each M', the U and V are adjoint transforms and the xi forward transforms;
the sum over M' is done on the nodes, and a last adjoint transform per pair (i, k) gives the row for all L at once.

All transforms of U, V, xi and xit have a first spin M' + (a constant) and a second spin in {0, +-1}: the M' play the
role of the m of a spherical harmonic transform, and the transforms of a block of M' are one multi-threaded ducc0 call
(qescov.utils.batched_wigners).

Assumptions: those of qescov.m_matrix_tt (optimal weights, full sky, isotropic filtering, temperature only, kappa
units), and real reduced weights symmetric in l1 <-> l2.

Cost: about 50 transforms per M', for (2L' + 1) values of M', divided by 4 with the symmetries of the TT kernel (option
use_symmetries of n_matrix_row). With the default parameters, the row at L' = 2000 takes 11 s on an 18-core laptop with
the default nthreads = 0 (all hardware threads), about 2 min on one thread.

Resolved n1 bias nu_L(l) and J^phi_{Ll} (QEfeynman.tex, Sec. 'Realized n(0) and mixed rings')
------------------------------------------------------------------------------------------------
The n1 ring sum_K n_{LK} C^kk_K has four CMB lines. Left open on one of them at the multipole l (P_l the projector on
the CMB modes of multipole l), it gives the n1 bias resolved in l (method _resolved_n1_at),

    nu_L(l) = sum_{M K M_K} C^kk_K Tr(g_LM f_K g_-L f_-K P_l),      sum_l nu_L(l) = 2 (2L + 1) n^(1)_L,

the same on the four lines (transposition of the ring, K -> -K, and L -> -L under the sum over M). With the resolved
response A_L(l) of qescov.m_matrix_tt and x = R_L C^kk_L (method _resolved_signal_at gives x A_L(l)),

    J^phi_{Ll} = (x A_L(l) + nu_L(l)) / (2L + 1),      sum_l J^phi_{Ll} = 2 (R_L^2 C^kk_L + n^(1)_L),

is the derivative of the lensed part of the unnormalized QE spectrum, R_L^2 C^kk_L + n^(1)_L, with respect to a
rescaling X_lm -> (1 + eps_l / 2) X_lm of the CMB modes of multipole l. It enters the covariance of the lensing spectra
through the realized CMB power, 4 sum_l J^phi_{Ll} J^phi_{L'l} / (2l + 1) (not implemented; its second-order parts
overlap with the adjacent ring 8 xy m_{LL'}). Both methods are internal, for that covariance.

nu_L uses the machinery of a row at L' = L, with the sum over K done first against C^kk_K,

    Xi^{ik}(mu) = sum_K C^kk_K c^i_K c^k_K d^K_{sL^i sL^k}(mu),

and the synthesis of xi^{ki}_M' (the sum over its line l3) replaced by the adjoint transform of Xi xit, leaving l3 open:

    nu_L(l) = 2/16 sum_{ik} (-1)^sL^i sum_M' (-1)^M' a^k_l U^i_M'(l) int dmu Xi^{ik} xit^{ki}_M' d^l_{M' + s2^i, s1^k}.

Opening the line l4 of xit instead gives the same nu_L. The reduced sum of n_matrix_row (sL^i = -1 and M' >= 0) is
exact for the n1 total, but its spin flip maps the line l3 onto l4: each opening alone has the right sum and the wrong
distribution over l, and their average is exact. Both are computed in one pass, sharing U and V: about 1.3 rows
(13 s at L = 1000 with the defaults and lmax_qlm = 7000, on 18 cores). The sum over K runs to lmax_qlm: use
lmax_qlm = 2 lmax_ivf. For the defaults, nu_L / (x A_L) is a few percent at L <~ 100 and 0.4 to 0.8 at L >~ 1000.

Example
-------
    from qescov.n_matrix_tt import nMatrixTT
    ntt = nMatrixTT(nlev_t=5., beam_fwhm=1., lmin_ivf=500, lmax_ivf=3500, lmax_qlm=7000)
    row = ntt.n_matrix_row(100)        # n_{L, 100} for 0 <= L <= lmax_qlm
    n1 = ntt.n1_bias(100)              # N1 bias of the normalized QE at L = 100
    cov0, cov1, cov2 = ntt.cov_n_matrix_row(100)  # n-ring covariance of C_L, C_100 at orders 0, 1, 2, all L
    cov_n1 = ntt.cov_realized_n1(100, 300)  # covariance of the realized n1 of C_100 and C_300 (two rows)
    cov_n1 = ntt.cov_realized_n1([30, 100, 300, 1000])  # 4 x 4 matrix, from 4 rows
"""
import warnings

import numpy as np
from lenspyx.wigners import wignercoeff

from qescov.m_matrix_tt import mMatrixTT, _correlation_function

from qescov.utils import batched_wigners

# Multiplicities of the n-like (alternating) ring in the covariance of the normalized QE spectrum, per order in the
# lensing:
#     Cov^(0) = MULTIPLICITY[0] n_LL' h^N_L h^N_L'
#     Cov^(1) = MULTIPLICITY[1] n_LL' (h^C_L h^N_L' + h^N_L h^C_L')
#     Cov^(2) = MULTIPLICITY[2] n_LL' (h^CC_L h^N_L' + h^N_L h^CC_L')
# with h^N_L = N_L / ((2L + 1) R_L), h^C_L = C^kk_L / ((2L + 1) R_L), h^CC_L = (C^kk_L)^2 / (2L + 1). Each is (number of
# equal rings) x 2, since a ring summed over M and M' is 2 n_LL' (see the module docstring for the counts). They assume
# optimal weights.
MULTIPLICITY = {
    0: 2.,  # 1 ring: 1 alternating cyclic order x 16 pairings x (1/2)^4
    1: 4.,  # 2 rings per x (or y): 2 QEs lensed within themselves x 8 pairings x 1 line x (1/2)^3
    2: 2.,  # 1 ring per x^2 (or y^2): both QEs of one spectrum lensed x 2 pairings x 2 attachments x (1/2)^2
}


class nMatrixTT(mMatrixTT):
    """n1 matrix n_{LL'} of the full-sky TT lensing QE, one row at fixed L' at a time, from Wigner transforms.

    A subclass of qescov.m_matrix_tt.mMatrixTT, with the same arguments, filter, whitened kernel terms, quadrature
    nodes and response R_L (and its adjacent-ring methods). Everything is in convergence (kappa) units.

    Args:
        nlev_t: white noise level of the temperature map, in muK-arcmin
        beam_fwhm: Gaussian beam full width at half maximum, in arcmin
        lmin_ivf: smallest CMB multipole used in the QE
        lmax_ivf: largest CMB multipole used in the QE
        lmax_qlm: largest lensing multipole L (and L') of the matrix
        cl_tt_kernel: CMB temperature spectrum in the QE weights and in the lensing responses
                      (default: gradient-lensed FFP10 spectrum), in muK^2, starting at l = 0
        cl_tt_filter: CMB temperature spectrum in the filter F_l = 1 / (C_l + N_l / b_l^2)
                      (default: lensed FFP10 spectrum), in muK^2, starting at l = 0
        cl_kk: lensing convergence spectrum C^kk_L, starting at L = 0 (default: FFP10)
    """

    def _setup_quadrature(self):
        """The nodes and terms of mMatrixTT, and the correlation functions eta_B^{ij} and eta_A^{il} of the n1 ring"""
        super()._setup_quadrature()
        n_terms = len(self._terms)
        self._eta_B = {}  # (i, j): sum_l2 b^i_l2 a^j_l2 d^l2_{s2^i, s1^j}
        self._eta_A = {}  # (i, l): sum_l1 a^i_l1 b^l_l1 d^l1_{s1^i, s2^l}
        for i in range(n_terms):
            for j in range(n_terms):
                ti, tj = self._terms[i], self._terms[j]
                self._eta_B[(i, j)] = _correlation_function(ti.b * tj.a, self._theta, ti.s2, tj.s1)
                self._eta_A[(i, j)] = _correlation_function(ti.a * tj.b, self._theta, ti.s1, tj.s2)

    # --- One row ---

    def _adjoint(self, integrand: np.ndarray, s1: int, s2: int, lmax: int):
        """int dmu integrand(mu) d^l_{s1 s2}(mu) for 0 <= l <= lmax (Gauss-Legendre quadrature)"""
        return wignercoeff(self._mu_weights * integrand, self._theta, s1, s2, lmax) / (2. * np.pi)

    def _batched_adjoint(self, integrands: np.ndarray, first_spins: np.ndarray, s2: int, lmax: int, nthreads: int):
        """int dmu integrands[n](mu) d^l_{first_spins[n], s2}(mu) for 0 <= l <= lmax, shape (n, lmax + 1)"""
        return batched_wigners.adjoint(self._mu_weights * integrands, self._theta, first_spins, s2, lmax, nthreads)

    def _d_Lp(self, Lp: int, first_spins: np.ndarray, s: int, nthreads: int):
        """d^L'_{first_spins[n], s}(mu) on the nodes, shape (n, ntheta)"""
        unit_Lp = np.zeros((first_spins.size, Lp + 1))
        unit_Lp[:, Lp] = 1.
        return batched_wigners.synthesis(unit_Lp, self._theta, first_spins, s, nthreads)

    def _U(self, i: int, Lp: int, Mps: np.ndarray, d_Lp_plus: dict, nthreads: int):
        """U^i_M'(l3) = sum_j c^j_L' b^j_l3 int dmu' eta_B^{ij} d^L'_{M', sL^j} d^l3_{-(M' + s2^i), s2^j}, for all M'
        in Mps, shape (Mps.size, lmax_ivf + 1)

        Terms j sharing b^j and s2^j are summed before the adjoint transform."""
        ti = self._terms[i]
        integrands, b_legs = {}, {}
        for j, tj in enumerate(self._terms):
            group = (tj.b_name, tj.s2)
            integrand = tj.c[Lp] * self._eta_B[(i, j)][None, :] * d_Lp_plus[tj.sL]
            integrands[group] = integrands.get(group, 0.) + integrand
            b_legs[group] = tj.b
        result = np.zeros((Mps.size, self.lmax_ivf + 1))
        for (b_name, s2_j), integrand in integrands.items():
            transform = self._batched_adjoint(integrand, -(Mps + ti.s2), s2_j, self.lmax_ivf, nthreads)
            result += b_legs[(b_name, s2_j)][None, :] * transform
        return result

    def _V(self, i: int, Lp: int, Mps: np.ndarray, d_Lp_minus: dict, nthreads: int):
        """V^i_M'(l4) = sum_l c^l_L' a^l_l4 int dmu' eta_A^{il} d^L'_{-M', sL^l} d^l4_{M' - s1^i, s1^l}, for all M'
        in Mps, shape (Mps.size, lmax_ivf + 1)

        Terms l sharing a^l and s1^l are summed before the adjoint transform."""
        ti = self._terms[i]
        integrands, a_legs = {}, {}
        for l, tl in enumerate(self._terms):
            group = (tl.a_name, tl.s1)
            integrand = tl.c[Lp] * self._eta_A[(i, l)][None, :] * d_Lp_minus[tl.sL]
            integrands[group] = integrands.get(group, 0.) + integrand
            a_legs[group] = tl.a
        result = np.zeros((Mps.size, self.lmax_ivf + 1))
        for (a_name, s1_l), integrand in integrands.items():
            transform = self._batched_adjoint(integrand, Mps - ti.s1, s1_l, self.lmax_ivf, nthreads)
            result += a_legs[(a_name, s1_l)][None, :] * transform
        return result

    def _sum_plan(self, Lp: int, use_symmetries: bool):
        """The terms i of the first kernel, the M' of the sum, and the weight of each M'

        With use_symmetries, i runs over the two terms with sL^i = -1 only and M' over 0 <= M' <= L', with weight
        2 x (1 at M' = 0, 2 above). This is exact for the TT kernel: the joint flip of all spins with M' -> -M' maps
        the terms with sL^i = +1 onto those with sL^i = -1, and the sum over these (and over all k) is even in M'.
        Both hold only for the group of terms with a common sL^i, not for one term or for a mixed half
        (checked numerically). Without, i runs over all terms and M' over -L' <= M' <= L', with weight 1."""
        if not use_symmetries:
            Mps = np.arange(-Lp, Lp + 1)
            return list(range(len(self._terms))), Mps, np.ones(Mps.size)
        first_terms = [i for i, t in enumerate(self._terms) if t.sL == -1]
        assert len(first_terms) == len(self._terms) // 2, 'the symmetries assume spin pairs with sL = +-1'
        Mps = np.arange(0, Lp + 1)
        return first_terms, Mps, np.where(Mps == 0, 2., 4.)

    def _accumulate_block(self, Lp: int, Mps: np.ndarray, weights: np.ndarray, first_terms: list, accumulated: dict,
                          nthreads: int):
        """Adds sum_M' weight (-1)^M' xi^{ki}_M' xit^{ki}_M' over the M' of one block to accumulated[(i, k)]"""
        spins_L = sorted({t.sL for t in self._terms})
        d_Lp_plus = {s: self._d_Lp(Lp, Mps, s, nthreads) for s in spins_L}  # d^L'_{M', s}
        d_Lp_minus = {s: self._d_Lp(Lp, -Mps, s, nthreads) for s in spins_L}  # d^L'_{-M', s}
        all_signs = weights * np.where(Mps % 2 == 0, 1., -1.)
        for i in first_terms:
            ti = self._terms[i]
            # U^i_M' and V^i_M' vanish when the first spin of their transforms exceeds lmax_ivf (d^l_{m s} = 0 for
            # l < |m|, and the CMB legs stop at lmax_ivf): these M' are skipped (ducc0 requires m <= lmax anyway)
            kept = (np.abs(Mps + ti.s2) <= self.lmax_ivf) & (np.abs(Mps - ti.s1) <= self.lmax_ivf)
            if not np.any(kept):
                continue
            Mps_kept, signs = Mps[kept], all_signs[kept]
            U = self._U(i, Lp, Mps_kept, {s: d[kept] for s, d in d_Lp_plus.items()}, nthreads)
            V = self._V(i, Lp, Mps_kept, {s: d[kept] for s, d in d_Lp_minus.items()}, nthreads)
            # xi^{ki} depends on k only through (a^k, s1^k), xit^{ki} through (b^k, s2^k)
            xis, xits = {}, {}
            for k, tk in enumerate(self._terms):
                if (tk.a_name, tk.s1) not in xis:
                    xis[(tk.a_name, tk.s1)] = batched_wigners.synthesis(
                        tk.a[None, :] * U, self._theta, Mps_kept + ti.s2, tk.s1, nthreads)
                if (tk.b_name, tk.s2) not in xits:
                    xits[(tk.b_name, tk.s2)] = batched_wigners.synthesis(
                        tk.b[None, :] * V, self._theta, -(Mps_kept - ti.s1), tk.s2, nthreads)
                xi, xit = xis[(tk.a_name, tk.s1)], xits[(tk.b_name, tk.s2)]
                accumulated[(i, k)] += np.einsum('n,nt,nt->t', signs, xi, xit)

    def n_matrix_row(self, Lp: int, use_symmetries: bool = True, block_size: int = 128, nthreads: int = 0):
        """n_{L L'} for all 0 <= L <= lmax_qlm at fixed L', shape (lmax_qlm + 1,); zero at L = 0

        Args:
            Lp: the fixed L'
            use_symmetries: if True (default), uses the M' -> -M' and spin-flip symmetries of the TT kernel, 4 times
                            faster; if False, the full sum over all terms and -L' <= M' <= L' (for checks).
            block_size: number of M' done together in each ducc0 transform (memory grows with it)
            nthreads: number of threads of the ducc0 transforms (0, the default: all hardware threads)"""
        assert 1 <= Lp <= self.lmax_qlm, Lp
        first_terms, Mps, weights = self._sum_plan(Lp, use_symmetries)
        accumulated = {(i, k): np.zeros(self._theta.size) for i in first_terms for k in range(len(self._terms))}
        for start in range(0, Mps.size, block_size):
            block = slice(start, start + block_size)
            self._accumulate_block(Lp, Mps[block], weights[block], first_terms, accumulated, nthreads)

        row = np.zeros(self.lmax_qlm + 1)
        for (i, k), product in accumulated.items():
            ti, tk = self._terms[i], self._terms[k]
            integral = self._adjoint(product, ti.sL, tk.sL, self.lmax_qlm)
            row += (-1) ** (ti.sL % 2) * ti.c * tk.c * integral
        return row / 16.  # 1/2 (definition of n) x (1/2)^3 (three integrals of three d-functions: U, V and over L)

    def n1_bias(self, L: int, normalized: bool = True, block_size: int = 128, nthreads: int = 0):
        """N1 bias of the lensing spectrum at the multipole L, kappa units

            n^(1)_L = sum_L' n_{LL'} C^kk_L' / (2L + 1),      N1_L = n^(1)_L / R_L^2 (normalized QE).

        n_{LL'} is symmetric, so the row at fixed L' = L gives the bias at L: one row, with cost growing with L (about
        16 s at L = 2000 for lmax_ivf = 3500 on 18 cores). The sum over L' runs to lmax_qlm; n_{LL'} is nonzero up to
        L' = 2 lmax_ivf, and a smaller lmax_qlm misses part of the bias (8 to 18% at L = 100 to 2000 for
        lmax_qlm = 2000, lmax_ivf = 3500), hence the warning. The bias is smooth in L: a few tens of log-spaced L and
        an interpolation give the curve.

        Args:
            L: multipole, 1 <= L <= lmax_qlm
            normalized: if True (default), the bias of the normalized QE spectrum, divided by R_L^2; if False, that of
                        the unnormalized QE spectrum
            block_size, nthreads: as in n_matrix_row"""
        if self.lmax_qlm < 2 * self.lmax_ivf:
            warnings.warn('n1_bias: lmax_qlm = %d < 2 lmax_ivf = %d truncates the sum over L\'' % (
                self.lmax_qlm, 2 * self.lmax_ivf))
        assert self.cl_kk.size == self.lmax_qlm + 1, 'cl_kk must extend to lmax_qlm'
        row = self.n_matrix_row(L, block_size=block_size, nthreads=nthreads)
        bias = row @ self.cl_kk / (2. * L + 1.)
        if normalized:
            bias /= self.response()[L] ** 2
        return bias

    def cov_n_matrix_row(self, Lp: int, block_size: int = 128, nthreads: int = 0):
        """n-like ring covariance of the normalized QE spectrum, Cov(C_L, C_L') at orders 0, 1 and 2 in the lensing,
        for all L at fixed L'

        Returns:
            (cov0, cov1, cov2), each of shape (lmax_qlm + 1,), zero at L = 0:
                cov0 = MULTIPLICITY[0] n_LL' h^N_L h^N_L',
                cov1 = MULTIPLICITY[1] n_LL' (h^C_L h^N_L' + h^N_L h^C_L'),
                cov2 = MULTIPLICITY[2] n_LL' (h^CC_L h^N_L' + h^N_L h^CC_L'),
            with h^N_L = N_L / ((2L + 1) R_L), h^C_L = C^kk_L / ((2L + 1) R_L), h^CC_L = (C^kk_L)^2 / (2L + 1), and
            MULTIPLICITY = 2, 4, 2 (module constant; see the module docstring, also for the assumptions). None of
            them is removed by RD-N0. The cross terms in xy are adjacent rings, in qescov.m_matrix_tt.

        Args:
            Lp: the fixed L'
            block_size, nthreads: as in n_matrix_row"""
        assert self.cl_kk.size == self.lmax_qlm + 1, 'cl_kk must extend to lmax_qlm'
        row = self.n_matrix_row(Lp, block_size=block_size, nthreads=nthreads)
        noise_weight, signal_weight = self._covariance_weights()
        Ls = np.arange(self.lmax_qlm + 1)
        squared_signal_weight = self.cl_kk ** 2 / (2. * Ls + 1.)
        cov0 = MULTIPLICITY[0] * row * noise_weight * noise_weight[Lp]
        cov1 = MULTIPLICITY[1] * row * (signal_weight * noise_weight[Lp] + noise_weight * signal_weight[Lp])
        cov2 = MULTIPLICITY[2] * row * (squared_signal_weight * noise_weight[Lp]
                                        + noise_weight * squared_signal_weight[Lp])
        return cov0, cov1, cov2  # zero at L = 0, where n_LL' = 0

    def cov_realized_n1(self, L, Lp=None, normalized: bool = True, block_size: int = 128, nthreads: int = 0):
        """Covariance of the realized n1 biases of the lensing spectra at L and L', kappa units, for one pair or for
        arrays of multipoles

        At fixed lensing, the n1 part of the QE spectrum is a quadratic form in the lensing field that, summed over M,
        depends only on the realized lensing power (QEfeynman.tex, Sec. 'Fluctuations of the realized n1'),
            n^(1)_L[kappa] = sum_K n_LK hat C^kk_K / (2L + 1),
        and with Cov(hat C^kk_K, hat C^kk_K') = delta_KK' 2 (C^kk_K)^2 / (2K + 1) for Gaussian lensing,

            Cov(C_L, C_L') = 2 / ((2L + 1)(2L' + 1)) sum_K n_LK n_L'K (C^kk_K)^2 / (2K + 1),

        divided by R_L^2 R_L'^2 for the normalized QE. Second order in C^kk, not removed by RD-N0, and smooth in L
        and L'. n is symmetric, so the row at L gives n_LK for all K: one row per distinct multipole of L and Lp, and
        the covariance of all pairs follows from sums over K. For a matrix, pass arrays: n multipoles cost n rows, not
        n^2. The sum over K runs to lmax_qlm; n_LK is nonzero up to K = 2 lmax_ivf, hence the warning below that.

        Args:
            L: a lensing multipole, or an array of them, 1 <= L <= lmax_qlm
            Lp: the same for L' (default: Lp = L, the square matrix of the multipoles L)
            normalized: if True (default), for the normalized QE spectrum; if False, for the unnormalized one
            block_size, nthreads: as in n_matrix_row

        Returns:
            a float if L and Lp are both integers, else an array of shape (len(L), len(Lp)) (a scalar counting as one
            multipole), cov[i, j] = Cov(C_L[i], C_Lp[j])"""
        if Lp is None:
            Lp = L
        both_scalars = np.isscalar(L) and np.isscalar(Lp)
        Ls, Lps = np.atleast_1d(L).astype(int), np.atleast_1d(Lp).astype(int)
        all_Ls = np.union1d(Ls, Lps)
        assert np.all((1 <= all_Ls) & (all_Ls <= self.lmax_qlm)), (L, Lp)
        assert self.cl_kk.size == self.lmax_qlm + 1, 'cl_kk must extend to lmax_qlm'
        if self.lmax_qlm < 2 * self.lmax_ivf:
            warnings.warn('cov_realized_n1: lmax_qlm = %d < 2 lmax_ivf = %d truncates the sum over K' % (
                self.lmax_qlm, 2 * self.lmax_ivf))

        rows = {multipole: self.n_matrix_row(multipole, block_size=block_size, nthreads=nthreads)
                for multipole in all_Ls}
        rows_L = np.array([rows[multipole] for multipole in Ls])  # n_{L_i K}, shape (len(Ls), lmax_qlm + 1)
        rows_Lp = np.array([rows[multipole] for multipole in Lps])
        Ks = np.arange(self.lmax_qlm + 1)
        variance_of_realized_power = 2. * self.cl_kk ** 2 / (2. * Ks + 1.)  # Var(hat C^kk_K), Gaussian lensing
        cov = (rows_L * variance_of_realized_power) @ rows_Lp.T
        cov /= np.outer(2. * Ls + 1., 2. * Lps + 1.)
        if normalized:
            response = self.response()
            cov /= np.outer(response[Ls] ** 2, response[Lps] ** 2)
        return float(cov[0, 0]) if both_scalars else cov

    # --- n1 bias resolved in the CMB multipole of one line of its ring, nu_L(l), and the signal x A_L(l) ---

    def _lensing_correlations(self):
        """Xi^{ik}(mu) = sum_K C^kk_K c^i_K c^k_K d^K_{sL^i sL^k}(mu) on the nodes, for all pairs of terms (i, k)"""
        if not hasattr(self, '_Xi'):
            self._Xi = {}
            for i, ti in enumerate(self._terms):
                for k, tk in enumerate(self._terms):
                    self._Xi[(i, k)] = _correlation_function(self.cl_kk * ti.c * tk.c, self._theta, ti.sL, tk.sL)
        return self._Xi

    def _open_line(self, i: int, Mps_kept: np.ndarray, signs: np.ndarray, U: np.ndarray, V: np.ndarray, open_line: str,
                   nthreads: int):
        """sum_M' of one block for the first term i, with the line l3 (of xi) or l4 (of xit) left open

        The other line is synthesized, multiplied by Xi^{ik} and summed over the k sharing the leg of the open line,
        then transformed back onto the open line."""
        ti = self._terms[i]
        Xi = self._lensing_correlations()
        if open_line == 'l3':
            closed = dict(transform=V, spins=-(Mps_kept - ti.s1), leg='b', name='b_name', spin='s2')
            opened = dict(transform=U, spins=Mps_kept + ti.s2, leg='a', name='a_name', spin='s1')
        else:
            closed = dict(transform=U, spins=Mps_kept + ti.s2, leg='a', name='a_name', spin='s1')
            opened = dict(transform=V, spins=-(Mps_kept - ti.s1), leg='b', name='b_name', spin='s2')
        closed_lines, integrands, open_legs = {}, {}, {}
        for k, tk in enumerate(self._terms):
            closed_key = (getattr(tk, closed['name']), getattr(tk, closed['spin']))
            if closed_key not in closed_lines:
                closed_lines[closed_key] = batched_wigners.synthesis(
                    getattr(tk, closed['leg'])[None, :] * closed['transform'], self._theta, closed['spins'],
                    getattr(tk, closed['spin']), nthreads)
            open_key = (getattr(tk, opened['name']), getattr(tk, opened['spin']))
            integrand = signs[:, None] * Xi[(i, k)][None, :] * closed_lines[closed_key]
            integrands[open_key] = integrands.get(open_key, 0.) + integrand
            open_legs[open_key] = getattr(tk, opened['leg'])
        result = np.zeros(self.lmax_ivf + 1)
        for (leg_name, open_spin), integrand in integrands.items():
            transform = self._batched_adjoint(integrand, opened['spins'], open_spin, self.lmax_ivf, nthreads)
            result += open_legs[(leg_name, open_spin)] * np.sum(opened['transform'] * transform, axis=0)
        return (-1) ** (ti.sL % 2) * result

    def _accumulate_nu_block(self, L: int, Mps: np.ndarray, weights: np.ndarray, first_terms: list,
                             open_lines: list, nu: dict, nthreads: int):
        """Adds the M' of one block to nu[open_line] (unnormalized), for each open line in open_lines"""
        spins_L = sorted({t.sL for t in self._terms})
        d_L_plus = {s: self._d_Lp(L, Mps, s, nthreads) for s in spins_L}  # d^L_{M', s}
        d_L_minus = {s: self._d_Lp(L, -Mps, s, nthreads) for s in spins_L}  # d^L_{-M', s}
        all_signs = weights * np.where(Mps % 2 == 0, 1., -1.)
        for i in first_terms:
            ti = self._terms[i]
            kept = (np.abs(Mps + ti.s2) <= self.lmax_ivf) & (np.abs(Mps - ti.s1) <= self.lmax_ivf)
            if not np.any(kept):
                continue
            Mps_kept, signs = Mps[kept], all_signs[kept]
            U = self._U(i, L, Mps_kept, {s: d[kept] for s, d in d_L_plus.items()}, nthreads)
            V = self._V(i, L, Mps_kept, {s: d[kept] for s, d in d_L_minus.items()}, nthreads)
            for open_line in open_lines:
                nu[open_line] += self._open_line(i, Mps_kept, signs, U, V, open_line, nthreads)

    def _resolved_n1_at(self, L: int, normalized: bool = False, use_symmetries: bool = True, open_line: str = 'l3',
                        block_size: int = 128, nthreads: int = 0):
        """nu_L(l), the n1 bias resolved in the CMB multipole l of one line of its ring, for 0 <= l <= lmax_ivf, shape
        (lmax_ivf + 1,), kappa units

        Args:
            L: the lensing multipole of the two QEs of the n1 ring, 1 <= L <= lmax_qlm
            normalized: if False (default), for the unnormalized QE, sum_l nu_L(l) = 2 (2L + 1) n^(1)_L; if True,
                        divided by R_L^2, sum_l nu_L(l) = 2 (2L + 1) N1_L
            use_symmetries: if True (default), the reduced sum of n_matrix_row, with the average of the two openings
                            (the only exact combination there). If False, the full sum over all terms and M', with
                            the line open_line left open (for checks, about 1.5 times slower).
            open_line: 'l3' or 'l4', the line left open without the symmetries (the same nu_L)
            block_size: number of M' done together in each ducc0 transform (memory grows with it)
            nthreads: number of threads of the ducc0 transforms (0, the default: all hardware threads)"""
        assert 1 <= L <= self.lmax_qlm, L
        assert open_line in ('l3', 'l4'), open_line
        assert self.cl_kk.size == self.lmax_qlm + 1, 'cl_kk must extend to lmax_qlm'
        if self.lmax_qlm < 2 * self.lmax_ivf:
            warnings.warn('_resolved_n1_at: lmax_qlm = %d < 2 lmax_ivf = %d truncates the sum over K' % (
                self.lmax_qlm, 2 * self.lmax_ivf))
        first_terms, Mps, weights = self._sum_plan(L, use_symmetries)
        open_lines = ['l3', 'l4'] if use_symmetries else [open_line]
        nu = {line: np.zeros(self.lmax_ivf + 1) for line in open_lines}
        for start in range(0, Mps.size, block_size):
            block = slice(start, start + block_size)
            self._accumulate_nu_block(L, Mps[block], weights[block], first_terms, open_lines, nu, nthreads)
        average = sum(nu.values()) / len(open_lines)
        # 2 (definition of nu) x 1/16 (as in n_matrix_row; the 1/(2 pi) of the K adjoint is in _correlation_function)
        result = average * 2. / 16.
        if normalized:
            result /= self.response()[L] ** 2
        return result

    def _resolved_response_at(self, L: int):
        """A_L(l) for one L, 0 <= l <= lmax_ivf, as mMatrixTT._resolved_response()[:, L] without all the other L (the
        d^L tables of all L on the nodes cost minutes at lmax_qlm = 7000)"""
        d_L = {(s1, s2): self._d_Lp(L, np.array([s1]), s2, 0)[0] for s1 in (-1, 1) for s2 in (-1, 1)}
        lensing_factors = [ti.c[L] * tj.c[L] * d_L[(ti.sL, tj.sL)] for (ti, tj) in self._term_pairs]
        return self._transform_to_l(lensing_factors)

    def _resolved_signal_at(self, L: int, normalized: bool = False):
        """R_L C^kk_L A_L(l) for 0 <= l <= lmax_ivf, the signal part of (2L + 1) J^phi_{Ll}: sum_l = 2 (2L + 1) R_L^2 C^kk_L
        (unnormalized QE), divided by R_L^2 if normalized"""
        result = self.response()[L] * self.cl_kk[L] * self._resolved_response_at(L)
        if normalized:
            result /= self.response()[L] ** 2
        return result
