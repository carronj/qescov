"""Reduced triangle t_{L L' K} of the first-order cross-L n(0) lensing modulation, TT, full sky, one row (all L and K
at fixed L') at a time, with Wigner transforms; and the covariance of the lensing spectrum it gives.

What is computed
----------------
The QE pairs g_L x g_L' and g_-L x g_-L' each contract to the reconstruction noise with one lensed contraction, a
triangle T_{L L' K} = Tr(g_L g_L' f_K) (the response of the noise of g_L g_L' to kappa_K), and a wavy line joins the
two triangles (QEfeynman.tex, Sec. 'Cross-L n(0) lensing modulation' and Appendix 'First-order cross-L n(0) lensing
modulation on the full sky'). On the full sky T_{L L' K} = (-1)^M_K (L L' K; M M' -M_K) t_{L L' K}, with the reduced
triangle

    t_{L L' K} = sum_{l1 l2 l3} (-1)^(l1 + l2 + l3) {L L' K; l3 l1 l2} s_{l1 l2 L} s_{l2 l3 L'} s_{l3 l1 K},

with s the whitened TT kernel of qescov.m_matrix_tt (optimal weights: QE legs and lensing insertion alike, kappa
units). The covariance of the unnormalized lensing spectra (C^kk in kappa units) is

    Cov^mod(C_L, C_L') = MULTIPLICITY / ((2L + 1)(2L' + 1)) sum_K C^kk_K t_{L L' K}^2,      MULTIPLICITY = 2,

nonzero for |L - L'| <= K <= L + L', L + L' + K even; divide by R_L^2 R_L'^2 for the normalized QE.

Multiplicity. At fixed kappa, the noise of a QE pair is n0_{L L'}(kappa) = 1/2 Tr(g_L S g_L' S), with
S = 1 + f_K kappa_K the contraction of two maps, so that its first order is T_{L L' K} kappa_K (the 1/2 of each QE, and
the choice of the lensed one of the two lines, are inside T). The four QEs of C_L C_L' make two such pairs in two
ways, (L, L')(-L, -L') and (L, -L')(-L, L'), and the average over kappa joins the two first-order factors:

    Cov^mod(g_L g_-L, g_L' g_-L') = sum_K C^kk_K [T_{L L' K} T_{-L -L' -K} + T_{L -L' K} T_{-L L' -K}],

with T_{-L -L' -K} = T*_{L L' K}. Both terms give sum_{M M' M_K} |T|^2 = t_{L L' K}^2 (the 3j squared sum to 1), hence
MULTIPLICITY = 2 (module constant, used by cov_t_matrix_row). It is the only first-order diagram with this pair
structure, and RD-N0 does not remove it (its lensed contractions join the two spectra).

How it is computed (QEfeynman.tex, Appendix 'Reduced triangle as nested 1D integrals')
---------------------------------------------------------------------------------------
Write the kernel as six separable zero-spin terms, s_{l1 l2 L} = sum_i c^i_L (l1 l2 L; 0 0 0) a^i_l1 b^i_l2 (below).
The 3j of the lensing vertex and the 6j recouple into a sum over M of three 3j (DLMF 34.5.23), and

    t_{L L' K} = 1/4 sum_{ijk} c^i_L c^j_L' c^k_K sum_{M=-min(L,L')}^{min(L,L')} (L L' K; M -M 0) tau^{ijk}_{LM},
    tau^{ijk}_{LM}   = int dx  xi1^{ik}(x) d^L_{-M 0}(x) Phi^{ijk}_M(x),
    Phi^{ijk}_M(x)   = sum_l2 b^i_l2 a^j_l2 u^{jk}_M(l2) d^l2_{M 0}(x),
    u^{jk}_M(l2)     = int dy  xi3^{jk}(y) d^L'_{M 0}(y) d^l2_{M 0}(y),
    xi1^{ik}(x)      = sum_l1 a^i_l1 b^k_l1 P_l1(x),      xi3^{jk}(y) = sum_l3 b^j_l3 a^k_l3 P_l3(y),

where i is the QE leg at L (CMB legs l1, l2), j the QE leg at L' (l2, l3) and k the lensing insertion at K (l3, l1).
tau_{L,-M} = tau_{LM}, so only M >= 0 is computed. At fixed L', for each M: one adjoint transform per distinct xi3
gives u for all l2; one synthesis per (b^i, k), summed over j beforehand, gives Phi; the products xi1 Phi are summed
over the terms i and k with the same L- and K-dependence of c, and one adjoint transform per such class gives tau for
all L. The M play the role of the m of a spherical harmonic transform, and a block of M is one multi-threaded ducc0
call (qescov.utils.batched_wigners), as for the n1 rows. Finally, for each L, the 3j (K L L'; 0 M -M) for all K come
from one recursion per M (ducc0.misc.wigner3j_int), and the sum over M is a small matrix-vector product.

The six zero-spin terms. With w_l = l(l + 1), h_l = sqrt((2l + 1) F_l), k_l = C_l h_l (C_l = cl_tt_kernel), and
c0_L = 2 sqrt((2L + 1) / 16pi) / w_L (kappa units),

    s_{l1 l2 L} = c0_L (l1 l2 L; 0 0 0) [C_l1 (w_L + w_l1 - w_l2) + C_l2 (w_L + w_l2 - w_l1)] h_l1 h_l2,

i.e. the terms (c_L, a, b) = (c0 w_L, k, h), (c0, w k, h), (-c0, k, w h) and their mirrors (c0 w_L, h, k),
(c0, h, w k), (-c0, w h, k). The c_L of each term is c0_L times w_L (class 'w') or times +-1 (class '1').

Assumptions: those of qescov.m_matrix_tt (optimal weights, S_d = 1, full sky, isotropic filtering, temperature only,
kappa units). The quadrature of mMatrixTT, exact to degree 2 lmax_ivf + lmax_qlm, is exact here too.

Cost: about 40 transforms per M, 0 <= M <= L', on top of which the 3j recursions, about sum_L min(L, L') of them.

Example
-------
    from qescov.t_matrix_tt import tMatrixTT
    ttt = tMatrixTT(nlev_t=5., beam_fwhm=1., lmin_ivf=500, lmax_ivf=3500, lmax_qlm=7000)
    t = ttt.t_matrix_row(100, Lmax=2000)         # t[L, K] = t_{L, 100, K}, 0 <= L <= 2000, 0 <= K <= lmax_qlm
    cov = ttt.cov_t_matrix_row(100, Lmax=2000)    # Cov^mod(C_L, C_100) of the normalized QE, 0 <= L <= 2000
"""
import numpy as np
from ducc0.misc import wigner3j_int

from qescov.utils import batched_wigners
from qescov.m_matrix_tt import _correlation_function
from qescov.n_matrix_tt import nMatrixTT

# Number of equal diagrams of the modulation term, each giving sum_K C^kk_K t_{L L' K}^2 after the sums over M, M',
# M_K: the four QEs of C_L C_L' make two QE pairs, one QE from each spectrum, in 2 ways, (L, L')(-L, -L') and
# (L, -L')(-L, L'). Within a pair, the 2 pairings of its four maps and the 2 choices of the lensed line, with the 1/2
# of each QE, are inside the triangle T (first order of its noise, 1/2 Tr(g_L S g_L' S) -> T_{L L' K} kappa_K).
MULTIPLICITY = 2.


class _ZeroSpinTerm:
    """One term c_L (l1 l2 L; 0 0 0) a_l1 b_l2 of the whitened kernel, with c_L = sign x c0_L x (w_L or 1)"""

    def __init__(self, sign: float, c_class: str, a_name: str, b_name: str):
        self.sign = sign
        self.c_class = c_class  # 'w': c_L = sign c0_L w_L; '1': c_L = sign c0_L
        self.a_name = a_name
        self.b_name = b_name


_ZERO_SPIN_TERMS = [
    _ZeroSpinTerm(+1., 'w', 'k', 'h'), _ZeroSpinTerm(+1., '1', 'wk', 'h'), _ZeroSpinTerm(-1., '1', 'k', 'wh'),
    _ZeroSpinTerm(+1., 'w', 'h', 'k'), _ZeroSpinTerm(+1., '1', 'h', 'wk'), _ZeroSpinTerm(-1., '1', 'wh', 'k'),
]


class tMatrixTT(nMatrixTT):
    """Reduced triangle t_{L L' K} of the cross-L n(0) lensing modulation, one row at fixed L' at a time.

    A subclass of qescov.n_matrix_tt.nMatrixTT, with the same arguments, filter, quadrature and response R_L (and
    its n1 and adjacent-ring methods). Everything is in convergence (kappa) units."""

    def _setup_quadrature(self):
        """The nodes and terms of nMatrixTT, the CMB legs of the zero-spin terms, and the correlation functions
        xi1 and xi3 of the triangle (sum_l of a product of two legs times P_l)"""
        super()._setup_quadrature()
        ells = np.arange(self.lmax_ivf + 1, dtype=float)
        w_ells = ells * (ells + 1.)
        h = np.sqrt((2. * ells + 1.) * self.filter)
        k = self.cl_tt_kernel * h
        self._legs = {'h': h, 'k': k, 'wh': w_ells * h, 'wk': w_ells * k}

        Ls = np.arange(self.lmax_qlm + 1, dtype=float)
        c0 = np.zeros(self.lmax_qlm + 1)
        c0[1:] = 2. * np.sqrt((2. * Ls[1:] + 1.) / (16. * np.pi)) / (Ls[1:] * (Ls[1:] + 1.))
        self._c_of_class = {'w': c0 * Ls * (Ls + 1.), '1': c0}

        self._leg_products = {}  # (name, name): sum_l leg_l leg'_l P_l on the nodes, symmetric in the names
        for first in self._legs:
            for second in self._legs:
                key = tuple(sorted((first, second)))
                if key not in self._leg_products:
                    product = self._legs[first] * self._legs[second]
                    self._leg_products[key] = _correlation_function(product, self._theta, 0, 0)

    def _leg_correlation(self, first: str, second: str):
        return self._leg_products[tuple(sorted((first, second)))]

    # --- tau^{L'}_{LM} ---

    def _u_block(self, Lp: int, Ms: np.ndarray, nthreads: int):
        """u_M(l2) = int dy xi3(y) d^L'_{M0}(y) d^l2_{M0}(y) for each distinct xi3, shape (Ms.size, lmax_ivf + 1)"""
        d_Lp = self._d_Lp(Lp, Ms, 0, nthreads)  # d^L'_{M 0} on the nodes
        u = {}
        for tj in _ZERO_SPIN_TERMS:
            for tk in _ZERO_SPIN_TERMS:
                key = tuple(sorted((tj.b_name, tk.a_name)))
                if key not in u:
                    integrand = self._leg_correlation(*key)[None, :] * d_Lp
                    u[key] = self._batched_adjoint(integrand, Ms, 0, self.lmax_ivf, nthreads)
        return u

    def _tau_block(self, Lp: int, Ms: np.ndarray, Lmax: int, nthreads: int):
        """tau^{class_i, class_k}_{LM} = sum over the terms i, k of these classes of sign_i sign_k tau^{ijk}_{LM},
        summed over j with c^j_L', for the M in Ms; dict of arrays of shape (Ms.size, Lmax + 1)"""
        u = self._u_block(Lp, Ms, nthreads)
        integrands = {(ci, ck): np.zeros((Ms.size, self._theta.size)) for ci in ('w', '1') for ck in ('w', '1')}
        b_names = sorted({ti.b_name for ti in _ZERO_SPIN_TERMS})
        for tk in _ZERO_SPIN_TERMS:
            # sum_j c^j_L' a^j_l2 u^{jk}_M(l2), then one synthesis per leg b^i
            summed_over_j = 0.
            for tj in _ZERO_SPIN_TERMS:
                c_j = tj.sign * self._c_of_class[tj.c_class][Lp]
                summed_over_j = summed_over_j + c_j * self._legs[tj.a_name][None, :] * u[
                    tuple(sorted((tj.b_name, tk.a_name)))]
            for b_name in b_names:
                phi = batched_wigners.synthesis(self._legs[b_name][None, :] * summed_over_j, self._theta, Ms, 0,
                                                nthreads)
                for ti in _ZERO_SPIN_TERMS:
                    if ti.b_name == b_name:
                        xi1 = self._leg_correlation(ti.a_name, tk.b_name)
                        integrands[(ti.c_class, tk.c_class)] += ti.sign * tk.sign * xi1[None, :] * phi
        return {classes: self._batched_adjoint(integrand, -Ms, 0, Lmax, nthreads)
                for classes, integrand in integrands.items()}

    def _tau_row(self, Lp: int, Lmax: int = None, block_size: int = 64, nthreads: int = 0):
        """tau^{L'}_{LM} for 0 <= L <= Lmax, 0 <= M <= min(L', lmax_ivf), per pair of classes (c_L, c_K) of the terms
        i and k; dict of arrays of shape (Lmax + 1, number of M). Zero for M > L. Args as in t_matrix_row."""
        Lmax = self.lmax_qlm if Lmax is None else Lmax
        assert 1 <= Lp <= self.lmax_qlm and Lmax <= self.lmax_qlm, (Lp, Lmax)
        Ms = np.arange(0, min(Lp, self.lmax_ivf) + 1)  # d^l2_{M0} vanishes for M > l2 <= lmax_ivf
        tau = {(ci, ck): np.zeros((Lmax + 1, Ms.size)) for ci in ('w', '1') for ck in ('w', '1')}
        for start in range(0, Ms.size, block_size):
            block = slice(start, start + block_size)
            for classes, values in self._tau_block(Lp, Ms[block], Lmax, nthreads).items():
                tau[classes][:, block] = values.T
        return tau

    # --- t_{L L' K} ---

    def t_matrix_row(self, Lp: int, Lmax: int = None, block_size: int = 64, nthreads: int = 0):
        """t_{L L' K} at fixed L', as an array t[L, K] of shape (Lmax + 1, lmax_qlm + 1); K > lmax_qlm is dropped

        Nonzero for |L - L'| <= K <= L + L' and L + L' + K even.

        Args:
            Lp: the fixed L'
            Lmax: largest L of the row (default lmax_qlm)
            block_size: number of M done together in each ducc0 transform (memory grows with it)
            nthreads: number of threads of the ducc0 transforms (0, the default: all hardware threads)"""
        Lmax = self.lmax_qlm if Lmax is None else Lmax
        tau = self._tau_row(Lp, Lmax, block_size, nthreads)
        n_Ms = next(iter(tau.values())).shape[1]
        Kmax = self.lmax_qlm
        # t_class_k[L, K] = sum_{class i} c_L^{class i} sum_M (2 - delta_M0) (K L L'; 0 M -M) tau^{class i, class k}_LM
        t_of_class_k = {ck: np.zeros((Lmax + 1, Kmax + 1)) for ck in ('w', '1')}
        for L in range(1, Lmax + 1):
            for M in range(0, min(L, Lp, n_Ms - 1) + 1):
                Kmin, threej = wigner3j_int(L, Lp, M, -M)  # (K L L'; 0 M -M) = (L L' K; M -M 0), K >= Kmin
                n_K = min(threej.size, Kmax + 1 - Kmin)
                if n_K <= 0:
                    continue
                # M and -M together: (L L' K; -M M 0) = (-1)^(L + L' + K) (L L' K; M -M 0) and tau_{L,-M} = tau_LM,
                # so they add up for L + L' + K even and cancel for odd: keep the even K only, with weight 2 (M > 0)
                first_even = (L + Lp + Kmin) % 2
                weight = 1. if M == 0 else 2.
                for ck in ('w', '1'):
                    amplitude = sum(self._c_of_class[ci][L] * tau[(ci, ck)][L, M] for ci in ('w', '1'))
                    t_of_class_k[ck][L, Kmin + first_even:Kmin + n_K:2] += weight * amplitude * threej[first_even:n_K:2]
        # c^j_L' already entered the sum over j in _tau_block
        t = sum(t_of_class_k[ck] * self._c_of_class[ck][None, :] for ck in ('w', '1'))
        return t / 4.

    def cov_t_matrix_row(self, Lp: int, Lmax: int = None, normalized: bool = True, block_size: int = 64,
                         nthreads: int = 0):
        """Cov^mod(C_L, C_L') = MULTIPLICITY / ((2L + 1)(2L' + 1)) sum_K C^kk_K t_{L L' K}^2, 0 <= L <= Lmax at fixed L'

        The full first-order modulation term, with its MULTIPLICITY = 2 equal diagrams (module constant): nothing else
        is to be added for it.

        Args:
            normalized: if True (default), for the spectrum of the normalized QE (divided by R_L^2 R_L'^2); if False,
                        for the unnormalized QE
            Lp, Lmax, block_size, nthreads: as in t_matrix_row"""
        Lmax = self.lmax_qlm if Lmax is None else Lmax
        t = self.t_matrix_row(Lp, Lmax, block_size, nthreads)
        Ls = np.arange(Lmax + 1, dtype=float)
        cov = MULTIPLICITY * (t ** 2 @ self.cl_kk) / ((2. * Ls + 1.) * (2. * Lp + 1.))
        if normalized:
            R = self.response()
            cov[1:] /= R[1:Lmax + 1] ** 2 * R[Lp] ** 2
        return cov
