"""Adjacent-ring matrix m_{LL'} of the temperature (TT) lensing quadratic estimator, and the covariance of the lensing
spectrum it gives, on the full sky.

What is computed
----------------
The TT quadratic estimator (QE) filters the temperature map with F_l = 1 / C^tot_l, C^tot_l = C^len_l + N_l / b_l^2
(C^len the lensed spectrum), on lmin <= l <= lmax. As in the notes (QEfeynman_noClaude.tex), we work with whitened kernels (maps divided by sqrt(C^tot_l)). For
optimal weights the whitened QE weight and the whitened lensing response are the same kernel,

    g~_{l1 l2 L} = f~_{l1 l2 L} = s_{l1 l2 L} = sqrt(F_l1 F_l2) f_{l1 l2 L},

with f_{l1 l2 L} the TT response kernel (phi units here; kappa below),

    f_{l1 l2 L} = sqrt((2l1 + 1)(2l2 + 1)(2L + 1) / 16pi) (l1 l2 L; 0 0 0)
                  x [C_l1 (L(L+1) + l1(l1+1) - l2(l2+1)) + C_l2 (L(L+1) + l2(l2+1) - l1(l1+1))],

where C_l is the gradient-lensed spectrum, which gives the response of the lensed CMB to the lensing field.

s is the lensing signal-to-noise per pair of CMB modes. With it,

    A_L(l) = sum_l' s_{l' l L}^2,      R_L = sum_l A_L(l) / (2 (2L + 1)),      m_{LL'} = 1/2 sum_l A_L(l) A_L'(l) / (2l + 1).

R_L is the QE response (inverse of the unnormalized N0). m_{LL'} is one adjacent 4-ring summed over M and M'
(Eq. (mmat_closed) of the note): around the ring, the two QEs of each spectrum sit next to each other.
Everything is in convergence (kappa) units: s carries a factor 2 / (L(L+1)).

From m to the covariance of the lensing spectrum
------------------------------------------------
The adjacent rings at zeroth, first and second order in the lensing are all m_{LL'} times per-L factors. For the
spectrum of the normalized QE, C_L = sum_M |kappa_hat_LM|^2 / (2L + 1) with kappa_hat_LM = g_LM / R_L, with C^kk_L
the lensing spectrum and N_L = 1 / R_L the reconstruction noise,

    Cov^(0)(C_L, C_L') = 4 m_{LL'} N_L N_L'                         / ((2L + 1)(2L' + 1) R_L R_L')
    Cov^(1)(C_L, C_L') = 8 m_{LL'} (C^kk_L N_L' + N_L C^kk_L')      / ((2L + 1)(2L' + 1) R_L R_L')
    Cov^(2)(C_L, C_L') = 8 m_{LL'} C^kk_L C^kk_L'                   / ((2L + 1)(2L' + 1) R_L R_L')

i.e. 4 m [1 + 2(x + y) + 2xy] / ((2L + 1)(2L' + 1)) for the unnormalized QE g_LM, with x = R_L C^kk_L and
y = R_L' C^kk_L'. The multiplicities count the equal diagrams (each QE carries 1/2, and a QE lensed within itself
gives x, its 1/2 included; the insertion at the end of its wavy line then acts as that QE):
    - zeroth order: 2 adjacent cyclic orders of the four QEs x 16 pairings x (1/2)^4 = 2 rings;
    - first order: 2 QEs (g_L or g_-L) x 8 pairings of the other three x 2 lines on which the insertion makes the
      ring adjacent x (1/2)^3 = 4 rings per x, and likewise for y. (The third line gives the n-like ring instead.)
    - second order: 4 choices of the two QEs lensed within themselves x 2 pairings x 2 attachments x (1/2)^2 = 4
      rings (Eq. (adjacent_count) of the note);
each ring giving 2 m_{LL'} after the sums over M and M' (Sigma_MM' Tr = 2 m). RD-N0 removes the zeroth and first
orders (in both, the two QEs of one spectrum are joined by a plain contraction); only the second order remains.
The factors 4, 8, 8 are the module constant MULTIPLICITY, used by cov_m_matrices and cov_m_matrices_binned.

Binned spectra C_b = sum_L binning[b, L] C_L: the per-L factors are inside the sums over L and L', so they are put
into the bin weights, h^N_L = N_L / ((2L + 1) R_L) and h^C_L = C^kk_L / ((2L + 1) R_L).

Assumptions
-----------
1. Optimal weights: the QE weight is the lensing response, with the same spectrum (cl_tt_kernel, default: the
   gradient-lensed FFP10 spectrum) and filtered by the same F_l on both legs. This is what makes g~ = f~ = s, and the
   multiplicities rely on it (the insertion at the end of a wavy line acts as the QE it replaces). The filter uses
   the lensed spectrum (cl_tt_filter).
2. The filter is the true data covariance: plain contractions of the whitened maps are the identity (S_d = 1 in the
   note). Full sky, isotropic filtering, white noise and a Gaussian beam, no mask; temperature only.
3. Lensing to leading order in each insertion: a lensed contraction is f kappa, so the orders 0, 1, 2 are those of an
   expansion in C^kk, and the ring itself (m) is zeroth order in C^kk.
4. Real reduced weights symmetric in l1 <-> l2 (true for TT), so that the two adjacent rings and their conjugates are
   all equal to 2 m_{LL'} after the sums over M and M', and A_L(l) is the same with either CMB leg summed.
5. Normalized QEs with the analytic response: kappa_hat = g / R_L, and N_L = 1 / R_L.
6. Only the adjacent-ring family is computed. Not included: the Gaussian and n-like (alternating) rings, the
   disconnected terms, the cross-L n0 lensing modulation and the six-rings (see the note).

How it is computed (Wigner transforms instead of 3j sums)
---------------------------------------------------------
1. The kernel is written as a sum of four separable terms, each a product c_L a_l1 b_l2 (l1 l2 L; s1 s2 sL), using
       (L(L+1) + l1(l1+1) - l2(l2+1)) (l1 l2 L; 0 0 0) = -sqrt(L(L+1) l1(l1+1)) [(l1 l2 L; 1 0 -1) + (l1 l2 L; -1 0 1)]
   (valid for l1 + l2 + L even; for odd sums both sides vanish). With s = +1 or -1, for the whitened kernel s:
       spins (s, 0, -s):  c_L = -sqrt(L(L+1)(2L+1) / 16pi),  a_l = sqrt((2l+1) l(l+1) F_l) C_l,  b_l = sqrt((2l+1) F_l)
       spins (0, s, -s):  same c_L,                          a_l = sqrt((2l+1) F_l),  b_l = sqrt((2l+1) l(l+1) F_l) C_l
   and c_L is multiplied by 2 / (L(L+1)) for kappa.
2. A product of two 3j symbols with the same multipoles is an integral of three Wigner d-functions, so that the sum
   over l' becomes a correlation function. For each pair (i, j) of separable terms,
       A_L(l) = 1/2 sum_ij c^i_L c^j_L b^i_l b^j_l  int_{-1}^{1} dmu  xi^ij(mu) d^L_{sL^i sL^j}(mu) d^l_{s2^i s2^j}(mu),
       xi^ij(mu) = sum_l' a^i_l' a^j_l' d^l'_{s1^i s1^j}(mu).
   The xi^ij are computed once (forward transforms). For each L, one adjoint transform per pair gives A_L(l) for all l
   at once. For a bin, d^L is replaced by its weighted sum over L, one forward transform per bin. For R_L, the sum over
   l is a forward transform too, and one adjoint transform per pair gives R_L for all L.
   Gauss-Legendre quadrature with (2 lmax + Lmax) / 2 + 1 nodes is exact for these polynomial integrands.

Accuracy and cost: each spin-1 term is ~ l / L larger than the kernel they sum to, so the result loses digits by
cancellation at low L. The relative error of m_{LL'} against exact 3j sums is ~ 2e-6 at L = 1, ~ 2e-8 for L >= 10
and ~ 2e-10 for L >= 100 (l in [100, 1500]). For the default parameters, the unbinned matrices take about 40 s, the
binned ones a few seconds.

Example
-------
    from qescov.m_matrix_tt import mMatrixTT, uniform_binning
    mtt = mMatrixTT(nlev_t=5., beam_fwhm=1., lmin_ivf=500, lmax_ivf=3500, lmax_qlm=2000)
    m = mtt.m_matrix()                         # shape (lmax_qlm + 1, lmax_qlm + 1)
    cov0, cov1, cov2 = mtt.cov_m_matrices()    # adjacent-ring covariance of C_L at orders 0, 1, 2
    response = mtt.response()                  # R_L

    binning = uniform_binning([2, 10, 30, 100, 300, 1000, 2001], lmax_qlm=2000)   # (nbins, lmax_qlm + 1)
    cov0_b, cov1_b, cov2_b = mtt.cov_m_matrices_binned(binning)                 # much faster than binning
"""
import numpy as np
from lenspyx.utils import get_ffp10_cls
from lenspyx.wigners import get_thgwg, wignerpos, wignercoeff, wignerdl

# Multiplicities of the adjacent ring in the covariance of the normalized QE spectrum, per order in the lensing:
#     Cov^(0) = MULTIPLICITY[0] m_LL' h^N_L h^N_L'
#     Cov^(1) = MULTIPLICITY[1] m_LL' (h^C_L h^N_L' + h^N_L h^C_L')
#     Cov^(2) = MULTIPLICITY[2] m_LL' h^C_L h^C_L'
# with h^N_L = N_L / ((2L + 1) R_L), h^C_L = C^kk_L / ((2L + 1) R_L). Each is (number of equal rings) x 2, since a ring
# summed over M and M' is 2 m_LL' (see the module docstring for the counts). They assume optimal weights.
MULTIPLICITY = {
    0: 4.,  # 2 rings: 2 adjacent cyclic orders x 16 pairings x (1/2)^4
    1: 8.,  # 4 rings per x (or y): 2 QEs lensed within themselves x 8 pairings x 2 lines x (1/2)^3
    2: 8.,  # 4 rings: 4 choices of the lensed QEs x 2 pairings x 2 attachments x (1/2)^2, Eq. (adjacent_count)
}


class _SeparableTerm:
    """One term c_L a_l1 b_l2 (l1 l2 L; s1 s2 sL) of a kernel.

    a_name and b_name label the shapes of a_l and b_l, so that terms with the same legs can be summed before a
    transform."""

    def __init__(self, c: np.ndarray, a: np.ndarray, b: np.ndarray, a_name: str, b_name: str, spins: tuple):
        self.c = c
        self.a = a
        self.b = b
        self.a_name = a_name
        self.b_name = b_name
        self.s1, self.s2, self.sL = spins


class mMatrixTT:
    """Adjacent-ring matrix m_{LL'} of the full-sky TT lensing QE and its covariance, from Wigner transforms.

    Args:
        nlev_t: white noise level of the temperature map, in muK-arcmin
        beam_fwhm: Gaussian beam full width at half maximum, in arcmin
        lmin_ivf: smallest CMB multipole used in the QE
        lmax_ivf: largest CMB multipole used in the QE
        lmax_qlm: largest lensing multipole L of the matrices
        cl_tt_kernel: CMB temperature spectrum in the QE weights and in the lensing responses
                      (default: gradient-lensed FFP10 spectrum), in muK^2, starting at l = 0
        cl_tt_filter: CMB temperature spectrum in the filter F_l = 1 / (C_l + N_l / b_l^2)
                      (default: lensed FFP10 spectrum), in muK^2, starting at l = 0
        cl_kk: lensing convergence spectrum C^kk_L entering the covariances, starting at L = 0 (default: FFP10)

    Everything is in convergence (kappa) units. See 'Assumptions' in the module docstring (optimal weights, in short).
    """

    def __init__(self, nlev_t: float = 5., beam_fwhm: float = 1., lmin_ivf: int = 500, lmax_ivf: int = 3500,
                 lmax_qlm: int = 2000, cl_tt_kernel: np.ndarray = None, cl_tt_filter: np.ndarray = None,
                 cl_kk: np.ndarray = None):
        assert lmax_qlm <= 2 * lmax_ivf, 'no QE response beyond L = 2 lmax_ivf'
        self.nlev_t = nlev_t
        self.beam_fwhm = beam_fwhm
        self.lmin_ivf = lmin_ivf
        self.lmax_ivf = lmax_ivf
        self.lmax_qlm = lmax_qlm

        cls_unl, cls_len, cls_gradlen = get_ffp10_cls()
        if cl_tt_kernel is None:
            cl_tt_kernel = cls_gradlen['tt']
        if cl_tt_filter is None:
            cl_tt_filter = cls_len['tt']
        if cl_kk is None:
            Ls = np.arange(lmax_qlm + 1, dtype=float)
            cl_kk = (0.5 * Ls * (Ls + 1.)) ** 2 * cls_unl['pp'][:lmax_qlm + 1]
        self.cl_tt_kernel = np.copy(cl_tt_kernel[:lmax_ivf + 1])
        self.cl_tt_filter = np.copy(cl_tt_filter[:lmax_ivf + 1])
        self.cl_kk = np.copy(cl_kk[:lmax_qlm + 1])
        self.filter = self._inverse_variance_filter()

        self._setup_quadrature()
        self._resolved_response_cache = None  # A_L(l), computed on first use
        self._response_cache = None  # R_L, computed on first use

    # --- Spectra and filter ---

    def _noise_spectrum(self):
        """Beam-deconvolved white noise spectrum N_l / b_l^2, in muK^2"""
        ells = np.arange(self.lmax_ivf + 1)
        beam_sigma = np.deg2rad(self.beam_fwhm / 60.) / np.sqrt(8. * np.log(2.))
        beam = np.exp(-0.5 * ells * (ells + 1.) * beam_sigma ** 2)
        return np.deg2rad(self.nlev_t / 60.) ** 2 / beam ** 2

    def _inverse_variance_filter(self):
        """F_l = 1 / (C_l + N_l / b_l^2) for lmin_ivf <= l <= lmax_ivf, zero elsewhere"""
        fal = 1. / (self.cl_tt_filter + self._noise_spectrum())
        fal[:self.lmin_ivf] = 0.
        return fal

    # --- The whitened TT kernel s = sqrt(F_l1 F_l2) f as four separable spin-1 terms ---

    def _whitened_kernel_terms(self):
        """The four separable terms of the whitened kernel s_{l1 l2 L} = sqrt(F_l1 F_l2) f_{l1 l2 L}, kappa units"""
        ells = np.arange(self.lmax_ivf + 1, dtype=float)
        Ls = np.arange(self.lmax_qlm + 1, dtype=float)
        root_filter = np.sqrt(self.filter)

        # c_L of the phi kernel, times 2 / (L (L + 1)) for kappa (phi = 2 kappa / (L (L + 1))); zero at L = 0
        c = -np.sqrt(Ls * (Ls + 1.) * (2. * Ls + 1.) / (16. * np.pi))
        c[1:] *= 2. / (Ls[1:] * (Ls[1:] + 1.))
        gradient_leg = np.sqrt((2. * ells + 1.) * ells * (ells + 1.)) * self.cl_tt_kernel * root_filter
        plain_leg = np.sqrt(2. * ells + 1.) * root_filter

        terms = []
        for s in (1, -1):
            terms.append(_SeparableTerm(c, a=gradient_leg, b=plain_leg, a_name='gradient', b_name='plain',
                                        spins=(s, 0, -s)))
            terms.append(_SeparableTerm(c, a=plain_leg, b=gradient_leg, a_name='plain', b_name='gradient',
                                        spins=(0, s, -s)))
        return terms

    # --- A_L(l) and R_L from Wigner transforms ---

    def _setup_quadrature(self):
        """Gauss-Legendre nodes, the pairs (i, j) of separable terms of s, and their correlation functions xi^ij (step 1)

        A_L(l) = sum_l' s_{l' l L}^2 is a sum over pairs of terms of the two factors s."""
        self._terms = self._whitened_kernel_terms()
        self._term_pairs = [(ti, tj) for ti in self._terms for tj in self._terms]

        # Exact for integrands of degree 2 lmax_ivf + lmax_qlm
        n_nodes = (2 * self.lmax_ivf + self.lmax_qlm) // 2 + 1
        self._theta, self._mu_weights = get_thgwg(n_nodes)

        # xi^ij on the nodes, independent of L
        self._xis = [_correlation_function(ti.a * tj.a, self._theta, ti.s1, tj.s1) for (ti, tj) in self._term_pairs]

    def _transform_to_l(self, lensing_factors):
        """1/2 sum_ij b^i_l b^j_l int dmu xi^ij(mu) lensing_factors[ij](mu) d^l_{s2^i s2^j}(mu), for all l (step 2)

        lensing_factors[ij] is the lensing-multipole part of pair ij on the nodes: c^i_L c^j_L d^L_{sL^i sL^j} for
        one L, or its weighted sum over L for a bin. Pairs sharing b^i_l b^j_l and the spins (s2^i, s2^j) are summed
        before the adjoint transform (9 transforms instead of 16)."""
        integrands = {}
        b_products = {}
        for (ti, tj), xi, lensing_factor in zip(self._term_pairs, self._xis, lensing_factors):
            group = (ti.b_name, tj.b_name, ti.s2, tj.s2)
            integrands[group] = integrands.get(group, 0.) + self._mu_weights * xi * lensing_factor
            b_products[group] = ti.b * tj.b
        result = np.zeros(self.lmax_ivf + 1)
        for group, integrand in integrands.items():
            _, _, s2_i, s2_j = group
            integral = wignercoeff(integrand, self._theta, s2_i, s2_j, self.lmax_ivf) / (2. * np.pi)
            result += 0.5 * b_products[group] * integral
        return result

    def _resolved_response(self):
        """A_L(l) = sum_l' s_{l' l L}^2 for all l and L, shape (lmax_ivf + 1, lmax_qlm + 1)"""
        if self._resolved_response_cache is None:
            self._resolved_response_cache = self._compute_resolved_response()
        return self._resolved_response_cache

    def _compute_resolved_response(self):
        # The d^L_{sL^i sL^j}(theta_k) for all L; sL = +-1 and d^L_{-a,-b} = (-1)^(a-b) d^L_{a,b}, so two tables do
        d_L_tables = {(1, 1): _wigner_d_table(1, 1, self._theta, self.lmax_qlm),
                      (1, -1): _wigner_d_table(1, -1, self._theta, self.lmax_qlm)}
        d_L_tables[(-1, -1)] = d_L_tables[(1, 1)]
        d_L_tables[(-1, 1)] = d_L_tables[(1, -1)]

        resolved = np.zeros((self.lmax_ivf + 1, self.lmax_qlm + 1))
        for L in range(1, self.lmax_qlm + 1):
            lensing_factors = [ti.c[L] * tj.c[L] * d_L_tables[(ti.sL, tj.sL)][:, L] for (ti, tj) in self._term_pairs]
            resolved[:, L] = self._transform_to_l(lensing_factors)
        return resolved

    def _binned_resolved_response(self, binning: np.ndarray):
        """A_b(l) = sum_L binning[b, L] A_L(l) for all bins and l, shape (nbins, lmax_ivf + 1)

        The sum over L is done on the nodes, with one forward transform per pair and bin:
            sum_L binning[b, L] c^i_L c^j_L d^L_{sL^i sL^j}(mu),
        so that each bin costs about as much as a single L, and no table of d^L is needed."""
        binning = np.atleast_2d(binning)
        assert binning.shape[1] == self.lmax_qlm + 1, 'binning must have shape (nbins, lmax_qlm + 1)'
        resolved = np.zeros((binning.shape[0], self.lmax_ivf + 1))
        for ib, bin_weights in enumerate(binning):
            lensing_factors = [_correlation_function(bin_weights * ti.c * tj.c, self._theta, ti.sL, tj.sL)
                               for (ti, tj) in self._term_pairs]
            resolved[ib] = self._transform_to_l(lensing_factors)
        return resolved

    def _compute_response(self):
        """R_L = sum_l A_L(l) / (2 (2L + 1)) for all L: the sum over l of d^l_{s2^i s2^j}(mu) b^i_l b^j_l is a forward
        transform, and one adjoint transform per pair gives the integral against d^L_{sL^i sL^j} for all L"""
        Ls = np.arange(self.lmax_qlm + 1)
        sum_over_l = np.zeros(self.lmax_qlm + 1)
        for (ti, tj), xi in zip(self._term_pairs, self._xis):
            zeta = _correlation_function(ti.b * tj.b, self._theta, ti.s2, tj.s2)
            integral = wignercoeff(self._mu_weights * xi * zeta, self._theta, ti.sL, tj.sL, self.lmax_qlm) / (2. * np.pi)
            sum_over_l += 0.5 * ti.c * tj.c * integral
        return sum_over_l / (2. * (2. * Ls + 1.))

    def _check_response_against_lenspyx(self):
        """Max relative difference over L >= 1 between response() and the lenspyx QE response (lenspyx.qest.qresp)"""
        from lenspyx.qest import qresp
        Ls = np.arange(self.lmax_qlm + 1, dtype=float)
        response_phi = qresp.get_response('ptt', self.lmax_ivf, 'p', {'tt': self.cl_tt_kernel}, {'tt': self.cl_tt_kernel},
                                          {'tt': self.filter}, lmax_qlm=self.lmax_qlm)[0]
        response_lenspyx = response_phi[1:] * (2. / (Ls[1:] * (Ls[1:] + 1.))) ** 2  # phi -> kappa
        return np.max(np.abs(self.response()[1:] / response_lenspyx - 1.))

    # --- Per-L factors of the covariance ---

    def _covariance_weights(self):
        """h^N_L = N_L / ((2L + 1) R_L) and h^C_L = C^kk_L / ((2L + 1) R_L), with N_L = 1 / R_L; zero where R_L = 0"""
        response = self.response()
        Ls = np.arange(self.lmax_qlm + 1)
        inverse_response = np.divide(1., response, out=np.zeros_like(response), where=response > 0)
        noise_weight = inverse_response ** 2 / (2. * Ls + 1.)
        signal_weight = self.cl_kk * inverse_response / (2. * Ls + 1.)
        return noise_weight, signal_weight

    # --- Results ---

    def response(self):
        """QE response R_L, the inverse of the unnormalized N0, shape (lmax_qlm + 1,); zero at L = 0"""
        if self._response_cache is None:
            self._response_cache = self._compute_response()
        return self._response_cache

    def m_matrix(self):
        """m_{LL'} = 1/2 sum_l A_L(l) A_L'(l) / (2l + 1), shape (lmax_qlm + 1, lmax_qlm + 1); zero at L = 0

        This is one adjacent ring, without multiplicity factors: cov_m_matrices gives the covariance."""
        resolved = self._resolved_response()
        ells = np.arange(self.lmax_ivf + 1)
        return 0.5 * resolved.T @ (resolved / (2. * ells + 1.)[:, None])

    def m_matrix_binned(self, binning: np.ndarray):
        """m_bb' = sum_LL' binning[b, L] binning[b', L'] m_LL', shape (nbins, nbins)

        Args:
            binning: bin weights, shape (nbins, lmax_qlm + 1): the binned spectrum is C_b = sum_L binning[b, L] C_L.
                     E.g. uniform_binning(edges, lmax_qlm) for plain averages over L in each bin.
        This does not compute the unbinned matrix, and is much faster than binning it."""
        resolved = self._binned_resolved_response(binning)
        ells = np.arange(self.lmax_ivf + 1)
        return 0.5 * resolved @ (resolved / (2. * ells + 1.)[None, :]).T

    def cov_m_matrices(self):
        """Adjacent-ring covariance of the normalized QE spectrum C_L at orders 0, 1 and 2 in the lensing.

        Returns:
            (cov0, cov1, cov2), each of shape (lmax_qlm + 1, lmax_qlm + 1), zero at L = 0:
                cov0 = MULTIPLICITY[0] m_LL' h^N_L h^N_L',
                cov1 = MULTIPLICITY[1] m_LL' (h^C_L h^N_L' + h^N_L h^C_L'),
                cov2 = MULTIPLICITY[2] m_LL' h^C_L h^C_L',
            with h^N_L = N_L / ((2L + 1) R_L), h^C_L = C^kk_L / ((2L + 1) R_L) and MULTIPLICITY = 4, 8, 8 (module
            constant; see the module docstring, also for the assumptions). RD-N0 removes cov0 and cov1."""
        m = self.m_matrix()
        noise_weight, signal_weight = self._covariance_weights()
        cov0 = MULTIPLICITY[0] * m * np.outer(noise_weight, noise_weight)
        cov1 = MULTIPLICITY[1] * m * (np.outer(signal_weight, noise_weight) + np.outer(noise_weight, signal_weight))
        cov2 = MULTIPLICITY[2] * m * np.outer(signal_weight, signal_weight)
        return cov0, cov1, cov2

    def cov_m_matrices_binned(self, binning: np.ndarray):
        """Adjacent-ring covariance of the binned spectrum C_b = sum_L binning[b, L] C_L at orders 0, 1 and 2.

        Args:
            binning: bin weights, shape (nbins, lmax_qlm + 1), e.g. uniform_binning(edges, lmax_qlm)
        Returns:
            (cov0, cov1, cov2), each of shape (nbins, nbins); the same as binning @ cov @ binning.T for each matrix of
            cov_m_matrices, but without computing them: the weights h^N and h^C go into the bins, which costs two
            binned transforms per bin for all three orders. RD-N0 removes cov0 and cov1."""
        binning = np.atleast_2d(binning)
        noise_weight, signal_weight = self._covariance_weights()
        noise_resolved = self._binned_resolved_response(binning * noise_weight)
        signal_resolved = self._binned_resolved_response(binning * signal_weight)
        ells = np.arange(self.lmax_ivf + 1)

        def half_sum_over_l(left, right):
            return 0.5 * left @ (right / (2. * ells + 1.)[None, :]).T

        cov0 = MULTIPLICITY[0] * half_sum_over_l(noise_resolved, noise_resolved)
        cov1 = MULTIPLICITY[1] * (half_sum_over_l(signal_resolved, noise_resolved)
                                  + half_sum_over_l(noise_resolved, signal_resolved))
        cov2 = MULTIPLICITY[2] * half_sum_over_l(signal_resolved, signal_resolved)
        return cov0, cov1, cov2


def uniform_binning(edges, lmax_qlm: int):
    """Bin weights for plain averages over L, bin b covering edges[b] <= L < edges[b + 1]; shape (nbins, lmax_qlm + 1)"""
    edges = np.asarray(edges, dtype=int)
    assert edges[0] >= 0 and edges[-1] <= lmax_qlm + 1 and np.all(np.diff(edges) > 0), edges
    binning = np.zeros((edges.size - 1, lmax_qlm + 1))
    for ib, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        binning[ib, low:high] = 1. / (high - low)
    return binning


def _correlation_function(coefficients: np.ndarray, theta: np.ndarray, s1: int, s2: int):
    """sum_l coefficients_l d^l_{s1 s2}(theta) (wignerpos includes a (2l + 1) / 4pi that we undo)"""
    ells = np.arange(coefficients.size)
    return wignerpos(coefficients * 4. * np.pi / (2. * ells + 1.), theta, s1, s2)


def _wigner_d_table(s1: int, s2: int, theta: np.ndarray, lmax: int):
    """d^l_{s1 s2}(theta_k) for all nodes k and 0 <= l <= lmax, shape (number of nodes, lmax + 1)"""
    return np.array([wignerdl(s1, s2, t, lmax) for t in theta])
