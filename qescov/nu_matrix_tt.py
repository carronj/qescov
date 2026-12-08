"""The n1 bias of the temperature (TT) lensing quadratic estimator resolved in the CMB multipole of one line of its
ring, nu_L(l), on the full sky, with Wigner transforms; and sigma_L(l), the response of the lensed part of the QE
spectrum to the CMB power of one line.

What is computed
----------------
The n1 bias is the alternating ring of qescov.n_matrix_tt with lensing insertions f_K in place of the QEs at L',

    (2L + 1) n^(1)_L = sum_K n_{LK} C^kk_K,      n_{LK} = sum_{M M_K} 1/2 Tr(g_LM f_K g_-L f_-K),

with four CMB lines. Leaving one of them open at the multipole l (a projector P_l in the trace) gives

    nu_L(l) = 2 sum_{M K M_K} C^kk_K 1/2 Tr(g_LM f_K g_-L f_-K P_l),      sum_l nu_L(l) = 2 (2L + 1) n^(1)_L,

the same for the four lines (QEfeynman.tex, Sec. 'Realized n(0) and mixed rings', Eq. (nu_6j)). With the resolved
response S^2_L(l) = A_L(l) of qescov.m_matrix_tt (sum_l A_L(l) = 2 (2L + 1) R_L), and x = R_L C^kk_L,

    sigma_L(l) = x A_L(l) + nu_L(l),      sum_l sigma_L(l) = 2 (2L + 1) (R_L^2 C^kk_L + n^(1)_L),

is (2L + 1) times the derivative of the lensed part of the unnormalized QE spectrum, R_L^2 C^kk_L + n^(1)_L, with
respect to a rescaling X_lm -> (1 + eps_l / 2) X_lm of the CMB modes of multipole l (QEfeynman.tex, Eq.
(sigma_derivative)). It enters the covariance of the lensing spectra through the realized CMB power on the lensed
lines (QEfeynman.tex, Eq. (cmb_power_cov)),

    Cov(C_L, C_L') ∋ 4 / ((2L + 1)(2L' + 1)) sum_l sigma_L(l) sigma_L'(l) / (2l + 1)      (unnormalized QE).

Its order-1 and order-2 parts in C^kk partly overlap with the adjacent-ring terms 8 xy m_{LL'} of mMatrixTT
(QEfeynman.tex, Sec. on the Hermite decomposition): this module gives sigma, not that covariance.

For the defaults (5 muK-arcmin, 1' beam, 500 <= l <= 3500), nu_L / (x A_L) is a few percent at L <~ 100 and 0.4 to 0.8
at L >~ 1000, close in shape to x A_L(l) times n^(1)_L / (R_L^2 C^kk_L).

How it is computed
------------------
With the row machinery of nMatrixTT at L' = L. In a row, the sum over M' of xi^{ki}_M' xit^{ki}_M' is projected onto
d^K_{sL^i sL^k} for every K. Here the sum over K is done first, against C^kk_K,

    Xi^{ik}(mu) = sum_K C^kk_K c^i_K c^k_K d^K_{sL^i sL^k}(mu),

and the synthesis of xi^{ki}_M' (the sum over its line l3) is replaced by the adjoint transform of Xi xit, which leaves
l3 open:

    nu_L(l) = 2/16 sum_{ik} (-1)^sL^i sum_M' (-1)^M' a^k_l U^i_M'(l) int dmu Xi^{ik} xit^{ki}_M' d^l_{M' + s2^i, s1^k}.

Opening the line l4 of xit instead gives the same nu_L(l). The reduced sum of n_matrix_row (the terms with sL^i = -1
and M' >= 0 only) is exact for the n1 total, but its spin flip maps the line l3 onto l4: each opening alone has the
right sum and the wrong distribution over l, and their average is exact. Both are computed in one pass, sharing U and
V. A nu_L costs about 1.3 n1 rows (13 s at L = 1000 with the defaults and lmax_qlm = 7000, on 18 cores). The sum over
K runs to lmax_qlm: use lmax_qlm = 2 lmax_ivf, as for the n1 bias.
"""
import warnings

import numpy as np

from qescov.m_matrix_tt import _correlation_function
from qescov.t_matrix_tt import tMatrixTT
from qescov.utils import batched_wigners


class nuMatrixTT(tMatrixTT):
    """nu_L(l), the n1 bias of the TT QE resolved in the CMB multipole l of one line of its ring, and sigma_L(l)

    A subclass of tMatrixTT, with the same arguments as mMatrixTT. The sum over K of the ring runs to lmax_qlm: use
    lmax_qlm = 2 lmax_ivf for the complete n1 bias, as for n1_bias."""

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

    def nu(self, L: int, normalized: bool = False, use_symmetries: bool = True, open_line: str = 'l3',
           block_size: int = 128, nthreads: int = 0):
        """nu_L(l) for 0 <= l <= lmax_ivf, shape (lmax_ivf + 1,), kappa units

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
            warnings.warn('nu: lmax_qlm = %d < 2 lmax_ivf = %d truncates the sum over K' % (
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

    def sigma_signal(self, L: int, normalized: bool = False):
        """R_L C^kk_L A_L(l) for 0 <= l <= lmax_ivf, the signal part of sigma_L(l); divided by R_L^2 if normalized"""
        result = self.response()[L] * self.cl_kk[L] * self._resolved_response_at(L)
        if normalized:
            result /= self.response()[L] ** 2
        return result

    def sigma(self, L: int, normalized: bool = False, block_size: int = 128, nthreads: int = 0):
        """sigma_L(l) = R_L C^kk_L A_L(l) + nu_L(l) for 0 <= l <= lmax_ivf, kappa units

        (2L + 1) times the derivative of the lensed part of the QE spectrum, R_L^2 C^kk_L + n^(1)_L (divided by R_L^2
        if normalized), with respect to a rescaling X_lm -> (1 + eps_l / 2) X_lm of the CMB modes of multipole l.
        Arguments as in nu; one nu (about 1.3 n1 rows)."""
        return self.sigma_signal(L, normalized) + self.nu(L, normalized, block_size=block_size, nthreads=nthreads)
