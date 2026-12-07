"""Tests of qescov.t_matrix_tt.tMatrixTT, at small multipoles (a few seconds).

    python -m pytest tests

The reference for t_{L L' K} is its trace definition, with the explicit matrices over the CMB modes (l, m) of
tests/test_n_matrix_tt.py: summed over all projections, the triangle T_{L L' K} = Tr(g_L g_L' f_K) gives
    sum_{M M' M_K} |Tr(g_LM P g_L'M' P f_KM_K P)|^2 = t_{L L' K}^2,
since T is a 3j symbol times t, and the squared 3j sum to 1. P is the metric of the matrix products: a product
contracts the mode (l, m) of one factor with (-1)^m (l, -m) of the next (QEfeynman.tex, Appendix 'First-order cross-L
n(0) lensing modulation on the full sky'). Unlike the 4-ring of the n1 tests, the triangle needs it explicitly: with
plain products, sum |Tr|^2 differs from t^2 by factors of several. This checks the Wigner-transform rows independently of
the 6j recoupling and of the phase conventions. The kernel s is built from the Okamoto-Hu formula.
"""
import itertools

import numpy as np
import pytest
from ducc0.misc import wigner3j_int

from qescov.t_matrix_tt import tMatrixTT, _ZERO_SPIN_TERMS
from test_n_matrix_tt import whitened_kernel, leg_matrix  # tests/ is on the path when run with pytest

LMIN_IVF, LMAX_IVF, LMAX_QLM = 2, 6, 10


@pytest.fixture(scope='module')
def ttt():
    return tMatrixTT(lmin_ivf=LMIN_IVF, lmax_ivf=LMAX_IVF, lmax_qlm=LMAX_QLM)


@pytest.fixture(scope='module')
def modes():
    return [(l, m) for l in range(LMIN_IVF, LMAX_IVF + 1) for m in range(-l, l + 1)]


def threej(l1: int, l2: int, L: int, s1: int, s2: int, sL: int):
    """(l1 l2 L; s1 s2 sL)"""
    if s1 + s2 + sL != 0:
        return 0.
    lmin, values = wigner3j_int(l2, L, s2, sL)  # (l1 l2 L; -s2-sL s2 sL) for l1 >= lmin
    index = l1 - lmin
    return values[index] if 0 <= index < values.size else 0.


def conjugation_metric(modes: list):
    """P_{(l m),(l' m')} = (-1)^m delta_{l l'} delta_{m', -m}"""
    index = {mode: i for i, mode in enumerate(modes)}
    metric = np.zeros((len(modes), len(modes)))
    for (l, m), i in index.items():
        metric[i, index[(l, -m)]] = (-1) ** (m % 2)
    return metric


def squared_triangle_from_trace(ttt: tMatrixTT, modes: list, L: int, Lp: int, K: int):
    """sum_{M M' M_K} |Tr(g_LM P g_L'M' P f_KM_K P)|^2"""
    legs = {(J, M): leg_matrix(ttt, modes, J, M) for J in {L, Lp, K} for M in range(-J, J + 1)}
    P = conjugation_metric(modes)
    total = 0.
    for M, Mp, MK in itertools.product(range(-L, L + 1), range(-Lp, Lp + 1), range(-K, K + 1)):
        total += np.trace(legs[(L, M)] @ P @ legs[(Lp, Mp)] @ P @ legs[(K, MK)] @ P) ** 2
    return total


def test_zero_spin_terms_are_the_kernel(ttt):
    """The six zero-spin terms of tMatrixTT and the four spin-1 terms of mMatrixTT both give the Okamoto-Hu kernel"""
    triplets = list(itertools.product(range(LMIN_IVF, LMAX_IVF + 1), range(LMIN_IVF, LMAX_IVF + 1),
                                      range(1, LMAX_QLM + 1)))
    scale = max(abs(whitened_kernel(ttt, *triplet)) for triplet in triplets)
    for l1, l2, L in triplets:
        reference = whitened_kernel(ttt, l1, l2, L)
        zero_spin = sum(term.sign * ttt._c_of_class[term.c_class][L] * threej(l1, l2, L, 0, 0, 0)
                        * ttt._legs[term.a_name][l1] * ttt._legs[term.b_name][l2] for term in _ZERO_SPIN_TERMS)
        spin_one = sum(term.c[L] * threej(l1, l2, L, term.s1, term.s2, term.sL) * term.a[l1] * term.b[l2]
                       for term in ttt._terms)
        assert abs(zero_spin - reference) < 1e-12 * scale
        assert abs(spin_one - reference) < 1e-12 * scale


@pytest.mark.parametrize('L, Lp, K', [(2, 2, 2), (2, 3, 3), (3, 4, 5), (4, 2, 4), (4, 4, 8), (1, 3, 4), (5, 3, 2)])
def test_t_matrix_row_matches_trace(ttt, modes, L, Lp, K):
    t = ttt.t_matrix_row(Lp)
    reference = squared_triangle_from_trace(ttt, modes, L, Lp, K)
    assert reference > 0.
    assert abs(t[L, K] ** 2 - reference) < 1e-10 * reference


def test_t_matrix_row_zeros_and_symmetry(ttt):
    """t vanishes outside the triangle |L - L'| <= K <= L + L' and for odd L + L' + K, and t_{L L' K} = t_{L' L K}"""
    rows = {Lp: ttt.t_matrix_row(Lp) for Lp in (2, 3, 5)}
    Ks = np.arange(LMAX_QLM + 1)
    for Lp, t in rows.items():
        for L in range(1, LMAX_QLM + 1):
            allowed = (Ks >= abs(L - Lp)) & (Ks <= L + Lp) & ((L + Lp + Ks) % 2 == 0)
            assert np.all(t[L, ~allowed] == 0.)
    scale = np.max(np.abs(rows[3]))
    assert np.max(np.abs(rows[3][5] - rows[5][3])) < 1e-12 * scale
    assert np.max(np.abs(rows[2][3] - rows[3][2])) < 1e-12 * scale


def test_cov_t_matrix_row(ttt):
    """cov_t_matrix_row is MULTIPLICITY sum_K C^kk_K t^2 / ((2L + 1)(2L' + 1)), divided by R_L^2 R_L'^2"""
    Lp = 3
    t = ttt.t_matrix_row(Lp)
    cov = ttt.cov_t_matrix_row(Lp, normalized=False)
    Ls = np.arange(LMAX_QLM + 1)
    expected = 2. * (t ** 2 @ ttt.cl_kk) / ((2. * Ls + 1.) * (2. * Lp + 1.))
    assert np.allclose(cov, expected, rtol=1e-14, atol=0.)
    R = ttt.response()
    normalized = ttt.cov_t_matrix_row(Lp)
    assert np.allclose(normalized[1:], expected[1:] / (R[1:] ** 2 * R[Lp] ** 2), rtol=1e-14, atol=0.)
