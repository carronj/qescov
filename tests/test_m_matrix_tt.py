"""Consistency tests of qescov.m_matrix_tt.mMatrixTT, at small multipoles (a few seconds).

    python -m pytest tests
"""
import numpy as np
import pytest

from qescov.m_matrix_tt import mMatrixTT, uniform_binning

LMIN_IVF, LMAX_IVF, LMAX_QLM = 100, 800, 300


@pytest.fixture(scope='module')
def mtt():
    return mMatrixTT(lmin_ivf=LMIN_IVF, lmax_ivf=LMAX_IVF, lmax_qlm=LMAX_QLM)


def test_response_matches_lenspyx(mtt):
    assert mtt._check_response_against_lenspyx() < 1e-5


def test_response_is_sum_of_resolved_response(mtt):
    """R_L from its own transforms against sum_l A_L(l) / (2 (2L + 1))"""
    Ls = np.arange(LMAX_QLM + 1)
    from_resolved = mtt._resolved_response().sum(axis=0)[1:] / (2. * (2. * Ls[1:] + 1.))
    assert np.max(np.abs(mtt.response()[1:] / from_resolved - 1.)) < 1e-6


def test_m_matrix_symmetric_and_positive(mtt):
    m = mtt.m_matrix()
    assert np.allclose(m, m.T, rtol=1e-12, atol=0.)
    assert np.all(m[1:, 1:] > 0.)


def test_binned_matrices_match_binning_the_unbinned_ones(mtt):
    edges = np.unique(np.int_(np.round(np.geomspace(2, LMAX_QLM + 1, 11))))
    binning = uniform_binning(edges, LMAX_QLM)
    m_binned = mtt.m_matrix_binned(binning)
    assert np.max(np.abs(m_binned / (binning @ mtt.m_matrix() @ binning.T) - 1.)) < 1e-10
    for cov_binned, cov in zip(mtt.cov_m_matrices_binned(binning), mtt.cov_m_matrices()):
        assert np.max(np.abs(cov_binned / (binning @ cov @ binning.T) - 1.)) < 1e-10


def test_covariances_from_m_and_multiplicities(mtt):
    """cov0, cov1, cov2 against the formulae of the module docstring, written out from m, R and C^kk"""
    Ls = np.arange(LMAX_QLM + 1, dtype=float)
    m, response, clkk = mtt.m_matrix(), mtt.response(), mtt.cl_kk
    cov0, cov1, cov2 = mtt.cov_m_matrices()
    for L, Lp in [(2, 2), (10, 50), (100, 250), (300, 30)]:
        norm = (2. * L + 1.) * (2. * Lp + 1.) * response[L] * response[Lp]
        noise_L, noise_Lp = 1. / response[L], 1. / response[Lp]
        assert np.isclose(cov0[L, Lp], 4. * m[L, Lp] * noise_L * noise_Lp / norm, rtol=1e-12)
        assert np.isclose(cov1[L, Lp], 8. * m[L, Lp] * (clkk[L] * noise_Lp + noise_L * clkk[Lp]) / norm, rtol=1e-12)
        assert np.isclose(cov2[L, Lp], 8. * m[L, Lp] * clkk[L] * clkk[Lp] / norm, rtol=1e-12)
