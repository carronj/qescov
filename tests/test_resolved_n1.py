"""Tests of the resolved n1 bias nu_L(l) of qescov.n_matrix_tt.nMatrixTT (_resolved_n1_at), at small multipoles.

    python -m pytest tests

The reference for nu_L(l) is its trace definition, with the explicit matrices over the CMB modes (l, m) of
tests/test_n_matrix_tt.py and a projector P_l on the CMB multipole l at one junction of the ring,
    nu_L(l) = 2 sum_{M K M_K} C^kk_K 1/2 Tr(g_LM f_KM_K g_-L f_-K P_l),
which must be the same at each of the four junctions. The sum rule ties it to the n1 rows of nMatrixTT.
"""
import numpy as np
import pytest

from qescov.n_matrix_tt import nMatrixTT
from test_n_matrix_tt import leg_matrix  # tests/ is on the path when run with pytest

LMIN_IVF, LMAX_IVF = 2, 6
LMAX_QLM = 2 * LMAX_IVF  # the complete sum over K


@pytest.fixture(scope='module')
def ntt():
    return nMatrixTT(lmin_ivf=LMIN_IVF, lmax_ivf=LMAX_IVF, lmax_qlm=LMAX_QLM)


def nu_from_traces(ntt: nMatrixTT, L: int):
    """nu_L(l) from the trace definition, with P_l at each of the four junctions of the ring, shape (4, lmax_ivf + 1)"""
    modes = [(l, m) for l in range(ntt.lmin_ivf, ntt.lmax_ivf + 1) for m in range(-l, l + 1)]
    multipoles = np.array([l for (l, m) in modes])
    legs_L = {M: leg_matrix(ntt, modes, L, M) for M in range(-L, L + 1)}
    nu = np.zeros((4, ntt.lmax_ivf + 1))
    for K in range(1, ntt.lmax_qlm + 1):
        legs_K = {MK: leg_matrix(ntt, modes, K, MK) for MK in range(-K, K + 1)}
        for M in range(-L, L + 1):
            g_minus_L = (-1) ** (M % 2) * legs_L[-M]
            for MK in range(-K, K + 1):
                f_minus_K = (-1) ** (MK % 2) * legs_K[-MK]
                factors = [legs_L[M], legs_K[MK], g_minus_L, f_minus_K]
                for junction in range(4):
                    # the ring starting after the junction: its diagonal, mode by mode, summed per multipole
                    ring = np.linalg.multi_dot(factors[junction + 1:] + factors[:junction + 1])
                    diagonal = 2. * ntt.cl_kk[K] * 0.5 * np.diag(ring)
                    nu[junction] += np.bincount(multipoles, weights=diagonal, minlength=ntt.lmax_ivf + 1)
    return nu


@pytest.mark.parametrize('L', [1, 3, LMAX_QLM])
def test_nu_matches_trace_definition(ntt, L):
    nu = ntt._resolved_n1_at(L)
    traces = nu_from_traces(ntt, L)
    scale = np.max(np.abs(traces[0]))
    for junction in range(4):
        assert np.max(np.abs(nu - traces[junction])) < 1e-10 * scale


@pytest.mark.parametrize('L', [1, 2, 5, LMAX_QLM])
def test_sum_rule(ntt, L):
    """sum_l nu_L(l) = 2 sum_K n_{LK} C^kk_K, and sum_l J^phi_{Ll} = 2 (R_L^2 C^kk_L + n1_L)"""
    nu = ntt._resolved_n1_at(L)
    row = ntt.n_matrix_row(L)
    assert np.isclose(nu.sum(), 2. * row @ ntt.cl_kk, rtol=1e-10, atol=0.)
    response = ntt.response()[L]
    n1 = row @ ntt.cl_kk / (2. * L + 1.)
    J_phi = (ntt._resolved_signal_at(L) + nu) / (2. * L + 1.)
    assert np.isclose(J_phi.sum(), 2. * (response ** 2 * ntt.cl_kk[L] + n1), rtol=1e-10, atol=0.)
    assert np.allclose(ntt._resolved_n1_at(L, normalized=True), nu / response ** 2, rtol=1e-12, atol=0.)
    assert np.allclose(ntt._resolved_signal_at(L, normalized=True), ntt._resolved_signal_at(L) / response ** 2,
                       rtol=1e-12, atol=0.)


def test_resolved_response_at_one_L(ntt):
    resolved = ntt._resolved_response()
    for L in (1, 5, LMAX_QLM):
        assert np.allclose(ntt._resolved_response_at(L), resolved[:, L], rtol=0., atol=1e-12 * np.max(resolved[:, L]))


@pytest.mark.parametrize('open_line', ['l3', 'l4'])
def test_full_sum_matches_symmetric_sum(ntt, open_line):
    """Without the symmetries, either open line gives nu; with them, their average does (not each one)"""
    L = 4
    full = ntt._resolved_n1_at(L, use_symmetries=False, open_line=open_line)
    assert np.allclose(ntt._resolved_n1_at(L), full, rtol=0., atol=1e-12 * np.max(np.abs(full)))
    assert np.allclose(ntt._resolved_n1_at(L, block_size=2), full, rtol=0., atol=1e-12 * np.max(np.abs(full)))


def test_truncated_sum_over_K_warns():
    ntt_short = nMatrixTT(lmin_ivf=LMIN_IVF, lmax_ivf=LMAX_IVF, lmax_qlm=LMAX_IVF)
    with pytest.warns(UserWarning, match='truncates'):
        ntt_short._resolved_n1_at(2)
