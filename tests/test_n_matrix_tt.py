"""Tests of qescov.n_matrix_tt.nMatrixTT and qescov.utils.batched_wigners, at small multipoles (a few seconds).

    python -m pytest tests

The reference for n_{LL'} is its trace definition, with explicit matrices over the CMB modes (l, m),
    n_{LL'} = sum_{MM'} 1/2 Tr(g_L f_L' g_-L f_-L'),
    (g_LM)_{(l1 m1),(l2 m2)} = (-1)^M 3j(l1 l2 L; m1 m2 -M) s_{l1 l2 L},   g_-L = (-1)^M g_{L,-M},
with the whitened TT kernel s built from the Okamoto-Hu formula, not from its separable spin-1 form.
"""
import itertools

import numpy as np
import pytest
from ducc0.misc import wigner3j_int
from lenspyx.wigners import wignerpos, wignercoeff, get_thgwg

from qescov.utils import batched_wigners
from qescov.n_matrix_tt import nMatrixTT

LMIN_IVF, LMAX_IVF, LMAX_QLM = 2, 8, 6


@pytest.fixture(scope='module')
def ntt():
    return nMatrixTT(lmin_ivf=LMIN_IVF, lmax_ivf=LMAX_IVF, lmax_qlm=LMAX_QLM)


def whitened_kernel(ntt: nMatrixTT, l1: int, l2: int, L: int):
    """s_{l1 l2 L} = sqrt(F_l1 F_l2) f_{l1 l2 L} from the Okamoto-Hu formula, kappa units"""
    l3_min, three_j = wigner3j_int(l1, l2, 0, 0)
    if not l3_min <= L < l3_min + three_j.size:
        return 0.
    cl, fal = ntt.cl_tt_kernel, ntt.filter
    x1, x2, Lam = l1 * (l1 + 1.), l2 * (l2 + 1.), L * (L + 1.)
    normalization = np.sqrt((2. * l1 + 1.) * (2. * l2 + 1.) * (2. * L + 1.) / (16. * np.pi))
    bracket = cl[l1] * (Lam + x1 - x2) + cl[l2] * (Lam + x2 - x1)
    return np.sqrt(fal[l1] * fal[l2]) * normalization * three_j[L - l3_min] * bracket * 2. / Lam


def leg_matrix(ntt: nMatrixTT, modes: list, L: int, M: int):
    """(g_LM)_{(l1 m1),(l2 m2)} = (-1)^M 3j(l1 l2 L; m1 m2 -M) s_{l1 l2 L}"""
    matrix = np.zeros((len(modes), len(modes)))
    for (i1, (l1, m1)), (i2, (l2, m2)) in itertools.product(enumerate(modes), enumerate(modes)):
        if m1 + m2 != M:
            continue
        l3_min, three_j = wigner3j_int(l1, l2, m1, m2)  # (l1 l2 l3; m1 m2 -m1-m2) for all l3
        if l3_min <= L < l3_min + three_j.size:
            matrix[i1, i2] = (-1) ** (M % 2) * three_j[L - l3_min] * whitened_kernel(ntt, l1, l2, L)
    return matrix


def n_from_trace(ntt: nMatrixTT, L: int, Lp: int):
    modes = [(l, m) for l in range(ntt.lmin_ivf, ntt.lmax_ivf + 1) for m in range(-l, l + 1)]
    legs_L = {M: leg_matrix(ntt, modes, L, M) for M in range(-L, L + 1)}
    legs_Lp = {Mp: leg_matrix(ntt, modes, Lp, Mp) for Mp in range(-Lp, Lp + 1)}
    total = 0.
    for M, Mp in itertools.product(range(-L, L + 1), range(-Lp, Lp + 1)):
        g_minus_L = (-1) ** (M % 2) * legs_L[-M]
        f_minus_Lp = (-1) ** (Mp % 2) * legs_Lp[-Mp]
        total += 0.5 * np.trace(legs_L[M] @ legs_Lp[Mp] @ g_minus_L @ f_minus_Lp)
    return total


@pytest.mark.parametrize('s2', [-2, -1, 0, 1, 2])
def test_batched_wigners_match_lenspyx(s2):
    lmax = 40
    theta, _ = get_thgwg(60)
    ls = np.arange(lmax + 1)
    first_spins = np.array([-7, -3, -2, -1, 0, 1, 2, 5, 9])
    rng = np.random.default_rng(1)
    coefficients = rng.standard_normal((first_spins.size, lmax + 1))
    integrands = rng.standard_normal((first_spins.size, theta.size))
    xis = batched_wigners.synthesis(coefficients, theta, first_spins, s2)
    adjoints = batched_wigners.adjoint(integrands, theta, first_spins, s2, lmax)
    for n, s1 in enumerate(first_spins):
        used = np.where(ls >= max(abs(s1), abs(s2)), coefficients[n], 0.)
        reference = wignerpos(used * 4. * np.pi / (2. * ls + 1.), theta, s1, s2)
        assert np.max(np.abs(xis[n] - reference)) < 1e-12 * np.max(np.abs(reference))
        reference = wignercoeff(integrands[n], theta, s1, s2, lmax) / (2. * np.pi)
        assert np.max(np.abs(adjoints[n] - reference)) < 1e-12 * np.max(np.abs(reference))


@pytest.mark.parametrize('Lp', [1, 3, LMAX_QLM])
def test_row_matches_trace_definition(ntt, Lp):
    row = ntt.n_matrix_row(Lp)
    for L in (1, 2, 4, LMAX_QLM):
        assert np.isclose(row[L], n_from_trace(ntt, L, Lp), rtol=1e-9, atol=0.)


def test_symmetries_and_blocks_match_full_sum(ntt):
    Lp = LMAX_QLM
    full = ntt.n_matrix_row(Lp, use_symmetries=False)
    assert np.allclose(ntt.n_matrix_row(Lp), full, rtol=1e-10, atol=0.)
    assert np.allclose(ntt.n_matrix_row(Lp, block_size=2), full, rtol=1e-10, atol=0.)


def test_n_matrix_is_symmetric(ntt):
    rows = {Lp: ntt.n_matrix_row(Lp) for Lp in (1, 2, 5, LMAX_QLM)}
    for Lp, Lq in itertools.combinations(rows, 2):
        assert np.isclose(rows[Lp][Lq], rows[Lq][Lp], rtol=1e-9, atol=0.)


def test_n1_bias_matches_sum_over_columns(ntt):
    """n1_bias uses the row at L' = L; the sum over L' of the column at L from all rows must agree (symmetry of n)"""
    rows = {Lp: ntt.n_matrix_row(Lp) for Lp in range(1, LMAX_QLM + 1)}
    response = ntt.response()
    for L in (1, 3, LMAX_QLM):
        with pytest.warns(UserWarning, match='truncates'):
            unnormalized = ntt.n1_bias(L, normalized=False)
        with pytest.warns(UserWarning, match='truncates'):
            normalized = ntt.n1_bias(L)
        from_columns = sum(rows[Lp][L] * ntt.cl_kk[Lp] for Lp in rows) / (2. * L + 1.)
        assert np.isclose(unnormalized, from_columns, rtol=1e-9, atol=0.)
        assert np.isclose(normalized, from_columns / response[L] ** 2, rtol=1e-9, atol=0.)


def test_rows_beyond_lmax_ivf():
    """L' >= lmax_ivf: the M' with transform spins beyond lmax_ivf vanish and are skipped; rows still match the trace"""
    ntt_wide = nMatrixTT(lmin_ivf=LMIN_IVF, lmax_ivf=LMAX_IVF, lmax_qlm=2 * LMAX_IVF - 2)
    for Lp in (LMAX_IVF, LMAX_IVF + 2, 2 * LMAX_IVF - 2):
        row = ntt_wide.n_matrix_row(Lp)
        assert np.allclose(row, ntt_wide.n_matrix_row(Lp, use_symmetries=False), rtol=1e-10, atol=0.)
        for L in (2, LMAX_IVF + 1):
            assert np.isclose(row[L], n_from_trace(ntt_wide, L, Lp), rtol=1e-9, atol=0.)


def test_cov_n_matrix_row_orders(ntt):
    """cov_n_matrix_row against 2 n_LL' [1, 2(x + y), x^2 + y^2] / ((2L + 1)(2L' + 1) R_L^2 R_L'^2), x = R_L C^kk_L"""
    Lp = 3
    cov0, cov1, cov2 = ntt.cov_n_matrix_row(Lp)
    row = ntt.n_matrix_row(Lp)
    R = ntt.response()
    Ls = np.arange(LMAX_QLM + 1)
    x, y = R * ntt.cl_kk, R[Lp] * ntt.cl_kk[Lp]
    gaussian_ring = np.zeros(LMAX_QLM + 1)
    gaussian_ring[1:] = 2. * row[1:] / ((2. * Ls[1:] + 1.) * (2. * Lp + 1.) * R[1:] ** 2 * R[Lp] ** 2)
    for cov, dressing in zip((cov0, cov1, cov2), (1., 2. * (x + y), x ** 2 + y ** 2)):
        assert np.allclose(cov, gaussian_ring * dressing, rtol=1e-12, atol=0.)


def random_real_field(Kmax: int, seed: int):
    """Harmonic coefficients kappa_{KM} of a real field, kappa_{K,-M} = (-1)^M kappa*_{KM}, for 1 <= K <= Kmax"""
    rng = np.random.default_rng(seed)
    field = {}
    for K in range(1, Kmax + 1):
        field[(K, 0)] = rng.standard_normal()
        for M in range(1, K + 1):
            field[(K, M)] = rng.standard_normal() + 1j * rng.standard_normal()
            field[(K, -M)] = (-1) ** M * np.conj(field[(K, M)])
    return field


def realized_n1_from_trace(ntt: nMatrixTT, L: int, field: dict):
    """(2L + 1) n^(1)_L[kappa] = sum_M 1/2 Tr(g_LM S g_-LM S), with the lensed contraction S = sum_KM kappa_KM f_KM.
    Every pair of lensing modes K, K' enters, not only K' = -K."""
    modes = [(l, m) for l in range(ntt.lmin_ivf, ntt.lmax_ivf + 1) for m in range(-l, l + 1)]
    S = sum(value * leg_matrix(ntt, modes, K, M) for (K, M), value in field.items())
    legs_L = {M: leg_matrix(ntt, modes, L, M) for M in range(-L, L + 1)}
    total = 0.
    for M in range(-L, L + 1):
        g_minus_L = (-1) ** (M % 2) * legs_L[-M]
        total += 0.5 * np.trace(legs_L[M] @ S @ g_minus_L @ S)
    return total


@pytest.mark.parametrize('L', [2, 5])
def test_realized_n1_depends_only_on_realized_power(ntt, L):
    """Summed over M, the realized n1 ring is diagonal in the lensing modes: (2L + 1) n^(1)_L = sum_K n_LK hat C_K"""
    field = random_real_field(LMAX_QLM, seed=L)
    from_trace = realized_n1_from_trace(ntt, L, field)
    row = ntt.n_matrix_row(L)
    realized_power = np.zeros(LMAX_QLM + 1)  # hat C_K = sum_M |kappa_KM|^2 / (2K + 1)
    for (K, M), value in field.items():
        realized_power[K] += abs(value) ** 2 / (2. * K + 1.)
    assert abs(from_trace.imag) < 1e-12 * abs(from_trace.real)
    assert np.isclose(from_trace.real, row @ realized_power, rtol=1e-9, atol=0.)


def test_cov_realized_n1(ntt):
    """cov_realized_n1 against 2 sum_K n_LK n_L'K (C^kk_K)^2 / (2K + 1) / ((2L + 1)(2L' + 1) R_L^2 R_L'^2)"""
    rows = {Lp: ntt.n_matrix_row(Lp) for Lp in (2, 5)}
    R = ntt.response()
    Ks = np.arange(LMAX_QLM + 1)
    for L, Lp in ((2, 5), (5, 2), (5, 5)):
        expected = 2. * np.sum(rows[L] * rows[Lp] * ntt.cl_kk ** 2 / (2. * Ks + 1.)) / ((2. * L + 1.) * (2. * Lp + 1.))
        with pytest.warns(UserWarning, match='truncates'):
            unnormalized = ntt.cov_realized_n1(L, Lp, normalized=False)
        with pytest.warns(UserWarning, match='truncates'):
            normalized = ntt.cov_realized_n1(L, Lp)
        assert np.isclose(unnormalized, expected, rtol=1e-12, atol=0.)
        assert np.isclose(normalized, expected / (R[L] ** 2 * R[Lp] ** 2), rtol=1e-12, atol=0.)


def test_cov_realized_n1_arrays(ntt, monkeypatch):
    """Arrays of multipoles: the matrix of the pairwise values, one row per distinct multipole"""
    Ls, Lps = np.array([1, 3, 6]), np.array([3, 4])
    all_Ls = np.union1d(Ls, Lps)
    pairwise = {}
    for L, Lp in itertools.product(all_Ls, all_Ls):
        with pytest.warns(UserWarning, match='truncates'):
            pairwise[(L, Lp)] = ntt.cov_realized_n1(int(L), int(Lp))

    computed_rows = []
    original_n_matrix_row = ntt.n_matrix_row

    def counting_n_matrix_row(Lp, **kwargs):
        computed_rows.append(Lp)
        return original_n_matrix_row(Lp, **kwargs)

    monkeypatch.setattr(ntt, 'n_matrix_row', counting_n_matrix_row)
    with pytest.warns(UserWarning, match='truncates'):
        rectangular = ntt.cov_realized_n1(Ls, Lps)
    assert sorted(computed_rows) == [1, 3, 4, 6]  # 3 is in both arrays and computed once
    with pytest.warns(UserWarning, match='truncates'):
        square = ntt.cov_realized_n1(Ls)
    with pytest.warns(UserWarning, match='truncates'):
        scalar_and_array = ntt.cov_realized_n1(3, Lps)

    assert rectangular.shape == (3, 2) and square.shape == (3, 3) and scalar_and_array.shape == (1, 2)
    for i, L in enumerate(Ls):
        for j, Lp in enumerate(Lps):
            assert np.isclose(rectangular[i, j], pairwise[(L, Lp)], rtol=1e-12, atol=0.)
        for j, Lp in enumerate(Ls):
            assert np.isclose(square[i, j], pairwise[(L, Lp)], rtol=1e-12, atol=0.)
    assert np.allclose(square, square.T, rtol=1e-12, atol=0.)
    assert np.allclose(scalar_and_array[0], rectangular[1], rtol=1e-12, atol=0.)
