"""Wigner small-d transforms batched over the first spin, with ducc0.

The same transforms as lenspyx.wigners.wignerpos and wignercoeff (which do one first spin s1 per ducc0 call), for many
first spins s1 at once and a common second spin s2. The first spins play the role of the m of a spherical harmonic
transform: one call to ducc0.sht.alm2leg or leg2alm does them all, on several threads.

    synthesis: xi_n(theta)  = sum_l coefficients[n, l] d^l_{s1_n, s2}(theta)
    adjoint:   out[n, l]    = sum_theta integrand[n, theta] d^l_{s1_n, s2}(theta)

Without the (2l + 1) / 4pi and 2pi factors of lenspyx: the adjoint is the plain transpose of the synthesis, and with
integrand = Gauss-Legendre weights x f(mu) it is the integral int dmu f(mu) d^l_{s1 s2}(mu).

Relation to ducc0 (as in lenspyx.wigners): for m >= 0, the spin-|s2| Legendre coefficients of alm2leg with alm_lm = c_l
/ sqrt((2l + 1) / 4pi) are
    s2 = 0:      leg[0] = sum_l c_l d^l_{m, 0},
    s2 != 0:     -(leg[0].real + leg[1].imag) = sum_l c_l d^l_{m, |s2|},
                 -(-1)^s2 (leg[0].real - leg[1].imag) = sum_l c_l d^l_{m, -|s2|}   (mode GRAD_ONLY).
Negative first spins use d^l_{-m, s2} = (-1)^(m + s2) d^l_{m, -s2}.
"""
import numpy as np
from ducc0.sht import alm2leg, leg2alm
from lenspyx.wigners.wigners import _MDTYPE  # integer type of mval and mstart for the installed ducc0


def _parity(n: int):
    return 1. if n % 2 == 0 else -1.


def _split_by_sign(first_spins: np.ndarray):
    """Indices of the non-negative and of the negative first spins (ducc0 wants distinct m within one call)"""
    return np.where(first_spins >= 0)[0], np.where(first_spins < 0)[0]


def synthesis(coefficients: np.ndarray, theta: np.ndarray, first_spins, s2: int, nthreads: int = 0):
    """xi[n, theta] = sum_l coefficients[n, l] d^l_{first_spins[n], s2}(theta)

    Args:
        coefficients: real array of shape (n, lmax + 1); entries with l < max(|s1|, |s2|) are ignored
        theta: co-latitudes
        first_spins: n distinct integers
        s2: the common second spin
        nthreads: number of threads of ducc0 (0: all)"""
    first_spins = np.asarray(first_spins, dtype=int)
    assert coefficients.ndim == 2 and coefficients.shape[0] == first_spins.size, (coefficients.shape, first_spins)
    xi = np.empty((first_spins.size, theta.size))
    non_negative, negative = _split_by_sign(first_spins)
    if non_negative.size:
        xi[non_negative] = _synthesis_non_negative(coefficients[non_negative], theta, first_spins[non_negative], s2,
                                                   nthreads)
    if negative.size:
        ms = -first_spins[negative]
        signs = np.array([_parity(m + s2) for m in ms])
        xi[negative] = signs[:, None] * _synthesis_non_negative(coefficients[negative], theta, ms, -s2, nthreads)
    return xi


def adjoint(integrand: np.ndarray, theta: np.ndarray, first_spins, s2: int, lmax: int, nthreads: int = 0):
    """out[n, l] = sum_theta integrand[n, theta] d^l_{first_spins[n], s2}(theta), for 0 <= l <= lmax

    Zero for l < max(|s1|, |s2|). Args as in synthesis, with integrand of shape (n, ntheta)."""
    first_spins = np.asarray(first_spins, dtype=int)
    assert integrand.shape == (first_spins.size, theta.size), (integrand.shape, first_spins.size, theta.size)
    out = np.empty((first_spins.size, lmax + 1))
    non_negative, negative = _split_by_sign(first_spins)
    if non_negative.size:
        out[non_negative] = _adjoint_non_negative(integrand[non_negative], theta, first_spins[non_negative], s2, lmax,
                                                  nthreads)
    if negative.size:
        ms = -first_spins[negative]
        signs = np.array([_parity(m + s2) for m in ms])
        out[negative] = signs[:, None] * _adjoint_non_negative(integrand[negative], theta, ms, -s2, lmax, nthreads)
    return out


def _alm_layout(ms: np.ndarray, lmax: int):
    """mval and mstart for a stack of one full row (0 <= l <= lmax) of coefficients per m"""
    mval = np.array(ms, dtype=_MDTYPE)
    mstart = np.array((lmax + 1) * np.arange(ms.size), dtype=_MDTYPE)
    return mval, mstart


def _harmonic_normalization(lmax: int):
    """sqrt((2l + 1) / 4pi), the factor between ducc0's Legendre functions and the d^l_{m, s2}"""
    return np.sqrt((2. * np.arange(lmax + 1) + 1.) / (4. * np.pi))


def _synthesis_non_negative(coefficients: np.ndarray, theta: np.ndarray, ms: np.ndarray, s2: int, nthreads: int):
    lmax = coefficients.shape[1] - 1
    assert np.all(ms <= lmax), 'first spins larger than lmax'
    mval, mstart = _alm_layout(ms, lmax)
    alm = (coefficients / _harmonic_normalization(lmax)).astype(complex).reshape(1, -1)
    if s2 == 0:
        leg = alm2leg(alm=alm, spin=0, lmax=lmax, mval=mval, mstart=mstart, theta=theta, mode='STANDARD',
                      nthreads=nthreads)
        return leg[0].real.T
    leg = alm2leg(alm=alm, spin=abs(s2), lmax=lmax, mval=mval, mstart=mstart, theta=theta, mode='GRAD_ONLY',
                  nthreads=nthreads)
    if s2 > 0:
        return -(leg[0].real + leg[1].imag).T
    return -_parity(s2) * (leg[0].real - leg[1].imag).T


def _adjoint_non_negative(integrand: np.ndarray, theta: np.ndarray, ms: np.ndarray, s2: int, lmax: int,
                          nthreads: int):
    """Transpose of _synthesis_non_negative"""
    assert np.all(ms <= lmax), 'first spins larger than lmax'
    mval, mstart = _alm_layout(ms, lmax)
    xi = integrand.T.astype(complex)  # (ntheta, n)
    if s2 == 0:
        alm = leg2alm(leg=xi[None], spin=0, lmax=lmax, mval=mval, mstart=mstart, theta=theta, mode='STANDARD',
                      nthreads=nthreads)
        sign = 1.
    else:
        # transpose of -(leg[0].real + leg[1].imag) (s2 > 0) or -(-1)^s2 (leg[0].real - leg[1].imag) (s2 < 0)
        sign = -1. if s2 > 0 else -_parity(s2)
        second = 1j if s2 > 0 else -1j
        leg = np.stack([xi, second * xi])
        alm = leg2alm(leg=leg, spin=abs(s2), lmax=lmax, mval=mval, mstart=mstart, theta=theta, mode='GRAD_ONLY',
                      nthreads=nthreads)
    out = sign * alm[0, :ms.size * (lmax + 1)].real.reshape(ms.size, lmax + 1) / _harmonic_normalization(lmax)
    ls = np.arange(lmax + 1)
    out[ls[None, :] < np.maximum(ms, abs(s2))[:, None]] = 0.
    return out
