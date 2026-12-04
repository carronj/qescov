# qescov

Software on covariances of spectra of CMB lensing quadratic estimators (QEs).

The first piece is the **adjacent-ring matrix** $m_{LL'}$ of the full-sky temperature (TT) lensing QE, and the
covariance of the lensing spectrum it gives at zeroth, first and second order in the lensing. It is computed with
Wigner transforms rather than sums of 3j symbols: about a minute for all $L, L' \le 3500$, a few seconds for binned
spectra.

## Installation

```bash
git clone git@github.com:carronj/qescov.git
cd qescov
pip install -e .              # numpy and lenspyx
pip install -e ".[demos]"     # matplotlib, for the demo scripts
pip install -e ".[tests]"     # pytest
```

## Quick start

```python
from qescov import mMatrixTT, uniform_binning

mtt = mMatrixTT(nlev_t=5., beam_fwhm=1., lmin_ivf=500, lmax_ivf=3500, lmax_qlm=2000)

m = mtt.m_matrix()                          # m_LL', shape (lmax_qlm + 1, lmax_qlm + 1)
cov0, cov1, cov2 = mtt.cov_m_matrices()     # covariance of C_L at orders 0, 1, 2 in the lensing
response = mtt.response()                   # QE response R_L (N0 = 1 / R_L)

# Binned spectra C_b = sum_L binning[b, L] C_L, without computing the unbinned matrices
binning = uniform_binning([2, 10, 30, 100, 300, 1000, 2001], lmax_qlm=2000)
cov0_b, cov1_b, cov2_b = mtt.cov_m_matrices_binned(binning)
```

`binning` can hold any weights, for example inverse-variance weights within each bin (see the binned demo).

## What is computed

With the whitened TT kernel $s_{\ell_1\ell_2L} = \sqrt{F_{\ell_1}F_{\ell_2}}\, f_{\ell_1\ell_2L}$ ($f$ the Okamoto-Hu
response with the gradient-lensed $C_\ell$, $F_\ell = 1/C^{\rm tot}_\ell$ the filter with the lensed $C_\ell$), which
for optimal weights is both the whitened QE weight and the whitened lensing response,

$$A_L(\ell) = \sum_{\ell'} s_{\ell'\ell L}^2, \qquad \mathcal R_L = \sum_\ell \frac{A_L(\ell)}{2(2L+1)}, \qquad
m_{LL'} = \frac 12 \sum_\ell \frac{A_L(\ell) A_{L'}(\ell)}{2\ell + 1}.$$

For the spectrum of the normalized QE, with $N_L = 1/\mathcal R_L$ and $C^{\kappa\kappa}_L$ the lensing spectrum,

$$\text{Cov}^{(0,1,2)}(\hat C_L, \hat C_{L'}) = \frac{m_{LL'}}{(2L+1)(2L'+1)\mathcal R_L \mathcal R_{L'}} \times
\left\lbrace 4 N_L N_{L'},\; 8\left(C^{\kappa\kappa}_L N_{L'} + N_L C^{\kappa\kappa}_{L'}\right),\; 8 C^{\kappa\kappa}_L C^{\kappa\kappa}_{L'}\right\rbrace.$$

The factors 4, 8, 8 count the equal diagrams; they are the constant `MULTIPLICITY` in `qescov/m_matrix_tt.py`, where
the counts are written out. RD-N0 removes the zeroth and first orders. Everything is in convergence ($\kappa$) units.

## Assumptions and scope

- Optimal weights: the same spectrum in the QE weights and the responses (`cl_tt_kernel`, default: gradient-lensed
  FFP10), and the lensed spectrum in the filter (`cl_tt_filter`, default: lensed FFP10).
- The filter is the true data covariance; full sky, isotropic filtering, white noise, Gaussian beam, no mask;
  temperature only.
- Lensing to leading order at each insertion; orders 0, 1, 2 are an expansion in $C^{\kappa\kappa}$.
- Normalized QEs with the analytic response.
- Only the adjacent-ring terms so far. The Gaussian and n-like (alternating) rings, $n^{(1)}$, and other connected terms are
  not included, so the covariances here are pieces of the total, not the total.

The module docstring of `qescov/m_matrix_tt.py` gives the derivation, the separable spin-1 form of the TT kernel used
for the Wigner transforms, and the numerical accuracy ($\sim 10^{-6}$ at the lowest $L$, better above).

## Demos

```bash
python scripts/demo_m_matrices_unbinned.py    # all L, L' <= 3500, about 75 s
python scripts/demo_m_matrices_binned.py      # 20 log bins, inverse-variance weighted, a few seconds
```

Each plots the three covariances relative to the Gaussian variance $2(C^{\kappa\kappa}_L + N_L)^2/(2L+1)$, in
`output/m_matrix_demo/`. Run with `-h` for the options (noise, beam, multipole ranges, bins).

## Tests

```bash
python -m pytest tests
```
