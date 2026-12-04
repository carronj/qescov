# qescov

Software on covariances of spectra of CMB lensing quadratic estimators (QEs).

For the full-sky temperature (TT) lensing QE, computed with Wigner transforms rather than sums of 3j symbols:

- the **adjacent-ring matrix** $m_{LL'}$ and the covariance of the lensing spectrum it gives at zeroth, first and
  second order in the lensing: about a minute for all $L, L' \le 3500$, a few seconds for binned spectra;
- the **n1 (alternating-ring) matrix** $n_{LL'}$, one row (all $L$ at fixed $L'$) at a time, and from it the $N^{(1)}$
  bias: seconds per row on a multi-core machine.

## Installation

```bash
git clone git@github.com:carronj/qescov.git
cd qescov
pip install -e .              # numpy, lenspyx and ducc0
pip install -e ".[demos]"     # matplotlib, for the demo scripts
pip install -e ".[tests]"     # pytest
```

The demo of the $N^{(1)}$ bias optionally compares with the flat-sky
[lensitbiases](https://github.com/carronj/lensitbiases), if installed.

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

```python
from qescov import nMatrixTT

ntt = nMatrixTT(nlev_t=5., beam_fwhm=1., lmin_ivf=500, lmax_ivf=3500, lmax_qlm=7000)
row = ntt.n_matrix_row(100)                 # n_{L, 100} for all 0 <= L <= lmax_qlm
n1_100 = row @ ntt.cl_kk / (201. * ntt.response()[100] ** 2)   # N1 bias of the normalized QE at L = 100
```

`nMatrixTT` is a subclass of `mMatrixTT` (same arguments, filter, kernel and response). Since $n_{LL'}$ is symmetric,
the row at $L' = L$ gives the $N^{(1)}$ bias at $L$. $n_{LL'}$ is nonzero up to $L' = 2\,\ell_{\max}^{\rm ivf}$: for
the bias, use `lmax_qlm = 2 * lmax_ivf` (stopping at 2000 misses 8 to 18% of it for the defaults). This only adds
quadrature points; the cost of a row grows with the fixed $L'$ (about 16 s at $L' = 2000$ on 18 cores).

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

The n1 matrix is the alternating ring,

$$n_{LL'} = \frac 12 (-1)^{L+L'} \sum_{\ell_1\ell_2\ell_3\ell_4}
\begin{Bmatrix}\ell_1 & \ell_2 & L \\ \ell_3 & \ell_4 & L'\end{Bmatrix}
s_{\ell_1\ell_2L}\, s_{\ell_2\ell_3L'}\, s_{\ell_3\ell_4L}\, s_{\ell_4\ell_1L'}, \qquad
N^{(1)}_L = \frac{1}{(2L+1)\mathcal R_L^2} \sum_{L'} n_{LL'} C^{\kappa\kappa}_{L'}.$$

A row is computed with a sum over $M'$ of Wigner transforms, batched over $M'$ in multi-threaded ducc0 calls
(`qescov/batched_wigners.py`); the module docstring of `qescov/n_matrix_tt.py` gives the algorithm. It agrees with
the flat-sky lensitbiases $N^{(1)}$ to better than 1% above $L \sim 150$, the difference below following that of
the flat-sky $N^{(0)}$.

## Assumptions and scope

- Optimal weights: the same spectrum in the QE weights and the responses (`cl_tt_kernel`, default: gradient-lensed
  FFP10), and the lensed spectrum in the filter (`cl_tt_filter`, default: lensed FFP10).
- The filter is the true data covariance; full sky, isotropic filtering, white noise, Gaussian beam, no mask;
  temperature only.
- Lensing to leading order at each insertion; orders 0, 1, 2 are an expansion in $C^{\kappa\kappa}$.
- Normalized QEs with the analytic response.
- The covariances from `mMatrixTT` contain the adjacent-ring terms only. The Gaussian and n-like (alternating) rings
  and other connected terms are not included, so they are pieces of the total, not the total. `nMatrixTT` gives the
  $n_{LL'}$ of the alternating rings, row by row, but not yet their covariance.

The module docstring of `qescov/m_matrix_tt.py` gives the derivation, the separable spin-1 form of the TT kernel used
for the Wigner transforms, and the numerical accuracy ($\sim 10^{-6}$ at the lowest $L$, better above).

## Demos

```bash
python scripts/demo_m_matrices_unbinned.py    # all L, L' <= 3500, about 75 s
python scripts/demo_m_matrices_binned.py      # 20 log bins, inverse-variance weighted, a few seconds
```

Each plots the three covariances relative to the Gaussian variance $2(C^{\kappa\kappa}_L + N_L)^2/(2L+1)$, in
`output/m_matrix_demo/`. Run with `-h` for the options (noise, beam, multipole ranges, bins).

```bash
python scripts/demo_n_matrix_rows.py          # rows of n_LL' as contributions to N1 at a few L, about 30 s
python scripts/demo_n1_bias.py                # N1 from 20 rows, with lensitbiases if installed, about 2 min
```

Both save to `output/n_matrix_demo/`.

## Tests

```bash
python -m pytest tests
```

The tests of `nMatrixTT` compare its rows with the trace definition of $n_{LL'}$ (explicit matrices over the CMB
modes, small multipoles), and the batched transforms with those of lenspyx.
