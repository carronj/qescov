# qescov

Software on covariances of spectra of CMB lensing quadratic estimators (QEs).

For the full-sky temperature (TT) lensing QE, computed with Wigner transforms rather than sums of 3j symbols:

- the **adjacent-ring matrix** $m_{LL'}$ and the covariance of the lensing spectrum it gives at zeroth, first and
  second order in the lensing: about a minute for all $L, L' \le 3500$, a few seconds for binned spectra;
- the **n1 (alternating-ring) matrix** $n_{LL'}$, one row (all $L$ at fixed $L'$) at a time, and from it the $N^{(1)}$
  bias and the covariance of the lensing spectrum it gives at zeroth, first and second order in the lensing: seconds
  per row on a multi-core machine;
- the **reduced triangle** $t_{LL'K}$ of the first-order cross-$L$ $n^{(0)}$ lensing modulation, one row (all $L$ and
  $K$ at fixed $L'$) at a time, and the covariance of the lensing spectrum it gives: seconds to a minute per row;
- internally, for covariance terms to come, the **resolved $N^{(1)}$ bias** $\nu_L(\ell)$, the $N^{(1)}$ bias at $L$
  split by the CMB multipole $\ell$ of one line of its ring, and with it $J^\phi_{L\ell}$, the response of the lensed
  part of the QE spectrum to the CMB power at $\ell$: about 1.3 n1 rows per $L$.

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
n1 = ntt.n1_bias(100)                       # N1 bias of the normalized QE at L = 100 (one row)
cov0, cov1, cov2 = ntt.cov_n_matrix_row(100)  # n-ring covariance of C_L and C_100 at orders 0, 1, 2, all L
cov_n1 = ntt.cov_realized_n1(100, 300)      # covariance of the realized N1 of C_100 and C_300 (two rows)
cov_n1 = ntt.cov_realized_n1([30, 100, 300, 1000])  # 4 x 4 matrix of the same, from 4 rows
```

`nMatrixTT` is a subclass of `mMatrixTT` (same arguments, filter, kernel and response). Since $n_{LL'}$ is symmetric,
the row at $L' = L$ gives the $N^{(1)}$ bias at $L$. $n_{LL'}$ is nonzero up to $L' = 2\,\ell_{\max}^{\rm ivf}$: for
the bias, use `lmax_qlm = 2 * lmax_ivf` (stopping at 2000 misses 8 to 18% of it for the defaults). This only adds
quadrature points; the cost of a row grows with the fixed $L'$ (about 16 s at $L' = 2000$ on 18 cores).

```python
from qescov import tMatrixTT

ttt = tMatrixTT(nlev_t=5., beam_fwhm=1., lmin_ivf=500, lmax_ivf=3500, lmax_qlm=7000)
t = ttt.t_matrix_row(100, Lmax=2000)        # t[L, K] = t_{L, 100, K}, 0 <= L <= 2000, 0 <= K <= lmax_qlm
cov = ttt.cov_t_matrix_row(100, Lmax=2000)  # modulation covariance of C_L and C_100 (normalized QE), all L <= 2000
```

`tMatrixTT` is a subclass of `nMatrixTT`. A row to $L_{\max} = 2000$ takes about 1.4 s at $L' = 100$, 20 s at
$L' = 1000$ and 37 s at $L' = 2000$ on 18 cores; at large $L'$ most of it is the 3j recursions of the last step.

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

At fixed lensing, the realized $N^{(1)}$ depends only on the realized lensing power $\hat C^{\kappa\kappa}_K$, through
the same matrix (summed over $M$, the ring is diagonal in the lensing modes). Its fluctuations give

$$\text{Cov}^{N^{(1)}}(\hat C_L, \hat C_{L'}) = \frac{2}{(2L+1)(2L'+1)\mathcal R_L^2 \mathcal R_{L'}^2}
\sum_K n_{LK}\, n_{L'K}\, \frac{(C^{\kappa\kappa}_K)^2}{2K+1},$$

second order in the lensing and not removed by RD-N0 (`cov_realized_n1(L, Lp)`, one row per distinct multipole;
`L` and `Lp` may be arrays).

The cross-$L$ modulation joins two triangles, each a QE pair (one QE from each spectrum) contracting to the noise
with one lensed contraction, $T_{\bf L L' K} = {\rm Tr}(g_{\bf L}\, g_{\bf L'} f_{\bf K})$, by one lensing mode
$K$:

$$t_{LL'K} = \sum_{\ell_1\ell_2\ell_3} (-1)^{\ell_1+\ell_2+\ell_3}
\begin{Bmatrix}L & L' & K \\ \ell_3 & \ell_1 & \ell_2\end{Bmatrix}
s_{\ell_1\ell_2L}\, s_{\ell_2\ell_3L'}\, s_{\ell_3\ell_1K}, \qquad
\text{Cov}^{\rm mod}(\hat C_L, \hat C_{L'}) = \frac{2}{(2L+1)(2L'+1)\mathcal R_L^2 \mathcal R_{L'}^2}
\sum_K C^{\kappa\kappa}_K\, t_{LL'K}^2.$$

The factor 2 counts the two ways to pair the QEs (`MULTIPLICITY` in `qescov/t_matrix_tt.py`). The term couples
$L \ne L'$ through all $|L - L'| \le K \le L + L'$, and RD-N0 does not remove it.

The n-like ring gives, with the same per-$L$ factors $h^N_L = N_L/((2L+1)\mathcal R_L)$,
$h^C_L = C^{\kappa\kappa}_L/((2L+1)\mathcal R_L)$ as above and $h^{CC}_L = (C^{\kappa\kappa}_L)^2/(2L+1)$,

$$\text{Cov}^{(0,1,2)}(\hat C_L, \hat C_{L'}) = n_{LL'} \times
\left\lbrace 2\, h^N_L h^N_{L'},\; 4\left(h^C_L h^N_{L'} + h^N_L h^C_{L'}\right),\;
2\left(h^{CC}_L h^N_{L'} + h^N_L h^{CC}_{L'}\right)\right\rbrace,$$

i.e. $2 n_{LL'}[1 + 2(x + y) + x^2 + y^2]/((2L+1)(2L'+1))$ for the unnormalized QE, with $x = \mathcal R_L
C^{\kappa\kappa}_L$, $y = \mathcal R_{L'} C^{\kappa\kappa}_{L'}$. The factors 2, 4, 2 are the constant
`MULTIPLICITY` in `qescov/n_matrix_tt.py`. RD-N0 removes none of them. The cross terms $xy$ are adjacent rings, in the
covariances of `mMatrixTT`.

A row of $n_{LL'}$ is computed with a sum over $M'$ of Wigner transforms, batched over $M'$ in multi-threaded ducc0 calls
(`qescov/utils/batched_wigners.py`); the module docstring of `qescov/n_matrix_tt.py` gives the algorithm. It agrees
with the flat-sky lensitbiases $N^{(1)}$ to better than 1% above $L \sim 150$, the difference below following that of
the flat-sky $N^{(0)}$. A row of $t_{LL'K}$ uses the same batched transforms, over the projection $M$ that recouples
$L$ and $L'$, with the TT kernel written as six zero-spin separable terms; `qescov/t_matrix_tt.py` gives the
algorithm.

The $N^{(1)}$ ring, $\sum_K n_{LK} C^{\kappa\kappa}_K$, has four CMB lines. Left open on one of them at the multipole
$\ell$ (any of the four gives the same), it defines

$$\nu_L(\ell) = \sum_{M{\bf K}} C^{\kappa\kappa}_K\,
{\rm Tr}\left(g_{\bf L} f_{\bf K} g_{-{\bf L}} f_{-{\bf K}} P_\ell\right), \qquad
\sum_\ell \nu_L(\ell) = 2 \sum_K n_{LK} C^{\kappa\kappa}_K = 2(2L+1)\mathcal R_L^2 N^{(1)}_L,$$

with $P_\ell$ the projector on the CMB modes of multipole $\ell$. Together with the resolved response,

$$J^\phi_{L\ell} = \frac{\mathcal R_L C^{\kappa\kappa}_L A_L(\ell) + \nu_L(\ell)}{2L+1}$$

is the derivative of the lensed part of the unnormalized QE spectrum, $\mathcal R_L^2 C^{\kappa\kappa}_L +
\mathcal R_L^2 N^{(1)}_L$, with respect to a rescaling $X_{\ell m} \to (1 + \epsilon_\ell/2) X_{\ell m}$ of the CMB
modes. The internal methods `nMatrixTT._resolved_n1_at(L)` and `nMatrixTT._resolved_signal_at(L)` give $\nu_L(\ell)$
and $\mathcal R_L C^{\kappa\kappa}_L A_L(\ell)$, with the row machinery at $L' = L$, the sum over $K$ done first and
one line left open (use `lmax_qlm = 2 * lmax_ivf`; 1 s at $L = 100$, 13 s at $L = 1000$, 25 s at $L = 2000$ on 18
cores). The module docstring of `qescov/n_matrix_tt.py` gives the algorithm. For the defaults,
$\nu_L/(\mathcal R_L C^{\kappa\kappa}_L A_L)$ is a few percent at $L \lesssim 100$ and 0.4 to 0.8 at $L \gtrsim
1000$. The covariance terms built from $J^\phi$ are not implemented.

## Assumptions and scope

- Optimal weights: the same spectrum in the QE weights and the responses (`cl_tt_kernel`, default: gradient-lensed
  FFP10), and the lensed spectrum in the filter (`cl_tt_filter`, default: lensed FFP10).
- The filter is the true data covariance; full sky, isotropic filtering, white noise, Gaussian beam, no mask;
  temperature only.
- Lensing to leading order at each insertion; orders 0, 1, 2 are an expansion in $C^{\kappa\kappa}$.
- Normalized QEs with the analytic response.
- The covariances from `mMatrixTT` contain the adjacent-ring terms only. The Gaussian and n-like (alternating) rings
  and other connected terms are not included, so they are pieces of the total, not the total. `nMatrixTT` gives the
  covariance of the alternating (n-like) rings, and `tMatrixTT` the first-order cross-$L$ modulation term, both row
  by row.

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

```bash
python scripts/demo_t_matrix_rows.py          # rows of the modulation covariance at a few L', about 30 s
```

It saves to `output/t_matrix_demo/`.

```bash
python scripts/demo_resolved_n1.py            # signal and N1 parts of J^phi at a few L, about 1 min
```

It saves to `output/resolved_n1_demo/`.

```bash
python scripts/demo_cov_rows.py               # n-ring (orders 0, 1, 2), adjacent ring and modulation rows, about 1 min
```

It plots, at a few fixed $L'$, the rows of all the covariance terms implemented that survive RD-N0, side by side and
relative to the Gaussian variance, in `output/cov_rows_demo/`.

## Tests

```bash
python -m pytest tests
```

The tests of `nMatrixTT` compare its rows with the trace definition of $n_{LL'}$ (explicit matrices over the CMB
modes, small multipoles), and the batched transforms with those of lenspyx. Those of `tMatrixTT` compare $t_{LL'K}^2$
with the triangles $\sum_{MM'M_K}|{\rm Tr}(g_{\bf L}\, g_{\bf L'} f_{\bf K})|^2$ of the same explicit matrices.
Those of `nMatrixTT._resolved_n1_at` compare $\nu_L(\ell)$ with the trace definition, the projector $P_\ell$ placed at each of the
four junctions of the ring, and check the sum rule against the rows of `nMatrixTT`.
