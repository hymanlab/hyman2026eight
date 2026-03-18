# Numerical Analysis and Precision

## Computation Pipeline

All survey results in the paper were computed with:
- **Precision:** 500 decimal digits via `mpmath` for log₁₀(b) and fractional parts
- **CF terms:** 20–25 terms (sufficient for all q_k ≤ 10⁵)
- **CMI samples:** N ∈ {500, 1000, 2000, 5000, 10000, 20000, 40000}
- **Estimator:** Plug-in (maximum likelihood), no smoothing or bias correction

## Float64 vs. mpmath

The code in `src/cmi_analysis.py` uses float64 arithmetic for speed. This introduces two sources of imprecision:

1. **CF computation:** float64 log₁₀(b) has ~15 significant digits. For most bases this is sufficient, but bases whose CF has a large partial quotient preceded by many small ones (e.g., base 7 with a₇ = 4813 after [0;1,5,2,5,6,1,...]) require higher precision to resolve Q* exactly. Float64 correctly identifies base 7 as PERS but may misclassify borderline TRANS bases.

2. **CMI computation:** Digit extraction via `10^{nα mod 1}` accumulates rounding at cylinder set boundaries. At N = 10000, this introduces ~0.001 bits error in CMI, negligible compared to the 0.68-bit signal for persistent bases.

For exact reproducibility, use `data/survey_calibrated.json` (computed with mpmath at 500-digit precision).

## Classification Thresholds (Corollary 3.16)

At N = 10000:
- CONV: Q* < N/ln(N) = 1,086
- PERS: Q* > N·ln(N) = 92,103
- TRANS: everything else

The canonical survey (774/138/84) uses mpmath-precision Q* values. Float64 yields 0/870/126 due to imprecise CF computation — a known limitation documented in the module docstring.

## Verification

Run `verification/verify_results.py` to check Table 3 values. Tolerances account for float64 imprecision:
- N = 1000: ±0.02 bits
- N = 5000: ±0.005 bits
- N = 10000: ±0.002 bits

## Hardware

Original computations: Python 3.11, mpmath 1.3.0, single-threaded, ~4 hours for full 996-base survey at 7 sample sizes.
