# Notation Guide: Paper ↔ Code

| Paper Symbol | Code Variable | Description |
|---|---|---|
| α = log₁₀(b) | `alpha` | Rotation number |
| aₖ | `a_list[k]` | k-th partial quotient |
| qₖ | `convergents[k][1]` | k-th CF denominator |
| pₖ | `convergents[k][0]` | k-th CF numerator |
| Q* = max(aₖ₊₁·qₖ) | `qstar` | Resonance parameter |
| R(b,N) | `resonance_ratio` | Resonance ratio (Def. 3.11) |
| I(D₁;D₃\|D₂) | `cmi` | Conditional mutual information |
| I_∞ | `I_INF` | Limiting CMI at Benford dist. |
| β | `beta` | Power-law decay exponent |
| c | `prefactor` | Power-law prefactor |
| D_N | `discrepancy` | KS discrepancy |
| N | `N` | Sample size |
| b | `b` or `base` | Integer base |
| {nα} | `theta` | Fractional part |
| m = 10^{nα} | significand | Significand of b^n |
| Dₖ | `d1, d2, d3` | k-th significant digit |
| P_N | empirical joint | Empirical digit distribution |
| P | Benford joint | Limiting Benford distribution |
| H_F(P) | Hessian | CMI functional Hessian |
| C_H | `1627` | Hessian bound constant |

## Classification Labels

| Paper | Code | Criterion |
|---|---|---|
| B-EQUI-CONV | `'CONV'` | Q* < N/ln(N) |
| B-EQUI-TRANS | `'TRANS'` | N/ln(N) ≤ Q* ≤ N·ln(N) |
| B-EQUI-PERS | `'PERS'` | Q* > N·ln(N) |
