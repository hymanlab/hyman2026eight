# Theorem–Code Map

Maps paper results to their computational implementations.

| Paper Result | Type | Code Location | Function/Test |
|---|---|---|---|
| Definition 2.1 (significant digits) | Definition | `src/cmi_analysis.py` | `significant_digits()` |
| Lemma 2.3 (CMI definition) | Definition | `src/cmi_analysis.py` | `compute_cmi()` |
| Proposition 3.3 (I_∞) | Constant | `src/cmi_analysis.py` | `I_INF = 3.375e-5` |
| Theorem 3.4 (quadratic scaling) | Theorem | `data/survey_calibrated.json` | Field `Qstar` |
| Observation 3.6 (sharp quadratic) | Computational | `data/survey_calibrated.json` | Fields `beta`, `R2` |
| Corollary 3.16 (classification) | Algorithm | `src/cmi_analysis.py` | `classify_base()` |
| Theorem 3.13 (dichotomy) | Theorem | `src/cmi_analysis.py` | `resonance_ratio` in `ClassificationResult` |
| Table 3 (verification) | Data | `verification/verify_results.py` | `verify_table3()` |
| Table 5 (CF data) | Data | `src/cmi_analysis.py` | `continued_fraction()` |
| Table 6 (survey counts) | Data | `src/cmi_analysis.py` | `canonical_classification_counts()` |

## Key Invariants

- `canonical_classification_counts()` returns exactly CONV=774, TRANS=138, PERS=84
- `classify_base(7).qstar == 2454630` (= 4813 × 510)
- `classify_base(7).classification == 'PERS'`
- `I_INF ≈ 3.375 × 10⁻⁵` bits
