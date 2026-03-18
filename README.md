# Why Eight Percent of Benford Sequences Never Converge

[![Tests](https://github.com/machyman/hyman2026eight/actions/workflows/tests.yml/badge.svg)](https://github.com/machyman/hyman2026eight/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

Code and data for:

> **Hyman, J.M.** (2026). "Why Eight Percent of Benford Sequences Never Converge."
> *Journal of Number Theory* (Computational Section). [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)

**MSC 2020:** 11K16 · 11A63 · 94A17 · 11J70

## Summary

Among 996 integer bases *b* ∈ [2, 1000], we find that **84 bases (8.4%)** exhibit persistent multi-digit correlations that never decay within practical sample sizes. The mechanism is a resonance between the continued fraction expansion of log₁₀(*b*) and the sample depth *N*: when a partial quotient *a*_{*k*+1} creates a product *a*_{*k*+1} · *q*_*k* exceeding *N* · ln *N*, the digit sequence becomes trapped in a quasi-periodic pattern.

The paper establishes:
- A **quadratic scaling theorem** (Theorem 3.4): CMI deviation is bounded by the square of the distribution error
- A **convergent–persistent dichotomy** (Theorem 3.13): the resonance ratio *R*(*b*,*N*) determines classification
- A **computable criterion** (Corollary 3.16): Q* = max(*a*_{*k*+1} · *q*_*k*) classifies any base
- A **conjectured persistence rate** of 1/12, grounded in Gauss–Kuzmin theory

## Quick Start

```bash
git clone https://github.com/machyman/hyman2026eight.git
cd hyman2026eight
pip install -r requirements.txt
python verification/verify_results.py
```

## Repository Structure

```
hyman2026eight/
├── README.md
├── LICENSE                      # MIT (code); paper under journal terms
├── CITATION.cff                 # Citation with DOI + arXiv
├── CHANGELOG.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── src/                         # Core analysis code
│   ├── __init__.py
│   └── cmi_analysis.py          # Classification, CMI computation, CF
│
├── tests/                       # Test suite (18 tests)
│   ├── __init__.py
│   └── test_cmi_analysis.py
│
├── verification/                # Reproducibility
│   ├── verify_results.py        # Reproduces Table 3 benchmark values
│   └── checksums.json           # SHA-256 of key files
│
├── data/                        # Precomputed survey data
│   └── survey_calibrated.json   # 996-base survey (mpmath 500-digit)
│
├── figures/                     # Publication figures (11 PDFs)
│   ├── fig1_cmi_loglog.pdf
│   ├── fig2_7n_anomaly_ENHANCED.pdf
│   └── ...
│
├── paper/                       # Manuscript
│   ├── eight_JNT_vFINAL12.tex   # Main (35 pages)
│   ├── eight_SI_JNT_vFINAL12.tex # Supplementary (35 pages)
│   ├── eight_JNT_vFINAL12.bib
│   ├── eight_JNT_vFINAL12.pdf
│   └── eight_SI_JNT_vFINAL12.pdf
│
├── docs/
│   ├── theorem_code_map.md      # Paper result → code correspondence
│   ├── notation_guide.md        # Paper ↔ code symbol mapping
│   └── numerical_analysis.md    # Precision and methodology notes
│
└── .github/workflows/tests.yml  # CI configuration
```

## Theorem–Code Correspondence

| Paper Result | Code | Reference |
|---|---|---|
| Corollary 3.16 (classification) | `classify_base(b)` | §3.4 |
| Proposition 3.3 (I_∞) | `I_INF = 3.375e-5` | §3.1 |
| Theorem 3.13 (dichotomy) | `ClassificationResult.resonance_ratio` | §3.4 |
| Table 3 (verification) | `verification/verify_results.py` | §4.1 |
| Table 6 (survey counts) | `canonical_classification_counts()` | §4.4 |

## Key Results

```python
from src.cmi_analysis import classify_base, canonical_classification_counts

# Base 7: the paradigmatic anomaly
r = classify_base(7)
# r.classification = 'PERS'
# r.qstar = 2,454,630  (= 4813 × 510)
# r.resonance_ratio = 245.46

# Canonical survey (774 convergent / 138 transitional / 84 persistent)
counts = canonical_classification_counts()
# {'CONV': 774, 'TRANS': 138, 'PERS': 84, 'total': 996, 'density': 0.0843}
```

## Data

`data/survey_calibrated.json` contains the canonical 996-base survey computed with mpmath at 500-digit precision. Each record includes:

| Field | Description |
|---|---|
| `b` | Integer base |
| `beta` | Power-law decay exponent |
| `c` | Prefactor |
| `R2` | Goodness of fit |
| `Qstar` | Resonance parameter Q* |
| `cls_final` | Classification: CONV, TRANS, or PERS |
| `cf_prefix` | First 10 partial quotients |

## Citation

```bibtex
@article{hyman2026eight,
  author  = {Hyman, James M.},
  title   = {Why Eight Percent of {Benford} Sequences Never Converge},
  journal = {Journal of Number Theory},
  year    = {2026},
  note    = {Computational Section}
}
```

## License

Code: [MIT License](LICENSE). Manuscript files in `paper/` are subject to the journal's copyright terms.

## Contact

James M. Hyman · Department of Mathematics · Tulane University · mhyman@tulane.edu
