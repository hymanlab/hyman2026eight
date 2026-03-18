"""
hyman2026eight — Computational analysis for "Why Eight Percent of Benford
Sequences Never Converge"

Modules:
    cmi_analysis: Core CMI computation and base classification
"""

from .cmi_analysis import (
    classify_base,
    compute_cmi,
    significant_digits,
    analyze_sequence,
    survey_bases,
    continued_fraction,
    compute_qstar,
    ClassificationResult,
    I_INF,
)

__version__ = "1.0.0"
__author__ = "James M. Hyman"
