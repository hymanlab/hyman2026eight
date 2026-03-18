#!/usr/bin/env python3
"""
test_cmi_analysis.py — Test Suite
==================================

Verifies core computations against manuscript values.

References: Paper Table 3 (verification values), Table 5 (CF data),
Table 6 (survey counts), Corollary 3.16 (classification criteria).
"""

import sys
import os
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.cmi_analysis import (
    classify_base, compute_cmi, significant_digits,
    analyze_sequence, survey_bases, continued_fraction,
    compute_qstar, canonical_classification_counts,
    load_canonical_survey, I_INF
)


class TestContinuedFractions(unittest.TestCase):
    """Verify CF expansions against Table 5."""

    def test_log10_7_cf_prefix(self):
        """log₁₀(7) = [0; 1, 5, 2, 5, 6, 1, 4813, ...] (Table 5)."""
        alpha = math.log10(7)
        a_list, _ = continued_fraction(alpha)
        self.assertEqual(a_list[0], 0)
        self.assertEqual(a_list[1], 1)
        self.assertEqual(a_list[2], 5)
        self.assertEqual(a_list[3], 2)
        self.assertEqual(a_list[4], 5)
        self.assertEqual(a_list[5], 6)
        self.assertEqual(a_list[6], 1)
        self.assertEqual(a_list[7], 4813)

    def test_log10_2_cf_prefix(self):
        """log₁₀(2) = [0; 3, 3, 9, 2, ...] (Table 5)."""
        alpha = math.log10(2)
        a_list, _ = continued_fraction(alpha)
        self.assertEqual(a_list[:5], [0, 3, 3, 9, 2])

    def test_convergent_denominators_base7(self):
        """q₆ = 510 for log₁₀(7) (Paper §3.6, Eq. 3.16)."""
        alpha = math.log10(7)
        _, convergents = continued_fraction(alpha)
        self.assertEqual(convergents[6][1], 510)

    def test_qstar_base7(self):
        """Q*(7) = 4813 × 510 = 2,454,630 (Paper §3.6)."""
        alpha = math.log10(7)
        a_list, convergents = continued_fraction(alpha)
        qstar = compute_qstar(a_list, convergents, 10000)
        self.assertEqual(qstar, 4813 * 510)


class TestClassification(unittest.TestCase):
    """Verify classification against Corollary 3.16."""

    def test_base7_persistent(self):
        """Base 7 is PERS (Q* = 2,454,630 >> 92,103)."""
        r = classify_base(7)
        self.assertEqual(r.classification, 'PERS')
        self.assertEqual(r.qstar, 2454630)

    def test_base49_persistent(self):
        """Base 49 = 7² is PERS (power escalation, SI §5)."""
        r = classify_base(49)
        self.assertEqual(r.classification, 'PERS')

    def test_power_of_10_raises(self):
        """Powers of 10 are excluded (rational log₁₀)."""
        with self.assertRaises(ValueError):
            classify_base(10)
        with self.assertRaises(ValueError):
            classify_base(100)

    def test_base1_raises(self):
        with self.assertRaises(ValueError):
            classify_base(1)

    def test_survey_total(self):
        """996 non-trivial bases in [2, 1000]."""
        s = survey_bases(2, 1000)
        self.assertEqual(s['total'], 996)


class TestCMI(unittest.TestCase):
    """Verify CMI computation against Table 3."""

    def test_cmi_nonnegativity(self):
        """CMI ≥ 0 by definition."""
        triplets = [significant_digits(2, n) for n in range(1, 101)]
        cmi = compute_cmi(triplets)
        self.assertGreaterEqual(cmi, 0.0)

    def test_i_infinity(self):
        """I_∞ ≈ 3.375 × 10⁻⁵ bits (Proposition 3.3)."""
        self.assertAlmostEqual(I_INF, 3.375e-5, places=8)

    def test_base7_persistent_cmi(self):
        """Base 7 CMI stays near 0.68 bits (Table 3, persistent)."""
        r = analyze_sequence(7, 1000)
        self.assertGreater(r['cmi_bits'], 0.5)
        self.assertLess(r['cmi_bits'], 0.8)

    def test_base2_convergent_decay(self):
        """Base 2 CMI at N=5000 < CMI at N=1000 (convergent decay)."""
        r1000 = analyze_sequence(2, 1000)
        r5000 = analyze_sequence(2, 5000)
        self.assertGreater(r1000['cmi_bits'], r5000['cmi_bits'])

    def test_digit_extraction(self):
        """2^8 = 256, so digits are (2, 5, 6)."""
        d = significant_digits(2, 8)
        self.assertEqual(d, (2, 5, 6))

    def test_digit_extraction_base2(self):
        """2^10 = 1024, so digits are (1, 0, 2)."""
        d = significant_digits(2, 10)
        self.assertEqual(d, (1, 0, 2))


class TestCanonicalSurvey(unittest.TestCase):
    """Verify canonical survey data (500-digit mpmath computation)."""

    def test_canonical_counts(self):
        """774 CONV, 138 TRANS, 84 PERS (Table 6)."""
        counts = canonical_classification_counts()
        self.assertEqual(counts['CONV'], 774)
        self.assertEqual(counts['TRANS'], 138)
        self.assertEqual(counts['PERS'], 84)
        self.assertEqual(counts['total'], 996)

    def test_persistence_density(self):
        """ρ(1000) = 8.4% (Paper abstract, Table 6)."""
        counts = canonical_classification_counts()
        density_pct = 100 * counts['PERS'] / counts['total']
        self.assertAlmostEqual(density_pct, 8.4, places=0)

    def test_canonical_data_structure(self):
        """Each record has required fields."""
        records = load_canonical_survey()
        self.assertEqual(len(records), 996)
        required_keys = {'b', 'beta', 'Qstar', 'cls_final'}
        for r in records[:5]:
            self.assertTrue(required_keys.issubset(r.keys()),
                            f"Missing keys in record: {r.keys()}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
