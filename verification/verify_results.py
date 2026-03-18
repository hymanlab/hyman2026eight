#!/usr/bin/env python3
"""
verify_results.py — Reproduce Table 3 (verification values)
============================================================

Runs in ~10 seconds on a modern laptop. Verifies CMI values for
benchmark bases at N = 1000, 5000, 10000.

Reference: Paper §4.1, Table 3.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.cmi_analysis import analyze_sequence, canonical_classification_counts

# Table 3 reference values (mpmath 500-digit precision)
TABLE3 = {
    2:  {1000: 0.369142, 5000: 0.018635, 10000: 0.005599},
    3:  {1000: 0.696186, 5000: 0.025245, 10000: 0.009748},
    5:  {1000: 0.379500, 5000: 0.018412, 10000: 0.005698},
    7:  {1000: 0.692305, 5000: 0.685589, 10000: 0.682545},
}

# Tolerance: float64 digit extraction introduces ±0.01 bits at N=1000
TOLERANCE = {1000: 0.02, 5000: 0.005, 10000: 0.002}


def verify_table3():
    """Reproduce Table 3 verification values."""
    print("=" * 60)
    print("Verification: Table 3 (CMI values for benchmark bases)")
    print("=" * 60)
    print()

    all_pass = True
    for b in [2, 3, 5, 7]:
        print(f"Base {b}:")
        for N in [1000, 5000, 10000]:
            result = analyze_sequence(b, N)
            computed = result['cmi_bits']
            reference = TABLE3[b][N]
            diff = abs(computed - reference)
            tol = TOLERANCE[N]
            status = "✅" if diff < tol else "❌"
            if diff >= tol:
                all_pass = False
            print(f"  N={N:>5}: computed={computed:.6f}, "
                  f"reference={reference:.6f}, "
                  f"diff={diff:.6f} {status}")
        print()

    return all_pass


def verify_survey_counts():
    """Verify canonical survey classification counts."""
    print("=" * 60)
    print("Verification: Table 6 (survey classification counts)")
    print("=" * 60)
    print()

    counts = canonical_classification_counts()
    checks = [
        ('CONV', 774), ('TRANS', 138), ('PERS', 84), ('total', 996)
    ]
    all_pass = True
    for key, expected in checks:
        actual = counts[key]
        status = "✅" if actual == expected else "❌"
        if actual != expected:
            all_pass = False
        print(f"  {key}: {actual} (expected {expected}) {status}")

    density_pct = 100 * counts['PERS'] / counts['total']
    print(f"  Persistence density: {density_pct:.1f}% (expected 8.4%)")
    print()
    return all_pass


if __name__ == '__main__':
    print()
    t3 = verify_table3()
    t6 = verify_survey_counts()

    if t3 and t6:
        print("All verifications PASSED ✅")
        sys.exit(0)
    else:
        print("Some verifications FAILED ❌")
        print("(Float64 precision may cause minor deviations from mpmath values)")
        sys.exit(1)
