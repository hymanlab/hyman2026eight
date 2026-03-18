#!/usr/bin/env python3
"""
cmi_analysis.py — Core CMI Analysis Module
===========================================

Digit correlation analysis for Benford's Law sequences, implementing the
classification framework from:

    Hyman, J.M. (2026). "Why Eight Percent of Benford Sequences Never Converge."
    Journal of Number Theory (Computational Section).

Key Theorems and Functions
--------------------------
+----------------------------+------------------------------+------------------+
| Paper Result               | Function                     | Reference        |
+----------------------------+------------------------------+------------------+
| Definition 2.1             | significant_digits()         | §2.1             |
| Lemma 2.3 (CMI def)       | compute_cmi()                | §2.2             |
| Corollary 3.16             | classify_base()              | §3.4             |
| Theorem 3.13               | resonance_ratio()            | §3.4             |
| Observation 3.6            | quadratic_ratio()            | §3.2             |
| Proposition 3.3            | I_INF (constant)             | §3.1             |
+----------------------------+------------------------------+------------------+

Notation Concordance (Paper → Code)
------------------------------------
α = log₁₀(b)          → alpha
aₖ (partial quotients) → a_list
qₖ (CF denominators)   → q_list (via convergents)
Q* = max(aₖ₊₁ · qₖ)   → qstar
R(b,N) = aₖ₊₁qₖ/N     → resonance_ratio()
I_∞ ≈ 3.375×10⁻⁵       → I_INF
β (decay exponent)      → beta
c (prefactor)           → prefactor

Author: James M. Hyman (Tulane University)

Precision Note
--------------
Classification with float64 continued fractions gives approximate results.
The canonical survey classifications (774 CONV / 138 TRANS / 84 PERS at
N=10000) were computed with mpmath at 500-digit precision. For exact
reproducibility of Table 6, use ``load_canonical_survey()`` which reads
from the precomputed data file ``data/survey_calibrated.json``.
"""

import math
import json
import os
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from collections import Counter

# ---------------------------------------------------------------------------
# Constants (Paper §3.1, Proposition 3.3)
# ---------------------------------------------------------------------------

I_INF = 3.375e-5
"""Limiting CMI I(D₁;D₃|D₂) under exact Benford distribution (bits).

Computed from Proposition 3.3: the residual dependence between first and
third significant digits, conditional on the second, under the logarithmic
distribution. This is the floor to which all convergent sequences decay.
"""

CF_TERMS = 25
"""Number of continued fraction terms to compute. Sufficient for all bases
b ≤ 10000 at survey depth N = 10000 (Theorem 3.13 uses only terms with
qₖ ≤ N, and q₂₅ > 10⁵ for all irrational α in [0,1))."""


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class ClassificationResult:
    """Classification result for a single base.

    Attributes
    ----------
    base : int
        The integer base b.
    classification : str
        One of 'CONV', 'TRANS', or 'PERS' (Corollary 3.16).
    qstar : int
        Resonance parameter Q* = max_k(a_{k+1} · q_k) for q_k ≤ N.
    resonance_ratio : float
        R(b,N) = a_{k(N)+1} · q_{k(N)} / N (Definition 3.11).
    max_partial_quotient : int
        max(a_1, ..., a_K) among computed CF terms.
    cf_prefix : List[int]
        First 10 partial quotients [a_0; a_1, ..., a_9].
    """
    base: int
    classification: str
    qstar: int
    resonance_ratio: float
    max_partial_quotient: int
    cf_prefix: List[int]


# ---------------------------------------------------------------------------
# Continued Fractions (§2.4, Theorem 2.7)
# ---------------------------------------------------------------------------

def continued_fraction(alpha: float, max_terms: int = CF_TERMS
                       ) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Compute continued fraction expansion [a₀; a₁, a₂, ...] of alpha.

    Uses the standard recurrence for convergents p_k/q_k:
        p_k = a_k · p_{k-1} + p_{k-2}
        q_k = a_k · q_{k-1} + q_{k-2}

    Parameters
    ----------
    alpha : float
        The real number to expand (typically log₁₀(b)).
    max_terms : int
        Maximum number of partial quotients to compute.

    Returns
    -------
    a_list : List[int]
        Partial quotients [a₀, a₁, ...].
    convergents : List[Tuple[int, int]]
        Convergents [(p₀, q₀), (p₁, q₁), ...].

    References
    ----------
    Khinchin, A.Ya. "Continued Fractions" (1964), Chapter I.
    Paper §2.4, Theorem 2.7 (discrepancy bounds via CF data).
    """
    a_list = []
    p_prev, p_curr = 0, 1
    q_prev, q_curr = 1, 0
    convergents = []

    x = alpha
    for _ in range(max_terms):
        a = int(math.floor(x))
        a_list.append(a)
        p_prev, p_curr = p_curr, a * p_curr + p_prev
        q_prev, q_curr = q_curr, a * q_curr + q_prev
        convergents.append((int(p_curr), int(q_curr)))

        frac = x - a
        if abs(frac) < 1e-15:
            break
        x = 1.0 / frac
        if x > 1e15:
            break

    return a_list, convergents


def compute_qstar(a_list: List[int],
                  convergents: List[Tuple[int, int]],
                  N_max: int = 10000) -> int:
    """Compute Q* = max_k(a_{k+1} · q_k) for q_k ≤ N_max.

    The resonance parameter Q* controls classification via Corollary 3.16:
        CONV if Q* < N / ln(N)
        PERS if Q* > N · ln(N)
        TRANS otherwise

    Parameters
    ----------
    a_list : List[int]
        Partial quotients from continued_fraction().
    convergents : List[Tuple[int, int]]
        Convergent pairs (p_k, q_k) from continued_fraction().
    N_max : int
        Survey depth (sample size threshold).

    Returns
    -------
    int
        The resonance parameter Q*.

    References
    ----------
    Paper §3.4, Definition 3.11 and Corollary 3.16.
    """
    qstar = 0
    for k in range(len(convergents)):
        q_k = convergents[k][1]
        if q_k > N_max:
            break
        if k + 1 < len(a_list):
            product = a_list[k + 1] * q_k
            qstar = max(qstar, product)
    return qstar


# ---------------------------------------------------------------------------
# Classification (§3.4, Corollary 3.16)
# ---------------------------------------------------------------------------

def classify_base(b: int, N: int = 10000) -> ClassificationResult:
    """Classify base b as CONV, TRANS, or PERS using Corollary 3.16.

    The classification uses the resonance parameter Q* and the thresholds
    derived from Theorem 3.13 (convergent-persistent dichotomy):

        PERS  if Q* > N · ln(N)    (persistence: quasi-periodic trapping)
        CONV  if Q* < N / ln(N)    (convergence: multiple convergents below N)
        TRANS otherwise             (transitional: intermediate behavior)

    For the standard survey (N = 10000):
        CONV threshold:  Q* < 1,086
        PERS threshold:  Q* > 92,103

    This yields 774 CONV, 138 TRANS, 84 PERS among 996 bases in [2, 1000].

    Parameters
    ----------
    b : int
        Integer base (must satisfy b > 1, b not a power of 10).
    N : int
        Survey depth (sample size for classification).

    Returns
    -------
    ClassificationResult
        Classification with Q*, resonance ratio, CF data.

    Raises
    ------
    ValueError
        If b is 1 or a power of 10.

    References
    ----------
    Paper §3.4, Theorem 3.13 and Corollary 3.16.
    Survey results: Table 6 (main text), SI §3 (full catalog).

    Examples
    --------
    >>> r = classify_base(7)
    >>> r.classification
    'PERS'
    >>> r.qstar  # a_7 · q_6 = 4813 × 510
    2454630
    """
    if b <= 1:
        raise ValueError(f"Base {b} must be > 1")
    log10_b = math.log10(b)
    if log10_b == int(log10_b):
        raise ValueError(f"Base {b} is a power of 10")

    alpha = log10_b
    a_list, convergents = continued_fraction(alpha, CF_TERMS)
    qstar = compute_qstar(a_list, convergents, N)

    # Thresholds from Corollary 3.16
    ln_N = math.log(N)
    conv_threshold = N / ln_N
    pers_threshold = N * ln_N

    if qstar > pers_threshold:
        classification = 'PERS'
    elif qstar < conv_threshold:
        classification = 'CONV'
    else:
        classification = 'TRANS'

    # Resonance ratio at dominant scale (Definition 3.11)
    k_N = -1
    for k in range(len(convergents)):
        if convergents[k][1] <= N:
            k_N = k
    if k_N >= 0 and k_N + 1 < len(a_list):
        R = a_list[k_N + 1] * convergents[k_N][1] / N
    else:
        R = 0.0

    return ClassificationResult(
        base=b,
        classification=classification,
        qstar=qstar,
        resonance_ratio=R,
        max_partial_quotient=max(a_list[1:]) if len(a_list) > 1 else 0,
        cf_prefix=a_list[:10]
    )


# ---------------------------------------------------------------------------
# CMI Computation (§2.2, Lemma 2.3)
# ---------------------------------------------------------------------------

def significant_digits(b: int, n: int) -> Tuple[int, int, int]:
    """Extract first three significant digits of b^n.

    Uses the fractional-part method (Lemma 2.2): the significand of b^n
    is m = 10^{n·log₁₀(b) mod 1}, and digits are floor extractions.

    Parameters
    ----------
    b : int
        Base.
    n : int
        Exponent.

    Returns
    -------
    Tuple[int, int, int]
        (D₁, D₂, D₃) where D₁ ∈ {1,...,9}, D₂,D₃ ∈ {0,...,9}.

    References
    ----------
    Paper §2.1 (Definition 2.1), §2.3 (Lemma 2.2).
    """
    alpha = math.log10(b)
    theta = (n * alpha) % 1.0
    m = 10.0 ** theta
    d1 = max(1, min(9, int(m)))
    d2 = int(m * 10) % 10
    d3 = int(m * 100) % 10
    return (d1, d2, d3)


def compute_cmi(digit_triplets: List[Tuple[int, int, int]]) -> float:
    """Compute empirical CMI I(D₁; D₃ | D₂) from digit triplets.

    Uses the entropy decomposition (Lemma 2.3):
        I(D₁; D₃ | D₂) = H(D₁,D₂) + H(D₂,D₃) - H(D₂) - H(D₁,D₂,D₃)

    where H denotes Shannon entropy in bits (log base 2).

    No smoothing or bias correction is applied; this is the plug-in
    (maximum likelihood) estimator as used throughout the paper.

    Parameters
    ----------
    digit_triplets : List[Tuple[int, int, int]]
        List of (D₁, D₂, D₃) tuples.

    Returns
    -------
    float
        CMI in bits. Non-negative by construction.

    References
    ----------
    Paper §2.2 (Lemma 2.3), SI §8 (estimation methodology).
    Cover & Thomas (2006), "Elements of Information Theory", Chapter 2.
    """
    N = len(digit_triplets)
    if N == 0:
        return 0.0

    joint = Counter(digit_triplets)
    d2 = Counter(t[1] for t in digit_triplets)
    d1d2 = Counter((t[0], t[1]) for t in digit_triplets)
    d2d3 = Counter((t[1], t[2]) for t in digit_triplets)

    def H(counts: Counter, total: int) -> float:
        """Shannon entropy in bits."""
        return sum(-c / total * math.log2(c / total)
                   for c in counts.values() if c > 0)

    cmi = H(d1d2, N) + H(d2d3, N) - H(d2, N) - H(joint, N)
    return max(0.0, cmi)


def analyze_sequence(b: int, N: int) -> Dict:
    """Full CMI analysis of geometric sequence b^n for n = 1,...,N.

    Computes classification, CMI value, and power-law fit parameters.

    Parameters
    ----------
    b : int
        Integer base.
    N : int
        Number of terms.

    Returns
    -------
    dict
        Keys: base, N, classification, qstar, max_pq, cf_prefix,
        cmi_bits, samples.

    References
    ----------
    Paper §4.1 (Table 3: verification values).
    """
    result = classify_base(b)

    triplets = [significant_digits(b, n) for n in range(1, N + 1)]
    cmi = compute_cmi(triplets)

    return {
        'base': b,
        'N': N,
        'classification': result.classification,
        'qstar': result.qstar,
        'resonance_ratio': round(result.resonance_ratio, 4),
        'max_pq': result.max_partial_quotient,
        'cf_prefix': result.cf_prefix,
        'cmi_bits': round(cmi, 6),
        'samples': len(triplets)
    }


# ---------------------------------------------------------------------------
# Survey (§4, Table 6)
# ---------------------------------------------------------------------------

def survey_bases(start: int = 2, end: int = 1000,
                 N: int = 10000) -> Dict:
    """Survey all bases in [start, end], classifying each.

    Skips powers of 10 (trivial: log₁₀(b) rational).

    Parameters
    ----------
    start, end : int
        Range of bases (inclusive).
    N : int
        Survey depth.

    Returns
    -------
    dict
        Summary with counts, density, and lists of bases per class.

    References
    ----------
    Paper §4.4 (Table 6), §4.5 (classification results).
    """
    results = {'CONV': [], 'TRANS': [], 'PERS': []}

    for b in range(start, end + 1):
        try:
            r = classify_base(b, N)
            results[r.classification].append(b)
        except ValueError:
            continue

    total = sum(len(v) for v in results.values())
    return {
        'range': f'{start}-{end}',
        'N': N,
        'total': total,
        'CONV': len(results['CONV']),
        'TRANS': len(results['TRANS']),
        'PERS': len(results['PERS']),
        'density': round(len(results['PERS']) / total, 4) if total > 0 else 0,
        'persistent_bases': sorted(results['PERS'])
    }


# ---------------------------------------------------------------------------
# Canonical Survey Data (500-digit precision, Table 6)
# ---------------------------------------------------------------------------

def load_canonical_survey(data_dir: Optional[str] = None) -> List[Dict]:
    """Load the canonical 996-base survey from precomputed data.

    The canonical classifications (774 CONV / 138 TRANS / 84 PERS) were
    computed with mpmath at 500-digit precision using the Corollary 3.16
    thresholds. Each record includes beta (power-law exponent), c (prefactor),
    R² (goodness of fit), Q* (resonance parameter), and classification.

    Parameters
    ----------
    data_dir : str, optional
        Path to data directory. If None, looks for ``data/survey_calibrated.json``
        relative to the package root.

    Returns
    -------
    List[Dict]
        List of 996 records, one per base in [2, 1000] excluding powers of 10.

    References
    ----------
    Paper §4 (Table 6), computed with SI §8 methodology.
    """
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    path = os.path.join(data_dir, 'survey_calibrated.json')
    with open(path) as f:
        return json.load(f)


def canonical_classification_counts(data_dir: Optional[str] = None) -> Dict:
    """Return CONV/TRANS/PERS counts from the canonical survey.

    Returns
    -------
    dict
        Keys: CONV, TRANS, PERS, total, density.
    """
    records = load_canonical_survey(data_dir)
    from collections import Counter
    counts = Counter(r['cls_final'] for r in records)
    total = len(records)
    return {
        'CONV': counts.get('CONV', 0),
        'TRANS': counts.get('TRANS', 0),
        'PERS': counts.get('PERS', 0),
        'total': total,
        'density': round(counts.get('PERS', 0) / total, 4) if total > 0 else 0
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("CMI Analysis for Benford's Law Sequences")
    print("=" * 50)
    print()

    # Table 3 verification values (Paper §4.1)
    print("Table 3 verification (N = 10,000):")
    for b in [2, 3, 5, 7]:
        result = analyze_sequence(b, 10000)
        print(f"  b={b}: CMI={result['cmi_bits']:.6f} bits, "
              f"class={result['classification']}, Q*={result['qstar']:,}")

    print()
    print("Survey summary (b = 2..1000, N = 10,000):")
    survey = survey_bases()
    print(f"  CONV: {survey['CONV']} ({100*survey['CONV']/survey['total']:.1f}%)")
    print(f"  TRANS: {survey['TRANS']} ({100*survey['TRANS']/survey['total']:.1f}%)")
    print(f"  PERS: {survey['PERS']} ({100*survey['PERS']/survey['total']:.1f}%)")
    print(f"  Total: {survey['total']}")
    print(f"  Persistence density: {survey['density']*100:.1f}%")
