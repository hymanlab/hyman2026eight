#!/usr/bin/env python3
"""
Session F: Universal Lower Quadratic Scaling Proof Exploration
==============================================================

Goal: Prove or disprove that Delta^T H_F(P) Delta >= C ||Delta||^2
for ALL equidistribution perturbations from irrational rotations.

This script:
1. Builds the Hessian H_F(P) of the CMI functional at Benford
2. Computes eigendecomposition, identifies the 40 negative eigenvectors
3. Builds the Markov null space
4. For many random alpha, computes perturbation projections
5. Identifies the worst case and tests proof strategies

Key references:
  - Theorem 3.4, Observation 3.3, Q3 in main text
  - Proposition SI.1.1 (Markov PSD mechanism)
  - SI Remark SI.1.5 (negative eigenvector structure)
"""

import numpy as np
from itertools import product
import json
import sys

np.set_printoptions(precision=6, suppress=True)

# ══════════════════════════════════════════════════════════════════════
# 1. BENFORD DISTRIBUTION AND HESSIAN
# ══════════════════════════════════════════════════════════════════════

def benford_joint():
    """
    Compute Benford joint distribution P(d1, d2, d3) for 3-digit
    combinations. Index mapping: idx = (d1-1)*100 + d2*10 + d3,
    so triple (d1,d2,d3) maps to index (d1-1)*100 + d2*10 + d3.

    Returns: P (900,), and index functions.
    """
    P = np.zeros(900)
    for d1 in range(1, 10):
        for d2 in range(10):
            for d3 in range(10):
                idx = (d1 - 1) * 100 + d2 * 10 + d3
                n = 100 * d1 + 10 * d2 + d3  # 100..999
                P[idx] = np.log10(1.0 + 1.0 / n)
    return P

def idx_to_triple(idx):
    """Convert flat index to (d1, d2, d3)."""
    d1 = idx // 100 + 1
    d2 = (idx % 100) // 10
    d3 = idx % 10
    return d1, d2, d3

def triple_to_idx(d1, d2, d3):
    """Convert (d1, d2, d3) to flat index."""
    return (d1 - 1) * 100 + d2 * 10 + d3

def compute_marginals(P):
    """Compute marginals P(d1,d2), P(d2,d3), P(d2) from joint P(d1,d2,d3)."""
    P3d = P.reshape(9, 10, 10)
    r = P3d.sum(axis=2)      # P(d1, d2), shape (9,10)
    t = P3d.sum(axis=0)      # P(d2, d3), shape (10,10)
    s = P3d.sum(axis=(0, 2)) # P(d2), shape (10,)
    return r, t, s

def build_hessian(P):
    """
    Build the 900x900 Hessian of the CMI functional at distribution P.

    H_{ab} = (delta_{ab}/p_a + delta_{j_a=j_b}/s_{j_a}
              - delta_{(i,j)_a=(i,j)_b}/r_{i_a,j_a}
              - delta_{(j,k)_a=(j,k)_b}/t_{j_a,k_a}) / ln(2)

    Paper reference: SI §1, equation for Hessian entries.
    """
    r, t, s = compute_marginals(P)
    H = np.zeros((900, 900))
    LN2 = np.log(2.0)

    for a in range(900):
        d1a, d2a, d3a = idx_to_triple(a)
        for b in range(a, 900):
            d1b, d2b, d3b = idx_to_triple(b)

            val = 0.0
            # delta_{ab} / p_a
            if a == b:
                val += 1.0 / P[a]
            # delta_{j_a = j_b} / s_{j_a}
            if d2a == d2b:
                val += 1.0 / s[d2a]
            # -delta_{(i,j)_a = (i,j)_b} / r_{i_a, j_a}
            if d1a == d1b and d2a == d2b:
                val -= 1.0 / r[d1a - 1, d2a]
            # -delta_{(j,k)_a = (j,k)_b} / t_{j_a, k_a}
            if d2a == d2b and d3a == d3b:
                val -= 1.0 / t[d2a, d3a]

            val /= LN2
            H[a, b] = val
            H[b, a] = val

    return H

def project_to_tangent(H):
    """
    Project Hessian onto simplex tangent space T = {delta : sum delta = 0}.
    H_proj = Pi H Pi where Pi = I - 11^T/900.
    """
    n = H.shape[0]
    ones = np.ones((n, 1))
    Pi = np.eye(n) - ones @ ones.T / n
    return Pi @ H @ Pi

# ══════════════════════════════════════════════════════════════════════
# 2. EQUIDISTRIBUTION PERTURBATIONS
# ══════════════════════════════════════════════════════════════════════

def empirical_distribution(alpha, N):
    """
    Compute empirical joint distribution P_N(d1,d2,d3) from the
    fractional parts {n*alpha} for n=1,...,N.

    Each fractional part x determines significand m = 10^x,
    and digits d1, d2, d3.
    """
    P_N = np.zeros(900)
    frac_parts = np.mod(np.arange(1, N + 1) * alpha, 1.0)
    significands = 10.0 ** frac_parts  # in [1, 10)

    # Three-digit number: floor(significand * 100) gives 100..999
    three_digit = np.floor(significands * 100).astype(int)
    three_digit = np.clip(three_digit, 100, 999)

    d1 = three_digit // 100        # 1..9
    d2 = (three_digit % 100) // 10 # 0..9
    d3 = three_digit % 10          # 0..9

    indices = (d1 - 1) * 100 + d2 * 10 + d3
    for idx in indices:
        P_N[idx] += 1.0
    P_N /= N
    return P_N

def perturbation(alpha, N, P):
    """Compute delta = P_N - P."""
    P_N = empirical_distribution(alpha, N)
    return P_N - P

# ══════════════════════════════════════════════════════════════════════
# 3. MARKOV NULL SPACE
# ══════════════════════════════════════════════════════════════════════

def markov_distribution(P):
    """
    Compute the Markov approximation: P_M(d1,d2,d3) = P(d1,d2)*P(d3|d2).
    This is the closest distribution satisfying D1 _|_ D3 | D2.
    """
    r, t, s = compute_marginals(P)
    P_M = np.zeros(900)
    for d1 in range(1, 10):
        for d2 in range(10):
            for d3 in range(10):
                idx = triple_to_idx(d1, d2, d3)
                if s[d2] > 0:
                    P_M[idx] = r[d1 - 1, d2] * t[d2, d3] / s[d2]
                else:
                    P_M[idx] = 0.0
    return P_M

# ══════════════════════════════════════════════════════════════════════
# 4. MAIN ANALYSIS
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("SESSION F: Universal Lower Quadratic Scaling Exploration")
    print("=" * 70)

    # ── Step 1: Build Hessian ──────────────────────────────────────
    print("\n[1] Building Hessian of CMI at Benford distribution...")
    P = benford_joint()
    H = build_hessian(P)
    H_proj = project_to_tangent(H)
    print(f"    Hessian built: {H.shape}")
    print(f"    P_min = {P.min():.6e}, P_max = {P.max():.6e}")

    # ── Step 2: Eigendecomposition ─────────────────────────────────
    print("\n[2] Eigendecomposition of projected Hessian...")
    eigenvalues, eigenvectors = np.linalg.eigh(H_proj)
    # Sort by eigenvalue (ascending)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    n_neg = np.sum(eigenvalues < -0.01)
    n_zero = np.sum(np.abs(eigenvalues) <= 0.01)
    n_pos = np.sum(eigenvalues > 0.01)
    print(f"    Negative eigenvalues: {n_neg} (max mag: {abs(eigenvalues[0]):.4f})")
    print(f"    Near-zero eigenvalues: {n_zero}")
    print(f"    Positive eigenvalues: {n_pos} (max: {eigenvalues[-1]:.4f})")
    print(f"    lambda_max = {eigenvalues[-1]:.4f}")
    print(f"    lambda_min^- = {eigenvalues[0]:.4f}")

    # Negative eigenvectors
    neg_mask = eigenvalues < -0.01
    V_neg = eigenvectors[:, neg_mask]  # 900 x n_neg
    neg_evals = eigenvalues[neg_mask]
    print(f"\n    Negative eigenvalues: {neg_evals[:5]}...{neg_evals[-5:]}")

    # ── Step 3: Markov null space ──────────────────────────────────
    print("\n[3] Markov PSD analysis...")
    P_M = markov_distribution(P)
    print(f"    ||P - P_Markov||_2 = {np.linalg.norm(P - P_M):.6e}")

    H_M = build_hessian(P_M)
    H_M_proj = project_to_tangent(H_M)
    evals_M, evecs_M = np.linalg.eigh(H_M_proj)

    n_neg_M = np.sum(evals_M < -0.01)
    n_zero_M = np.sum(np.abs(evals_M) <= 0.01)
    n_pos_M = np.sum(evals_M > 0.01)
    lambda_min_plus_M = evals_M[evals_M > 0.01].min()
    print(f"    Markov Hessian: {n_neg_M} neg, {n_zero_M} zero, {n_pos_M} pos")
    print(f"    lambda_min^+ (Markov) = {lambda_min_plus_M:.4f}")
    print(f"    ||H(P) - H(P_M)||_op = {np.linalg.norm(H_proj - H_M_proj, ord=2):.4f}")

    # Markov null space
    null_mask_M = np.abs(evals_M) <= 0.01
    V_null_M = evecs_M[:, null_mask_M]  # 900 x null_dim
    print(f"    Markov null space dimension: {V_null_M.shape[1]}")

    # ── Step 4: Equidistribution perturbation analysis ─────────────
    print("\n[4] Sampling equidistribution perturbations...")
    print("    Testing random alpha values + integer bases...")

    # Random alphas: uniform on (0,1), excluding rationals
    rng = np.random.RandomState(42)
    test_alphas = []

    # 200 random alphas
    random_alphas = rng.uniform(0.01, 0.99, 200)
    test_alphas.extend([(a, 'random') for a in random_alphas])

    # Algebraic alphas known to be challenging
    special_alphas = [
        (np.log10(7), 'log10(7)'),
        (np.log10(49), 'log10(49)'),
        (np.log10(343), 'log10(343)'),
        (np.log10(631), 'log10(631)'),  # worst c_Q in survey
        (np.log10(2), 'log10(2)'),
        (np.log10(3), 'log10(3)'),
        (1.0 / np.sqrt(2), '1/sqrt(2)'),
        (np.e - 2, 'e-2'),
        (np.pi - 3, 'pi-3'),
        ((np.sqrt(5) - 1) / 2, 'golden'),
    ]
    test_alphas.extend(special_alphas)

    N_values = [500, 1000, 2000, 5000, 10000, 20000]

    results = []
    min_cQ = float('inf')
    min_cQ_info = None
    max_neg_proj = 0.0
    max_neg_proj_info = None
    max_null_proj = 0.0
    max_null_proj_info = None

    total_tests = 0
    all_positive = True

    for alpha, label in test_alphas:
        # Skip if alpha is rational (or very close to 0 or 1)
        if alpha <= 0.001 or alpha >= 0.999:
            continue
        for N in N_values:
            delta = perturbation(alpha, N, P)
            delta_norm_sq = np.dot(delta, delta)
            if delta_norm_sq < 1e-30:
                continue

            # Quadratic form
            quad = delta @ H_proj @ delta
            cQ = quad / delta_norm_sq

            # Projection onto negative eigenspace
            proj_neg = V_neg.T @ delta
            neg_proj_frac = np.dot(proj_neg, proj_neg) / delta_norm_sq

            # Projection onto Markov null space
            proj_null = V_null_M.T @ delta
            null_proj_frac = np.dot(proj_null, proj_null) / delta_norm_sq

            total_tests += 1
            if cQ < 0:
                all_positive = False

            if cQ < min_cQ:
                min_cQ = cQ
                min_cQ_info = (alpha, N, label, neg_proj_frac, null_proj_frac)

            if neg_proj_frac > max_neg_proj:
                max_neg_proj = neg_proj_frac
                max_neg_proj_info = (alpha, N, label, cQ)

            if null_proj_frac > max_null_proj:
                max_null_proj = null_proj_frac
                max_null_proj_info = (alpha, N, label, cQ)

            results.append({
                'alpha': alpha, 'N': N, 'label': label,
                'cQ': cQ, 'neg_proj': neg_proj_frac,
                'null_proj': null_proj_frac,
                'delta_norm': np.sqrt(delta_norm_sq)
            })

    print(f"    Total test cases: {total_tests}")
    print(f"    All quadratic forms positive: {all_positive}")
    print(f"\n    MIN c_Q = {min_cQ:.4f}")
    if min_cQ_info:
        print(f"      alpha = {min_cQ_info[0]:.10f} ({min_cQ_info[2]}), N = {min_cQ_info[1]}")
        print(f"      neg_proj = {min_cQ_info[3]:.6f}, null_proj = {min_cQ_info[4]:.6f}")

    print(f"\n    MAX negative eigenspace projection = {max_neg_proj:.6f}")
    if max_neg_proj_info:
        print(f"      alpha = {max_neg_proj_info[0]:.10f} ({max_neg_proj_info[2]}), N = {max_neg_proj_info[1]}")
        print(f"      c_Q = {max_neg_proj_info[3]:.4f}")

    print(f"\n    MAX Markov null projection = {max_null_proj:.6f}")
    if max_null_proj_info:
        print(f"      alpha = {max_null_proj_info[0]:.10f} ({max_null_proj_info[2]}), N = {max_null_proj_info[1]}")
        print(f"      c_Q = {max_null_proj_info[3]:.4f}")

    # ── Step 5: Distribution analysis ──────────────────────────────
    print("\n[5] Projection distribution analysis...")
    neg_projs = [r['neg_proj'] for r in results]
    null_projs = [r['null_proj'] for r in results]
    cQs = [r['cQ'] for r in results]

    print(f"    Negative eigenspace projection:")
    print(f"      Mean: {np.mean(neg_projs):.6f}")
    print(f"      Std:  {np.std(neg_projs):.6f}")
    print(f"      Max:  {np.max(neg_projs):.6f}")
    print(f"      Min:  {np.min(neg_projs):.6f}")
    print(f"      P95:  {np.percentile(neg_projs, 95):.6f}")
    print(f"      P99:  {np.percentile(neg_projs, 99):.6f}")

    print(f"\n    Markov null space projection:")
    print(f"      Mean: {np.mean(null_projs):.6f}")
    print(f"      Std:  {np.std(null_projs):.6f}")
    print(f"      Max:  {np.max(null_projs):.6f}")
    print(f"      Min:  {np.min(null_projs):.6f}")

    print(f"\n    Quadratic form ratio c_Q:")
    print(f"      Mean:  {np.mean(cQs):.4f}")
    print(f"      Std:   {np.std(cQs):.4f}")
    print(f"      Min:   {np.min(cQs):.4f}")
    print(f"      Max:   {np.max(cQs):.4f}")
    print(f"      P1:    {np.percentile(cQs, 1):.4f}")

    # ── Step 6: Strategy B feasibility check ───────────────────────
    print("\n[6] Strategy B feasibility (Markov PSD + non-null projection)...")
    threshold = 55.4 / 529.1  # = 0.1047
    non_null_fracs = [1.0 - r['null_proj'] for r in results]
    min_non_null = min(non_null_fracs)
    print(f"    Threshold: non-null fraction > {threshold:.4f}")
    print(f"    Observed min non-null fraction: {min_non_null:.6f}")
    print(f"    Margin: {min_non_null - threshold:.6f}")
    print(f"    Strategy B feasible: {min_non_null > threshold}")

    # ── Step 7: Structure of negative eigenvectors ─────────────────
    print("\n[7] Structure of the 40 negative eigenvectors...")
    print("    Analyzing d2-block concentration...")
    for i in range(min(n_neg, 5)):
        v = V_neg[:, i]
        # Compute energy per d2 block
        d2_energy = np.zeros(10)
        for d2 in range(10):
            block = []
            for d1 in range(1, 10):
                for d3 in range(10):
                    block.append(v[triple_to_idx(d1, d2, d3)])
            d2_energy[d2] = np.sum(np.array(block)**2)

        dominant_d2 = np.argmax(d2_energy)
        concentration = d2_energy[dominant_d2]
        print(f"    Eigvec {i} (lambda={neg_evals[i]:.4f}): "
              f"dominant d2={dominant_d2}, concentration={concentration:.4f}")

    # ── Step 8: Key insight — can we bound the projection? ─────────
    print("\n[8] Seeking analytical bound on negative eigenspace projection...")

    # Test: does the projection depend on N? (it should decrease)
    print("    Projection vs N for worst-case alphas:")
    worst_alphas = sorted(results, key=lambda r: r['neg_proj'], reverse=True)[:5]
    for r in worst_alphas:
        same_alpha = [x for x in results if abs(x['alpha'] - r['alpha']) < 1e-12]
        same_alpha.sort(key=lambda x: x['N'])
        if len(same_alpha) > 1:
            print(f"    alpha={r['alpha']:.8f} ({r['label']}):")
            for s in same_alpha:
                print(f"      N={s['N']:6d}: neg_proj={s['neg_proj']:.6f}, "
                      f"null_proj={s['null_proj']:.6f}, c_Q={s['cQ']:.2f}")

    # ── Step 9: Strategy B detailed analysis ───────────────────────
    print("\n[9] Strategy B: Detailed Markov non-null analysis...")

    # The key question: WHY does the equidistribution perturbation
    # have bounded projection onto the Markov null space?
    #
    # The Markov null space = tangent space to {Q : D1 _|_ D3 | D2 under Q}
    # = directions that change P(d1|d2) and P(d3|d2) but preserve cond. indep.
    #
    # An equidistribution perturbation delta = P_N - P changes the joint
    # distribution in a way that typically BREAKS conditional independence
    # (this is what CMI measures!). The more CMI > 0, the more delta
    # points away from the Markov manifold.

    # Compute: for each test case, what fraction of ||delta||^2
    # lies in the positive eigenspace of H_F(P)?
    pos_mask = eigenvalues > 0.01
    V_pos = eigenvectors[:, pos_mask]

    print("    Positive eigenspace projections:")
    pos_projs = []
    for r in results:
        alpha, N = r['alpha'], r['N']
        delta = perturbation(alpha, N, P)
        proj_pos = V_pos.T @ delta
        pos_frac = np.dot(proj_pos, proj_pos) / np.dot(delta, delta)
        pos_projs.append(pos_frac)
    print(f"      Mean: {np.mean(pos_projs):.6f}")
    print(f"      Min:  {np.min(pos_projs):.6f}")
    print(f"      Max:  {np.max(pos_projs):.6f}")

    # ── Step 10: Weighted contribution analysis ────────────────────
    print("\n[10] Eigenvalue-weighted contribution analysis...")
    print("    For the WORST-CASE perturbation:")
    worst = min(results, key=lambda r: r['cQ'])
    delta_worst = perturbation(worst['alpha'], worst['N'], P)
    delta_norm_sq = np.dot(delta_worst, delta_worst)

    # Decompose into eigencomponents
    coeffs = eigenvectors.T @ delta_worst  # projection onto each eigenvector

    # Positive contribution
    pos_contrib = sum(eigenvalues[i] * coeffs[i]**2
                      for i in range(900) if eigenvalues[i] > 0.01)
    neg_contrib = sum(eigenvalues[i] * coeffs[i]**2
                      for i in range(900) if eigenvalues[i] < -0.01)
    zero_contrib = sum(eigenvalues[i] * coeffs[i]**2
                       for i in range(900) if abs(eigenvalues[i]) <= 0.01)

    print(f"    alpha = {worst['alpha']:.10f} ({worst['label']}), N = {worst['N']}")
    print(f"    ||delta||^2 = {delta_norm_sq:.6e}")
    print(f"    Positive eigenvalue contribution: {pos_contrib:.6f}")
    print(f"    Negative eigenvalue contribution: {neg_contrib:.6f}")
    print(f"    Near-zero contribution:           {zero_contrib:.6f}")
    print(f"    Net quadratic form:               {pos_contrib + neg_contrib + zero_contrib:.6f}")
    print(f"    Ratio pos/|neg|:                  {pos_contrib / abs(neg_contrib):.2f}")

    # Save results
    summary = {
        'total_tests': total_tests,
        'all_positive': all_positive,
        'min_cQ': float(min_cQ),
        'min_cQ_alpha': float(min_cQ_info[0]) if min_cQ_info else None,
        'min_cQ_N': int(min_cQ_info[1]) if min_cQ_info else None,
        'max_neg_proj': float(max_neg_proj),
        'max_null_proj': float(max_null_proj),
        'neg_proj_mean': float(np.mean(neg_projs)),
        'neg_proj_p99': float(np.percentile(neg_projs, 99)),
        'null_proj_mean': float(np.mean(null_projs)),
        'null_proj_max': float(np.max(null_projs)),
        'strategy_B_threshold': float(threshold),
        'strategy_B_feasible': bool(min_non_null > threshold),
        'strategy_B_margin': float(min_non_null - threshold),
        'pos_proj_min': float(np.min(pos_projs)),
        'worst_case_pos_neg_ratio': float(pos_contrib / abs(neg_contrib)),
        'n_negative_evals': int(n_neg),
        'n_positive_evals': int(n_pos),
        'lambda_min_neg': float(eigenvalues[0]),
        'lambda_max_pos': float(eigenvalues[-1]),
        'markov_lambda_min_plus': float(lambda_min_plus_M),
        'markov_null_dim': int(V_null_M.shape[1]),
    }

    with open('/home/claude/session_F_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n    Results saved to session_F_results.json")

    return summary, results, eigenvalues, eigenvectors, V_neg, V_null_M, P

if __name__ == "__main__":
    summary, results, eigenvalues, eigenvectors, V_neg, V_null_M, P = main()
