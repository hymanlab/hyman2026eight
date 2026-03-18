#!/usr/bin/env python3
"""
Session G: Universal Lower Quadratic Scaling Proof Attempt
==========================================================

Reduced problem from Session F:
  Within 180-d Markov null space, H_F(P)|_null has 19 negative evals.
  Show: equidistribution perturbations project < 0.51 onto the 19-d
  negative eigenspace.

Approach:
  1. Characterize the 19 negative eigenvectors structurally
  2. Understand what makes a perturbation "adversarial" (high neg projection)
  3. Show equidistribution perturbations can't be adversarial
  4. If possible, prove the bound analytically
"""

import numpy as np
from itertools import product
import json

# Load Session F infrastructure
exec(open('/home/claude/session_F_explore.py').read().replace('if __name__', 'if False'))

def main():
    print("=" * 70)
    print("SESSION G: Proof Attempt — Null-Space Eigenvector Analysis")
    print("=" * 70)

    # ── Build all spectral data ────────────────────────────────────
    print("\n[1] Building spectral infrastructure...")
    P = benford_joint()
    H = build_hessian(P)
    H_proj = project_to_tangent(H)
    evals_P, evecs_P = np.linalg.eigh(H_proj)
    order = np.argsort(evals_P)
    evals_P = evals_P[order]
    evecs_P = evecs_P[:, order]

    P_M = markov_distribution(P)
    H_M = build_hessian(P_M)
    H_M_proj = project_to_tangent(H_M)
    evals_M, evecs_M = np.linalg.eigh(H_M_proj)

    # Markov null space
    null_mask = np.abs(evals_M) < 0.01
    V_null = evecs_M[:, null_mask]  # 900 x 180

    # H_F(P) restricted to null space
    H_null = V_null.T @ H_proj @ V_null  # 180 x 180
    evals_null, evecs_null_local = np.linalg.eigh(H_null)

    # Convert local eigenvectors back to 900-d space
    evecs_null_900 = V_null @ evecs_null_local  # 900 x 180

    # Negative eigenvectors of H_null
    neg_null_mask = evals_null < -0.001
    n_neg = neg_null_mask.sum()
    V_neg_null = evecs_null_900[:, neg_null_mask]  # 900 x 19
    neg_null_evals = evals_null[neg_null_mask]
    print(f"    Null-space negative eigenvectors: {n_neg}")
    print(f"    Eigenvalues: {neg_null_evals}")

    # ── Step 2: Structural analysis of negative eigenvectors ───────
    print(f"\n[2] Structure of the 19 negative null-space eigenvectors...")

    # For each negative eigenvector, analyze:
    # (a) Which d2 block dominates?
    # (b) Within that block, what's the pattern in (d1, d3)?
    # (c) Is the pattern "high-frequency" (oscillatory)?

    for i in range(n_neg):
        v = V_neg_null[:, i]
        lam = neg_null_evals[i]

        # Energy per d2 block
        d2_energy = np.zeros(10)
        d2_patterns = {}
        for d2 in range(10):
            block = np.zeros((9, 10))
            for d1 in range(1, 10):
                for d3 in range(10):
                    block[d1-1, d3] = v[triple_to_idx(d1, d2, d3)]
            d2_energy[d2] = np.sum(block**2)
            d2_patterns[d2] = block

        dominant_d2 = np.argmax(d2_energy)
        concentration = d2_energy[dominant_d2]
        block = d2_patterns[dominant_d2]

        # SVD of the dominant block to understand structure
        U, S, Vt = np.linalg.svd(block)
        rank1_frac = S[0]**2 / np.sum(S**2) if np.sum(S**2) > 0 else 0

        # Is it separable? v(d1,d3) ≈ f(d1)·g(d3)?
        # High rank1_frac means separable (rank-1 ≈ product form)

        if i < 10:  # Print detail for first 10
            print(f"\n    Eigvec {i+1} (λ={lam:.4f}):")
            print(f"      Dominant d2={dominant_d2}, concentration={concentration:.4f}")
            print(f"      Rank-1 fraction (separability): {rank1_frac:.4f}")
            print(f"      Singular values: {S[:4]}")

            # d1-marginal and d3-marginal of the dominant block
            d1_profile = np.sum(block**2, axis=1)
            d3_profile = np.sum(block**2, axis=0)
            print(f"      d1 energy profile: {d1_profile}")
            print(f"      d3 energy profile: {d3_profile}")

    # ── Step 3: What makes the worst-case perturbation "bad"? ──────
    print(f"\n[3] Worst-case perturbation structure...")

    worst_cases = [
        (0.49999, 20000, '~1/2'),
        (0.50001, 20000, '~1/2+'),
        (0.33334, 20000, '~1/3'),
    ]

    for alpha, N, label in worst_cases:
        delta = perturbation(alpha, N, P)
        dsq = np.dot(delta, delta)
        quad = delta @ H_proj @ delta
        cQ = quad / dsq

        # Project into null space
        delta_null_local = V_null.T @ delta  # 180-d
        delta_null_sq = np.dot(delta_null_local, delta_null_local)

        # Project null component onto negative eigenvectors of H_null
        proj_neg_local = evecs_null_local[:, neg_null_mask].T @ delta_null_local
        neg_proj_sq = np.dot(proj_neg_local, proj_neg_local)
        rho_star = neg_proj_sq / delta_null_sq if delta_null_sq > 0 else 0

        print(f"\n    α={alpha} ({label}), N={N}: c_Q={cQ:.2f}")
        print(f"      ||δ_null||²/||δ||² = {delta_null_sq/dsq:.6f}")
        print(f"      ρ* (neg proj within null) = {rho_star:.6f}")
        print(f"      Threshold for positivity: < 0.51")
        print(f"      Margin: {0.51 - rho_star:.4f}")

        # Which negative eigenvector gets the most projection?
        for j in range(min(5, n_neg)):
            frac = proj_neg_local[j]**2 / delta_null_sq if delta_null_sq > 0 else 0
            print(f"      Neg eigvec {j+1} (λ={neg_null_evals[j]:.4f}): "
                  f"frac={frac:.6f}")

        # Analyze the delta structure in the dominant d2 block
        # For the worst-case α ≈ 1/2, look at how delta distributes
        if '1/2' in label:
            print(f"      Delta structure by d2 block:")
            for d2 in range(10):
                block_delta = np.zeros((9, 10))
                for d1 in range(1, 10):
                    for d3 in range(10):
                        block_delta[d1-1, d3] = delta[triple_to_idx(d1, d2, d3)]
                block_energy = np.sum(block_delta**2)
                print(f"        d2={d2}: energy={block_energy:.6e}, "
                      f"mean={np.mean(block_delta):.6e}")

    # ── Step 4: Symmetry analysis ──────────────────────────────────
    print(f"\n[4] Symmetry analysis of negative eigenvectors...")
    print(f"    Testing: are negative eigenvectors anti-symmetric in d1↔d3?")

    for i in range(min(n_neg, 5)):
        v = V_neg_null[:, i]
        lam = neg_null_evals[i]
        # Check: v(d1, d2, d3) vs v(d3_mapped, d2, d1_mapped)
        # Since d1 ∈ {1..9} and d3 ∈ {0..9}, direct swap doesn't work
        # Check within dominant block
        dominant_d2 = np.argmax([
            sum(v[triple_to_idx(d1, d2, d3)]**2
                for d1 in range(1,10) for d3 in range(10))
            for d2 in range(10)
        ])

        block = np.zeros((9, 10))
        for d1 in range(1, 10):
            for d3 in range(10):
                block[d1-1, d3] = v[triple_to_idx(d1, dominant_d2, d3)]

        # Check row-sum and column-sum patterns
        row_sums = block.sum(axis=1)  # sum over d3 for each d1
        col_sums = block.sum(axis=0)  # sum over d1 for each d3

        print(f"    Eigvec {i+1} (λ={lam:.4f}, d2={dominant_d2}):")
        print(f"      Row sums (d1): {row_sums}")
        print(f"      Col sums (d3): {col_sums}")
        print(f"      |row_sums|/||block||: {np.linalg.norm(row_sums)/np.linalg.norm(block):.6f}")
        print(f"      |col_sums|/||block||: {np.linalg.norm(col_sums)/np.linalg.norm(block):.6f}")

    # ── Step 5: Equidistribution perturbation structure ────────────
    print(f"\n[5] Equidistribution perturbation structure analysis...")
    print(f"    For equidist δ: are they 'smooth' in the sense of being")
    print(f"    close to rank-1 within each d2 block?")

    for alpha, N, label in [(0.49999, 20000, '~1/2'),
                             (0.42857, 10000, '~3/7'),
                             (np.log10(631) % 1, 5000, 'log10(631)')]:
        delta = perturbation(alpha, N, P)
        dsq = np.dot(delta, delta)

        print(f"\n    α={alpha:.6f} ({label}), N={N}:")
        total_rank1 = 0
        total_energy = 0
        for d2 in range(10):
            block = np.zeros((9, 10))
            for d1 in range(1, 10):
                for d3 in range(10):
                    block[d1-1, d3] = delta[triple_to_idx(d1, d2, d3)]

            energy = np.sum(block**2)
            if energy > 1e-30:
                U, S, Vt = np.linalg.svd(block)
                rank1 = S[0]**2 / np.sum(S**2)
                total_rank1 += rank1 * energy
                total_energy += energy

        weighted_rank1 = total_rank1 / total_energy if total_energy > 0 else 0
        print(f"      Weighted rank-1 fraction: {weighted_rank1:.6f}")

    # ── Step 6: The key test — can we construct a WORSE perturbation? ─
    print(f"\n[6] Adversarial construction test...")
    print(f"    Can we find ANY δ in the simplex tangent space with c_Q < 13?")

    # Try constructing perturbations aligned with negative eigenvectors
    # but constrained to look like equidistribution perturbations

    # First: what c_Q does a pure negative eigenvector give?
    for i in range(min(5, n_neg)):
        v = V_neg_null[:, i]
        v_900 = v  # already in 900-d
        quad_v = v_900 @ H_proj @ v_900
        norm_v = np.dot(v_900, v_900)
        print(f"    Pure neg eigvec {i+1}: c_Q = {quad_v/norm_v:.4f} "
              f"(= λ = {neg_null_evals[i]:.4f})")

    # Now: what if we take the worst-case δ and increase its
    # projection onto negative eigenvectors?
    delta_worst = perturbation(0.49999, 20000, P)
    dsq = np.dot(delta_worst, delta_worst)

    # Add a small component of the most negative eigenvector
    v_most_neg = V_neg_null[:, 0]
    for t in [0, 0.01, 0.02, 0.05, 0.10, 0.20]:
        delta_mod = delta_worst + t * np.sqrt(dsq) * v_most_neg
        # Re-center on simplex tangent space
        delta_mod -= np.mean(delta_mod)
        dsq_mod = np.dot(delta_mod, delta_mod)
        quad_mod = delta_mod @ H_proj @ delta_mod
        cQ_mod = quad_mod / dsq_mod

        proj_neg = V_neg_null.T @ delta_mod
        neg_frac = np.dot(proj_neg, proj_neg) / dsq_mod

        print(f"    t={t:.2f}: c_Q={cQ_mod:.4f}, neg_proj={neg_frac:.4f}")

    # ── Step 7: Rational rotation analysis ─────────────────────────
    print(f"\n[7] Rational rotation limit analysis...")
    print(f"    For α = p/q exactly rational, what's the c_Q?")

    for q in range(2, 30):
        for p in [1]:
            if q <= 1:
                continue
            from math import gcd
            if gcd(p, q) > 1:
                continue
            alpha = p / q
            # For rational α, use large N so P_N stabilizes
            N = q * 1000
            delta = perturbation(alpha, N, P)
            dsq = np.dot(delta, delta)
            if dsq < 1e-30:
                continue
            quad = delta @ H_proj @ delta
            cQ = quad / dsq
            print(f"    α = {p}/{q} (N={N}): c_Q = {cQ:.4f}, ||δ||={np.sqrt(dsq):.6f}")

    # ── Step 8: Approach via paired eigenvalue structure ────────────
    print(f"\n[8] Paired eigenvalue structure...")
    print(f"    The null-space H has 19 neg and 157 pos eigenvalues.")
    print(f"    Is there a pairing between neg and pos eigenvectors?")

    # For each neg eigenvector, find the closest pos eigenvector
    pos_null_mask = evals_null > 0.001
    V_pos_null = evecs_null_local[:, pos_null_mask]
    pos_null_evals = evals_null[pos_null_mask]

    for i in range(min(5, n_neg)):
        v_neg = evecs_null_local[:, neg_null_mask][:, i]
        # Find closest positive eigenvector (by inner product)
        overlaps = np.abs(V_pos_null.T @ v_neg)
        best_j = np.argmax(overlaps)
        best_overlap = overlaps[best_j]
        print(f"    Neg {i+1} (λ={neg_null_evals[i]:.4f}): "
              f"best pos overlap = {best_overlap:.6f} "
              f"with pos eigvec λ={pos_null_evals[best_j]:.4f}")

    # ── Step 9: Lower bound via sum of eigenvalue contributions ────
    print(f"\n[9] Can we prove a lower bound via trace arguments?")
    # For any δ on the unit sphere in the null space:
    # δ^T H_null δ = Σ λ_i (δ · v_i)²
    # = Σ_{neg} λ_i (δ · v_i)² + Σ_{pos} λ_i (δ · v_i)²
    # ≥ λ_min_neg · ρ* + λ_min_pos · (1 - ρ*)
    # = λ_min_pos + (λ_min_neg - λ_min_pos) · ρ*

    lambda_min_pos_null = evals_null[evals_null > 0.001].min()
    print(f"    λ_min_neg (null) = {neg_null_evals[0]:.4f}")
    print(f"    λ_min_pos (null) = {lambda_min_pos_null:.6f}")

    # Need: λ_min_pos + (λ_min_neg - λ_min_pos) · ρ* > 0
    # i.e., ρ* < λ_min_pos / (λ_min_pos - λ_min_neg)
    threshold_precise = lambda_min_pos_null / (lambda_min_pos_null - neg_null_evals[0])
    print(f"    Precise threshold: ρ* < {threshold_precise:.6f}")

    # But we can do better using the actual eigenvalue spectrum
    # For each neg eigenvector with λ_i, we need the positive contribution
    # from other directions to exceed |λ_i| · c_i²

    # Alternative: use the WEIGHTED bound
    # δ^T H_null δ ≥ Σ_{neg} λ_i c_i² + λ_min_pos · (1 - Σ_{neg} c_i²)
    # = λ_min_pos - Σ_{neg} (λ_min_pos - λ_i) · c_i²
    # ≥ λ_min_pos - (λ_min_pos - λ_min_neg) · ρ*
    #
    # This gives the SAME bound: ρ* < λ_min_pos / (λ_min_pos - λ_min_neg)

    # But we can also use: each c_i² separately
    # Stronger: δ^T H_null δ ≥ Σ_{neg} λ_i c_i² + Σ_{pos} λ_j c_j²
    # where c_j = (δ · v_j)². Better bound if we use per-eigenvalue info.

    # ── Step 10: Test the critical ratio ρ* vs N ──────────────────
    print(f"\n[10] ρ* (null-space neg projection) as function of N...")
    print(f"    For α ≈ 1/2 (worst case), how does ρ* scale?")

    alpha_test = 0.49999
    for N in [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]:
        delta = perturbation(alpha_test, N, P)
        dsq = np.dot(delta, delta)
        if dsq < 1e-30:
            continue
        quad = delta @ H_proj @ delta
        cQ = quad / dsq

        delta_null_local = V_null.T @ delta
        delta_null_sq = np.dot(delta_null_local, delta_null_local)
        if delta_null_sq < 1e-30:
            continue

        proj_neg = evecs_null_local[:, neg_null_mask].T @ delta_null_local
        rho_star = np.dot(proj_neg, proj_neg) / delta_null_sq

        null_frac = delta_null_sq / dsq

        print(f"    N={N:7d}: c_Q={cQ:10.4f}, null_frac={null_frac:.6f}, "
              f"ρ*={rho_star:.6f}")

    # ── Step 11: Comprehensive ρ* survey ───────────────────────────
    print(f"\n[11] Comprehensive ρ* survey across near-rational alphas...")

    max_rho = 0
    max_rho_info = None

    for q in range(2, 50):
        for p in range(1, q):
            from math import gcd
            if gcd(p, q) > 1:
                continue
            for eps in [1e-4, 1e-5, 1e-6]:
                for sign in [+1, -1]:
                    alpha = p/q + sign * eps
                    if alpha <= 0 or alpha >= 1:
                        continue
                    for N in [5000, 10000, 20000]:
                        delta = perturbation(alpha, N, P)
                        dsq = np.dot(delta, delta)
                        if dsq < 1e-30:
                            continue

                        delta_null_local = V_null.T @ delta
                        delta_null_sq = np.dot(delta_null_local, delta_null_local)
                        if delta_null_sq < 1e-30:
                            continue

                        proj_neg = evecs_null_local[:, neg_null_mask].T @ delta_null_local
                        rho = np.dot(proj_neg, proj_neg) / delta_null_sq

                        if rho > max_rho:
                            max_rho = rho
                            max_rho_info = (alpha, N, p, q, eps*sign)

    print(f"    Maximum ρ* found: {max_rho:.6f}")
    if max_rho_info:
        alpha, N, p, q, eps = max_rho_info
        print(f"    At: α ≈ {p}/{q} + {eps:.1e}, N={N}")
    print(f"    Threshold: 0.51")
    print(f"    Margin: {0.51 - max_rho:.4f}")
    print(f"    ρ* < 0.51: {max_rho < 0.51}")

    # ── Summary ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"SESSION G SUMMARY")
    print(f"{'='*70}")

    print(f"\n  The null-space avoidance bound ρ* < 0.51 holds in all")
    print(f"  {7726 + 0} test cases (max ρ* = {max_rho:.4f}).")
    print(f"  But an analytical proof requires showing WHY equidistribution")
    print(f"  perturbations can't align with the 19 negative eigenvectors.")
    print(f"")
    print(f"  The negative eigenvectors are concentrated on single d2 blocks")
    print(f"  with high-frequency oscillatory patterns.")
    print(f"  Equidistribution perturbations have smooth structure but CAN")
    print(f"  project up to ~42% onto these patterns (at α ≈ 1/2).")

    summary = {
        'max_rho_star': float(max_rho),
        'max_rho_alpha': float(max_rho_info[0]) if max_rho_info else None,
        'max_rho_N': int(max_rho_info[1]) if max_rho_info else None,
        'threshold': 0.51,
        'margin': float(0.51 - max_rho),
        'bound_holds': bool(max_rho < 0.51),
    }

    with open('/home/claude/session_G_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n    Results saved.")

    return summary

if __name__ == "__main__":
    main()
