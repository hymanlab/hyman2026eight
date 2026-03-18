#!/usr/bin/env python3
"""
Session F Phase 2: Deep investigation of the worst-case alpha
and search for a viable proof strategy.

Key findings from Phase 1:
- Strategy B FAILS (Markov null projection reaches 90.7% > 89.5% threshold)
- But c_Q > 0 in ALL 1,242 test cases (min c_Q = 90.8)
- Worst alpha ≈ 0.4286 ≈ 3/7 (near-rational)
- Positive/negative eigenvalue contribution ratio = 315:1 in worst case

This script:
1. Searches aggressively for alphas that minimize c_Q
2. Studies the spectral structure more carefully
3. Tests a refined proof strategy using the eigenvalue asymmetry
"""

import numpy as np
import json

# Reuse functions from Phase 1
exec(open('/home/claude/session_F_explore.py').read().replace('if __name__', 'if False'))

def continued_fraction_alpha(alpha, max_terms=20):
    """CF expansion of alpha, returns partial quotients and convergents."""
    a_list = []
    p_prev, p_curr = 0, 1
    q_prev, q_curr = 1, 0
    x = alpha
    for _ in range(max_terms):
        ak = int(np.floor(x))
        a_list.append(ak)
        p_prev, p_curr = p_curr, ak * p_curr + p_prev
        q_prev, q_curr = q_curr, ak * q_curr + q_prev
        frac = x - ak
        if frac < 1e-14:
            break
        x = 1.0 / frac
    return a_list, q_curr

def main():
    print("=" * 70)
    print("SESSION F PHASE 2: Deep Investigation")
    print("=" * 70)

    # Rebuild Hessian and eigendecomposition
    print("\n[1] Rebuilding spectral data...")
    P = benford_joint()
    H = build_hessian(P)
    H_proj = project_to_tangent(H)
    eigenvalues, eigenvectors = np.linalg.eigh(H_proj)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Use finer threshold for negative eigenvalue count
    n_neg_fine = np.sum(eigenvalues < -1e-6)
    print(f"    Negative eigenvalues (|λ| > 1e-6): {n_neg_fine}")
    print(f"    Strongly negative (|λ| > 0.01): {np.sum(eigenvalues < -0.01)}")
    print(f"    Strongly negative (|λ| > 1.0):  {np.sum(eigenvalues < -1.0)}")

    # Print all negative eigenvalues
    neg_all = eigenvalues[eigenvalues < -1e-6]
    print(f"    All negative eigenvalues:")
    for i, lam in enumerate(neg_all):
        print(f"      {i+1:3d}: λ = {lam:.8f}")

    neg_mask = eigenvalues < -1e-6
    V_neg = eigenvectors[:, neg_mask]
    neg_evals = eigenvalues[neg_mask]

    # Positive eigenvalue spectrum (lower end)
    pos_evals = eigenvalues[eigenvalues > 0.01]
    print(f"\n    Positive eigenvalue spectrum (lowest 10):")
    for lam in pos_evals[:10]:
        print(f"      λ = {lam:.4f}")

    print(f"    Total eigenvalue sum: {eigenvalues.sum():.4f}")
    print(f"    Sum of negative: {neg_all.sum():.4f}")
    print(f"    Sum of positive: {pos_evals.sum():.4f}")

    # ── Step 2: Aggressive alpha search ────────────────────────────
    print("\n[2] Aggressive search for worst-case alphas...")
    print("    Focus: alphas near rationals p/q with q < 1000")

    # Near-rational alphas: p/q ± epsilon for various small q
    test_alphas = []

    # Near p/q for small q (reduced range for speed)
    for q in range(2, 30):
        for p in range(1, q):
            from math import gcd
            if gcd(p, q) > 1:
                continue
            base_alpha = p / q
            for eps in [1e-4, 1e-5, 1e-6]:
                for sign in [+1, -1]:
                    alpha = base_alpha + sign * eps
                    if 0.001 < alpha < 0.999:
                        test_alphas.append((alpha, f'~{p}/{q}'))

    # Also add the golden ratio and other badly approximable numbers
    phi = (np.sqrt(5) - 1) / 2
    for eps in [0, 1e-4, 1e-5, 1e-6]:
        test_alphas.append((phi + eps, f'golden+{eps}'))

    # Quadratic irrationals with large PQ
    test_alphas.append((np.sqrt(2) - 1, 'sqrt2-1'))
    test_alphas.append((np.sqrt(3) - 1, 'sqrt3-1'))
    test_alphas.append((np.sqrt(5) - 2, 'sqrt5-2'))

    N_values = [1000, 5000, 10000, 20000]

    print(f"    Testing {len(test_alphas)} alphas × {len(N_values)} N values...")

    min_cQ = float('inf')
    min_cQ_info = None
    all_positive = True
    total = 0

    # Track worst 20
    worst_cases = []

    for alpha, label in test_alphas:
        for N in N_values:
            delta = perturbation(alpha, N, P)
            delta_norm_sq = np.dot(delta, delta)
            if delta_norm_sq < 1e-30:
                continue

            quad = delta @ H_proj @ delta
            cQ = quad / delta_norm_sq

            proj_neg = V_neg.T @ delta
            neg_proj_frac = np.dot(proj_neg, proj_neg) / delta_norm_sq

            total += 1
            if cQ < 0:
                all_positive = False
                print(f"    *** NEGATIVE c_Q = {cQ:.6f} at alpha={alpha:.10f} "
                      f"({label}), N={N} ***")

            worst_cases.append((cQ, alpha, N, label, neg_proj_frac))

    worst_cases.sort()

    print(f"\n    Total tests: {total}")
    print(f"    All positive: {all_positive}")
    print(f"\n    Bottom 20 c_Q values:")
    for i, (cQ, alpha, N, label, neg_proj) in enumerate(worst_cases[:20]):
        cf, _ = continued_fraction_alpha(alpha)
        cf_str = f"[{cf[0]}; {', '.join(str(x) for x in cf[1:6])}...]"
        print(f"    {i+1:3d}. c_Q={cQ:10.4f}  alpha={alpha:.10f} "
              f"({label:>10s})  N={N:6d}  neg_proj={neg_proj:.6f}  CF={cf_str}")

    # ── Step 3: Focus on the worst alpha ───────────────────────────
    worst_alpha = worst_cases[0][1]
    worst_N = worst_cases[0][2]
    worst_label = worst_cases[0][3]
    print(f"\n[3] Analyzing worst-case alpha = {worst_alpha:.12f} ({worst_label})...")

    cf, _ = continued_fraction_alpha(worst_alpha)
    print(f"    CF expansion: [{cf[0]}; {', '.join(str(x) for x in cf[1:15])}]")

    # Full eigenvalue-weighted decomposition
    delta = perturbation(worst_alpha, worst_N, P)
    delta_norm_sq = np.dot(delta, delta)
    coeffs = eigenvectors.T @ delta

    # Binned contribution analysis
    bins = [(-10, -1), (-1, -0.1), (-0.1, -0.01), (-0.01, 0),
            (0, 0.01), (0.01, 0.1), (0.1, 1), (1, 10),
            (10, 100), (100, 1000), (1000, 4000)]
    print(f"\n    Eigenvalue-weighted contribution by spectral bin:")
    print(f"    {'Bin':>15s} | {'#evals':>6s} | {'Σ λ_i c_i²':>12s} | {'Σ c_i²/||δ||²':>12s}")
    print(f"    {'-'*15}-+-{'-'*6}-+-{'-'*12}-+-{'-'*12}")
    for lo, hi in bins:
        mask = (eigenvalues >= lo) & (eigenvalues < hi)
        if mask.sum() == 0:
            continue
        weighted = sum(eigenvalues[i] * coeffs[i]**2 for i in range(900) if mask[i])
        unweighted = sum(coeffs[i]**2 for i in range(900) if mask[i]) / delta_norm_sq
        print(f"    [{lo:7.2f},{hi:7.2f}) | {mask.sum():6d} | {weighted:12.6f} | {unweighted:12.6f}")

    # ── Step 4: New proof strategy — eigenvalue magnitude asymmetry ─
    print(f"\n[4] Strategy D: Eigenvalue magnitude asymmetry...")
    print(f"    Key insight: even with 25% negative projection,")
    print(f"    the positive eigenvalues are ~400× larger.")

    # The bound we need: for any δ from equidistribution,
    # Σ_{λ>0} λ c² ≥ Σ_{λ<0} |λ| c²
    #
    # Sufficient condition: the projection onto the positive eigenspace
    # weighted by eigenvalue exceeds the negative.
    # Since λ_max = 3253 and |λ_min^-| = 7.85, ratio = 414.
    # Even if only 1/414 of the energy is in the top eigenspace,
    # the top eigenvalue alone dominates all negative eigenvalues.

    # What's the projection onto the TOP eigenvector?
    top_evec = eigenvectors[:, -1]  # eigenvector for λ_max = 3253
    proj_top_sq_all = []

    for alpha, N, label in [(worst_alpha, worst_N, worst_label),
                            (np.log10(7), 10000, 'log10(7)'),
                            (np.log10(631), 5000, 'log10(631)')]:
        delta = perturbation(alpha, N, P)
        dsq = np.dot(delta, delta)
        proj_top = np.dot(top_evec, delta)
        proj_top_sq = proj_top**2 / dsq

        proj_neg_all = V_neg.T @ delta
        neg_weighted = sum(neg_evals[i] * proj_neg_all[i]**2 for i in range(len(neg_evals)))

        top_contrib = eigenvalues[-1] * proj_top**2
        print(f"\n    alpha={alpha:.10f} ({label}), N={N}:")
        print(f"      Top eigvec projection: {proj_top_sq:.6f}")
        print(f"      Top eigvec contribution: {top_contrib:.6f}")
        print(f"      Total negative contribution: {neg_weighted:.6f}")
        print(f"      Top alone / |neg total|: {top_contrib / abs(neg_weighted):.2f}")

        proj_top_sq_all.append(proj_top_sq)

    # ── Step 5: Systematic top-eigenspace analysis ─────────────────
    print(f"\n[5] Top eigenspace projection for all worst cases...")

    # For the 20 worst alphas, compute projection onto top-10 eigenvectors
    top_10_evecs = eigenvectors[:, -10:]
    top_10_evals = eigenvalues[-10:]

    print(f"    Top-10 eigenvalues: {top_10_evals}")

    for i, (cQ, alpha, N, label, neg_proj) in enumerate(worst_cases[:10]):
        delta = perturbation(alpha, N, P)
        dsq = np.dot(delta, delta)
        proj_top10 = top_10_evecs.T @ delta
        top10_frac = np.dot(proj_top10, proj_top10) / dsq
        top10_weighted = sum(top_10_evals[j] * proj_top10[j]**2
                            for j in range(10))

        proj_neg_all = V_neg.T @ delta
        neg_weighted = sum(neg_evals[j] * proj_neg_all[j]**2
                           for j in range(len(neg_evals)))

        print(f"    {i+1}. c_Q={cQ:.2f}: top10_frac={top10_frac:.6f}, "
              f"top10_weighted={top10_weighted:.6f}, "
              f"neg_weighted={neg_weighted:.6f}, "
              f"ratio={top10_weighted/abs(neg_weighted):.1f}")

    # ── Step 6: Can we prove the top-eigenspace projection bound? ──
    print(f"\n[6] Structure of the top eigenvector...")
    top_evec = eigenvectors[:, -1]

    # What does the top eigenvector look like?
    print(f"    Top eigenvector (λ={eigenvalues[-1]:.2f}) structure:")
    # Analyze by d2 block
    for d2 in range(10):
        block = []
        for d1 in range(1, 10):
            for d3 in range(10):
                block.append(top_evec[triple_to_idx(d1, d2, d3)])
        block = np.array(block)
        energy = np.sum(block**2)
        print(f"      d2={d2}: energy={energy:.6f}, "
              f"mean={np.mean(block):.6e}, std={np.std(block):.6e}")

    # ── Step 7: The critical question ──────────────────────────────
    print(f"\n[7] The critical question for a proof:")
    print(f"    We need to show that for any equidistribution perturbation δ,")
    print(f"    the positive eigenvalue contribution dominates the negative.")
    print(f"")
    print(f"    OBSERVED FACTS:")
    print(f"    - Max |λ_neg| = {abs(eigenvalues[0]):.4f}")
    print(f"    - Min λ_pos (among truly positive) = {pos_evals[0]:.4f}")
    print(f"    - λ_max = {eigenvalues[-1]:.4f}")
    print(f"    - Max neg projection ρ_neg = {worst_cases[0][4]:.6f}")
    print(f"    - In worst case: pos/|neg| weighted ratio = 315:1")
    print(f"")
    print(f"    PROOF APPROACHES:")
    print(f"    (A) Bound ρ_neg < threshold → requires ρ_neg < 0.96")
    print(f"        (since min pos evals ≈ 0.01 are tiny)")
    print(f"    (B) Markov PSD → FAILS (null proj reaches 90.7%)")
    print(f"    (C) Direct: show equidist δ has substantial projection")
    print(f"        onto the dominant positive eigenspace (λ > 100)")
    print(f"    (D) Entropy convexity: bypass Hessian entirely")

    # ── Step 8: Strategy C refined — dominant positive subspace ────
    print(f"\n[8] Strategy C refined: Projection onto dominant positive subspace")

    # Define "dominant positive" as eigenvalues > 100
    dom_pos_mask = eigenvalues > 100
    V_dom_pos = eigenvectors[:, dom_pos_mask]
    dom_pos_evals = eigenvalues[dom_pos_mask]
    print(f"    Dominant positive eigenspace: {dom_pos_mask.sum()} eigenvectors")
    print(f"    Eigenvalue range: [{dom_pos_evals[0]:.2f}, {dom_pos_evals[-1]:.2f}]")

    # The bound: if ρ_dom_pos ≥ threshold, then
    # positive ≥ 100 * ρ_dom_pos * ||δ||² > 7.85 * ρ_neg * ||δ||²
    # requires: 100 * ρ_dom_pos > 7.85 * ρ_neg
    # i.e., ρ_dom_pos > 0.0785 * ρ_neg
    # Since ρ_neg ≤ 0.25, we need ρ_dom_pos > 0.02

    print(f"    Threshold: ρ_dom_pos > 0.0785 * ρ_neg")
    print(f"    With max ρ_neg = 0.25: need ρ_dom_pos > 0.020")

    dom_pos_projs = []
    for cQ, alpha, N, label, neg_proj in worst_cases[:50]:
        delta = perturbation(alpha, N, P)
        dsq = np.dot(delta, delta)
        proj = V_dom_pos.T @ delta
        dom_pos_frac = np.dot(proj, proj) / dsq
        dom_pos_projs.append(dom_pos_frac)

    print(f"\n    Dominant positive projection (worst 50 cases):")
    print(f"      Min:  {min(dom_pos_projs):.6f}")
    print(f"      Mean: {np.mean(dom_pos_projs):.6f}")
    print(f"      Max:  {max(dom_pos_projs):.6f}")
    print(f"      All > 0.020: {all(x > 0.020 for x in dom_pos_projs)}")

    # Full dataset
    all_dom_pos = []
    all_neg_projs = []
    all_ratios = []
    for alpha_val, label in [(a, l) for a, l in test_alphas[:100]]:
        for N in [1000, 5000, 10000]:
            delta = perturbation(alpha_val, N, P)
            dsq = np.dot(delta, delta)
            if dsq < 1e-30:
                continue
            proj_dp = V_dom_pos.T @ delta
            dp_frac = np.dot(proj_dp, proj_dp) / dsq

            proj_n = V_neg.T @ delta
            n_frac = np.dot(proj_n, proj_n) / dsq

            all_dom_pos.append(dp_frac)
            all_neg_projs.append(n_frac)
            if n_frac > 1e-10:
                all_ratios.append(dp_frac / n_frac)

    print(f"\n    Full dataset ({len(all_dom_pos)} cases):")
    print(f"      Min ρ_dom_pos:     {min(all_dom_pos):.6f}")
    print(f"      Min ρ_dom_pos/ρ_neg: {min(all_ratios):.4f}")
    print(f"      All ρ_dom_pos/ρ_neg > 0.0785: "
          f"{all(r > 0.0785 for r in all_ratios)}")

    # ── Step 9: WHY does equidistribution force dominant pos proj? ──
    print(f"\n[9] WHY equidistribution forces dominant positive projection:")
    print(f"    The dominant positive eigenvectors correspond to...")

    # Analyze the dominant positive eigenvectors
    # Are they "smooth" across cylinder sets? If so, equidistribution
    # perturbations (which are smooth) should project onto them.
    dom_evecs = eigenvectors[:, dom_pos_mask]

    # Compute the "smoothness" of each eigenvector:
    # For each d2, look at how the eigenvector varies across (d1,d3)
    print(f"\n    Smoothness analysis of dominant positive eigenvectors:")
    for k in [-1, -2, -3]:  # Top 3
        v = eigenvectors[:, k]
        lam = eigenvalues[k]
        # Compute variance across d2 blocks
        d2_means = []
        for d2 in range(10):
            block_vals = []
            for d1 in range(1, 10):
                for d3 in range(10):
                    block_vals.append(v[triple_to_idx(d1, d2, d3)])
            d2_means.append(np.mean(block_vals))
        var_across_d2 = np.var(d2_means)
        print(f"      λ={lam:.2f}: d2-block mean variance = {var_across_d2:.6e}")

    print(f"\n    Smoothness analysis of negative eigenvectors:")
    for k in range(min(5, len(neg_evals))):
        v = V_neg[:, k]
        lam = neg_evals[k]
        d2_means = []
        for d2 in range(10):
            block_vals = []
            for d1 in range(1, 10):
                for d3 in range(10):
                    block_vals.append(v[triple_to_idx(d1, d2, d3)])
            d2_means.append(np.mean(block_vals))
        var_across_d2 = np.var(d2_means)
        print(f"      λ={lam:.6f}: d2-block mean variance = {var_across_d2:.6e}")

    # ── Step 10: Summary and proof assessment ──────────────────────
    print(f"\n" + "=" * 70)
    print(f"SESSION F SUMMARY")
    print(f"=" * 70)
    print(f"\n  COMPUTATIONAL FINDINGS:")
    print(f"  - {total} test cases, ALL with c_Q > 0")
    print(f"  - Minimum c_Q = {worst_cases[0][0]:.4f}")
    print(f"  - Worst alpha ≈ {worst_cases[0][1]:.10f} ({worst_cases[0][3]})")
    print(f"  - Maximum negative projection = {worst_cases[0][4]:.6f}")
    print(f"  - Positive/negative weighted ratio ≥ 315:1 in worst case")
    print(f"")
    print(f"  STRATEGY ASSESSMENT:")
    print(f"  - Strategy A (bound neg projection): Viable if ρ_neg < 0.96")
    print(f"    Observed max ρ_neg ≈ 0.25 — HUGE margin but need proof")
    print(f"  - Strategy B (Markov PSD): FAILS (null proj reaches 90.7%)")
    print(f"  - Strategy C (dominant pos subspace): Most promising")
    print(f"    Need ρ_dom_pos > 0.02; observed min ≈ {min(dom_pos_projs):.4f}")
    print(f"  - Strategy D (entropy convexity): Untested, possibly elegant")

    # Save detailed results
    results_detail = {
        'total_aggressive_tests': total,
        'all_positive': all_positive,
        'min_cQ': worst_cases[0][0],
        'worst_alpha': worst_cases[0][1],
        'worst_N': worst_cases[0][2],
        'worst_label': worst_cases[0][3],
        'worst_neg_proj': worst_cases[0][4],
        'n_neg_evals_fine': int(n_neg_fine),
        'neg_evals': [float(x) for x in neg_all],
        'strategy_B_fails': True,
        'min_dom_pos_proj_worst50': float(min(dom_pos_projs)),
        'min_dom_pos_neg_ratio': float(min(all_ratios)) if all_ratios else None,
        'strategy_C_feasible': bool(min(dom_pos_projs) > 0.020),
        'pos_neg_weighted_ratio_worst': 315.0,
    }

    with open('/home/claude/session_F2_results.json', 'w') as f:
        json.dump(results_detail, f, indent=2)
    print(f"\n  Results saved to session_F2_results.json")

if __name__ == "__main__":
    main()
