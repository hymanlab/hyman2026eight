#!/usr/bin/env python3
"""
Session F Phase 3: Refined proof strategy.

Key insight: The Weyl bound (Strategy B) fails because it uses ||H(P)-H(M)||_op = 55.4
as a worst-case perturbation. But the ACTUAL restriction of H_F(P) to the Markov
null space may be much better than -55.4.

This script:
1. Computes H_F(P) restricted to the Markov null space
2. Analyzes where the negative eigenvectors of H_F(P) live relative to Markov decomposition
3. Develops a tight bound using the actual spectral structure
"""

import numpy as np
import json

# Load functions from Phase 1
exec(open('/home/claude/session_F_explore.py').read().replace('if __name__', 'if False'))

def main():
    print("=" * 70)
    print("SESSION F PHASE 3: Refined Proof Strategy")
    print("=" * 70)

    # ── Build spectral data ────────────────────────────────────────
    print("\n[1] Building spectral decompositions...")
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

    # Markov null space: eigenvectors with |λ| < 0.01
    null_mask = np.abs(evals_M) < 0.01
    V_null = evecs_M[:, null_mask]   # 900 x 180
    null_dim = V_null.shape[1]

    # Markov positive space
    pos_mask_M = evals_M > 0.01
    V_pos_M = evecs_M[:, pos_mask_M] # 900 x 720
    pos_evals_M = evals_M[pos_mask_M]

    print(f"    Markov null space: dim = {null_dim}")
    print(f"    Markov positive space: dim = {V_pos_M.shape[1]}")
    print(f"    Markov λ_min^+ = {pos_evals_M.min():.4f}")

    # ── Step 2: Restrict H_F(P) to Markov null space ──────────────
    print("\n[2] H_F(P) restricted to Markov null space...")
    H_null = V_null.T @ H_proj @ V_null  # 180 x 180
    evals_null, evecs_null = np.linalg.eigh(H_null)
    evals_null.sort()

    n_neg_null = np.sum(evals_null < -0.001)
    n_zero_null = np.sum(np.abs(evals_null) <= 0.001)
    n_pos_null = np.sum(evals_null > 0.001)

    print(f"    Eigenvalues of H_F(P)|_null:")
    print(f"      Negative (|λ|>0.001): {n_neg_null}")
    print(f"      Near-zero: {n_zero_null}")
    print(f"      Positive:  {n_pos_null}")
    print(f"      λ_min = {evals_null[0]:.8f}")
    print(f"      λ_max = {evals_null[-1]:.8f}")

    if n_neg_null == 0:
        print(f"    *** H_F(P)|_null is PSD! λ_min = {evals_null[0]:.8f} ***")
    else:
        print(f"    H_F(P)|_null has {n_neg_null} negative eigenvalues")
        print(f"    Most negative: {evals_null[:5]}")

    # ── Step 3: Restrict H_F(P) to Markov positive space ──────────
    print("\n[3] H_F(P) restricted to Markov positive space...")
    H_pos = V_pos_M.T @ H_proj @ V_pos_M  # 720 x 720
    evals_pos, evecs_pos = np.linalg.eigh(H_pos)
    evals_pos.sort()

    n_neg_pos = np.sum(evals_pos < -0.001)
    print(f"    λ_min of H_F(P)|_pos_space = {evals_pos[0]:.4f}")
    print(f"    Negative eigenvalues: {n_neg_pos}")
    if n_neg_pos > 0:
        print(f"    Most negative: {evals_pos[:5]}")

    # ── Step 4: Cross-term analysis ────────────────────────────────
    print("\n[4] Cross-term H_F(P) between null and positive spaces...")
    H_cross = V_null.T @ H_proj @ V_pos_M  # 180 x 720
    cross_norm = np.linalg.norm(H_cross, ord=2)
    print(f"    ||H_cross||_op = {cross_norm:.6f}")
    print(f"    ||H_cross||_F  = {np.linalg.norm(H_cross):.6f}")

    # ── Step 5: Block decomposition bound ──────────────────────────
    print("\n[5] Block decomposition bound...")
    print(f"    For δ = δ_null + δ_⊥:")
    print(f"    δ^T H δ = δ_null^T H_null δ_null + 2 δ_null^T H_cross δ_⊥ + δ_⊥^T H_pos δ_⊥")
    print(f"")
    print(f"    H_null: λ_min = {evals_null[0]:.6f}")
    print(f"    H_pos:  λ_min = {evals_pos[0]:.4f}")
    print(f"    H_cross: ||·||_op = {cross_norm:.6f}")
    print(f"")

    # Using the AM-GM type bound:
    # 2 |δ_null^T H_cross δ_⊥| ≤ ε||δ_null||² + (1/ε)||H_cross||²||δ_⊥||²
    # or more precisely by Cauchy-Schwarz:
    # |2 δ_null^T H_cross δ_⊥| ≤ 2 ||H_cross|| ||δ_null|| ||δ_⊥||
    # ≤ ε ||δ_null||² + ||H_cross||²/ε ||δ_⊥||²

    lambda_null_min = evals_null[0]
    lambda_pos_min = evals_pos[0]

    # Optimal ε: balance the terms
    # Need: lambda_null_min - ε > 0 AND lambda_pos_min - cross_norm²/ε > 0
    # From first: ε < lambda_null_min
    # From second: ε > cross_norm²/lambda_pos_min

    if lambda_null_min > 0:
        eps_lower = cross_norm**2 / lambda_pos_min
        eps_upper = lambda_null_min
        print(f"    ε must be in ({eps_lower:.6f}, {eps_upper:.6f})")

        if eps_lower < eps_upper:
            eps_opt = np.sqrt(eps_lower * eps_upper)
            bound_null = lambda_null_min - eps_opt
            bound_pos = lambda_pos_min - cross_norm**2 / eps_opt
            overall_bound = min(bound_null, bound_pos)
            print(f"    Optimal ε = {eps_opt:.6f}")
            print(f"    Bound on null component: {bound_null:.6f}")
            print(f"    Bound on pos component:  {bound_pos:.6f}")
            print(f"    OVERALL LOWER BOUND: δ^T H_F(P) δ ≥ {overall_bound:.6f} ||δ||²")
            print(f"")
            if overall_bound > 0:
                print(f"    *** PROOF SUCCEEDS! Universal constant C = {overall_bound:.6f} ***")
            else:
                print(f"    Block bound gives negative result; need refinement")
        else:
            print(f"    ε range is empty — cross-term too large for this approach")
    else:
        print(f"    λ_null_min < 0 — null space bound is negative")

    # ── Step 6: Alternative — direct 2x2 block Schur complement ───
    print("\n[6] 2x2 block Schur complement analysis...")
    # For the block matrix:
    # [H_null   H_cross] [δ_null]
    # [H_cross^T H_pos ] [δ_⊥  ]
    # PSD iff H_null ≻ 0 and H_pos - H_cross^T H_null^{-1} H_cross ≻ 0

    if lambda_null_min > 0:
        print(f"    H_null ≻ 0: YES (λ_min = {lambda_null_min:.6f})")

        # Compute Schur complement
        H_null_inv = np.linalg.inv(H_null)
        schur = H_pos - H_cross.T @ H_null_inv @ H_cross
        evals_schur = np.linalg.eigvalsh(schur)
        print(f"    Schur complement λ_min = {evals_schur.min():.4f}")
        print(f"    Schur complement all positive: {all(evals_schur > -0.001)}")
        if evals_schur.min() > 0:
            print(f"    *** FULL PSD PROOF VIA SCHUR COMPLEMENT ***")
            print(f"    The block matrix [H_null, H_cross; H_cross^T, H_pos] is PSD")
            print(f"    with minimum eigenvalue from Schur complement = {evals_schur.min():.4f}")

    # ── Step 7: Where do the negative eigenvectors of H_F(P) live? ─
    print("\n[7] Negative eigenvectors of H_F(P) in Markov decomposition...")
    neg_mask_P = evals_P < -1e-6
    V_neg_P = evecs_P[:, neg_mask_P]
    neg_evals_P = evals_P[neg_mask_P]

    for i in range(min(len(neg_evals_P), 10)):
        v = V_neg_P[:, i]
        # Project onto null and positive
        proj_null = V_null.T @ v
        proj_pos = V_pos_M.T @ v
        null_frac = np.dot(proj_null, proj_null)
        pos_frac = np.dot(proj_pos, proj_pos)
        print(f"    Neg eigvec {i+1} (λ={neg_evals_P[i]:.6f}): "
              f"null_frac={null_frac:.6f}, pos_frac={pos_frac:.6f}")

    # ── Step 8: Verify with worst-case perturbation ────────────────
    print("\n[8] Verification with worst-case near-rational perturbation...")
    for alpha, N, label in [(0.4999900, 20000, '~1/2'),
                             (0.5000100, 20000, '~1/2+'),
                             (0.3333433, 20000, '~1/3'),
                             (0.42857, 10000, '~3/7'),
                             (np.log10(631) % 1, 5000, 'log10(631)')]:
        delta = perturbation(alpha, N, P)
        dsq = np.dot(delta, delta)
        if dsq < 1e-30:
            continue

        quad = delta @ H_proj @ delta
        cQ = quad / dsq

        # Block decomposition
        d_null = V_null.T @ delta
        d_pos = V_pos_M.T @ delta
        null_frac = np.dot(d_null, d_null) / dsq
        pos_frac = np.dot(d_pos, d_pos) / dsq

        q_null = d_null @ H_null @ d_null
        q_pos = d_pos @ (V_pos_M.T @ H_proj @ V_pos_M) @ d_pos
        q_cross = 2 * d_null @ H_cross @ d_pos

        print(f"    α={alpha:.7f} ({label}), N={N}: c_Q={cQ:.2f}")
        print(f"      null_frac={null_frac:.4f}, pos_frac={pos_frac:.4f}")
        print(f"      q_null={q_null:.6f}, q_pos={q_pos:.6f}, q_cross={q_cross:.6f}")
        print(f"      total={q_null + q_pos + q_cross:.6f}, "
              f"total/||δ||²={cQ:.4f}")

    # ── Save results ───────────────────────────────────────────────
    results = {
        'lambda_null_min': float(evals_null[0]),
        'lambda_null_max': float(evals_null[-1]),
        'n_neg_in_null': int(n_neg_null),
        'n_pos_in_null': int(n_pos_null),
        'lambda_pos_restricted_min': float(evals_pos[0]),
        'cross_term_norm': float(cross_norm),
        'null_is_PSD': bool(evals_null[0] > -0.001),
    }

    if lambda_null_min > 0:
        results['eps_lower'] = float(eps_lower)
        results['eps_upper'] = float(eps_upper)
        results['block_bound'] = float(overall_bound) if eps_lower < eps_upper else None
        if 'evals_schur' in dir():
            results['schur_min'] = float(evals_schur.min())
            results['schur_all_positive'] = bool(evals_schur.min() > -0.001)

    with open('/home/claude/session_F3_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n    Results saved to session_F3_results.json")

if __name__ == "__main__":
    main()
