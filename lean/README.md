# Lean formalization of the convergence theory

This folder formalizes the results of Section 4 of the paper, "Convergence of the outer
iteration", and the Banach lemma of the appendix, in Lean 4 (v4.37.1) with Mathlib
(v4.37.1). Every theorem listed below is fully proved. The project builds with no
`sorry`, and each theorem depends only on Lean's three standard axioms.

The theorems are abstract, as they are in the paper. The spaces, the frozen objective
`φ`, its gradient `G`, the frozen inverse update `I`, and the forward map `S` are
arbitrary objects satisfying the stated hypotheses. The SOSM discretization itself is not
formalized, and four facts about it enter as hypotheses without being checked here.

- The discrete residuals are smooth (Step 1 of the proof of the local theorem).
- The frozen problem is solvable (Remark `rem:frozen-solvable`).
- The frozen model is consistent with the nonlinear one (Appendix `pf:consistency`).
- The pressure has zero sensitivity in the test problem (Appendix `pf:pressure`).

The numerical experiments are outside the scope of the formalization.

## Building

```bash
cd lean
lake exe cache get          # download the prebuilt Mathlib, once
lake build                  # check every proof
lake env lean Audit.lean    # list the axioms each theorem depends on
```

For every theorem, `Audit.lean` should report a subset of `propext`, `Classical.choice`,
and `Quot.sound`.

## Correspondence with the paper

| Paper | Lean | File |
|---|---|---|
| Lemma `lem:banach` | `banach_on` | `Banach.lean` |
| Proposition `prop:certificate` | `certificate` | `Banach.lean` |
| Assumption `ass:global` (ii), (iii) | `FrozenBounds` | `Global.lean` |
| Lemma `lem:argmin-lipschitz` | `existsUnique_minimizer`, `argmin_lipschitz` | `Global.lean` |
| Theorem `thm:global-picard-convergence` | `global_convergence` | `Global.lean` |
| Corollary `cor:regularization` | `frozenBounds_of_regularization`, `regularization_factor_lt_one` | `Regularization.lean` |
| Proposition `prop:exact-criterion` | `hasDerivAt_frozen_gradient`, `hasFDerivAt_frozen_gradient`, `binary_criterion`, `criterion_error`, `correction_le`, `criterion_scale_invariant` | `Binary.lean` |
| Proposition `prop:reparam` | `isMinOn_reparam_iff`, `argmin_reparam`, `Q_reparam`, `T_reparam`, `hasFDerivAt_Q_reparam`, `charpoly_Q_reparam` | `Reparam.lean` |
| Proposition `prop:fixed-point-gradient` | `sensitivity_split`, `fixed_point_gradient`, `frozen_bound`, `norm_gradient_eq` | `Accuracy.lean` |
| Corollary `cor:frozen-error` | `direct_stationary`, `fixed_stationary`, `unbiased`, `offset_uncorrelated`, `variance_direct`, `variance_fixed`, `covariance_fixed_direct`, `variance_offset`, `tan_sq_eq`, `cos_sq_eq` | `FrozenError.lean` |
| Theorem `thm:computable-picard-convergence` (a) | `local_argmin` | `LocalArgmin.lean` |
| Theorem `thm:computable-picard-convergence` (b) | `hasEigenvalue_comp_comm`, and the Jacobian in `local_convergence` | `LocalRate.lean`, `Local.lean` |
| Theorem `thm:computable-picard-convergence` (c) | `local_contraction`, `iterate_rate`, `local_convergence`, `exists_pow_norm_lt_of_spectralRadius` | `LocalRate.lean`, `Local.lean`, `Spectral.lean` |

All files are in `OuterPicard/`. `Convexity.lean` holds a shared lemma, by which a lower
bound on the derivative of a gradient along a segment gives strong monotonicity.

## Where the Lean statements differ from the paper

The differences below are differences of formulation, and none is a gap in the paper's
results.

### All results

Where the paper computes a derivative of the SOSM model, the Lean statement takes a
function with that derivative as a hypothesis. For example, `S` is any map with
`HasFDerivAt S σ β⋆`, and the paper's `σ_nl = -P_c F_U⁻¹ F_β` is one such `σ`.

### Local theorem

- `local_argmin` assumes that `H_ββ` is invertible. The paper assumes positive
  definiteness, a stronger condition. The formal proof identifies the minimizer through
  the local uniqueness part of the implicit function theorem and does not use strong
  convexity.
- `local_convergence` takes the spectral condition as `‖DQ^N‖ < q^N` for some `N ≥ 1`.
  The paper's condition is that the spectral radius of `DQ` is less than `q`.
  `exists_pow_norm_lt_of_spectralRadius` derives the first form from the second by
  Gelfand's formula, with the spectral radius taken over the complexified matrix of `DQ`.
- The formal proof of part (c) uses differentiability of `Q` at `β⋆` only, not continuous
  differentiability nearby. It does not use the Banach lemma, since the fixed point is
  given.
- `local_argmin` assumes that `φ` is jointly continuous at each point of `{c⋆} × P` and
  that `φ(c, ·)` is continuous on `P` for `c` near `c⋆`. Both follow from the smoothness
  on `N₀ × P'` established in Step 1 of the paper's proof.

### Global theorem and certificate

- `global_convergence` does not use uniqueness of the nonlinear solution. It requires
  that `S` map `P` into `K` and be Lipschitz there.
- Differentiability of `φ(c, ·)` is required at points of `P` only.
- `certificate` assumes `0 ≤ q` explicitly.

### Accuracy of the fixed point

- `FrozenError.lean` works with the linearized model, in which the two estimators are
  `⟪u_dir, ξ⟫` and `⟪u_fix, ξ⟫`. It does not formalize the statement that the
  linearization is accurate to first order in `ξ`.
- The statistics are proved for any zero-mean noise with isotropic second moments
  (`IsotropicNoise`). The noise `ξ ∼ N(0, σ² I)` of the paper is one case, and
  Gaussianity is not used.
- The spread ratio and the correlation are stated as identities between second moments
  and the squared tangent and cosine, without square roots.

### Reparameterization

Invariance of the spectral radius is stated as equality of characteristic polynomials.
