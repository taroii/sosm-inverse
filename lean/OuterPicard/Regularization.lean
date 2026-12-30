import Mathlib
import OuterPicard.Convexity
import OuterPicard.Global

/-!
# Quadratic regularization guarantees global convergence

Paper: Corollary `cor:regularization`.
-/

namespace OuterPicard

open Set

variable {E C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup C]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- The gradient of the regularization term `R β = α/2 ‖β - β_prior‖²`. -/
theorem hasGradientAt_regularization (α : ℝ) (βp β : E) :
    HasGradientAt (fun β : E => α / 2 * ‖β - βp‖ ^ 2) (α • (β - βp)) β := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have h1 : HasFDerivAt (fun β : E => β - βp) (ContinuousLinearMap.id ℝ E) β :=
    (hasFDerivAt_id β).sub_const βp
  have h2 := (hasStrictFDerivAt_norm_sq (β - βp)).hasFDerivAt.comp β h1
  have h3 := h2.const_mul (α / 2)
  have key : (InnerProductSpace.toDual ℝ E) (α • (β - βp))
      = (α / 2) • ((2 • (innerSL ℝ) (β - βp)).comp (ContinuousLinearMap.id ℝ E)) := by
    ext v
    simp
    ring
  rw [key]
  exact h3

/-- Corollary `cor:regularization`, first part: with `φ = φ₀ + R` and the Hessian of the
misfit `φ₀` bounded below by `-B`, Assumption `ass:global` holds with `m = α - B`. -/
theorem frozenBounds_of_regularization {P : Set E} {K : Set C} {φ₀ : C → E → ℝ}
    {G₀ : C → E → E} {H₀ : C → E → E →L[ℝ] E} {α B L : ℝ} (βp : E)
    (hconv : Convex ℝ P) (hcpt : IsCompact P) (hne : P.Nonempty) (hL : 0 ≤ L)
    (hgrad : ∀ c ∈ K, ∀ β ∈ P, HasGradientAt (φ₀ c) (G₀ c β) β)
    (hhess : ∀ c ∈ K, ∀ β ∈ P, HasFDerivAt (G₀ c) (H₀ c β) β)
    (hlower : ∀ c ∈ K, ∀ β ∈ P, ∀ v : E, -B * ‖v‖ ^ 2 ≤ ⟪H₀ c β v, v⟫)
    (hcross : ∀ c₁ ∈ K, ∀ c₂ ∈ K, ∀ β ∈ P, ‖G₀ c₁ β - G₀ c₂ β‖ ≤ L * ‖c₁ - c₂‖)
    (hα : B < α) :
    FrozenBounds P K (fun c β => φ₀ c β + α / 2 * ‖β - βp‖ ^ 2)
      (fun c β => G₀ c β + α • (β - βp)) (α - B) L where
  convex := hconv
  compact := hcpt
  nonempty := hne
  m_pos := by linarith
  L_nonneg := hL
  grad := by
    intro c hc β hβ
    rw [hasGradientAt_iff_hasFDerivAt, map_add]
    exact (hgrad c hc β hβ).hasFDerivAt.add (hasGradientAt_regularization α βp β).hasFDerivAt
  strong := by
    intro c hc β₁ hβ₁ β₂ hβ₂
    have hseg : segment ℝ β₂ β₁ ⊆ P := hconv.segment_subset hβ₂ hβ₁
    have h0 := inner_sub_ge_of_deriv_bound (G := G₀ c) (G' := H₀ c) (c := -B)
      (fun β hβ => hhess c hc β (hseg hβ)) (fun β hβ v => hlower c hc β (hseg hβ) v)
    have e : G₀ c β₁ + α • (β₁ - βp) - (G₀ c β₂ + α • (β₂ - βp))
        = (G₀ c β₁ - G₀ c β₂) + α • (β₁ - β₂) := by
      simp only [smul_sub]; abel
    rw [e, inner_add_left, inner_smul_left, real_inner_self_eq_norm_sq]
    simp only [conj_trivial]
    linarith
  cross := by
    intro c₁ hc₁ c₂ hc₂ β hβ
    have e : G₀ c₁ β + α • (β - βp) - (G₀ c₂ β + α • (β - βp)) = G₀ c₁ β - G₀ c₂ β := by
      abel
    rw [e]
    exact hcross c₁ hc₁ c₂ hc₂ β hβ

/-- Corollary `cor:regularization`, second part: if `α > B + M L` then
`q_α = M L / (α - B) < 1`, and Theorem `thm:global-picard-convergence` applies. -/
theorem regularization_factor_lt_one {α B M L : ℝ} (hα : B + M * L < α) (hM : 0 ≤ M)
    (hL : 0 ≤ L) : M * L / (α - B) < 1 := by
  have hpos : 0 < α - B := by nlinarith [mul_nonneg hM hL]
  rw [div_lt_one hpos]
  linarith

end OuterPicard
