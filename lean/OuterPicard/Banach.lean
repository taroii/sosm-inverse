import Mathlib

/-!
# Banach fixed-point theorem on a complete subset, and the a posteriori certificate

Paper: Lemma `lem:banach` and Proposition `prop:certificate`.
-/

namespace OuterPicard

open Set Metric

/-- Lemma `lem:banach`, on a complete subset `s` that `T` maps into itself. -/
theorem banach_on {X : Type*} [MetricSpace X] {s : Set X} {T : X → X} {q : ℝ}
    (hs : IsComplete s) (hne : s.Nonempty) (hmaps : MapsTo T s s)
    (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hT : ∀ x ∈ s, ∀ y ∈ s, dist (T x) (T y) ≤ q * dist x y) :
    ∃ x' ∈ s, T x' = x' ∧ (∀ y ∈ s, T y = y → y = x') ∧
      ∀ x₀ ∈ s, ∀ k : ℕ, dist (T^[k] x₀) x' ≤ q ^ k * dist x₀ x' := by
  obtain ⟨x₀, hx₀⟩ := hne
  have hcontr : ContractingWith ⟨q, hq0⟩ (hmaps.restrict T s s) := by
    refine ⟨by exact_mod_cast hq1, LipschitzWith.of_dist_le_mul ?_⟩
    intro x y
    exact hT x x.property y y.property
  obtain ⟨x', hx's, hfix, -, -⟩ :=
    hcontr.exists_fixedPoint' hs hmaps hx₀ (edist_ne_top _ _)
  have hfix' : T x' = x' := hfix
  refine ⟨x', hx's, hfix', ?_, ?_⟩
  · intro y hy hTy
    have h := hT y hy x' hx's
    rw [hTy, hfix'] at h
    have hd : 0 ≤ dist y x' := dist_nonneg
    have : dist y x' ≤ 0 := by nlinarith
    exact dist_le_zero.mp this
  · intro x hx k
    induction k generalizing x with
    | zero => simp
    | succ k ih =>
      have hTx : T x ∈ s := hmaps hx
      calc dist (T^[k + 1] x) x' = dist (T^[k] (T x)) x' := by
            rw [Function.iterate_succ_apply]
        _ ≤ q ^ k * dist (T x) x' := ih (T x) hTx
        _ = q ^ k * dist (T x) (T x') := by rw [hfix']
        _ ≤ q ^ k * (q * dist x x') :=
            mul_le_mul_of_nonneg_left (hT x hx x' hx's) (pow_nonneg hq0 k)
        _ = q ^ (k + 1) * dist x x' := by ring

/-- Proposition `prop:certificate`. The norm `‖·‖_*` of the paper is the norm of `E`. -/
theorem certificate {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {Q : E → E} {Q' : E → E →L[ℝ] E} {β₀ : E} {δ q : ℝ}
    (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hderiv : ∀ β ∈ closedBall β₀ δ, HasFDerivAt Q (Q' β) β)
    (hbound : ∀ β ∈ closedBall β₀ δ, ‖Q' β‖ ≤ q)
    (hres : ‖Q β₀ - β₀‖ ≤ (1 - q) * δ) :
    ∃ β' ∈ closedBall β₀ δ, Q β' = β' ∧
      (∀ β ∈ closedBall β₀ δ, Q β = β → β = β') ∧
      ‖β' - β₀‖ ≤ ‖Q β₀ - β₀‖ / (1 - q) ∧
      ∀ β₁ ∈ closedBall β₀ δ, ∀ k : ℕ, ‖Q^[k] β₁ - β'‖ ≤ q ^ k * ‖β₁ - β'‖ := by
  have hδ : 0 ≤ δ := by
    have h1 : 0 ≤ ‖Q β₀ - β₀‖ := norm_nonneg _
    have h2 : 0 < 1 - q := by linarith
    nlinarith
  have hlip : ∀ x ∈ closedBall β₀ δ, ∀ y ∈ closedBall β₀ δ,
      dist (Q x) (Q y) ≤ q * dist x y := by
    intro x hx y hy
    have h := (convex_closedBall β₀ δ).norm_image_sub_le_of_norm_hasFDerivWithin_le
      (fun z hz => (hderiv z hz).hasFDerivWithinAt) hbound hy hx
    simpa [dist_eq_norm] using h
  have hβ₀ : β₀ ∈ closedBall β₀ δ := mem_closedBall_self hδ
  have hmaps : MapsTo Q (closedBall β₀ δ) (closedBall β₀ δ) := by
    intro β hβ
    rw [mem_closedBall] at hβ ⊢
    have h1 := hlip β (mem_closedBall.mpr hβ) β₀ hβ₀
    have h2 : dist (Q β₀) β₀ ≤ (1 - q) * δ := by simpa [dist_eq_norm] using hres
    calc dist (Q β) β₀ ≤ dist (Q β) (Q β₀) + dist (Q β₀) β₀ := dist_triangle _ _ _
      _ ≤ q * dist β β₀ + (1 - q) * δ := add_le_add h1 h2
      _ ≤ q * δ + (1 - q) * δ := by
          gcongr
      _ = δ := by ring
  obtain ⟨β', hβ', hfix, huniq, hrate⟩ :=
    banach_on (isClosed_closedBall.isComplete) ⟨β₀, hβ₀⟩ hmaps hq0 hq1 hlip
  refine ⟨β', hβ', hfix, huniq, ?_, ?_⟩
  · have h1 := hlip β' hβ' β₀ hβ₀
    rw [hfix] at h1
    have h2 : dist β' β₀ ≤ dist β' (Q β₀) + dist (Q β₀) β₀ := dist_triangle _ _ _
    have h3 : (1 - q) * dist β' β₀ ≤ dist (Q β₀) β₀ := by linarith
    have hpos : 0 < 1 - q := by linarith
    rw [← dist_eq_norm, ← dist_eq_norm, le_div_iff₀ hpos]
    linarith
  · intro β₁ hβ₁ k
    simpa [dist_eq_norm] using hrate β₁ hβ₁ k

end OuterPicard
