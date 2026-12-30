import Mathlib

/-!
# Strong monotonicity of a gradient from a bound on its derivative

Used in Corollary `cor:regularization` and Proposition `prop:fixed-point-gradient`,
where the paper integrates a Hessian bound along a segment.
-/

namespace OuterPicard

open Set

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- If the derivative `G'` of `G` satisfies `⟪G' β v, v⟫ ≥ c ‖v‖²` on the segment from `β₂`
to `β₁`, then `⟪G β₁ - G β₂, β₁ - β₂⟫ ≥ c ‖β₁ - β₂‖²`. -/
theorem inner_sub_ge_of_deriv_bound {G : E → E} {G' : E → E →L[ℝ] E} {c : ℝ} {β₁ β₂ : E}
    (hG : ∀ β ∈ segment ℝ β₂ β₁, HasFDerivAt G (G' β) β)
    (hbound : ∀ β ∈ segment ℝ β₂ β₁, ∀ v : E, c * ‖v‖ ^ 2 ≤ ⟪G' β v, v⟫) :
    c * ‖β₁ - β₂‖ ^ 2 ≤ ⟪G β₁ - G β₂, β₁ - β₂⟫ := by
  set v := β₁ - β₂ with hv
  let γ : ℝ → E := fun t => β₂ + t • v
  have hγmem : ∀ t ∈ Icc (0 : ℝ) 1, γ t ∈ segment ℝ β₂ β₁ := by
    intro t ht
    refine ⟨1 - t, t, by linarith [ht.2], ht.1, by ring, ?_⟩
    simp only [γ, hv, smul_sub, sub_smul, one_smul]
    abel
  have hγ : ∀ t : ℝ, HasDerivAt γ v t := by
    intro t
    have := ((hasDerivAt_id t).smul_const v).const_add β₂
    simpa [γ] using this
  let h : ℝ → ℝ := fun t => ⟪G (γ t), v⟫
  have hh : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt h ⟪G' (γ t) v, v⟫ t := by
    intro t ht
    have h1 : HasDerivAt (fun s => G (γ s)) (G' (γ t) v) t :=
      (hG (γ t) (hγmem t ht)).comp_hasDerivAt t (hγ t)
    have h2 := h1.inner ℝ (hasDerivAt_const t v)
    simpa [h] using h2
  have hcont : ContinuousOn h (Icc 0 1) := fun t ht =>
    (hh t ht).continuousAt.continuousWithinAt
  obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope h (fun t => ⟪G' (γ t) v, v⟫)
    zero_lt_one hcont (fun t ht => hh t (Ioo_subset_Icc_self ht))
  have hb := hbound (γ ξ) (hγmem ξ (Ioo_subset_Icc_self hξ)) v
  have e1 : h 1 = ⟪G β₁, v⟫ := by simp [h, γ, hv]
  have e0 : h 0 = ⟪G β₂, v⟫ := by simp [h, γ]
  rw [inner_sub_left, ← e1, ← e0]
  simp only [sub_zero, div_one] at hslope
  linarith

end OuterPicard
