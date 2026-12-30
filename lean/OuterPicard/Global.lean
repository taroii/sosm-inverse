import Mathlib
import OuterPicard.Banach

/-!
# Global convergence on the parameter box

Paper: Assumption `ass:global`, Lemma `lem:argmin-lipschitz`,
Theorem `thm:global-picard-convergence`.

`E` is the parameter space of inverse diffusivities and `C` is the space `𝒞_h` of
frozen concentration fields. `φ c β` is the frozen objective, `G c β` its gradient in
`β`, `P` the parameter box and `K` the set of admissible concentration fields.
-/

namespace OuterPicard

open Set

variable {E C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup C]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- Assumption `ass:global`, items (ii) and (iii): the frozen objective is differentiable
with gradient `G`, `m`-strongly convex on `P`, and its gradient is `L`-Lipschitz in the
frozen concentrations. -/
structure FrozenBounds (P : Set E) (K : Set C) (φ : C → E → ℝ) (G : C → E → E)
    (m L : ℝ) : Prop where
  convex : Convex ℝ P
  compact : IsCompact P
  nonempty : P.Nonempty
  m_pos : 0 < m
  L_nonneg : 0 ≤ L
  grad : ∀ c ∈ K, ∀ β ∈ P, HasGradientAt (φ c) (G c β) β
  strong : ∀ c ∈ K, ∀ β₁ ∈ P, ∀ β₂ ∈ P,
    m * ‖β₁ - β₂‖ ^ 2 ≤ ⟪G c β₁ - G c β₂, β₁ - β₂⟫
  cross : ∀ c₁ ∈ K, ∀ c₂ ∈ K, ∀ β ∈ P, ‖G c₁ β - G c₂ β‖ ≤ L * ‖c₁ - c₂‖

variable {P : Set E} {K : Set C} {φ : C → E → ℝ} {G : C → E → E} {m L : ℝ}

/-- The variational inequality satisfied by a minimizer over the convex set `P`,
interior or not. -/
theorem variational_inequality (h : FrozenBounds P K φ G m L) {c : C} (hc : c ∈ K)
    {β : E} (hβ : β ∈ P) (hmin : IsMinOn (φ c) P β) {β' : E} (hβ' : β' ∈ P) :
    0 ≤ ⟪G c β, β' - β⟫ := by
  have hseg : segment ℝ β β' ⊆ P := h.convex.segment_subset hβ hβ'
  have hcone := sub_mem_posTangentConeAt_of_segment_subset hseg
  have hd := (h.grad c hc β hβ).hasFDerivAt.hasFDerivWithinAt (s := P)
  have := hmin.isLocalMinOn.hasFDerivWithinAt_nonneg hd hcone
  simpa using this

/-- Lemma `lem:argmin-lipschitz`, the estimate. -/
theorem argmin_lipschitz (h : FrozenBounds P K φ G m L) {c₁ c₂ : C} (hc₁ : c₁ ∈ K)
    (hc₂ : c₂ ∈ K) {β₁ β₂ : E} (hβ₁ : β₁ ∈ P) (hβ₂ : β₂ ∈ P)
    (hmin₁ : IsMinOn (φ c₁) P β₁) (hmin₂ : IsMinOn (φ c₂) P β₂) :
    ‖β₁ - β₂‖ ≤ L / m * ‖c₁ - c₂‖ := by
  have v₁ := variational_inequality h hc₁ hβ₁ hmin₁ hβ₂
  have v₂ := variational_inequality h hc₂ hβ₂ hmin₂ hβ₁
  have hs := h.strong c₁ hc₁ β₁ hβ₁ β₂ hβ₂
  have hcr := h.cross c₁ hc₁ c₂ hc₂ β₂ hβ₂
  have hcs : ⟪G c₂ β₂ - G c₁ β₂, β₁ - β₂⟫ ≤ ‖G c₂ β₂ - G c₁ β₂‖ * ‖β₁ - β₂‖ :=
    real_inner_le_norm _ _
  rw [norm_sub_rev] at hcs
  have e₁ : ⟪G c₁ β₁, β₂ - β₁⟫ = -⟪G c₁ β₁, β₁ - β₂⟫ := by
    rw [← inner_neg_right, neg_sub]
  rw [inner_sub_left] at hs hcs
  rw [e₁] at v₁
  have hx : 0 ≤ ‖β₁ - β₂‖ := norm_nonneg _
  have hy : 0 ≤ ‖c₁ - c₂‖ := norm_nonneg _
  have key : m * ‖β₁ - β₂‖ ^ 2 ≤ L * ‖c₁ - c₂‖ * ‖β₁ - β₂‖ := by
    have : ‖G c₁ β₂ - G c₂ β₂‖ * ‖β₁ - β₂‖ ≤ L * ‖c₁ - c₂‖ * ‖β₁ - β₂‖ :=
      mul_le_mul_of_nonneg_right hcr hx
    linarith
  rcases hx.eq_or_lt with hx0 | hxpos
  · rw [← hx0]
    exact mul_nonneg (div_nonneg h.L_nonneg h.m_pos.le) hy
  · have : m * ‖β₁ - β₂‖ ≤ L * ‖c₁ - c₂‖ := by
      have h2 : m * ‖β₁ - β₂‖ * ‖β₁ - β₂‖ ≤ L * ‖c₁ - c₂‖ * ‖β₁ - β₂‖ := by
        nlinarith [key]
      exact le_of_mul_le_mul_right h2 hxpos
    rw [div_mul_eq_mul_div, le_div_iff₀ h.m_pos]
    linarith

/-- Lemma `lem:argmin-lipschitz`, existence and uniqueness of the frozen minimizer. -/
theorem existsUnique_minimizer (h : FrozenBounds P K φ G m L) {c : C} (hc : c ∈ K) :
    ∃! β, β ∈ P ∧ IsMinOn (φ c) P β := by
  have hcont : ContinuousOn (φ c) P := fun β hβ =>
    (h.grad c hc β hβ).continuousAt.continuousWithinAt
  obtain ⟨β, hβ, hmin⟩ := h.compact.exists_isMinOn h.nonempty hcont
  refine ⟨β, ⟨hβ, hmin⟩, ?_⟩
  rintro β' ⟨hβ', hmin'⟩
  have := argmin_lipschitz h hc hc hβ' hβ hmin' hmin
  simpa [sub_eq_zero] using this

/-- Theorem `thm:global-picard-convergence`. `I` is the frozen inverse update and `S` the
nonlinear forward concentration map. The iterates are `β⁽ᵏ⁺¹⁾ = (I ∘ S)^[k] β⁽¹⁾` with
`β⁽¹⁾ = I c⁽⁰⁾`, and `c⁽ᵏ⁾ = S β⁽ᵏ⁾`. -/
theorem global_convergence (h : FrozenBounds P K φ G m L) {I : C → E} {S : E → C} {M : ℝ}
    (hI : ∀ c ∈ K, I c ∈ P ∧ IsMinOn (φ c) P (I c))
    (hS : ∀ β ∈ P, S β ∈ K) (hM : 0 ≤ M)
    (hSlip : ∀ β₁ ∈ P, ∀ β₂ ∈ P, ‖S β₁ - S β₂‖ ≤ M * ‖β₁ - β₂‖)
    (hq : M * L / m < 1) :
    ∃ β' ∈ P, I (S β') = β' ∧
      (∀ c β, β ∈ P → β = I c → c = S β → β = β' ∧ c = S β') ∧
      ∀ c₀ ∈ K, ∀ k : ℕ,
        ‖(I ∘ S)^[k] (I c₀) - β'‖ ≤ (M * L / m) ^ k * ‖I c₀ - β'‖ ∧
        ‖S ((I ∘ S)^[k] (I c₀)) - S β'‖ ≤ M * (M * L / m) ^ k * ‖I c₀ - β'‖ := by
  set q := M * L / m with hqdef
  have hq0 : 0 ≤ q := div_nonneg (mul_nonneg hM h.L_nonneg) h.m_pos.le
  have hmaps : MapsTo (I ∘ S) P P := fun β hβ => (hI _ (hS β hβ)).1
  have hlip : ∀ x ∈ P, ∀ y ∈ P, dist ((I ∘ S) x) ((I ∘ S) y) ≤ q * dist x y := by
    intro x hx y hy
    have h1 := argmin_lipschitz h (hS x hx) (hS y hy) (hI _ (hS x hx)).1 (hI _ (hS y hy)).1
      (hI _ (hS x hx)).2 (hI _ (hS y hy)).2
    have h2 := hSlip x hx y hy
    have h3 : L / m * ‖S x - S y‖ ≤ L / m * (M * ‖x - y‖) :=
      mul_le_mul_of_nonneg_left h2 (div_nonneg h.L_nonneg h.m_pos.le)
    rw [dist_eq_norm, dist_eq_norm]
    calc ‖(I ∘ S) x - (I ∘ S) y‖ ≤ L / m * ‖S x - S y‖ := h1
      _ ≤ L / m * (M * ‖x - y‖) := h3
      _ = q * ‖x - y‖ := by rw [hqdef]; ring
  obtain ⟨β', hβ', hfix, huniq, hrate⟩ :=
    banach_on h.compact.isComplete h.nonempty hmaps hq0 hq hlip
  refine ⟨β', hβ', hfix, ?_, ?_⟩
  · intro c β hβ hβI hcS
    have : β = β' := huniq β hβ (by simp [Function.comp, ← hcS, ← hβI])
    exact ⟨this, by rw [hcS, this]⟩
  · intro c₀ hc₀ k
    have hβ₁ : I c₀ ∈ P := (hI c₀ hc₀).1
    have hk := hrate (I c₀) hβ₁ k
    rw [dist_eq_norm, dist_eq_norm] at hk
    refine ⟨hk, ?_⟩
    have hmem : (I ∘ S)^[k] (I c₀) ∈ P := hmaps.iterate k hβ₁
    calc ‖S ((I ∘ S)^[k] (I c₀)) - S β'‖ ≤ M * ‖(I ∘ S)^[k] (I c₀) - β'‖ :=
          hSlip _ hmem _ hβ'
      _ ≤ M * (q ^ k * ‖I c₀ - β'‖) := mul_le_mul_of_nonneg_left hk hM
      _ = M * q ^ k * ‖I c₀ - β'‖ := by ring

end OuterPicard
