import Mathlib
import OuterPicard.LocalArgmin
import OuterPicard.LocalRate

/-!
# Local convergence of the outer Picard iteration

Paper: Theorem `thm:computable-picard-convergence`.

`S` is the nonlinear forward concentration map with derivative `σ_nl` at `β⋆`, and
`Q = Iloc ∘ S` is the parameter-to-parameter map of the iteration. The spectral
condition `ρ(DQ) < q` enters as `‖DQ^N‖ < q^N` for some `N ≥ 1`.
-/

namespace OuterPicard

open Set Filter Topology Metric

variable {E C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup C] [NormedSpace ℝ C] [CompleteSpace C]

/-- The frozen problem at `c` is well-posed with minimizer `I c`: the minimizer over `P`
is unique, interior, and equal to `I c`. -/
def WellPosedAt (φ : C → E → ℝ) (P : Set E) (I : C → E) (c : C) : Prop :=
  I c ∈ interior P ∧ IsMinOn (φ c) P (I c) ∧ ∀ β ∈ P, IsMinOn (φ c) P β → β = I c

/-- Theorem `thm:computable-picard-convergence`. -/
theorem local_convergence {φ : C → E → ℝ} {G : C × E → E} {P : Set E} {cs : C} {βs : E}
    {S : E → C} {σ : E →L[ℝ] C} {q : ℝ}
    (hP : IsCompact P) (hint : βs ∈ interior P)
    (hmin : ∀ β ∈ P, β ≠ βs → φ cs βs < φ cs β)
    (hcont : ∀ β ∈ P, ContinuousAt (fun p : C × E => φ p.1 p.2) (cs, β))
    (hcontP : ∀ᶠ c in 𝓝 cs, ContinuousOn (φ c) P)
    (hgrad : ∀ᶠ p in 𝓝 (cs, βs), HasGradientAt (φ p.1) (G p) p.2)
    (hG : ContDiffAt ℝ 1 G (cs, βs))
    (hH : (fderiv ℝ G (cs, βs) ∘L .inr ℝ C E).IsInvertible)
    (hS : HasFDerivAt S σ βs) (hSs : S βs = cs)
    (hq0 : 0 < q) (hq1 : q < 1)
    (hρ : ∃ N : ℕ, 0 < N ∧
      ‖((-(fderiv ℝ G (cs, βs) ∘L .inr ℝ C E).inverse ∘L
          (fderiv ℝ G (cs, βs) ∘L .inl ℝ C E)) ∘L σ) ^ N‖ < q ^ N) :
    ∃ Iloc : C → E,
      -- (a) the argmin map
      Iloc cs = βs ∧ ContDiffAt ℝ 1 Iloc cs ∧
      HasStrictFDerivAt Iloc
        (-(fderiv ℝ G (cs, βs) ∘L .inr ℝ C E).inverse ∘L
          (fderiv ℝ G (cs, βs) ∘L .inl ℝ C E)) cs ∧
      (∀ᶠ c in 𝓝 cs, WellPosedAt φ P Iloc c) ∧
      -- (b) the Jacobian of `Q = Iloc ∘ S`
      HasFDerivAt (Iloc ∘ S)
        ((-(fderiv ℝ G (cs, βs) ∘L .inr ℝ C E).inverse ∘L
          (fderiv ℝ G (cs, βs) ∘L .inl ℝ C E)) ∘L σ) βs ∧
      -- (c) convergence in an adapted norm `p`
      ∃ p : E → ℝ, ∃ c₁ c₂ : ℝ, 0 < c₁ ∧
        (∀ x y, p (x + y) ≤ p x + p y) ∧ (∀ (a : ℝ) x, p (a • x) = |a| * p x) ∧
        (∀ x, c₁ * ‖x‖ ≤ p x) ∧ (∀ x, p x ≤ c₂ * ‖x‖) ∧
        ∃ U ∈ 𝓝 cs, ∃ M : ℝ, ∀ c₀ ∈ U, WellPosedAt φ P Iloc c₀ ∧ ∀ k : ℕ,
          p ((Iloc ∘ S)^[k] (Iloc c₀) - βs) ≤ q ^ k * p (Iloc c₀ - βs) ∧
          ‖S ((Iloc ∘ S)^[k] (Iloc c₀)) - cs‖ ≤ M * p ((Iloc ∘ S)^[k] (Iloc c₀) - βs) ∧
          WellPosedAt φ P Iloc (S ((Iloc ∘ S)^[k] (Iloc c₀))) := by
  obtain ⟨Iloc, hIs, hC1, hD, hgood⟩ :=
    local_argmin hP hint hmin hcont hcontP hgrad hG hH
  refine ⟨Iloc, hIs, hC1, hD, hgood, ?_⟩
  have hD' : HasFDerivAt Iloc
      (-(fderiv ℝ G (cs, βs) ∘L .inr ℝ C E).inverse ∘L
        (fderiv ℝ G (cs, βs) ∘L .inl ℝ C E)) (S βs) := by
    rw [hSs]; exact hD.hasFDerivAt
  have hQ := hD'.comp βs hS
  have hfix : (Iloc ∘ S) βs = βs := by simp [Function.comp, hSs, hIs]
  refine ⟨hQ, ?_⟩
  obtain ⟨p, c₁, c₂, ρ, hc₁, hc₂, hρpos, hadd, hsmul, hlow, hup, hcontr⟩ :=
    local_contraction hQ hfix hq0 hρ
  refine ⟨p, c₁, c₂, hc₁, hadd, hsmul, hlow, hup, ?_⟩
  have hp : ∀ x, 0 ≤ p x := fun x =>
    le_trans (mul_nonneg hc₁.le (norm_nonneg x)) (hlow x)
  -- behaviour of `S` near `β⋆`
  have hgood' : ∀ᶠ c in 𝓝 (S βs), WellPosedAt φ P Iloc c := by rw [hSs]; exact hgood
  have hSgood : ∀ᶠ β in 𝓝 βs, WellPosedAt φ P Iloc (S β) := hS.continuousAt.eventually hgood'
  obtain ⟨M₀, hM₀⟩ := hS.isBigO_sub.bound
  obtain ⟨ρ₁, hρ₁, hnear⟩ := Metric.eventually_nhds_iff.mp (hSgood.and hM₀)
  set R := min ρ (c₁ * ρ₁) with hR
  have hRpos : 0 < R := lt_min hρpos (mul_pos hc₁ hρ₁)
  have hdist : ∀ β, p (β - βs) < R → dist β βs < ρ₁ := by
    intro β hβ
    rw [dist_eq_norm]
    by_contra hcon
    have h1 : c₁ * ρ₁ ≤ c₁ * ‖β - βs‖ := mul_le_mul_of_nonneg_left (not_lt.mp hcon) hc₁.le
    have h2 := hlow (β - βs)
    have h3 : R ≤ c₁ * ρ₁ := min_le_right _ _
    linarith
  have hcontrR : ∀ β, p (β - βs) < R → p ((Iloc ∘ S) β - βs) ≤ q * p (β - βs) :=
    fun β hβ => hcontr β (lt_of_lt_of_le hβ (min_le_left _ _))
  -- the neighborhood of starting concentrations
  have htend : Tendsto Iloc (𝓝 cs) (𝓝 βs) := by
    have := hC1.continuousAt.tendsto
    rwa [hIs] at this
  have hr' : 0 < R / (c₂ + 1) := div_pos hRpos (by linarith)
  have hstart : ∀ᶠ c in 𝓝 cs, p (Iloc c - βs) < R := by
    filter_upwards [htend.eventually (ball_mem_nhds βs hr')] with c hc
    rw [dist_eq_norm] at hc
    have h1 := hup (Iloc c - βs)
    have h2 : c₂ * ‖Iloc c - βs‖ ≤ c₂ * (R / (c₂ + 1)) := mul_le_mul_of_nonneg_left hc.le hc₂
    have h3 : c₂ * (R / (c₂ + 1)) < R := by
      rw [← mul_div_assoc, div_lt_iff₀ (by linarith)]
      nlinarith
    linarith
  refine ⟨{c | WellPosedAt φ P Iloc c ∧ p (Iloc c - βs) < R}, hgood.and hstart,
    |M₀| / c₁, ?_⟩
  rintro c₀ ⟨hc₀good, hc₀⟩
  refine ⟨hc₀good, fun k => ?_⟩
  obtain ⟨hrate, hin⟩ := iterate_rate hq0.le hq1.le hp hcontrR hc₀ k
  obtain ⟨hgoodk, hbound⟩ := hnear (hdist _ hin)
  refine ⟨hrate, ?_, hgoodk⟩
  rw [hSs] at hbound
  have h1 : M₀ * ‖(Iloc ∘ S)^[k] (Iloc c₀) - βs‖ ≤ |M₀| * ‖(Iloc ∘ S)^[k] (Iloc c₀) - βs‖ :=
    mul_le_mul_of_nonneg_right (le_abs_self M₀) (norm_nonneg _)
  have h2 : ‖(Iloc ∘ S)^[k] (Iloc c₀) - βs‖ ≤ p ((Iloc ∘ S)^[k] (Iloc c₀) - βs) / c₁ := by
    rw [le_div_iff₀ hc₁]
    linarith [hlow ((Iloc ∘ S)^[k] (Iloc c₀) - βs)]
  calc ‖S ((Iloc ∘ S)^[k] (Iloc c₀)) - cs‖
      ≤ |M₀| * ‖(Iloc ∘ S)^[k] (Iloc c₀) - βs‖ := le_trans hbound h1
    _ ≤ |M₀| * (p ((Iloc ∘ S)^[k] (Iloc c₀) - βs) / c₁) :=
        mul_le_mul_of_nonneg_left h2 (abs_nonneg _)
    _ = |M₀| / c₁ * p ((Iloc ∘ S)^[k] (Iloc c₀) - βs) := by ring

end OuterPicard
