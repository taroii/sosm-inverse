import Mathlib

/-!
# The frozen minimizer near a nondegenerate fixed point

Paper: Theorem `thm:computable-picard-convergence`, part (a).

`G (c, β)` is the gradient in `β` of the frozen objective `φ c β`. The Hessian
`H_ββ` is `fderiv G (c⋆, β⋆) ∘ inr` and `G_c` is `fderiv G (c⋆, β⋆) ∘ inl`.
-/

namespace OuterPicard

open Set Filter Topology Metric

variable {E C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup C] [NormedSpace ℝ C] [CompleteSpace C]

/-- Theorem `thm:computable-picard-convergence` (a). Near `c⋆`, the frozen problem has a
unique global minimizer over `P`. It is interior to `P`, it is a continuously
differentiable function `Iloc` of the frozen concentrations, and
`D Iloc (c⋆) = -H_ββ⁻¹ G_c`. -/
theorem local_argmin {φ : C → E → ℝ} {G : C × E → E} {P : Set E} {cs : C} {βs : E}
    (hP : IsCompact P) (hint : βs ∈ interior P)
    (hmin : ∀ β ∈ P, β ≠ βs → φ cs βs < φ cs β)
    (hcont : ∀ β ∈ P, ContinuousAt (fun p : C × E => φ p.1 p.2) (cs, β))
    (hcontP : ∀ᶠ c in 𝓝 cs, ContinuousOn (φ c) P)
    (hgrad : ∀ᶠ p in 𝓝 (cs, βs), HasGradientAt (φ p.1) (G p) p.2)
    (hG : ContDiffAt ℝ 1 G (cs, βs))
    (hH : (fderiv ℝ G (cs, βs) ∘L .inr ℝ C E).IsInvertible) :
    ∃ Iloc : C → E, Iloc cs = βs ∧ ContDiffAt ℝ 1 Iloc cs ∧
      HasStrictFDerivAt Iloc
        (-(fderiv ℝ G (cs, βs) ∘L .inr ℝ C E).inverse ∘L
          (fderiv ℝ G (cs, βs) ∘L .inl ℝ C E)) cs ∧
      ∀ᶠ c in 𝓝 cs, Iloc c ∈ interior P ∧ IsMinOn (φ c) P (Iloc c) ∧
        ∀ β ∈ P, IsMinOn (φ c) P β → β = Iloc c := by
  have hβsP : βs ∈ P := interior_subset hint
  have hPnhds : P ∈ 𝓝 βs := mem_interior_iff_mem_nhds.mp hint
  -- a stationary point: a local minimizer has zero gradient
  have hzero_of_min : ∀ {c : C} {β : E}, P ∈ 𝓝 β → IsMinOn (φ c) P β →
      HasGradientAt (φ c) (G (c, β)) β → G (c, β) = 0 := by
    intro c β hPβ hm hg
    have h0 := (hm.isLocalMin hPβ).hasFDerivAt_eq_zero hg.hasFDerivAt
    exact (InnerProductSpace.toDual ℝ E).map_eq_zero_iff.mp h0
  have hminOn : IsMinOn (φ cs) P βs := by
    refine isMinOn_iff.mpr fun β hβ => ?_
    by_cases h : β = βs
    · rw [h]
    · exact (hmin β hβ h).le
  have hG0 : G (cs, βs) = 0 := hzero_of_min hPnhds hminOn hgrad.self_of_nhds
  -- the implicit function
  set ψ := hG.implicitFunction one_ne_zero hH with hψ
  have hψs : ψ cs = βs := hG.implicitFunction_apply_self one_ne_zero hH
  have hψC1 : ContDiffAt ℝ 1 ψ cs := hG.contDiffAt_implicitFunction one_ne_zero hH
  have hψD := hG.hasStrictFDerivAt_implicitFunction one_ne_zero hH
  have hiff := hG.eventually_apply_eq_iff_implicitFunction one_ne_zero hH
  rw [hG0] at hiff
  refine ⟨ψ, hψs, hψC1, hψD, ?_⟩
  -- a product neighborhood on which stationary points are values of `ψ`
  obtain ⟨u, hu, v, hv, huv⟩ := mem_nhds_prod_iff.mp (hiff.and hgrad)
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.mp (inter_mem hv (interior_mem_nhds.mpr hPnhds))
  -- minimizers stay in the ball
  have hfar : ∀ᶠ c in 𝓝 cs, ∀ β ∈ P \ ball βs r, φ c βs < φ c β := by
    have hK : IsCompact (P \ ball βs r) := hP.diff isOpen_ball
    rcases (P \ ball βs r).eq_empty_or_nonempty with hemp | hne
    · rw [hemp]; simp
    · have hcs : ContinuousOn (φ cs) (P \ ball βs r) := by
        intro β hβ
        have h1 : ContinuousAt (fun β : E => ((cs, β) : C × E)) β :=
          (Continuous.prodMk_right cs).continuousAt
        exact (ContinuousAt.comp (g := fun p : C × E => φ p.1 p.2)
          (f := fun β : E => ((cs, β) : C × E)) (x := β) (hcont β hβ.1) h1).continuousWithinAt
      obtain ⟨β1, hβ1, hβ1min⟩ := hK.exists_isMinOn hne hcs
      have hne1 : β1 ≠ βs := by
        rintro rfl
        exact hβ1.2 (mem_ball_self hr)
      have hδ : φ cs βs < φ cs β1 := hmin β1 hβ1.1 hne1
      set mid := (φ cs βs + φ cs β1) / 2 with hmid
      have h1 : ∀ y ∈ P \ ball βs r, ∀ᶠ z : C × E in 𝓝 (cs, y), mid < φ z.1 z.2 := by
        intro y hy
        have hy1 : φ cs β1 ≤ φ cs y := isMinOn_iff.mp hβ1min y hy
        have hlt : mid < φ cs y := by rw [hmid]; linarith
        exact (hcont y hy.1).eventually (lt_mem_nhds hlt)
      have h2 := hK.eventually_forall_of_forall_eventually (x₀ := cs)
        (P := fun c y => mid < φ c y) h1
      have h3 : ∀ᶠ c in 𝓝 cs, φ c βs < mid := by
        have hc : ContinuousAt (fun c : C => φ c βs) cs := by
          have h1 : ContinuousAt (fun c : C => ((c, βs) : C × E)) cs :=
            (Continuous.prodMk_left βs).continuousAt
          exact ContinuousAt.comp (g := fun p : C × E => φ p.1 p.2)
            (f := fun c : C => ((c, βs) : C × E)) (x := cs) (hcont βs hβsP) h1
        have hlt : φ cs βs < mid := by rw [hmid]; linarith
        exact hc.eventually (gt_mem_nhds hlt)
      filter_upwards [h2, h3] with c hc2 hc3 β hβ
      exact lt_trans hc3 (hc2 β hβ)
  have hψball : ∀ᶠ c in 𝓝 cs, ψ c ∈ ball βs r := by
    have : Tendsto ψ (𝓝 cs) (𝓝 βs) := by
      have := hψC1.continuousAt.tendsto
      rwa [hψs] at this
    exact this.eventually (ball_mem_nhds βs hr)
  filter_upwards [hu, hfar, hcontP, hψball] with c hcu hcfar hccont hcball
  -- every minimizer over `P` equals `ψ c`
  have hkey : ∀ β ∈ P, IsMinOn (φ c) P β → β = ψ c := by
    intro β hβ hβmin
    have hβball : β ∈ ball βs r := by
      by_contra hnot
      have h1 := hcfar β ⟨hβ, hnot⟩
      have h2 : φ c β ≤ φ c βs := isMinOn_iff.mp hβmin βs hβsP
      linarith
    have hβv := hball hβball
    have hW := huv (mk_mem_prod hcu hβv.1)
    have hPβ : P ∈ 𝓝 β := mem_interior_iff_mem_nhds.mp hβv.2
    have hGz : G (c, β) = 0 := hzero_of_min hPβ hβmin hW.2
    exact (hW.1.mp hGz).symm
  obtain ⟨β0, hβ0, hβ0min⟩ := hP.exists_isMinOn ⟨βs, hβsP⟩ hccont
  have h0 : β0 = ψ c := hkey β0 hβ0 hβ0min
  refine ⟨(hball hcball).2, ?_, hkey⟩
  rw [← h0]
  exact hβ0min

end OuterPicard
