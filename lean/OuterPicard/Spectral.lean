import Mathlib

/-!
# The spectral radius condition

Theorem `thm:computable-picard-convergence` (c) assumes `ρ(DQ(β⋆)) < q`, where `ρ` is
the largest modulus of a complex eigenvalue. `OuterPicard.local_convergence` takes the
condition in the form `‖DQ^N‖ < q^N` for some `N ≥ 1`. This file derives that form from
the spectral radius of the complexified matrix of `DQ`, by Gelfand's formula.
-/

namespace OuterPicard

open Filter Topology

attribute [local instance] Matrix.linftyOpNormedAddCommGroup Matrix.linftyOpNormedSpace
  Matrix.linftyOpNormedRing Matrix.linftyOpNormedAlgebra

/-- Gelfand's formula: if the spectral radius of `a` is less than `r`, then
`‖a^n‖ < r^n` for all large `n`. -/
theorem eventually_norm_pow_lt {B : Type*} [NormedRing B] [NormedAlgebra ℂ B]
    [CompleteSpace B] (a : B) {r : ℝ} (hr : spectralRadius ℂ a < ENNReal.ofReal r) :
    ∀ᶠ n : ℕ in atTop, ‖a ^ n‖ < r ^ n := by
  have hrpos : 0 < r := ENNReal.ofReal_pos.mp (lt_of_le_of_lt zero_le hr)
  have h1 := (spectrum.pow_norm_pow_one_div_tendsto_nhds_spectralRadius a).eventually
    (gt_mem_nhds hr)
  filter_upwards [h1, eventually_ge_atTop 1] with n hn hn1
  have hx : ‖a ^ n‖ ^ (1 / (n : ℝ)) < r := (ENNReal.ofReal_lt_ofReal_iff hrpos).mp hn
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn1
  have h0 : 0 ≤ ‖a ^ n‖ ^ (1 / (n : ℝ)) := Real.rpow_nonneg (norm_nonneg _) _
  have := pow_lt_pow_left₀ hx h0 (by omega : n ≠ 0)
  rwa [← Real.rpow_natCast, ← Real.rpow_mul (norm_nonneg _), one_div_mul_cancel hnpos.ne',
    Real.rpow_one] at this

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Complexifying a real matrix does not change its norm. -/
theorem norm_map_complex (M : Matrix ι ι ℝ) : ‖M.map (algebraMap ℝ ℂ)‖ = ‖M‖ := by
  simp [Matrix.linfty_opNorm_def]

theorem map_complex_pow (M : Matrix ι ι ℝ) (n : ℕ) :
    (M ^ n).map (algebraMap ℝ ℂ) = (M.map (algebraMap ℝ ℂ)) ^ n := by
  have := map_pow (algebraMap ℝ ℂ).mapMatrix M n
  simpa [RingHom.mapMatrix_apply] using this

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]

/-- If every complex eigenvalue of `A` has modulus less than `q`, in the sense that the
spectral radius of the complexified matrix of `A` is less than `q`, then `‖A^N‖ < q^N`
for some `N ≥ 1`. This is the hypothesis of `OuterPicard.local_convergence`. -/
theorem exists_pow_norm_lt_of_spectralRadius (b : Module.Basis ι ℝ E) (A : E →L[ℝ] E)
    {q : ℝ}
    (hρ : spectralRadius ℂ ((LinearMap.toMatrixAlgEquiv b (A : E →ₗ[ℝ] E)).map
      (algebraMap ℝ ℂ)) < ENNReal.ofReal q) :
    ∃ N : ℕ, 0 < N ∧ ‖A ^ N‖ < q ^ N := by
  have hq : 0 < q := ENNReal.ofReal_pos.mp (lt_of_le_of_lt zero_le hρ)
  obtain ⟨q₀, hq₀, hρq₀, hq₀q⟩ := ENNReal.lt_iff_exists_real_btwn.mp hρ
  have hq₀q' : q₀ < q := (ENNReal.ofReal_lt_ofReal_iff hq).mp hq₀q
  set M := LinearMap.toMatrixAlgEquiv b (A : E →ₗ[ℝ] E) with hM
  -- the continuous linear map from matrices to operators
  let Φ : Matrix ι ι ℝ →ₗ[ℝ] (E →L[ℝ] E) :=
    (LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := E) (F' := E)).toLinearMap ∘ₗ
      (Matrix.toLinAlgEquiv b).toLinearMap
  have hΦ : ∀ n : ℕ, Φ (M ^ n) = A ^ n := by
    intro n
    apply ContinuousLinearMap.coe_injective
    have h1 : Matrix.toLinAlgEquiv b (M ^ n) = (A : E →ₗ[ℝ] E) ^ n := by
      rw [map_pow, hM, Matrix.toLinAlgEquiv_toMatrixAlgEquiv]
    rw [ContinuousLinearMap.toLinearMap_pow, ← h1]
    rfl
  obtain ⟨K, hKpos, hΦbound⟩ := SemilinearMapClass.bound_of_continuous Φ
    (LinearMap.continuous_of_finiteDimensional Φ)
  have hKnn : 0 ≤ K := hKpos.le
  have hbound : ∀ n : ℕ, ‖A ^ n‖ ≤ K * ‖M ^ n‖ := by
    intro n
    rw [← hΦ n]
    exact hΦbound (M ^ n)
  have hgelfand := eventually_norm_pow_lt (M.map (algebraMap ℝ ℂ)) hρq₀
  have hratio : Tendsto (fun n : ℕ => (q₀ / q) ^ n) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (div_nonneg hq₀ hq.le) ((div_lt_one hq).mpr hq₀q')
  have hsmall := hratio.eventually (gt_mem_nhds (show (0 : ℝ) < 1 / (K + 1) by positivity))
  obtain ⟨N, hN1, hNg, hNs⟩ := ((eventually_ge_atTop 1).and (hgelfand.and hsmall)).exists
  refine ⟨N, hN1, ?_⟩
  rw [← map_complex_pow, norm_map_complex] at hNg
  have hqN : 0 < q ^ N := pow_pos hq N
  have h1 : K * ‖M ^ N‖ ≤ K * q₀ ^ N := mul_le_mul_of_nonneg_left hNg.le hKnn
  have h2 : q₀ ^ N = (q₀ / q) ^ N * q ^ N := by
    rw [div_pow, div_mul_cancel₀ _ hqN.ne']
  have h3 : K * ((q₀ / q) ^ N * q ^ N) < q ^ N := by
    have h4 : K * (q₀ / q) ^ N ≤ K * (1 / (K + 1)) := mul_le_mul_of_nonneg_left hNs.le hKnn
    have h5 : K * (1 / (K + 1)) < 1 := by
      rw [mul_one_div, div_lt_one (by linarith)]
      linarith
    nlinarith
  calc ‖A ^ N‖ ≤ K * ‖M ^ N‖ := hbound N
    _ ≤ K * q₀ ^ N := h1
    _ = K * ((q₀ / q) ^ N * q ^ N) := by rw [h2]
    _ < q ^ N := h3

end OuterPicard
