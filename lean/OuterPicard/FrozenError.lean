import Mathlib

/-!
# First-order statistics of the fixed point

Paper: Corollary `cor:frozen-error`.

For a binary mixture, `J_β`, `g`, and `J_full = J_β + g` are vectors in the observation
space `Y`. To first order in the noise `ξ`, the direct optimum and the fixed point have
errors `⟪u_dir, ξ⟫` and `⟪u_fix, ξ⟫` with

  `u_dir = J_full / ‖J_full‖²`,   `u_fix = J_β / ⟪J_β, J_full⟫`.

The statistics use only that the noise has zero mean and isotropic second moments,
`E ⟪u, ξ⟫ ⟪v, ξ⟫ = σ² ⟪u, v⟫`, which holds for `ξ ∼ N(0, σ² I)`. With `W = σ⁻² I`, the
`W`-weighted inner products in the paper differ from the ones here by the factor `σ⁻²`,
which cancels in `u_dir`, `u_fix`, `a`, `c`, and the angle `θ`.
-/

namespace OuterPicard

open MeasureTheory

variable {Y : Type*} [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- The direction of the first-order error of the direct optimum. -/
noncomputable def uDir (Jb g : Y) : Y := (‖Jb + g‖ ^ 2)⁻¹ • (Jb + g)

/-- The direction of the first-order error of the Picard fixed point. -/
noncomputable def uFix (Jb g : Y) : Y := (⟪Jb, Jb + g⟫)⁻¹ • Jb

/-- Equation `eq:first-order-estimators`, direct optimum: `e = ⟪u_dir, ξ⟫` solves the
linearized stationarity condition `⟪J_full, e J_full - ξ⟫ = 0`. -/
theorem direct_stationary {Jb g : Y} (hJf : Jb + g ≠ 0) (ξ : Y) :
    ⟪Jb + g, ⟪uDir Jb g, ξ⟫ • (Jb + g) - ξ⟫ = 0 := by
  have hn : ‖Jb + g‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hJf)
  rw [uDir, inner_sub_right, inner_smul_right, inner_smul_left, real_inner_self_eq_norm_sq]
  simp only [conj_trivial]
  field_simp
  ring

/-- Equation `eq:first-order-estimators`, fixed point: `e = ⟪u_fix, ξ⟫` solves the
linearized stationarity condition `⟪J_β, e J_full - ξ⟫ = 0`. -/
theorem fixed_stationary {Jb g : Y} (h : ⟪Jb, Jb + g⟫ ≠ 0) (ξ : Y) :
    ⟪Jb, ⟪uFix Jb g, ξ⟫ • (Jb + g) - ξ⟫ = 0 := by
  rw [uFix, inner_sub_right, inner_smul_right, inner_smul_left]
  simp only [conj_trivial]
  field_simp
  ring

theorem inner_uFix_uDir {Jb g : Y} (hJf : Jb + g ≠ 0) (h : ⟪Jb, Jb + g⟫ ≠ 0) :
    ⟪uFix Jb g, uDir Jb g⟫ = (‖Jb + g‖ ^ 2)⁻¹ := by
  rw [uFix, uDir, inner_smul_left, inner_smul_right]
  simp only [conj_trivial]
  field_simp

theorem inner_uDir_uDir {Jb g : Y} (hJf : Jb + g ≠ 0) :
    ⟪uDir Jb g, uDir Jb g⟫ = (‖Jb + g‖ ^ 2)⁻¹ := by
  have hn : ‖Jb + g‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hJf)
  rw [uDir, inner_smul_left, inner_smul_right, real_inner_self_eq_norm_sq]
  simp only [conj_trivial]
  field_simp

theorem inner_uFix_uFix {Jb g : Y} :
    ⟪uFix Jb g, uFix Jb g⟫ = ‖Jb‖ ^ 2 / ⟪Jb, Jb + g⟫ ^ 2 := by
  rw [uFix, inner_smul_left, inner_smul_right, real_inner_self_eq_norm_sq]
  simp only [conj_trivial]
  rw [div_eq_mul_inv, pow_two, pow_two, mul_inv]
  ring

/-- Zero-mean noise with isotropic second moments. -/
structure IsotropicNoise {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (ξ : Ω → Y)
    (σ : ℝ) : Prop where
  mean : ∀ u : Y, ∫ ω, ⟪u, ξ ω⟫ ∂μ = 0
  cov : ∀ u v : Y, ∫ ω, ⟪u, ξ ω⟫ * ⟪v, ξ ω⟫ ∂μ = σ ^ 2 * ⟪u, v⟫

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {ξ : Ω → Y} {σ : ℝ}

/-- Both estimators are unbiased to first order. -/
theorem unbiased (hξ : IsotropicNoise μ ξ σ) (Jb g : Y) :
    ∫ ω, ⟪uDir Jb g, ξ ω⟫ ∂μ = 0 ∧ ∫ ω, ⟪uFix Jb g, ξ ω⟫ ∂μ = 0 :=
  ⟨hξ.mean _, hξ.mean _⟩

/-- `β⋆ - β̂` is uncorrelated with `β̂ - β_true`. -/
theorem offset_uncorrelated (hξ : IsotropicNoise μ ξ σ) {Jb g : Y} (hJf : Jb + g ≠ 0)
    (h : ⟪Jb, Jb + g⟫ ≠ 0) :
    ∫ ω, (⟪uFix Jb g, ξ ω⟫ - ⟪uDir Jb g, ξ ω⟫) * ⟪uDir Jb g, ξ ω⟫ ∂μ = 0 := by
  have e : ∀ ω, (⟪uFix Jb g, ξ ω⟫ - ⟪uDir Jb g, ξ ω⟫) * ⟪uDir Jb g, ξ ω⟫
      = ⟪uFix Jb g - uDir Jb g, ξ ω⟫ * ⟪uDir Jb g, ξ ω⟫ := by
    intro ω; rw [inner_sub_left]
  simp_rw [e]
  rw [hξ.cov, inner_sub_left, inner_uFix_uDir hJf h, inner_uDir_uDir hJf]
  ring

/-- The variance of the error of the direct optimum. -/
theorem variance_direct (hξ : IsotropicNoise μ ξ σ) {Jb g : Y} (hJf : Jb + g ≠ 0) :
    ∫ ω, ⟪uDir Jb g, ξ ω⟫ * ⟪uDir Jb g, ξ ω⟫ ∂μ = σ ^ 2 * (‖Jb + g‖ ^ 2)⁻¹ := by
  rw [hξ.cov, inner_uDir_uDir hJf]

/-- The variance of the error of the fixed point. -/
theorem variance_fixed (hξ : IsotropicNoise μ ξ σ) (Jb g : Y) :
    ∫ ω, ⟪uFix Jb g, ξ ω⟫ * ⟪uFix Jb g, ξ ω⟫ ∂μ
      = σ ^ 2 * (‖Jb‖ ^ 2 / ⟪Jb, Jb + g⟫ ^ 2) := by
  rw [hξ.cov, inner_uFix_uFix]

/-- The covariance of the two errors equals the variance of the direct optimum. -/
theorem covariance_fixed_direct (hξ : IsotropicNoise μ ξ σ) {Jb g : Y} (hJf : Jb + g ≠ 0)
    (h : ⟪Jb, Jb + g⟫ ≠ 0) :
    ∫ ω, ⟪uFix Jb g, ξ ω⟫ * ⟪uDir Jb g, ξ ω⟫ ∂μ = σ ^ 2 * (‖Jb + g‖ ^ 2)⁻¹ := by
  rw [hξ.cov, inner_uFix_uDir hJf h]

/-- Equation `eq:spread-ratio`, first part: the variance of the offset `β⋆ - β̂` is
`tan² θ` times the variance of the direct optimum, where
`tan² θ = ‖J_β‖² ‖J_full‖² / ⟪J_β, J_full⟫² - 1`. -/
theorem variance_offset (hξ : IsotropicNoise μ ξ σ) {Jb g : Y} (hJf : Jb + g ≠ 0)
    (h : ⟪Jb, Jb + g⟫ ≠ 0) :
    ∫ ω, (⟪uFix Jb g, ξ ω⟫ - ⟪uDir Jb g, ξ ω⟫) * (⟪uFix Jb g, ξ ω⟫ - ⟪uDir Jb g, ξ ω⟫) ∂μ
      = (‖Jb‖ ^ 2 * ‖Jb + g‖ ^ 2 / ⟪Jb, Jb + g⟫ ^ 2 - 1) * (σ ^ 2 * (‖Jb + g‖ ^ 2)⁻¹) := by
  have hn : ‖Jb + g‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hJf)
  have e : ∀ ω, (⟪uFix Jb g, ξ ω⟫ - ⟪uDir Jb g, ξ ω⟫) * (⟪uFix Jb g, ξ ω⟫ - ⟪uDir Jb g, ξ ω⟫)
      = ⟪uFix Jb g - uDir Jb g, ξ ω⟫ * ⟪uFix Jb g - uDir Jb g, ξ ω⟫ := by
    intro ω; rw [inner_sub_left]
  simp_rw [e]
  rw [hξ.cov, inner_sub_left, inner_sub_right, inner_sub_right, inner_uFix_uFix,
    inner_uFix_uDir hJf h, real_inner_comm (uFix Jb g) (uDir Jb g), inner_uFix_uDir hJf h,
    inner_uDir_uDir hJf]
  field_simp
  ring

section Angles

variable {Jb g : Y}

/-- `⟪J_β, J_full⟫ = ‖J_β‖² (1 - λ₀)` with `λ₀ = -a c`, `a = ‖g‖ / ‖J_β‖`, and
`c = cos(J_β, g)`. -/
theorem inner_Jb_Jfull (hJb : Jb ≠ 0) :
    ⟪Jb, Jb + g⟫ = ‖Jb‖ ^ 2 * (1 + ‖g‖ / ‖Jb‖ * (⟪Jb, g⟫ / (‖Jb‖ * ‖g‖))) := by
  have hb : ‖Jb‖ ≠ 0 := norm_ne_zero_iff.mpr hJb
  rw [inner_add_right, real_inner_self_eq_norm_sq]
  by_cases hg : g = 0
  · simp [hg]
  · have hgn : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr hg
    field_simp

/-- `‖J_full‖² = ‖J_β‖² (1 + 2 a c + a²)`. -/
theorem norm_sq_Jfull (hJb : Jb ≠ 0) :
    ‖Jb + g‖ ^ 2 = ‖Jb‖ ^ 2 * (1 + 2 * (‖g‖ / ‖Jb‖ * (⟪Jb, g⟫ / (‖Jb‖ * ‖g‖)))
      + (‖g‖ / ‖Jb‖) ^ 2) := by
  have hb : ‖Jb‖ ≠ 0 := norm_ne_zero_iff.mpr hJb
  rw [norm_add_sq_real]
  by_cases hg : g = 0
  · simp [hg]
  · have hgn : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr hg
    field_simp

/-- Equation `eq:spread-ratio` in terms of `a` and `c`:
`tan² θ = a² (1 - c²) / (1 - λ₀)²`. -/
theorem tan_sq_eq {a c : ℝ} (hJb : Jb ≠ 0) (ha : a = ‖g‖ / ‖Jb‖)
    (hc : c = ⟪Jb, g⟫ / (‖Jb‖ * ‖g‖)) (hl : 1 + a * c ≠ 0) :
    ‖Jb‖ ^ 2 * ‖Jb + g‖ ^ 2 / ⟪Jb, Jb + g⟫ ^ 2 - 1
      = a ^ 2 * (1 - c ^ 2) / (1 + a * c) ^ 2 := by
  have hb : ‖Jb‖ ≠ 0 := norm_ne_zero_iff.mpr hJb
  rw [inner_Jb_Jfull hJb, norm_sq_Jfull hJb, ← ha, ← hc]
  field_simp
  ring

/-- Equation `eq:spread-ratio` in terms of `a` and `c`:
`cos² θ = (1 - λ₀)² / (1 + 2 a c + a²)`. -/
theorem cos_sq_eq {a c : ℝ} (hJb : Jb ≠ 0) (hJf : Jb + g ≠ 0) (ha : a = ‖g‖ / ‖Jb‖)
    (hc : c = ⟪Jb, g⟫ / (‖Jb‖ * ‖g‖)) :
    ⟪Jb, Jb + g⟫ ^ 2 / (‖Jb‖ ^ 2 * ‖Jb + g‖ ^ 2)
      = (1 + a * c) ^ 2 / (1 + 2 * (a * c) + a ^ 2) := by
  have hb : ‖Jb‖ ≠ 0 := norm_ne_zero_iff.mpr hJb
  have hpos : 1 + 2 * (a * c) + a ^ 2 ≠ 0 := by
    intro h0
    have hn : ‖Jb + g‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hJf)
    apply hn
    rw [norm_sq_Jfull hJb, ← ha, ← hc, h0, mul_zero]
  rw [inner_Jb_Jfull hJb, norm_sq_Jfull hJb, ← ha, ← hc]
  field_simp

end Angles

end OuterPicard
