import Mathlib

/-!
# The criterion for a binary mixture

Paper: Proposition `prop:exact-criterion`.

For a binary mixture the parameter `β` is a real number. `Y` is the space of
observations with the `W`-weighted inner product, `r c β` is the mismatch `y - d_obs`,
and `J c β` is `J_β = ∂_β y`. The gradient of the frozen objective is
`G c β = ⟪J c β, r c β⟫ + R' β`.
-/

namespace OuterPicard

variable {Y C : Type*} [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup C] [NormedSpace ℝ C]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- `G_β = b_r + B`: the derivative of the frozen gradient in `β` is
`⟪∂_β J_β, r⟫ + ⟪J_β, J_β⟫ + R''`. This is `H_ββ` for a binary mixture. -/
theorem hasDerivAt_frozen_gradient {r J : ℝ → Y} {R' : ℝ → ℝ} {β : ℝ} {Jβ : Y} {R'' : ℝ}
    (hr : HasDerivAt r (J β) β) (hJ : HasDerivAt J Jβ β) (hR : HasDerivAt R' R'' β) :
    HasDerivAt (fun β => ⟪J β, r β⟫ + R' β) (⟪Jβ, r β⟫ + ⟪J β, J β⟫ + R'') β := by
  have h := (hJ.inner ℝ hr).add hR
  convert h using 1
  ring

/-- `G_c[δ] = ⟪D_c J_β[δ], r⟫ + ⟪J_β, J_c δ⟫`: the derivative of the frozen gradient in the
frozen concentrations. Evaluated at `δ = σ_nl` this is `a_r + A`. -/
theorem hasFDerivAt_frozen_gradient {r J : C → Y} {c : C} {Jc DcJ : C →L[ℝ] Y}
    (hr : HasFDerivAt r Jc c) (hJ : HasFDerivAt J DcJ c) :
    ∃ Gc : C →L[ℝ] ℝ, HasFDerivAt (fun c => ⟪J c, r c⟫) Gc c ∧
      ∀ δ : C, Gc δ = ⟪DcJ δ, r c⟫ + ⟪J c, Jc δ⟫ := by
  refine ⟨_, hJ.inner ℝ hr, fun δ => ?_⟩
  simp [fderivInnerCLM_apply]
  ring

/-- The identity `λ - λ₀ = (A b_r - B a_r) / (B (B + b_r))`. -/
theorem criterion_sub {A B ar br : ℝ} (hB : B ≠ 0) (hBb : B + br ≠ 0) :
    -(A + ar) / (B + br) - -A / B = (A * br - B * ar) / (B * (B + br)) := by
  field_simp
  ring

/-- The bound `|λ - λ₀| ≤ |a_r| / (B - |b_r|) + |A| |b_r| / (B (B - |b_r|))` of
Proposition `prop:exact-criterion`, valid when `B > |b_r|`. -/
theorem criterion_error {A B ar br : ℝ} (hB : |br| < B) :
    |-(A + ar) / (B + br) - -A / B|
      ≤ |ar| / (B - |br|) + |A| * |br| / (B * (B - |br|)) := by
  have hB0 : 0 < B := lt_of_le_of_lt (abs_nonneg br) hB
  have hgap : 0 < B - |br| := by linarith
  have hden : B - |br| ≤ B + br := by linarith [neg_abs_le br]
  have hBb : 0 < B + br := lt_of_lt_of_le hgap hden
  rw [criterion_sub hB0.ne' hBb.ne', abs_div, abs_of_pos (mul_pos hB0 hBb)]
  have hnum : |A * br - B * ar| ≤ B * |ar| + |A| * |br| := by
    calc |A * br - B * ar| ≤ |A * br| + |B * ar| := abs_sub _ _
      _ = B * |ar| + |A| * |br| := by rw [abs_mul, abs_mul, abs_of_pos hB0]; ring
  have hrhs : |ar| / (B - |br|) + |A| * |br| / (B * (B - |br|))
      = (B * |ar| + |A| * |br|) / (B * (B - |br|)) := by
    field_simp
  rw [hrhs]
  have hnn : 0 ≤ B * |ar| + |A| * |br| := by positivity
  exact div_le_div₀ hnn hnum (mul_pos hB0 hgap) (mul_le_mul_of_nonneg_left hden hB0.le)

/-- The Cauchy--Schwarz bounds `|a_r| ≤ ‖D_c J_β[σ]‖_W ‖r‖_W` and
`|b_r| ≤ ‖∂_β J_β‖_W ‖r‖_W` of Proposition `prop:exact-criterion`. -/
theorem correction_le (u r : Y) : |⟪u, r⟫| ≤ ‖u‖ * ‖r‖ :=
  abs_real_inner_le_norm u r

/-- `λ` and `λ₀` do not change when `W` is multiplied by `t > 0` and `R = 0`, since
`A`, `B`, `a_r`, and `b_r` are then all multiplied by `t`. -/
theorem criterion_scale_invariant {A B ar br t : ℝ} (ht : 0 < t) :
    -(t * A + t * ar) / (t * B + t * br) = -(A + ar) / (B + br) ∧
      -(t * A) / (t * B) = -A / B := by
  constructor
  · rw [← mul_add, ← mul_add, ← mul_neg, mul_div_mul_left _ _ ht.ne']
  · rw [← mul_neg, mul_div_mul_left _ _ ht.ne']

/-- Proposition `prop:exact-criterion`: with `H_ββ = B + b_r` and
`G_c[σ_nl] = A + a_r`, the derivative `DQ(β⋆) = -H_ββ⁻¹ G_c[σ_nl]` of
Theorem `thm:computable-picard-convergence` equals `λ = -(A + a_r)/(B + b_r)`. -/
theorem binary_criterion {A B ar br H Gσ DQ : ℝ} (hH : H = B + br) (hG : Gσ = A + ar)
    (hDQ : DQ = -(H⁻¹ * Gσ)) : DQ = -(A + ar) / (B + br) := by
  rw [hDQ, hH, hG]
  ring

end OuterPicard
