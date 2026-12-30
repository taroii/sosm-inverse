import Mathlib
import OuterPicard.Convexity

/-!
# Accuracy of the fixed point

Paper: Proposition `prop:fixed-point-gradient`.

`U β` is the nonlinear state, `Ulin c β` the frozen state, `Pc` extracts the frozen
concentrations, `O` is the observation operator, and `Y` carries the `W`-weighted inner
product. The frozen model is consistent if `Ulin (Pc (U β)) β = U β` near `β⋆`.
-/

namespace OuterPicard

open Filter Topology

variable {E C X Y : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup C] [NormedSpace ℝ C] [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- The derivative of `β ↦ ½ ‖h β‖²` is `v ↦ ⟪h β, h' v⟫`. -/
theorem hasFDerivAt_half_norm_sq {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    {h : F → Y} {h' : F →L[ℝ] Y} {β : F} (hh : HasFDerivAt h h' β) :
    HasFDerivAt (fun β => (1 / 2 : ℝ) * ‖h β‖ ^ 2) ((innerSL ℝ (h β)).comp h') β := by
  have h2 := ((hasStrictFDerivAt_norm_sq (h β)).hasFDerivAt.comp β hh).const_mul (1 / 2 : ℝ)
  have key : (innerSL ℝ (h β)).comp h' = (1 / 2 : ℝ) • ((2 • (innerSL ℝ) (h β)).comp h') := by
    ext v
    simp
  rw [key]
  exact h2

section Split

variable {U : E → X} {Ulin : C → E → X} {Pc : X →L[ℝ] C} {O : X → Y} {βs : E}
  {U' : E →L[ℝ] X} {DcU : C →L[ℝ] X} {DβU : E →L[ℝ] X} {O' : X →L[ℝ] Y}

omit [CompleteSpace E] in
/-- Differentiating the consistency identity `Ulin (Pc (U β)) β = U β`. -/
theorem state_sensitivity_split
    (hcons : ∀ᶠ β in 𝓝 βs, Ulin (Pc (U β)) β = U β)
    (hU : HasFDerivAt U U' βs)
    (hUlin : HasFDerivAt (fun p : C × E => Ulin p.1 p.2) (DcU.coprod DβU) (Pc (U βs), βs)) :
    U' = DcU.comp (Pc.comp U') + DβU := by
  have hpair : HasFDerivAt (fun β : E => (Pc (U β), β))
      ((Pc.comp U').prod (ContinuousLinearMap.id ℝ E)) βs :=
    (Pc.hasFDerivAt.comp βs hU).prodMk (hasFDerivAt_id βs)
  have hF : HasFDerivAt (fun β : E => Ulin (Pc (U β)) β)
      ((DcU.coprod DβU).comp ((Pc.comp U').prod (ContinuousLinearMap.id ℝ E))) βs :=
    HasFDerivAt.comp (f := fun β : E => (Pc (U β), β)) βs hUlin hpair
  have hU2 : HasFDerivAt (fun β : E => Ulin (Pc (U β)) β) U' βs :=
    hU.congr_of_eventuallyEq hcons
  have key := hU2.unique hF
  have e : (DcU.coprod DβU).comp ((Pc.comp U').prod (ContinuousLinearMap.id ℝ E))
      = DcU.comp (Pc.comp U') + DβU := by
    ext v
    simp
  exact key.trans e

omit [CompleteSpace E] in
/-- Equation `eq:sensitivity-split`: `J_full = J_β + g`, with `J_full = O' ∘ U'`,
`J_β = O' ∘ D_β U_lin`, and `g = J_c ∘ σ_nl = (O' ∘ D_c U_lin) ∘ (P_c ∘ U')`. -/
theorem sensitivity_split
    (hcons : ∀ᶠ β in 𝓝 βs, Ulin (Pc (U β)) β = U β)
    (hU : HasFDerivAt U U' βs)
    (hUlin : HasFDerivAt (fun p : C × E => Ulin p.1 p.2) (DcU.coprod DβU) (Pc (U βs), βs)) :
    O'.comp U' = O'.comp DβU + (O'.comp DcU).comp (Pc.comp U') := by
  conv_lhs => rw [state_sensitivity_split hcons hU hUlin]
  ext v
  simp
  abel

omit [CompleteSpace E] in
/-- Equation `eq:fixed-point-gradient`: at a fixed point that is a stationary point of
the frozen objective, the derivative of the full objective
`Φ β = ½ ‖O (U β) - d‖² + R β` is `v ↦ ⟪r⋆, g v⟫`, that is, `∇Φ(β⋆) = gᵀ W r⋆`. -/
theorem fixed_point_gradient {d : Y} {R : E → ℝ} {R' : E →L[ℝ] ℝ}
    (hcons : ∀ᶠ β in 𝓝 βs, Ulin (Pc (U β)) β = U β)
    (hU : HasFDerivAt U U' βs)
    (hUlin : HasFDerivAt (fun p : C × E => Ulin p.1 p.2) (DcU.coprod DβU) (Pc (U βs), βs))
    (hO : HasFDerivAt O O' (U βs)) (hR : HasFDerivAt R R' βs)
    (hstat : HasFDerivAt
      (fun β => (1 / 2 : ℝ) * ‖O (Ulin (Pc (U βs)) β) - d‖ ^ 2 + R β) (0 : E →L[ℝ] ℝ) βs) :
    HasFDerivAt (fun β => (1 / 2 : ℝ) * ‖O (U β) - d‖ ^ 2 + R β)
      ((innerSL ℝ (O (U βs) - d)).comp ((O'.comp DcU).comp (Pc.comp U'))) βs := by
  have hself : Ulin (Pc (U βs)) βs = U βs := hcons.self_of_nhds
  -- the frozen state as a function of β alone
  have hfro : HasFDerivAt (fun β : E => Ulin (Pc (U βs)) β) DβU βs := by
    have hinr : HasFDerivAt (fun β : E => ((Pc (U βs), β) : C × E))
        (ContinuousLinearMap.inr ℝ C E) βs := hasFDerivAt_prodMk_right _ _
    have := HasFDerivAt.comp (f := fun β : E => ((Pc (U βs), β) : C × E)) βs hUlin hinr
    have e : (DcU.coprod DβU).comp (ContinuousLinearMap.inr ℝ C E) = DβU := by
      ext v
      simp
    rw [e] at this
    exact this
  have hO' : HasFDerivAt O O' (Ulin (Pc (U βs)) βs) := by rw [hself]; exact hO
  have hmis_fro : HasFDerivAt (fun β : E => O (Ulin (Pc (U βs)) β) - d) (O'.comp DβU) βs :=
    (HasFDerivAt.comp (f := fun β : E => Ulin (Pc (U βs)) β) βs hO' hfro).sub_const d
  have hfro_obj := (hasFDerivAt_half_norm_sq hmis_fro).add hR
  have hzero := hfro_obj.unique hstat
  rw [hself] at hzero
  have hmis : HasFDerivAt (fun β : E => O (U β) - d) (O'.comp U') βs :=
    (hO.comp βs hU).sub_const d
  have hobj := (hasFDerivAt_half_norm_sq hmis).add hR
  convert hobj using 1
  rw [sensitivity_split (O' := O') hcons hU hUlin, ContinuousLinearMap.comp_add, add_assoc,
    add_comm _ R', ← add_assoc, hzero, zero_add]

end Split

omit [CompleteSpace E] in
/-- Equation `eq:frozen-bound`: if the gradient `GΦ` of the full objective vanishes at
`β̂` and its derivative is bounded below by `m > 0` on the segment between `β̂` and `β⋆`,
then `‖β⋆ - β̂‖ ≤ ‖∇Φ(β⋆)‖ / m`. -/
theorem frozen_bound {GΦ : E → E} {HΦ : E → E →L[ℝ] E} {m : ℝ} {βs βh : E} (hm : 0 < m)
    (hstat : GΦ βh = 0)
    (hH : ∀ β ∈ segment ℝ βh βs, HasFDerivAt GΦ (HΦ β) β)
    (hbound : ∀ β ∈ segment ℝ βh βs, ∀ v : E, m * ‖v‖ ^ 2 ≤ ⟪HΦ β v, v⟫) :
    ‖βs - βh‖ ≤ ‖GΦ βs‖ / m := by
  have h := inner_sub_ge_of_deriv_bound hH hbound
  rw [hstat, sub_zero] at h
  have hcs : ⟪GΦ βs, βs - βh⟫ ≤ ‖GΦ βs‖ * ‖βs - βh‖ := real_inner_le_norm _ _
  have hx : 0 ≤ ‖βs - βh‖ := norm_nonneg _
  rw [le_div_iff₀ hm]
  rcases hx.eq_or_lt with h0 | hpos
  · rw [← h0]; simp
  · have : m * ‖βs - βh‖ * ‖βs - βh‖ ≤ ‖GΦ βs‖ * ‖βs - βh‖ := by nlinarith
    have := le_of_mul_le_mul_right this hpos
    linarith

/-- The norm of the gradient of `Φ` at the fixed point is the norm of `gᵀ W r⋆`. -/
theorem norm_gradient_eq {Φ : E → ℝ} {w : E} {ℓ : E →L[ℝ] ℝ} {βs : E}
    (hgrad : HasGradientAt Φ w βs) (hderiv : HasFDerivAt Φ ℓ βs) : ‖w‖ = ‖ℓ‖ := by
  have := hgrad.hasFDerivAt.unique hderiv
  rw [← this]
  exact ((InnerProductSpace.toDual ℝ E).norm_map w).symm

end OuterPicard
