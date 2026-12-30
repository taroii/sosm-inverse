import Mathlib

/-!
# Reparameterization invariance

Paper: Proposition `prop:reparam`.

`ψ : H → E` maps the new coordinate `η` to `β`, with inverse `ψinv` on the parameter
box `P`. The transformed box is `Pt = {η ∈ V | ψ η ∈ P}` and the transformed objective
is `φ c (ψ η)`.
-/

namespace OuterPicard

open Set Filter Topology

variable {H E C : Type*}

section Maps

variable {ψ : H → E} {ψinv : E → H} {V : Set H} {P : Set E}

/-- `η` minimizes the transformed objective over the transformed box if and only if
`ψ η` minimizes the objective over `P`. -/
theorem isMinOn_reparam_iff (hV : ∀ β ∈ P, ψinv β ∈ V) (hright : ∀ β ∈ P, ψ (ψinv β) = β)
    (f : E → ℝ) {η : H} :
    IsMinOn (fun η => f (ψ η)) {η | η ∈ V ∧ ψ η ∈ P} η ↔ IsMinOn f P (ψ η) := by
  constructor
  · intro h β hβ
    have hmem : ψinv β ∈ {η | η ∈ V ∧ ψ η ∈ P} := ⟨hV β hβ, by rw [hright β hβ]; exact hβ⟩
    have := h hmem
    simpa [hright β hβ] using this
  · intro h η' hη'
    exact h hη'.2

/-- `Ĩ = ψ⁻¹ ∘ I`: if `β = I c` is the unique minimizer over `P`, then `ψinv β` is the
unique minimizer of the transformed objective over the transformed box. -/
theorem argmin_reparam (hV : ∀ β ∈ P, ψinv β ∈ V) (hright : ∀ β ∈ P, ψ (ψinv β) = β)
    (hleft : ∀ η ∈ V, ψinv (ψ η) = η) (f : E → ℝ) {β : E} (hβ : β ∈ P)
    (hmin : IsMinOn f P β) (huniq : ∀ β' ∈ P, IsMinOn f P β' → β' = β) :
    ψinv β ∈ {η | η ∈ V ∧ ψ η ∈ P} ∧
      IsMinOn (fun η => f (ψ η)) {η | η ∈ V ∧ ψ η ∈ P} (ψinv β) ∧
      ∀ η ∈ {η | η ∈ V ∧ ψ η ∈ P},
        IsMinOn (fun η => f (ψ η)) {η | η ∈ V ∧ ψ η ∈ P} η → η = ψinv β := by
  have hmem : ψinv β ∈ {η | η ∈ V ∧ ψ η ∈ P} := ⟨hV β hβ, by rw [hright β hβ]; exact hβ⟩
  refine ⟨hmem, ?_, ?_⟩
  · rw [isMinOn_reparam_iff hV hright f, hright β hβ]
    exact hmin
  · intro η hη hηmin
    rw [isMinOn_reparam_iff hV hright f] at hηmin
    have := huniq (ψ η) hη.2 hηmin
    rw [← this, hleft η hη.1]

/-- `Q̃ = ψ⁻¹ ∘ Q ∘ ψ`, with `Ĩ = ψ⁻¹ ∘ I`, `S̃ = S ∘ ψ`, and `Q = I ∘ S`. -/
theorem Q_reparam (I : C → E) (S : E → C) :
    (ψinv ∘ I) ∘ (S ∘ ψ) = ψinv ∘ (I ∘ S) ∘ ψ := rfl

/-- `T̃ = T` wherever the frozen minimizer lies in `P`, with `T = S ∘ I`. -/
theorem T_reparam (hright : ∀ β ∈ P, ψ (ψinv β) = β) (I : C → E) (S : E → C) {c : C}
    (hc : I c ∈ P) : ((S ∘ ψ) ∘ (ψinv ∘ I)) c = (S ∘ I) c := by
  simp [Function.comp, hright (I c) hc]

end Maps

section Derivative

variable [NormedAddCommGroup H] [NormedSpace ℝ H] [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- `D(ψ⁻¹)(β⋆) = Dψ(η⋆)⁻¹` for a continuous local inverse. -/
theorem hasFDerivAt_inverse {ψ : H → E} {ψinv : E → H} {ψ' : H ≃L[ℝ] E} {β : E}
    (hcont : ContinuousAt ψinv β) (hψ : HasFDerivAt ψ (ψ' : H →L[ℝ] E) (ψinv β))
    (hright : ∀ᶠ β' in 𝓝 β, ψ (ψinv β') = β') :
    HasFDerivAt ψinv (ψ'.symm : E →L[ℝ] H) β :=
  hψ.of_local_left_inverse hcont hright

/-- `DQ̃(η⋆) = Dψ(η⋆)⁻¹ DQ(β⋆) Dψ(η⋆)` at a fixed point `β⋆ = ψ η⋆` of `Q`. -/
theorem hasFDerivAt_Q_reparam {ψ : H → E} {ψinv : E → H} {Q : E → E} {ψ' : H ≃L[ℝ] E}
    {DQ : E →L[ℝ] E} {η : H} (hfix : Q (ψ η) = ψ η)
    (hψ : HasFDerivAt ψ (ψ' : H →L[ℝ] E) η) (hQ : HasFDerivAt Q DQ (ψ η))
    (hinv : HasFDerivAt ψinv (ψ'.symm : E →L[ℝ] H) (ψ η)) :
    HasFDerivAt (ψinv ∘ Q ∘ ψ)
      ((ψ'.symm : E →L[ℝ] H).comp (DQ.comp (ψ' : H →L[ℝ] E))) η := by
  have h1 : HasFDerivAt (Q ∘ ψ) (DQ.comp (ψ' : H →L[ℝ] E)) η := hQ.comp η hψ
  have hinv' : HasFDerivAt ψinv (ψ'.symm : E →L[ℝ] H) ((Q ∘ ψ) η) := by
    simpa [Function.comp, hfix] using hinv
  exact hinv'.comp η h1

/-- The transformed Jacobian is similar to `DQ(β⋆)`, so the two have the same
characteristic polynomial, hence the same eigenvalues and the same spectral radius. -/
theorem charpoly_Q_reparam [FiniteDimensional ℝ H] [FiniteDimensional ℝ E]
    (ψ' : H ≃L[ℝ] E) (DQ : E →L[ℝ] E) :
    LinearMap.charpoly
        (((ψ'.symm : E →L[ℝ] H).comp (DQ.comp (ψ' : H →L[ℝ] E)) : H →L[ℝ] H) : H →ₗ[ℝ] H)
      = LinearMap.charpoly (DQ : E →ₗ[ℝ] E) := by
  have h := LinearEquiv.charpoly_conj ψ'.symm.toLinearEquiv (DQ : E →ₗ[ℝ] E)
  rw [← h]
  rfl

end Derivative

end OuterPicard
