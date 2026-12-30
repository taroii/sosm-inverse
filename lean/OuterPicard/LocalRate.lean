import Mathlib

/-!
# Eigenvalues of `XY` and `YX`, an adapted norm, and the local rate

Paper: Theorem `thm:computable-picard-convergence`, parts (b) and (c).
-/

namespace OuterPicard

open Filter Topology Finset

section Eigen

variable {K V W : Type*} [Field K] [AddCommGroup V] [Module K V] [AddCommGroup W]
  [Module K W]

theorem hasEigenvalue_comp_of_comp (X : V →ₗ[K] W) (Y : W →ₗ[K] V) {μ : K} (hμ : μ ≠ 0)
    (h : Module.End.HasEigenvalue (Y ∘ₗ X) μ) : Module.End.HasEigenvalue (X ∘ₗ Y) μ := by
  obtain ⟨v, hv⟩ := h.exists_hasEigenvector
  have hv1 : Y (X v) = μ • v := by
    simpa using Module.End.mem_eigenspace_iff.mp hv.1
  have hXv : X v ≠ 0 := by
    intro h0
    rw [h0, map_zero] at hv1
    exact hv.2 ((smul_eq_zero.mp hv1.symm).resolve_left hμ)
  refine Module.End.hasEigenvalue_of_hasEigenvector (x := X v) ⟨?_, hXv⟩
  rw [Module.End.mem_eigenspace_iff]
  simp [hv1]

/-- Theorem `thm:computable-picard-convergence` (b): `DQ = Y X` and `DT = X Y` have the same
nonzero eigenvalues. The statement holds over any field, in particular over `ℂ`. -/
theorem hasEigenvalue_comp_comm (X : V →ₗ[K] W) (Y : W →ₗ[K] V) {μ : K} (hμ : μ ≠ 0) :
    Module.End.HasEigenvalue (Y ∘ₗ X) μ ↔ Module.End.HasEigenvalue (X ∘ₗ Y) μ :=
  ⟨hasEigenvalue_comp_of_comp X Y hμ, hasEigenvalue_comp_of_comp Y X hμ⟩

end Eigen

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The norm `‖x‖_* = ∑_{k<N} q₀^(N-1-k) ‖A^k x‖` adapted to `A`. -/
noncomputable def adaptedNorm (A : E →L[ℝ] E) (q₀ : ℝ) (N : ℕ) (x : E) : ℝ :=
  ∑ k ∈ range N, q₀ ^ (N - 1 - k) * ‖(A ^ k) x‖

theorem adaptedNorm_add_le (A : E →L[ℝ] E) {q₀ : ℝ} (hq : 0 ≤ q₀) (N : ℕ) (x y : E) :
    adaptedNorm A q₀ N (x + y) ≤ adaptedNorm A q₀ N x + adaptedNorm A q₀ N y := by
  unfold adaptedNorm
  rw [← sum_add_distrib]
  refine sum_le_sum fun k _ => ?_
  rw [map_add, ← mul_add]
  exact mul_le_mul_of_nonneg_left (norm_add_le _ _) (pow_nonneg hq _)

theorem adaptedNorm_smul (A : E →L[ℝ] E) (q₀ : ℝ) (N : ℕ) (a : ℝ) (x : E) :
    adaptedNorm A q₀ N (a • x) = |a| * adaptedNorm A q₀ N x := by
  unfold adaptedNorm
  rw [mul_sum]
  refine sum_congr rfl fun k _ => ?_
  rw [map_smul, norm_smul, Real.norm_eq_abs]
  ring

theorem adaptedNorm_lower (A : E →L[ℝ] E) {q₀ : ℝ} (hq : 0 ≤ q₀) {N : ℕ} (hN : 0 < N)
    (x : E) : q₀ ^ (N - 1) * ‖x‖ ≤ adaptedNorm A q₀ N x := by
  unfold adaptedNorm
  have h0 : (0 : ℕ) ∈ range N := mem_range.mpr hN
  have := single_le_sum (f := fun k => q₀ ^ (N - 1 - k) * ‖(A ^ k) x‖)
    (fun k _ => mul_nonneg (pow_nonneg hq _) (norm_nonneg _)) h0
  simpa using this

theorem adaptedNorm_upper (A : E →L[ℝ] E) {q₀ : ℝ} (hq : 0 ≤ q₀) (N : ℕ) (x : E) :
    adaptedNorm A q₀ N x ≤ (∑ k ∈ range N, q₀ ^ (N - 1 - k) * ‖A ^ k‖) * ‖x‖ := by
  unfold adaptedNorm
  rw [sum_mul]
  refine sum_le_sum fun k _ => ?_
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left ((A ^ k).le_opNorm x) (pow_nonneg hq _)

/-- `‖A x‖_* ≤ q₀ ‖x‖_*` when `‖A^N‖ ≤ q₀^N`. -/
theorem adaptedNorm_apply_le (A : E →L[ℝ] E) {q₀ : ℝ} {N : ℕ} (hN : 0 < N)
    (hA : ‖A ^ N‖ ≤ q₀ ^ N) (x : E) :
    adaptedNorm A q₀ N (A x) ≤ q₀ * adaptedNorm A q₀ N x := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  unfold adaptedNorm
  have hshift : ∀ k, (A ^ k) (A x) = (A ^ (k + 1)) x := by
    intro k
    rw [pow_succ]
    rfl
  simp_rw [hshift]
  rw [sum_range_succ, mul_sum, sum_range_succ']
  have htop : ‖(A ^ (n + 1)) x‖ ≤ q₀ ^ (n + 1) * ‖x‖ :=
    le_trans ((A ^ (n + 1)).le_opNorm x) (mul_le_mul_of_nonneg_right hA (norm_nonneg _))
  have hsum : ∑ k ∈ range n, q₀ ^ (n + 1 - 1 - k) * ‖(A ^ (k + 1)) x‖
      = ∑ k ∈ range n, q₀ * (q₀ ^ (n + 1 - 1 - (k + 1)) * ‖(A ^ (k + 1)) x‖) := by
    refine sum_congr rfl fun k hk => ?_
    have hk' : k < n := mem_range.mp hk
    have e : n + 1 - 1 - k = (n + 1 - 1 - (k + 1)) + 1 := by omega
    rw [e, pow_succ]
    ring
  rw [hsum]
  have h1x : ∀ y : E, (1 : E →L[ℝ] E) y = y := fun _ => rfl
  simp only [Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_mul, Nat.sub_zero, h1x]
  have : q₀ * (q₀ ^ n * ‖x‖) = q₀ ^ (n + 1) * ‖x‖ := by ring
  linarith

/-- Theorem `thm:computable-picard-convergence` (c), the contraction estimate. If `Q` is
differentiable at its fixed point `β⋆` with derivative `A` and `‖A^N‖ < q^N` for some
`N ≥ 1`, then there is a norm `p`, equivalent to `‖·‖`, in which `Q` reduces the distance
to `β⋆` by the factor `q` on a ball around `β⋆`. -/
theorem local_contraction {Q : E → E} {A : E →L[ℝ] E} {βs : E} {q : ℝ}
    (hQ : HasFDerivAt Q A βs) (hfix : Q βs = βs) (hq : 0 < q)
    (hA : ∃ N : ℕ, 0 < N ∧ ‖A ^ N‖ < q ^ N) :
    ∃ p : E → ℝ, ∃ c₁ c₂ ρ : ℝ, 0 < c₁ ∧ 0 ≤ c₂ ∧ 0 < ρ ∧
      (∀ x y, p (x + y) ≤ p x + p y) ∧ (∀ (a : ℝ) x, p (a • x) = |a| * p x) ∧
      (∀ x, c₁ * ‖x‖ ≤ p x) ∧ (∀ x, p x ≤ c₂ * ‖x‖) ∧
      ∀ β, p (β - βs) < ρ → p (Q β - βs) ≤ q * p (β - βs) := by
  obtain ⟨N, hN, hAN⟩ := hA
  -- choose `q₀ < q` with `‖A^N‖ < q₀^N`
  obtain ⟨q₀, ⟨hq₀A, hq₀pos⟩, hq₀q⟩ : ∃ q₀, (‖A ^ N‖ < q₀ ^ N ∧ 0 < q₀) ∧ q₀ < q := by
    have h1 : ∀ᶠ x in 𝓝 q, ‖A ^ N‖ < x ^ N :=
      (continuous_pow N).continuousAt.eventually (lt_mem_nhds hAN)
    have h2 : ∀ᶠ x in 𝓝 q, (0 : ℝ) < x := lt_mem_nhds hq
    have h3 : ∀ᶠ x in 𝓝[<] q, (‖A ^ N‖ < x ^ N ∧ 0 < x) ∧ x < q :=
      ((h1.and h2).filter_mono nhdsWithin_le_nhds).and self_mem_nhdsWithin
    exact h3.exists
  set p := adaptedNorm A q₀ N with hp
  set c₁ := q₀ ^ (N - 1) with hc₁
  set c₂ := ∑ k ∈ range N, q₀ ^ (N - 1 - k) * ‖A ^ k‖ with hc₂
  have hc₁pos : 0 < c₁ := pow_pos hq₀pos _
  have hc₂nn : 0 ≤ c₂ :=
    sum_nonneg fun k _ => mul_nonneg (pow_nonneg hq₀pos.le _) (norm_nonneg _)
  have hlow : ∀ x, c₁ * ‖x‖ ≤ p x := adaptedNorm_lower A hq₀pos.le hN
  have hup : ∀ x, p x ≤ c₂ * ‖x‖ := adaptedNorm_upper A hq₀pos.le N
  have hadd : ∀ x y, p (x + y) ≤ p x + p y := adaptedNorm_add_le A hq₀pos.le N
  set ε := (q - q₀) * c₁ / (c₂ + 1) with hε
  have hεpos : 0 < ε := div_pos (mul_pos (by linarith) hc₁pos) (by linarith)
  have hlittle := hQ.isLittleO.def hεpos
  obtain ⟨ρ₀, hρ₀, hball⟩ := Metric.eventually_nhds_iff.mp hlittle
  refine ⟨p, c₁, c₂, c₁ * ρ₀, hc₁pos, hc₂nn, mul_pos hc₁pos hρ₀, hadd,
    adaptedNorm_smul A q₀ N, hlow, hup, ?_⟩
  intro β hβ
  have hdist : dist β βs < ρ₀ := by
    rw [dist_eq_norm]
    have := hlow (β - βs)
    by_contra hcon
    have : c₁ * ρ₀ ≤ c₁ * ‖β - βs‖ :=
      mul_le_mul_of_nonneg_left (not_lt.mp hcon) hc₁pos.le
    linarith
  have hrem := hball hdist
  rw [hfix] at hrem
  have hsplit : Q β - βs = A (β - βs) + (Q β - βs - A (β - βs)) := by abel
  have h1 : p (Q β - βs) ≤ p (A (β - βs)) + p (Q β - βs - A (β - βs)) := by
    conv_lhs => rw [hsplit]
    exact hadd _ _
  have h2 : p (A (β - βs)) ≤ q₀ * p (β - βs) :=
    adaptedNorm_apply_le A hN hq₀A.le _
  have h3 : p (Q β - βs - A (β - βs)) ≤ c₂ * (ε * ‖β - βs‖) :=
    le_trans (hup _) (mul_le_mul_of_nonneg_left hrem hc₂nn)
  have h4 : c₂ * (ε * ‖β - βs‖) ≤ (q - q₀) * p (β - βs) := by
    have hfrac : c₂ * ε ≤ (q - q₀) * c₁ := by
      rw [hε, mul_div_assoc', div_le_iff₀ (by linarith)]
      have : 0 ≤ (q - q₀) * c₁ := mul_nonneg (by linarith) hc₁pos.le
      nlinarith
    calc c₂ * (ε * ‖β - βs‖) = c₂ * ε * ‖β - βs‖ := by ring
      _ ≤ (q - q₀) * c₁ * ‖β - βs‖ := mul_le_mul_of_nonneg_right hfrac (norm_nonneg _)
      _ = (q - q₀) * (c₁ * ‖β - βs‖) := by ring
      _ ≤ (q - q₀) * p (β - βs) := mul_le_mul_of_nonneg_left (hlow _) (by linarith)
  linarith

omit [NormedSpace ℝ E] in
/-- Iterating a contraction toward a fixed point: the iterates stay in the ball and
converge at the rate `q`. -/
theorem iterate_rate {Q : E → E} {p : E → ℝ} {βs : E} {q R : ℝ} (hq0 : 0 ≤ q) (hq1 : q ≤ 1)
    (hp : ∀ x, 0 ≤ p x)
    (hcontr : ∀ β, p (β - βs) < R → p (Q β - βs) ≤ q * p (β - βs))
    {β : E} (hβ : p (β - βs) < R) (k : ℕ) :
    p (Q^[k] β - βs) ≤ q ^ k * p (β - βs) ∧ p (Q^[k] β - βs) < R := by
  induction k with
  | zero => simp [hβ]
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    have h1 := hcontr _ ih.2
    have h2 : q * p (Q^[k] β - βs) ≤ q * (q ^ k * p (β - βs)) :=
      mul_le_mul_of_nonneg_left ih.1 hq0
    have h3 : q * p (Q^[k] β - βs) ≤ p (Q^[k] β - βs) := by
      have := hp (Q^[k] β - βs)
      nlinarith
    refine ⟨?_, by linarith [ih.2]⟩
    calc p (Q (Q^[k] β) - βs) ≤ q * p (Q^[k] β - βs) := h1
      _ ≤ q * (q ^ k * p (β - βs)) := h2
      _ = q ^ (k + 1) * p (β - βs) := by ring

end OuterPicard
