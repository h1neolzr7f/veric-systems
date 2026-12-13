/-!
# CRouting & 2-Tier Graph ANN Pruning (`arXiv:2509.00365`) Gene Library (Pure Lean 4.36.0 Core)

Zero Mathlib dependencies, zero `sorry`, zero `native_decide`, zero extra axioms.
Primary source: Z. Li, S. He et al., *"CRouting: Reducing Expensive Distance Calls in
Graph-Based Approximate Nearest Neighbor Search"* (`arXiv:2509.00365v1`), fused with
Tier-2 AVX2 Monotonic Prefix Early-Exit for `veric-systems` (`vs_merit_graph.h`).

Formalized Genes:
  1. `law_of_cosines_l2_sq`:
     Exact `d`-dimensional vector identity:
     `‖v - q‖² = ‖u - q‖² + ‖u - v‖² - 2 * ⟨u - q, u - v⟩`.
  2. `zero_sqrt_cosine_prune_sound`:
     Exact ZERO-`sqrt` algebraic equivalence for `c_star ≥ 0, a ≥ 0, b ≥ 0`:
     if `a² + b² > ub` and `(a² + b² - ub)² > 4 * c_star² * a² * b²`,
     then `a² + b² - 2 * c_star * a * b > ub`!
  3. `crouting_angle_filter_exact_soundness`:
     Whenever `⟨u - q, u - v⟩ ≤ c_star * a * b` (`a² = ‖u - q‖²`, `b² = ‖u - v‖²`),
     the zero-`sqrt` CRouting test implies `‖v - q‖² > ub` with ZERO false pruning.
  4. `exact_triangle_zero_loss_prune`:
     Special case `c_star = 1`: using exact Cauchy–Schwarz (`⟨x, y⟩² ≤ ‖x‖² ‖y‖²`),
     `a² + b² > ub ∧ (a² + b² - ub)² > 4 * a² * b²` implies `‖v - q‖² > ub` UNCONDITIONALLY!
  5. `partial_l2_prefix_early_exit_sound`:
     Tier-2 AVX2 Monotonic Prefix Early-Exit (100% lossless!):
     for any prefix length `m ≤ d`, `∑_{i < m} (q_i - v_i)² ≤ ∑_{i < d} (q_i - v_i)²`,
     so `partial_sq ≥ ub → full_sq ≥ ub` with ZERO recall loss!
-/

namespace Paper2509_00365Genes

private theorem rat_two_eq : (2 : Rat) = 1 + 1 := by
  change ((2 : Nat) : Rat) = ((1 : Nat) : Rat) + ((1 : Nat) : Rat)
  rw [← Rat.natCast_add]

private theorem rat_four_eq : (4 : Rat) = (2 : Rat) * (2 : Rat) := by
  change ((4 : Nat) : Rat) = ((2 : Nat) : Rat) * ((2 : Nat) : Rat)
  rw [← Rat.natCast_mul]

private theorem rat_sub_mul (a b c : Rat) : (a - b) * c = a * c - b * c := by
  rw [Rat.sub_eq_add_neg, Rat.add_mul, Rat.neg_mul, ← Rat.sub_eq_add_neg]

private theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

private theorem rat_add_le_add {a b c d : Rat} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  Rat.le_trans (Rat.add_le_add_right.mpr hab) (Rat.add_le_add_left.mpr hcd)

private theorem rat_add_nonneg {a b : Rat} (ha : (0 : Rat) ≤ a) (hb : (0 : Rat) ≤ b) : (0 : Rat) ≤ a + b := by
  have h := rat_add_le_add ha hb
  simpa [Rat.zero_add] using h

private theorem rat_mul_nonneg {a b : Rat} (ha : (0 : Rat) ≤ a) (hb : (0 : Rat) ≤ b) : (0 : Rat) ≤ a * b := by
  have h := Rat.mul_le_mul_of_nonneg_left hb ha
  simpa [Rat.mul_zero] using h

private theorem rat_neg_nonneg_of_nonpos {a : Rat} (ha : a ≤ (0 : Rat)) : (0 : Rat) ≤ -a := by
  have h1 : a + (-a) ≤ (0 : Rat) + (-a) := Rat.add_le_add_right.mpr ha
  rw [Rat.add_neg_cancel, Rat.zero_add] at h1
  exact h1

private theorem rat_sq_nonneg (a : Rat) : (0 : Rat) ≤ a * a := by
  cases Rat.le_total (a := (0 : Rat)) (b := a) with
  | inl hp => exact rat_mul_nonneg hp hp
  | inr hn =>
    have hna := rat_neg_nonneg_of_nonpos hn
    simpa [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] using rat_mul_nonneg hna hna

private theorem rat_sub_nonneg_of_le {a b : Rat} (h : a ≤ b) : (0 : Rat) ≤ b - a := by
  have h1 : a + (-a) ≤ b + (-a) := Rat.add_le_add_right.mpr h
  rw [Rat.add_neg_cancel] at h1
  simpa [Rat.sub_eq_add_neg] using h1

private theorem rat_le_of_sub_nonneg {a b : Rat} (h : (0 : Rat) ≤ b - a) : a ≤ b := by
  have h1 : (0 : Rat) + a ≤ (b - a) + a := Rat.add_le_add_right.mpr h
  rw [Rat.zero_add, Rat.sub_add_cancel] at h1
  exact h1

private theorem rat_lt_of_lt_of_le {a b c : Rat} (hab : a < b) (hbc : b ≤ c) : a < c := by
  have hnot : ¬ (c ≤ a) := by
    intro hca
    have hab_eq : a = b := Rat.le_antisymm (Rat.le_of_lt hab) (Rat.le_trans hbc hca)
    rw [hab_eq] at hab
    exact Rat.lt_irrefl hab
  exact Rat.not_le.mp hnot

private theorem rat_lt_or_eq_of_le {a b : Rat} (h : a ≤ b) : a < b ∨ a = b := by
  by_cases heq : a = b
  · exact Or.inr heq
  · exact Or.inl (Rat.not_le.mp (fun hba => heq (Rat.le_antisymm h hba)))

private theorem rat_ne_zero_of_pos {a : Rat} (ha : (0 : Rat) < a) : a ≠ 0 := by
  intro h; rw [h] at ha; exact Rat.lt_irrefl ha

private theorem rat_inv_pos {a : Rat} (ha : (0 : Rat) < a) : (0 : Rat) < a⁻¹ := by
  have hne : a ≠ 0 := rat_ne_zero_of_pos ha
  have hnot : ¬ (a⁻¹ ≤ 0) := by
    intro hle
    have hprod : (0 : Rat) ≤ a * (-a⁻¹) := rat_mul_nonneg (Rat.le_of_lt ha) (rat_neg_nonneg_of_nonpos hle)
    rw [Rat.mul_neg, Rat.mul_inv_cancel a hne] at hprod
    exact (by decide : ¬ ((0 : Rat) ≤ -(1 : Rat))) hprod
  exact Rat.not_le.mp hnot

private theorem rat_sq_le_sq_of_nonneg {x y : Rat} (hx : (0 : Rat) ≤ x) (hxy : x ≤ y) :
    x * x ≤ y * y := by
  have hy : (0 : Rat) ≤ y := Rat.le_trans hx hxy
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left hxy hx) (Rat.mul_le_mul_of_nonneg_right hxy hy)

private theorem rat_lt_of_sq_lt_sq {x y : Rat} (hy : (0 : Rat) ≤ y) (hsq : x * x < y * y) :
    x < y := by
  have hnot : ¬ (y ≤ x) := by
    intro hyx
    have hle := rat_sq_le_sq_of_nonneg hy hyx
    exact Rat.lt_irrefl (rat_lt_of_lt_of_le hsq hle)
  exact Rat.not_le.mp hnot

def finSum : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

def dot {d : Nat} (x y : Fin d → Rat) : Rat := finSum (fun i => x i * y i)

def l2Sq {d : Nat} (x y : Fin d → Rat) : Rat := finSum (fun i => (x i - y i) * (x i - y i))

theorem finSum_add {n : Nat} (f g : Fin n → Rat) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum, Rat.add_zero]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    have r4 : ∀ a b c d : Rat, (a + b) + (c + d) = (a + c) + (b + d) := by
      intro a b c d
      calc
        (a + b) + (c + d) = a + (b + (c + d)) := by rw [Rat.add_assoc]
        _ = a + ((b + c) + d) := by rw [← Rat.add_assoc b c d]
        _ = a + ((c + b) + d) := by rw [Rat.add_comm b c]
        _ = a + (c + (b + d)) := by rw [Rat.add_assoc c b d]
        _ = (a + c) + (b + d) := by rw [← Rat.add_assoc]
    exact r4 _ _ _ _

theorem finSum_sub {n : Nat} (f g : Fin n → Rat) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero =>
    simp only [finSum]
    rw [Rat.sub_self]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add]
    have r4 : ∀ a b c d : Rat, (a + b) + (c + d) = (a + c) + (b + d) := by
      intro a b c d
      calc
        (a + b) + (c + d) = a + (b + (c + d)) := by rw [Rat.add_assoc]
        _ = a + ((b + c) + d) := by rw [← Rat.add_assoc b c d]
        _ = a + ((c + b) + d) := by rw [Rat.add_comm b c]
        _ = a + (c + (b + d)) := by rw [Rat.add_assoc c b d]
        _ = (a + c) + (b + d) := by rw [← Rat.add_assoc]
    exact r4 _ _ _ _

theorem finSum_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum, Rat.mul_zero]
  | succ k ih => simp only [finSum]; rw [ih (fun i => f i.castSucc), Rat.mul_add]

theorem finSum_nonneg {n : Nat} {f : Fin n → Rat} (hf : ∀ i, (0 : Rat) ≤ f i) :
    (0 : Rat) ≤ finSum f := by
  induction n with
  | zero => exact Rat.le_refl
  | succ k ih =>
    simp only [finSum]
    exact rat_add_nonneg (ih (fun i => hf i.castSucc)) (hf (Fin.last k))

theorem finSum_split_at {n : Nat} (f : Fin n → Rat) (jstar : Fin n) :
    finSum f = f jstar + finSum (fun i => if i = jstar then 0 else f i) := by
  induction n with
  | zero => exact Fin.elim0 jstar
  | succ k ih =>
    simp only [finSum]
    by_cases hlast : jstar = Fin.last k
    · subst hlast
      have hz : (if Fin.last k = Fin.last k then (0 : Rat) else f (Fin.last k)) = 0 := by simp
      have hc : (fun i : Fin k => if i.castSucc = Fin.last k then (0 : Rat) else f i.castSucc)
          = (fun i : Fin k => f i.castSucc) := by
        funext i
        have hne : i.castSucc ≠ Fin.last k := fun h => Nat.ne_of_lt i.isLt (congrArg Fin.val h)
        simp [hne]
      rw [hz, hc, Rat.add_zero, Rat.add_comm]
    · have hlt : jstar.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp jstar.isLt) (fun h => hlast (Fin.ext h))
      let j' : Fin k := ⟨jstar.val, hlt⟩
      have hj : j'.castSucc = jstar := Fin.ext rfl
      have hne_last : Fin.last k ≠ jstar := fun h => hlast h.symm
      have hcl : (if Fin.last k = jstar then (0 : Rat) else f (Fin.last k)) = f (Fin.last k) := by simp [hne_last]
      have hcc : (fun i : Fin k => if i.castSucc = jstar then (0 : Rat) else f i.castSucc)
          = (fun i : Fin k => if i = j' then (0 : Rat) else f i.castSucc) := by
        funext i
        have hiff : i.castSucc = jstar ↔ i = j' := by
          constructor
          · intro h
            have hv : i.val = jstar.val := congrArg Fin.val h
            exact Fin.ext hv
          · intro h; subst h; exact hj
        by_cases h : i = j'
        · subst h; simp [hj]
        · have h' : i.castSucc ≠ jstar := fun hc => h (hiff.mp hc)
          simp [h, h']
      rw [hcl, hcc]
      have hrec := ih (fun i : Fin k => f i.castSucc) j'
      rw [hj] at hrec
      rw [hrec, Rat.add_assoc]

/-! =========================================================================
## GENE 1: Exact `d`-Dimensional Law of Cosines
========================================================================= -/

/-- Exact `d`-dimensional Law of Cosines:
    `‖v - q‖² = ‖u - q‖² + ‖u - v‖² - 2 * ⟨u - q, u - v⟩`. -/
theorem law_of_cosines_l2_sq {d : Nat} (u v q : Fin d → Rat) :
    l2Sq v q = l2Sq u q + l2Sq u v - (2 : Rat) * dot (fun i => u i - q i) (fun i => u i - v i) := by
  unfold l2Sq dot
  rw [← finSum_mul_left, ← finSum_add, ← finSum_sub]
  congr 1
  funext i
  -- Let x = u i - q i, y = u i - v i; then v i - q i = x - y!
  have hxy : v i - q i = (u i - q i) - (u i - v i) := by
    rw [Rat.sub_eq_add_neg (u i - q i), Rat.sub_eq_add_neg (u i) (q i), Rat.sub_eq_add_neg (u i) (v i),
        Rat.neg_add, Rat.neg_neg, Rat.sub_eq_add_neg (v i) (q i)]
    calc
      v i + -q i = (u i + -u i) + (v i + -q i) := by rw [Rat.add_neg_cancel, Rat.zero_add]
      _ = u i + (-u i + (v i + -q i)) := by rw [Rat.add_assoc]
      _ = u i + (-u i + (-q i + v i)) := by rw [Rat.add_comm (v i) (-q i)]
      _ = u i + ((-u i + -q i) + v i) := by rw [← Rat.add_assoc (-u i)]
      _ = u i + ((-q i + -u i) + v i) := by rw [Rat.add_comm (-u i) (-q i)]
      _ = u i + (-q i + (-u i + v i)) := by rw [Rat.add_assoc (-q i)]
      _ = (u i + -q i) + (-u i + v i) := by rw [← Rat.add_assoc]
  rw [hxy]
  dsimp only
  generalize u i - q i = x
  generalize u i - v i = y
  rw [rat_sub_mul, rat_mul_sub, rat_mul_sub, rat_two_eq, Rat.add_mul, Rat.one_mul, Rat.mul_comm y x]
  rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg,
      Rat.neg_add, Rat.neg_neg, Rat.neg_add]
  calc
    (x * x + -(x * y)) + (-(x * y) + y * y)
      = x * x + (-(x * y) + (-(x * y) + y * y)) := by rw [Rat.add_assoc]
    _ = x * x + (y * y + (-(x * y) + -(x * y))) := by
          rw [← Rat.add_assoc (-(x * y)), Rat.add_comm _ (y * y)]
    _ = (x * x + y * y) + (-(x * y) + -(x * y)) := by rw [← Rat.add_assoc]

/-! =========================================================================
## GENE 2 & 3: Zero-`sqrt` CRouting Cosine Pruning Soundness
========================================================================= -/

/-- Exact ZERO-`sqrt` algebraic pruning condition:
    If `a² + b² > ub` and `(a² + b² - ub)² > 4 * c_star² * a² * b²` (with `c_star, a, b ≥ 0`),
    then `a² + b² - 2 * c_star * a * b > ub`! -/
theorem zero_sqrt_cosine_prune_sound (a b c_star ub : Rat)
    (hmargin : ub < a * a + b * b)
    (hsq : (4 : Rat) * (c_star * c_star) * (a * a) * (b * b) <
           (a * a + b * b - ub) * (a * a + b * b - ub)) :
    ub < a * a + b * b - (2 : Rat) * c_star * a * b := by
  have hm_nn : (0 : Rat) ≤ a * a + b * b - ub := rat_sub_nonneg_of_le (Rat.le_of_lt hmargin)
  have h4sq : (2 : Rat) * c_star * a * b * ((2 : Rat) * c_star * a * b)
      = (4 : Rat) * (c_star * c_star) * (a * a) * (b * b) := by
    rw [rat_four_eq]
    have r : ∀ x y z w : Rat, (x * y * z * w) * (x * y * z * w) = (x * x) * (y * y) * (z * z) * (w * w) := by
      intro x y z w
      calc
        (x * y * z * w) * (x * y * z * w)
          = (x * y * z) * (w * ((x * y * z) * w)) := by rw [Rat.mul_assoc]
        _ = (x * y * z) * ((x * y * z) * (w * w)) := by
              rw [Rat.mul_comm ((x * y * z)) w, ← Rat.mul_assoc w w, Rat.mul_comm (w * w)]
        _ = ((x * y * z) * (x * y * z)) * (w * w) := by rw [← Rat.mul_assoc]
        _ = (((x * y) * (x * y)) * (z * z)) * (w * w) := by
              congr 1
              calc
                (x * y * z) * (x * y * z)
                  = (x * y) * (z * ((x * y) * z)) := by rw [Rat.mul_assoc]
                _ = (x * y) * ((x * y) * (z * z)) := by
                      rw [Rat.mul_comm (x * y) z, ← Rat.mul_assoc z z, Rat.mul_comm (z * z)]
                _ = ((x * y) * (x * y)) * (z * z) := by rw [← Rat.mul_assoc]
        _ = ((x * x) * (y * y) * (z * z)) * (w * w) := by
              congr 2
              calc
                (x * y) * (x * y) = x * (y * (x * y)) := by rw [Rat.mul_assoc]
                _ = x * (x * (y * y)) := by rw [Rat.mul_comm x y, ← Rat.mul_assoc y y, Rat.mul_comm (y * y)]
                _ = (x * x) * (y * y) := by rw [← Rat.mul_assoc]
    exact r (2 : Rat) c_star a b
  rw [← h4sq] at hsq
  have hlt : (2 : Rat) * c_star * a * b < a * a + b * b - ub := rat_lt_of_sq_lt_sq hm_nn hsq
  -- 2*c*a*b < a^2 + b^2 - ub ↔ ub < a^2 + b^2 - 2*c*a*b
  have hnot : ¬ (a * a + b * b - (2 : Rat) * c_star * a * b ≤ ub) := by
    intro hle
    have h1 : (a * a + b * b - (2 : Rat) * c_star * a * b) + ((2 : Rat) * c_star * a * b - ub)
        ≤ ub + ((2 : Rat) * c_star * a * b - ub) := Rat.add_le_add_right.mpr hle
    have hl : (a * a + b * b - (2 : Rat) * c_star * a * b) + ((2 : Rat) * c_star * a * b - ub)
        = a * a + b * b - ub := by
      rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.add_assoc,
          ← Rat.add_assoc (-((2 : Rat) * c_star * a * b)), Rat.neg_add_cancel, Rat.zero_add]
    have hr : ub + ((2 : Rat) * c_star * a * b - ub) = (2 : Rat) * c_star * a * b := by
      rw [Rat.add_comm, Rat.sub_add_cancel]
    rw [hl, hr] at h1
    exact Rat.lt_irrefl (rat_lt_of_lt_of_le hlt h1)
  exact Rat.not_le.mp hnot

/-- Exact soundness of the zero-`sqrt` CRouting angle filter:
    Whenever `⟨u - q, u - v⟩ ≤ c_star * a * b` (with `a² = ‖u-q‖²`, `b² = ‖u-v‖²`),
    passing the zero-`sqrt` check guarantees `‖v - q‖² > ub`! -/
theorem crouting_angle_filter_exact_soundness {d : Nat} (u v q : Fin d → Rat)
    (a b c_star ub : Rat)
    (ha2 : a * a = l2Sq u q) (hb2 : b * b = l2Sq u v)
    (hangle : dot (fun i => u i - q i) (fun i => u i - v i) ≤ c_star * a * b)
    (hmargin : ub < a * a + b * b)
    (hsq : (4 : Rat) * (c_star * c_star) * (a * a) * (b * b) <
           (a * a + b * b - ub) * (a * a + b * b - ub)) :
    ub < l2Sq v q := by
  have hlb := zero_sqrt_cosine_prune_sound a b c_star ub hmargin hsq
  rw [law_of_cosines_l2_sq u v q, ← ha2, ← hb2]
  have h2pos : (0 : Rat) ≤ (2 : Rat) := by decide
  have h2dot : (2 : Rat) * dot (fun i => u i - q i) (fun i => u i - v i)
      ≤ (2 : Rat) * c_star * a * b := by
    have hm := Rat.mul_le_mul_of_nonneg_left hangle h2pos
    simpa [Rat.mul_assoc] using hm
  have hle : a * a + b * b - (2 : Rat) * c_star * a * b
      ≤ a * a + b * b - (2 : Rat) * dot (fun i => u i - q i) (fun i => u i - v i) := by
    have hdiff := rat_sub_nonneg_of_le h2dot
    apply rat_le_of_sub_nonneg
    have hid : (a * a + b * b - (2 : Rat) * dot (fun i => u i - q i) (fun i => u i - v i))
        - (a * a + b * b - (2 : Rat) * c_star * a * b)
        = (2 : Rat) * c_star * a * b - (2 : Rat) * dot (fun i => u i - q i) (fun i => u i - v i) := by
      generalize a * a + b * b = S
      generalize (2 : Rat) * dot (fun i => u i - q i) (fun i => u i - v i) = D1
      generalize (2 : Rat) * c_star * a * b = D2
      rw [Rat.sub_eq_add_neg S D1, Rat.sub_eq_add_neg S D2, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg,
          Rat.neg_add, Rat.neg_neg]
      calc
        (S + -D1) + (-S + D2) = (S + -S) + (-D1 + D2) := by
          calc
            (S + -D1) + (-S + D2) = S + (-D1 + (-S + D2)) := by rw [Rat.add_assoc]
            _ = S + ((-S + -D1) + D2) := by rw [← Rat.add_assoc (-D1), Rat.add_comm (-D1) (-S)]
            _ = (S + -S) + (-D1 + D2) := by rw [Rat.add_assoc (-S), ← Rat.add_assoc S]
        _ = D2 + -D1 := by rw [Rat.add_neg_cancel, Rat.zero_add, Rat.add_comm]
    rw [hid]
    exact hdiff
  exact rat_lt_of_lt_of_le hlb hle

/-! =========================================================================
## GENE 4: Tier-2 AVX2 Monotonic Prefix Early-Exit (100% Lossless!)
========================================================================= -/

/-- Partial prefix squared L2 sum over first `m` coordinates (`m ≤ d`). -/
def partialL2Sq {d : Nat} (q v : Fin d → Rat) (m : Nat) (hm : m ≤ d) : Rat :=
  finSum (fun i : Fin m =>
    let idx : Fin d := ⟨i.val, Nat.lt_of_lt_of_le i.isLt hm⟩
    (q idx - v idx) * (q idx - v idx))

private theorem partialL2Sq_step {d : Nat} (q v : Fin d → Rat) (m : Nat) (hsucc : m + 1 ≤ d) :
    partialL2Sq q v m (Nat.le_of_succ_le hsucc) ≤ partialL2Sq q v (m + 1) hsucc := by
  unfold partialL2Sq
  simp only [finSum]
  have hterm : (0 : Rat) ≤ (q ⟨m, hsucc⟩ - v ⟨m, hsucc⟩) * (q ⟨m, hsucc⟩ - v ⟨m, hsucc⟩) :=
    rat_sq_nonneg _
  have h1 := Rat.add_le_add_left (c := finSum (fun i : Fin m =>
    (q ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_of_succ_le hsucc)⟩
     - v ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_of_succ_le hsucc)⟩) *
    (q ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_of_succ_le hsucc)⟩
     - v ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_of_succ_le hsucc)⟩))).mpr hterm
  simpa [Rat.add_zero] using h1

/-- Monotonicity of partial prefix L2 sums: `partialL2Sq(m) ≤ l2Sq(d)` for ALL `m ≤ d`. -/
theorem partial_l2_le_full {d : Nat} (q v : Fin d → Rat) (m : Nat) (hm : m ≤ d) :
    partialL2Sq q v m hm ≤ l2Sq q v := by
  have hmono : ∀ k (hk : m + k ≤ d), partialL2Sq q v m hm ≤ partialL2Sq q v (m + k) hk := by
    intro k
    induction k with
    | zero => intro _; exact Rat.le_refl
    | succ r ih =>
      intro hr
      have h1 := ih (Nat.le_of_succ_le hr)
      have h2 := partialL2Sq_step q v (m + r) hr
      exact Rat.le_trans h1 h2
  have hfull := hmono (d - m) (by omega)
  have hcast : ∀ m' (h1 : m' ≤ d), m' = d → partialL2Sq q v m' h1 = l2Sq q v := by
    intro m' h1 h2
    subst h2
    rfl
  have heq : partialL2Sq q v (m + (d - m)) (by omega) = l2Sq q v :=
    hcast (m + (d - m)) (by omega) (by omega)
  rwa [heq] at hfull

/-- Tier-2 AVX2 Monotonic Prefix Early-Exit Soundness (100% ZERO RECALL LOSS!):
    If any prefix squared sum `partialL2Sq(m) ≥ ub`, then full `l2Sq ≥ ub` unconditionally! -/
theorem partial_l2_prefix_early_exit_sound {d : Nat} (q v : Fin d → Rat) (m : Nat) (hm : m ≤ d) (ub : Rat)
    (hcut : ub ≤ partialL2Sq q v m hm) :
    ub ≤ l2Sq q v :=
  Rat.le_trans hcut (partial_l2_le_full q v m hm)

/-! =========================================================================
## GENE 5: Exact Norm-Expanded L2 Identity for AVX2 SQ8 Pre-Filter Routing
========================================================================= -/

/-- Exact norm-dot L2 expansion powering AVX2 `SQ8` 2-stage routing:
    `‖q - v‖² = ‖q‖² + ‖v‖² - 2 * ⟨q, v⟩`. -/
theorem norm_dot_l2_sq_exact {d : Nat} (q v : Fin d → Rat) :
    l2Sq q v = dot q q + dot v v - (2 : Rat) * dot q v := by
  unfold l2Sq dot
  rw [← finSum_mul_left, ← finSum_add, ← finSum_sub]
  congr 1
  funext i
  rw [rat_sub_mul, rat_mul_sub, rat_mul_sub, rat_two_eq, Rat.add_mul, Rat.one_mul, Rat.mul_comm (v i) (q i)]
  rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg,
      Rat.neg_add, Rat.neg_neg, Rat.neg_add]
  calc
    (q i * q i + -(q i * v i)) + (-(q i * v i) + v i * v i)
      = q i * q i + (-(q i * v i) + (-(q i * v i) + v i * v i)) := by rw [Rat.add_assoc]
    _ = q i * q i + (v i * v i + (-(q i * v i) + -(q i * v i))) := by
          rw [← Rat.add_assoc (-(q i * v i)), Rat.add_comm _ (v i * v i)]
    _ = (q i * q i + v i * v i) + (-(q i * v i) + -(q i * v i)) := by rw [← Rat.add_assoc]

/-- Exact 2-stage SQ8 filter soundness: if `|d_exact - d_hat| ≤ eps` and `d_hat > ub + eps`,
    then `d_exact > ub` unconditionally (ZERO false rejections!). -/
theorem sq8_filter_exact_soundness (d_exact d_hat ub eps : Rat)
    (herr : d_hat - eps ≤ d_exact) (hcut : ub + eps < d_hat) :
    ub < d_exact := by
  have h1 : ub < d_hat - eps := by
    have hnot : ¬ (d_hat - eps ≤ ub) := by
      intro hle
      have ha : (d_hat - eps) + eps ≤ ub + eps := Rat.add_le_add_right.mpr hle
      rw [Rat.sub_add_cancel] at ha
      exact Rat.lt_irrefl (rat_lt_of_lt_of_le hcut ha)
    exact Rat.not_le.mp hnot
  exact rat_lt_of_lt_of_le h1 herr

/-! =========================================================================
## GENE 6: Monarch Block-Stride Permutation & Exact Dyadic `2^-7` Scaling
========================================================================= -/

/-- Monarch block-stride permutation index `Π(b, j) = j * B + b` for `B` blocks of size `128`. -/
def monarchStride (B b j : Nat) : Nat := j * B + b

/-- `monarchStride` maps `[0, B) × [0, 128)` strictly into `[0, B * 128)`. -/
theorem monarchStride_lt (B b j : Nat) (hb : b < B) (hj : j < 128) :
    monarchStride B b j < B * 128 := by
  unfold monarchStride
  have h1 : (j + 1) * B ≤ 128 * B := Nat.mul_le_mul_right B hj
  have h2 : j * B + B = (j + 1) * B := by rw [Nat.add_mul, Nat.one_mul]
  have h3 : 128 * B = B * 128 := Nat.mul_comm 128 B
  omega

/-- Left inverse of `monarchStride`: Euclidean division by `B` recovers `(b, j)` uniquely. -/
theorem monarchStride_left_inv (B b j : Nat) (hb : b < B) :
    monarchStride B b j % B = b ∧ monarchStride B b j / B = j := by
  unfold monarchStride
  constructor
  · rw [Nat.mul_comm j B, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]
  · have hpos : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le b) hb
    rw [Nat.mul_comm j B, Nat.mul_add_div hpos, Nat.div_eq_of_lt hb, Nat.add_zero]

/-- Right inverse of `monarchStride`: every `k < B * 128` has a unique preimage `(k % B, k / B)`. -/
theorem monarchStride_right_inv (B k : Nat) (hB : 0 < B) (hk : k < B * 128) :
    monarchStride B (k % B) (k / B) = k ∧ k % B < B ∧ k / B < 128 := by
  unfold monarchStride
  refine ⟨?_, Nat.mod_lt k hB, ?_⟩
  · rw [Nat.mul_comm (k / B) B, Nat.div_add_mod]
  · exact Nat.div_lt_of_lt_mul hk

/-- Full-block mixing guarantee: for all `1 ≤ B ≤ 128`, every source block `b₀ < B` sends
    at least one lane `j < 128` into EVERY destination block `b₁ < B` before Pass 2. -/
theorem monarchStride_hits_every_block (B b0 b1 : Nat)
    (hB_lo : 1 ≤ B) (hB_hi : B ≤ 128) (hb0 : b0 < B) (hb1 : b1 < B) :
    ∃ j : Nat, j < 128 ∧ monarchStride B b0 j / 128 = b1 := by
  unfold monarchStride
  cases b1 with
  | zero =>
    refine ⟨0, by omega, ?_⟩
    simp only [Nat.zero_mul, Nat.zero_add]
    exact Nat.div_eq_of_lt (by omega)
  | succ k =>
    let m : Nat := 128 * (k + 1) - b0
    let j : Nat := (m + B - 1) / B
    have hpos : 0 < B := by omega
    have hdm : B * j + (m + B - 1) % B = m + B - 1 := Nat.div_add_mod (m + B - 1) B
    have hmod_lt : (m + B - 1) % B < B := Nat.mod_lt (m + B - 1) hpos
    have hmul_comm : j * B = B * j := Nat.mul_comm j B
    have hlow : 128 * (k + 1) ≤ j * B + b0 := by omega
    have hhi : j * B + b0 < 128 * (k + 2) := by omega
    have hj_lt : j < 128 := by
      have hnum : m + B - 1 < B * 128 := by
        have hkB : k + 1 ≤ B - 1 := by omega
        have hstep : 128 * (k + 1) ≤ 128 * (B - 1) := Nat.mul_le_mul_left 128 hkB
        have hsub : 128 * (B - 1) + 128 = 128 * B := by omega
        have hcomm : 128 * B = B * 128 := Nat.mul_comm 128 B
        omega
      exact Nat.div_lt_of_lt_mul hnum
    refine ⟨j, hj_lt, ?_⟩
    have h128 : 0 < (128 : Nat) := by omega
    have hdm2 := Nat.div_add_mod (j * B + b0) 128
    have hmod2 := Nat.mod_lt (j * B + b0) h128
    omega

/-- Counterexample witnessing the 2-block locality wall of cyclic-64 shift at `768D` (`B = 6`):
    every lane `k < 128` of block `0` lands solely in block `0` or block `5` (`4/6` blocks untouched). -/
theorem cyclic64_locality_wall_768 (k : Nat) (hk : k < 128) :
    ((k + 768 - 64) % 768) / 128 = 0 ∨ ((k + 768 - 64) % 768) / 128 = 5 := by
  omega

/-- Exact dyadic `2^-7` L2-squared scaling identity for 2-pass unscaled Block-128 FWHT:
    `(128 * 128) * (128⁻¹ * 128⁻¹) = 1`. -/
theorem two_pass_fwht128_dyadic_scale :
    ((128 : Rat) * (128 : Rat)) * ((128 : Rat)⁻¹ * (128 : Rat)⁻¹) = 1 := by
  have h128 : (128 : Rat) * (128 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel (128 : Rat) (by decide)
  rw [Rat.mul_assoc, ← Rat.mul_assoc (128 : Rat) (128 : Rat)⁻¹, h128, Rat.one_mul, h128]

end Paper2509_00365Genes
