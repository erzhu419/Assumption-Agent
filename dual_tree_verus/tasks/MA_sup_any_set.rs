use vstd::prelude::*;
fn main() {}
verus! {

// ============================================================================
// TASK 3: Allocator CommitMask `sup_any_set` under Interval Change-Event Suppression [sup_lo, sup_hi)
// Derived from VeruSAGE-Bench `MA__commit_mask__impl__any_set.rs`
// Exact dense-bitmap change-stream semantics from Round7_Preflight.md:
//   - Initial value before bit 0 is false.
//   - A change event occurs at bit i iff raw_bit(m, i) != prev_raw_bit(m, i).
//   - Suppressing change events in [sup_lo, sup_hi) keeps the revised bit frozen at
//     pre_bit = (if sup_lo == 0 { false } else { raw_bit(m, sup_lo - 1) })
//     through [sup_lo, sup_hi) AND bleeding past sup_hi until the first raw change event at j >= sup_hi!
// ============================================================================

global size_of usize == 8;

pub open spec fn bit_in_word(w: usize, b: usize) -> bool {
    b < 64 && ((w >> b) & 1usize) == 1usize
}

pub open spec fn raw_bit(mask: [usize; 8], idx: int) -> bool {
    0 <= idx < 512 && bit_in_word(mask[idx / 64], (idx % 64) as usize)
}

pub open spec fn raw_change_at(mask: [usize; 8], idx: int) -> bool {
    if idx == 0 {
        raw_bit(mask, 0)
    } else {
        0 < idx < 512 && raw_bit(mask, idx) != raw_bit(mask, idx - 1)
    }
}

/// Recursive scan definition of revised bit at index `q` under change-event suppression [sup_lo, sup_hi).
pub open spec fn sup_bit_rec(mask: [usize; 8], sup_lo: int, sup_hi: int, q: int) -> bool
    decreases q + 1
{
    if q < 0 {
        false
    } else if sup_lo <= q < sup_hi {
        sup_bit_rec(mask, sup_lo, sup_hi, q - 1)
    } else if raw_change_at(mask, q) {
        raw_bit(mask, q)
    } else {
        sup_bit_rec(mask, sup_lo, sup_hi, q - 1)
    }
}

pub struct CommitMask {
    pub mask: [usize; 8],
}

impl CommitMask {
    pub open spec fn sup_view(&self, sup_lo: usize, sup_hi: usize) -> Set<int> {
        Set::new(|q: int| 0 <= q < 512 && sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q))
    }

    pub fn materialize_sup(&self, sup_lo: usize, sup_hi: usize) -> (out: CommitMask)
        requires
            sup_lo <= sup_hi <= 512,
        ensures
            forall|q: int| 0 <= q < 512 ==>
                raw_bit(out.mask, q) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q),
    {
        let mut out_mask: [usize; 8] = [0usize; 8];
        /* PROOF_SLOT_INLINE_1 */
        let mut cur: bool = false;
        let mut q: usize = 0;
        while q < 512
// <<< PROOF_SLOT:MAT_INV >>>
        {
            let w_idx: usize = q / 64;
            let b_idx: usize = q % 64;
            let rb: bool = ((self.mask[w_idx] >> b_idx) & 1usize) == 1usize;
            let prev_rb: bool = if q == 0 {
                false
            } else {
                let pw: usize = (q - 1) / 64;
                let pb: usize = (q - 1) % 64;
                ((self.mask[pw] >> pb) & 1usize) == 1usize
            };
            let next_cur: bool = if sup_lo <= q && q < sup_hi {
                cur
            } else if rb != prev_rb {
                rb
            } else {
                cur
            };
            let old_word = out_mask[w_idx];
            if next_cur {
                let new_word: usize = old_word | (1usize << b_idx);
                /* PROOF_SLOT_INLINE_2 */
                let ghost pre_mask = out_mask;
                out_mask.set(w_idx, new_word);
                /* PROOF_SLOT_INLINE_3 */
            } else {
                /* PROOF_SLOT_INLINE_4 */
            }
            cur = next_cur;
            q = q + 1;
        }
        CommitMask { mask: out_mask }
    }

    /// IMMUTABLE TARGET: Revised `any_set` applying interval suppression to EACH operand separately!
    pub fn sup_any_set(&self, other: &CommitMask, sup_lo: usize, sup_hi: usize) -> (res: bool)
        requires
            sup_lo <= sup_hi <= 512,
        ensures
            res == !self.sup_view(sup_lo, sup_hi).disjoint(other.sup_view(sup_lo, sup_hi)),
    {
        let a = self.materialize_sup(sup_lo, sup_hi);
        let b = other.materialize_sup(sup_lo, sup_hi);
        let mut i: usize = 0;
        while i < 8
// <<< PROOF_SLOT:ANY_INV >>>
        {
            if a.mask[i] & b.mask[i] != 0 {
                /* PROOF_SLOT_INLINE_5 */
                return true;
            }
            /* PROOF_SLOT_INLINE_6 */
            i = i + 1;
        }
        false
    }
}

// <<< PROOF_SLOT:TRAILING_HELPERS >>>

} // verus!
