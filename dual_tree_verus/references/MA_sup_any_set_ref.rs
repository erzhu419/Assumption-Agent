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
        proof {
            assert forall|b: usize| b < 64usize implies !bit_in_word(0usize, b) by {
                assert(((0usize >> b) & 1usize) != 1usize) by (bit_vector) requires b < 64usize;
            };
        }
        let mut cur: bool = false;
        let mut q: usize = 0;
        while q < 512
// <<< MAT_INV_START >>>
            invariant
                sup_lo <= sup_hi <= 512,
                0 <= q <= 512,
                cur == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, (q as int) - 1),
                forall|j: int| 0 <= j < (q as int) ==>
                    raw_bit(out_mask, j) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, j),
                forall|j: int| (q as int) <= j < 512 ==> !raw_bit(out_mask, j),
            decreases 512 - q,
// <<< MAT_INV_END >>>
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
                proof {
                    assert(bit_in_word(new_word, b_idx)) by (bit_vector)
                        requires new_word == old_word | (1usize << b_idx), b_idx < 64usize;
                    assert forall|ob: usize| ob < 64usize && ob != b_idx implies
                        bit_in_word(new_word, ob) == bit_in_word(old_word, ob) by {
                        assert(((new_word >> ob) & 1usize) == ((old_word >> ob) & 1usize)) by (bit_vector)
                            requires new_word == old_word | (1usize << b_idx), b_idx < 64usize, ob < 64usize, ob != b_idx;
                    };
                }
                let ghost pre_mask = out_mask;
                out_mask.set(w_idx, new_word);
                proof {
                    assert(raw_bit(out_mask, q as int));
                    assert forall|j: int| 0 <= j < (q as int) implies
                        raw_bit(out_mask, j) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, j) by {
                        assert(raw_bit(pre_mask, j) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, j));
                        if j / 64 == (w_idx as int) {
                            let ob: usize = (j % 64) as usize;
                            assert(ob != b_idx);
                            assert(bit_in_word(new_word, ob) == bit_in_word(old_word, ob));
                            assert(raw_bit(out_mask, j) == raw_bit(pre_mask, j));
                        } else {
                            assert(out_mask[j / 64] == pre_mask[j / 64]);
                            assert(raw_bit(out_mask, j) == raw_bit(pre_mask, j));
                        }
                    };
                    assert forall|j: int| ((q as int) + 1) <= j < 512 implies !raw_bit(out_mask, j) by {
                        assert(!raw_bit(pre_mask, j));
                        if j / 64 == (w_idx as int) {
                            let ob: usize = (j % 64) as usize;
                            assert(ob != b_idx);
                            assert(bit_in_word(new_word, ob) == bit_in_word(old_word, ob));
                            assert(raw_bit(out_mask, j) == raw_bit(pre_mask, j));
                        } else {
                            assert(out_mask[j / 64] == pre_mask[j / 64]);
                            assert(raw_bit(out_mask, j) == raw_bit(pre_mask, j));
                        }
                    };
                }
            } else {
                proof {
                    assert(!raw_bit(out_mask, q as int));
                }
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
// <<< ANY_INV_START >>>
            invariant
                sup_lo <= sup_hi <= 512,
                0 <= i <= 8,
                forall|q: int| 0 <= q < 512 ==>
                    raw_bit(a.mask, q) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q),
                forall|q: int| 0 <= q < 512 ==>
                    raw_bit(b.mask, q) == sup_bit_rec(other.mask, sup_lo as int, sup_hi as int, q),
                forall|q: int| 0 <= q < (i as int) * 64 ==>
                    !(self.sup_view(sup_lo, sup_hi).contains(q) && other.sup_view(sup_lo, sup_hi).contains(q)),
            decreases 8 - i,
// <<< ANY_INV_END >>>
        {
            if a.mask[i] & b.mask[i] != 0 {
                proof {
                    let aw = a.mask[i as int];
                    let bw = b.mask[i as int];
                    assert(exists|k: usize| k < 64usize && bit_in_word(aw, k) && bit_in_word(bw, k)) by {
                        let k = lemma_nonzero_and_has_bit(aw, bw);
                        assert(k < 64usize && bit_in_word(aw, k) && bit_in_word(bw, k));
                    };
                    let k = choose|k: usize| k < 64usize && bit_in_word(aw, k) && bit_in_word(bw, k);
                    let q: int = (i as int) * 64 + (k as int);
                    assert(0 <= q < 512);
                    assert(q / 64 == (i as int) && q % 64 == (k as int));
                    assert(raw_bit(a.mask, q));
                    assert(raw_bit(b.mask, q));
                    assert(sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q));
                    assert(sup_bit_rec(other.mask, sup_lo as int, sup_hi as int, q));
                    assert(self.sup_view(sup_lo, sup_hi).contains(q));
                    assert(other.sup_view(sup_lo, sup_hi).contains(q));
                }
                return true;
            }
            proof {
                let aw = a.mask[i as int];
                let bw = b.mask[i as int];
                assert forall|q: int| (i as int) * 64 <= q < ((i as int) + 1) * 64 implies
                    !(self.sup_view(sup_lo, sup_hi).contains(q) && other.sup_view(sup_lo, sup_hi).contains(q)) by {
                    let k: usize = (q % 64) as usize;
                    assert(q / 64 == (i as int));
                    assert(raw_bit(a.mask, q) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q));
                    assert(raw_bit(b.mask, q) == sup_bit_rec(other.mask, sup_lo as int, sup_hi as int, q));
                    assert(!(bit_in_word(aw, k) && bit_in_word(bw, k))) by (bit_vector)
                        requires (aw & bw) == 0usize, k < 64usize;
                };
            }
            i = i + 1;
        }
        false
    }
}

proof fn lemma_nonzero_and_has_bit(aw: usize, bw: usize) -> (k: usize)
    requires (aw & bw) != 0usize
    ensures k < 64usize && bit_in_word(aw, k) && bit_in_word(bw, k)
{
    let x = aw & bw;
    assert((x >> 0usize) != 0usize) by (bit_vector) requires x != 0usize;
    let k = lemma_nonzero_has_bit(x, 0usize);
    assert(bit_in_word(aw, k) && bit_in_word(bw, k)) by (bit_vector)
        requires x == (aw & bw), k < 64usize, ((x >> k) & 1usize) == 1usize;
    k
}

proof fn lemma_nonzero_has_bit(x: usize, lo: usize) -> (k: usize)
    requires lo < 64usize, (x >> lo) != 0usize
    ensures lo <= k < 64usize, ((x >> k) & 1usize) == 1usize
    decreases 64 - lo
{
    if ((x >> lo) & 1usize) == 1usize {
        lo
    } else {
        assert(lo + 1usize < 64usize && (x >> (lo + 1usize)) != 0usize) by (bit_vector)
            requires lo < 64usize, (x >> lo) != 0usize, ((x >> lo) & 1usize) != 1usize;
        lemma_nonzero_has_bit(x, (lo + 1usize) as usize)
    }
}

} // verus!
