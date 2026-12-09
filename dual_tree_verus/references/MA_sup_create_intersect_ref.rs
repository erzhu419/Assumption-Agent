use vstd::prelude::*;
fn main() {}
verus! {

// ============================================================================
// TASK 4: Allocator CommitMask `sup_create_intersect` under Interval Change-Event Suppression [sup_lo, sup_hi)
// Derived from VeruSAGE-Bench `MA__commit_mask__impl__create_intersect.rs` (Verus --no-cheating clean!)
// ============================================================================

pub open spec fn bit_in_word(w: u64, b: u64) -> bool {
    b < 64 && ((w >> b) & 1u64) == 1u64
}

pub open spec fn raw_bit(mask: [u64; 8], idx: int) -> bool {
    0 <= idx < 512 && bit_in_word(mask[idx / 64], (idx % 64) as u64)
}

pub open spec fn raw_change_at(mask: [u64; 8], idx: int) -> bool {
    if idx == 0 {
        raw_bit(mask, 0)
    } else {
        0 < idx < 512 && raw_bit(mask, idx) != raw_bit(mask, idx - 1)
    }
}

pub open spec fn sup_bit_rec(mask: [u64; 8], sup_lo: int, sup_hi: int, q: int) -> bool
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
    pub mask: [u64; 8],
}

impl CommitMask {
    pub open spec fn view(&self) -> Set<int> {
        Set::new(|q: int| 0 <= q < 512 && raw_bit(self.mask, q))
    }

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
        let mut out_mask: [u64; 8] = [0u64; 8];
        proof {
            assert forall|b: u64| b < 64u64 implies !bit_in_word(0u64, b) by {
                assert(((0u64 >> b) & 1u64) != 1u64) by (bit_vector) requires b < 64u64;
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
            let b_idx: u64 = (q % 64) as u64;
            let rb: bool = ((self.mask[w_idx] >> b_idx) & 1u64) == 1u64;
            let prev_rb: bool = if q == 0 {
                false
            } else {
                let pw: usize = (q - 1) / 64;
                let pb: u64 = ((q - 1) % 64) as u64;
                ((self.mask[pw] >> pb) & 1u64) == 1u64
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
                let new_word: u64 = old_word | (1u64 << b_idx);
                proof {
                    assert(bit_in_word(new_word, b_idx)) by (bit_vector)
                        requires new_word == old_word | (1u64 << b_idx), b_idx < 64u64;
                    assert forall|ob: u64| ob < 64u64 && ob != b_idx implies
                        bit_in_word(new_word, ob) == bit_in_word(old_word, ob) by {
                        assert(((new_word >> ob) & 1u64) == ((old_word >> ob) & 1u64)) by (bit_vector)
                            requires new_word == old_word | (1u64 << b_idx), b_idx < 64u64, ob < 64u64, ob != b_idx;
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
                            let ob: u64 = (j % 64) as u64;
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
                            let ob: u64 = (j % 64) as u64;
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

    /// IMMUTABLE TARGET: Revised `create_intersect` computing pointwise intersection of suppressed operands!
    pub fn sup_create_intersect(&self, other: &CommitMask, sup_lo: usize, sup_hi: usize, res: &mut CommitMask)
        requires
            sup_lo <= sup_hi <= 512,
        ensures
            res@ == self.sup_view(sup_lo, sup_hi).intersect(other.sup_view(sup_lo, sup_hi)),
    {
        let a = self.materialize_sup(sup_lo, sup_hi);
        let b = other.materialize_sup(sup_lo, sup_hi);
        let mut i: usize = 0;
        while i < 8
// <<< INT_INV_START >>>
            invariant
                sup_lo <= sup_hi <= 512,
                0 <= i <= 8,
                forall|q: int| 0 <= q < 512 ==>
                    raw_bit(a.mask, q) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q),
                forall|q: int| 0 <= q < 512 ==>
                    raw_bit(b.mask, q) == sup_bit_rec(other.mask, sup_lo as int, sup_hi as int, q),
                forall|q: int| 0 <= q < (i as int) * 64 ==>
                    raw_bit(res.mask, q) == (sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q)
                        && sup_bit_rec(other.mask, sup_lo as int, sup_hi as int, q)),
            decreases 8 - i,
// <<< INT_INV_END >>>
        {
            let aw = a.mask[i];
            let bw = b.mask[i];
            let cw = aw & bw;
            let ghost pre_res = res.mask;
            res.mask.set(i, cw);
            proof {
                assert forall|q: int| 0 <= q < (i as int) * 64 implies
                    raw_bit(res.mask, q) == (sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q)
                        && sup_bit_rec(other.mask, sup_lo as int, sup_hi as int, q)) by {
                    assert(q / 64 != (i as int));
                    assert(res.mask[q / 64] == pre_res[q / 64]);
                    assert(raw_bit(res.mask, q) == raw_bit(pre_res, q));
                };
                assert forall|q: int| (i as int) * 64 <= q < ((i as int) + 1) * 64 implies
                    raw_bit(res.mask, q) == (sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q)
                        && sup_bit_rec(other.mask, sup_lo as int, sup_hi as int, q)) by {
                    let k: u64 = (q % 64) as u64;
                    assert(q / 64 == (i as int));
                    assert(raw_bit(a.mask, q) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q));
                    assert(raw_bit(b.mask, q) == sup_bit_rec(other.mask, sup_lo as int, sup_hi as int, q));
                    assert(bit_in_word(cw, k) == (bit_in_word(aw, k) && bit_in_word(bw, k))) by (bit_vector)
                        requires cw == (aw & bw), k < 64u64;
                };
            }
            i = i + 1;
        }
        proof {
            assert(res@ =~= self.sup_view(sup_lo, sup_hi).intersect(other.sup_view(sup_lo, sup_hi)));
        }
    }
}

} // verus!
