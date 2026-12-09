use vstd::prelude::*;
fn main() {}
verus! {

// ============================================================================
// ALLOCATOR DENSE-BITMAP T- UNIVERSAL LOST-INFORMATION CLIFF PROOF (Verus-Checked!)
// Proves on 512-bit CommitMask change-event suppression [sup_lo, sup_hi):
//   Raw bits: 0..3 = 0, 4..8 = 1, 9..511 = 0  (word 0 = 0x0000_0000_0000_01F0)
//   Under suppression [4, 6):
//     - raw_bit(m1, 6) == true, AND on m2 (all 1s on 0..8, word 0 = 0x01FF): raw_bit(m2, 6) == true
//     - Yet sup_bit_rec(m1, 4, 6, 6) == false while sup_bit_rec(m2, 4, 6, 6) == true!
//   Therefore NO decoder f(raw_bit(m, 6)) -> bool can match sup_bit_rec(m, 4, 6, 6) across all masks!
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

pub proof fn lemma_allocator_universal_lost_info_cliff(decoder: spec_fn(bool) -> bool)
    ensures
        exists|m: [usize; 8]|
            decoder(raw_bit(m, 6)) != sup_bit_rec(m, 4, 6, 6),
{
    reveal_with_fuel(sup_bit_rec, 8);
    let m1: [usize; 8] = [0x01F0usize, 0, 0, 0, 0, 0, 0, 0]; // bits 4,5,6,7,8 set; bits 0..3 clear
    let m2: [usize; 8] = [0x01FFusize, 0, 0, 0, 0, 0, 0, 0]; // bits 0..8 all set

    assert(!bit_in_word(0x01F0usize, 0usize)) by (bit_vector);
    assert(!bit_in_word(0x01F0usize, 1usize)) by (bit_vector);
    assert(!bit_in_word(0x01F0usize, 2usize)) by (bit_vector);
    assert(!bit_in_word(0x01F0usize, 3usize)) by (bit_vector);
    assert(bit_in_word(0x01F0usize, 4usize)) by (bit_vector);
    assert(bit_in_word(0x01F0usize, 5usize)) by (bit_vector);
    assert(bit_in_word(0x01F0usize, 6usize)) by (bit_vector);

    assert(bit_in_word(0x01FFusize, 0usize)) by (bit_vector);
    assert(bit_in_word(0x01FFusize, 1usize)) by (bit_vector);
    assert(bit_in_word(0x01FFusize, 2usize)) by (bit_vector);
    assert(bit_in_word(0x01FFusize, 3usize)) by (bit_vector);
    assert(bit_in_word(0x01FFusize, 4usize)) by (bit_vector);
    assert(bit_in_word(0x01FFusize, 5usize)) by (bit_vector);
    assert(bit_in_word(0x01FFusize, 6usize)) by (bit_vector);

    assert(raw_bit(m1, 6) == true);
    assert(raw_bit(m2, 6) == true);
    assert(sup_bit_rec(m1, 4, 6, 6) == false);
    assert(sup_bit_rec(m2, 4, 6, 6) == true);

    if decoder(true) == false {
        assert(decoder(raw_bit(m2, 6)) != sup_bit_rec(m2, 4, 6, 6));
    } else {
        assert(decoder(raw_bit(m1, 6)) != sup_bit_rec(m1, 4, 6, 6));
    }
}

} // verus!
