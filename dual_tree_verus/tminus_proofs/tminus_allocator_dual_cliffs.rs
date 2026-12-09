use vstd::prelude::*;
fn main() {}
verus! {

// ============================================================================
// ROUND 7B ALLOCATOR DUAL-CLIFF + COMPACT STATIC RULE PROOF (Verus --no-cheating!)
// Verifies BOTH genuine observation-loss cliffs on exact Source CommitMask semantics:
//   Cliff 1 (Lost Pre-Window Carry): m1=0x01F0 vs m2=0x01FF under [4,6) at q=6
//     - Identical (raw_bit(m, 6) == true, raw_change_at(m, 6) == false)
//     - Opposite revised outputs: sup_bit_rec(m1, 4, 6, 6) == false != sup_bit_rec(m2, 4, 6, 6) == true
//   Cliff 2 (Lost Post-Window Change Event): m1=0x01F0 vs m3=0x0040 under [4,6) at q=6
//     - Identical (raw_bit(m, 6) == true, pre-window carry sup_bit_rec(m, 4, 6, 3) == false)
//     - Opposite revised outputs: sup_bit_rec(m1, 4, 6, 6) == false != sup_bit_rec(m3, 4, 6, 6) == true
//   Compact Static Rule (for Strong_Static baseline):
//     For ALL 0 <= sup_lo <= sup_hi <= q < 512:
//       sup_bit_rec(m, sup_lo, sup_hi, q) ==
//         if exists|j| sup_hi <= j <= q && raw_change_at(m, j) { raw_bit(m, q) }
//         else if sup_lo == 0 { false } else { raw_bit(m, sup_lo - 1) }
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

pub open spec fn has_raw_change_in(mask: [u64; 8], lo: int, hi_incl: int) -> bool {
    exists|j: int| lo <= j <= hi_incl && raw_change_at(mask, j)
}

pub open spec fn pre_window_carry(mask: [u64; 8], sup_lo: int) -> bool {
    if sup_lo <= 0 { false } else { raw_bit(mask, sup_lo - 1) }
}

pub proof fn lemma_sup_before_window_eq_raw(mask: [u64; 8], sup_lo: int, sup_hi: int, q: int)
    requires
        0 <= sup_lo <= sup_hi <= 512,
        -1 <= q < sup_lo,
    ensures
        sup_bit_rec(mask, sup_lo, sup_hi, q) == (if q < 0 { false } else { raw_bit(mask, q) }),
    decreases q + 1
{
    if q < 0 {
    } else {
        lemma_sup_before_window_eq_raw(mask, sup_lo, sup_hi, q - 1);
    }
}

pub proof fn lemma_sup_inside_window_eq_pre_carry(mask: [u64; 8], sup_lo: int, sup_hi: int, q: int)
    requires
        0 <= sup_lo <= sup_hi <= 512,
        sup_lo - 1 <= q < sup_hi,
    ensures
        sup_bit_rec(mask, sup_lo, sup_hi, q) == pre_window_carry(mask, sup_lo),
    decreases q + 1
{
    if q < sup_lo {
        lemma_sup_before_window_eq_raw(mask, sup_lo, sup_hi, q);
    } else {
        lemma_sup_inside_window_eq_pre_carry(mask, sup_lo, sup_hi, q - 1);
    }
}

/// Compact Static Dual-Cliff Rule: characterizes `sup_bit_rec` for ALL valid `0 <= l <= h <= q < 512`!
pub proof fn lemma_allocator_compact_static_rule(mask: [u64; 8], sup_lo: int, sup_hi: int, q: int)
    requires
        0 <= sup_lo <= sup_hi <= q < 512,
    ensures
        sup_bit_rec(mask, sup_lo, sup_hi, q) == (
            if has_raw_change_in(mask, sup_hi, q) {
                raw_bit(mask, q)
            } else {
                pre_window_carry(mask, sup_lo)
            }
        ),
    decreases q - sup_hi + 1
{
    if q == sup_hi {
        lemma_sup_inside_window_eq_pre_carry(mask, sup_lo, sup_hi, sup_hi - 1);
        if raw_change_at(mask, q) {
            assert(sup_hi <= q <= q && raw_change_at(mask, q));
            assert(has_raw_change_in(mask, sup_hi, q));
        } else {
            assert(!has_raw_change_in(mask, sup_hi, q));
        }
    } else {
        lemma_allocator_compact_static_rule(mask, sup_lo, sup_hi, q - 1);
        if raw_change_at(mask, q) {
            assert(sup_hi <= q <= q && raw_change_at(mask, q));
            assert(has_raw_change_in(mask, sup_hi, q));
        } else {
            assert(raw_bit(mask, q) == raw_bit(mask, q - 1));
            if has_raw_change_in(mask, sup_hi, q - 1) {
                let j = choose|j: int| sup_hi <= j <= q - 1 && raw_change_at(mask, j);
                assert(sup_hi <= j <= q && raw_change_at(mask, j));
                assert(has_raw_change_in(mask, sup_hi, q));
            } else {
                assert(!has_raw_change_in(mask, sup_hi, q));
            }
        }
    }
}

/// Cliff 1: Refutes ANY decoder observing only `(raw_bit(m, 6), raw_change_at(m, 6))` (loses pre-window carry).
pub proof fn lemma_allocator_cliff1_lost_pre_carry(decoder: spec_fn(bool, bool) -> bool)
    ensures
        exists|m: [u64; 8]|
            decoder(raw_bit(m, 6), raw_change_at(m, 6)) != sup_bit_rec(m, 4, 6, 6),
{
    reveal_with_fuel(sup_bit_rec, 8);
    let m1: [u64; 8] = [0x01F0u64, 0, 0, 0, 0, 0, 0, 0];
    let m2: [u64; 8] = [0x01FFu64, 0, 0, 0, 0, 0, 0, 0];

    assert(!bit_in_word(0x01F0u64, 0u64)) by (bit_vector);
    assert(!bit_in_word(0x01F0u64, 1u64)) by (bit_vector);
    assert(!bit_in_word(0x01F0u64, 2u64)) by (bit_vector);
    assert(!bit_in_word(0x01F0u64, 3u64)) by (bit_vector);
    assert(bit_in_word(0x01F0u64, 4u64)) by (bit_vector);
    assert(bit_in_word(0x01F0u64, 5u64)) by (bit_vector);
    assert(bit_in_word(0x01F0u64, 6u64)) by (bit_vector);

    assert(bit_in_word(0x01FFu64, 0u64)) by (bit_vector);
    assert(bit_in_word(0x01FFu64, 1u64)) by (bit_vector);
    assert(bit_in_word(0x01FFu64, 2u64)) by (bit_vector);
    assert(bit_in_word(0x01FFu64, 3u64)) by (bit_vector);
    assert(bit_in_word(0x01FFu64, 4u64)) by (bit_vector);
    assert(bit_in_word(0x01FFu64, 5u64)) by (bit_vector);
    assert(bit_in_word(0x01FFu64, 6u64)) by (bit_vector);

    assert(raw_bit(m1, 6) == true && raw_change_at(m1, 6) == false);
    assert(raw_bit(m2, 6) == true && raw_change_at(m2, 6) == false);
    assert(sup_bit_rec(m1, 4, 6, 6) == false);
    assert(sup_bit_rec(m2, 4, 6, 6) == true);

    if decoder(true, false) == false {
        assert(decoder(raw_bit(m2, 6), raw_change_at(m2, 6)) != sup_bit_rec(m2, 4, 6, 6));
    } else {
        assert(decoder(raw_bit(m1, 6), raw_change_at(m1, 6)) != sup_bit_rec(m1, 4, 6, 6));
    }
}

/// Cliff 2: Refutes ANY decoder observing only `(raw_bit(m, 6), pre_window_carry(m, 4))` (loses post-window change event).
pub proof fn lemma_allocator_cliff2_lost_post_change(decoder: spec_fn(bool, bool) -> bool)
    ensures
        exists|m: [u64; 8]|
            decoder(raw_bit(m, 6), pre_window_carry(m, 4)) != sup_bit_rec(m, 4, 6, 6),
{
    reveal_with_fuel(sup_bit_rec, 8);
    let m1: [u64; 8] = [0x01F0u64, 0, 0, 0, 0, 0, 0, 0];
    let m3: [u64; 8] = [0x0040u64, 0, 0, 0, 0, 0, 0, 0]; // ONLY bit 6 set!

    assert(!bit_in_word(0x01F0u64, 0u64)) by (bit_vector);
    assert(!bit_in_word(0x01F0u64, 1u64)) by (bit_vector);
    assert(!bit_in_word(0x01F0u64, 2u64)) by (bit_vector);
    assert(!bit_in_word(0x01F0u64, 3u64)) by (bit_vector);
    assert(bit_in_word(0x01F0u64, 4u64)) by (bit_vector);
    assert(bit_in_word(0x01F0u64, 5u64)) by (bit_vector);
    assert(bit_in_word(0x01F0u64, 6u64)) by (bit_vector);

    assert(!bit_in_word(0x0040u64, 0u64)) by (bit_vector);
    assert(!bit_in_word(0x0040u64, 1u64)) by (bit_vector);
    assert(!bit_in_word(0x0040u64, 2u64)) by (bit_vector);
    assert(!bit_in_word(0x0040u64, 3u64)) by (bit_vector);
    assert(!bit_in_word(0x0040u64, 4u64)) by (bit_vector);
    assert(!bit_in_word(0x0040u64, 5u64)) by (bit_vector);
    assert(bit_in_word(0x0040u64, 6u64)) by (bit_vector);

    assert(raw_bit(m1, 6) == true && pre_window_carry(m1, 4) == false);
    assert(raw_bit(m3, 6) == true && pre_window_carry(m3, 4) == false);
    assert(sup_bit_rec(m1, 4, 6, 6) == false);
    assert(sup_bit_rec(m3, 4, 6, 6) == true);

    if decoder(true, false) == false {
        assert(decoder(raw_bit(m3, 6), pre_window_carry(m3, 4)) != sup_bit_rec(m3, 4, 6, 6));
    } else {
        assert(decoder(raw_bit(m1, 6), pre_window_carry(m1, 4)) != sup_bit_rec(m1, 4, 6, 6));
    }
}

} // verus!
