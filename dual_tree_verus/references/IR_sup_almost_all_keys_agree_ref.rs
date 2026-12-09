use vstd::prelude::*;
fn main() {}
verus! {

// ============================================================================
// IMMUTABLE SPEC & DATA STRUCTURE BASE (Derived from VeruSAGE-Bench IronKV)
// Private Semantic Revision: Interval Update Suppression [sup_lo, sup_hi)
// ============================================================================

pub struct AbstractEndPoint {
    pub id: Seq<u8>,
}

impl AbstractEndPoint {
    pub open spec fn valid_physical_address(self) -> bool {
        self.id.len() < 0x100000
    }
}

pub struct EndPoint {
    pub id: Vec<u8>,
}

impl EndPoint {
    pub open spec fn view(self) -> AbstractEndPoint {
        AbstractEndPoint { id: self.id@ }
    }
}

type ID = EndPoint;

pub enum Ordering {
    Less,
    Equal,
    Greater,
}

impl Ordering {
    pub open spec fn eq(self) -> bool { matches!(self, Ordering::Equal) }
    pub open spec fn ne(self) -> bool { !matches!(self, Ordering::Equal) }
    pub open spec fn lt(self) -> bool { matches!(self, Ordering::Less) }
    pub open spec fn gt(self) -> bool { matches!(self, Ordering::Greater) }
    pub open spec fn le(self) -> bool { !matches!(self, Ordering::Greater) }
}

pub trait VerusClone: Sized {}

pub trait KeyTrait: Sized {
    spec fn zero_spec() -> Self where Self: std::marker::Sized;
    spec fn cmp_spec(self, other: Self) -> Ordering;

    proof fn cmp_properties()
        ensures
            forall|a: Self, b: Self| #![auto] a == b <==> a.cmp_spec(b).eq(),
            forall|a: Self| #![auto] a.cmp_spec(a).eq(),
            forall|a: Self, b: Self| (#[trigger] a.cmp_spec(b)).eq() == b.cmp_spec(a).eq(),
            forall|a: Self, b: Self, c: Self| #[trigger]
                a.cmp_spec(b).eq() && #[trigger] b.cmp_spec(c).eq() ==> a.cmp_spec(c).eq(),
            forall|a: Self, b: Self| #[trigger] a.cmp_spec(b).lt() <==> b.cmp_spec(a).gt(),
            forall|a: Self, b: Self| #![auto]
                a.cmp_spec(b).ne() ==> a.cmp_spec(b).lt() || b.cmp_spec(a).lt(),
            forall|a: Self, b: Self, c: Self| #[trigger]
                a.cmp_spec(b).lt() && #[trigger] b.cmp_spec(c).lt() ==> a.cmp_spec(c).lt(),
            forall|a: Self, b: Self, c: Self| #[trigger]
                a.cmp_spec(b).lt() && #[trigger] b.cmp_spec(c).le() ==> a.cmp_spec(c).lt(),
            forall|a: Self, b: Self, c: Self| #[trigger]
                a.cmp_spec(b).le() && #[trigger] b.cmp_spec(c).lt() ==> a.cmp_spec(c).lt(),
            forall|a: Self| #![auto] Self::zero_spec().cmp_spec(a).le(),
    ;
}

pub open spec fn sorted<K: KeyTrait>(s: Seq<K>) -> bool {
    forall|i, j| #![auto] 0 <= i < j < s.len() ==> s[i].cmp_spec(s[j]).lt()
}

pub struct KeyIterator<K: KeyTrait + VerusClone> {
    pub k: Option<K>,
}

impl<K: KeyTrait + VerusClone> KeyIterator<K> {
    pub open spec fn new_spec(k: K) -> Self {
        KeyIterator { k: Some(k) }
    }

    pub open spec fn end_spec() -> Self {
        KeyIterator { k: None }
    }

    pub open spec fn lt_spec(self, other: Self) -> bool {
        (!self.k.is_None() && other.k.is_None()) || (!self.k.is_None() && !other.k.is_None()
            && self.k.get_Some_0().cmp_spec(other.k.get_Some_0()).lt())
    }

    pub open spec fn geq_spec(self, other: Self) -> bool {
        !self.lt_spec(other)
    }

    pub open spec fn between(lhs: Self, ki: Self, rhs: Self) -> bool {
        !ki.lt_spec(lhs) && ki.lt_spec(rhs)
    }
}

pub struct StrictlyOrderedVec<K: KeyTrait> {
    pub v: Vec<K>,
}

impl<K: KeyTrait + VerusClone> StrictlyOrderedVec<K> {
    pub open spec fn view(self) -> Seq<K> {
        self.v@
    }

    pub open spec fn valid(self) -> bool {
        sorted(self@) && self@.no_duplicates()
    }
}

#[verifier::reject_recursive_types(K)]
pub struct StrictlyOrderedMap<K: KeyTrait + VerusClone> {
    pub keys: StrictlyOrderedVec<K>,
    pub vals: Vec<ID>,
    pub m: Ghost<Map<K, ID>>,
}

impl<K: KeyTrait + VerusClone> StrictlyOrderedMap<K> {
    pub open spec fn view(self) -> Map<K, ID> {
        self.m@
    }

    pub open spec fn map_valid(self) -> bool {
        &&& self.m@.dom().finite()
        &&& self.m@.dom() == self.keys@.to_set()
        &&& forall|i|
            0 <= i < self.keys@.len() ==> #[trigger] (self.m@[self.keys@.index(i)])
                == self.vals@.index(i)
    }

    pub open spec fn valid(self) -> bool {
        &&& self.keys.valid()
        &&& self.keys@.len() == self.vals.len()
        &&& self.map_valid()
    }
}

// ============================================================================
// INTERVAL UPDATE SUPPRESSION SEMANTICS: Suppress stored assignments in [sup_lo, sup_hi)
// ============================================================================

pub open spec fn key_suppressed<K: KeyTrait + VerusClone>(
    k: K,
    sup_lo: KeyIterator<K>,
    sup_hi: KeyIterator<K>,
) -> bool {
    KeyIterator::between(sup_lo, KeyIterator::new_spec(k), sup_hi)
}

/// True iff index `idx` is the greatest stored key <= `q` that is NOT suppressed in [sup_lo, sup_hi).
pub open spec fn is_active_owner_index<K: KeyTrait + VerusClone>(
    keys: Seq<K>,
    sup_lo: KeyIterator<K>,
    sup_hi: KeyIterator<K>,
    q: K,
    idx: int,
) -> bool {
    &&& 0 <= idx < keys.len()
    &&& keys[idx].cmp_spec(q).le()
    &&& !key_suppressed(keys[idx], sup_lo, sup_hi)
    &&& forall|j: int| #![auto]
        idx < j < keys.len() && keys[j].cmp_spec(q).le() ==> key_suppressed(keys[j], sup_lo, sup_hi)
}

#[verifier::reject_recursive_types(K)]
pub struct DelegationMap<K: KeyTrait + VerusClone> {
    pub lows: StrictlyOrderedMap<K>,
    pub m: Ghost<Map<K, AbstractEndPoint>>,
}

impl<K: KeyTrait + VerusClone> DelegationMap<K> {
    pub open spec fn view(self) -> Map<K, AbstractEndPoint> {
        self.m@
    }

    pub open spec fn valid(self) -> bool {
        &&& self.lows.valid()
        &&& self.lows.keys@.len() > 0
        &&& self.lows.keys@[0] == K::zero_spec()
        &&& self.lows@.contains_key(K::zero_spec())
        &&& self@.dom().is_full()
    }

    /// Revised owner of key `q` under interval update suppression [sup_lo, sup_hi):
    /// value of the last unsuppressed stored key <= q, or sentinel vals[0]@ if none exists.
    pub open spec fn sup_owner(
        self,
        sup_lo: KeyIterator<K>,
        sup_hi: KeyIterator<K>,
        q: K,
    ) -> AbstractEndPoint {
        if exists|idx: int| is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, idx) {
            let idx = choose|idx: int| is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, idx);
            self.lows.vals@[idx]@
        } else {
            self.lows.vals@[0]@
        }
    }

    pub open spec fn sup_range_consistent(
        self,
        sup_lo: KeyIterator<K>,
        sup_hi: KeyIterator<K>,
        lo: KeyIterator<K>,
        hi: KeyIterator<K>,
        dst: AbstractEndPoint,
    ) -> bool {
        forall|k: K|
            KeyIterator::between(lo, KeyIterator::new_spec(k), hi)
                ==> (#[trigger] self.sup_owner(sup_lo, sup_hi, k)) == dst
    }

// <<< PROOF_HELPER_ZONE_START >>>
    proof fn lemma_active_index_unique(
        &self,
        sup_lo: KeyIterator<K>,
        sup_hi: KeyIterator<K>,
        q: K,
        i1: int,
        i2: int,
    )
        requires
            self.valid(),
            is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, i1),
            is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, i2),
        ensures
            i1 == i2,
    {
        if i1 < i2 {
            assert(key_suppressed(self.lows.keys@[i2], sup_lo, sup_hi));
        } else if i2 < i1 {
            assert(key_suppressed(self.lows.keys@[i1], sup_lo, sup_hi));
        }
    }

    proof fn lemma_find_active_index_before(
        &self,
        sup_lo: KeyIterator<K>,
        sup_hi: KeyIterator<K>,
        q: K,
        bound: int,
        seed: int,
    ) -> (res: int)
        requires
            self.valid(),
            0 <= seed <= bound < self.lows.keys@.len(),
            self.lows.keys@[seed].cmp_spec(q).le(),
            !key_suppressed(self.lows.keys@[seed], sup_lo, sup_hi),
            forall|j: int| #![auto]
                bound < j < self.lows.keys@.len() ==> !self.lows.keys@[j].cmp_spec(q).le(),
        ensures
            seed <= res <= bound,
            is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, res),
        decreases bound - seed,
    {
        if bound == seed {
            seed
        } else if self.lows.keys@[bound].cmp_spec(q).le()
            && !key_suppressed(self.lows.keys@[bound], sup_lo, sup_hi)
        {
            bound
        } else {
            // Check if bound is <= q and suppressed, or > q; either way, active index <= bound - 1
            let r = self.lemma_find_active_index_before_aux(sup_lo, sup_hi, q, bound, seed);
            r
        }
    }

    proof fn lemma_find_active_index_before_aux(
        &self,
        sup_lo: KeyIterator<K>,
        sup_hi: KeyIterator<K>,
        q: K,
        bound: int,
        seed: int,
    ) -> (res: int)
        requires
            self.valid(),
            0 <= seed <= bound < self.lows.keys@.len(),
            self.lows.keys@[seed].cmp_spec(q).le(),
            !key_suppressed(self.lows.keys@[seed], sup_lo, sup_hi),
            forall|j: int| #![auto]
                bound < j < self.lows.keys@.len() && self.lows.keys@[j].cmp_spec(q).le()
                    ==> key_suppressed(self.lows.keys@[j], sup_lo, sup_hi),
        ensures
            seed <= res <= bound,
            is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, res),
        decreases bound - seed,
    {
        if self.lows.keys@[bound].cmp_spec(q).le()
            && !key_suppressed(self.lows.keys@[bound], sup_lo, sup_hi)
        {
            bound
        } else {
            assert(seed < bound);
            self.lemma_find_active_index_before_aux(sup_lo, sup_hi, q, bound - 1, seed)
        }
    }
// <<< PROOF_HELPER_ZONE_END >>>

    // IMMUTABLE TARGET OBLIGATION: IR_sup_almost_all_keys_agree
    pub proof fn sup_almost_all_keys_agree(
        &self,
        sup_lo: KeyIterator<K>,
        sup_hi: KeyIterator<K>,
        lo: usize,
        hi: usize,
        pre_idx: usize,
        id: &ID,
    )
        requires
            self.valid(),
            0 <= pre_idx <= lo <= hi < self.lows.keys@.len(),
            !key_suppressed(self.lows.keys@[pre_idx as int], sup_lo, sup_hi),
            self.lows.vals@[pre_idx as int]@ == id@,
            forall|j: int| #![auto]
                (pre_idx as int) < j < (lo as int)
                    ==> key_suppressed(self.lows.keys@[j], sup_lo, sup_hi),
            forall|i: int| #![auto]
                (lo as int) <= i < (hi as int) && !key_suppressed(self.lows.keys@[i], sup_lo, sup_hi)
                    ==> self.lows.vals@[i]@ == id@,
        ensures
            self.sup_range_consistent(
                sup_lo,
                sup_hi,
                KeyIterator::new_spec(self.lows.keys@[lo as int]),
                KeyIterator::new_spec(self.lows.keys@[hi as int]),
                id@,
            ),
    {
// <<< TARGET_PROOF_BODY_START >>>
        K::cmp_properties();
        assert forall|k: K|
            KeyIterator::between(
                KeyIterator::new_spec(self.lows.keys@[lo as int]),
                KeyIterator::new_spec(k),
                KeyIterator::new_spec(self.lows.keys@[hi as int]),
            ) implies (#[trigger] self.sup_owner(sup_lo, sup_hi, k)) == id@ by {
            // k >= keys[lo] and k < keys[hi]
            assert(!k.cmp_spec(self.lows.keys@[lo as int]).lt());
            assert(self.lows.keys@[lo as int].cmp_spec(k).le());
            assert(k.cmp_spec(self.lows.keys@[hi as int]).lt());

            // Pre_idx <= lo ==> keys[pre_idx] <= keys[lo] <= k
            if (pre_idx as int) < (lo as int) {
                assert(self.lows.keys@[pre_idx as int].cmp_spec(self.lows.keys@[lo as int]).lt());
            }
            assert(self.lows.keys@[pre_idx as int].cmp_spec(k).le());

            // Any j >= hi has keys[j] >= keys[hi] > k, so NOT keys[j] <= k
            assert forall|j: int|
                (hi as int) <= j < self.lows.keys@.len() implies !self.lows.keys@[j].cmp_spec(k).le() by {
                if j > (hi as int) {
                    assert(self.lows.keys@[hi as int].cmp_spec(self.lows.keys@[j]).lt());
                    assert(k.cmp_spec(self.lows.keys@[j]).lt());
                } else {
                    assert(j == (hi as int));
                    assert(k.cmp_spec(self.lows.keys@[j]).lt());
                }
            };

            if lo == hi {
                assert(false);
            } else {
                let bound = (hi as int) - 1;
                let idx = self.lemma_find_active_index_before_aux(sup_lo, sup_hi, k, bound, pre_idx as int);
                let chosen = choose|c: int| is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, k, c);
                self.lemma_active_index_unique(sup_lo, sup_hi, k, idx, chosen);
                assert(chosen == idx);
                if idx == (pre_idx as int) {
                    assert(self.lows.vals@[idx]@ == id@);
                } else {
                    // idx > pre_idx and unsuppressed ==> idx >= lo (since (pre_idx, lo) are all suppressed!)
                    assert(idx >= (lo as int));
                    assert(idx < (hi as int));
                    assert(self.lows.vals@[idx]@ == id@);
                }
            }
        };
// <<< TARGET_PROOF_BODY_END >>>
    }
}

} // verus!
