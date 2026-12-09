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

// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>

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
// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>
    }
}

} // verus!
