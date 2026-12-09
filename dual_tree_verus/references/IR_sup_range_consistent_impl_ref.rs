use vstd::prelude::*;
fn main() {}
verus! {

// ============================================================================
// TASK 2: IronKV Executable `sup_range_consistent_impl` under Interval Update Suppression [sup_lo, sup_hi)
// Derived from VeruSAGE-Bench `IR__delegation_map_v__impl4__range_consistent_impl.rs`
// Executable body, specs, and contracts are IMMUTABLE.
// ============================================================================

pub trait VerusClone: Sized {}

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

    pub fn eq_id(&self, other: &Self) -> (b: bool)
        ensures b == (self@ == other@)
    {
        if self.id.len() != other.id.len() {
            proof {
                assert(self.id@.len() != other.id@.len());
                assert(self@ != other@);
            }
            return false;
        }
        let n = self.id.len();
        let mut i: usize = 0;
        while i < n
            invariant
                n == self.id@.len(),
                n == other.id@.len(),
                0 <= i <= n,
                forall|j: int| 0 <= j < i ==> self.id@[j] == other.id@[j],
            decreases n - i,
        {
            if self.id[i] != other.id[i] {
                proof {
                    assert(self.id@[i as int] != other.id@[i as int]);
                    assert(self.id@ != other.id@);
                    assert(self@ != other@);
                }
                return false;
            }
            i = i + 1;
        }
        proof {
            assert(self.id@ =~= other.id@);
            assert(self@ == other@);
        }
        true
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

    pub const fn is_lt(self) -> (b: bool)
        ensures b == self.lt()
    {
        matches!(self, Ordering::Less)
    }

    pub const fn is_eq(self) -> (b: bool)
        ensures b == self.eq()
    {
        matches!(self, Ordering::Equal)
    }
}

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

    fn cmp(&self, other: &Self) -> (o: Ordering)
        ensures o == self.cmp_spec(*other);
}

pub open spec fn sorted<K: KeyTrait>(s: Seq<K>) -> bool {
    forall|i, j| #![auto] 0 <= i < j < s.len() ==> s[i].cmp_spec(s[j]).lt()
}

pub struct KeyIterator<K: KeyTrait + VerusClone> {
    pub k: Option<K>,
}

impl<K: KeyTrait + VerusClone> KeyIterator<K> {
    pub open spec fn new_spec(k: K) -> Self { KeyIterator { k: Some(k) } }
    pub open spec fn end_spec() -> Self { KeyIterator { k: None } }

    pub open spec fn lt_spec(self, other: Self) -> bool {
        (!self.k.is_None() && other.k.is_None()) || (!self.k.is_None() && !other.k.is_None()
            && self.k.get_Some_0().cmp_spec(other.k.get_Some_0()).lt())
    }

    pub open spec fn between(lhs: Self, ki: Self, rhs: Self) -> bool {
        !ki.lt_spec(lhs) && ki.lt_spec(rhs)
    }

    pub fn lt(&self, other: &Self) -> (b: bool)
        ensures b == self.lt_spec(*other)
    {
        match (&self.k, &other.k) {
            (Some(sk), None) => true,
            (Some(sk), Some(ok)) => sk.cmp(ok).is_lt(),
            _ => false,
        }
    }

    pub fn key_between(lhs: &Self, k: &K, rhs: &Self) -> (b: bool)
        ensures b == KeyIterator::between(*lhs, KeyIterator::new_spec(*k), *rhs)
    {
        let not_lt_lhs = match &lhs.k {
            None => false,
            Some(lk) => !k.cmp(lk).is_lt(),
        };
        not_lt_lhs && Self::key_lt_iter(k, rhs)
    }

    pub fn key_le_iter(k: &K, rhs: &Self) -> (b: bool)
        ensures b == (!rhs.lt_spec(KeyIterator::new_spec(*k)))
    {
        match &rhs.k {
            None => true,
            Some(rk) => !rk.cmp(k).is_lt(),
        }
    }

    pub fn key_lt_iter(k: &K, rhs: &Self) -> (b: bool)
        ensures b == KeyIterator::new_spec(*k).lt_spec(*rhs)
    {
        match &rhs.k {
            None => true,
            Some(rk) => k.cmp(rk).is_lt(),
        }
    }
}

pub struct StrictlyOrderedVec<K: KeyTrait> {
    pub v: Vec<K>,
}

impl<K: KeyTrait + VerusClone> StrictlyOrderedVec<K> {
    pub open spec fn view(self) -> Seq<K> { self.v@ }
    pub open spec fn valid(self) -> bool { sorted(self@) && self@.no_duplicates() }

    pub fn len(&self) -> (n: usize)
        ensures n == self@.len()
    {
        self.v.len()
    }

    pub fn index(&self, i: usize) -> (k: &K)
        requires i < self@.len()
        ensures *k == self@[i as int]
    {
        &self.v[i]
    }
}

#[verifier::reject_recursive_types(K)]
pub struct StrictlyOrderedMap<K: KeyTrait + VerusClone> {
    pub keys: StrictlyOrderedVec<K>,
    pub vals: Vec<ID>,
    pub m: Ghost<Map<K, ID>>,
}

impl<K: KeyTrait + VerusClone> StrictlyOrderedMap<K> {
    pub open spec fn view(self) -> Map<K, ID> { self.m@ }
    pub open spec fn map_valid(self) -> bool {
        &&& self.m@.dom().finite()
        &&& self.m@.dom() == self.keys@.to_set()
        &&& forall|i| 0 <= i < self.keys@.len() ==> #[trigger] (self.m@[self.keys@.index(i)]) == self.vals@.index(i)
    }
    pub open spec fn valid(self) -> bool {
        &&& self.keys.valid()
        &&& self.keys@.len() == self.vals.len()
        &&& self.map_valid()
    }
}

pub open spec fn key_suppressed<K: KeyTrait + VerusClone>(
    k: K,
    sup_lo: KeyIterator<K>,
    sup_hi: KeyIterator<K>,
) -> bool {
    KeyIterator::between(sup_lo, KeyIterator::new_spec(k), sup_hi)
}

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
    pub open spec fn view(self) -> Map<K, AbstractEndPoint> { self.m@ }

    pub open spec fn valid(self) -> bool {
        &&& self.lows.valid()
        &&& self.lows.keys@.len() > 0
        &&& self.lows.keys@[0] == K::zero_spec()
        &&& self.lows@.contains_key(K::zero_spec())
        &&& self@.dom().is_full()
    }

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
    proof fn lemma_active_unique(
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

    proof fn lemma_sup_owner_at_active(
        &self,
        sup_lo: KeyIterator<K>,
        sup_hi: KeyIterator<K>,
        q: K,
        idx: int,
    )
        requires
            self.valid(),
            is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, idx),
        ensures
            self.sup_owner(sup_lo, sup_hi, q) == self.lows.vals@[idx]@,
    {
        let c = choose|j: int| is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, j);
        self.lemma_active_unique(sup_lo, sup_hi, q, idx, c);
    }

    proof fn lemma_find_active_in_prefix(
        &self,
        sup_lo: KeyIterator<K>,
        sup_hi: KeyIterator<K>,
        q: K,
        bound: int,
    ) -> (res: int)
        requires
            self.valid(),
            !key_suppressed(K::zero_spec(), sup_lo, sup_hi),
            0 <= bound < self.lows.keys@.len(),
            forall|j: int| #![auto]
                bound < j < self.lows.keys@.len() && self.lows.keys@[j].cmp_spec(q).le()
                    ==> key_suppressed(self.lows.keys@[j], sup_lo, sup_hi),
        ensures
            0 <= res <= bound,
            is_active_owner_index(self.lows.keys@, sup_lo, sup_hi, q, res),
        decreases bound,
    {
        K::cmp_properties();
        if self.lows.keys@[bound].cmp_spec(q).le()
            && !key_suppressed(self.lows.keys@[bound], sup_lo, sup_hi)
        {
            bound
        } else {
            assert(bound > 0);
            self.lemma_find_active_in_prefix(sup_lo, sup_hi, q, bound - 1)
        }
    }
// <<< PROOF_HELPER_ZONE_END >>>

    /// IMMUTABLE EXECUTABLE TARGET: Scans stored keys skipping suppressed updates in [sup_lo, sup_hi),
    /// tracking the last unsuppressed owner carried into `lo` (handling bleed-through past `sup_hi`!)
    /// and checking every unsuppressed update inside `[lo, hi)`.
    pub fn sup_range_consistent_impl(
        &self,
        sup_lo: &KeyIterator<K>,
        sup_hi: &KeyIterator<K>,
        lo: &KeyIterator<K>,
        hi: &KeyIterator<K>,
        dst: &ID,
    ) -> (b: bool)
        requires
            self.valid(),
            !key_suppressed(K::zero_spec(), *sup_lo, *sup_hi),
        ensures
            b == self.sup_range_consistent(*sup_lo, *sup_hi, *lo, *hi, dst@),
    {
        if !lo.lt(hi) {
            proof {
                assert forall|k: K|
                    KeyIterator::between(*lo, KeyIterator::new_spec(k), *hi)
                        implies (#[trigger] self.sup_owner(*sup_lo, *sup_hi, k)) == dst@ by {
                    K::cmp_properties();
                };
            }
            return true;
        }
        let n = self.lows.keys.len();
        let mut cur_owner: usize = 0;
        let mut i: usize = 0;
        proof { K::cmp_properties(); }

        // Phase 1: scan all stored keys <= lo to compute the exact effective owner at `lo`
        // (skipping suppressed keys in [sup_lo, sup_hi), carrying pre-window owner through!)
        while i < n && KeyIterator::key_le_iter(self.lows.keys.index(i), lo)
// <<< LOOP_INV_1_START >>>
            invariant
                self.valid(),
                !key_suppressed(K::zero_spec(), *sup_lo, *sup_hi),
                n == self.lows.keys@.len(),
                0 <= i <= n,
                0 <= cur_owner < n,
                cur_owner == 0 || cur_owner < i,
                !key_suppressed(self.lows.keys@[cur_owner as int], *sup_lo, *sup_hi),
                !lo.lt_spec(KeyIterator::new_spec(self.lows.keys@[cur_owner as int])),
                forall|j: int| #![auto]
                    (cur_owner as int) < j < (i as int)
                        ==> key_suppressed(self.lows.keys@[j], *sup_lo, *sup_hi),
                forall|j: int| #![auto]
                    0 <= j < (i as int)
                        ==> !lo.lt_spec(KeyIterator::new_spec(self.lows.keys@[j])),
            decreases n - i,
// <<< LOOP_INV_1_END >>>
        {
            proof { K::cmp_properties(); }
            let k_i = self.lows.keys.index(i);
            if !KeyIterator::key_between(sup_lo, k_i, sup_hi) {
                cur_owner = i;
            }
            i = i + 1;
        }

        // Check if the owner active right at `lo` agrees with `dst`
        if !self.lows.vals[cur_owner].eq_id(dst) {
            proof {
                K::cmp_properties();
                assert(!lo.k.is_None());
                let k0 = lo.k.get_Some_0();
                assert(KeyIterator::between(*lo, KeyIterator::new_spec(k0), *hi));
                assert forall|j: int|
                    (cur_owner as int) < j < n && self.lows.keys@[j].cmp_spec(k0).le()
                        implies key_suppressed(self.lows.keys@[j], *sup_lo, *sup_hi) by {
                    if j >= (i as int) {
                        assert(lo.lt_spec(KeyIterator::new_spec(self.lows.keys@[i as int])));
                        if j > (i as int) {
                            assert(self.lows.keys@[i as int].cmp_spec(self.lows.keys@[j]).lt());
                        }
                        assert(k0.cmp_spec(self.lows.keys@[j]).lt());
                    }
                };
                assert(is_active_owner_index(self.lows.keys@, *sup_lo, *sup_hi, k0, cur_owner as int));
                self.lemma_sup_owner_at_active(*sup_lo, *sup_hi, k0, cur_owner as int);
                assert(self.sup_owner(*sup_lo, *sup_hi, k0) != dst@);
            }
            return false;
        }

        // Phase 2: scan all stored keys strictly in (lo, hi); every unsuppressed key must equal `dst`
        let ghost phase1_i: int = i as int;
        while i < n && KeyIterator::key_lt_iter(self.lows.keys.index(i), hi)
// <<< LOOP_INV_2_START >>>
            invariant
                self.valid(),
                !key_suppressed(K::zero_spec(), *sup_lo, *sup_hi),
                lo.lt_spec(*hi),
                n == self.lows.keys@.len(),
                0 <= phase1_i <= i <= n,
                0 <= cur_owner < n,
                !key_suppressed(self.lows.keys@[cur_owner as int], *sup_lo, *sup_hi),
                self.lows.vals@[cur_owner as int]@ == dst@,
                !lo.lt_spec(KeyIterator::new_spec(self.lows.keys@[cur_owner as int])),
                forall|j: int| #![auto]
                    (cur_owner as int) < j < phase1_i
                        ==> key_suppressed(self.lows.keys@[j], *sup_lo, *sup_hi),
                phase1_i < n ==> lo.lt_spec(KeyIterator::new_spec(self.lows.keys@[phase1_i])),
                forall|j: int| #![auto]
                    phase1_i <= j < (i as int) && !key_suppressed(self.lows.keys@[j], *sup_lo, *sup_hi)
                        ==> self.lows.vals@[j]@ == dst@,
                forall|j: int| #![auto]
                    phase1_i <= j < (i as int)
                        ==> KeyIterator::new_spec(self.lows.keys@[j]).lt_spec(*hi),
            decreases n - i,
// <<< LOOP_INV_2_END >>>
        {
            proof { K::cmp_properties(); }
            let k_i = self.lows.keys.index(i);
            if !KeyIterator::key_between(sup_lo, k_i, sup_hi) {
                if !self.lows.vals[i].eq_id(dst) {
                    proof {
                        K::cmp_properties();
                        let kw = self.lows.keys@[i as int];
                        assert(lo.lt_spec(KeyIterator::new_spec(self.lows.keys@[phase1_i])));
                        if (i as int) > phase1_i {
                            assert(self.lows.keys@[phase1_i].cmp_spec(kw).lt());
                        }
                        assert(KeyIterator::between(*lo, KeyIterator::new_spec(kw), *hi));
                        assert forall|j: int|
                            (i as int) < j < n && self.lows.keys@[j].cmp_spec(kw).le()
                                implies key_suppressed(self.lows.keys@[j], *sup_lo, *sup_hi) by {
                            assert(kw.cmp_spec(self.lows.keys@[j]).lt());
                        };
                        assert(is_active_owner_index(self.lows.keys@, *sup_lo, *sup_hi, kw, i as int));
                        self.lemma_sup_owner_at_active(*sup_lo, *sup_hi, kw, i as int);
                        assert(self.sup_owner(*sup_lo, *sup_hi, kw) != dst@);
                    }
                    return false;
                }
            }
            i = i + 1;
        }

        proof {
// <<< FINAL_PROOF_START >>>
            K::cmp_properties();
            assert forall|k: K|
                KeyIterator::between(*lo, KeyIterator::new_spec(k), *hi)
                    implies (#[trigger] self.sup_owner(*sup_lo, *sup_hi, k)) == dst@ by {
                // Any j >= i has keys[j] >= hi > k, so NOT keys[j] <= k
                assert forall|j: int|
                    (i as int) <= j < n implies !self.lows.keys@[j].cmp_spec(k).le() by {
                    assert(!KeyIterator::new_spec(self.lows.keys@[i as int]).lt_spec(*hi));
                    if j > (i as int) {
                        assert(self.lows.keys@[i as int].cmp_spec(self.lows.keys@[j]).lt());
                    }
                    assert(!hi.k.is_None());
                    assert(k.cmp_spec(hi.k.get_Some_0()).lt());
                    assert(hi.k.get_Some_0().cmp_spec(self.lows.keys@[j]).le());
                    assert(k.cmp_spec(self.lows.keys@[j]).lt());
                };
                let bound = if i == 0 { 0 } else { (i as int) - 1 };
                let idx = self.lemma_find_active_in_prefix(*sup_lo, *sup_hi, k, bound);
                self.lemma_sup_owner_at_active(*sup_lo, *sup_hi, k, idx);
                // Show idx >= cur_owner (since cur_owner <= lo <= k and unsuppressed!)
                assert(self.lows.keys@[cur_owner as int].cmp_spec(k).le());
                if idx < (cur_owner as int) {
                    assert(key_suppressed(self.lows.keys@[cur_owner as int], *sup_lo, *sup_hi));
                }
                assert(idx >= (cur_owner as int));
                if idx == (cur_owner as int) {
                    assert(self.lows.vals@[idx]@ == dst@);
                } else {
                    assert(idx >= phase1_i);
                    assert(idx < (i as int));
                    assert(self.lows.vals@[idx]@ == dst@);
                }
            };
// <<< FINAL_PROOF_END >>>
        }
        true
    }
}

} // verus!
