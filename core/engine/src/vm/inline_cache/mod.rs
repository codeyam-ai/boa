use arrayvec::ArrayVec;
use itertools::Itertools;
use std::{
    cell::Cell,
    fmt,
    hash::{Hash, Hasher},
};

use boa_gc::GcRefCell;
use boa_macros::{Finalize, Trace};

use crate::{
    JsString,
    object::{
        internal_methods::ORDINARY_INTERNAL_METHODS,
        shape::{
            Shape, WeakShape,
            slot::{Slot, SlotAttributes},
        },
    },
};

/// The current shape of `shape`'s prototype, if it has one.
fn prototype_shape_of(shape: &Shape) -> Option<Shape> {
    shape
        .prototype()
        .map(|prototype| prototype.borrow().shape().clone())
}

/// Maximum prototype-chain depth cached for property reads in inline caches.
pub(crate) const PROTO_IC_MAX_DEPTH: usize = 4;

/// Walks an ordinary object's prototype chain up to [`PROTO_IC_MAX_DEPTH`] hops to locate the
/// prototype holding `key`. Returns `Some((proto_shapes, slot))` when `object` does not own
/// `key`, every hop uses ordinary property/prototype lookup, and `key` is found on a prototype.
#[inline]
pub(crate) fn collect_holder_proto_chain(
    object: &crate::JsObject,
    key: &crate::property::PropertyKey,
) -> Option<(ArrayVec<Shape, PROTO_IC_MAX_DEPTH>, Slot)> {
    if !has_ordinary_proto_lookup(object) {
        return None;
    }
    let mut cur_proto = {
        let borrowed = object.borrow();
        if borrowed.shape().lookup(key).is_some() {
            return None;
        }
        borrowed.shape().prototype()
    };
    let mut shapes = ArrayVec::new();
    while let Some(proto) = cur_proto {
        if !has_ordinary_proto_lookup(&proto) {
            return None;
        }
        let borrowed = proto.borrow();
        let proto_shape = borrowed.shape();
        if shapes.try_push(proto_shape.clone()).is_err() {
            return None;
        }
        if let Some(mut slot) = proto_shape.lookup(key) {
            slot.attributes |= SlotAttributes::PROTOTYPE | SlotAttributes::FOUND;
            return Some((shapes, slot));
        }
        cur_proto = proto_shape.prototype();
    }
    None
}

/// Validates `depth` (1..=4) prototype hops starting from `shape` against `expected_addrs`,
/// and invokes `f` with a borrowed reference to `storage[slot_index]` on the target prototype.
#[inline]
fn with_proto_chain_slot<R>(
    shape: &Shape,
    depth: u8,
    expected_addrs: &[usize; PROTO_IC_MAX_DEPTH],
    slot_index: usize,
    f: impl FnOnce(&crate::JsValue) -> R,
) -> Option<R> {
    match depth {
        1 => shape.with_prototype(|proto| {
            let proto = proto?.borrow();
            if proto.shape().to_addr_usize() != expected_addrs[0] {
                return None;
            }
            Some(f(&proto.properties().storage[slot_index]))
        }),
        2 => shape.with_prototype(|p1| {
            let p1 = p1?.borrow();
            let s1 = p1.shape();
            if s1.to_addr_usize() != expected_addrs[0] {
                return None;
            }
            s1.with_prototype(|p2| {
                let p2 = p2?.borrow();
                if p2.shape().to_addr_usize() != expected_addrs[1] {
                    return None;
                }
                Some(f(&p2.properties().storage[slot_index]))
            })
        }),
        3 => shape.with_prototype(|p1| {
            let p1 = p1?.borrow();
            let s1 = p1.shape();
            if s1.to_addr_usize() != expected_addrs[0] {
                return None;
            }
            s1.with_prototype(|p2| {
                let p2 = p2?.borrow();
                let s2 = p2.shape();
                if s2.to_addr_usize() != expected_addrs[1] {
                    return None;
                }
                s2.with_prototype(|p3| {
                    let p3 = p3?.borrow();
                    if p3.shape().to_addr_usize() != expected_addrs[2] {
                        return None;
                    }
                    Some(f(&p3.properties().storage[slot_index]))
                })
            })
        }),
        4 => shape.with_prototype(|p1| {
            let p1 = p1?.borrow();
            let s1 = p1.shape();
            if s1.to_addr_usize() != expected_addrs[0] {
                return None;
            }
            s1.with_prototype(|p2| {
                let p2 = p2?.borrow();
                let s2 = p2.shape();
                if s2.to_addr_usize() != expected_addrs[1] {
                    return None;
                }
                s2.with_prototype(|p3| {
                    let p3 = p3?.borrow();
                    let s3 = p3.shape();
                    if s3.to_addr_usize() != expected_addrs[2] {
                        return None;
                    }
                    s3.with_prototype(|p4| {
                        let p4 = p4?.borrow();
                        if p4.shape().to_addr_usize() != expected_addrs[3] {
                            return None;
                        }
                        Some(f(&p4.properties().storage[slot_index]))
                    })
                })
            })
        }),
        _ => None,
    }
}

/// Validates `depth` (1..=4) prototype hops starting from `shape` against `expected_addrs`.
#[inline]
fn validate_proto_chain_addrs(
    shape: &Shape,
    depth: u8,
    expected_addrs: &[usize; PROTO_IC_MAX_DEPTH],
) -> bool {
    fn check(shape: &Shape, expected: &[usize]) -> bool {
        match expected {
            [] => true,
            &[addr, ref rest @ ..] => shape.with_prototype(|proto| {
                let Some(proto) = proto else {
                    return false;
                };
                let borrowed = proto.borrow();
                let s = borrowed.shape();
                if s.to_addr_usize() != addr {
                    return false;
                }
                check(s, rest)
            }),
        }
    }
    let d = depth as usize;
    d <= PROTO_IC_MAX_DEPTH && check(shape, &expected_addrs[..d])
}

#[cfg(test)]
mod tests;

pub(crate) const PIC_CAPACITY: usize = 8;

/// Number of entries in the direct-mapped megamorphic inline-cache table.
const MEGAMORPHIC_CACHE_SIZE: usize = 4096;
const MEGAMORPHIC_CACHE_MASK: usize = MEGAMORPHIC_CACHE_SIZE - 1;

#[inline]
fn hash_js_string(s: &JsString) -> u64 {
    let mut hasher = rustc_hash::FxHasher::default();
    s.hash(&mut hasher);
    hasher.finish()
}

#[inline]
fn megamorphic_index(shape_addr: usize, name_hash: u64, is_set: bool) -> usize {
    let mixed = ((shape_addr >> 3) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ name_hash
        ^ u64::from(is_set);
    ((mixed ^ (mixed >> 16)) as usize) & MEGAMORPHIC_CACHE_MASK
}

#[derive(Clone, Debug)]
struct MegamorphicEntry {
    epoch: u64,
    shape_addr: usize,
    proto_depth: u8,
    proto_shape_addrs: [usize; PROTO_IC_MAX_DEPTH],
    name_hash: u64,
    name: JsString,
    slot: Slot,
    is_set: bool,
}

impl MegamorphicEntry {
    fn empty() -> Self {
        Self {
            epoch: 0,
            shape_addr: 0,
            proto_depth: 0,
            proto_shape_addrs: [0; PROTO_IC_MAX_DEPTH],
            name_hash: 0,
            name: JsString::default(),
            slot: Slot::new(),
            is_set: false,
        }
    }
}

/// Per-VM 4K-entry direct-mapped megamorphic inline-cache table.
///
/// Stores no GC pointers — soundness against freed/reused shape addresses and
/// in-place `UniqueShape` mutations is guaranteed by `epoch == boa_gc::collection_epoch()`.
#[derive(Debug, Default)]
pub(crate) struct MegamorphicCache {
    entries: Option<Box<[MegamorphicEntry]>>,
}

impl MegamorphicCache {
    #[inline]
    pub(crate) fn get<const IS_SET: bool>(
        &self,
        shape: &Shape,
        name: &JsString,
        name_hash: u64,
    ) -> Option<Slot> {
        let table = self.entries.as_deref()?;
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let idx = megamorphic_index(shape_addr, name_hash, IS_SET);
        // SAFETY: `table` always has length `MEGAMORPHIC_CACHE_SIZE` and `idx < MEGAMORPHIC_CACHE_SIZE`.
        let entry = &table[idx];
        if entry.shape_addr != shape_addr
            || entry.epoch != epoch
            || entry.is_set != IS_SET
            || entry.name_hash != name_hash
            || entry.name != *name
        {
            return None;
        }
        if entry.proto_depth > 0 {
            if IS_SET && entry.proto_depth > 1 {
                return None;
            }
            if !validate_proto_chain_addrs(shape, entry.proto_depth, &entry.proto_shape_addrs) {
                return None;
            }
        }
        Some(entry.slot)
    }

    #[inline]
    pub(crate) fn get_value(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        name: &JsString,
        name_hash: u64,
    ) -> Option<(Slot, crate::JsValue)> {
        let table = self.entries.as_deref()?;
        let shape = object.shape();
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let idx = megamorphic_index(shape_addr, name_hash, false);
        let entry = &table[idx];
        if entry.shape_addr != shape_addr
            || entry.epoch != epoch
            || entry.is_set
            || entry.name_hash != name_hash
            || entry.name != *name
        {
            return None;
        }
        if entry.proto_depth == 0 {
            return Some((
                entry.slot,
                object.properties().storage[entry.slot.index as usize].clone(),
            ));
        }
        let val = with_proto_chain_slot(
            shape,
            entry.proto_depth,
            &entry.proto_shape_addrs,
            entry.slot.index as usize,
            Clone::clone,
        )?;
        Some((entry.slot, val))
    }

    #[inline]
    pub(crate) fn set<const IS_SET: bool>(
        &mut self,
        shape: &Shape,
        name: &JsString,
        name_hash: u64,
        slot: Slot,
    ) {
        let mut proto_shape_addrs = [0; PROTO_IC_MAX_DEPTH];
        let proto_depth = if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
            let Some(prototype_shape) = prototype_shape_of(shape) else {
                return;
            };
            proto_shape_addrs[0] = prototype_shape.to_addr_usize();
            1
        } else {
            0
        };
        self.set_raw::<IS_SET>(shape, proto_depth, proto_shape_addrs, name, name_hash, slot);
    }

    #[inline]
    pub(crate) fn set_proto_chain(
        &mut self,
        shape: &Shape,
        proto_shapes: &[Shape],
        name: &JsString,
        name_hash: u64,
        slot: Slot,
    ) {
        if proto_shapes.is_empty() || proto_shapes.len() > PROTO_IC_MAX_DEPTH {
            return;
        }
        let mut proto_shape_addrs = [0; PROTO_IC_MAX_DEPTH];
        for (i, s) in proto_shapes.iter().enumerate() {
            proto_shape_addrs[i] = s.to_addr_usize();
        }
        self.set_raw::<false>(
            shape,
            proto_shapes.len() as u8,
            proto_shape_addrs,
            name,
            name_hash,
            slot,
        );
    }

    #[inline]
    fn set_raw<const IS_SET: bool>(
        &mut self,
        shape: &Shape,
        proto_depth: u8,
        proto_shape_addrs: [usize; PROTO_IC_MAX_DEPTH],
        name: &JsString,
        name_hash: u64,
        slot: Slot,
    ) {
        let table = self.entries.get_or_insert_with(|| {
            vec![MegamorphicEntry::empty(); MEGAMORPHIC_CACHE_SIZE].into_boxed_slice()
        });
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let idx = megamorphic_index(shape_addr, name_hash, IS_SET);
        let entry = &mut table[idx];
        entry.epoch = epoch;
        entry.shape_addr = shape_addr;
        entry.proto_depth = proto_depth;
        entry.proto_shape_addrs = proto_shape_addrs;
        entry.name_hash = name_hash;
        entry.name = name.clone();
        entry.slot = slot;
        entry.is_set = IS_SET;
    }
}

/// A cached shape-to-slot mapping for a polymorphic inline cache.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct CacheEntry {
    /// A weak reference is kept to the shape to avoid the shape preventing deallocation.
    pub(crate) shape: WeakShape,
    /// The address of [`Self::shape`] when the entry was recorded. A hit compares
    /// addresses, and only then checks the weak shape is still alive, so a lookup
    /// never takes (and releases) a reference to the shape.
    #[unsafe_ignore_trace]
    pub(crate) shape_addr: usize,
    #[unsafe_ignore_trace]
    pub(crate) slot: Slot,
    /// Prototype-chain shapes for prototype hits (`proto_depth` in `1..=PROTO_IC_MAX_DEPTH`).
    pub(crate) proto_shapes: ArrayVec<WeakShape, PROTO_IC_MAX_DEPTH>,
    /// Number of prototype hops (0 = own property, 1..=4 = prototype chain depth).
    #[unsafe_ignore_trace]
    pub(crate) proto_depth: u8,
    /// The addresses of [`Self::proto_shapes`] when the entry was recorded (`proto_shape_addrs[0]` is 0 for own).
    #[unsafe_ignore_trace]
    pub(crate) proto_shape_addrs: [usize; PROTO_IC_MAX_DEPTH],
    /// Legacy alias for hop-0 prototype shape address (0 for own properties), used by tests.
    #[cfg(test)]
    #[unsafe_ignore_trace]
    pub(crate) prototype_shape_addr: usize,
    /// Collection epoch at which this entry's weak shapes were verified live.
    #[unsafe_ignore_trace]
    pub(crate) epoch: u64,
}

impl CacheEntry {
    /// Whether this entry was recorded for `shape`, the live shape at `shape_addr`.
    ///
    /// A live allocation has a unique address, so an entry whose shape is still alive
    /// and was recorded at the same address is the same shape. When `epoch == collection_epoch()`,
    /// no shape has been freed since recording so we avoid chasing the `WeakShape` ephemeron.
    #[inline]
    fn is_for(&self, shape_addr: usize, epoch: u64) -> bool {
        self.shape_addr == shape_addr && (self.epoch == epoch || self.shape.is_alive())
    }

    /// Whether this is a prototype entry whose prototype chain no longer matches the shapes
    /// recorded when the entry was created.
    #[inline]
    fn is_prototype_stale(&self, shape: &Shape, epoch: u64) -> bool {
        if self.proto_depth == 0 {
            return false;
        }
        if self.epoch != epoch && self.proto_shapes.iter().any(|cached| !cached.is_alive()) {
            return true;
        }
        !validate_proto_chain_addrs(shape, self.proto_depth, &self.proto_shape_addrs)
    }
}

/// Maximum prototype-chain depth cached for add-property shape transitions.
const TRANSITION_PROTO_MAX_DEPTH: usize = 4;

/// Returns `true` if `obj` uses ordinary property lookup and prototype traversal.
#[inline]
pub(crate) fn has_ordinary_proto_lookup(obj: &crate::JsObject) -> bool {
    let vt = obj.vtable();
    std::ptr::fn_addr_eq(
        vt.__get_own_property__,
        ORDINARY_INTERNAL_METHODS.__get_own_property__,
    ) && std::ptr::fn_addr_eq(
        vt.__get_prototype_of__,
        ORDINARY_INTERNAL_METHODS.__get_prototype_of__,
    )
}

/// Returns `true` if `obj` uses ordinary `[[Set]]` + `[[DefineOwnProperty]]` + prototype semantics.
#[inline]
pub(crate) fn has_ordinary_set(obj: &crate::JsObject) -> bool {
    let vt = obj.vtable();
    std::ptr::fn_addr_eq(vt.__set__, ORDINARY_INTERNAL_METHODS.__set__)
        && std::ptr::fn_addr_eq(
            vt.__define_own_property__,
            ORDINARY_INTERNAL_METHODS.__define_own_property__,
        )
        && has_ordinary_proto_lookup(obj)
}

/// Walks the prototype chain starting from `shape.prototype()`, collecting each
/// prototype's shape address if all prototypes are ordinary and within depth limit.
#[inline]
pub(crate) fn collect_ordinary_proto_shapes(
    shape: &Shape,
) -> Option<ArrayVec<usize, TRANSITION_PROTO_MAX_DEPTH>> {
    let mut addrs = ArrayVec::new();
    let mut cur = shape.prototype();
    while let Some(proto) = cur {
        if !has_ordinary_proto_lookup(&proto) {
            return None;
        }
        let borrowed = proto.borrow();
        let proto_shape = borrowed.shape();
        if addrs.try_push(proto_shape.to_addr_usize()).is_err() {
            return None;
        }
        cur = proto_shape.prototype();
    }
    Some(addrs)
}

/// Verifies that the prototype chain of `shape` still matches `expected` (same length,
/// all ordinary, identical shape addresses) without cloning intermediate `JsObject` handles.
#[inline]
fn proto_shapes_match(shape: &Shape, expected: &[usize]) -> bool {
    fn check_chain(shape: &Shape, expected: &[usize]) -> bool {
        shape.with_prototype(|proto| match (proto, expected) {
            (None, []) => true,
            (Some(proto), &[expected_addr, ref rest @ ..]) => {
                if !has_ordinary_proto_lookup(proto) {
                    return false;
                }
                let borrowed = proto.borrow();
                let proto_shape = borrowed.shape();
                if proto_shape.to_addr_usize() != expected_addr {
                    return false;
                }
                check_chain(proto_shape, rest)
            }
            _ => false,
        })
    }
    check_chain(shape, expected)
}

/// Cached add-property shape transition for `SetPropertyByName` on freshly constructed objects
/// (such as `this.x = x; this.y = y;` in class constructors).
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct TransitionCacheEntry {
    #[unsafe_ignore_trace]
    pub(crate) from_shape_addr: usize,
    pub(crate) from_shape: WeakShape,
    pub(crate) to_shape: WeakShape,
    #[unsafe_ignore_trace]
    pub(crate) slot_index: usize,
    #[unsafe_ignore_trace]
    pub(crate) proto_shape_addrs: ArrayVec<usize, TRANSITION_PROTO_MAX_DEPTH>,
    #[unsafe_ignore_trace]
    pub(crate) epoch: u64,
}

/// An inline cache entry for a property access.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct InlineCache {
    /// The property that is accessed.
    pub(crate) name: JsString,

    /// Precomputed hash of [`Self::name`] for megamorphic table probing.
    #[unsafe_ignore_trace]
    pub(crate) name_hash: u64,

    /// Multiple cached shape-to-slot entries.
    pub(crate) entries: GcRefCell<ArrayVec<CacheEntry, PIC_CAPACITY>>,

    /// Cached add-property shape transition (for `SetPropertyByName`).
    pub(crate) transition: GcRefCell<Option<TransitionCacheEntry>>,

    /// Whether this access site has seen too many shapes and probes the megamorphic table.
    #[unsafe_ignore_trace]
    pub(crate) megamorphic: Cell<bool>,

    /// Monomorphic fast-path snapshot (no GC pointers), valid only when
    /// `mono_shape_addr == shape_addr && mono_epoch == boa_gc::collection_epoch()`.
    #[unsafe_ignore_trace]
    mono_epoch: Cell<u64>,
    #[unsafe_ignore_trace]
    mono_shape_addr: Cell<usize>,
    #[unsafe_ignore_trace]
    mono_proto_depth: Cell<u8>,
    #[unsafe_ignore_trace]
    mono_proto_shape_addrs: Cell<[usize; PROTO_IC_MAX_DEPTH]>,
    #[unsafe_ignore_trace]
    mono_slot: Cell<Slot>,

    /// Cached `(realm_addr, global_lexical_slots)` pair for which `self.name` was verified
    /// absent from the realm's global declarative environment (`GetNameGlobal` fast path).
    #[unsafe_ignore_trace]
    no_global_lexical_realm: Cell<usize>,
    #[unsafe_ignore_trace]
    no_global_lexical_slots: Cell<usize>,
}

impl fmt::Display for InlineCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(name:{} entries:", self.name.display_escaped())?;

        if self.megamorphic.get() {
            return write!(f, "(megamorphic))");
        }

        let entries = self.entries.borrow();
        let entries = entries.iter().map(|e| e.shape.to_addr_usize()).format(", ");

        write!(f, "({entries:#x}))")
    }
}

impl InlineCache {
    pub(crate) fn new(name: JsString) -> Self {
        let name_hash = hash_js_string(&name);
        Self {
            name,
            name_hash,
            entries: GcRefCell::new(ArrayVec::new()),
            transition: GcRefCell::new(None),
            megamorphic: Cell::new(false),
            mono_epoch: Cell::new(u64::MAX),
            mono_shape_addr: Cell::new(0),
            mono_proto_depth: Cell::new(0),
            mono_proto_shape_addrs: Cell::new([0; PROTO_IC_MAX_DEPTH]),
            mono_slot: Cell::new(Slot::new()),
            no_global_lexical_realm: Cell::new(0),
            no_global_lexical_slots: Cell::new(usize::MAX),
        }
    }

    /// Returns `true` if `self.name` is verified absent from `realm`'s global declarative
    /// environment, caching the result against `(realm.addr(), realm.global_lexical_slots())`
    /// so repeated `GetNameGlobal` lookups avoid `RefCell` borrows and `FxHashMap` probes.
    #[inline]
    pub(crate) fn is_absent_from_global_lexical(&self, realm: &crate::realm::Realm) -> bool {
        let slots = realm.global_lexical_slots();
        if slots == 0 {
            return true;
        }
        let realm_addr = realm.addr() as usize;
        if self.no_global_lexical_realm.get() == realm_addr
            && self.no_global_lexical_slots.get() == slots
        {
            return true;
        }
        if realm.global_lexical(&self.name).is_none() {
            self.no_global_lexical_realm.set(realm_addr);
            self.no_global_lexical_slots.set(slots);
            return true;
        }
        false
    }

    #[inline]
    fn invalidate_mono(&self) {
        self.mono_epoch.set(u64::MAX);
        self.mono_shape_addr.set(0);
    }

    #[inline]
    fn update_mono(
        &self,
        shape_addr: usize,
        proto_depth: u8,
        proto_shape_addrs: [usize; PROTO_IC_MAX_DEPTH],
        slot: Slot,
        epoch: u64,
    ) {
        self.mono_shape_addr.set(shape_addr);
        self.mono_proto_depth.set(proto_depth);
        self.mono_proto_shape_addrs.set(proto_shape_addrs);
        self.mono_slot.set(slot);
        self.mono_epoch.set(epoch);
    }

    /// Attempts an add-property shape-transition cache hit for `shape`.
    /// Returns `(new_shape, expected_storage_len)` on a valid hit.
    #[inline]
    pub(crate) fn get_transition(&self, shape: &Shape) -> Option<(Shape, usize)> {
        let transition = self.transition.borrow();
        let entry = transition.as_ref()?;
        if entry.from_shape_addr != shape.to_addr_usize()
            || entry.epoch != boa_gc::collection_epoch()
            || !proto_shapes_match(shape, &entry.proto_shape_addrs)
        {
            return None;
        }
        let to_shape = entry.to_shape.upgrade()?;
        Some((to_shape, entry.slot_index))
    }

    /// Records an add-property shape transition for `SetPropertyByName`.
    pub(crate) fn set_transition(
        &self,
        from_shape: &Shape,
        to_shape: &Shape,
        slot_index: usize,
        proto_shape_addrs: ArrayVec<usize, TRANSITION_PROTO_MAX_DEPTH>,
    ) {
        *self.transition.borrow_mut() = Some(TransitionCacheEntry {
            from_shape_addr: from_shape.to_addr_usize(),
            from_shape: WeakShape::from(from_shape),
            to_shape: WeakShape::from(to_shape),
            slot_index,
            proto_shape_addrs,
            epoch: boa_gc::collection_epoch(),
        });
    }

    pub(crate) fn set(&self, shape: &Shape, slot: Slot) {
        self.set_in_pic(shape, slot);
    }

    pub(crate) fn set_with_table<const IS_SET: bool>(
        &self,
        shape: &Shape,
        slot: Slot,
        mega: &mut MegamorphicCache,
    ) {
        if self.megamorphic.get() {
            mega.set::<IS_SET>(shape, &self.name, self.name_hash, slot);
            return;
        }
        if !self.set_in_pic(shape, slot) {
            mega.set::<IS_SET>(shape, &self.name, self.name_hash, slot);
        }
    }

    pub(crate) fn set_proto_chain_with_table(
        &self,
        shape: &Shape,
        proto_shapes: &[Shape],
        slot: Slot,
        mega: &mut MegamorphicCache,
    ) {
        if proto_shapes.is_empty() || proto_shapes.len() > PROTO_IC_MAX_DEPTH {
            return;
        }
        if self.megamorphic.get() {
            mega.set_proto_chain(shape, proto_shapes, &self.name, self.name_hash, slot);
            return;
        }
        if !self.set_proto_chain_in_pic(shape, proto_shapes, slot) {
            mega.set_proto_chain(shape, proto_shapes, &self.name, self.name_hash, slot);
        }
    }

    /// Inserts a multi-hop prototype entry into the per-site PIC; returns `false` if full.
    fn set_proto_chain_in_pic(&self, shape: &Shape, proto_shapes: &[Shape], slot: Slot) -> bool {
        if self.megamorphic.get() {
            return false;
        }
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let mut weak_protos = ArrayVec::new();
        let mut proto_shape_addrs = [0; PROTO_IC_MAX_DEPTH];
        for (i, s) in proto_shapes.iter().enumerate() {
            weak_protos.push(WeakShape::from(s));
            proto_shape_addrs[i] = s.to_addr_usize();
        }
        let proto_depth = proto_shapes.len() as u8;
        let mut entries = self.entries.borrow_mut();
        if entries
            .try_push(CacheEntry {
                shape: shape.into(),
                shape_addr,
                slot,
                proto_shapes: weak_protos,
                proto_depth,
                proto_shape_addrs,
                #[cfg(test)]
                prototype_shape_addr: proto_shape_addrs[0],
                epoch,
            })
            .is_err()
        {
            self.megamorphic.set(true);
            self.invalidate_mono();
            entries.clear();
            return false;
        }
        if entries.len() == 1 {
            self.update_mono(shape_addr, proto_depth, proto_shape_addrs, slot, epoch);
        }
        true
    }

    /// Inserts into the per-site PIC; returns `false` if the PIC overflowed into megamorphic.
    fn set_in_pic(&self, shape: &Shape, slot: Slot) -> bool {
        if self.megamorphic.get() {
            return false;
        }

        let mut proto_shapes = ArrayVec::new();
        let mut proto_shape_addrs = [0; PROTO_IC_MAX_DEPTH];
        let proto_depth = if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
            let Some(prototype_shape) = prototype_shape_of(shape) else {
                // A prototype slot without a prototype cannot be served from the cache.
                return true;
            };
            proto_shape_addrs[0] = prototype_shape.to_addr_usize();
            proto_shapes.push(WeakShape::from(&prototype_shape));
            1
        } else {
            0
        };

        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let mut entries = self.entries.borrow_mut();

        // Add a new entry if there's space.
        if entries
            .try_push(CacheEntry {
                shape: shape.into(),
                shape_addr,
                slot,
                proto_shapes,
                proto_depth,
                proto_shape_addrs,
                #[cfg(test)]
                prototype_shape_addr: proto_shape_addrs[0],
                epoch,
            })
            .is_err()
        {
            // Polymorphic cache is full: transition to megamorphic.
            self.megamorphic.set(true);
            self.invalidate_mono();
            entries.clear();
            return false;
        }
        if entries.len() == 1 {
            self.update_mono(shape_addr, proto_depth, proto_shape_addrs, slot, epoch);
        }
        true
    }

    /// Returns the cached [`Slot`] if an entry for `shape` exists in the inline cache.
    pub(crate) fn get(&self, shape: &Shape) -> Option<Slot> {
        if self.megamorphic.get() {
            return None;
        }
        self.get_in_pic(shape)
    }

    #[inline(always)]
    pub(crate) fn get_with_table<const IS_SET: bool>(
        &self,
        shape: &Shape,
        mega: &MegamorphicCache,
    ) -> Option<Slot> {
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        if self.mono_shape_addr.get() == shape_addr
            && self.mono_epoch.get() == epoch
            && self.mono_proto_depth.get() == 0
        {
            return Some(self.mono_slot.get());
        }
        self.get_with_table_slow::<IS_SET>(shape, shape_addr, epoch, mega)
    }

    #[inline(never)]
    fn get_with_table_slow<const IS_SET: bool>(
        &self,
        shape: &Shape,
        shape_addr: usize,
        epoch: u64,
        mega: &MegamorphicCache,
    ) -> Option<Slot> {
        if self.megamorphic.get() {
            return mega.get::<IS_SET>(shape, &self.name, self.name_hash);
        }
        if self.mono_shape_addr.get() == shape_addr && self.mono_epoch.get() == epoch {
            let depth = self.mono_proto_depth.get();
            if depth == 1 {
                let addrs = self.mono_proto_shape_addrs.get();
                if validate_proto_chain_addrs(shape, 1, &addrs) {
                    return Some(self.mono_slot.get());
                }
                self.invalidate_mono();
            } else {
                return None;
            }
        }
        self.get_in_pic_slow(shape, shape_addr, epoch)
    }

    #[inline]
    fn get_in_pic(&self, shape: &Shape) -> Option<Slot> {
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        if self.mono_shape_addr.get() == shape_addr && self.mono_epoch.get() == epoch {
            let depth = self.mono_proto_depth.get();
            if depth == 0 {
                return Some(self.mono_slot.get());
            }
            if depth == 1 {
                let addrs = self.mono_proto_shape_addrs.get();
                if validate_proto_chain_addrs(shape, 1, &addrs) {
                    return Some(self.mono_slot.get());
                }
                self.invalidate_mono();
            } else {
                return None;
            }
        }
        self.get_in_pic_slow(shape, shape_addr, epoch)
    }

    fn get_in_pic_slow(&self, shape: &Shape, shape_addr: usize, epoch: u64) -> Option<Slot> {
        {
            let entries = self.entries.borrow();
            let mut has_stale = false;
            for entry in entries.iter() {
                if entry.is_for(shape_addr, epoch) {
                    if entry.proto_depth > 1 {
                        return None;
                    }
                    if entry.is_prototype_stale(shape, epoch) {
                        has_stale = true;
                        break;
                    }
                    self.update_mono(
                        shape_addr,
                        entry.proto_depth,
                        entry.proto_shape_addrs,
                        entry.slot,
                        epoch,
                    );
                    return Some(entry.slot);
                }
                if entry.epoch != epoch && !entry.shape.is_alive() {
                    has_stale = true;
                }
            }
            if !has_stale {
                return None;
            }
        }
        let (slot, depth, _addrs) = self.cleanup_pic(shape, shape_addr, epoch)?;
        if depth > 1 {
            return None;
        }
        Some(slot)
    }

    /// Monomorphic fast lookup that passes a borrowed `&JsValue` to `f` without cloning the
    /// property value (e.g. for inspecting a cached `NativeFunctionPointer` on method calls).
    #[inline]
    pub(crate) fn with_value_ref<R>(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        f: impl FnOnce(Slot, &crate::JsValue) -> R,
    ) -> Option<R> {
        let shape = object.shape();
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        if self.mono_shape_addr.get() == shape_addr && self.mono_epoch.get() == epoch {
            let slot = self.mono_slot.get();
            let depth = self.mono_proto_depth.get();
            if depth == 0 {
                return Some(f(slot, &object.properties().storage[slot.index as usize]));
            }
            let addrs = self.mono_proto_shape_addrs.get();
            if let Some(res) =
                with_proto_chain_slot(shape, depth, &addrs, slot.index as usize, |v| f(slot, v))
            {
                return Some(res);
            }
            self.invalidate_mono();
        }
        None
    }

    /// Fast combined lookup + value read for `GetPropertyByName`: validates and reads
    /// prototype properties (up to depth 4) in a single pass per hop without cloning prototypes.
    ///
    /// Keeps the monomorphic depth-0/1 hot path tiny and inline while outlining polymorphic/deep
    /// lookups to preserve L1 instruction cache locality in the VM dispatch loop.
    #[inline(always)]
    pub(crate) fn get_value_with_table(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        mega: &MegamorphicCache,
    ) -> Option<(Slot, crate::JsValue)> {
        let shape = object.shape();
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        if self.mono_shape_addr.get() == shape_addr && self.mono_epoch.get() == epoch {
            let slot = self.mono_slot.get();
            let depth = self.mono_proto_depth.get();
            if depth == 0 {
                return Some((
                    slot,
                    object.properties().storage[slot.index as usize].clone(),
                ));
            }
            if depth == 1 {
                let expected = self.mono_proto_shape_addrs.get()[0];
                if let Some(val) = shape.with_prototype(|proto| {
                    let proto = proto?.borrow();
                    if proto.shape().to_addr_usize() != expected {
                        return None;
                    }
                    Some(proto.properties().storage[slot.index as usize].clone())
                }) {
                    return Some((slot, val));
                }
                self.invalidate_mono();
            }
        }
        self.get_value_with_table_slow(object, shape, shape_addr, epoch, mega)
    }

    #[inline(never)]
    fn get_value_with_table_slow(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        shape: &Shape,
        shape_addr: usize,
        epoch: u64,
        mega: &MegamorphicCache,
    ) -> Option<(Slot, crate::JsValue)> {
        if self.mono_shape_addr.get() == shape_addr && self.mono_epoch.get() == epoch {
            let slot = self.mono_slot.get();
            let depth = self.mono_proto_depth.get();
            if depth >= 2 {
                let addrs = self.mono_proto_shape_addrs.get();
                if let Some(val) =
                    with_proto_chain_slot(shape, depth, &addrs, slot.index as usize, Clone::clone)
                {
                    return Some((slot, val));
                }
                self.invalidate_mono();
            }
        }

        if self.megamorphic.get() {
            return mega.get_value(object, &self.name, self.name_hash);
        }

        {
            let entries = self.entries.borrow();
            let mut has_stale = false;
            for entry in entries.iter() {
                if entry.is_for(shape_addr, epoch) {
                    if entry.proto_depth > 0 {
                        if entry.epoch != epoch
                            && entry.proto_shapes.iter().any(|cached| !cached.is_alive())
                        {
                            has_stale = true;
                            break;
                        }
                        let proto_val = with_proto_chain_slot(
                            shape,
                            entry.proto_depth,
                            &entry.proto_shape_addrs,
                            entry.slot.index as usize,
                            Clone::clone,
                        );
                        if let Some(val) = proto_val {
                            self.update_mono(
                                shape_addr,
                                entry.proto_depth,
                                entry.proto_shape_addrs,
                                entry.slot,
                                epoch,
                            );
                            return Some((entry.slot, val));
                        }
                        has_stale = true;
                        break;
                    }
                    self.update_mono(shape_addr, 0, [0; PROTO_IC_MAX_DEPTH], entry.slot, epoch);
                    let val = object.properties().storage[entry.slot.index as usize].clone();
                    return Some((entry.slot, val));
                }
                if entry.epoch != epoch && !entry.shape.is_alive() {
                    has_stale = true;
                }
            }
            if !has_stale {
                return None;
            }
        }
        let (slot, depth, addrs) = self.cleanup_pic(shape, shape_addr, epoch)?;
        let val = if depth > 0 {
            with_proto_chain_slot(shape, depth, &addrs, slot.index as usize, Clone::clone)?
        } else {
            object.properties().storage[slot.index as usize].clone()
        };
        Some((slot, val))
    }

    #[cold]
    #[inline(never)]
    fn cleanup_pic(
        &self,
        shape: &Shape,
        shape_addr: usize,
        epoch: u64,
    ) -> Option<(Slot, u8, [usize; PROTO_IC_MAX_DEPTH])> {
        self.invalidate_mono();
        let mut entries = self.entries.borrow_mut();
        let mut i = 0;
        while i < entries.len() {
            let entry = &entries[i];
            if entry.is_for(shape_addr, epoch) {
                if entry.is_prototype_stale(shape, epoch) {
                    entries.swap_remove(i);
                    return None;
                }
                return Some((entry.slot, entry.proto_depth, entry.proto_shape_addrs));
            }
            if entry.shape.is_alive() {
                i += 1;
            } else {
                entries.swap_remove(i);
            }
        }
        None
    }
}
