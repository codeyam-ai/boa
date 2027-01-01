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
    value::RawJsValueBits,
};

/// The current shape of `shape`'s prototype, if it has one.
fn prototype_shape_of(shape: &Shape) -> Option<Shape> {
    shape.prototype().map(|prototype| {
        let borrowed = prototype.borrow();
        borrowed.mark_as_prototype();
        borrowed.shape().clone()
    })
}

/// The address of `shape`'s direct prototype's shape, if any, without cloning.
#[inline]
pub(crate) fn prototype_shape_addr_of(shape: &Shape) -> Option<usize> {
    shape.with_prototype(|prototype| prototype.map(|p| p.borrow().shape().to_addr_usize()))
}

/// Maximum prototype-chain depth cached for property reads and prototype accessor writes in
/// inline caches (covers deep DOM chains such as `HTML*Element -> HTMLElement -> Element -> Node
/// -> EventTarget -> Object`).
pub(crate) const PROTO_IC_MAX_DEPTH: usize = 6;

/// Sentinel `proto_depth` marking a negative inline-cache entry: the property was verified
/// absent on the receiver and every prototype along its ordinary prototype chain.
const PROTO_DEPTH_NOT_FOUND: u8 = u8::MAX;

/// Marks every prototype along `depth` hops starting from `shape` with `is_prototype = true`,
/// so any subsequent mutation to their properties or prototypes bumps `collection_epoch()`.
#[inline]
fn mark_proto_chain_depth(shape: &Shape, depth: usize) {
    fn walk(shape: &Shape, remaining: usize) {
        if remaining == 0 {
            return;
        }
        shape.with_prototype(|proto| {
            if let Some(proto) = proto {
                let borrowed = proto.borrow();
                borrowed.mark_as_prototype();
                walk(borrowed.shape(), remaining - 1);
            }
        });
    }
    walk(shape, depth);
}

/// Marks every prototype on the full prototype chain starting from `shape` with `is_prototype = true`.
#[inline]
fn mark_all_protos_on_chain(shape: &Shape) {
    fn walk(shape: &Shape) {
        shape.with_prototype(|proto| {
            if let Some(proto) = proto {
                let borrowed = proto.borrow();
                borrowed.mark_as_prototype();
                walk(borrowed.shape());
            }
        });
    }
    walk(shape);
}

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
/// marks each visited prototype with `is_prototype = true`, and invokes `f` with a borrowed
/// reference to `storage[slot_index]` on the target prototype.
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
            proto.mark_as_prototype();
            proto.properties().storage.get(slot_index).map(f)
        }),
        2 => shape.with_prototype(|p1| {
            let p1 = p1?.borrow();
            let s1 = p1.shape();
            if s1.to_addr_usize() != expected_addrs[0] {
                return None;
            }
            p1.mark_as_prototype();
            s1.with_prototype(|p2| {
                let p2 = p2?.borrow();
                if p2.shape().to_addr_usize() != expected_addrs[1] {
                    return None;
                }
                p2.mark_as_prototype();
                p2.properties().storage.get(slot_index).map(f)
            })
        }),
        3 => shape.with_prototype(|p1| {
            let p1 = p1?.borrow();
            let s1 = p1.shape();
            if s1.to_addr_usize() != expected_addrs[0] {
                return None;
            }
            p1.mark_as_prototype();
            s1.with_prototype(|p2| {
                let p2 = p2?.borrow();
                let s2 = p2.shape();
                if s2.to_addr_usize() != expected_addrs[1] {
                    return None;
                }
                p2.mark_as_prototype();
                s2.with_prototype(|p3| {
                    let p3 = p3?.borrow();
                    if p3.shape().to_addr_usize() != expected_addrs[2] {
                        return None;
                    }
                    p3.mark_as_prototype();
                    p3.properties().storage.get(slot_index).map(f)
                })
            })
        }),
        4 => shape.with_prototype(|p1| {
            let p1 = p1?.borrow();
            let s1 = p1.shape();
            if s1.to_addr_usize() != expected_addrs[0] {
                return None;
            }
            p1.mark_as_prototype();
            s1.with_prototype(|p2| {
                let p2 = p2?.borrow();
                let s2 = p2.shape();
                if s2.to_addr_usize() != expected_addrs[1] {
                    return None;
                }
                p2.mark_as_prototype();
                s2.with_prototype(|p3| {
                    let p3 = p3?.borrow();
                    let s3 = p3.shape();
                    if s3.to_addr_usize() != expected_addrs[2] {
                        return None;
                    }
                    p3.mark_as_prototype();
                    s3.with_prototype(|p4| {
                        let p4 = p4?.borrow();
                        if p4.shape().to_addr_usize() != expected_addrs[3] {
                            return None;
                        }
                        p4.mark_as_prototype();
                        p4.properties().storage.get(slot_index).map(f)
                    })
                })
            })
        }),
        5 | 6 => {
            fn walk<R>(
                shape: &Shape,
                expected: &[usize],
                slot_index: usize,
                f: impl FnOnce(&crate::JsValue) -> R,
            ) -> Option<R> {
                match expected {
                    &[addr] => shape.with_prototype(|proto| {
                        let proto = proto?.borrow();
                        if proto.shape().to_addr_usize() != addr {
                            return None;
                        }
                        proto.mark_as_prototype();
                        proto.properties().storage.get(slot_index).map(f)
                    }),
                    &[addr, ref rest @ ..] => shape.with_prototype(|proto| {
                        let proto = proto?.borrow();
                        let s = proto.shape();
                        if s.to_addr_usize() != addr {
                            return None;
                        }
                        proto.mark_as_prototype();
                        walk(s, rest, slot_index, f)
                    }),
                    [] => None,
                }
            }
            walk(shape, &expected_addrs[..depth as usize], slot_index, f)
        }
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

/// Maximum number of cached add-property transitions per `SetPropertyByName` site.
const TRANSITION_CAPACITY: usize = 4;

/// Number of entries in the direct-mapped megamorphic inline-cache table.
const MEGAMORPHIC_CACHE_SIZE: usize = 16384;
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
    proto_val: RawJsValueBits,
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
            proto_val: RawJsValueBits::EMPTY,
            is_set: false,
        }
    }
}

/// Per-VM 4K-entry direct-mapped megamorphic inline-cache table.
///
/// Stores no GC pointers — soundness against freed/reused shape addresses,
/// in-place `UniqueShape` mutations, and prototype property mutations is guaranteed by
/// `epoch == boa_gc::collection_epoch()`.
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
        let entry = unsafe { table.get_unchecked(idx) };
        if entry.shape_addr != shape_addr
            || entry.epoch != epoch
            || entry.is_set != IS_SET
            || entry.name_hash != name_hash
            || entry.name != *name
        {
            return None;
        }
        if entry.proto_depth > 0 {
            if entry.proto_depth == PROTO_DEPTH_NOT_FOUND {
                return None;
            }
            if IS_SET && entry.proto_depth > 1 && !entry.slot.attributes.is_accessor_descriptor() {
                return None;
            }
            if !validate_proto_chain_addrs(shape, entry.proto_depth, &entry.proto_shape_addrs) {
                return None;
            }
        }
        Some(entry.slot)
    }

    #[inline]
    pub(crate) fn get_setter(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        name: &JsString,
        name_hash: u64,
        epoch: u64,
    ) -> Option<(Slot, Option<crate::JsValue>)> {
        let table = self.entries.as_deref()?;
        let shape = object.shape();
        let shape_addr = shape.to_addr_usize();
        let idx = megamorphic_index(shape_addr, name_hash, true);
        let entry = unsafe { table.get_unchecked(idx) };
        if entry.shape_addr != shape_addr
            || entry.epoch != epoch
            || !entry.is_set
            || entry.name_hash != name_hash
            || entry.name != *name
        {
            return None;
        }
        if entry.proto_depth == 0 {
            if entry.slot.attributes.is_accessor_descriptor() {
                let setter = object.properties().storage[entry.slot.index as usize + 1].clone();
                return Some((entry.slot, Some(setter)));
            }
            return Some((entry.slot, None));
        }
        if entry.slot.attributes.is_accessor_descriptor() {
            if !entry.proto_val.is_empty() {
                #[cfg(not(feature = "jsvalue-enum"))]
                {
                    let borrowed =
                        unsafe { crate::JsValue::from_raw_bits_borrowed(entry.proto_val) };
                    return Some((entry.slot, Some((*borrowed).clone())));
                }
            }
            let setter = with_proto_chain_slot(
                shape,
                entry.proto_depth,
                &entry.proto_shape_addrs,
                entry.slot.index as usize + 1,
                Clone::clone,
            )?;
            return Some((entry.slot, Some(setter)));
        }
        if entry.proto_depth == 1 && validate_proto_chain_addrs(shape, 1, &entry.proto_shape_addrs)
        {
            return Some((entry.slot, None));
        }
        None
    }

    #[inline]
    pub(crate) fn with_value<R>(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        name: &JsString,
        name_hash: u64,
        epoch: u64,
        f: impl FnOnce(Slot, &crate::JsValue) -> R,
    ) -> Option<R> {
        let table = self.entries.as_deref()?;
        let shape = object.shape();
        let shape_addr = shape.to_addr_usize();
        let idx = megamorphic_index(shape_addr, name_hash, false);
        let entry = unsafe { table.get_unchecked(idx) };
        if entry.shape_addr != shape_addr
            || entry.epoch != epoch
            || entry.is_set
            || entry.name_hash != name_hash
            || entry.name != *name
        {
            return None;
        }
        if entry.proto_depth == 0 {
            let slot_idx = entry.slot.index as usize;
            debug_assert!(slot_idx < object.properties().storage.len());
            let val = unsafe { object.properties().storage.get_unchecked(slot_idx) };
            return Some(f(entry.slot, val));
        }
        if !entry.proto_val.is_empty() {
            // SAFETY: `entry.epoch == collection_epoch()` guarantees neither GC nor any
            // `is_prototype` object on the chain has mutated since `proto_val` was recorded.
            #[cfg(not(feature = "jsvalue-enum"))]
            {
                let borrowed = unsafe { crate::JsValue::from_raw_bits_borrowed(entry.proto_val) };
                return Some(f(entry.slot, &borrowed));
            }
        }
        with_proto_chain_slot(
            shape,
            entry.proto_depth,
            &entry.proto_shape_addrs,
            entry.slot.index as usize,
            |v| f(entry.slot, v),
        )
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
        let mut proto_val = RawJsValueBits::EMPTY;
        let proto_depth = if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
            let Some(prototype_shape) = prototype_shape_of(shape) else {
                return;
            };
            proto_shape_addrs[0] = prototype_shape.to_addr_usize();
            if !IS_SET && (!slot.attributes.is_accessor_descriptor() || slot.attributes.has_get()) {
                proto_val = with_proto_chain_slot(
                    shape,
                    1,
                    &proto_shape_addrs,
                    slot.index as usize,
                    crate::JsValue::to_raw_bits,
                )
                .unwrap_or(RawJsValueBits::EMPTY);
            } else if IS_SET
                && slot.attributes.is_accessor_descriptor()
                && slot.attributes.has_set()
            {
                proto_val = with_proto_chain_slot(
                    shape,
                    1,
                    &proto_shape_addrs,
                    slot.index as usize + 1,
                    crate::JsValue::to_raw_bits,
                )
                .unwrap_or(RawJsValueBits::EMPTY);
            }
            1
        } else {
            0
        };
        self.set_raw::<IS_SET>(
            shape,
            proto_depth,
            proto_shape_addrs,
            proto_val,
            name,
            name_hash,
            slot,
        );
    }

    #[inline]
    pub(crate) fn set_proto_chain<const IS_SET: bool>(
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
        let depth = proto_shapes.len() as u8;
        mark_proto_chain_depth(shape, proto_shapes.len());
        let proto_val = if !IS_SET
            && (!slot.attributes.is_accessor_descriptor() || slot.attributes.has_get())
        {
            with_proto_chain_slot(
                shape,
                depth,
                &proto_shape_addrs,
                slot.index as usize,
                crate::JsValue::to_raw_bits,
            )
            .unwrap_or(RawJsValueBits::EMPTY)
        } else if IS_SET && slot.attributes.is_accessor_descriptor() && slot.attributes.has_set() {
            with_proto_chain_slot(
                shape,
                depth,
                &proto_shape_addrs,
                slot.index as usize + 1,
                crate::JsValue::to_raw_bits,
            )
            .unwrap_or(RawJsValueBits::EMPTY)
        } else {
            RawJsValueBits::EMPTY
        };
        self.set_raw::<IS_SET>(
            shape,
            depth,
            proto_shape_addrs,
            proto_val,
            name,
            name_hash,
            slot,
        );
    }

    #[inline]
    pub(crate) fn set_not_found(&mut self, shape: &Shape, name: &JsString, name_hash: u64) {
        mark_all_protos_on_chain(shape);
        self.set_raw::<false>(
            shape,
            PROTO_DEPTH_NOT_FOUND,
            [0; PROTO_IC_MAX_DEPTH],
            crate::JsValue::undefined().to_raw_bits(),
            name,
            name_hash,
            Slot::new(),
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn set_raw<const IS_SET: bool>(
        &mut self,
        shape: &Shape,
        proto_depth: u8,
        proto_shape_addrs: [usize; PROTO_IC_MAX_DEPTH],
        proto_val: RawJsValueBits,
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
        entry.proto_val = proto_val;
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
    /// The address of [`Self::shape`] when the entry was recorded.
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
    #[inline]
    fn is_for(&self, shape_addr: usize, epoch: u64) -> bool {
        self.shape_addr == shape_addr && (self.epoch == epoch || self.shape.is_alive())
    }

    #[inline]
    fn is_prototype_stale(&self, shape: &Shape, epoch: u64) -> bool {
        if self.proto_depth == 0 {
            return false;
        }
        if self.proto_depth == PROTO_DEPTH_NOT_FOUND {
            return self.epoch != epoch;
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

/// Returns `true` when `object` uses a shared shape and every object along its prototype chain
/// uses ordinary property lookup and prototype traversal, making a missing-property (negative)
/// inline-cache entry sound until the next `collection_epoch()` bump.
#[inline]
pub(crate) fn is_ordinary_not_found_cacheable(object: &crate::JsObject) -> bool {
    if !has_ordinary_proto_lookup(object) {
        return false;
    }
    let mut cur_proto = {
        let borrowed = object.borrow();
        if !borrowed.shape().is_shared() {
            return false;
        }
        borrowed.shape().prototype()
    };
    let mut hops = 0usize;
    while let Some(proto) = cur_proto {
        if hops >= 16 || !has_ordinary_proto_lookup(&proto) {
            return false;
        }
        let borrowed = proto.borrow();
        cur_proto = borrowed.shape().prototype();
        hops += 1;
    }
    true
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

/// Cached add-property shape transition for `SetPropertyByName` on freshly constructed objects
/// (such as `this.x = x; this.y = y;` in constructors and super-constructors).
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct TransitionCacheEntry {
    #[unsafe_ignore_trace]
    pub(crate) from_shape_addr: usize,
    pub(crate) from_shape: WeakShape,
    pub(crate) to_shape: WeakShape,
    #[unsafe_ignore_trace]
    pub(crate) slot_index: usize,
    #[unsafe_ignore_trace]
    pub(crate) epoch: u64,
}

/// Extracts `(code_block_ptr, realm_addr)` if `val` is a compiled, fast-callable
/// `OrdinaryFunction` with no captured environments and no slow-call flags.
///
/// Called only on the cold IC-population path so hot method calls skip `extract_fast_ordinary`.
#[inline]
fn extract_fast_cb_from_value(val: &crate::JsValue) -> (*const crate::vm::CodeBlock, usize) {
    let Some(func_obj) = val.as_object_borrowed() else {
        return (std::ptr::null(), 0);
    };
    let ordinary_call: fn(
        &crate::JsObject,
        usize,
        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
    ) -> crate::JsResult<crate::object::internal_methods::CallValue> =
        crate::builtins::function::function_call;
    if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
        return (std::ptr::null(), 0);
    }
    let Some(func) = func_obj.downcast_ref::<crate::builtins::function::OrdinaryFunction>() else {
        return (std::ptr::null(), 0);
    };
    let code_flags = func.code.flags.get();
    if code_flags.intersects(crate::vm::CodeBlockFlags::SLOW_CALL_MASK)
        || !func.environments.is_empty()
    {
        return (std::ptr::null(), 0);
    }
    (
        std::ptr::from_ref(&*func.code),
        func.realm().addr() as usize,
    )
}

/// Compact inline flat-cache slot (32 bytes on 64-bit, power of two, no GC pointers, no `GcRefCell`).
///
/// Valid only when the owning `InlineCache::fast_epoch == boa_gc::collection_epoch()`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastSlot {
    /// `Shape::to_addr_usize()` of the receiver object (`0` = empty).
    pub(crate) shape_addr: usize,
    /// Cached raw NaN-boxed bits of a prototype data property value when `proto_depth > 0`
    /// and `!slot_attrs.is_accessor_descriptor()`. `RawJsValueBits::EMPTY` for own properties
    /// and accessors.
    pub(crate) proto_val: RawJsValueBits,
    /// Pre-resolved `CodeBlock` pointer when `proto_val` is a fast-callable `OrdinaryFunction`
    /// matching `InlineCache::fast_realm` (null otherwise).
    pub(crate) fast_cb: *const crate::vm::CodeBlock,
    /// Cached property slot index.
    pub(crate) slot_index: u32,
    /// Cached property slot attributes.
    pub(crate) slot_attrs: SlotAttributes,
    /// Prototype depth (`0` = own property, `1..=4` = prototype chain hit).
    pub(crate) proto_depth: u8,
}

#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
const _: () = assert!(size_of::<FastSlot>() == 32);

impl FastSlot {
    const EMPTY: Self = Self {
        shape_addr: 0,
        proto_val: RawJsValueBits::EMPTY,
        fast_cb: std::ptr::null(),
        slot_index: 0,
        slot_attrs: SlotAttributes::empty(),
        proto_depth: 0,
    };

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) const fn slot(self) -> Slot {
        Slot {
            index: self.slot_index,
            attributes: self.slot_attrs,
        }
    }
}

/// Cold out-of-line storage for PIC entries and add-property transitions.
///
/// Boxing this shrinks `InlineCache` from ~1,432 bytes to ~192 bytes so hot access sites stay
/// resident in L1 data cache.
#[derive(Clone, Debug, Default, Trace, Finalize)]
pub(crate) struct InlineCacheSlow {
    pub(crate) entries: ArrayVec<CacheEntry, PIC_CAPACITY>,
    pub(crate) transitions: ArrayVec<TransitionCacheEntry, TRANSITION_CAPACITY>,
}

/// An inline cache entry for a property access.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct InlineCache {
    /// Collection/prototype epoch at which [`Self::fast`] entries were validated.
    #[unsafe_ignore_trace]
    fast_epoch: Cell<u64>,

    /// Compact 4-way shape address array kept in the same cache line as `fast_epoch` and
    /// `fast_own_slots`, so monomorphic/polymorphic probes avoid copying 32-byte `FastSlot`s.
    #[unsafe_ignore_trace]
    fast_shapes: [Cell<usize>; 4],

    /// Encoded own data-property slot indices parallel to [`Self::fast_shapes`]:
    /// - `0`: empty, prototype property, or accessor property (fall back to `fast[i]`).
    /// - `slot_index + 1`: own non-writable data property at `slot_index`.
    /// - `(slot_index + 1) | 0x8000_0000`: own writable data property at `slot_index`.
    #[unsafe_ignore_trace]
    fast_own_slots: [Cell<u32>; 4],

    /// Realm address shared by non-null `FastSlot::fast_cb` entries (`0` = unset).
    #[unsafe_ignore_trace]
    fast_realm: Cell<usize>,

    /// 4-way inline flat fast-path cache (no GC pointers, no `GcRefCell` borrow).
    #[unsafe_ignore_trace]
    fast: [Cell<FastSlot>; 4],

    /// Round-robin insertion cursor (`0..4`) into [`Self::fast`].
    #[unsafe_ignore_trace]
    fast_next: Cell<u8>,

    /// Whether this access site has seen too many shapes and probes the megamorphic table.
    #[unsafe_ignore_trace]
    pub(crate) megamorphic: Cell<bool>,

    /// Whether this access site has recorded any add-property shape transitions.
    #[unsafe_ignore_trace]
    pub(crate) has_transitions: Cell<bool>,

    /// The property that is accessed.
    pub(crate) name: JsString,

    /// Precomputed hash of [`Self::name`] for megamorphic table probing.
    #[unsafe_ignore_trace]
    pub(crate) name_hash: u64,

    /// Lazily-allocated cold storage for PIC entries and add-property transitions.
    pub(crate) slow: GcRefCell<Option<Box<InlineCacheSlow>>>,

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

        let slow = self.slow.borrow();
        let entries = slow
            .as_deref()
            .map_or(&[][..], |s| s.entries.as_slice())
            .iter()
            .map(|e| e.shape.to_addr_usize())
            .format(", ");

        write!(f, "({entries:#x}))")
    }
}

impl InlineCache {
    pub(crate) fn new(name: JsString) -> Self {
        let name_hash = hash_js_string(&name);
        Self {
            fast_epoch: Cell::new(u64::MAX),
            fast_shapes: [Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0)],
            fast_own_slots: [Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0)],
            fast_realm: Cell::new(0),
            fast: [
                Cell::new(FastSlot::EMPTY),
                Cell::new(FastSlot::EMPTY),
                Cell::new(FastSlot::EMPTY),
                Cell::new(FastSlot::EMPTY),
            ],
            fast_next: Cell::new(0),
            megamorphic: Cell::new(false),
            has_transitions: Cell::new(false),
            name,
            name_hash,
            slow: GcRefCell::new(None),
            no_global_lexical_realm: Cell::new(0),
            no_global_lexical_slots: Cell::new(usize::MAX),
        }
    }

    /// Returns `true` if `self.name` is verified absent from `realm`'s global declarative
    /// environment, caching the result against `(realm.addr(), realm.global_lexical_slots())`
    /// so repeated `GetNameGlobal` lookups avoid `RefCell` borrows and `FxHashMap` probes.
    #[inline(always)]
    #[allow(clippy::inline_always)]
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
        self.check_absent_from_global_lexical_slow(realm, realm_addr, slots)
    }

    #[cold]
    #[inline(never)]
    fn check_absent_from_global_lexical_slow(
        &self,
        realm: &crate::realm::Realm,
        realm_addr: usize,
        slots: usize,
    ) -> bool {
        if realm.global_lexical(&self.name).is_none() {
            self.no_global_lexical_realm.set(realm_addr);
            self.no_global_lexical_slots.set(slots);
            return true;
        }
        false
    }

    #[inline]
    fn invalidate_fast(&self) {
        self.fast_epoch.set(u64::MAX);
        self.fast_shapes[0].set(0);
        self.fast_shapes[1].set(0);
        self.fast_shapes[2].set(0);
        self.fast_shapes[3].set(0);
        self.fast_own_slots[0].set(0);
        self.fast_own_slots[1].set(0);
        self.fast_own_slots[2].set(0);
        self.fast_own_slots[3].set(0);
        self.fast_realm.set(0);
        self.fast[0].set(FastSlot::EMPTY);
        self.fast[1].set(FastSlot::EMPTY);
        self.fast[2].set(FastSlot::EMPTY);
        self.fast[3].set(FastSlot::EMPTY);
        self.fast_next.set(0);
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn fast_realm_matches(&self, caller_realm_addr: usize) -> bool {
        self.fast_realm.get() == caller_realm_addr
    }

    /// Populates `FastSlot::fast_cb` after a lazy prototype method compiles on its first call.
    #[inline]
    pub(crate) fn refresh_fast_cb(&self, receiver: &crate::JsValue, method_val: &crate::JsValue) {
        let Some(obj_ref) = receiver.as_object_borrowed() else {
            return;
        };
        let shape_addr = unsafe { obj_ref.with_ref_fast(|o| o.shape().to_addr_usize()) };
        let epoch = boa_gc::collection_epoch();
        if self.fast_epoch.get() != epoch {
            return;
        }
        for i in 0..4 {
            if self.fast_shapes[i].get() == shape_addr {
                let mut entry = self.fast[i].get();
                if entry.proto_depth > 0
                    && !entry.proto_val.is_empty()
                    && entry.fast_cb.is_null()
                    && entry.proto_val == method_val.to_raw_bits()
                {
                    let (cb, cb_realm) = extract_fast_cb_from_value(method_val);
                    if !cb.is_null() {
                        let cur_realm = self.fast_realm.get();
                        if cur_realm == 0 {
                            self.fast_realm.set(cb_realm);
                            entry.fast_cb = cb;
                            self.fast[i].set(entry);
                        } else if cur_realm == cb_realm {
                            entry.fast_cb = cb;
                            self.fast[i].set(entry);
                        }
                    }
                }
                return;
            }
        }
    }

    #[inline]
    fn update_fast(
        &self,
        shape_addr: usize,
        proto_depth: u8,
        proto_val: RawJsValueBits,
        mut fast_cb: *const crate::vm::CodeBlock,
        cb_realm: usize,
        slot: Slot,
        epoch: u64,
    ) {
        let same_epoch = self.fast_epoch.get() == epoch;
        if !same_epoch {
            self.fast_realm
                .set(if fast_cb.is_null() { 0 } else { cb_realm });
        } else if !fast_cb.is_null() {
            let cur_realm = self.fast_realm.get();
            if cur_realm == 0 {
                self.fast_realm.set(cb_realm);
            } else if cur_realm != cb_realm {
                // Cross-realm method at the same site: keep proto_val but skip fast_cb shortcut.
                fast_cb = std::ptr::null();
            }
        }
        let own_code = if proto_depth == 0
            && !slot.attributes.is_accessor_descriptor()
            && slot.index < 0x7FFF_FFFF
        {
            let base = slot.index + 1;
            if slot.attributes.contains(SlotAttributes::WRITABLE) {
                base | 0x8000_0000
            } else {
                base
            }
        } else {
            0
        };
        let new_entry = FastSlot {
            shape_addr,
            proto_val,
            fast_cb,
            slot_index: slot.index,
            slot_attrs: slot.attributes,
            proto_depth,
        };
        if !same_epoch {
            self.fast_shapes[0].set(shape_addr);
            self.fast_shapes[1].set(0);
            self.fast_shapes[2].set(0);
            self.fast_shapes[3].set(0);
            self.fast_own_slots[0].set(own_code);
            self.fast_own_slots[1].set(0);
            self.fast_own_slots[2].set(0);
            self.fast_own_slots[3].set(0);
            self.fast[0].set(new_entry);
            self.fast[1].set(FastSlot::EMPTY);
            self.fast[2].set(FastSlot::EMPTY);
            self.fast[3].set(FastSlot::EMPTY);
            self.fast_next.set(1);
            self.fast_epoch.set(epoch);
            return;
        }
        for i in 0..4 {
            let cur = self.fast_shapes[i].get();
            if cur == shape_addr || cur == 0 {
                self.fast_shapes[i].set(shape_addr);
                self.fast_own_slots[i].set(own_code);
                self.fast[i].set(new_entry);
                return;
            }
        }
        let idx = (self.fast_next.get() as usize) & 3;
        self.fast_shapes[idx].set(shape_addr);
        self.fast_own_slots[idx].set(own_code);
        self.fast[idx].set(new_entry);
        self.fast_next.set(((idx + 1) & 3) as u8);
    }

    /// Single-cache-line 4-way lookup of an own non-accessor data property slot index.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn lookup_own_data_slot(&self, shape_addr: usize, ic_epoch: u64) -> Option<usize> {
        if self.fast_epoch.get() == ic_epoch {
            if self.fast_shapes[0].get() == shape_addr {
                let code = self.fast_own_slots[0].get();
                return (code != 0).then(|| ((code & 0x7FFF_FFFF) - 1) as usize);
            }
            let idx = if self.fast_shapes[1].get() == shape_addr {
                1
            } else if self.fast_shapes[2].get() == shape_addr {
                2
            } else if self.fast_shapes[3].get() == shape_addr {
                3
            } else {
                return None;
            };
            let code = self.fast_own_slots[idx].get();
            if code != 0 {
                return Some(((code & 0x7FFF_FFFF) - 1) as usize);
            }
        }
        None
    }

    /// Single-cache-line 4-way lookup of an own writable non-accessor data property slot index.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn lookup_own_writable_slot(
        &self,
        shape_addr: usize,
        ic_epoch: u64,
    ) -> Option<usize> {
        if self.fast_epoch.get() == ic_epoch {
            if self.fast_shapes[0].get() == shape_addr {
                let code = self.fast_own_slots[0].get();
                return ((code as i32) < 0).then(|| ((code & 0x7FFF_FFFF) - 1) as usize);
            }
            let idx = if self.fast_shapes[1].get() == shape_addr {
                1
            } else if self.fast_shapes[2].get() == shape_addr {
                2
            } else if self.fast_shapes[3].get() == shape_addr {
                3
            } else {
                return None;
            };
            let code = self.fast_own_slots[idx].get();
            if (code as i32) < 0 {
                return Some(((code & 0x7FFF_FFFF) - 1) as usize);
            }
        }
        None
    }

    /// Inline 4-way flat-slot lookup returning the matching [`FastSlot`] when `fast_epoch == ic_epoch`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn lookup_fast_slot(&self, shape_addr: usize, ic_epoch: u64) -> Option<FastSlot> {
        if self.fast_epoch.get() == ic_epoch {
            if self.fast_shapes[0].get() == shape_addr {
                return Some(self.fast[0].get());
            }
            if self.fast_shapes[1].get() == shape_addr {
                return Some(self.fast[1].get());
            }
            if self.fast_shapes[2].get() == shape_addr {
                return Some(self.fast[2].get());
            }
            if self.fast_shapes[3].get() == shape_addr {
                return Some(self.fast[3].get());
            }
        }
        None
    }

    /// Inline 4-way method-call IC lookup returning `(fast_cb, proto_val)` when epoch and realm match.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn lookup_fast_method(
        &self,
        shape_addr: usize,
        ic_epoch: u64,
        realm_addr: usize,
    ) -> Option<(*const crate::vm::CodeBlock, RawJsValueBits)> {
        if self.fast_epoch.get() == ic_epoch && self.fast_realm.get() == realm_addr {
            let idx = if self.fast_shapes[0].get() == shape_addr {
                0
            } else if self.fast_shapes[1].get() == shape_addr {
                1
            } else if self.fast_shapes[2].get() == shape_addr {
                2
            } else if self.fast_shapes[3].get() == shape_addr {
                3
            } else {
                return None;
            };
            let entry = self.fast[idx].get();
            if !entry.fast_cb.is_null() {
                return Some((entry.fast_cb, entry.proto_val));
            }
        }
        None
    }

    /// Combined own-slot + cached `(ctor_bits, proto_obj_addr, direct_lhs_shape)` lookup
    /// for fused `GetNameGlobal + InstanceOf` in a single `fast_epoch`/`fast_shapes[0]` check.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn lookup_global_instanceof_fast(
        &self,
        global_shape_addr: usize,
        ic_epoch: u64,
        storage: &crate::object::ObjectStorage,
    ) -> Option<(usize, usize, usize)> {
        #[cfg(not(feature = "jsvalue-enum"))]
        if self.fast_epoch.get() == ic_epoch && self.fast_shapes[0].get() == global_shape_addr {
            let code = self.fast_own_slots[0].get();
            if code != 0 {
                let entry = self.fast[0].get();
                if entry.proto_depth == 0 && !entry.fast_cb.is_null() {
                    let slot_idx = ((code & 0x7FFF_FFFF) - 1) as usize;
                    let ctor_val = unsafe { storage.get_unchecked(slot_idx) };
                    if entry.proto_val == ctor_val.to_raw_bits() {
                        return Some((slot_idx, entry.fast_cb as usize, self.fast_realm.get()));
                    }
                }
            }
        }
        #[cfg(feature = "jsvalue-enum")]
        let _ = (global_shape_addr, ic_epoch, storage);
        None
    }

    /// Cached `(ctor_bits, proto_obj_addr, direct_lhs_shape)` lookup for fused
    /// `GetNameGlobal + InstanceOf` stored in unused `proto_val` / `fast_cb` / `fast_realm`
    /// fields of a `proto_depth == 0` own-slot entry (zero extra struct size, cache line 0).
    /// Valid only when `fast_epoch == ic_epoch` and the global slot still holds `ctor_bits`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn lookup_global_instanceof_proto(
        &self,
        global_shape_addr: usize,
        ic_epoch: u64,
        ctor_val: &crate::JsValue,
    ) -> Option<(usize, usize)> {
        #[cfg(not(feature = "jsvalue-enum"))]
        if self.fast_epoch.get() == ic_epoch && self.fast_shapes[0].get() == global_shape_addr {
            let entry = self.fast[0].get();
            if entry.proto_depth == 0
                && !entry.fast_cb.is_null()
                && entry.proto_val == ctor_val.to_raw_bits()
            {
                return Some((entry.fast_cb as usize, self.fast_realm.get()));
            }
        }
        #[cfg(feature = "jsvalue-enum")]
        let _ = (global_shape_addr, ic_epoch, ctor_val);
        None
    }

    /// Records `(ctor_bits, proto_obj_addr)` into `fast[0]` for fused `GetNameGlobal + InstanceOf`
    /// when `fast[0]` is the matching `proto_depth == 0` own-slot entry at `ic_epoch`.
    #[inline]
    pub(crate) fn record_global_instanceof_proto(
        &self,
        global_shape_addr: usize,
        ic_epoch: u64,
        ctor_val: &crate::JsValue,
        proto_obj_addr: usize,
    ) {
        #[cfg(not(feature = "jsvalue-enum"))]
        if self.fast_epoch.get() == ic_epoch && self.fast_shapes[0].get() == global_shape_addr {
            let mut entry = self.fast[0].get();
            if entry.proto_depth == 0 {
                entry.proto_val = ctor_val.to_raw_bits();
                entry.fast_cb = proto_obj_addr as *const crate::vm::CodeBlock;
                self.fast[0].set(entry);
                self.fast_realm.set(0);
            }
        }
        #[cfg(feature = "jsvalue-enum")]
        let _ = (global_shape_addr, ic_epoch, ctor_val, proto_obj_addr);
    }

    /// Records a verified direct-instance `SharedShape` address into `fast_realm` for fused
    /// `GetNameGlobal + InstanceOf`.
    #[inline]
    pub(crate) fn record_global_instanceof_lhs_shape(
        &self,
        global_shape_addr: usize,
        ic_epoch: u64,
        lhs_shape_addr: usize,
    ) {
        #[cfg(not(feature = "jsvalue-enum"))]
        if self.fast_epoch.get() == ic_epoch
            && self.fast_shapes[0].get() == global_shape_addr
            && self.fast[0].get().proto_depth == 0
        {
            self.fast_realm.set(lhs_shape_addr);
        }
        #[cfg(feature = "jsvalue-enum")]
        let _ = (global_shape_addr, ic_epoch, lhs_shape_addr);
    }

    /// Merged single-lookup fast path for `Opcode::PushGlobalFunc`: validates `fast_epoch`,
    /// `fast_shapes[0] == global_shape_addr`, `proto_depth == 0`, and non-accessor data slot,
    /// returning `(slot_index, cached_func_bits, cached_cb_ptr)` in one check.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn lookup_global_func_entry(
        &self,
        global_shape_addr: usize,
        ic_epoch: u64,
    ) -> Option<(usize, RawJsValueBits, *const crate::vm::CodeBlock)> {
        #[cfg(not(feature = "jsvalue-enum"))]
        if self.fast_epoch.get() == ic_epoch && self.fast_shapes[0].get() == global_shape_addr {
            let entry = self.fast[0].get();
            if entry.proto_depth == 0 && !entry.slot_attrs.is_accessor_descriptor() {
                return Some((entry.slot_index as usize, entry.proto_val, entry.fast_cb));
            }
        }
        #[cfg(feature = "jsvalue-enum")]
        let _ = (global_shape_addr, ic_epoch);
        None
    }

    /// Cached `(func_bits, cb_ptr)` lookup for `Opcode::PushGlobalFunc`, reusing unused
    /// `proto_val` / `fast_cb` fields of a `proto_depth == 0` own-slot entry.
    /// Valid only when `fast_epoch == ic_epoch` and the global slot still holds `func_bits`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn lookup_global_fast_cb(
        &self,
        global_shape_addr: usize,
        ic_epoch: u64,
        func_val: &crate::JsValue,
    ) -> Option<*const crate::vm::CodeBlock> {
        #[cfg(not(feature = "jsvalue-enum"))]
        if self.fast_epoch.get() == ic_epoch && self.fast_shapes[0].get() == global_shape_addr {
            let entry = self.fast[0].get();
            if entry.proto_depth == 0
                && !entry.fast_cb.is_null()
                && entry.proto_val == func_val.to_raw_bits()
            {
                return Some(entry.fast_cb);
            }
        }
        #[cfg(feature = "jsvalue-enum")]
        let _ = (global_shape_addr, ic_epoch, func_val);
        None
    }

    /// Records `(func_bits, cb_ptr)` into `fast[0]` for `Opcode::PushGlobalFunc`.
    #[inline]
    pub(crate) fn record_global_fast_cb(
        &self,
        global_shape_addr: usize,
        ic_epoch: u64,
        func_val: &crate::JsValue,
        cb_ptr: *const crate::vm::CodeBlock,
    ) {
        #[cfg(not(feature = "jsvalue-enum"))]
        if self.fast_epoch.get() == ic_epoch && self.fast_shapes[0].get() == global_shape_addr {
            let mut entry = self.fast[0].get();
            if entry.proto_depth == 0 {
                entry.proto_val = func_val.to_raw_bits();
                entry.fast_cb = cb_ptr;
                self.fast[0].set(entry);
            }
        }
        #[cfg(feature = "jsvalue-enum")]
        let _ = (global_shape_addr, ic_epoch, func_val, cb_ptr);
    }

    /// Attempts an add-property shape-transition cache hit for `shape` using a caller-supplied
    /// `ic_epoch`. Because every prototype on `from_shape`'s chain was marked `is_prototype = true`
    /// when the transition was cached, `entry.epoch == ic_epoch` guarantees the entire prototype
    /// chain is unchanged without walking it.
    #[inline]
    pub(crate) fn get_transition_fast(
        &self,
        shape: &Shape,
        ic_epoch: u64,
    ) -> Option<(Shape, usize)> {
        let slow = self.slow.borrow();
        let transitions = &slow.as_deref()?.transitions;
        if transitions.is_empty() {
            return None;
        }
        let shape_addr = shape.to_addr_usize();
        for entry in transitions {
            if entry.from_shape_addr == shape_addr && entry.epoch == ic_epoch {
                let to_shape = entry.to_shape.upgrade()?;
                return Some((to_shape, entry.slot_index));
            }
        }
        None
    }

    /// Attempts an add-property shape-transition cache hit for `shape`.
    #[inline]
    pub(crate) fn get_transition(&self, shape: &Shape) -> Option<(Shape, usize)> {
        self.get_transition_fast(shape, boa_gc::collection_epoch())
    }

    /// Records an add-property shape transition for `SetPropertyByName` (up to 4 shapes per site).
    pub(crate) fn set_transition(
        &self,
        from_shape: &Shape,
        to_shape: &Shape,
        slot_index: usize,
        proto_shape_addrs: ArrayVec<usize, TRANSITION_PROTO_MAX_DEPTH>,
    ) {
        // Mark every prototype on `from_shape`'s chain so any future prototype mutation
        // bumps `collection_epoch()` and invalidates this transition entry.
        mark_all_protos_on_chain(from_shape);
        let from_shape_addr = from_shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let entry = TransitionCacheEntry {
            from_shape_addr,
            from_shape: WeakShape::from(from_shape),
            to_shape: WeakShape::from(to_shape),
            slot_index,
            epoch,
        };
        drop(proto_shape_addrs);
        let mut slow_guard = self.slow.borrow_mut();
        let slow = slow_guard.get_or_insert_with(|| Box::new(InlineCacheSlow::default()));
        self.has_transitions.set(true);
        for existing in &mut slow.transitions {
            if existing.from_shape_addr == from_shape_addr {
                *existing = entry;
                return;
            }
        }
        if slow.transitions.try_push(entry.clone()).is_err() {
            // Evict stale entries from older epochs first, otherwise replace slot 0.
            if let Some(pos) = slow.transitions.iter().position(|e| e.epoch != epoch) {
                slow.transitions[pos] = entry;
            } else {
                slow.transitions[0] = entry;
            }
        }
    }

    pub(crate) fn set(&self, shape: &Shape, slot: Slot) {
        self.set_in_pic::<false>(shape, slot);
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
        if !self.set_in_pic::<IS_SET>(shape, slot) {
            mega.set::<IS_SET>(shape, &self.name, self.name_hash, slot);
        }
    }

    pub(crate) fn set_proto_chain_with_table<const IS_SET: bool>(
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
            mega.set_proto_chain::<IS_SET>(shape, proto_shapes, &self.name, self.name_hash, slot);
            return;
        }
        if !self.set_proto_chain_in_pic::<IS_SET>(shape, proto_shapes, slot) {
            mega.set_proto_chain::<IS_SET>(shape, proto_shapes, &self.name, self.name_hash, slot);
        }
    }

    /// Records a negative (property-absent) inline-cache hit for `shape` whose entire ordinary
    /// prototype chain was verified not to contain `self.name`.
    pub(crate) fn set_not_found_with_table(&self, shape: &Shape, mega: &mut MegamorphicCache) {
        if self.megamorphic.get() {
            mega.set_not_found(shape, &self.name, self.name_hash);
            return;
        }
        mark_all_protos_on_chain(shape);
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let mut slow_guard = self.slow.borrow_mut();
        let slow = slow_guard.get_or_insert_with(|| Box::new(InlineCacheSlow::default()));
        if slow
            .entries
            .try_push(CacheEntry {
                shape: shape.into(),
                shape_addr,
                slot: Slot::new(),
                proto_shapes: ArrayVec::new(),
                proto_depth: PROTO_DEPTH_NOT_FOUND,
                proto_shape_addrs: [0; PROTO_IC_MAX_DEPTH],
                #[cfg(test)]
                prototype_shape_addr: 0,
                epoch,
            })
            .is_err()
        {
            self.megamorphic.set(true);
            self.invalidate_fast();
            slow.entries.clear();
            drop(slow_guard);
            mega.set_not_found(shape, &self.name, self.name_hash);
            return;
        }
        self.update_fast(
            shape_addr,
            PROTO_DEPTH_NOT_FOUND,
            crate::JsValue::undefined().to_raw_bits(),
            std::ptr::null(),
            0,
            Slot::new(),
            epoch,
        );
    }

    /// Inserts a multi-hop prototype entry into the per-site PIC; returns `false` if full.
    fn set_proto_chain_in_pic<const IS_SET: bool>(
        &self,
        shape: &Shape,
        proto_shapes: &[Shape],
        slot: Slot,
    ) -> bool {
        if self.megamorphic.get() {
            return false;
        }
        let shape_addr = shape.to_addr_usize();
        let mut weak_protos = ArrayVec::new();
        let mut proto_shape_addrs = [0; PROTO_IC_MAX_DEPTH];
        for (i, s) in proto_shapes.iter().enumerate() {
            weak_protos.push(WeakShape::from(s));
            proto_shape_addrs[i] = s.to_addr_usize();
        }
        let proto_depth = proto_shapes.len() as u8;
        mark_proto_chain_depth(shape, proto_shapes.len());
        let (proto_val, fast_cb, cb_realm) = if !IS_SET && !slot.attributes.is_accessor_descriptor()
        {
            with_proto_chain_slot(
                shape,
                proto_depth,
                &proto_shape_addrs,
                slot.index as usize,
                |v| {
                    let (cb, realm) = extract_fast_cb_from_value(v);
                    (v.to_raw_bits(), cb, realm)
                },
            )
            .unwrap_or((RawJsValueBits::EMPTY, std::ptr::null(), 0))
        } else if !IS_SET && slot.attributes.has_get() {
            with_proto_chain_slot(
                shape,
                proto_depth,
                &proto_shape_addrs,
                slot.index as usize,
                |v| (v.to_raw_bits(), std::ptr::null(), 0),
            )
            .unwrap_or((RawJsValueBits::EMPTY, std::ptr::null(), 0))
        } else if IS_SET && slot.attributes.is_accessor_descriptor() && slot.attributes.has_set() {
            with_proto_chain_slot(
                shape,
                proto_depth,
                &proto_shape_addrs,
                slot.index as usize + 1,
                |v| (v.to_raw_bits(), std::ptr::null(), 0),
            )
            .unwrap_or((RawJsValueBits::EMPTY, std::ptr::null(), 0))
        } else {
            (RawJsValueBits::EMPTY, std::ptr::null(), 0)
        };
        let epoch = boa_gc::collection_epoch();
        let mut slow_guard = self.slow.borrow_mut();
        let slow = slow_guard.get_or_insert_with(|| Box::new(InlineCacheSlow::default()));
        if slow
            .entries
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
            self.invalidate_fast();
            slow.entries.clear();
            return false;
        }
        self.update_fast(
            shape_addr,
            proto_depth,
            proto_val,
            fast_cb,
            cb_realm,
            slot,
            epoch,
        );
        true
    }

    /// Inserts into the per-site PIC; returns `false` if the PIC overflowed into megamorphic.
    fn set_in_pic<const IS_SET: bool>(&self, shape: &Shape, slot: Slot) -> bool {
        if self.megamorphic.get() {
            return false;
        }

        let mut proto_shapes = ArrayVec::new();
        let mut proto_shape_addrs = [0; PROTO_IC_MAX_DEPTH];
        let mut proto_val = RawJsValueBits::EMPTY;
        let mut fast_cb = std::ptr::null();
        let mut cb_realm = 0usize;
        let proto_depth = if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
            let Some(prototype_shape) = prototype_shape_of(shape) else {
                // A prototype slot without a prototype cannot be served from the cache.
                return true;
            };
            proto_shape_addrs[0] = prototype_shape.to_addr_usize();
            proto_shapes.push(WeakShape::from(&prototype_shape));
            if !IS_SET && !slot.attributes.is_accessor_descriptor() {
                if let Some((raw, cb, realm)) =
                    with_proto_chain_slot(shape, 1, &proto_shape_addrs, slot.index as usize, |v| {
                        let (cb, realm) = extract_fast_cb_from_value(v);
                        (v.to_raw_bits(), cb, realm)
                    })
                {
                    proto_val = raw;
                    fast_cb = cb;
                    cb_realm = realm;
                }
            } else if !IS_SET && slot.attributes.has_get() {
                if let Some(raw) = with_proto_chain_slot(
                    shape,
                    1,
                    &proto_shape_addrs,
                    slot.index as usize,
                    crate::JsValue::to_raw_bits,
                ) {
                    proto_val = raw;
                }
            } else if IS_SET
                && slot.attributes.is_accessor_descriptor()
                && slot.attributes.has_set()
            {
                if let Some(raw) = with_proto_chain_slot(
                    shape,
                    1,
                    &proto_shape_addrs,
                    slot.index as usize + 1,
                    crate::JsValue::to_raw_bits,
                ) {
                    proto_val = raw;
                }
            }
            1
        } else {
            0
        };

        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let mut slow_guard = self.slow.borrow_mut();
        let slow = slow_guard.get_or_insert_with(|| Box::new(InlineCacheSlow::default()));

        if slow
            .entries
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
            self.megamorphic.set(true);
            self.invalidate_fast();
            slow.entries.clear();
            return false;
        }
        self.update_fast(
            shape_addr,
            proto_depth,
            proto_val,
            fast_cb,
            cb_realm,
            slot,
            epoch,
        );
        true
    }

    /// Returns the cached [`Slot`] if an entry for `shape` exists in the inline cache.
    pub(crate) fn get(&self, shape: &Shape) -> Option<Slot> {
        if self.megamorphic.get() {
            return None;
        }
        self.get_in_pic(shape)
    }

    /// Fast inline 4-way slot lookup for `SetPropertyByName` / `GetPropertyByName` using a
    /// caller-cached `ic_epoch`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn get_slot_fast<const IS_SET: bool>(
        &self,
        shape: &Shape,
        ic_epoch: u64,
        mega: &MegamorphicCache,
    ) -> Option<Slot> {
        let shape_addr = shape.to_addr_usize();
        if self.fast_epoch.get() == ic_epoch {
            let f0 = self.fast[0].get();
            if f0.shape_addr == shape_addr && f0.proto_depth == 0 {
                return Some(f0.slot());
            }
            let f1 = self.fast[1].get();
            if f1.shape_addr == shape_addr && f1.proto_depth == 0 {
                return Some(f1.slot());
            }
            let f2 = self.fast[2].get();
            if f2.shape_addr == shape_addr && f2.proto_depth == 0 {
                return Some(f2.slot());
            }
            let f3 = self.fast[3].get();
            if f3.shape_addr == shape_addr && f3.proto_depth == 0 {
                return Some(f3.slot());
            }
        }
        self.get_with_table_slow::<IS_SET>(shape, shape_addr, ic_epoch, mega)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn get_with_table<const IS_SET: bool>(
        &self,
        shape: &Shape,
        mega: &MegamorphicCache,
    ) -> Option<Slot> {
        self.get_slot_fast::<IS_SET>(shape, boa_gc::collection_epoch(), mega)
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
        if self.fast_epoch.get() == epoch {
            for cell in &self.fast {
                let entry = cell.get();
                if entry.shape_addr == shape_addr {
                    if entry.proto_depth <= 1 {
                        return Some(entry.slot());
                    }
                    return None;
                }
            }
        }
        self.get_in_pic_slow(shape, shape_addr, epoch)
    }

    #[inline]
    fn get_in_pic(&self, shape: &Shape) -> Option<Slot> {
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        if self.fast_epoch.get() == epoch {
            for cell in &self.fast {
                let entry = cell.get();
                if entry.shape_addr == shape_addr {
                    if entry.proto_depth <= 1 {
                        return Some(entry.slot());
                    }
                    return None;
                }
            }
        }
        self.get_in_pic_slow(shape, shape_addr, epoch)
    }

    fn get_in_pic_slow(&self, shape: &Shape, shape_addr: usize, epoch: u64) -> Option<Slot> {
        {
            let slow = self.slow.borrow();
            let entries = &slow.as_deref()?.entries;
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
                    let (proto_val, fast_cb, cb_realm) = if entry.proto_depth == 1
                        && !entry.slot.attributes.is_accessor_descriptor()
                    {
                        with_proto_chain_slot(
                            shape,
                            1,
                            &entry.proto_shape_addrs,
                            entry.slot.index as usize,
                            |v| {
                                let (cb, realm) = extract_fast_cb_from_value(v);
                                (v.to_raw_bits(), cb, realm)
                            },
                        )
                        .unwrap_or((
                            RawJsValueBits::EMPTY,
                            std::ptr::null(),
                            0,
                        ))
                    } else {
                        (RawJsValueBits::EMPTY, std::ptr::null(), 0)
                    };
                    self.update_fast(
                        shape_addr,
                        entry.proto_depth,
                        proto_val,
                        fast_cb,
                        cb_realm,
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

    /// Monomorphic/4-way fast lookup that passes a borrowed `&JsValue` to `f` without cloning the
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
        if self.fast_epoch.get() == epoch {
            for cell in &self.fast {
                let entry = cell.get();
                if entry.shape_addr == shape_addr {
                    if entry.proto_depth == 0 {
                        let idx = entry.slot_index as usize;
                        debug_assert!(idx < object.properties().storage.len());
                        return Some(f(entry.slot(), unsafe {
                            object.properties().storage.get_unchecked(idx)
                        }));
                    }
                    if !entry.proto_val.is_empty() {
                        #[cfg(not(feature = "jsvalue-enum"))]
                        {
                            let borrowed =
                                unsafe { crate::JsValue::from_raw_bits_borrowed(entry.proto_val) };
                            return Some(f(entry.slot(), &borrowed));
                        }
                    }
                    return None;
                }
            }
        }
        None
    }

    /// Like [`Self::with_value_ref`], but also checks the [`MegamorphicCache`] when the site
    /// has transitioned to megamorphic, using a caller-supplied `epoch`.
    #[inline]
    pub(crate) fn with_value_ref_with_mega<R>(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        epoch: u64,
        mega: &MegamorphicCache,
        f: impl FnOnce(Slot, &crate::JsValue) -> R,
    ) -> Option<R> {
        let shape = object.shape();
        let shape_addr = shape.to_addr_usize();
        if self.fast_epoch.get() == epoch {
            for cell in &self.fast {
                let entry = cell.get();
                if entry.shape_addr == shape_addr {
                    if entry.proto_depth == 0 {
                        let idx = entry.slot_index as usize;
                        debug_assert!(idx < object.properties().storage.len());
                        return Some(f(entry.slot(), unsafe {
                            object.properties().storage.get_unchecked(idx)
                        }));
                    }
                    if !entry.proto_val.is_empty() {
                        #[cfg(not(feature = "jsvalue-enum"))]
                        {
                            let borrowed =
                                unsafe { crate::JsValue::from_raw_bits_borrowed(entry.proto_val) };
                            return Some(f(entry.slot(), &borrowed));
                        }
                    }
                    return None;
                }
            }
        }
        if self.megamorphic.get() {
            return mega.with_value(object, &self.name, self.name_hash, epoch, f);
        }
        None
    }

    /// Fast combined lookup + value read for `GetPropertyByName` using a caller-cached `ic_epoch`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn get_value_fast(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        ic_epoch: u64,
        mega: &MegamorphicCache,
    ) -> Option<(Slot, crate::JsValue)> {
        let shape = object.shape();
        let shape_addr = shape.to_addr_usize();
        if let Some(entry) = self.lookup_fast_slot(shape_addr, ic_epoch) {
            if entry.proto_depth == 0 {
                let idx = entry.slot_index as usize;
                debug_assert!(idx < object.properties().storage.len());
                let val = unsafe { object.properties().storage.get_unchecked(idx).clone() };
                return Some((entry.slot(), val));
            }
            if !entry.proto_val.is_empty() {
                #[cfg(not(feature = "jsvalue-enum"))]
                {
                    let borrowed =
                        unsafe { crate::JsValue::from_raw_bits_borrowed(entry.proto_val) };
                    return Some((entry.slot(), (*borrowed).clone()));
                }
            }
        }
        if self.megamorphic.get() {
            return mega.with_value(object, &self.name, self.name_hash, ic_epoch, |slot, v| {
                (slot, v.clone())
            });
        }
        self.get_value_with_table_slow(object, shape, shape_addr, ic_epoch, mega)
    }

    /// Fast combined lookup + value read for `GetPropertyByName`: validates and reads
    /// own or prototype properties (up to depth 4).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn get_value_with_table(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        mega: &MegamorphicCache,
    ) -> Option<(Slot, crate::JsValue)> {
        self.get_value_fast(object, boa_gc::collection_epoch(), mega)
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
        if self.megamorphic.get() {
            return mega.with_value(object, &self.name, self.name_hash, epoch, |slot, v| {
                (slot, v.clone())
            });
        }

        {
            let slow = self.slow.borrow();
            let entries = &slow.as_deref()?.entries;
            let mut has_stale = false;
            for entry in entries.iter() {
                if entry.is_for(shape_addr, epoch) {
                    if entry.proto_depth == PROTO_DEPTH_NOT_FOUND {
                        if entry.epoch == epoch {
                            self.update_fast(
                                shape_addr,
                                PROTO_DEPTH_NOT_FOUND,
                                crate::JsValue::undefined().to_raw_bits(),
                                std::ptr::null(),
                                0,
                                Slot::new(),
                                epoch,
                            );
                            return Some((Slot::new(), crate::JsValue::undefined()));
                        }
                        has_stale = true;
                        break;
                    }
                    if entry.proto_depth > 0 {
                        if entry.epoch != epoch
                            && entry.proto_shapes.iter().any(|cached| !cached.is_alive())
                        {
                            has_stale = true;
                            break;
                        }
                        let proto_res = with_proto_chain_slot(
                            shape,
                            entry.proto_depth,
                            &entry.proto_shape_addrs,
                            entry.slot.index as usize,
                            |v| {
                                let (raw, cb, realm) =
                                    if !entry.slot.attributes.is_accessor_descriptor() {
                                        let (cb, realm) = extract_fast_cb_from_value(v);
                                        (v.to_raw_bits(), cb, realm)
                                    } else if entry.slot.attributes.has_get() {
                                        (v.to_raw_bits(), std::ptr::null(), 0)
                                    } else {
                                        (RawJsValueBits::EMPTY, std::ptr::null(), 0)
                                    };
                                (raw, cb, realm, v.clone())
                            },
                        );
                        if let Some((proto_val, fast_cb, cb_realm, val)) = proto_res {
                            self.update_fast(
                                shape_addr,
                                entry.proto_depth,
                                proto_val,
                                fast_cb,
                                cb_realm,
                                entry.slot,
                                epoch,
                            );
                            return Some((entry.slot, val));
                        }
                        has_stale = true;
                        break;
                    }
                    self.update_fast(
                        shape_addr,
                        0,
                        RawJsValueBits::EMPTY,
                        std::ptr::null(),
                        0,
                        entry.slot,
                        epoch,
                    );
                    let idx = entry.slot.index as usize;
                    debug_assert!(idx < object.properties().storage.len());
                    let val = unsafe { object.properties().storage.get_unchecked(idx).clone() };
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
        if depth == PROTO_DEPTH_NOT_FOUND {
            return Some((Slot::new(), crate::JsValue::undefined()));
        }
        let val = if depth > 0 {
            with_proto_chain_slot(shape, depth, &addrs, slot.index as usize, Clone::clone)?
        } else {
            object.properties().storage[slot.index as usize].clone()
        };
        Some((slot, val))
    }

    /// Fast combined lookup for `SetPropertyByName` / `SetThisPropertyByName` using a caller-cached
    /// `ic_epoch`:
    /// - Own or depth-1 data slots: returns `Some((slot, None))` without reading storage.
    /// - Own or multi-hop (depth 1..=6) prototype accessor slots: returns `Some((slot, Some(setter)))`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn get_setter_fast(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        ic_epoch: u64,
        mega: &MegamorphicCache,
    ) -> Option<(Slot, Option<crate::JsValue>)> {
        let shape = object.shape();
        let shape_addr = shape.to_addr_usize();
        if let Some(entry) = self.lookup_fast_slot(shape_addr, ic_epoch) {
            if entry.proto_depth == 0 {
                if !entry.slot_attrs.is_accessor_descriptor() {
                    return Some((entry.slot(), None));
                }
                let setter = object.properties().storage[entry.slot_index as usize + 1].clone();
                return Some((entry.slot(), Some(setter)));
            }
            if entry.slot_attrs.is_accessor_descriptor() {
                if !entry.proto_val.is_empty() {
                    #[cfg(not(feature = "jsvalue-enum"))]
                    {
                        let borrowed =
                            unsafe { crate::JsValue::from_raw_bits_borrowed(entry.proto_val) };
                        return Some((entry.slot(), Some((*borrowed).clone())));
                    }
                }
            } else if entry.proto_depth == 1 {
                return Some((entry.slot(), None));
            }
        }
        self.get_setter_with_table_slow(object, shape, shape_addr, ic_epoch, mega)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn get_setter_with_table(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        mega: &MegamorphicCache,
    ) -> Option<(Slot, Option<crate::JsValue>)> {
        self.get_setter_fast(object, boa_gc::collection_epoch(), mega)
    }

    #[inline(never)]
    fn get_setter_with_table_slow(
        &self,
        object: &crate::object::Object<crate::object::ErasedObjectData>,
        shape: &Shape,
        shape_addr: usize,
        epoch: u64,
        mega: &MegamorphicCache,
    ) -> Option<(Slot, Option<crate::JsValue>)> {
        if self.megamorphic.get() {
            return mega.get_setter(object, &self.name, self.name_hash, epoch);
        }

        {
            let slow = self.slow.borrow();
            let entries = &slow.as_deref()?.entries;
            let mut has_stale = false;
            for entry in entries.iter() {
                if entry.is_for(shape_addr, epoch) {
                    if entry.proto_depth == PROTO_DEPTH_NOT_FOUND {
                        return None;
                    }
                    if entry.proto_depth > 0 {
                        if !entry.slot.attributes.is_accessor_descriptor() && entry.proto_depth > 1
                        {
                            return None;
                        }
                        if entry.epoch != epoch
                            && entry.proto_shapes.iter().any(|cached| !cached.is_alive())
                        {
                            has_stale = true;
                            break;
                        }
                        if entry.slot.attributes.is_accessor_descriptor() {
                            if let Some((raw, setter)) = with_proto_chain_slot(
                                shape,
                                entry.proto_depth,
                                &entry.proto_shape_addrs,
                                entry.slot.index as usize + 1,
                                |v| {
                                    let raw = if entry.slot.attributes.has_set() {
                                        v.to_raw_bits()
                                    } else {
                                        RawJsValueBits::EMPTY
                                    };
                                    (raw, v.clone())
                                },
                            ) {
                                self.update_fast(
                                    shape_addr,
                                    entry.proto_depth,
                                    raw,
                                    std::ptr::null(),
                                    0,
                                    entry.slot,
                                    epoch,
                                );
                                return Some((entry.slot, Some(setter)));
                            }
                            has_stale = true;
                            break;
                        }
                        if validate_proto_chain_addrs(shape, 1, &entry.proto_shape_addrs) {
                            mark_proto_chain_depth(shape, 1);
                            self.update_fast(
                                shape_addr,
                                1,
                                RawJsValueBits::EMPTY,
                                std::ptr::null(),
                                0,
                                entry.slot,
                                epoch,
                            );
                            return Some((entry.slot, None));
                        }
                        has_stale = true;
                        break;
                    }
                    self.update_fast(
                        shape_addr,
                        0,
                        RawJsValueBits::EMPTY,
                        std::ptr::null(),
                        0,
                        entry.slot,
                        epoch,
                    );
                    if entry.slot.attributes.is_accessor_descriptor() {
                        let setter =
                            object.properties().storage[entry.slot.index as usize + 1].clone();
                        return Some((entry.slot, Some(setter)));
                    }
                    return Some((entry.slot, None));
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
        if depth == 0 {
            if slot.attributes.is_accessor_descriptor() {
                let setter = object.properties().storage[slot.index as usize + 1].clone();
                return Some((slot, Some(setter)));
            }
            return Some((slot, None));
        }
        if slot.attributes.is_accessor_descriptor() {
            let setter =
                with_proto_chain_slot(shape, depth, &addrs, slot.index as usize + 1, Clone::clone)?;
            return Some((slot, Some(setter)));
        }
        if depth == 1 && validate_proto_chain_addrs(shape, 1, &addrs) {
            return Some((slot, None));
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn cleanup_pic(
        &self,
        shape: &Shape,
        shape_addr: usize,
        epoch: u64,
    ) -> Option<(Slot, u8, [usize; PROTO_IC_MAX_DEPTH])> {
        self.invalidate_fast();
        let mut slow_guard = self.slow.borrow_mut();
        let entries = &mut slow_guard.as_deref_mut()?.entries;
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

    #[cfg(test)]
    pub(crate) fn entry_count(&self) -> usize {
        self.slow.borrow().as_deref().map_or(0, |s| s.entries.len())
    }
}
