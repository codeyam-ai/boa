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

#[cfg(test)]
mod tests;

pub(crate) const PIC_CAPACITY: usize = 4;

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
    prototype_shape_addr: usize,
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
            prototype_shape_addr: 0,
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
        if entry.slot.attributes.contains(SlotAttributes::PROTOTYPE) {
            let valid_proto = shape.with_prototype(|prototype| {
                prototype.is_some_and(|prototype| {
                    prototype.borrow().shape().to_addr_usize() == entry.prototype_shape_addr
                })
            });
            if !valid_proto {
                return None;
            }
        }
        Some(entry.slot)
    }

    #[inline]
    pub(crate) fn set<const IS_SET: bool>(
        &mut self,
        shape: &Shape,
        name: &JsString,
        name_hash: u64,
        slot: Slot,
    ) {
        let prototype_shape_addr = if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
            let Some(prototype_shape) = prototype_shape_of(shape) else {
                return;
            };
            prototype_shape.to_addr_usize()
        } else {
            0
        };

        let table = self.entries.get_or_insert_with(|| {
            vec![MegamorphicEntry::empty(); MEGAMORPHIC_CACHE_SIZE].into_boxed_slice()
        });
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        let idx = megamorphic_index(shape_addr, name_hash, IS_SET);
        let entry = &mut table[idx];
        entry.epoch = epoch;
        entry.shape_addr = shape_addr;
        entry.prototype_shape_addr = prototype_shape_addr;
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
    /// For a slot found on the prototype ([`SlotAttributes::PROTOTYPE`]), the shape the
    /// prototype had when the entry was recorded.
    ///
    /// The entry is keyed on the receiver's shape, which does not change when the prototype's
    /// own properties are deleted or reconfigured. Those operations give the prototype a new
    /// unique shape (and may shift its storage), so a hit is only valid while the prototype
    /// still has this shape.
    pub(crate) prototype_shape: Option<WeakShape>,
    /// The address of [`Self::prototype_shape`] when the entry was recorded (0 for none).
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

    /// Whether this is a prototype entry whose prototype no longer has the shape it had when
    /// the entry was recorded.
    #[inline]
    fn is_prototype_stale(&self, shape: &Shape, epoch: u64) -> bool {
        if self.prototype_shape_addr == 0 {
            return false;
        }
        if self.epoch != epoch
            && self
                .prototype_shape
                .as_ref()
                .is_none_or(|cached| !cached.is_alive())
        {
            return true;
        }
        shape.with_prototype(|prototype| {
            prototype.is_none_or(|prototype| {
                prototype.borrow().shape().to_addr_usize() != self.prototype_shape_addr
            })
        })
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
    mono_proto_shape_addr: Cell<usize>,
    #[unsafe_ignore_trace]
    mono_slot: Cell<Slot>,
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
            mono_proto_shape_addr: Cell::new(0),
            mono_slot: Cell::new(Slot::new()),
        }
    }

    #[inline]
    fn invalidate_mono(&self) {
        self.mono_epoch.set(u64::MAX);
        self.mono_shape_addr.set(0);
    }

    #[inline]
    fn update_mono(&self, shape_addr: usize, proto_shape_addr: usize, slot: Slot, epoch: u64) {
        self.mono_shape_addr.set(shape_addr);
        self.mono_proto_shape_addr.set(proto_shape_addr);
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

    /// Inserts into the per-site PIC; returns `false` if the PIC overflowed into megamorphic.
    fn set_in_pic(&self, shape: &Shape, slot: Slot) -> bool {
        if self.megamorphic.get() {
            return false;
        }

        let (prototype_shape, prototype_shape_addr) =
            if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                let Some(prototype_shape) = prototype_shape_of(shape) else {
                    // A prototype slot without a prototype cannot be served from the cache.
                    return true;
                };
                (
                    Some(WeakShape::from(&prototype_shape)),
                    prototype_shape.to_addr_usize(),
                )
            } else {
                (None, 0)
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
                prototype_shape,
                prototype_shape_addr,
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
            self.update_mono(shape_addr, prototype_shape_addr, slot, epoch);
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

    #[inline]
    pub(crate) fn get_with_table<const IS_SET: bool>(
        &self,
        shape: &Shape,
        mega: &MegamorphicCache,
    ) -> Option<Slot> {
        if self.megamorphic.get() {
            return mega.get::<IS_SET>(shape, &self.name, self.name_hash);
        }
        self.get_in_pic(shape)
    }

    #[inline]
    fn get_in_pic(&self, shape: &Shape) -> Option<Slot> {
        let shape_addr = shape.to_addr_usize();
        let epoch = boa_gc::collection_epoch();
        if self.mono_shape_addr.get() == shape_addr && self.mono_epoch.get() == epoch {
            let proto_addr = self.mono_proto_shape_addr.get();
            if proto_addr == 0 {
                return Some(self.mono_slot.get());
            }
            let valid_proto = shape.with_prototype(|prototype| {
                prototype.is_some_and(|prototype| {
                    prototype.borrow().shape().to_addr_usize() == proto_addr
                })
            });
            if valid_proto {
                return Some(self.mono_slot.get());
            }
            self.invalidate_mono();
        }
        {
            let entries = self.entries.borrow();
            let mut has_stale = false;
            for entry in entries.iter() {
                if entry.is_for(shape_addr, epoch) {
                    if entry.is_prototype_stale(shape, epoch) {
                        has_stale = true;
                        break;
                    }
                    if entries.len() == 1 {
                        self.update_mono(shape_addr, entry.prototype_shape_addr, entry.slot, epoch);
                    }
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
        self.cleanup_pic(shape, shape_addr, epoch)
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
            let proto_addr = self.mono_proto_shape_addr.get();
            if proto_addr == 0 {
                return Some(f(slot, &object.properties().storage[slot.index as usize]));
            }
            if let Some(res) = shape.with_prototype(|prototype| {
                let prototype = prototype?.borrow();
                if prototype.shape().to_addr_usize() != proto_addr {
                    return None;
                }
                Some(f(
                    slot,
                    &prototype.properties().storage[slot.index as usize],
                ))
            }) {
                return Some(res);
            }
            self.invalidate_mono();
        }
        None
    }

    /// Fast combined lookup + value read for `GetPropertyByName`: validates and reads
    /// prototype properties in a single `prototype.borrow()` instead of borrowing twice.
    #[inline]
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
            let proto_addr = self.mono_proto_shape_addr.get();
            if proto_addr == 0 {
                return Some((
                    slot,
                    object.properties().storage[slot.index as usize].clone(),
                ));
            }
            if let Some(val) = shape.with_prototype(|prototype| {
                let prototype = prototype?.borrow();
                if prototype.shape().to_addr_usize() != proto_addr {
                    return None;
                }
                Some(prototype.properties().storage[slot.index as usize].clone())
            }) {
                return Some((slot, val));
            }
            self.invalidate_mono();
        }

        if self.megamorphic.get() {
            let slot = mega.get::<false>(shape, &self.name, self.name_hash)?;
            let val = if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                shape.with_prototype(|prototype| {
                    let prototype = prototype.expect("prototype should have value").borrow();
                    prototype.properties().storage[slot.index as usize].clone()
                })
            } else {
                object.properties().storage[slot.index as usize].clone()
            };
            return Some((slot, val));
        }

        {
            let entries = self.entries.borrow();
            let mut has_stale = false;
            for entry in entries.iter() {
                if entry.is_for(shape_addr, epoch) {
                    if entry.prototype_shape_addr != 0 {
                        if entry.epoch != epoch
                            && entry
                                .prototype_shape
                                .as_ref()
                                .is_none_or(|cached| !cached.is_alive())
                        {
                            has_stale = true;
                            break;
                        }
                        let proto_val = shape.with_prototype(|prototype| {
                            let prototype = prototype?.borrow();
                            if prototype.shape().to_addr_usize() != entry.prototype_shape_addr {
                                return None;
                            }
                            Some(prototype.properties().storage[entry.slot.index as usize].clone())
                        });
                        if let Some(val) = proto_val {
                            if entries.len() == 1 {
                                self.update_mono(
                                    shape_addr,
                                    entry.prototype_shape_addr,
                                    entry.slot,
                                    epoch,
                                );
                            }
                            return Some((entry.slot, val));
                        }
                        has_stale = true;
                        break;
                    }
                    if entries.len() == 1 {
                        self.update_mono(shape_addr, 0, entry.slot, epoch);
                    }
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
        let slot = self.cleanup_pic(shape, shape_addr, epoch)?;
        let val = if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
            shape.with_prototype(|prototype| {
                let prototype = prototype.expect("prototype should have value").borrow();
                prototype.properties().storage[slot.index as usize].clone()
            })
        } else {
            object.properties().storage[slot.index as usize].clone()
        };
        Some((slot, val))
    }

    #[cold]
    #[inline(never)]
    fn cleanup_pic(&self, shape: &Shape, shape_addr: usize, epoch: u64) -> Option<Slot> {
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
                return Some(entry.slot);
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
