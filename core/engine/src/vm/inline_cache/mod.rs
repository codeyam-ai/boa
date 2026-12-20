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
    object::shape::{
        Shape, WeakShape,
        slot::{Slot, SlotAttributes},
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
            let valid_proto = shape.prototype().is_some_and(|prototype| {
                prototype.borrow().shape().to_addr_usize() == entry.prototype_shape_addr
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
}

impl CacheEntry {
    /// Whether this entry was recorded for `shape`, the live shape at `shape_addr`.
    ///
    /// A live allocation has a unique address, so an entry whose shape is still alive
    /// and was recorded at the same address is the same shape.
    #[inline]
    fn is_for(&self, shape_addr: usize) -> bool {
        self.shape_addr == shape_addr && self.shape.is_alive()
    }

    /// Whether this is a prototype entry whose prototype no longer has the shape it had when
    /// the entry was recorded.
    fn is_prototype_stale(&self, shape: &Shape) -> bool {
        let Some(cached) = &self.prototype_shape else {
            return false;
        };
        if !cached.is_alive() {
            return true;
        }
        shape.prototype().is_none_or(|prototype| {
            prototype.borrow().shape().to_addr_usize() != self.prototype_shape_addr
        })
    }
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

    /// Whether this access site has seen too many shapes and probes the megamorphic table.
    #[unsafe_ignore_trace]
    pub(crate) megamorphic: Cell<bool>,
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
            megamorphic: Cell::new(false),
        }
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

        let mut entries = self.entries.borrow_mut();

        // Add a new entry if there's space.
        if entries
            .try_push(CacheEntry {
                shape: shape.into(),
                shape_addr: shape.to_addr_usize(),
                slot,
                prototype_shape,
                prototype_shape_addr,
            })
            .is_err()
        {
            // Polymorphic cache is full: transition to megamorphic.
            self.megamorphic.set(true);
            entries.clear();
            return false;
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
        {
            let entries = self.entries.borrow();
            let mut has_stale = false;
            for entry in entries.iter() {
                if entry.is_for(shape_addr) {
                    if entry.is_prototype_stale(shape) {
                        has_stale = true;
                        break;
                    }
                    return Some(entry.slot);
                }
                if !entry.shape.is_alive() {
                    has_stale = true;
                }
            }
            if !has_stale {
                return None;
            }
        }
        self.cleanup_pic(shape, shape_addr)
    }

    #[cold]
    #[inline(never)]
    fn cleanup_pic(&self, shape: &Shape, shape_addr: usize) -> Option<Slot> {
        let mut entries = self.entries.borrow_mut();
        let mut i = 0;
        while i < entries.len() {
            let entry = &entries[i];
            if entry.is_for(shape_addr) {
                if entry.is_prototype_stale(shape) {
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
