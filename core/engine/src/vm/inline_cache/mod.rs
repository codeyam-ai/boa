use arrayvec::ArrayVec;
use itertools::Itertools;
use std::{cell::Cell, fmt};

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

    /// Multiple cached shape-to-slot entries.
    pub(crate) entries: GcRefCell<ArrayVec<CacheEntry, PIC_CAPACITY>>,

    /// Whether this access site has seen too many shapes and should no longer be cached.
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
        Self {
            name,
            entries: GcRefCell::new(ArrayVec::new()),
            megamorphic: Cell::new(false),
        }
    }

    pub(crate) fn set(&self, shape: &Shape, slot: Slot) {
        if self.megamorphic.get() {
            return;
        }

        let (prototype_shape, prototype_shape_addr) =
            if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                let Some(prototype_shape) = prototype_shape_of(shape) else {
                    // A prototype slot without a prototype cannot be served from the cache.
                    return;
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
            // Polymorphic cache is full, transition to megamorphic.
            self.megamorphic.set(true);
            entries.clear();
        }
    }

    /// Returns the cached [`Slot`] if an entry for `shape` exists in the inline cache.
    ///
    /// A hit is an address compare plus a liveness check: no shape reference is taken.
    /// A prototype entry is also checked against the prototype's current shape. Stale
    /// entries are dropped on the way.
    pub(crate) fn get(&self, shape: &Shape) -> Option<Slot> {
        if self.megamorphic.get() {
            return None;
        }

        let shape_addr = shape.to_addr_usize();
        let mut entries = self.entries.borrow_mut();
        let mut i = 0;
        while i < entries.len() {
            let entry = &entries[i];
            if entry.is_for(shape_addr) {
                if entry.is_prototype_stale(shape) {
                    // The prototype was reshaped since this entry was recorded: its
                    // cached slot may now be out of bounds or point at another property.
                    entries.swap_remove(i);
                    return None;
                }
                return Some(entry.slot);
            }
            if entry.shape.is_alive() {
                i += 1;
            } else {
                // Opportunistically clean up stale weak shapes.
                entries.swap_remove(i);
            }
        }
        None
    }
}
