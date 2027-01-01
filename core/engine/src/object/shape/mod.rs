//! Implements object shapes.

pub(crate) mod property_table;
mod root_shape;
pub(crate) mod shared_shape;
pub(crate) mod slot;
pub(crate) mod unique_shape;

pub use root_shape::RootShape;
pub use shared_shape::SharedShape;
pub(crate) use unique_shape::UniqueShape;

use std::fmt::Debug;

use boa_gc::{Finalize, Trace};

use crate::property::PropertyKey;

use self::{
    shared_shape::{TransitionKey, WeakSharedShape},
    slot::Slot,
    unique_shape::WeakUniqueShape,
};

use super::JsPrototype;

/// Action to be performed after a property attribute change
//
// Example: of { get/set x() { ... }, y: ... } into { x: ..., y: ... }
//
//                 0       1       2
//    Storage: | get x | set x |   y   |
//
// We delete at position of x which is index 0 (it spans two elements) + 1:
//
//                 0      1
//    Storage: |   x  |   y   |
pub(crate) enum ChangeTransitionAction {
    /// Do nothing to storage.
    Nothing,

    /// Remove element at (index + 1) from storage.
    Remove,

    /// Insert element at (index + 1) into storage.
    Insert,
}

/// The result of a change property attribute transition.
pub(crate) struct ChangeTransition<T> {
    /// The shape after transition.
    pub(crate) shape: T,

    /// The needed action to be performed after transition to the object storage.
    pub(crate) action: ChangeTransitionAction,
}

/// Represents the shape of an object packed into a single pointer word.
///
/// Bit 0 is `0` for a [`SharedShape`] (`Gc<shared_shape::Inner>`) and `1` for a
/// [`UniqueShape`] (`Gc<unique_shape::Inner>`), keeping `size_of::<Shape>() == 8`
/// and making [`Shape::to_addr_usize`] a single branchless register read.
#[derive(Finalize)]
pub struct Shape {
    tagged: std::ptr::NonNull<u8>,
}

const _: () = assert!(size_of::<Shape>() == size_of::<usize>());

const UNIQUE_SHAPE_TAG: usize = 1;

enum ShapeRef<'a> {
    Shared(&'a SharedShape),
    Unique(std::mem::ManuallyDrop<UniqueShape>),
}

impl Shape {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn as_ref(&self) -> ShapeRef<'_> {
        if ((self.tagged.as_ptr() as usize) & UNIQUE_SHAPE_TAG) == 0 {
            // SAFETY: `SharedShape` is `#[repr(transparent)]` over `Gc<shared_shape::Inner>`,
            // which has the same layout as `NonNull<u8>` when tag bit 0 is clear.
            ShapeRef::Shared(unsafe { &*(&raw const self.tagged).cast::<SharedShape>() })
        } else {
            // SAFETY: Clearing tag bit 0 yields the aligned non-null `GcBox` pointer from
            // `UniqueShape::into_raw_nonnull`. `ManuallyDrop` borrows without changing refcount.
            let raw = self.tagged.map_addr(|a| unsafe {
                std::num::NonZeroUsize::new_unchecked(a.get() & !UNIQUE_SHAPE_TAG)
            });
            ShapeRef::Unique(std::mem::ManuallyDrop::new(unsafe {
                UniqueShape::from_raw_nonnull(raw)
            }))
        }
    }
}

impl Debug for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.as_ref() {
            ShapeRef::Shared(s) => f.debug_tuple("Shape::Shared").field(s).finish(),
            ShapeRef::Unique(u) => f.debug_tuple("Shape::Unique").field(&*u).finish(),
        }
    }
}

impl Clone for Shape {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn clone(&self) -> Self {
        match self.as_ref() {
            ShapeRef::Shared(s) => s.clone().into(),
            ShapeRef::Unique(u) => (*u).clone().into(),
        }
    }
}

impl Drop for Shape {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn drop(&mut self) {
        // Both `SharedShape` and `UniqueShape` hold only a `Gc<...>` handle; during GC sweep
        // dropping them is a no-op, so skip invoking `Gc::drop` / `finalizer_safe_slow`.
        if !boa_gc::is_sweeping_thread() {
            if ((self.tagged.as_ptr() as usize) & UNIQUE_SHAPE_TAG) == 0 {
                // SAFETY: `self.tagged` owns a `SharedShape` refcount and is never used after Drop.
                drop(unsafe { SharedShape::from_raw_nonnull(self.tagged) });
            } else {
                // SAFETY: Clearing tag bit 0 restores the owned `UniqueShape` pointer.
                let raw = self.tagged.map_addr(|a| unsafe {
                    std::num::NonZeroUsize::new_unchecked(a.get() & !UNIQUE_SHAPE_TAG)
                });
                drop(unsafe { UniqueShape::from_raw_nonnull(raw) });
            }
        }
    }
}

// SAFETY: Delegates directly to the tagged `SharedShape` or `UniqueShape` `Gc` handle.
unsafe impl Trace for Shape {
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        false
    }

    #[inline]
    fn needs_finalize() -> bool
    where
        Self: Sized,
    {
        true
    }

    #[inline]
    fn value_has_custom_finalizer(&self) -> bool {
        false
    }

    #[inline]
    fn value_needs_finalize(&self) -> bool {
        true
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        match self.as_ref() {
            ShapeRef::Shared(s) => unsafe { s.trace(tracer) },
            ShapeRef::Unique(u) => unsafe { (*u).trace(tracer) },
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn trace_non_roots(&self) {
        match self.as_ref() {
            ShapeRef::Shared(s) => unsafe { s.trace_non_roots() },
            ShapeRef::Unique(u) => unsafe { (*u).trace_non_roots() },
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn trace_non_roots_minor(&self) {
        match self.as_ref() {
            ShapeRef::Shared(s) => unsafe { s.trace_non_roots_minor() },
            ShapeRef::Unique(u) => unsafe { (*u).trace_non_roots_minor() },
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn run_finalizer(&self) {
        match self.as_ref() {
            ShapeRef::Shared(s) => s.run_finalizer(),
            ShapeRef::Unique(u) => (*u).run_finalizer(),
        }
    }
}

impl Default for Shape {
    #[inline]
    fn default() -> Self {
        UniqueShape::default().into()
    }
}

impl Shape {
    /// The max transition count of a [`SharedShape`] from the root node,
    /// before the shape will be converted into a [`UniqueShape`]
    ///
    /// NOTE: This only applies to [`SharedShape`].
    const TRANSITION_COUNT_MAX: u16 = 1024;

    /// Returns `true` if it's a shared shape, `false` otherwise.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn is_shared(&self) -> bool {
        ((self.tagged.as_ptr() as usize) & UNIQUE_SHAPE_TAG) == 0
    }

    /// Returns `true` if it's a unique shape, `false` otherwise.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn is_unique(&self) -> bool {
        ((self.tagged.as_ptr() as usize) & UNIQUE_SHAPE_TAG) != 0
    }

    /// Returns `false` if this shape is guaranteed to have zero `PropertyKey::Symbol` own keys.
    #[inline]
    #[must_use]
    pub fn may_have_symbol_keys(&self) -> bool {
        match self.as_ref() {
            ShapeRef::Shared(shape) => shape
                .flags()
                .contains(shared_shape::ShapeFlags::HAS_SYMBOL_KEY),
            ShapeRef::Unique(_) => true,
        }
    }

    pub(crate) fn as_unique(&self) -> Option<UniqueShape> {
        match self.as_ref() {
            ShapeRef::Shared(_) => None,
            ShapeRef::Unique(shape) => Some((*shape).clone()),
        }
    }

    /// Create an insert property transitions returning the new transitioned [`Shape`].
    ///
    /// NOTE: This assumes that there is no property with the given key!
    pub(crate) fn insert_property_transition(&self, key: TransitionKey) -> Self {
        match self.as_ref() {
            ShapeRef::Shared(shape) => {
                let shape = shape.insert_property_transition(key);
                if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                    return shape.to_unique().into();
                }
                shape.into()
            }
            ShapeRef::Unique(shape) => shape.insert_property_transition(key).into(),
        }
    }

    /// Create a change attribute property transitions returning [`ChangeTransition`] containing the new [`Shape`]
    /// and actions to be performed
    ///
    /// NOTE: This assumes that there already is a property with the given key!
    pub(crate) fn change_attributes_transition(
        &self,
        key: TransitionKey,
    ) -> ChangeTransition<Self> {
        match self.as_ref() {
            ShapeRef::Shared(shape) => {
                let change_transition = shape.change_attributes_transition(key);
                let shape =
                    if change_transition.shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                        change_transition.shape.to_unique().into()
                    } else {
                        change_transition.shape.into()
                    };
                ChangeTransition {
                    shape,
                    action: change_transition.action,
                }
            }
            ShapeRef::Unique(shape) => shape.change_attributes_transition(&key),
        }
    }

    /// Remove a property property from the [`Shape`] returning the new transitioned [`Shape`].
    ///
    /// NOTE: This assumes that there already is a property with the given key!
    pub(crate) fn remove_property_transition(&self, key: &PropertyKey) -> Self {
        match self.as_ref() {
            ShapeRef::Shared(shape) => {
                let shape = shape.remove_property_transition(key);
                if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                    return shape.to_unique().into();
                }
                shape.into()
            }
            ShapeRef::Unique(shape) => shape.remove_property_transition(key).into(),
        }
    }

    /// Create a prototype transitions returning the new transitioned [`Shape`].
    pub(crate) fn change_prototype_transition(&self, prototype: JsPrototype) -> Self {
        match self.as_ref() {
            ShapeRef::Shared(shape) => {
                let shape = shape.change_prototype_transition(prototype);
                if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                    return shape.to_unique().into();
                }
                shape.into()
            }
            ShapeRef::Unique(shape) => shape.change_prototype_transition(prototype).into(),
        }
    }

    /// Get the [`JsPrototype`] of the [`Shape`].
    #[must_use]
    pub fn prototype(&self) -> JsPrototype {
        match self.as_ref() {
            ShapeRef::Shared(shape) => shape.prototype(),
            ShapeRef::Unique(shape) => shape.prototype(),
        }
    }

    /// Runs `f` with a borrowed reference to this shape's prototype, avoiding
    /// a `JsObject` `Gc::clone`/`Gc::drop` on the common `SharedShape` path.
    #[inline]
    pub(crate) fn with_prototype<R>(&self, f: impl FnOnce(Option<&crate::JsObject>) -> R) -> R {
        match self.as_ref() {
            ShapeRef::Shared(shape) => f(shape.prototype_ref()),
            ShapeRef::Unique(shape) => f(shape.prototype().as_ref()),
        }
    }

    /// Lookup a property in the shape
    #[inline]
    pub(crate) fn lookup(&self, key: &PropertyKey) -> Option<Slot> {
        match self.as_ref() {
            ShapeRef::Shared(shape) => shape.lookup(key),
            ShapeRef::Unique(shape) => shape.lookup(key),
        }
    }

    /// Returns the keys of the [`Shape`], in insertion order.
    #[inline]
    #[must_use]
    pub fn keys(&self) -> Vec<PropertyKey> {
        match self.as_ref() {
            ShapeRef::Shared(shape) => shape.keys(),
            ShapeRef::Unique(shape) => shape.keys(),
        }
    }

    /// Visits every `(PropertyKey, Slot)` in this shape in insertion order without allocating.
    /// Stops early if `f` returns `false`.
    #[inline]
    pub(crate) fn for_each_property(&self, f: impl FnMut(&PropertyKey, Slot) -> bool) {
        match self.as_ref() {
            ShapeRef::Shared(shape) => shape.for_each_property(f),
            ShapeRef::Unique(shape) => shape.for_each_property(f),
        }
    }

    /// Return location in memory of the [`Shape`].
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn to_addr_usize(&self) -> usize {
        self.tagged.as_ptr() as usize
    }
}

impl From<UniqueShape> for Shape {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn from(shape: UniqueShape) -> Self {
        let raw = shape.into_raw_nonnull();
        debug_assert_eq!((raw.as_ptr() as usize) & UNIQUE_SHAPE_TAG, 0);
        // SAFETY: Setting bit 0 on a non-null address remains non-null.
        Self {
            tagged: raw.map_addr(|a| unsafe {
                std::num::NonZeroUsize::new_unchecked(a.get() | UNIQUE_SHAPE_TAG)
            }),
        }
    }
}

impl From<SharedShape> for Shape {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn from(shape: SharedShape) -> Self {
        let raw = shape.into_raw_nonnull();
        debug_assert_eq!((raw.as_ptr() as usize) & UNIQUE_SHAPE_TAG, 0);
        Self { tagged: raw }
    }
}

/// Represents a weak reaference to an object's [`Shape`].
#[derive(Debug, Trace, Finalize, Clone, PartialEq)]
pub(crate) enum WeakShape {
    Unique(WeakUniqueShape),
    Shared(WeakSharedShape),
}

impl WeakShape {
    /// Return location in memory of the [`Shape`].
    ///
    /// Returns `0` if the shape has been freed.
    #[inline]
    #[must_use]
    pub(crate) fn to_addr_usize(&self) -> usize {
        self.upgrade().as_ref().map_or(0, Shape::to_addr_usize)
    }

    /// Return location in memory of the [`Shape`].
    ///
    /// Returns `0` if the shape has been freed.
    #[inline]
    #[must_use]
    pub(crate) fn upgrade(&self) -> Option<Shape> {
        match self {
            WeakShape::Shared(shape) => Some(shape.upgrade()?.into()),
            WeakShape::Unique(shape) => Some(shape.upgrade()?.into()),
        }
    }

    /// Whether the shape is still alive, without taking a reference to it.
    #[inline]
    #[must_use]
    pub(crate) fn is_alive(&self) -> bool {
        match self {
            WeakShape::Shared(shape) => shape.is_alive(),
            WeakShape::Unique(shape) => shape.is_alive(),
        }
    }
}

impl From<&Shape> for WeakShape {
    fn from(value: &Shape) -> Self {
        match value.as_ref() {
            ShapeRef::Shared(shape) => WeakShape::Shared(shape.into()),
            ShapeRef::Unique(shape) => WeakShape::Unique((&*shape).into()),
        }
    }
}
