use crate::Trace;

use super::{DropFn, GcHeader, RunFinalizerFn, TraceFn, TraceNonRootsFn, VTable, vtable_of};

/// A garbage collected allocation.
#[derive(Debug)]
#[repr(C)]
pub struct GcBox<T: Trace + ?Sized + 'static> {
    pub(crate) header: GcHeader,
    pub(crate) vtable: &'static VTable,
    value: T,
}

impl<T: Trace> GcBox<T> {
    /// Returns a new `GcBox` with a rooted `GcBoxHeader`.
    #[inline]
    pub(crate) fn new(value: T) -> Self {
        let vtable = vtable_of::<T>();
        let needs_finalize = value.value_needs_finalize();
        let has_custom_finalizer = value.value_has_custom_finalizer();
        Self {
            header: GcHeader::new_with_flags(false, needs_finalize, has_custom_finalizer),
            vtable,
            value,
        }
    }

    /// Returns a new `GcBox` with a rooted `GcBoxHeader` pre-marked as arena-allocated.
    #[inline]
    pub(crate) fn new_arena(value: T) -> Self {
        let vtable = vtable_of::<T>();
        let needs_finalize = value.value_needs_finalize();
        let has_custom_finalizer = value.value_has_custom_finalizer();
        Self {
            header: GcHeader::new_with_flags(true, needs_finalize, has_custom_finalizer),
            vtable,
            value,
        }
    }
}

impl<T: Trace + ?Sized> GcBox<T> {
    /// Returns a reference to the `GcBox`'s value.
    pub(crate) const fn value(&self) -> &T {
        &self.value
    }

    /// Returns a raw mutable pointer to the `GcBox`'s inner value.
    ///
    /// # Safety
    /// `this` must point to a valid `GcBox<T>`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) unsafe fn value_mut_ptr(this: *mut Self) -> *mut T {
        // SAFETY: Caller guarantees `this` is a valid `GcBox<T>` pointer.
        unsafe { &raw mut (*this).value }
    }

    /// Returns `true` if the header is marked.
    pub(crate) fn is_marked(&self) -> bool {
        self.header.is_marked()
    }

    /// Returns `true` if this box belongs to the young (nursery) generation.
    #[inline]
    pub(crate) fn is_young(&self) -> bool {
        self.header.is_young()
    }

    /// Promotes this box to the old generation.
    #[inline]
    pub(crate) fn promote(&self) {
        self.header.promote();
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn survivor_age(&self) -> u32 {
        self.header.survivor_age()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn inc_survivor_age(&self) {
        self.header.inc_survivor_age();
    }

    /// Returns `true` if this box is bump-allocated in a nursery chunk.
    #[inline]
    pub(crate) fn is_arena(&self) -> bool {
        self.header.is_arena()
    }

    /// Marks this box as bump-allocated in a nursery chunk.
    #[inline]
    pub(crate) fn set_arena(&self) {
        self.header.set_arena();
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn inc_ref_count(&self) {
        self.header.inc_ref_count();
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn dec_ref_count(&self) {
        self.header.dec_ref_count();
    }

    #[inline]
    pub(crate) fn inc_non_root_count(&self) {
        self.header.inc_non_root_count();
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn inc_non_root_count_minor(&self) {
        self.header.inc_non_root_count_minor();
    }

    pub(crate) fn reset_non_root_count(&self) {
        self.header.reset_non_root_count();
    }

    /// Check if the gc object is rooted.
    ///
    /// # Note
    ///
    /// This only gives valid result if the we have run through the
    /// tracing non roots phase.
    pub(crate) fn is_rooted(&self) -> bool {
        self.header.is_rooted()
    }

    pub(crate) fn trace_fn(&self) -> TraceFn {
        self.vtable.trace_fn()
    }

    pub(crate) fn trace_non_roots_fn(&self) -> TraceNonRootsFn {
        self.vtable.trace_non_roots_fn()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn trace_non_roots_minor_fn(&self) -> TraceNonRootsFn {
        self.vtable.trace_non_roots_minor_fn()
    }

    pub(crate) fn run_finalizer_fn(&self) -> RunFinalizerFn {
        self.vtable.run_finalizer_fn()
    }

    pub(crate) fn drop_fn(&self) -> DropFn {
        self.vtable.drop_fn()
    }

    pub(crate) fn drop_in_place_fn(&self) -> DropFn {
        self.vtable.drop_in_place_fn()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn finalize_and_drop_in_place_fn(&self) -> DropFn {
        self.vtable.finalize_and_drop_in_place_fn()
    }

    #[inline]
    pub(crate) fn size(&self) -> usize {
        self.vtable.size()
    }

    #[inline]
    pub(crate) fn needs_drop(&self) -> bool {
        self.vtable.needs_drop()
    }

    #[inline]
    pub(crate) fn needs_finalize(&self) -> bool {
        self.header.needs_finalize()
    }

    #[inline]
    pub(crate) fn has_custom_finalizer(&self) -> bool {
        self.header.has_custom_finalizer()
    }
}
