use std::any::TypeId;

use crate::{GcBox, GcErasedPointer, Trace, Tracer};

// Workaround: https://users.rust-lang.org/t/custom-vtables-with-integers/78508
pub(crate) const fn vtable_of<T: Trace + 'static>() -> &'static VTable {
    trait HasVTable: Trace + Sized + 'static {
        const VTABLE: &'static VTable;

        unsafe fn trace_fn(this: GcErasedPointer, tracer: &mut Tracer) {
            // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
            let value = unsafe { this.cast::<GcBox<Self>>().as_ref().value() };

            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                Trace::trace(value, tracer);
            }
        }

        unsafe fn trace_non_roots_fn(this: GcErasedPointer) {
            // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
            let value = unsafe { this.cast::<GcBox<Self>>().as_ref().value() };

            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                Self::trace_non_roots(value);
            }
        }

        unsafe fn trace_non_roots_minor_fn(this: GcErasedPointer) {
            // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
            let value = unsafe { this.cast::<GcBox<Self>>().as_ref().value() };

            // SAFETY: The implementor must ensure that `trace_non_roots_minor` is correctly implemented.
            unsafe {
                Self::trace_non_roots_minor(value);
            }
        }

        unsafe fn run_finalizer_fn(this: GcErasedPointer) {
            // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
            let value = unsafe { this.cast::<GcBox<Self>>().as_ref().value() };

            Self::run_finalizer(value);
        }

        // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
        unsafe fn drop_fn(this: GcErasedPointer) {
            // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
            let this = this.cast::<GcBox<Self>>();

            // SAFETY: The caller must ensure the erased pointer is not dropped or deallocated.
            let _value = unsafe { Box::from_raw(this.as_ptr()) };
        }

        // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`
        // allocated in a nursery chunk (not via `Box::new`).
        unsafe fn drop_in_place_fn(this: GcErasedPointer) {
            let this = this.cast::<GcBox<Self>>();
            // SAFETY: The caller ensures the erased pointer is valid and has not been dropped;
            // `GcBox`'s header and vtable are trivially droppable, so only `value` needs dropping.
            unsafe {
                (*GcBox::value_mut_ptr(this.as_ptr())).sweep_drop_in_place();
            }
        }

        unsafe fn finalize_and_drop_in_place_fn(this: GcErasedPointer) {
            let this = this.cast::<GcBox<Self>>();
            // SAFETY: The caller ensures the erased pointer is valid, unreachable, has no
            // custom finalizer capable of resurrection, and will not be accessed again.
            unsafe {
                (*GcBox::value_mut_ptr(this.as_ptr())).sweep_finalize_and_drop_in_place();
            }
        }
    }

    impl<T: Trace + 'static> HasVTable for T {
        const VTABLE: &'static VTable = &VTable {
            trace_fn: T::trace_fn,
            trace_non_roots_fn: T::trace_non_roots_fn,
            trace_non_roots_minor_fn: T::trace_non_roots_minor_fn,
            run_finalizer_fn: T::run_finalizer_fn,
            drop_fn: T::drop_fn,
            drop_in_place_fn: T::drop_in_place_fn,
            finalize_and_drop_in_place_fn: T::finalize_and_drop_in_place_fn,
            type_id: TypeId::of::<T>(),
            size: size_of::<GcBox<T>>(),
            needs_drop: std::mem::needs_drop::<GcBox<T>>(),
        };
    }

    T::VTABLE
}

pub(crate) type TraceFn = unsafe fn(this: GcErasedPointer, tracer: &mut Tracer);
pub(crate) type TraceNonRootsFn = unsafe fn(this: GcErasedPointer);
pub(crate) type RunFinalizerFn = unsafe fn(this: GcErasedPointer);
pub(crate) type DropFn = unsafe fn(this: GcErasedPointer);

#[derive(Debug)]
pub(crate) struct VTable {
    trace_fn: TraceFn,
    trace_non_roots_fn: TraceNonRootsFn,
    trace_non_roots_minor_fn: TraceNonRootsFn,
    run_finalizer_fn: RunFinalizerFn,
    drop_fn: DropFn,
    drop_in_place_fn: DropFn,
    finalize_and_drop_in_place_fn: DropFn,
    type_id: TypeId,
    size: usize,
    needs_drop: bool,
}

impl VTable {
    pub(crate) fn trace_fn(&self) -> TraceFn {
        self.trace_fn
    }

    pub(crate) fn trace_non_roots_fn(&self) -> TraceNonRootsFn {
        self.trace_non_roots_fn
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn trace_non_roots_minor_fn(&self) -> TraceNonRootsFn {
        self.trace_non_roots_minor_fn
    }

    pub(crate) fn run_finalizer_fn(&self) -> RunFinalizerFn {
        self.run_finalizer_fn
    }

    pub(crate) fn drop_fn(&self) -> DropFn {
        self.drop_fn
    }

    pub(crate) fn drop_in_place_fn(&self) -> DropFn {
        self.drop_in_place_fn
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn finalize_and_drop_in_place_fn(&self) -> DropFn {
        self.finalize_and_drop_in_place_fn
    }

    pub(crate) const fn type_id(&self) -> TypeId {
        self.type_id
    }

    pub(crate) fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub(crate) const fn needs_drop(&self) -> bool {
        self.needs_drop
    }
}
