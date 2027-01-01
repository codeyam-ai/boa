use std::{
    any::TypeId,
    borrow::{Cow, ToOwned},
    cell::{Cell, OnceCell},
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque},
    hash::{BuildHasher, Hash},
    marker::PhantomData,
    num::{
        NonZeroI8, NonZeroI16, NonZeroI32, NonZeroI64, NonZeroI128, NonZeroIsize, NonZeroU8,
        NonZeroU16, NonZeroU32, NonZeroU64, NonZeroU128, NonZeroUsize,
    },
    path::{Path, PathBuf},
    rc::Rc,
    sync::atomic,
    time::{Instant, SystemTime},
};

use crate::GcErasedPointer;

/// A worklist stack used to trace [`crate::Gc<T>`] non-recursively.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct Tracer {
    queue: Vec<GcErasedPointer>,
    minor: bool,
}

impl Tracer {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::new_with_buf(Vec::new(), false)
    }

    pub(crate) fn new_with_buf(mut queue: Vec<GcErasedPointer>, minor: bool) -> Self {
        queue.clear();
        Self { queue, minor }
    }

    pub(crate) fn into_buf(mut self) -> Vec<GcErasedPointer> {
        self.queue.clear();
        self.queue
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) const fn is_minor(&self) -> bool {
        self.minor
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn enqueue(&mut self, node: GcErasedPointer) {
        // SAFETY: node comes from a live Gc handle during tracing.
        let node_ref = unsafe { node.as_ref() };
        if self.minor && !node_ref.is_young() {
            return;
        }
        if node_ref.is_marked() {
            return;
        }
        node_ref.header.mark();
        self.queue.push(node);
    }

    /// Traces through all the queued nodes until the stack is empty.
    ///
    /// # Safety
    ///
    /// All the pointers inside of the queue must point to valid memory.
    #[inline]
    pub(crate) unsafe fn trace_until_empty(&mut self) {
        while let Some(node) = self.queue.pop() {
            let node_ref = unsafe { node.as_ref() };
            let trace_fn = node_ref.trace_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from its VTable.
            // Additionally, the node pointer is valid per the caller's guarantee and already marked on enqueue.
            unsafe { trace_fn(node, self) }
        }
    }

    pub(crate) fn is_empty(&mut self) -> bool {
        self.queue.is_empty()
    }
}

/// Substitute for the [`Drop`] trait for garbage collected types.
pub trait Finalize {
    /// Whether this type implements a custom `finalize` method that may have
    /// side effects or resurrect unreachable objects (as opposed to a no-op or
    /// releasing internal `Gc`/`Ephemeron` reference counts).
    ///
    /// Defaults to `true` so hand-written `impl Finalize` blocks are always
    /// treated conservatively unless they explicitly opt out.
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        true
    }

    /// Dyn-compatible check for whether this type's `Finalize::finalize` does custom work.
    #[inline]
    fn value_needs_custom_finalize(&self) -> bool {
        true
    }

    /// Cleanup logic for a type.
    fn finalize(&self) {}
}

/// The Trace trait, which needs to be implemented on garbage-collected objects.
///
/// # Safety
///
/// - An incorrect implementation of the trait can result in heap overflows, data corruption,
///   use-after-free, or Undefined Behaviour in general.
///
/// - Calling any of the functions marked as `unsafe` outside of the context of the garbage collector
///   can result in Undefined Behaviour.
pub unsafe trait Trace: Finalize {
    /// Whether `run_finalizer` on this type or any of its traced fields may invoke a
    /// custom `Finalize::finalize` implementation that could resurrect dead objects
    /// (requiring a second mark pass after finalization).
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        true
    }

    /// Whether `run_finalizer` performs any work (either custom finalization or
    /// decrementing `Gc`/`Ephemeron` reference counts).
    #[inline]
    fn needs_finalize() -> bool
    where
        Self: Sized,
    {
        true
    }

    /// Dyn-compatible forwarding hook used by `?Sized` wrappers (such as `GcRefCell<T>`,
    /// `Box<T>`, `Object<T>`, `VTableObject<T>`) at `Gc::new` time.
    /// For `Sized` types this delegates to [`Trace::has_custom_finalizer`].
    #[inline]
    fn value_has_custom_finalizer(&self) -> bool {
        true
    }

    /// Dyn-compatible forwarding hook used by `?Sized` wrappers at `Gc::new` time.
    /// For `Sized` types this delegates to [`Trace::needs_finalize`].
    #[inline]
    fn value_needs_finalize(&self) -> bool {
        true
    }

    /// Marks all contained `Gc`s.
    ///
    /// # Safety
    ///
    /// See [`Trace`].
    unsafe fn trace(&self, tracer: &mut Tracer);

    /// Trace handles located in GC heap, and mark them as non root.
    ///
    /// # Safety
    ///
    /// See [`Trace`].
    unsafe fn trace_non_roots(&self);

    /// Minor-GC specialization of [`Trace::trace_non_roots`] that skips old-generation
    /// targets without checking thread-local/atomic minor-tracing state.
    ///
    /// # Safety
    ///
    /// Must only be called while the collector is tracing the young generation.
    #[inline]
    unsafe fn trace_non_roots_minor(&self) {
        // SAFETY: Delegates to `trace_non_roots` for types that do not override this.
        unsafe {
            self.trace_non_roots();
        }
    }

    /// Runs [`Finalize::finalize`] on this object and all
    /// contained subobjects.
    fn run_finalizer(&self);

    /// Drops `this` in place during GC sweep/dump while `DropGuard` is active
    /// (so all GC-managed fields have already been finalized).
    ///
    /// # Safety
    /// Must only be called once by the collector during sweep/dump on a valid
    /// initialized `Self` that will never be accessed or dropped again.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn sweep_drop_in_place(&mut self) {
        // SAFETY: Caller guarantees `self` is valid and dropped once during GC sweep.
        unsafe {
            std::ptr::drop_in_place(self);
        }
    }

    /// Fused finalization and in-place drop during GC sweep when no unreachable
    /// object in the generation has a custom finalizer capable of resurrection.
    ///
    /// # Safety
    /// Must only be called once by the collector during sweep (`DropGuard` active)
    /// on a valid unreachable `Self` with no custom finalizer that will never be
    /// accessed or dropped again.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn sweep_finalize_and_drop_in_place(&mut self) {
        self.run_finalizer();
        // SAFETY: Caller guarantees `self` is valid and dropped once during GC sweep.
        unsafe {
            self.sweep_drop_in_place();
        }
    }
}

/// Utility macro to define an empty implementation of [`Trace`].
///
/// Use this for marking types as not containing any `Trace` types.
#[macro_export]
macro_rules! empty_trace {
    () => {
        #[inline]
        fn has_custom_finalizer() -> bool
        where
            Self: Sized,
        {
            <Self as $crate::Finalize>::needs_custom_finalize()
        }
        #[inline]
        fn needs_finalize() -> bool
        where
            Self: Sized,
        {
            <Self as $crate::Finalize>::needs_custom_finalize()
        }
        #[inline]
        fn value_has_custom_finalizer(&self) -> bool {
            <Self as $crate::Finalize>::value_needs_custom_finalize(self)
        }
        #[inline]
        fn value_needs_finalize(&self) -> bool {
            <Self as $crate::Finalize>::value_needs_custom_finalize(self)
        }
        #[inline]
        unsafe fn trace(&self, _tracer: &mut $crate::Tracer) {}
        #[inline]
        unsafe fn trace_non_roots(&self) {}
        #[inline]
        unsafe fn trace_non_roots_minor(&self) {}
        #[inline]
        fn run_finalizer(&self) {
            $crate::Finalize::finalize(self)
        }
    };
}

/// Utility macro to manually implement [`Trace`] on a type.
///
/// You define a `this` parameter name and pass in a body, which should call `mark` on every
/// traceable element inside the body. The mark implementation will automatically delegate to the
/// correct method on the argument.
///
/// # Safety
///
/// Misusing the `mark` function may result in Undefined Behaviour.
#[macro_export]
macro_rules! custom_trace {
    ($this:ident, $marker:ident, $body:expr) => {
        #[inline]
        unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
            let mut $marker = |it: &dyn $crate::Trace| {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace(it, tracer);
                }
            };
            let $this = self;
            $body
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            fn $marker<T: $crate::Trace + ?Sized>(it: &T) {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace_non_roots(it);
                }
            }
            let $this = self;
            $body
        }
        #[inline]
        unsafe fn trace_non_roots_minor(&self) {
            fn $marker<T: $crate::Trace + ?Sized>(it: &T) {
                // SAFETY: The implementor must ensure that `trace_non_roots_minor` is correctly implemented.
                unsafe {
                    $crate::Trace::trace_non_roots_minor(it);
                }
            }
            let $this = self;
            $body
        }
        #[inline]
        fn run_finalizer(&self) {
            fn $marker<T: $crate::Trace + ?Sized>(it: &T) {
                $crate::Trace::run_finalizer(it);
            }
            $crate::Finalize::finalize(self);
            let $this = self;
            $body
        }
    };
}

impl<T: ?Sized> Finalize for &'static T {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
    #[inline]
    fn value_needs_custom_finalize(&self) -> bool {
        false
    }
}
// SAFETY: 'static references don't need to be traced, since they live indefinitely.
unsafe impl<T: ?Sized> Trace for &'static T {
    empty_trace!();
}

macro_rules! simple_empty_finalize_trace {
    ($($T:ty),*) => {
        $(
            impl Finalize for $T {
                #[inline]
                fn needs_custom_finalize() -> bool
                where
                    Self: Sized,
                {
                    false
                }
                #[inline]
                fn value_needs_custom_finalize(&self) -> bool {
                    false
                }
            }

            // SAFETY:
            // Primitive types and string types don't have inner nodes that need to be marked.
            unsafe impl Trace for $T { empty_trace!(); }
        )*
    }
}

macro_rules! unsized_empty_finalize_trace {
    ($($T:ty),*) => {
        $(
            impl Finalize for $T {
                #[inline]
                fn value_needs_custom_finalize(&self) -> bool {
                    false
                }
            }

            // SAFETY:
            // Unsized primitive/path slices don't have inner nodes that need to be marked.
            unsafe impl Trace for $T {
                #[inline]
                fn value_has_custom_finalizer(&self) -> bool {
                    false
                }
                #[inline]
                fn value_needs_finalize(&self) -> bool {
                    false
                }
                #[inline]
                unsafe fn trace(&self, _tracer: &mut Tracer) {}
                #[inline]
                unsafe fn trace_non_roots(&self) {}
                #[inline]
                fn run_finalizer(&self) {
                    Finalize::finalize(self)
                }
            }
        )*
    }
}

unsized_empty_finalize_trace![str, Path];

simple_empty_finalize_trace![
    (),
    bool,
    isize,
    usize,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    i128,
    u128,
    f32,
    f64,
    char,
    TypeId,
    String,
    Rc<str>,
    PathBuf,
    Instant,
    SystemTime,
    NonZeroIsize,
    NonZeroUsize,
    NonZeroI8,
    NonZeroU8,
    NonZeroI16,
    NonZeroU16,
    NonZeroI32,
    NonZeroU32,
    NonZeroI64,
    NonZeroU64,
    NonZeroI128,
    NonZeroU128
];

#[cfg(not(target_family = "wasm"))]
simple_empty_finalize_trace![
    std::fs::File,
    std::fs::FileType,
    std::net::TcpStream,
    std::net::UdpSocket
];

#[cfg(target_has_atomic = "8")]
simple_empty_finalize_trace![atomic::AtomicBool, atomic::AtomicI8, atomic::AtomicU8];

#[cfg(target_has_atomic = "16")]
simple_empty_finalize_trace![atomic::AtomicI16, atomic::AtomicU16];

#[cfg(target_has_atomic = "32")]
simple_empty_finalize_trace![atomic::AtomicI32, atomic::AtomicU32];

#[cfg(target_has_atomic = "64")]
simple_empty_finalize_trace![atomic::AtomicI64, atomic::AtomicU64];

#[cfg(target_has_atomic = "ptr")]
simple_empty_finalize_trace![atomic::AtomicIsize, atomic::AtomicUsize];

macro_rules! forward_trace_flags {
    ($($T:ty),+) => {
        #[inline]
        fn has_custom_finalizer() -> bool
        where
            Self: Sized,
        {
            false $(|| <$T as $crate::Trace>::has_custom_finalizer())+
        }
        #[inline]
        fn needs_finalize() -> bool
        where
            Self: Sized,
        {
            false $(|| <$T as $crate::Trace>::needs_finalize())+
        }
        #[inline]
        fn value_has_custom_finalizer(&self) -> bool {
            Self::has_custom_finalizer()
        }
        #[inline]
        fn value_needs_finalize(&self) -> bool {
            Self::needs_finalize()
        }
    };
}

impl<T: Trace, const N: usize> Finalize for [T; N] {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY:
// All elements inside the array are correctly marked.
unsafe impl<T: Trace, const N: usize> Trace for [T; N] {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        for v in this {
            mark(v);
        }
    });
}

macro_rules! fn_finalize_trace_one {
    ($ty:ty $(,$args:ident)*) => {
        impl<Ret $(,$args)*> Finalize for $ty {
            #[inline]
            fn needs_custom_finalize() -> bool
            where
                Self: Sized,
            {
                false
            }
            #[inline]
            fn value_needs_custom_finalize(&self) -> bool {
                false
            }
        }
        // SAFETY:
        // Function pointers don't have inner nodes that need to be marked.
        unsafe impl<Ret $(,$args)*> Trace for $ty { empty_trace!(); }
    }
}
macro_rules! fn_finalize_trace_group {
    () => {
        fn_finalize_trace_one!(extern "Rust" fn () -> Ret);
        fn_finalize_trace_one!(extern "C" fn () -> Ret);
        fn_finalize_trace_one!(unsafe extern "Rust" fn () -> Ret);
        fn_finalize_trace_one!(unsafe extern "C" fn () -> Ret);
    };
    ($($args:ident),*) => {
        fn_finalize_trace_one!(extern "Rust" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(extern "C" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(extern "C" fn ($($args),*, ...) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "Rust" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "C" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "C" fn ($($args),*, ...) -> Ret, $($args),*);
    }
}

macro_rules! tuple_finalize_trace {
    () => {}; // This case is handled above, by simple_finalize_empty_trace!().
    ($($args:ident),*) => {
        impl<$($args),*> Finalize for ($($args,)*) {
            #[inline]
            fn needs_custom_finalize() -> bool
            where
                Self: Sized,
            {
                false
            }
        }
        // SAFETY:
        // All elements inside the tuple are correctly marked.
        unsafe impl<$($args: $crate::Trace),*> Trace for ($($args,)*) {
            #[inline]
            fn has_custom_finalizer() -> bool
            where
                Self: Sized,
            {
                false $(|| <$args as $crate::Trace>::has_custom_finalizer())*
            }
            #[inline]
            fn needs_finalize() -> bool
            where
                Self: Sized,
            {
                false $(|| <$args as $crate::Trace>::needs_finalize())*
            }
            #[inline]
            fn value_has_custom_finalizer(&self) -> bool {
                Self::has_custom_finalizer()
            }
            #[inline]
            fn value_needs_finalize(&self) -> bool {
                Self::needs_finalize()
            }
            custom_trace!(this, mark, {
                #[allow(non_snake_case, unused_unsafe, unused_mut)]
                let mut avoid_lints = |&($(ref $args,)*): &($($args,)*)| {
                    // SAFETY: The implementor must ensure a correct implementation.
                    unsafe { $(mark($args);)* }
                };
                avoid_lints(this)
            });
        }
    }
}

macro_rules! type_arg_tuple_based_finalize_trace_impls {
    ($(($($args:ident),*);)*) => {
        $(
            fn_finalize_trace_group!($($args),*);
            tuple_finalize_trace!($($args),*);
        )*
    }
}

type_arg_tuple_based_finalize_trace_impls![
    ();
    (A);
    (A, B);
    (A, B, C);
    (A, B, C, D);
    (A, B, C, D, E);
    (A, B, C, D, E, F);
    (A, B, C, D, E, F, G);
    (A, B, C, D, E, F, G, H);
    (A, B, C, D, E, F, G, H, I);
    (A, B, C, D, E, F, G, H, I, J);
    (A, B, C, D, E, F, G, H, I, J, K);
    (A, B, C, D, E, F, G, H, I, J, K, L);
];

impl<T: Trace + ?Sized> Finalize for Box<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: The inner value of the `Box` is correctly marked.
unsafe impl<T: Trace + ?Sized> Trace for Box<T> {
    #[inline]
    fn value_has_custom_finalizer(&self) -> bool {
        (**self).value_has_custom_finalizer()
    }
    #[inline]
    fn value_needs_finalize(&self) -> bool {
        (**self).value_needs_finalize()
    }
    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: The implementor must ensure that `trace` is correctly implemented.
        unsafe {
            Trace::trace(&**self, tracer);
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
        unsafe {
            Trace::trace_non_roots(&**self);
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        Trace::run_finalizer(&**self);
    }
}

impl<T: Trace> Finalize for Box<[T]> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the inner elements of the `Box` array are correctly marked.
unsafe impl<T: Trace> Trace for Box<[T]> {
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        <T as Trace>::has_custom_finalizer()
    }
    #[inline]
    fn needs_finalize() -> bool
    where
        Self: Sized,
    {
        <T as Trace>::needs_finalize()
    }
    #[inline]
    fn value_has_custom_finalizer(&self) -> bool {
        self.iter().any(Trace::value_has_custom_finalizer)
    }
    #[inline]
    fn value_needs_finalize(&self) -> bool {
        Self::needs_finalize()
    }
    custom_trace!(this, mark, {
        for e in &**this {
            mark(e);
        }
    });
}

impl<T: Trace> Finalize for Vec<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the inner elements of the `Vec` are correctly marked.
unsafe impl<T: Trace> Trace for Vec<T> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        for e in this {
            mark(e);
        }
    });
}

#[cfg(feature = "thin-vec")]
impl<T: Trace> Finalize for thin_vec::ThinVec<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}

#[cfg(feature = "thin-vec")]
// SAFETY: All the inner elements of the `Vec` are correctly marked.
unsafe impl<T: Trace> Trace for thin_vec::ThinVec<T> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        for e in this {
            mark(e);
        }
    });
}

#[cfg(feature = "arrayvec")]
impl<T: Trace, const N: usize> Finalize for arrayvec::ArrayVec<T, N> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}

#[cfg(feature = "arrayvec")]
// SAFETY: All the inner elements of the `ArrayVec` are correctly marked.
unsafe impl<T: Trace, const N: usize> Trace for arrayvec::ArrayVec<T, N> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        for e in this {
            mark(e);
        }
    });
}

impl<T: Trace> Finalize for Option<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: The inner value of the `Option` is correctly marked.
unsafe impl<T: Trace> Trace for Option<T> {
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        <T as Trace>::has_custom_finalizer()
    }
    #[inline]
    fn needs_finalize() -> bool
    where
        Self: Sized,
    {
        <T as Trace>::needs_finalize()
    }
    #[inline]
    fn value_has_custom_finalizer(&self) -> bool {
        self.as_ref().is_some_and(Trace::value_has_custom_finalizer)
    }
    #[inline]
    fn value_needs_finalize(&self) -> bool {
        Self::needs_finalize()
    }
    custom_trace!(this, mark, {
        if let Some(ref v) = *this {
            mark(v);
        }
    });
}

impl<T: Trace, E: Trace> Finalize for Result<T, E> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: Both inner values of the `Result` are correctly marked.
unsafe impl<T: Trace, E: Trace> Trace for Result<T, E> {
    forward_trace_flags!(T, E);
    custom_trace!(this, mark, {
        match *this {
            Ok(ref v) => mark(v),
            Err(ref v) => mark(v),
        }
    });
}

impl<T: Ord + Trace> Finalize for BinaryHeap<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the elements of the `BinaryHeap` are correctly marked.
unsafe impl<T: Ord + Trace> Trace for BinaryHeap<T> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        for v in this {
            mark(v);
        }
    });
}

impl<K: Trace, V: Trace> Finalize for BTreeMap<K, V> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the elements of the `BTreeMap` are correctly marked.
unsafe impl<K: Trace, V: Trace> Trace for BTreeMap<K, V> {
    forward_trace_flags!(K, V);
    custom_trace!(this, mark, {
        for (k, v) in this {
            mark(k);
            mark(v);
        }
    });
}

impl<T: Trace> Finalize for BTreeSet<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the elements of the `BTreeSet` are correctly marked.
unsafe impl<T: Trace> Trace for BTreeSet<T> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        for v in this {
            mark(v);
        }
    });
}

impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Finalize
    for hashbrown::hash_map::HashMap<K, V, S>
{
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the elements of the `HashMap` are correctly marked.
unsafe impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Trace
    for hashbrown::hash_map::HashMap<K, V, S>
{
    forward_trace_flags!(K, V);
    custom_trace!(this, mark, {
        for (k, v) in this {
            mark(k);
            mark(v);
        }
    });
}

impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Finalize for HashMap<K, V, S> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the elements of the `HashMap` are correctly marked.
unsafe impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Trace for HashMap<K, V, S> {
    forward_trace_flags!(K, V);
    custom_trace!(this, mark, {
        for (k, v) in this {
            mark(k);
            mark(v);
        }
    });
}

impl<T: Eq + Hash + Trace, S: BuildHasher> Finalize for HashSet<T, S> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the elements of the `HashSet` are correctly marked.
unsafe impl<T: Eq + Hash + Trace, S: BuildHasher> Trace for HashSet<T, S> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        for v in this {
            mark(v);
        }
    });
}

impl<T: Eq + Hash + Trace> Finalize for LinkedList<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the elements of the `LinkedList` are correctly marked.
unsafe impl<T: Eq + Hash + Trace> Trace for LinkedList<T> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        #[allow(clippy::explicit_iter_loop)]
        for v in this.iter() {
            mark(v);
        }
    });
}

impl<T> Finalize for PhantomData<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
    #[inline]
    fn value_needs_custom_finalize(&self) -> bool {
        false
    }
}
// SAFETY: A `PhantomData` doesn't have inner data that needs to be marked.
unsafe impl<T> Trace for PhantomData<T> {
    empty_trace!();
}

impl<T: Trace> Finalize for VecDeque<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: All the elements of the `VecDeque` are correctly marked.
unsafe impl<T: Trace> Trace for VecDeque<T> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        for v in this {
            mark(v);
        }
    });
}

impl<T: ToOwned + Trace + ?Sized> Finalize for Cow<'static, T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: 'static references don't need to be traced, since they live indefinitely, and the owned
// variant is correctly marked.
unsafe impl<T: ToOwned + Trace + ?Sized> Trace for Cow<'static, T>
where
    T::Owned: Trace,
{
    forward_trace_flags!(T::Owned);
    custom_trace!(this, mark, {
        if let Cow::Owned(v) = this {
            mark(v);
        }
    });
}

impl<T: Trace + Default> Finalize for Cell<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: Taking and setting is done in a single action, and recursive traces should find a default
// value instead of the original `T`, making this safe.
unsafe impl<T: Trace + Default> Trace for Cell<T> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        let v = this.take();
        mark(&v);
        this.set(v);
    });
}

impl<T: Trace> Finalize for OnceCell<T> {
    #[inline]
    fn needs_custom_finalize() -> bool
    where
        Self: Sized,
    {
        false
    }
}
// SAFETY: We only trace the inner cell if the cell has a value.
unsafe impl<T: Trace> Trace for OnceCell<T> {
    forward_trace_flags!(T);
    custom_trace!(this, mark, {
        if let Some(v) = this.get() {
            mark(v);
        }
    });
}

#[cfg(feature = "icu")]
mod icu {
    use icu_locale_core::{LanguageIdentifier, Locale};

    use crate::{Finalize, Trace};

    impl Finalize for LanguageIdentifier {
        #[inline]
        fn needs_custom_finalize() -> bool
        where
            Self: Sized,
        {
            false
        }
        #[inline]
        fn value_needs_custom_finalize(&self) -> bool {
            false
        }
    }

    // SAFETY: `LanguageIdentifier` doesn't have any traceable data.
    unsafe impl Trace for LanguageIdentifier {
        empty_trace!();
    }

    impl Finalize for Locale {
        #[inline]
        fn needs_custom_finalize() -> bool
        where
            Self: Sized,
        {
            false
        }
        #[inline]
        fn value_needs_custom_finalize(&self) -> bool {
            false
        }
    }

    // SAFETY: `LanguageIdentifier` doesn't have any traceable data.
    unsafe impl Trace for Locale {
        empty_trace!();
    }
}

#[cfg(feature = "boa_string")]
mod boa_string_trace {
    use crate::{Finalize, Trace};

    // SAFETY: `boa_string::JsString` doesn't have any traceable data.
    unsafe impl Trace for boa_string::JsString {
        empty_trace!();
    }

    impl Finalize for boa_string::JsString {
        #[inline]
        fn needs_custom_finalize() -> bool
        where
            Self: Sized,
        {
            false
        }
        #[inline]
        fn value_needs_custom_finalize(&self) -> bool {
            false
        }
    }
}
#[cfg(feature = "either")]
mod either_trace {
    use crate::{Finalize, Trace};

    impl<L: Trace, R: Trace> Finalize for either::Either<L, R> {
        #[inline]
        fn needs_custom_finalize() -> bool
        where
            Self: Sized,
        {
            false
        }
    }

    unsafe impl<L: Trace, R: Trace> Trace for either::Either<L, R> {
        forward_trace_flags!(L, R);
        custom_trace!(this, mark, {
            match this {
                either::Either::Left(l) => mark(l),
                either::Either::Right(r) => mark(r),
            }
        });
    }
}
