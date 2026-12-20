//! Boa's **`boa_gc`** crate implements a garbage collector.
//!
//! # Crate Overview
//! **`boa_gc`** is a mark-sweep garbage collector that implements a [`Trace`] and [`Finalize`] trait
//! for garbage collected values.
#![doc = include_str!("../ABOUT.md")]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/boa-dev/boa/main/assets/logo_black.svg",
    html_favicon_url = "https://raw.githubusercontent.com/boa-dev/boa/main/assets/logo_black.svg"
)]
#![cfg_attr(not(test), forbid(clippy::unwrap_used))]
#![allow(
    clippy::module_name_repetitions,
    clippy::redundant_pub_crate,
    clippy::let_unit_value
)]

extern crate self as boa_gc;

mod cell;
mod pointers;
mod trace;

pub(crate) mod internals;

use internals::{EphemeronBox, ErasedEphemeronBox, ErasedWeakMapBox, WeakMapBox};
use pointers::{NonTraceable, RawWeakMap};
use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error},
    cell::{Cell, RefCell},
    mem,
    ptr::{self, NonNull},
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};

pub use crate::trace::{Finalize, Trace, Tracer};
pub use boa_macros::{Finalize, Trace};
pub use cell::{GcRef, GcRefCell, GcRefMut};
pub use internals::GcBox;
pub use pointers::{Ephemeron, Gc, GcErased, WeakGc, WeakMap};

type GcErasedPointer = NonNull<GcBox<NonTraceable>>;
type EphemeronPointer = NonNull<dyn ErasedEphemeronBox>;
type ErasedWeakMapBoxPointer = NonNull<dyn ErasedWeakMapBox>;

/// Size and alignment of each bump-allocated nursery arena chunk (64 KB).
/// Aligning chunks to their own size lets any arena pointer recover its
/// `ChunkHeader` in one bitwise AND instruction.
const NURSERY_CHUNK_SIZE: usize = 64 * 1024;
const NURSERY_CHUNK_ALIGN: usize = NURSERY_CHUNK_SIZE;
const NURSERY_DATA_OFFSET: usize = 16;
const NURSERY_MAX_OBJ_SIZE: usize = 4096;
const NURSERY_MAX_OBJ_ALIGN: usize = 16;
const MIN_NURSERY_THRESHOLD: usize = 2 * 1_048_576;
const MAX_NURSERY_THRESHOLD: usize = 16 * 1_048_576;
const MIN_FREE_CHUNKS: usize = 32;
const MAX_FREE_CHUNKS: usize = 256;
const FAST_NURSERY_BUF_CAP: usize = 2048;

/// Header stored at offset 0 of every 64 KB-aligned nursery arena chunk.
#[repr(C)]
struct ChunkHeader {
    live_objects: Cell<usize>,
    offset: Cell<usize>,
}

const _: () = assert!(size_of::<ChunkHeader>() <= NURSERY_DATA_OFFSET);

/// Bump-allocated contiguous arena for short-lived young `GcBox<T>` values.
#[derive(Debug)]
struct NurseryArena {
    active: Option<NonNull<ChunkHeader>>,
    nursery_full: Vec<NonNull<ChunkHeader>>,
    tenured: Vec<NonNull<ChunkHeader>>,
    free: Vec<NonNull<ChunkHeader>>,
}

impl NurseryArena {
    const fn new() -> Self {
        Self {
            active: None,
            nursery_full: Vec::new(),
            tenured: Vec::new(),
            free: Vec::new(),
        }
    }

    #[inline]
    fn chunk_layout() -> Layout {
        // SAFETY: `NURSERY_CHUNK_SIZE` and `NURSERY_CHUNK_ALIGN` are both 65536 (valid power of 2).
        unsafe { Layout::from_size_align_unchecked(NURSERY_CHUNK_SIZE, NURSERY_CHUNK_ALIGN) }
    }

    fn acquire_chunk(&mut self) -> NonNull<ChunkHeader> {
        if let Some(chunk) = self.free.pop() {
            // SAFETY: free chunks are valid, aligned, and have no live objects.
            unsafe {
                let header = chunk.as_ref();
                header.live_objects.set(0);
                header.offset.set(NURSERY_DATA_OFFSET);
            }
            return chunk;
        }

        let layout = Self::chunk_layout();
        // SAFETY: layout has non-zero power-of-two size and alignment.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        let header_ptr = ptr.cast::<ChunkHeader>();
        // SAFETY: `header_ptr` is aligned to 64 KiB and has 64 KiB of writable space.
        unsafe {
            ptr::write(
                header_ptr.as_ptr(),
                ChunkHeader {
                    live_objects: Cell::new(0),
                    offset: Cell::new(NURSERY_DATA_OFFSET),
                },
            );
        }
        header_ptr
    }

    unsafe fn dealloc_chunk(chunk: NonNull<ChunkHeader>) {
        // SAFETY: `chunk` was allocated with `Self::chunk_layout()`.
        unsafe {
            dealloc(chunk.as_ptr().cast::<u8>(), Self::chunk_layout());
        }
    }

    /// Allocates `value` in the bump-allocated nursery if it fits size/align limits.
    /// Returns `Err(value)` if the object must fall back to the global heap.
    #[inline]
    fn alloc_box<T: Trace>(&mut self, value: GcBox<T>) -> Result<NonNull<GcBox<T>>, GcBox<T>> {
        let size = size_of::<GcBox<T>>();
        let align = align_of::<GcBox<T>>();
        if size == 0 || size > NURSERY_MAX_OBJ_SIZE || align > NURSERY_MAX_OBJ_ALIGN {
            return Err(value);
        }

        let mut chunk = if let Some(c) = self.active {
            c
        } else {
            let c = self.acquire_chunk();
            self.active = Some(c);
            c
        };

        // SAFETY: `chunk` is a valid initialized `ChunkHeader`.
        let mut offset = unsafe { chunk.as_ref().offset.get() };
        let mut aligned = (offset + (align - 1)) & !(align - 1);

        if aligned + size > NURSERY_CHUNK_SIZE {
            self.nursery_full.push(chunk);
            chunk = self.acquire_chunk();
            self.active = Some(chunk);
            offset = NURSERY_DATA_OFFSET;
            aligned = (offset + (align - 1)) & !(align - 1);
        }

        // SAFETY: `aligned + size <= NURSERY_CHUNK_SIZE` and `aligned` is a multiple of `align`
        // inside a 64 KiB-aligned chunk.
        unsafe {
            let slot_ptr = chunk.as_ptr().cast::<u8>().add(aligned).cast::<GcBox<T>>();
            ptr::write(slot_ptr, value);
            (*slot_ptr).set_arena();
            let header = chunk.as_ref();
            header.offset.set(aligned + size);
            header.live_objects.set(header.live_objects.get() + 1);
            Ok(NonNull::new_unchecked(slot_ptr))
        }
    }

    /// Recycles a dead chunk up to `max_free` cached chunks, otherwise deallocates it.
    fn recycle_chunk(&mut self, chunk: NonNull<ChunkHeader>, max_free: usize) {
        if self.free.len() < max_free {
            // SAFETY: chunk has 0 live objects.
            unsafe {
                chunk.as_ref().offset.set(NURSERY_DATA_OFFSET);
            }
            self.free.push(chunk);
        } else {
            // SAFETY: chunk has 0 live objects and is no longer referenced.
            unsafe {
                Self::dealloc_chunk(chunk);
            }
        }
    }

    fn recycle_after_minor(&mut self, max_free: usize) {
        if let Some(active) = self.active {
            // SAFETY: active is a valid chunk.
            let header = unsafe { active.as_ref() };
            if header.live_objects.get() == 0 {
                header.offset.set(NURSERY_DATA_OFFSET);
            }
        }
        let full = mem::take(&mut self.nursery_full);
        for chunk in full {
            // SAFETY: chunk is a valid chunk.
            let live = unsafe { chunk.as_ref().live_objects.get() };
            if live == 0 {
                self.recycle_chunk(chunk, max_free);
            } else {
                self.tenured.push(chunk);
            }
        }
    }

    fn recycle_after_major(&mut self, max_free: usize) {
        self.recycle_after_minor(max_free);
        let tenured = mem::take(&mut self.tenured);
        for chunk in tenured {
            // SAFETY: chunk is a valid chunk.
            let live = unsafe { chunk.as_ref().live_objects.get() };
            if live == 0 {
                self.recycle_chunk(chunk, max_free);
            } else {
                self.tenured.push(chunk);
            }
        }
    }

    fn dealloc_all(&mut self) {
        if let Some(active) = self.active.take() {
            // SAFETY: all objects in all chunks have already been dropped by `dump`.
            unsafe {
                Self::dealloc_chunk(active);
            }
        }
        for chunk in mem::take(&mut self.nursery_full)
            .into_iter()
            .chain(mem::take(&mut self.tenured))
            .chain(mem::take(&mut self.free))
        {
            // SAFETY: all objects in all chunks have already been dropped by `dump`.
            unsafe {
                Self::dealloc_chunk(chunk);
            }
        }
    }
}

/// Batches `ChunkHeader::live_objects` decrements across consecutive dead
/// objects from the same 64 KiB nursery chunk during sweep/dump.
struct ChunkLiveBatcher {
    last_header: *const ChunkHeader,
    pending_dead: usize,
}

impl ChunkLiveBatcher {
    #[inline]
    const fn new() -> Self {
        Self {
            last_header: ptr::null(),
            pending_dead: 0,
        }
    }

    #[inline(always)]
    unsafe fn record_dead(&mut self, node: GcErasedPointer) {
        // Preserve pointer provenance via `map_addr` while masking down to the 64 KiB chunk base.
        let header = node
            .as_ptr()
            .map_addr(|addr| addr & !(NURSERY_CHUNK_SIZE - 1))
            .cast::<ChunkHeader>()
            .cast_const();
        if ptr::addr_eq(header, self.last_header) {
            self.pending_dead += 1;
        } else {
            // SAFETY: Flushes previous valid chunk header if any.
            unsafe { self.flush() };
            self.last_header = header;
            self.pending_dead = 1;
        }
    }

    #[inline]
    unsafe fn flush(&mut self) {
        if self.pending_dead > 0 {
            // SAFETY: `last_header` points to a live `ChunkHeader` with at least `pending_dead` live objects.
            let header = unsafe { &*self.last_header };
            header
                .live_objects
                .set(header.live_objects.get() - self.pending_dead);
            self.pending_dead = 0;
        }
    }
}

/// Fast thread-local bump-pointer cache backed solely by `Cell`s so common-case
/// `Gc::new` allocates without borrowing `RefCell<BoaGc>`.
struct FastNursery {
    chunk_base: Cell<*mut u8>,
    offset: Cell<usize>,
    limit_offset: Cell<usize>,
    active_allocs: Cell<usize>,
    young_bytes_delta: Cell<usize>,
    buf_ptr: Cell<*mut GcErasedPointer>,
    buf_len: Cell<usize>,
    buf_cap: Cell<usize>,
}

impl FastNursery {
    const fn new() -> Self {
        Self {
            chunk_base: Cell::new(ptr::null_mut()),
            offset: Cell::new(0),
            limit_offset: Cell::new(0),
            active_allocs: Cell::new(0),
            young_bytes_delta: Cell::new(0),
            buf_ptr: Cell::new(ptr::null_mut()),
            buf_len: Cell::new(0),
            buf_cap: Cell::new(0),
        }
    }

    #[inline(always)]
    fn try_reserve_slot(&self, size: usize, align: usize) -> Option<*mut u8> {
        let aligned = (self.offset.get() + (align - 1)) & !(align - 1);
        let next = aligned + size;
        let idx = self.buf_len.get();
        if next <= self.limit_offset.get() && idx < self.buf_cap.get() {
            // SAFETY: `chunk_base` is a valid 64 KiB-aligned chunk pointer and
            // `next <= limit_offset <= NURSERY_CHUNK_SIZE`.
            let slot = unsafe { self.chunk_base.get().add(aligned) };
            // SAFETY: `idx < buf_cap` and `buf_ptr` points to `buf_cap` allocated slots.
            unsafe {
                self.buf_ptr
                    .get()
                    .add(idx)
                    .write(NonNull::new_unchecked(slot.cast::<GcBox<NonTraceable>>()));
            }
            self.offset.set(next);
            self.buf_len.set(idx + 1);
            self.active_allocs.set(self.active_allocs.get() + 1);
            self.young_bytes_delta
                .set(self.young_bytes_delta.get() + size);
            Some(slot)
        } else {
            None
        }
    }

    #[inline]
    fn flush_into(&self, gc: &mut BoaGc) {
        let active_allocs = self.active_allocs.get();
        if active_allocs > 0 {
            let base = self.chunk_base.get();
            debug_assert!(!base.is_null());
            // SAFETY: `chunk_base` points to the active chunk's `ChunkHeader`.
            unsafe {
                let header = &*base.cast::<ChunkHeader>();
                header.offset.set(self.offset.get());
                header
                    .live_objects
                    .set(header.live_objects.get() + active_allocs);
            }
            self.active_allocs.set(0);
        }
        let buf_len = self.buf_len.get();
        if buf_len > 0 {
            // SAFETY: `buf_ptr` holds `buf_len` initialized `GcErasedPointer`s.
            let slice = unsafe { std::slice::from_raw_parts(self.buf_ptr.get(), buf_len) };
            gc.young_strongs.extend_from_slice(slice);
            self.buf_len.set(0);
        }
        let delta = self.young_bytes_delta.get();
        if delta > 0 {
            gc.runtime.young_bytes += delta;
            gc.runtime.bytes_allocated += delta;
            self.young_bytes_delta.set(0);
        }
        self.limit_offset.set(0);
    }

    #[inline]
    fn arm_from(&self, gc: &BoaGc) {
        if self.buf_ptr.get().is_null() {
            let Ok(layout) = Layout::array::<GcErasedPointer>(FAST_NURSERY_BUF_CAP) else {
                unreachable!("FAST_NURSERY_BUF_CAP layout cannot overflow");
            };
            // SAFETY: layout has non-zero size.
            let raw = unsafe { alloc(layout) };
            if raw.is_null() {
                handle_alloc_error(layout);
            }
            self.buf_ptr.set(raw.cast::<GcErasedPointer>());
            self.buf_cap.set(FAST_NURSERY_BUF_CAP);
        }

        let Some(chunk) = gc.arena.active else {
            self.limit_offset.set(0);
            return;
        };
        let remaining = gc
            .config
            .nursery_threshold
            .saturating_sub(gc.runtime.young_bytes);
        if remaining == 0 {
            self.limit_offset.set(0);
            return;
        }

        // SAFETY: `chunk` is a valid initialized `ChunkHeader`.
        let offset = unsafe { chunk.as_ref().offset.get() };
        let limit = offset.saturating_add(remaining).min(NURSERY_CHUNK_SIZE);
        self.chunk_base.set(chunk.as_ptr().cast::<u8>());
        self.offset.set(offset);
        self.limit_offset.set(limit);
    }
}

impl Drop for FastNursery {
    fn drop(&mut self) {
        let ptr = self.buf_ptr.get();
        let cap = self.buf_cap.get();
        if !ptr.is_null() && cap > 0 {
            if let Ok(layout) = Layout::array::<GcErasedPointer>(cap) {
                // SAFETY: `ptr` was allocated with `layout`.
                unsafe {
                    dealloc(ptr.cast::<u8>(), layout);
                }
            }
            self.buf_ptr.set(ptr::null_mut());
            self.buf_cap.set(0);
        }
    }
}

struct GcThreadState {
    fast: FastNursery,
    gc: RefCell<BoaGc>,
}

impl Drop for GcThreadState {
    fn drop(&mut self) {
        self.fast.flush_into(self.gc.get_mut());
    }
}

thread_local!(static GC_DROPPING: Cell<bool> = const { Cell::new(false) });
thread_local!(static MINOR_TRACING: Cell<bool> = const { Cell::new(false) });
thread_local!(static BOA_GC: GcThreadState = const { GcThreadState {
    fast: FastNursery::new(),
    gc: RefCell::new(BoaGc {
        config: GcConfig::DEFAULT,
        runtime: GcRuntimeData {
            collections: 0,
            minor_collections: 0,
            bytes_allocated: 0,
            young_bytes: 0,
        },
        young_strongs: Vec::new(),
        strongs: Vec::new(),
        young_weaks: Vec::new(),
        weaks: Vec::new(),
        weak_maps: Vec::new(),
        arena: NurseryArena::new(),
    }),
} });

/// Process-wide monotonically increasing epoch that advances whenever at least
/// one GC allocation is swept and freed (or when an in-place shape mutation
/// invalidates cached slots). Using a plain atomic load avoids thread-local
/// lookups on hot megamorphic inline-cache probes.
static COLLECTION_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Returns `true` while the collector is executing the `trace_non_roots` phase
/// of a minor (nursery-only) collection.
#[inline]
pub(crate) fn is_minor_tracing() -> bool {
    MINOR_TRACING.with(Cell::get)
}

/// Returns a monotonically increasing epoch that advances whenever at least one
/// GC allocation is swept and freed (or an in-place shape invalidation occurs).
///
/// Inline caches compare this epoch to verify that no `Shape` allocation
/// address has been freed or reused since an entry was cached.
#[must_use]
#[inline]
pub fn collection_epoch() -> u64 {
    COLLECTION_EPOCH.load(Ordering::Relaxed)
}

/// Advances [`collection_epoch`], invalidating any epoch-keyed inline cache entries.
#[inline]
pub fn bump_collection_epoch() {
    COLLECTION_EPOCH.fetch_add(1, Ordering::Relaxed);
}

struct MinorTraceGuard;

impl MinorTraceGuard {
    fn new() -> Self {
        MINOR_TRACING.with(|flag| flag.set(true));
        Self
    }
}

impl Drop for MinorTraceGuard {
    fn drop(&mut self) {
        MINOR_TRACING.with(|flag| flag.set(false));
    }
}

/// How many threads are inside a sweep or dump right now, process-wide.
///
/// Every `Gc` and `Ephemeron` drop has to know whether its own thread is
/// sweeping ([`GC_DROPPING`]). Reading a thread-local on every drop is a
/// function call on some platforms (`_tlv_get_addr` on macOS), and drops are
/// the hottest path in the VM. While no thread is sweeping, this plain
/// atomic load answers the question without touching thread-local storage;
/// only while some thread is sweeping does [`finalizer_safe`] fall back to
/// the thread-local flag.
static SWEEPING_THREADS: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Copy)]
struct GcConfig {
    /// The threshold at which the garbage collector will trigger a full collection.
    threshold: usize,
    /// The young-generation byte threshold at which a minor collection runs.
    nursery_threshold: usize,
    /// The percentage of used space at which the garbage collector will trigger a collection.
    used_space_percentage: usize,
}

// Setting the defaults to an arbitrary value currently.
//
// TODO: Add a configure later
impl GcConfig {
    const DEFAULT: Self = Self {
        // Start major threshold at 8MB and young nursery at 2MB (V8-style young gen).
        threshold: 8 * 1_048_576,
        nursery_threshold: MIN_NURSERY_THRESHOLD,
        used_space_percentage: 70,
    };

    #[inline]
    fn max_free_chunks(self) -> usize {
        (self.nursery_threshold / NURSERY_CHUNK_SIZE).clamp(MIN_FREE_CHUNKS, MAX_FREE_CHUNKS)
    }
}

impl Default for GcConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct GcRuntimeData {
    collections: usize,
    minor_collections: usize,
    bytes_allocated: usize,
    young_bytes: usize,
}

#[derive(Debug)]
struct BoaGc {
    config: GcConfig,
    runtime: GcRuntimeData,
    young_strongs: Vec<GcErasedPointer>,
    strongs: Vec<GcErasedPointer>,
    young_weaks: Vec<EphemeronPointer>,
    weaks: Vec<EphemeronPointer>,
    weak_maps: Vec<ErasedWeakMapBoxPointer>,
    arena: NurseryArena,
}

impl Drop for BoaGc {
    fn drop(&mut self) {
        Collector::dump(self);
    }
}

// Whether or not the thread is currently in the sweep phase of garbage collection.
// During this phase, attempts to dereference a `Gc<T>` pointer will trigger a panic.
/// `DropGuard` flags whether the Collector is currently running `Collector::sweep()` or `Collector::dump()`
///
/// While the `DropGuard` is active, all `GcBox`s must not be dereferenced or accessed as it could cause Undefined Behavior
#[derive(Debug, Clone)]
struct DropGuard;

impl DropGuard {
    fn new() -> Self {
        // Set the thread's flag before announcing the sweep, so a drop on
        // this thread that sees the count also sees the flag.
        GC_DROPPING.with(|dropping| dropping.set(true));
        SWEEPING_THREADS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        SWEEPING_THREADS.fetch_sub(1, Ordering::SeqCst);
        GC_DROPPING.with(|dropping| dropping.set(false));
    }
}

/// Returns `true` if it is safe for a type to run [`Finalize::finalize`].
///
/// Only the current thread's own sweep makes finalizing unsafe, and that
/// thread raised [`SWEEPING_THREADS`] before sweeping, so a zero count
/// proves this thread is not sweeping without reading thread-local storage.
#[must_use]
#[inline]
pub fn finalizer_safe() -> bool {
    SWEEPING_THREADS.load(Ordering::Relaxed) == 0 || finalizer_safe_slow()
}

#[cold]
#[inline(never)]
fn finalizer_safe_slow() -> bool {
    GC_DROPPING.with(|dropping| !dropping.get())
}

/// The Allocator handles allocation of garbage collected values.
///
/// The allocator can trigger a garbage collection.
#[derive(Debug, Clone, Copy)]
struct Allocator;

impl Allocator {
    /// Allocate a new garbage collected value to the Garbage Collector's nursery.
    #[inline]
    fn alloc_gc<T: Trace>(value: T) -> NonNull<GcBox<T>> {
        let size = size_of::<GcBox<T>>();
        let align = align_of::<GcBox<T>>();
        if size > 0 && size <= NURSERY_MAX_OBJ_SIZE && align <= NURSERY_MAX_OBJ_ALIGN {
            let slot = BOA_GC.with(|st| st.fast.try_reserve_slot(size, align));
            if let Some(slot) = slot {
                let ptr = slot.cast::<GcBox<T>>();
                // SAFETY: `try_reserve_slot` guarantees `slot` is aligned to `align`, has `size`
                // writable bytes inside the active 64 KiB chunk, and recorded the erased pointer.
                unsafe {
                    ptr::write(ptr, GcBox::new_arena(value));
                    return NonNull::new_unchecked(ptr);
                }
            }
        }

        Self::alloc_gc_slow(value)
    }

    #[cold]
    #[inline(never)]
    fn alloc_gc_slow<T: Trace>(value: T) -> NonNull<GcBox<T>> {
        let boxed = GcBox::new(value);
        let element_size = size_of_val::<GcBox<T>>(&boxed);
        BOA_GC.with(|st| {
            let mut gc = st.gc.borrow_mut();
            st.fast.flush_into(&mut gc);

            Self::manage_state(&mut gc);
            let ptr = match gc.arena.alloc_box(boxed) {
                Ok(arena_ptr) => arena_ptr,
                Err(boxed) => {
                    // Fallback for oversized or overaligned GcBox allocations.
                    // SAFETY: `Box::into_raw` never returns null.
                    unsafe { NonNull::new_unchecked(Box::into_raw(Box::new(boxed))) }
                }
            };
            let erased: NonNull<GcBox<NonTraceable>> = ptr.cast();

            gc.young_strongs.push(erased);
            gc.runtime.young_bytes += element_size;
            gc.runtime.bytes_allocated += element_size;

            st.fast.arm_from(&gc);
            ptr
        })
    }

    /// Promotes a freshly allocated `GcBox` (the tail of `young_strongs`) to the old generation.
    ///
    /// Used by `Gc::new_cyclic` if its weak handle was promoted during `data_fn`,
    /// preserving the invariant that no old ephemeron holds a young key.
    fn promote_fresh_gc(ptr: GcErasedPointer) {
        BOA_GC.with(|st| {
            let mut gc = st.gc.borrow_mut();
            st.fast.flush_into(&mut gc);
            // SAFETY: `ptr` is a live `GcBox` just allocated by `alloc_gc`.
            let node_ref = unsafe { ptr.as_ref() };
            if !node_ref.is_young() {
                return;
            }
            if gc.young_strongs.last().copied() == Some(ptr) {
                gc.young_strongs.pop();
            } else if let Some(pos) = gc.young_strongs.iter().rposition(|&p| p == ptr) {
                gc.young_strongs.swap_remove(pos);
            } else {
                return;
            }
            node_ref.promote();
            gc.runtime.young_bytes = gc.runtime.young_bytes.saturating_sub(node_ref.size());
            gc.strongs.push(ptr);
        });
    }

    fn alloc_ephemeron<K: Trace + ?Sized, V: Trace>(
        value: EphemeronBox<K, V>,
    ) -> NonNull<EphemeronBox<K, V>> {
        let element_size = size_of_val::<EphemeronBox<K, V>>(&value);
        BOA_GC.with(|st| {
            let mut gc = st.gc.borrow_mut();
            st.fast.flush_into(&mut gc);

            Self::manage_state(&mut gc);
            // Safety: value cannot be a null pointer, since `Box` cannot return null pointers.
            let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(Box::new(value))) };
            let erased: NonNull<dyn ErasedEphemeronBox> = ptr;

            gc.young_weaks.push(erased);
            gc.runtime.young_bytes += element_size;
            gc.runtime.bytes_allocated += element_size;

            ptr
        })
    }

    fn alloc_weak_map<K: Trace + ?Sized, V: Trace>() -> WeakMap<K, V> {
        let weak_map = WeakMap {
            inner: Gc::new(GcRefCell::new(RawWeakMap::new())),
        };
        let weak = WeakGc::new(&weak_map.inner);

        BOA_GC.with(|st| {
            let mut gc = st.gc.borrow_mut();
            st.fast.flush_into(&mut gc);

            let weak_box = WeakMapBox { map: weak };

            // Safety: value cannot be a null pointer, since `Box` cannot return null pointers.
            let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(Box::new(weak_box))) };
            let erased: ErasedWeakMapBoxPointer = ptr;

            gc.weak_maps.push(erased);

            weak_map
        })
    }

    fn manage_state(gc: &mut BoaGc) {
        if gc.runtime.young_bytes > gc.config.nursery_threshold {
            Collector::collect_minor(gc);

            if gc.runtime.bytes_allocated > gc.config.threshold {
                Collector::collect_major(gc);

                // Post collection check
                // If the allocated bytes are still above the threshold, increase the threshold.
                if gc.runtime.bytes_allocated
                    > gc.config.threshold / 100 * gc.config.used_space_percentage
                {
                    gc.config.threshold =
                        gc.runtime.bytes_allocated / gc.config.used_space_percentage * 100;
                }
            }
        }
    }
}

struct Unreachables {
    strong: Vec<GcErasedPointer>,
    weak: Vec<NonNull<dyn ErasedEphemeronBox>>,
    has_custom_finalizer: bool,
}

/// Drops a `GcBox` allocated either in a nursery chunk or via `Box::new`,
/// returning its size in bytes. Skips `drop_in_place` for trivially-droppable
/// arena boxes and batches nursery chunk live-count decrements.
#[inline]
unsafe fn drop_gc_box_batched(node: GcErasedPointer, batcher: &mut ChunkLiveBatcher) -> usize {
    // SAFETY: Caller guarantees `node` is a valid live `GcBox` that has not been dropped.
    let node_ref = unsafe { node.as_ref() };
    let size = node_ref.size();
    if node_ref.is_arena() {
        if node_ref.needs_drop() {
            let drop_in_place = node_ref.drop_in_place_fn();
            // SAFETY: `drop_in_place` matches the concrete type of `node`.
            unsafe {
                drop_in_place(node);
            }
        }
        // SAFETY: `node` lives in a 64 KiB-aligned nursery chunk.
        unsafe {
            batcher.record_dead(node);
        }
    } else {
        let drop_fn = node_ref.drop_fn();
        // SAFETY: `drop_fn` matches the concrete type of `node`, which was allocated by `Box::new`.
        unsafe {
            drop_fn(node);
        }
    }
    size
}

/// This collector currently functions in four main phases
///
/// Mark -> Finalize -> (optional Re-Mark) -> Sweep
///
/// 1. Mark nodes as reachable.
/// 2. Finalize unreachable nodes that require ref-count release or custom finalization.
/// 3. Mark again ONLY if any finalized node or ephemeron had a custom `Finalize`
///    implementation that could resurrect dead nodes.
/// 4. Sweep and drop all dead nodes.
struct Collector;

impl Collector {
    /// Run a minor collection on only the young (nursery) generation.
    ///
    /// Old-generation objects are not traced during `trace_non_roots`, so any
    /// young object referenced from the old generation automatically has
    /// `non_root_count < ref_count` and is treated as a minor-GC root without
    /// requiring write barriers.
    fn collect_minor(gc: &mut BoaGc) {
        if gc.young_strongs.is_empty() && gc.young_weaks.is_empty() {
            gc.runtime.young_bytes = 0;
            return;
        }

        gc.runtime.minor_collections += 1;
        let young_bytes_before = gc.runtime.young_bytes;

        {
            let _minor_guard = MinorTraceGuard::new();
            Self::trace_non_roots_slice(&gc.young_strongs, &gc.young_weaks);
        }

        let mut tracer = Tracer::new_minor();

        let unreachables = Self::mark_heap(
            &mut tracer,
            &gc.young_strongs,
            &gc.young_weaks,
            &gc.weak_maps,
        );

        assert!(tracer.is_empty(), "The queue should be empty");

        let has_custom_finalizer = unreachables.has_custom_finalizer;
        if !unreachables.strong.is_empty() || !unreachables.weak.is_empty() {
            // SAFETY: All passed pointers are valid, since we won't deallocate until sweep.
            unsafe { Self::finalize(unreachables) };

            if has_custom_finalizer {
                let _final_unreachables = Self::mark_heap(
                    &mut tracer,
                    &gc.young_strongs,
                    &gc.young_weaks,
                    &gc.weak_maps,
                );
            }
        }

        let mut swept_bytes = 0usize;
        let (swept_any, weak_swept) = {
            let _guard = DropGuard::new();
            let mut swept_any = false;
            let mut weak_swept = false;
            let mut batcher = ChunkLiveBatcher::new();

            for node in gc.young_strongs.drain(..) {
                // SAFETY: Every pointer in `young_strongs` is valid until dropped here.
                let node_ref = unsafe { node.as_ref() };
                if node_ref.is_marked() {
                    node_ref.header.unmark();
                    node_ref.reset_non_root_count();
                    node_ref.promote();
                    gc.strongs.push(node);
                } else {
                    // SAFETY: Unmarked/unreachable node is dropped once here.
                    let size = unsafe { drop_gc_box_batched(node, &mut batcher) };
                    gc.runtime.bytes_allocated -= size;
                    swept_bytes += size;
                    swept_any = true;
                }
            }
            // SAFETY: Flush pending batched live-count decrements before recycling chunks.
            unsafe { batcher.flush() };

            for eph in gc.young_weaks.drain(..) {
                // SAFETY: Every pointer in `young_weaks` is valid until dropped here.
                let eph_ref = unsafe { eph.as_ref() };
                let header = eph_ref.header();
                if header.is_marked() {
                    header.unmark();
                    header.reset_non_root_count();
                    header.promote();
                    gc.weaks.push(eph);
                } else {
                    // SAFETY: Unmarked ephemeron was allocated by `Box::into_raw(Box::new(..))`.
                    let unmarked_eph = unsafe { Box::from_raw(eph.as_ptr()) };
                    let unallocated_bytes = size_of_val(&*unmarked_eph);
                    gc.runtime.bytes_allocated -= unallocated_bytes;
                    swept_bytes += unallocated_bytes;
                    swept_any = true;
                    weak_swept = true;
                }
            }

            (swept_any, weak_swept)
        };

        gc.runtime.young_bytes = 0;

        // Adaptive nursery sizing (2 MiB to 16 MiB) based on promotion rate.
        if young_bytes_before > 0 {
            let promoted_bytes = young_bytes_before.saturating_sub(swept_bytes);
            if promoted_bytes.saturating_mul(100) > young_bytes_before.saturating_mul(40) {
                gc.config.nursery_threshold =
                    gc.config.nursery_threshold.saturating_mul(2).min(MAX_NURSERY_THRESHOLD);
            } else if promoted_bytes.saturating_mul(100) < young_bytes_before.saturating_mul(15) {
                gc.config.nursery_threshold =
                    (gc.config.nursery_threshold / 2).max(MIN_NURSERY_THRESHOLD);
            }
        }

        if swept_any {
            bump_collection_epoch();
        }

        if weak_swept && !gc.weak_maps.is_empty() {
            for w in &gc.weak_maps {
                // SAFETY: weak_maps entries remain valid until swept in a major collection.
                let node_ref = unsafe { w.as_ref() };
                if node_ref.is_live() {
                    node_ref.clear_dead_entries();
                }
            }
        }

        gc.arena.recycle_after_minor(gc.config.max_free_chunks());
    }

    /// Run a full collection on both young and old generations.
    fn collect_major(gc: &mut BoaGc) {
        gc.runtime.collections += 1;

        // Fold any remaining nursery allocations into the full heap lists.
        for node in gc.young_strongs.drain(..) {
            // SAFETY: Every pointer in `young_strongs` is valid.
            unsafe { node.as_ref().promote() };
            gc.strongs.push(node);
        }
        for eph in gc.young_weaks.drain(..) {
            // SAFETY: Every pointer in `young_weaks` is valid.
            unsafe { eph.as_ref().header().promote() };
            gc.weaks.push(eph);
        }
        gc.runtime.young_bytes = 0;

        Self::trace_non_roots_slice(&gc.strongs, &gc.weaks);

        let mut tracer = Tracer::new();

        let unreachables = Self::mark_heap(&mut tracer, &gc.strongs, &gc.weaks, &gc.weak_maps);

        assert!(tracer.is_empty(), "The queue should be empty");

        // Only finalize if there are any unreachable nodes.
        let has_custom_finalizer = unreachables.has_custom_finalizer;
        if !unreachables.strong.is_empty() || !unreachables.weak.is_empty() {
            // Finalize all the unreachable nodes.
            // SAFETY: All passed pointers are valid, since we won't deallocate until `Self::sweep`.
            unsafe { Self::finalize(unreachables) };

            if has_custom_finalizer {
                // Reuse the tracer's already allocated capacity.
                let _final_unreachables =
                    Self::mark_heap(&mut tracer, &gc.strongs, &gc.weaks, &gc.weak_maps);
            }
        }

        // SAFETY: All pointers in `gc.strongs` and `gc.weaks` are valid per GC invariants.
        let swept_any = unsafe {
            Self::sweep(
                &mut gc.strongs,
                &mut gc.weaks,
                &mut gc.runtime.bytes_allocated,
            )
        };

        if swept_any {
            bump_collection_epoch();
        }

        // Weak maps have to be cleared after the sweep, since the process dereferences GcBoxes.
        gc.weak_maps.retain(|w| {
            // SAFETY: The caller must ensure the validity of every node of `heap_start`.
            let node_ref = unsafe { w.as_ref() };

            if node_ref.is_live() {
                node_ref.clear_dead_entries();

                true
            } else {
                // SAFETY:
                // The `Allocator` must always ensure its start node is a valid, non-null pointer that
                // was allocated by `Box::from_raw(Box::new(..))`.
                let _unmarked_node = unsafe { Box::from_raw(w.as_ptr()) };

                false
            }
        });

        gc.arena.recycle_after_major(gc.config.max_free_chunks());

        gc.strongs.shrink_to(gc.strongs.len() >> 2);
        gc.weaks.shrink_to(gc.weaks.len() >> 2);
        gc.weak_maps.shrink_to(gc.weak_maps.len() >> 2);
    }

    fn trace_non_roots_slice(strongs: &[GcErasedPointer], weaks: &[EphemeronPointer]) {
        // Count all the handles located in GC heap.
        // Then, we can find whether there is a reference from other places, and they are the roots.
        for node in strongs {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let trace_non_roots_fn = unsafe { node.as_ref() }.trace_non_roots_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
            unsafe {
                trace_non_roots_fn(*node);
            }
        }

        for eph in weaks {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            eph_ref.trace_non_roots();
        }
    }

    /// Walk the heap and mark any nodes deemed reachable
    fn mark_heap(
        tracer: &mut Tracer,
        strongs: &[GcErasedPointer],
        weaks: &[EphemeronPointer],
        weak_maps: &[ErasedWeakMapBoxPointer],
    ) -> Unreachables {
        // Walk the list, tracing and marking the nodes
        let mut strong_dead = Vec::new();
        let mut pending_ephemerons = Vec::new();

        // === Preliminary mark phase ===
        //
        // 0. Get the naive list of possibly dead nodes.
        for node in strongs {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let node_ref = unsafe { node.as_ref() };
            if node_ref.is_rooted() {
                tracer.enqueue(*node);

                // SAFETY: all nodes must be valid as this phase cannot drop any node.
                unsafe {
                    tracer.trace_until_empty();
                }
            } else if !node_ref.is_marked() && node_ref.needs_finalize() {
                strong_dead.push(*node);
            }
        }

        // 0.1. Early return if there are no ephemerons in the GC
        if weaks.is_empty() {
            let mut has_custom_finalizer = false;
            strong_dead.retain_mut(|node| {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let node_ref = unsafe { node.as_ref() };
                if node_ref.is_marked() {
                    false
                } else {
                    if node_ref.has_custom_finalizer() {
                        has_custom_finalizer = true;
                    }
                    true
                }
            });
            return Unreachables {
                strong: strong_dead,
                weak: Vec::new(),
                has_custom_finalizer,
            };
        }

        // === Weak mark phase ===
        //
        //
        // 1. Get the naive list of ephemerons that are supposedly dead or their key is dead and
        // trace all the ephemerons that have roots and their keys are live. Also remove from
        // this list the ephemerons that are marked but their value is dead.
        for eph in weaks {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            let header = eph_ref.header();
            if header.is_rooted() {
                header.mark();
            }
            // SAFETY: the garbage collector ensures `eph_ref` always points to valid data.
            if unsafe { !eph_ref.trace(tracer) } {
                pending_ephemerons.push(*eph);
            }

            // SAFETY: all nodes must be valid as this phase cannot drop any node.
            unsafe {
                tracer.trace_until_empty();
            }
        }

        // 2. Trace all the weak pointers in the live weak maps to make sure they do not get swept.
        for w in weak_maps {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let node_ref = unsafe { w.as_ref() };

            // SAFETY: The garbage collector ensures that all nodes are valid.
            unsafe { node_ref.trace(tracer) };

            // SAFETY: all nodes must be valid as this phase cannot drop any node.
            unsafe {
                tracer.trace_until_empty();
            }
        }

        // 3. Iterate through all pending ephemerons, removing the ones which have been successfully
        // traced. If there are no changes in the pending ephemerons list, it means that there are no
        // more reachable ephemerons from the remaining ephemeron values.
        let mut previous_len = pending_ephemerons.len();
        loop {
            pending_ephemerons.retain_mut(|eph| {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let eph_ref = unsafe { eph.as_ref() };
                // SAFETY: the garbage collector ensures `eph_ref` always points to valid data.
                let is_key_marked = unsafe { !eph_ref.trace(tracer) };

                // SAFETY: all nodes must be valid as this phase cannot drop any node.
                unsafe {
                    tracer.trace_until_empty();
                }

                is_key_marked
            });

            if previous_len == pending_ephemerons.len() {
                break;
            }

            previous_len = pending_ephemerons.len();
        }

        // 4. The remaining list should contain the ephemerons that are either unreachable or its key
        // is dead. Cleanup the strong pointers since this procedure could have marked some more strong
        // pointers.
        let mut has_custom_finalizer = false;
        strong_dead.retain_mut(|node| {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let node_ref = unsafe { node.as_ref() };
            if node_ref.is_marked() {
                false
            } else {
                if node_ref.has_custom_finalizer() {
                    has_custom_finalizer = true;
                }
                true
            }
        });
        if !has_custom_finalizer {
            for eph in &pending_ephemerons {
                // SAFETY: `eph` is valid until sweep.
                if unsafe { eph.as_ref().has_custom_finalizer() } {
                    has_custom_finalizer = true;
                    break;
                }
            }
        }

        Unreachables {
            strong: strong_dead,
            weak: pending_ephemerons,
            has_custom_finalizer,
        }
    }

    /// # Safety
    ///
    /// Passing a `strong` or a `weak` vec with invalid pointers will result in Undefined Behaviour.
    unsafe fn finalize(unreachables: Unreachables) {
        for node in unreachables.strong {
            // SAFETY: The caller must ensure all pointers inside `unreachables.strong` are valid.
            let node_ref = unsafe { node.as_ref() };
            let run_finalizer_fn = node_ref.run_finalizer_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
            unsafe {
                run_finalizer_fn(node);
            }
        }
        for node in unreachables.weak {
            // SAFETY: The caller must ensure all pointers inside `unreachables.weak` are valid.
            let node = unsafe { node.as_ref() };
            node.finalize_and_clear();
        }
    }

    /// # Safety
    ///
    /// - Providing an invalid pointer in the `heap_start` or in any of the headers of each
    ///   node will result in Undefined Behaviour.
    /// - Providing a list of pointers that weren't allocated by `Allocator`
    ///   will result in Undefined Behaviour.
    unsafe fn sweep(
        strong: &mut Vec<GcErasedPointer>,
        weak: &mut Vec<EphemeronPointer>,
        total_allocated: &mut usize,
    ) -> bool {
        let _guard = DropGuard::new();
        let mut swept_any = false;
        let mut batcher = ChunkLiveBatcher::new();

        strong.retain(|node| {
            // SAFETY: The caller must ensure the validity of every node of `heap_start`.
            let node_ref = unsafe { node.as_ref() };
            if node_ref.is_marked() {
                node_ref.header.unmark();
                node_ref.reset_non_root_count();

                true
            } else {
                // SAFETY: The algorithm ensures only unmarked/unreachable pointers are dropped.
                let size = unsafe { drop_gc_box_batched(*node, &mut batcher) };
                *total_allocated -= size;
                swept_any = true;

                false
            }
        });
        // SAFETY: Flush any remaining batched chunk live-count decrements.
        unsafe { batcher.flush() };

        weak.retain(|eph| {
            // SAFETY: The caller must ensure the validity of every node of `heap_start`.
            let eph_ref = unsafe { eph.as_ref() };
            let header = eph_ref.header();
            if header.is_marked() {
                header.unmark();
                header.reset_non_root_count();

                true
            } else {
                // SAFETY: The algorithm ensures only unmarked/unreachable pointers are dropped.
                // The caller must ensure all pointers were allocated by `Box::into_raw(Box::new(..))`.
                let unmarked_eph = unsafe { Box::from_raw(eph.as_ptr()) };
                let unallocated_bytes = size_of_val(&*unmarked_eph);
                *total_allocated -= unallocated_bytes;
                swept_any = true;

                false
            }
        });

        swept_any
    }

    // Clean up the heap when BoaGc is dropped
    fn dump(gc: &mut BoaGc) {
        // Weak maps have to be dropped first, since the process dereferences GcBoxes.
        // This can be done without initializing a dropguard since no GcBox's are being dropped.
        for node in mem::take(&mut gc.weak_maps) {
            // SAFETY:
            // The `Allocator` must always ensure its start node is a valid, non-null pointer that
            // was allocated by `Box::from_raw(Box::new(..))`.
            let _unmarked_node = unsafe { Box::from_raw(node.as_ptr()) };
        }

        // Not initializing a dropguard since this should only be invoked when BOA_GC is being dropped.
        {
            let _guard = DropGuard::new();
            let mut batcher = ChunkLiveBatcher::new();

            for node in mem::take(&mut gc.young_strongs)
                .into_iter()
                .chain(mem::take(&mut gc.strongs))
            {
                // SAFETY: Every pointer was allocated by `Allocator` and is dropped once here.
                let _size = unsafe { drop_gc_box_batched(node, &mut batcher) };
            }
            // SAFETY: Flush batched chunk decrements before deallocating chunks.
            unsafe { batcher.flush() };

            for node in mem::take(&mut gc.young_weaks)
                .into_iter()
                .chain(mem::take(&mut gc.weaks))
            {
                // SAFETY:
                // The `Allocator` must always ensure its start node is a valid, non-null pointer that
                // was allocated by `Box::from_raw(Box::new(..))`.
                let _unmarked_node = unsafe { Box::from_raw(node.as_ptr()) };
            }
        }

        gc.arena.dealloc_all();
    }
}

/// Forcefully runs a garbage collection of all inaccessible nodes.
pub fn force_collect() {
    BOA_GC.with(|current| {
        let mut gc = current.gc.borrow_mut();
        current.fast.flush_into(&mut gc);

        if gc.runtime.bytes_allocated > 0 {
            Collector::collect_major(&mut gc);
        }
    });
}

#[cfg(test)]
mod test;

/// Returns `true` is any weak maps are currently allocated.
#[cfg(test)]
#[must_use]
pub fn has_weak_maps() -> bool {
    BOA_GC.with(|current| {
        let mut gc = current.gc.borrow_mut();
        current.fast.flush_into(&mut gc);

        !gc.weak_maps.is_empty()
    })
}
