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

/// Size and alignment of each slab arena chunk (32 KiB).
/// Aligning chunks to their own size lets any arena pointer recover its
/// `ChunkHeader` in one bitwise AND instruction.
const SLAB_CHUNK_SIZE: usize = 32 * 1024;
const SLAB_CHUNK_ALIGN: usize = SLAB_CHUNK_SIZE;
const SLAB_DATA_OFFSET: usize = 32;
const SLAB_MAX_OBJ_SIZE: usize = 512;
const SLAB_MAX_OBJ_ALIGN: usize = 16;
const NUM_SIZE_CLASSES: usize = 20;
const MIN_NURSERY_THRESHOLD: usize = 8 * 1_048_576;
const MAX_NURSERY_THRESHOLD: usize = 32 * 1_048_576;
const MIN_MAJOR_THRESHOLD: usize = 64 * 1_048_576;
const MAX_MAJOR_HEADROOM: usize = 40 * 1_048_576;
const MIN_FREE_CHUNKS: usize = 16;
const MAX_FREE_CHUNKS: usize = 1024;
const PARTIAL_REUSE_THRESHOLD: usize = 8;
const FAST_NURSERY_BUF_CAP: usize = 4096;
/// Number of low size classes cached simultaneously in [`FastNursery`] (classes `0..16` = 16..=256 B),
/// eliminating fast-nursery flush/re-arm thrashing when alternating `OrdinaryObject`, `Array`,
/// `EnvironmentNode`, `DeclarativeEnvironment`, `MappedArguments`, and `OrdinaryFunction`.
const FAST_SLAB_CLASSES: usize = 16;
/// Byte offset within a dead slab slot where the intrusive free-list `next` pointer is stored.
/// Placed at offset 8 (overwriting `GcBox::vtable`, never `GcBox::header`) so fused single-pass
/// sweep can safely decrement `GcHeader::ref_count` of an already-swept dead arena peer without
/// corrupting the intrusive free-list link.
const FREE_NEXT_OFFSET: usize = 8;
const _: () = assert!(FREE_NEXT_OFFSET + size_of::<*mut u8>() <= 16);

/// Maps `(size, align)` to `(class_idx, slot_size)` for slab-eligible allocations.
/// Every returned `slot_size` is a multiple of 16 bytes (`>= 16`), guaranteeing
/// alignment for all types with `align <= SLAB_MAX_OBJ_ALIGN` and room for an
/// intrusive free-list pointer when dead.
#[inline]
const fn size_class_of(size: usize, align: usize) -> Option<(usize, usize)> {
    if size == 0 || size > SLAB_MAX_OBJ_SIZE || align > SLAB_MAX_OBJ_ALIGN {
        return None;
    }
    if size <= 256 {
        let idx = (size - 1) >> 4;
        Some((idx, (idx + 1) << 4))
    } else {
        let sub = (size - 257) >> 6;
        let idx = 16 + sub;
        Some((idx, 256 + ((sub + 1) << 6)))
    }
}

/// Header stored at offset 0 of every 16 KiB-aligned slab arena chunk.
#[repr(C)]
struct ChunkHeader {
    live_objects: Cell<usize>,
    offset: Cell<usize>,
    free_head: Cell<*mut u8>,
    class_idx: Cell<u8>,
    in_partial: Cell<bool>,
}

const _: () = assert!(size_of::<ChunkHeader>() <= SLAB_DATA_OFFSET);

/// Per-size-class chunk lists.
///
/// Ownership invariant: every live chunk is owned by at most one of
/// `SlabClass::active`, `SlabClass::chunks`, or `SlabArena::free`.
/// `partial` is a non-owning index of entries in `chunks` that have a
/// non-null `free_head`.
#[derive(Debug)]
struct SlabClass {
    active: Option<NonNull<ChunkHeader>>,
    chunks: Vec<NonNull<ChunkHeader>>,
    partial: Vec<NonNull<ChunkHeader>>,
}

impl SlabClass {
    const fn new() -> Self {
        Self {
            active: None,
            chunks: Vec::new(),
            partial: Vec::new(),
        }
    }
}

/// Size-classed bump + intrusive free-list arena for `GcBox<T>` values.
///
/// Fresh chunks bump-allocate at O(1) speed; dead slots inside partially-live
/// tenured chunks are linked onto each chunk's intrusive free list and reused
/// by subsequent allocations of the same size class so sparse survivors cannot
/// pin gigabytes of dead chunk space.
#[derive(Debug)]
struct SlabArena {
    classes: [SlabClass; NUM_SIZE_CLASSES],
    free: Vec<NonNull<ChunkHeader>>,
}

impl SlabArena {
    const fn new() -> Self {
        Self {
            classes: [const { SlabClass::new() }; NUM_SIZE_CLASSES],
            free: Vec::new(),
        }
    }

    #[inline]
    fn chunk_layout() -> Layout {
        // SAFETY: `SLAB_CHUNK_SIZE` and `SLAB_CHUNK_ALIGN` are both 16384 (valid power of 2).
        unsafe { Layout::from_size_align_unchecked(SLAB_CHUNK_SIZE, SLAB_CHUNK_ALIGN) }
    }

    fn acquire_chunk(&mut self, class_idx: usize) -> NonNull<ChunkHeader> {
        if let Some(chunk) = self.free.pop() {
            // SAFETY: free chunks are valid, aligned, and have no live objects.
            unsafe {
                let header = chunk.as_ref();
                header.live_objects.set(0);
                header.offset.set(SLAB_DATA_OFFSET);
                header.free_head.set(ptr::null_mut());
                header.class_idx.set(class_idx as u8);
                header.in_partial.set(false);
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
        // SAFETY: `header_ptr` is aligned to 16 KiB and has 16 KiB of writable space.
        unsafe {
            ptr::write(
                header_ptr.as_ptr(),
                ChunkHeader {
                    live_objects: Cell::new(0),
                    offset: Cell::new(SLAB_DATA_OFFSET),
                    free_head: Cell::new(ptr::null_mut()),
                    class_idx: Cell::new(class_idx as u8),
                    in_partial: Cell::new(false),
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

    /// Allocates `value` in its size-class slab if it fits size/align limits.
    /// Returns `Ok((ptr, chunk, class_idx, slot_size))` on success, or `Err(value)`
    /// when the object must fall back to the global heap (`Box::new`).
    ///
    /// Order: active chunk bump/free -> clean recycled chunk from `self.free`
    /// (keeps short-lived nursery allocations sequential and unmixed with tenured
    /// chunks) -> partially-live chunks in `partial` (prevents unbounded tenured
    /// chunk growth under sparse survivors) -> fresh OS chunk allocation.
    #[inline]
    fn alloc_box<T: Trace>(
        &mut self,
        value: GcBox<T>,
    ) -> Result<(NonNull<GcBox<T>>, NonNull<ChunkHeader>, usize, usize), GcBox<T>> {
        let size = size_of::<GcBox<T>>();
        let align = align_of::<GcBox<T>>();
        let Some((class_idx, slot_size)) = size_class_of(size, align) else {
            return Err(value);
        };

        // 1. Try the active chunk (prefer sequential bump pointer over free list).
        if let Some(chunk) = self.classes[class_idx].active {
            // SAFETY: `chunk` is a valid initialized `ChunkHeader`.
            let header = unsafe { chunk.as_ref() };
            let offset = header.offset.get();
            if offset + slot_size <= SLAB_CHUNK_SIZE {
                // SAFETY: `offset + slot_size <= SLAB_CHUNK_SIZE` and 16-byte aligned.
                unsafe {
                    let slot_ptr = chunk.as_ptr().cast::<u8>().add(offset).cast::<GcBox<T>>();
                    ptr::write(slot_ptr, value);
                    (*slot_ptr).set_arena();
                    header.offset.set(offset + slot_size);
                    header.live_objects.set(header.live_objects.get() + 1);
                    return Ok((
                        NonNull::new_unchecked(slot_ptr),
                        chunk,
                        class_idx,
                        slot_size,
                    ));
                }
            }
            let free = header.free_head.get();
            if !free.is_null() {
                // SAFETY: `free` points to a dead slot in `chunk` storing `next` at `FREE_NEXT_OFFSET`.
                unsafe {
                    let next = ptr::read(free.add(FREE_NEXT_OFFSET).cast::<*mut u8>());
                    header.free_head.set(next);
                    let slot_ptr = free.cast::<GcBox<T>>();
                    ptr::write(slot_ptr, value);
                    (*slot_ptr).set_arena();
                    header.live_objects.set(header.live_objects.get() + 1);
                    return Ok((
                        NonNull::new_unchecked(slot_ptr),
                        chunk,
                        class_idx,
                        slot_size,
                    ));
                }
            }
            self.classes[class_idx].chunks.push(chunk);
            self.classes[class_idx].active = None;
        }

        // 2. When a size class has accumulated fragmented partially-live tenured chunks
        // (or no clean recycled chunk is cached in `self.free`), reuse dead slots from
        // `partial` before acquiring a clean/fresh chunk so sparse-survivor workloads
        // cannot pin unbounded half-empty tenured chunks in RSS.
        if self.classes[class_idx].partial.len() >= PARTIAL_REUSE_THRESHOLD || self.free.is_empty()
        {
            while let Some(&chunk) = self.classes[class_idx].partial.last() {
                // SAFETY: every entry in `partial` is a live chunk owned by `chunks`.
                let header = unsafe { chunk.as_ref() };
                let free = header.free_head.get();
                if !free.is_null() {
                    // SAFETY: `free` points to a dead `slot_size`-byte 16-byte-aligned slot
                    // holding the next free-list pointer at `FREE_NEXT_OFFSET`.
                    unsafe {
                        let next = ptr::read(free.add(FREE_NEXT_OFFSET).cast::<*mut u8>());
                        header.free_head.set(next);
                        let slot_ptr = free.cast::<GcBox<T>>();
                        ptr::write(slot_ptr, value);
                        (*slot_ptr).set_arena();
                        header.live_objects.set(header.live_objects.get() + 1);
                        if next.is_null() {
                            header.in_partial.set(false);
                            self.classes[class_idx].partial.pop();
                        }
                        return Ok((
                            NonNull::new_unchecked(slot_ptr),
                            chunk,
                            class_idx,
                            slot_size,
                        ));
                    }
                }
                header.in_partial.set(false);
                self.classes[class_idx].partial.pop();
            }
        }

        // 3. Acquire a clean recycled chunk from `self.free` (or allocate a fresh OS chunk)
        // and make it active so short-lived nursery objects bump-allocate sequentially.
        let chunk = self.acquire_chunk(class_idx);
        self.classes[class_idx].active = Some(chunk);
        // SAFETY: `SLAB_DATA_OFFSET + slot_size <= SLAB_CHUNK_SIZE` and 16-byte aligned.
        unsafe {
            let slot_ptr = chunk
                .as_ptr()
                .cast::<u8>()
                .add(SLAB_DATA_OFFSET)
                .cast::<GcBox<T>>();
            ptr::write(slot_ptr, value);
            (*slot_ptr).set_arena();
            let header = chunk.as_ref();
            header.offset.set(SLAB_DATA_OFFSET + slot_size);
            header.live_objects.set(1);
            Ok((
                NonNull::new_unchecked(slot_ptr),
                chunk,
                class_idx,
                slot_size,
            ))
        }
    }

    /// Reclaims empty chunks (caching up to `max_free`, deallocating the rest) and
    /// rebuilds each class's `partial` reuse list from surviving chunks with dead slots.
    fn recycle(&mut self, max_free: usize) {
        let mut free_chunks = mem::take(&mut self.free);
        for class in &mut self.classes {
            if let Some(active) = class.active {
                // SAFETY: `active` is a valid chunk.
                let header = unsafe { active.as_ref() };
                if header.live_objects.get() == 0 {
                    header.offset.set(SLAB_DATA_OFFSET);
                    header.free_head.set(ptr::null_mut());
                    header.in_partial.set(false);
                }
            }

            class.partial.clear();
            let prev_chunks = mem::take(&mut class.chunks);
            for chunk in prev_chunks {
                // SAFETY: `chunk` is a valid chunk owned by `class.chunks`.
                let header = unsafe { chunk.as_ref() };
                let live = header.live_objects.get();
                if live == 0 {
                    header.in_partial.set(false);
                    if free_chunks.len() < max_free {
                        header.offset.set(SLAB_DATA_OFFSET);
                        header.free_head.set(ptr::null_mut());
                        free_chunks.push(chunk);
                    } else {
                        // SAFETY: chunk has 0 live objects and is no longer referenced.
                        unsafe {
                            Self::dealloc_chunk(chunk);
                        }
                    }
                } else {
                    class.chunks.push(chunk);
                    if !header.free_head.get().is_null() {
                        header.in_partial.set(true);
                        class.partial.push(chunk);
                    } else {
                        header.in_partial.set(false);
                    }
                }
            }
        }
        // Trim any surplus cached free chunks back to the OS.
        while free_chunks.len() > max_free {
            if let Some(chunk) = free_chunks.pop() {
                // SAFETY: free chunk has 0 live objects.
                unsafe {
                    Self::dealloc_chunk(chunk);
                }
            }
        }
        self.free = free_chunks;
    }

    fn chunk_counts(&self) -> (usize, usize, usize) {
        let mut active = 0usize;
        let mut tenured = 0usize;
        for class in &self.classes {
            if class.active.is_some() {
                active += 1;
            }
            tenured += class.chunks.len();
        }
        (active, tenured, self.free.len())
    }

    fn dealloc_all(&mut self) {
        for class in &mut self.classes {
            class.partial.clear();
            if let Some(active) = class.active.take() {
                // SAFETY: all objects in all chunks have already been dropped by `dump`.
                unsafe {
                    Self::dealloc_chunk(active);
                }
            }
            for chunk in mem::take(&mut class.chunks) {
                // SAFETY: all objects in all chunks have already been dropped by `dump`.
                unsafe {
                    Self::dealloc_chunk(chunk);
                }
            }
        }
        for chunk in mem::take(&mut self.free) {
            // SAFETY: all objects in all chunks have already been dropped by `dump`.
            unsafe {
                Self::dealloc_chunk(chunk);
            }
        }
    }
}

/// Batches `ChunkHeader::live_objects` decrements and intrusive free-list head
/// updates across consecutive dead objects from the same 32 KiB slab chunk.
struct ChunkLiveBatcher {
    last_header: *const ChunkHeader,
    last_free_head: *mut u8,
    pending_dead: usize,
}

impl ChunkLiveBatcher {
    #[inline]
    const fn new() -> Self {
        Self {
            last_header: ptr::null(),
            last_free_head: ptr::null_mut(),
            pending_dead: 0,
        }
    }

    #[inline(always)]
    unsafe fn record_dead(&mut self, node: GcErasedPointer) {
        let slot = node.as_ptr().cast::<u8>();
        // Preserve pointer provenance via `map_addr` while masking down to the 32 KiB chunk base.
        let header = slot
            .map_addr(|addr| addr & !(SLAB_CHUNK_SIZE - 1))
            .cast::<ChunkHeader>()
            .cast_const();
        if ptr::addr_eq(header, self.last_header) {
            // SAFETY: `slot` was just dropped and is >= 16 bytes, 16-byte aligned;
            // writing at `FREE_NEXT_OFFSET` preserves bytes 0..8 (`GcHeader`).
            unsafe {
                ptr::write(slot.add(FREE_NEXT_OFFSET).cast::<*mut u8>(), self.last_free_head);
            }
            self.last_free_head = slot;
            self.pending_dead += 1;
        } else {
            // SAFETY: Flushes previous valid chunk header if any.
            unsafe { self.flush() };
            // SAFETY: `header` points to a live `ChunkHeader`.
            let next = unsafe { (*header).free_head.get() };
            // SAFETY: `slot` was just dropped and is >= 16 bytes, 16-byte aligned.
            unsafe {
                ptr::write(slot.add(FREE_NEXT_OFFSET).cast::<*mut u8>(), next);
            }
            self.last_header = header;
            self.last_free_head = slot;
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
            header.free_head.set(self.last_free_head);
            self.pending_dead = 0;
        }
    }
}

/// Per-size-class bump/free-list cursor cached inside [`FastNursery`].
struct FastSlabSlot {
    chunk_base: Cell<*mut u8>,
    offset: Cell<usize>,
    free_head: Cell<*mut u8>,
    active_allocs: Cell<usize>,
}

impl FastSlabSlot {
    const fn new() -> Self {
        Self {
            chunk_base: Cell::new(ptr::null_mut()),
            offset: Cell::new(SLAB_CHUNK_SIZE),
            free_head: Cell::new(ptr::null_mut()),
            active_allocs: Cell::new(0),
        }
    }
}

/// Fast thread-local allocation cache backed solely by `Cell`s so common-case
/// `Gc::new` allocates (from either the active chunk's free list or bump pointer)
/// without borrowing `RefCell<BoaGc>`, caching up to [`FAST_SLAB_CLASSES`] size
/// classes simultaneously to avoid thrashing across object/environment/closure types.
struct FastNursery {
    armed_mask: Cell<u16>,
    slots: [FastSlabSlot; FAST_SLAB_CLASSES],
    remaining_bytes: Cell<usize>,
    young_bytes_delta: Cell<usize>,
    buf_ptr: Cell<*mut GcErasedPointer>,
    buf_len: Cell<usize>,
    buf_cap: Cell<usize>,
}

impl FastNursery {
    const fn new() -> Self {
        Self {
            armed_mask: Cell::new(0),
            slots: [const { FastSlabSlot::new() }; FAST_SLAB_CLASSES],
            remaining_bytes: Cell::new(0),
            young_bytes_delta: Cell::new(0),
            buf_ptr: Cell::new(ptr::null_mut()),
            buf_len: Cell::new(0),
            buf_cap: Cell::new(0),
        }
    }

    #[inline(always)]
    fn try_reserve_slot(
        &self,
        class_idx: usize,
        slot_size: usize,
        obj_size: usize,
    ) -> Option<*mut u8> {
        if class_idx >= FAST_SLAB_CLASSES {
            return None;
        }
        // SAFETY: `class_idx < FAST_SLAB_CLASSES`.
        let s = unsafe { self.slots.get_unchecked(class_idx) };
        let base = s.chunk_base.get();
        if base.is_null() {
            return None;
        }
        let idx = self.buf_len.get();
        let rem = self.remaining_bytes.get();
        if idx >= self.buf_cap.get() || obj_size > rem {
            return None;
        }

        let offset = s.offset.get();
        let next = offset + slot_size;
        let slot = if next <= SLAB_CHUNK_SIZE {
            s.offset.set(next);
            // SAFETY: `base` is a valid 32 KiB-aligned chunk pointer and `next <= SLAB_CHUNK_SIZE`.
            unsafe { base.add(offset) }
        } else {
            let free = s.free_head.get();
            if free.is_null() {
                return None;
            }
            // SAFETY: `free` is a valid dead slot in `base` holding the next pointer at `FREE_NEXT_OFFSET`.
            let next_free = unsafe { ptr::read(free.add(FREE_NEXT_OFFSET).cast::<*mut u8>()) };
            s.free_head.set(next_free);
            free
        };

        // SAFETY: `idx < buf_cap` and `buf_ptr` points to `buf_cap` allocated slots.
        unsafe {
            self.buf_ptr
                .get()
                .add(idx)
                .write(NonNull::new_unchecked(slot.cast::<GcBox<NonTraceable>>()));
        }
        self.buf_len.set(idx + 1);
        s.active_allocs.set(s.active_allocs.get() + 1);
        self.young_bytes_delta
            .set(self.young_bytes_delta.get() + obj_size);
        self.remaining_bytes.set(rem - obj_size);
        Some(slot)
    }

    #[inline]
    fn flush_class(&self, class_idx: usize) {
        if class_idx >= FAST_SLAB_CLASSES {
            return;
        }
        // SAFETY: `class_idx < FAST_SLAB_CLASSES`.
        let s = unsafe { self.slots.get_unchecked(class_idx) };
        let base = s.chunk_base.get();
        if !base.is_null() {
            let active_allocs = s.active_allocs.get();
            // SAFETY: `base` points to a live chunk's `ChunkHeader` until flushed.
            unsafe {
                let header = &*base.cast::<ChunkHeader>();
                header.offset.set(s.offset.get());
                header.free_head.set(s.free_head.get());
                if active_allocs > 0 {
                    header
                        .live_objects
                        .set(header.live_objects.get() + active_allocs);
                }
            }
            s.active_allocs.set(0);
            s.chunk_base.set(ptr::null_mut());
            s.free_head.set(ptr::null_mut());
            s.offset.set(SLAB_CHUNK_SIZE);
            self.armed_mask
                .set(self.armed_mask.get() & !(1u16 << class_idx));
        }
    }

    #[inline]
    fn flush_into(&self, gc: &mut BoaGc) {
        let mut mask = self.armed_mask.get();
        if mask != 0 {
            self.armed_mask.set(0);
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                // SAFETY: `c < FAST_SLAB_CLASSES` because only bits `0..FAST_SLAB_CLASSES` are ever set.
                let s = unsafe { self.slots.get_unchecked(c) };
                let base = s.chunk_base.get();
                if !base.is_null() {
                    let active_allocs = s.active_allocs.get();
                    // SAFETY: `base` points to a live chunk's `ChunkHeader` until flushed.
                    unsafe {
                        let header = &*base.cast::<ChunkHeader>();
                        header.offset.set(s.offset.get());
                        header.free_head.set(s.free_head.get());
                        if active_allocs > 0 {
                            header
                                .live_objects
                                .set(header.live_objects.get() + active_allocs);
                        }
                    }
                    s.active_allocs.set(0);
                    s.chunk_base.set(ptr::null_mut());
                    s.free_head.set(ptr::null_mut());
                    s.offset.set(SLAB_CHUNK_SIZE);
                }
            }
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
            gc.runtime.young_bytes_since_minor += delta;
            gc.runtime.bytes_allocated += delta;
            self.young_bytes_delta.set(0);
        }
        self.remaining_bytes.set(0);
    }

    #[inline]
    fn arm_slot_only(&self, chunk: NonNull<ChunkHeader>, class_idx: usize) {
        if class_idx >= FAST_SLAB_CLASSES {
            return;
        }
        // SAFETY: `chunk` is a valid initialized `ChunkHeader` and `class_idx < FAST_SLAB_CLASSES`.
        let header = unsafe { chunk.as_ref() };
        let s = unsafe { self.slots.get_unchecked(class_idx) };
        s.chunk_base.set(chunk.as_ptr().cast::<u8>());
        s.offset.set(header.offset.get());
        s.free_head.set(header.free_head.get());
        s.active_allocs.set(0);
        self.armed_mask
            .set(self.armed_mask.get() | (1u16 << class_idx));
    }

    #[inline]
    fn arm_from_chunk(
        &self,
        gc: &BoaGc,
        young_external: usize,
        chunk: NonNull<ChunkHeader>,
        class_idx: usize,
        _slot_size: usize,
    ) {
        if class_idx >= FAST_SLAB_CLASSES {
            return;
        }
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

        let young_used = gc
            .runtime
            .young_bytes_since_minor
            .saturating_add(young_external);
        let remaining = gc.config.nursery_threshold.saturating_sub(young_used);
        if remaining == 0 {
            self.remaining_bytes.set(0);
            return;
        }

        self.remaining_bytes.set(remaining);
        self.arm_slot_only(chunk, class_idx);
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
    /// Currently live external backing-store bytes (ArrayBuffer, SourceText, CodeBlock, Map/Set).
    /// Stored in `Cell`s outside `RefCell<BoaGc>` so `Drop` during sweep can decrement without borrowing.
    external_bytes: Cell<usize>,
    /// External bytes allocated since the last minor collection.
    young_external_bytes: Cell<usize>,
    /// Unsubtracted external allocation pressure (e.g. dense Array growth) since the last major collection.
    noted_external_since_major: Cell<usize>,
    /// Cached nursery threshold for triggering minor GC on external allocation pressure.
    nursery_trigger_bytes: Cell<usize>,
    /// Cached major threshold for triggering major GC on external allocation pressure.
    major_trigger_bytes: Cell<usize>,
    /// Set when external allocation pressure exceeded threshold while GC could not run immediately.
    external_gc_pending: Cell<bool>,
    /// Set when any allocation in the young generation has a custom `Finalize` capable of resurrection.
    young_has_custom_finalizer: Cell<bool>,
    gc: RefCell<BoaGc>,
}

impl GcThreadState {
    #[inline]
    fn sync_external_trigger(&self, gc: &BoaGc) {
        self.nursery_trigger_bytes.set(gc.config.nursery_threshold);
        self.major_trigger_bytes.set(gc.config.threshold);
    }

    #[inline]
    fn record_peak(&self, gc: &mut BoaGc) {
        let total = gc
            .runtime
            .bytes_allocated
            .saturating_add(self.external_bytes.get());
        if total > gc.runtime.peak_bytes_allocated {
            gc.runtime.peak_bytes_allocated = total;
        }
    }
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
    external_bytes: Cell::new(0),
    young_external_bytes: Cell::new(0),
    noted_external_since_major: Cell::new(0),
    nursery_trigger_bytes: Cell::new(MIN_NURSERY_THRESHOLD),
    major_trigger_bytes: Cell::new(MIN_MAJOR_THRESHOLD),
    external_gc_pending: Cell::new(false),
    young_has_custom_finalizer: Cell::new(false),
    gc: RefCell::new(BoaGc {
        config: GcConfig::DEFAULT,
        runtime: GcRuntimeData {
            collections: 0,
            minor_collections: 0,
            bytes_allocated: 0,
            young_bytes: 0,
            young_bytes_since_minor: 0,
            live_bytes_after_last_major: 0,
            peak_bytes_allocated: 0,
        },
        old_has_custom_finalizer: false,
        young_strongs: Vec::new(),
        strongs: Vec::new(),
        young_weaks: Vec::new(),
        weaks: Vec::new(),
        weak_maps: Vec::new(),
        tracer_buf: Vec::new(),
        arena: SlabArena::new(),
    }),
} });

/// Process-wide count of threads executing a minor-GC `trace_non_roots` pass.
/// When zero (e.g. during major GC), `is_minor_tracing()` returns `false` without
/// touching thread-local storage.
static MINOR_TRACING_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Process-wide monotonically increasing epoch that advances whenever at least
/// one GC allocation is swept and freed (or when an in-place shape mutation
/// invalidates cached slots). Using a plain atomic load avoids thread-local
/// lookups on hot megamorphic inline-cache probes.
static COLLECTION_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Returns `true` while the collector is executing the `trace_non_roots` phase
/// of a minor (nursery-only) collection.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn is_minor_tracing() -> bool {
    MINOR_TRACING_THREADS.load(Ordering::Relaxed) != 0 && is_minor_tracing_slow()
}

#[inline]
fn is_minor_tracing_slow() -> bool {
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
        MINOR_TRACING_THREADS.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for MinorTraceGuard {
    fn drop(&mut self) {
        MINOR_TRACING_THREADS.fetch_sub(1, Ordering::Relaxed);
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
        // Start major threshold at 16 MiB and young nursery at 2 MiB (V8-style young gen),
        // targeting 2.5x live-set headroom (40% used-space ratio) to avoid major-GC thrashing
        // during large script initialization while tab close still calls `force_collect()`.
        threshold: MIN_MAJOR_THRESHOLD,
        nursery_threshold: MIN_NURSERY_THRESHOLD,
        used_space_percentage: 40,
    };

    #[inline]
    fn max_free_chunks(self) -> usize {
        (self.nursery_threshold / SLAB_CHUNK_SIZE).clamp(MIN_FREE_CHUNKS, MAX_FREE_CHUNKS)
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
    young_bytes_since_minor: usize,
    live_bytes_after_last_major: usize,
    peak_bytes_allocated: usize,
}

#[derive(Debug)]
struct BoaGc {
    config: GcConfig,
    runtime: GcRuntimeData,
    /// Set when any object currently in `strongs` has a custom `Finalize` capable of resurrection.
    old_has_custom_finalizer: bool,
    young_strongs: Vec<GcErasedPointer>,
    strongs: Vec<GcErasedPointer>,
    young_weaks: Vec<EphemeronPointer>,
    weaks: Vec<EphemeronPointer>,
    weak_maps: Vec<ErasedWeakMapBoxPointer>,
    tracer_buf: Vec<GcErasedPointer>,
    arena: SlabArena,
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

/// Fast inline check for drop paths (`ObjectStorage`, `Shape`) that run heavily
/// during GC sweep, avoiding the `#[cold] #[inline(never)]` `finalizer_safe_slow` call.
#[must_use]
#[inline(always)]
#[allow(clippy::inline_always)]
pub fn is_sweeping_thread() -> bool {
    SWEEPING_THREADS.load(Ordering::Relaxed) != 0 && GC_DROPPING.with(Cell::get)
}

/// Increments the GC root reference count of a raw `GcBox` pointer without knowing `T`.
///
/// # Safety
/// `ptr` must point to the start of a valid, live `GcBox<T>` (whose first field is `GcHeader`).
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn raw_gc_box_inc_ref_count(ptr: NonNull<u8>) {
    // SAFETY: `GcBox<T>` is `#[repr(C)]` with `GcHeader` at offset 0.
    unsafe { (*ptr.cast::<internals::GcHeader>().as_ptr()).inc_ref_count() };
}

/// Decrements the GC root reference count of a raw `GcBox` pointer without knowing `T`.
///
/// # Safety
/// `ptr` must point to the start of a valid, live `GcBox<T>` with a non-zero root ref count.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn raw_gc_box_dec_ref_count(ptr: NonNull<u8>) {
    // SAFETY: `GcBox<T>` is `#[repr(C)]` with `GcHeader` at offset 0.
    unsafe { (*ptr.cast::<internals::GcHeader>().as_ptr()).dec_ref_count() };
}

/// Increments the non-root count of a raw `GcBox` pointer during major GC tracing.
///
/// # Safety
/// `ptr` must point to the start of a valid, live `GcBox<T>`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn raw_gc_box_inc_non_root_count(ptr: NonNull<u8>) {
    // SAFETY: `GcBox<T>` is `#[repr(C)]` with `GcHeader` at offset 0.
    unsafe { (*ptr.cast::<internals::GcHeader>().as_ptr()).inc_non_root_count() };
}

/// Increments the non-root count of a raw `GcBox` pointer if it is in the young generation.
///
/// # Safety
/// `ptr` must point to the start of a valid, live `GcBox<T>`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn raw_gc_box_inc_non_root_count_minor(ptr: NonNull<u8>) {
    // SAFETY: `GcBox<T>` is `#[repr(C)]` with `GcHeader` at offset 0.
    unsafe { (*ptr.cast::<internals::GcHeader>().as_ptr()).inc_non_root_count_minor() };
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
    /// Allocate a new garbage collected value to the Garbage Collector's slab arena.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn alloc_gc<T: Trace>(value: T) -> NonNull<GcBox<T>> {
        let size = size_of::<GcBox<T>>();
        let align = align_of::<GcBox<T>>();
        if let Some((class_idx, slot_size)) = size_class_of(size, align) {
            let slot = BOA_GC.with(|st| st.fast.try_reserve_slot(class_idx, slot_size, size));
            if let Some(slot) = slot {
                let boxed = GcBox::new_arena(value);
                if boxed.has_custom_finalizer() {
                    BOA_GC.with(|st| st.young_has_custom_finalizer.set(true));
                }
                let ptr = slot.cast::<GcBox<T>>();
                // SAFETY: `try_reserve_slot` guarantees `slot` is 16-byte aligned, has `slot_size >= size`
                // writable bytes inside a 32 KiB slab chunk, and recorded the erased pointer.
                unsafe {
                    ptr::write(ptr, boxed);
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
        let has_custom_fin = boxed.has_custom_finalizer();
        let element_size = size_of_val::<GcBox<T>>(&boxed);
        BOA_GC.with(|st| {
            let mut gc = st.gc.borrow_mut();
            let class_opt = size_class_of(element_size, align_of::<GcBox<T>>());
            let fast_refill = matches!(class_opt, Some((ci, _)) if ci < FAST_SLAB_CLASSES)
                && !st.fast.buf_ptr.get().is_null()
                && st.fast.buf_len.get() < st.fast.buf_cap.get()
                && element_size <= st.fast.remaining_bytes.get()
                && !st.external_gc_pending.get();

            if fast_refill {
                let (ci, _) = class_opt.expect("checked above");
                st.fast.flush_class(ci);
                if has_custom_fin {
                    st.young_has_custom_finalizer.set(true);
                }
                let Ok((ptr, chunk, class_idx, slot_size)) = gc.arena.alloc_box(boxed) else {
                    unreachable!("fast_refill only runs for slab-eligible sizes");
                };
                let erased: NonNull<GcBox<NonTraceable>> = ptr.cast();
                gc.young_strongs.push(erased);
                gc.runtime.young_bytes += element_size;
                gc.runtime.young_bytes_since_minor += element_size;
                gc.runtime.bytes_allocated += element_size;
                st.fast
                    .remaining_bytes
                    .set(st.fast.remaining_bytes.get() - element_size);
                let header = unsafe { chunk.as_ref() };
                if !header.free_head.get().is_null()
                    || header.offset.get() + slot_size <= SLAB_CHUNK_SIZE
                {
                    st.fast.arm_slot_only(chunk, class_idx);
                }
                return ptr;
            }

            st.fast.flush_into(&mut gc);

            Self::manage_state(st, &mut gc);
            if has_custom_fin {
                st.young_has_custom_finalizer.set(true);
            }
            let mut arm_info = None;
            let ptr = match gc.arena.alloc_box(boxed) {
                Ok((arena_ptr, chunk, class_idx, slot_size)) => {
                    arm_info = Some((chunk, class_idx, slot_size));
                    arena_ptr
                }
                Err(boxed) => {
                    // Fallback for oversized or overaligned GcBox allocations.
                    // SAFETY: `Box::into_raw` never returns null.
                    unsafe { NonNull::new_unchecked(Box::into_raw(Box::new(boxed))) }
                }
            };
            let erased: NonNull<GcBox<NonTraceable>> = ptr.cast();

            gc.young_strongs.push(erased);
            gc.runtime.young_bytes += element_size;
            gc.runtime.young_bytes_since_minor += element_size;
            gc.runtime.bytes_allocated += element_size;
            st.record_peak(&mut gc);

            if let Some((chunk, class_idx, slot_size)) = arm_info {
                // Only arm FastNursery if the chunk actually has remaining free slots or bump space.
                let header = unsafe { chunk.as_ref() };
                if !header.free_head.get().is_null()
                    || header.offset.get() + slot_size <= SLAB_CHUNK_SIZE
                {
                    st.fast.arm_from_chunk(
                        &gc,
                        st.young_external_bytes.get(),
                        chunk,
                        class_idx,
                        slot_size,
                    );
                }
            }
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
            if node_ref.has_custom_finalizer() {
                gc.old_has_custom_finalizer = true;
            }
            let sz = node_ref.size();
            gc.runtime.young_bytes = gc.runtime.young_bytes.saturating_sub(sz);
            gc.runtime.young_bytes_since_minor =
                gc.runtime.young_bytes_since_minor.saturating_sub(sz);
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

            Self::manage_state(st, &mut gc);
            // Safety: value cannot be a null pointer, since `Box` cannot return null pointers.
            let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(Box::new(value))) };
            let erased: NonNull<dyn ErasedEphemeronBox> = ptr;

            gc.young_weaks.push(erased);
            gc.runtime.young_bytes += element_size;
            gc.runtime.young_bytes_since_minor += element_size;
            gc.runtime.bytes_allocated += element_size;
            st.record_peak(&mut gc);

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

    fn manage_state(st: &GcThreadState, gc: &mut BoaGc) {
        st.record_peak(gc);
        let young_ext = st.young_external_bytes.get();
        let young_pressure = gc.runtime.young_bytes_since_minor.saturating_add(young_ext);
        let ext_live = st.external_bytes.get();
        let total_live = gc.runtime.bytes_allocated.saturating_add(ext_live);
        let old_live = gc
            .runtime
            .bytes_allocated
            .saturating_sub(gc.runtime.young_bytes)
            .saturating_add(ext_live);
        let noted_ext = st.noted_external_since_major.get();

        // Avoid minor-GC thrashing when old-gen live bytes sit just below the major
        // threshold: wait until either old-gen/external bytes exceed the major threshold
        // on their own, the nursery fills to `nursery_threshold`, or total live bytes
        // exceed the major threshold with at least `MIN_NURSERY_THRESHOLD` in the nursery.
        if young_pressure > gc.config.nursery_threshold
            || old_live > gc.config.threshold
            || noted_ext > gc.config.threshold
            || (total_live > gc.config.threshold && young_pressure >= gc.config.nursery_threshold)
        {
            Collector::collect_minor(st, gc);

            let ext_after_minor = st.external_bytes.get();
            let total_after_minor = gc.runtime.bytes_allocated.saturating_add(ext_after_minor);
            let noted_after_minor = st.noted_external_since_major.get();

            if total_after_minor > gc.config.threshold || noted_after_minor > gc.config.threshold {
                Collector::collect_major(st, gc);
            }
            st.sync_external_trigger(gc);
        }
    }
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

/// Fused finalizer + drop for an unreachable `GcBox` when no custom finalizer exists
/// in the generation, avoiding a separate pre-sweep scan and halving VTable calls.
#[inline]
unsafe fn finalize_and_drop_gc_box_batched(
    node: GcErasedPointer,
    batcher: &mut ChunkLiveBatcher,
    deferred_box_drops: &mut Vec<GcErasedPointer>,
) -> usize {
    // SAFETY: Caller guarantees `node` is a valid unreachable `GcBox` with no custom finalizer.
    let node_ref = unsafe { node.as_ref() };
    let size = node_ref.size();
    if node_ref.is_arena() {
        if node_ref.needs_finalize() || node_ref.needs_drop() {
            let fn_ptr = node_ref.finalize_and_drop_in_place_fn();
            // SAFETY: `fn_ptr` matches the concrete type of `node`.
            unsafe {
                fn_ptr(node);
            }
        }
        // SAFETY: `node` lives in a 32 KiB-aligned slab chunk; `record_dead` writes
        // at `FREE_NEXT_OFFSET` (8), leaving `GcHeader` (0..8) intact for any later
        // dead peer's `dec_ref_count()`.
        unsafe {
            batcher.record_dead(node);
        }
    } else {
        if node_ref.needs_finalize() {
            let run_fin = node_ref.run_finalizer_fn();
            // SAFETY: `run_fin` matches the concrete type of `node`.
            unsafe {
                run_fin(node);
            }
        }
        // Defer deallocation of heap-allocated `Box` nodes until after all dead objects
        // in this generation have finalized, preventing UAF on cross-references.
        deferred_box_drops.push(node);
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
    fn collect_minor(st: &GcThreadState, gc: &mut BoaGc) {
        st.young_external_bytes.set(0);
        if gc.young_strongs.is_empty() && gc.young_weaks.is_empty() {
            gc.runtime.young_bytes = 0;
            gc.runtime.young_bytes_since_minor = 0;
            st.young_has_custom_finalizer.set(false);
            return;
        }

        gc.runtime.minor_collections += 1;
        let young_bytes_before = gc.runtime.young_bytes;
        let any_custom_fin = st.young_has_custom_finalizer.replace(false);

        {
            let _minor_guard = MinorTraceGuard::new();
            Self::trace_non_roots_minor_slice(&gc.young_strongs, &gc.young_weaks);
        }

        let mut tracer = Tracer::new_with_buf(mem::take(&mut gc.tracer_buf), true);

        let pending_weaks = Self::mark_heap(
            &mut tracer,
            &gc.young_strongs,
            &gc.young_weaks,
            &gc.weak_maps,
        );
        assert!(tracer.is_empty(), "The queue should be empty");

        let weak_has_custom_fin = pending_weaks
            .iter()
            .any(|eph| unsafe { eph.as_ref() }.has_custom_finalizer());
        let fused_sweep = !any_custom_fin && !weak_has_custom_fin;
        if fused_sweep {
            // Finalize any unreachable young ephemerons (none of which have custom
            // finalizers capable of resurrection) before the fused single-pass sweep.
            for &eph in &pending_weaks {
                // SAFETY: `eph` is valid until dropped in the weak sweep loop below.
                unsafe { eph.as_ref() }.finalize_and_clear();
            }
        } else {
            // SAFETY: All pointers in `young_strongs` and `pending_weaks` are valid until sweep.
            let has_custom_finalizer =
                unsafe { Self::finalize_unmarked(&gc.young_strongs, &pending_weaks) };
            if has_custom_finalizer {
                drop(Self::mark_heap(
                    &mut tracer,
                    &gc.young_strongs,
                    &gc.weaks,
                    &gc.weak_maps,
                ));
            }
        }
        gc.tracer_buf = tracer.into_buf();

        // Keep age-0/age-1 survivors in the young generation (up to 3/4 of the nursery
        // budget) so medium-lived recursion temporaries die in the nursery instead of
        // polluting the old generation and forcing major collections. When any young
        // strongs are retained, surviving young ephemerons are also kept in `young_weaks`
        // to preserve the invariant that no old-generation ephemeron holds a young key.
        let max_survivor_bytes = (gc.config.nursery_threshold * 3) / 4;
        let mut surviving_young_bytes = 0usize;
        let mut swept_bytes = 0usize;
        let (swept_any, weak_swept) = {
            let _guard = DropGuard::new();
            let mut swept_any = false;
            let mut weak_swept = false;
            let mut batcher = ChunkLiveBatcher::new();
            let mut deferred_box_drops: Vec<GcErasedPointer> = Vec::new();

            let mut write = 0usize;
            let len = gc.young_strongs.len();
            for read in 0..len {
                #[cfg(target_arch = "x86_64")]
                if read + 8 < len {
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(
                            gc.young_strongs.get_unchecked(read + 8).as_ptr().cast(),
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
                let node = gc.young_strongs[read];
                // SAFETY: Every pointer in `young_strongs` is valid until dropped here.
                let node_ref = unsafe { node.as_ref() };
                if node_ref.is_marked() {
                    node_ref.header.unmark();
                    node_ref.reset_non_root_count();
                    if node_ref.survivor_age() < 2
                        && !node_ref.has_custom_finalizer()
                        && surviving_young_bytes < max_survivor_bytes
                    {
                        node_ref.inc_survivor_age();
                        surviving_young_bytes += node_ref.size();
                        gc.young_strongs[write] = node;
                        write += 1;
                    } else {
                        if node_ref.has_custom_finalizer() {
                            gc.old_has_custom_finalizer = true;
                        }
                        node_ref.promote();
                        gc.strongs.push(node);
                    }
                } else {
                    // SAFETY: Unmarked/unreachable node is finalized (when fused) and dropped once here.
                    let size = if fused_sweep {
                        unsafe {
                            finalize_and_drop_gc_box_batched(
                                node,
                                &mut batcher,
                                &mut deferred_box_drops,
                            )
                        }
                    } else {
                        unsafe { drop_gc_box_batched(node, &mut batcher) }
                    };
                    gc.runtime.bytes_allocated -= size;
                    swept_bytes += size;
                    swept_any = true;
                }
            }
            gc.young_strongs.truncate(write);
            for node in deferred_box_drops {
                // SAFETY: All dead objects in this generation have finalized; drop `Box` now.
                let drop_fn = unsafe { node.as_ref() }.drop_fn();
                unsafe {
                    drop_fn(node);
                }
            }
            // SAFETY: Flush pending batched live-count decrements before recycling chunks.
            unsafe { batcher.flush() };

            let mut weak_write = 0usize;
            for read in 0..gc.young_weaks.len() {
                let eph = gc.young_weaks[read];
                // SAFETY: Every pointer in `young_weaks` is valid until dropped here.
                let eph_ref = unsafe { eph.as_ref() };
                let header = eph_ref.header();
                if header.is_marked() {
                    header.unmark();
                    header.reset_non_root_count();
                    if surviving_young_bytes > 0 && eph_ref.is_key_young() {
                        gc.young_weaks[weak_write] = eph;
                        weak_write += 1;
                    } else {
                        header.promote();
                        gc.weaks.push(eph);
                    }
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
            gc.young_weaks.truncate(weak_write);

            (swept_any, weak_swept)
        };

        gc.runtime.young_bytes = surviving_young_bytes;
        gc.runtime.young_bytes_since_minor = 0;

        // Adaptive nursery sizing (8 MiB to 32 MiB) based on promotion rate.
        // Grow eagerly (>1% survival) so allocation-heavy recursive workloads quickly reach a
        // wide nursery where medium-lived temporaries die before promotion; do not shrink mid-burst
        // on low-survival churn (shrinking happens on major GC when live bytes drop, and
        // `force_collect()` resets back to `MIN_NURSERY_THRESHOLD`).
        if young_bytes_before > 0 {
            let promoted_bytes = young_bytes_before.saturating_sub(swept_bytes);
            if promoted_bytes.saturating_mul(100) > young_bytes_before {
                gc.config.nursery_threshold = gc
                    .config
                    .nursery_threshold
                    .saturating_mul(2)
                    .min(MAX_NURSERY_THRESHOLD);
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

        gc.arena.recycle(gc.config.max_free_chunks());
    }

    /// Run a full collection on both young and old generations.
    fn collect_major(st: &GcThreadState, gc: &mut BoaGc) {
        gc.runtime.collections += 1;
        st.young_external_bytes.set(0);
        st.noted_external_since_major.set(0);
        let young_custom_fin = st.young_has_custom_finalizer.replace(false);
        if young_custom_fin {
            gc.old_has_custom_finalizer = true;
        }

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
        gc.runtime.young_bytes_since_minor = 0;

        Self::trace_non_roots_slice(&gc.strongs, &gc.weaks);

        let mut tracer = Tracer::new_with_buf(mem::take(&mut gc.tracer_buf), false);

        let pending_weaks = Self::mark_heap(&mut tracer, &gc.strongs, &gc.weaks, &gc.weak_maps);
        assert!(tracer.is_empty(), "The queue should be empty");

        let fused_sweep = !gc.old_has_custom_finalizer && pending_weaks.is_empty();
        if !fused_sweep {
            // SAFETY: All pointers in `strongs` and `pending_weaks` are valid until `Self::sweep`.
            let has_custom_finalizer =
                unsafe { Self::finalize_unmarked(&gc.strongs, &pending_weaks) };
            if has_custom_finalizer {
                drop(Self::mark_heap(
                    &mut tracer,
                    &gc.strongs,
                    &gc.weaks,
                    &gc.weak_maps,
                ));
            }
        }
        gc.tracer_buf = tracer.into_buf();

        // SAFETY: All pointers in `gc.strongs` and `gc.weaks` are valid per GC invariants.
        let (swept_any, any_live_custom_fin) = unsafe {
            Self::sweep(
                &mut gc.strongs,
                &mut gc.weaks,
                &mut gc.runtime.bytes_allocated,
                fused_sweep,
            )
        };
        gc.old_has_custom_finalizer = any_live_custom_fin;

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

        gc.arena.recycle(gc.config.max_free_chunks());

        gc.strongs.shrink_to(gc.strongs.len() >> 2);
        gc.weaks.shrink_to(gc.weaks.len() >> 2);
        gc.weak_maps.shrink_to(gc.weak_maps.len() >> 2);

        // Record live bytes after this major collection and scale the next
        // major-collection threshold proportionally (both growing AND shrinking
        // with the live set so temporary spikes never permanently inflate RSS).
        let live_after_major = gc
            .runtime
            .bytes_allocated
            .saturating_add(st.external_bytes.get());
        gc.runtime.live_bytes_after_last_major = live_after_major;
        let target_threshold =
            live_after_major.saturating_mul(100) / gc.config.used_space_percentage;
        let capped_threshold = live_after_major.saturating_add(MAX_MAJOR_HEADROOM);
        gc.config.threshold = target_threshold
            .min(capped_threshold)
            .max(MIN_MAJOR_THRESHOLD);
        if live_after_major < MIN_NURSERY_THRESHOLD {
            gc.config.nursery_threshold =
                (gc.config.nursery_threshold / 2).max(MIN_NURSERY_THRESHOLD);
        }
        st.sync_external_trigger(gc);
    }

    fn trace_non_roots_minor_slice(strongs: &[GcErasedPointer], weaks: &[EphemeronPointer]) {
        let len = strongs.len();
        for i in 0..len {
            #[cfg(target_arch = "x86_64")]
            if i + 8 < len {
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        strongs.get_unchecked(i + 8).as_ptr().cast(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
            let node = unsafe { *strongs.get_unchecked(i) };
            // SAFETY: node must be valid as this phase cannot drop any node.
            let trace_fn = unsafe { node.as_ref() }.trace_non_roots_minor_fn();
            // SAFETY: The function pointer matches this node's concrete type via its VTable.
            unsafe {
                trace_fn(node);
            }
        }

        for eph in weaks {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            eph_ref.trace_non_roots();
        }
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

    /// Walk the heap and mark any nodes deemed reachable, returning unreachable
    /// ephemerons (if any). Strong nodes are never buffered into a separate dead list;
    /// [`Self::finalize_unmarked`] scans `strongs` directly after marking finishes.
    fn mark_heap(
        tracer: &mut Tracer,
        strongs: &[GcErasedPointer],
        weaks: &[EphemeronPointer],
        weak_maps: &[ErasedWeakMapBoxPointer],
    ) -> Vec<EphemeronPointer> {
        // === Preliminary mark phase ===
        let slen = strongs.len();
        for i in 0..slen {
            #[cfg(target_arch = "x86_64")]
            if i + 8 < slen {
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        strongs.get_unchecked(i + 8).as_ptr().cast(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
            let node = unsafe { *strongs.get_unchecked(i) };
            // SAFETY: node must be valid as this phase cannot drop any node.
            let node_ref = unsafe { node.as_ref() };
            if node_ref.is_rooted() {
                tracer.enqueue(node);

                // SAFETY: all nodes must be valid as this phase cannot drop any node.
                unsafe {
                    tracer.trace_until_empty();
                }
            }
        }

        // Early return if there are no ephemerons in this generation.
        if weaks.is_empty() {
            return Vec::new();
        }

        // === Weak mark phase ===
        let mut pending_ephemerons = Vec::new();

        // 1. Mark rooted ephemerons and trace those whose keys are live.
        for &eph in weaks {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            let header = eph_ref.header();
            if header.is_rooted() {
                header.mark();
            }
            // SAFETY: the garbage collector ensures `eph_ref` always points to valid data.
            if unsafe { !eph_ref.trace(tracer) } {
                pending_ephemerons.push(eph);
            }

            // SAFETY: all nodes must be valid as this phase cannot drop any node.
            unsafe {
                tracer.trace_until_empty();
            }
        }

        // 2. Trace all weak pointers in live weak maps so they do not get swept.
        for &w in weak_maps {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let node_ref = unsafe { w.as_ref() };

            // SAFETY: The garbage collector ensures that all nodes are valid.
            unsafe { node_ref.trace(tracer) };

            // SAFETY: all nodes must be valid as this phase cannot drop any node.
            unsafe {
                tracer.trace_until_empty();
            }
        }

        // 3. Iterate pending ephemerons until fixpoint.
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

        pending_ephemerons
    }

    /// Runs finalizers directly over unmarked strong nodes and unreachable ephemerons,
    /// returning `true` if any finalized node had a custom finalizer capable of resurrection.
    ///
    /// # Safety
    /// Every pointer in `strongs` and `pending_weaks` must be valid until sweep.
    unsafe fn finalize_unmarked(
        strongs: &[GcErasedPointer],
        pending_weaks: &[EphemeronPointer],
    ) -> bool {
        let mut has_custom_finalizer = false;
        for &node in strongs {
            // SAFETY: Caller guarantees every pointer in `strongs` is valid.
            let node_ref = unsafe { node.as_ref() };
            if !node_ref.is_marked() && node_ref.needs_finalize() {
                if node_ref.has_custom_finalizer() {
                    has_custom_finalizer = true;
                }
                let run_finalizer_fn = node_ref.run_finalizer_fn();
                // SAFETY: Function pointer matches `node`'s concrete type via its VTable.
                unsafe {
                    run_finalizer_fn(node);
                }
            }
        }
        for &eph in pending_weaks {
            // SAFETY: Caller guarantees every pointer in `pending_weaks` is valid.
            let eph_ref = unsafe { eph.as_ref() };
            if eph_ref.has_custom_finalizer() {
                has_custom_finalizer = true;
            }
            eph_ref.finalize_and_clear();
        }
        has_custom_finalizer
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
        fused_sweep: bool,
    ) -> (bool, bool) {
        let _guard = DropGuard::new();
        let mut swept_any = false;
        let mut any_live_custom_fin = false;
        let mut batcher = ChunkLiveBatcher::new();
        let mut deferred_box_drops: Vec<GcErasedPointer> = Vec::new();

        strong.retain(|node| {
            // SAFETY: The caller must ensure the validity of every node of `heap_start`.
            let node_ref = unsafe { node.as_ref() };
            if node_ref.is_marked() {
                node_ref.header.unmark();
                node_ref.reset_non_root_count();
                if node_ref.has_custom_finalizer() {
                    any_live_custom_fin = true;
                }

                true
            } else {
                // SAFETY: The algorithm ensures only unmarked/unreachable pointers are dropped.
                let size = if fused_sweep {
                    unsafe {
                        finalize_and_drop_gc_box_batched(
                            *node,
                            &mut batcher,
                            &mut deferred_box_drops,
                        )
                    }
                } else {
                    unsafe { drop_gc_box_batched(*node, &mut batcher) }
                };
                *total_allocated -= size;
                swept_any = true;

                false
            }
        });
        for node in deferred_box_drops {
            // SAFETY: All dead objects in this generation have finalized; drop `Box` now.
            let drop_fn = unsafe { node.as_ref() }.drop_fn();
            unsafe {
                drop_fn(node);
            }
        }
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

        (swept_any, any_live_custom_fin)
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

/// Snapshot of thread-local garbage collector statistics.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct GcStats {
    /// Total number of full (major) collections completed on this thread.
    pub major_collections: usize,
    /// Total number of nursery (minor) collections completed on this thread.
    pub minor_collections: usize,
    /// Currently tracked `GcBox` / `EphemeronBox` bytes live in the heap.
    pub bytes_allocated: usize,
    /// Currently tracked external backing-store bytes owned by GC-managed objects.
    pub external_bytes: usize,
    /// Currently allocated bytes in the young nursery generation.
    pub young_bytes: usize,
    /// Total tracked bytes (`bytes_allocated + external_bytes`) live right after the last major GC.
    pub live_bytes_after_last_major: usize,
    /// Peak tracked bytes (`bytes_allocated + external_bytes`) observed since thread start
    /// or the last [`reset_peak_stats`] call.
    pub peak_bytes_allocated: usize,
    /// Current major-collection trigger threshold in bytes.
    pub major_threshold: usize,
    /// Current minor-collection (nursery) trigger threshold in bytes.
    pub nursery_threshold: usize,
    /// Number of active slab chunks across size classes.
    pub arena_active_chunks: usize,
    /// Number of full/partial tenured slab chunks across size classes.
    pub arena_tenured_chunks: usize,
    /// Number of empty slab chunks cached in the free list.
    pub arena_free_chunks: usize,
    /// Number of tracked old-generation strong GC allocations.
    pub old_objects: usize,
    /// Number of tracked young-generation strong GC allocations.
    pub young_objects: usize,
}

/// Returns a snapshot of the current thread's garbage collector statistics.
#[must_use]
pub fn stats() -> GcStats {
    BOA_GC.with(|current| {
        let mut gc = current.gc.borrow_mut();
        current.fast.flush_into(&mut gc);
        current.record_peak(&mut gc);
        let (arena_active_chunks, arena_tenured_chunks, arena_free_chunks) =
            gc.arena.chunk_counts();
        GcStats {
            major_collections: gc.runtime.collections,
            minor_collections: gc.runtime.minor_collections,
            bytes_allocated: gc.runtime.bytes_allocated,
            external_bytes: current.external_bytes.get(),
            young_bytes: gc.runtime.young_bytes,
            live_bytes_after_last_major: gc.runtime.live_bytes_after_last_major,
            peak_bytes_allocated: gc.runtime.peak_bytes_allocated,
            major_threshold: gc.config.threshold,
            nursery_threshold: gc.config.nursery_threshold,
            arena_active_chunks,
            arena_tenured_chunks,
            arena_free_chunks,
            old_objects: gc.strongs.len(),
            young_objects: gc.young_strongs.len(),
        }
    })
}

/// Resets `peak_bytes_allocated` to the current total tracked bytes (`bytes_allocated + external_bytes`).
pub fn reset_peak_stats() {
    BOA_GC.with(|current| {
        let mut gc = current.gc.borrow_mut();
        current.fast.flush_into(&mut gc);
        gc.runtime.peak_bytes_allocated = gc
            .runtime
            .bytes_allocated
            .saturating_add(current.external_bytes.get());
    });
}

#[cold]
#[inline(never)]
fn handle_external_pressure(st: &GcThreadState) {
    st.external_gc_pending.set(true);
    if !finalizer_safe() {
        return;
    }
    if let Ok(mut gc) = st.gc.try_borrow_mut() {
        st.fast.flush_into(&mut gc);
        Allocator::manage_state(st, &mut gc);
        st.external_gc_pending.set(false);
    }
}

/// Reports `bytes` of external heap memory allocated on behalf of a GC-managed object.
///
/// Must be paired with a matching [`report_external_free`] call when the backing store
/// shrinks or is dropped (prefer [`ExternalBytes`] for automatic RAII accounting).
#[inline]
pub fn report_external_alloc(bytes: usize) {
    if bytes == 0 {
        return;
    }
    let _ = BOA_GC.try_with(|st| {
        let ext = st.external_bytes.get().saturating_add(bytes);
        st.external_bytes.set(ext);
        let young_ext = st.young_external_bytes.get().saturating_add(bytes);
        st.young_external_bytes.set(young_ext);
        if young_ext > st.nursery_trigger_bytes.get() || ext > st.major_trigger_bytes.get() {
            handle_external_pressure(st);
        }
    });
}

/// Reports `bytes` of external heap memory freed by a GC-managed object.
///
/// Safe to call during GC sweep/finalization and thread teardown: never borrows `RefCell<BoaGc>`.
#[inline]
pub fn report_external_free(bytes: usize) {
    if bytes == 0 {
        return;
    }
    let _ = BOA_GC.try_with(|st| {
        st.external_bytes
            .set(st.external_bytes.get().saturating_sub(bytes));
    });
}

/// Notes `bytes` of transient/untracked external heap allocation pressure (such as dense
/// `Array` backing-store growth) so GC triggers promptly without requiring a matching free.
#[inline]
pub fn note_external_allocation(bytes: usize) {
    if bytes == 0 {
        return;
    }
    let _ = BOA_GC.try_with(|st| {
        let young_ext = st.young_external_bytes.get().saturating_add(bytes);
        st.young_external_bytes.set(young_ext);
        let noted = st.noted_external_since_major.get().saturating_add(bytes);
        st.noted_external_since_major.set(noted);
        if young_ext > st.nursery_trigger_bytes.get() || noted > st.major_trigger_bytes.get() {
            handle_external_pressure(st);
        }
    });
}

/// VM safepoint check: runs pending garbage collection if external or heap pressure
/// crossed a threshold while collection was deferred.
#[inline]
pub fn maybe_collect() {
    let _ = BOA_GC.try_with(|st| {
        if st.external_gc_pending.get() {
            handle_external_pressure(st);
        }
    });
}

/// Reclaims garbage when a script `Context` is torn down and live/external bytes exceed
/// half the minimum major threshold, preventing dead realms from accumulating across runs.
pub fn collect_on_context_drop() {
    let _ = BOA_GC.try_with(|st| {
        if !finalizer_safe() {
            return;
        }
        if let Ok(mut gc) = st.gc.try_borrow_mut() {
            st.fast.flush_into(&mut gc);
            let total = gc
                .runtime
                .bytes_allocated
                .saturating_add(st.external_bytes.get());
            if total > MIN_MAJOR_THRESHOLD / 2 {
                Collector::collect_major(st, &mut gc);
            }
        }
    });
}

/// RAII accounting token for external heap memory owned by a GC-managed object.
///
/// Automatically reports allocations on creation/growth/clone and frees on shrink/drop,
/// keeping `boa_gc`'s external-memory pressure counter exact with zero drift.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ExternalBytes(usize);

impl ExternalBytes {
    /// Creates a new tracker and reports `bytes` as allocated.
    #[inline]
    #[must_use]
    pub fn new(bytes: usize) -> Self {
        report_external_alloc(bytes);
        Self(bytes)
    }

    /// Returns the currently tracked byte count.
    #[inline]
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.0
    }

    /// Updates the tracked byte count to `new_bytes`, reporting the delta.
    #[inline]
    pub fn set(&mut self, new_bytes: usize) {
        let old = self.0;
        if new_bytes > old {
            self.0 = new_bytes;
            report_external_alloc(new_bytes - old);
        } else if new_bytes < old {
            self.0 = new_bytes;
            report_external_free(old - new_bytes);
        }
    }
}

impl Clone for ExternalBytes {
    #[inline]
    fn clone(&self) -> Self {
        Self::new(self.0)
    }
}

impl Drop for ExternalBytes {
    #[inline]
    fn drop(&mut self) {
        report_external_free(self.0);
        self.0 = 0;
    }
}

impl Finalize for ExternalBytes {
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

    fn finalize(&self) {}
}

// SAFETY: `ExternalBytes` holds only a `usize` counter and no GC pointers.
unsafe impl Trace for ExternalBytes {
    empty_trace!();
}

/// Forcefully runs a garbage collection of all inaccessible nodes.
pub fn force_collect() {
    BOA_GC.with(|current| {
        let mut gc = current.gc.borrow_mut();
        current.fast.flush_into(&mut gc);

        if gc.runtime.bytes_allocated > 0 || current.external_bytes.get() > 0 {
            Collector::collect_major(current, &mut gc);
        }
        gc.config.nursery_threshold = MIN_NURSERY_THRESHOLD;
        gc.arena.recycle(MIN_FREE_CHUNKS);
        current.sync_external_trigger(&gc);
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
