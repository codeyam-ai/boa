//! `VTable` implementation for [`RopeString`] (lazy balanced binary rope concatenation).

use crate::iter::CodePointsIter;
use crate::r#type::{Latin1, Utf16};
use crate::vtable::{JsStringVTable, SequenceString};
use crate::{JsStr, JsStrVariant, JsString, JsStringKind, alloc_overflow};
use std::cell::{Cell, UnsafeCell};
use std::mem::ManuallyDrop;
use std::process::abort;
use std::ptr::{self, NonNull};

/// Minimum combined code-unit length before creating a lazy rope instead of a flat string.
const ROPE_INLINE_THRESHOLD: usize = 32;

/// Hard upper bound on rope depth; exceeding this flattens the node so lookups and
/// traversals stay shallow even under adversarial concatenation patterns.
const MAX_ROPE_DEPTH: u16 = 64;

/// Payload of a [`RopeString`]: either two lazy children or a materialized flat string.
enum RopeInner {
    Concat { left: JsString, right: JsString },
    Flat(JsString),
}

/// A lazy binary-tree concatenation node for [`JsString`].
///
/// Concatenating strings longer than [`ROPE_INLINE_THRESHOLD`] builds a balanced
/// `RopeString` in O(1) amortized time instead of copying the full buffer on every `+`.
/// The first call to [`JsString::as_str`] flattens the tree iteratively once, caches the
/// flat [`SequenceString`] inside `inner`, and releases the child subtrees.
#[repr(C)]
pub(crate) struct RopeString {
    /// Embedded `VTable` - must be the first field for vtable dispatch.
    vtable: JsStringVTable,
    /// Reference count for this rope node.
    refcount: Cell<usize>,
    /// Tree height (`1` for two flat leaves, `max(left, right) + 1` otherwise).
    depth: u16,
    /// `true` when every leaf in this rope is Latin1.
    is_latin1: bool,
    /// Cached raw data pointer once flattened, skipping the secondary `SequenceString` vtable hop.
    flat_ptr: Cell<*const u8>,
    /// Unflattened children or cached flat [`JsString`].
    inner: UnsafeCell<RopeInner>,
}

impl RopeString {
    /// Allocates a new `RopeString` node joining `left` and `right`.
    fn new_js_string(left: JsString, right: JsString) -> JsString {
        let Some(len) = left.len().checked_add(right.len()) else {
            alloc_overflow()
        };
        let depth = left.rope_depth().max(right.rope_depth()).saturating_add(1);
        let is_latin1 = left.is_latin1_hint() && right.is_latin1_hint();

        let boxed = Box::new(Self {
            vtable: JsStringVTable {
                clone: rope_clone,
                drop: rope_drop,
                as_str: rope_as_str,
                code_points: rope_code_points,
                refcount: rope_refcount,
                len,
                kind: JsStringKind::Rope,
            },
            refcount: Cell::new(1),
            depth,
            is_latin1,
            flat_ptr: Cell::new(ptr::null()),
            inner: UnsafeCell::new(RopeInner::Concat { left, right }),
        });

        let ptr = NonNull::from(Box::leak(boxed)).cast::<JsStringVTable>();
        // SAFETY: `RopeString` is `#[repr(C)]` with `vtable: JsStringVTable` as its first field.
        let s = unsafe { JsString::from_ptr(ptr) };
        if depth >= MAX_ROPE_DEPTH {
            let _ = s.as_str();
        }
        s
    }

    /// Returns the unflattened children if this rope has not been flattened yet.
    #[inline]
    fn unflattened_children(&self) -> Option<(&JsString, &JsString)> {
        // SAFETY: `RopeString` is `!Sync` and `inner` is only mutated during flattening
        // when no reference into `Concat` is held.
        unsafe {
            match &*self.inner.get() {
                RopeInner::Concat { left, right } => Some((left, right)),
                RopeInner::Flat(_) => None,
            }
        }
    }

    /// Returns the current tree depth (`0` if already flattened).
    #[inline]
    pub(crate) fn depth(&self) -> u16 {
        // SAFETY: `RopeString` is `!Sync` and we only inspect the discriminant.
        unsafe {
            match &*self.inner.get() {
                RopeInner::Concat { .. } => self.depth,
                RopeInner::Flat(_) => 0,
            }
        }
    }

    /// Returns whether every leaf in this rope is Latin1.
    #[inline]
    pub(crate) const fn is_latin1(&self) -> bool {
        self.is_latin1
    }

    /// Concatenates two [`JsString`]s, returning a flat string below the inline threshold
    /// or a bounded-depth balanced rope above it.
    #[inline]
    pub(crate) fn concat_strings(x: &JsString, y: &JsString) -> JsString {
        if x.is_empty() {
            return y.clone();
        }
        if y.is_empty() {
            return x.clone();
        }
        let Some(total_len) = x.len().checked_add(y.len()) else {
            alloc_overflow()
        };
        if total_len <= ROPE_INLINE_THRESHOLD {
            return JsString::concat(x.as_str(), y.as_str());
        }
        Self::concat_balanced(x, y)
    }

    /// Skew-binary carry rebalancing: keeps depth `O(log N)` in O(1) amortized work per
    /// append/prepend without ever mutating existing rope nodes.
    fn concat_balanced(a: &JsString, b: &JsString) -> JsString {
        // Left-spine carry for repeated `s += chunk`:
        // `left_depth > b_depth >= right_depth` strictly guarantees the right-spine rule cannot undo this rotation.
        if let Some((left, right)) = a.as_unflattened_rope_children() {
            let left_depth = left.rope_depth();
            let right_depth = right.rope_depth();
            let b_depth = b.rope_depth();
            if right_depth <= b_depth && b_depth < left_depth {
                let new_right = Self::concat_balanced(right, b);
                return Self::concat_balanced(left, &new_right);
            }
        }
        // Symmetric right-spine carry for repeated `s = chunk + s`:
        // `right_depth > a_depth >= left_depth` strictly guarantees the left-spine rule cannot undo this rotation.
        if let Some((left, right)) = b.as_unflattened_rope_children() {
            let left_depth = left.rope_depth();
            let right_depth = right.rope_depth();
            let a_depth = a.rope_depth();
            if left_depth <= a_depth && a_depth < right_depth {
                let new_left = Self::concat_balanced(a, left);
                return Self::concat_balanced(&new_left, right);
            }
        }
        Self::new_js_string(a.clone(), b.clone())
    }
}

/// Iteratively drops a [`RopeInner`] without recursing on the call stack.
fn drop_rope_inner(inner: RopeInner) {
    let RopeInner::Concat { left, right } = inner else {
        drop(inner);
        return;
    };
    let mut stack = Vec::with_capacity(16);
    stack.push(right);
    stack.push(left);
    while let Some(node) = stack.pop() {
        if node.kind() != JsStringKind::Rope {
            drop(node);
            continue;
        }
        let node = ManuallyDrop::new(node);
        let ptr = node.raw_vtable_ptr().cast::<RopeString>();
        // SAFETY: `node.kind() == JsStringKind::Rope` guarantees `ptr` points to a valid `RopeString`.
        let this = unsafe { ptr.as_ref() };
        let Some(new_rc) = this.refcount.get().checked_sub(1) else {
            abort();
        };
        this.refcount.set(new_rc);
        if new_rc == 0 {
            // SAFETY: refcount reached 0, so this is the sole remaining owner of the `Box<RopeString>`.
            let boxed = unsafe { Box::from_raw(ptr.as_ptr()) };
            match boxed.inner.into_inner() {
                RopeInner::Concat { left, right } => {
                    stack.push(right);
                    stack.push(left);
                }
                RopeInner::Flat(flat) => {
                    drop(flat);
                }
            }
        }
    }
}

/// Iteratively flattens an unflattened `RopeString` into a single `SequenceString`,
/// caches it in `this.inner`, drops the old children, and returns its `JsStr`.
#[cold]
fn rope_flatten(this: &RopeString) -> JsStr<'static> {
    let full_count = this.vtable.len;
    let latin1_encoding = this.is_latin1;

    let (ptr, data_offset) = if latin1_encoding {
        let p = SequenceString::<Latin1>::allocate(full_count);
        (p.cast::<u8>(), size_of::<SequenceString<Latin1>>())
    } else {
        let p = SequenceString::<Utf16>::allocate(full_count);
        (p.cast::<u8>(), size_of::<SequenceString<Utf16>>())
    };

    // SAFETY: `ptr` was just allocated by `SequenceString::allocate(full_count)` with
    // `full_count` elements starting at `data_offset`.
    let mut data = unsafe { ptr.as_ptr().add(data_offset) };

    let mut stack = Vec::with_capacity(usize::from(this.depth).saturating_add(4));
    // SAFETY: `rope_flatten` is only called when `this.inner` is `RopeInner::Concat`.
    unsafe {
        if let RopeInner::Concat {
            ref left,
            ref right,
        } = *this.inner.get()
        {
            stack.push(right.clone());
            stack.push(left.clone());
        }
    }

    while let Some(node) = stack.pop() {
        if let Some((l, r)) = node.as_unflattened_rope_children() {
            let r_clone = r.clone();
            let l_clone = l.clone();
            stack.push(r_clone);
            stack.push(l_clone);
            continue;
        }
        let s = node.as_str();
        // SAFETY:
        // - The sum of leaf lengths across the rope equals `full_count`, so `data` stays
        //   within the freshly allocated `SequenceString` buffer.
        // - `ptr` is freshly allocated and never overlaps with any leaf `s`.
        unsafe {
            #[allow(clippy::cast_ptr_alignment)]
            match (latin1_encoding, s.variant()) {
                (true, JsStrVariant::Latin1(bytes)) => {
                    let count = bytes.len();
                    ptr::copy_nonoverlapping(bytes.as_ptr(), data, count);
                    data = data.add(count);
                }
                (false, JsStrVariant::Latin1(bytes)) => {
                    let count = bytes.len();
                    let dst = data.cast::<u16>();
                    for (i, &byte) in bytes.iter().enumerate() {
                        *dst.add(i) = u16::from(byte);
                    }
                    data = dst.add(count).cast::<u8>();
                }
                (false, JsStrVariant::Utf16(units)) => {
                    let count = units.len();
                    let dst = data.cast::<u16>();
                    ptr::copy_nonoverlapping(units.as_ptr(), dst, count);
                    data = dst.add(count).cast::<u8>();
                }
                (true, JsStrVariant::Utf16(_)) => {
                    unreachable!("latin1 rope cannot contain UTF-16 leaves")
                }
            }
        }
    }

    // SAFETY: `ptr` points to an initialized `SequenceString` whose first field is `JsStringVTable`.
    let flat = unsafe { JsString::from_ptr(ptr.cast()) };
    // SAFETY: `flat` will live inside `this.inner` until `this` is dropped (refcount == 0).
    let flat_str = unsafe { flat.as_str().as_static() };
    // SAFETY: `ptr.add(data_offset)` is the contiguous Latin1/UTF-16 buffer owned by `flat`.
    let flat_data_ptr = unsafe { ptr.as_ptr().add(data_offset) }.cast_const();

    // SAFETY: `RopeString` is `!Sync`, no references into `this.inner` are alive here,
    // and once transitioned to `RopeInner::Flat`, `this.inner` is never mutated again.
    let old = unsafe { std::mem::replace(&mut *this.inner.get(), RopeInner::Flat(flat)) };
    this.flat_ptr.set(flat_data_ptr);
    drop_rope_inner(old);

    flat_str
}

#[inline]
fn rope_clone(vtable: NonNull<JsStringVTable>) -> JsString {
    // SAFETY: `vtable` belongs to a valid `RopeString`.
    let this: &RopeString = unsafe { vtable.cast().as_ref() };
    let Some(strong) = this.refcount.get().checked_add(1) else {
        abort();
    };
    this.refcount.set(strong);
    // SAFETY: `vtable` points to a valid `RopeString` whose first field is `JsStringVTable`.
    unsafe { JsString::from_ptr(vtable) }
}

#[inline]
fn rope_drop(vtable: NonNull<JsStringVTable>) {
    // SAFETY: `vtable` belongs to a valid `RopeString`.
    let this: &RopeString = unsafe { vtable.cast().as_ref() };
    let Some(new) = this.refcount.get().checked_sub(1) else {
        abort();
    };
    this.refcount.set(new);
    if new != 0 {
        return;
    }

    // SAFETY: refcount reached 0, so this is the sole remaining owner of the `Box<RopeString>`.
    let boxed = unsafe { Box::from_raw(vtable.cast::<RopeString>().as_ptr()) };
    drop_rope_inner(boxed.inner.into_inner());
}

#[inline]
fn rope_as_str(vtable: NonNull<JsStringVTable>) -> JsStr<'static> {
    // SAFETY: `vtable` belongs to a valid `RopeString`.
    let this: &RopeString = unsafe { vtable.cast().as_ref() };
    let flat_ptr = this.flat_ptr.get();
    if !flat_ptr.is_null() {
        return if this.is_latin1 {
            // SAFETY: `flat_ptr` is populated only after `RopeInner::Flat(flat)` is stored
            // and points to `this.vtable.len` contiguous Latin1 bytes for the lifetime of `this`.
            let slice = unsafe { std::slice::from_raw_parts(flat_ptr, this.vtable.len) };
            JsStr::latin1(slice)
        } else {
            // SAFETY: `flat_ptr` is populated only after `RopeInner::Flat(flat)` is stored
            // and points to `this.vtable.len` contiguous UTF-16 code units for the lifetime of `this`.
            #[allow(clippy::cast_ptr_alignment)]
            let slice =
                unsafe { std::slice::from_raw_parts(flat_ptr.cast::<u16>(), this.vtable.len) };
            JsStr::utf16(slice)
        };
    }
    rope_flatten(this)
}

#[inline]
fn rope_code_points(vtable: NonNull<JsStringVTable>) -> CodePointsIter<'static> {
    CodePointsIter::new(rope_as_str(vtable))
}

#[inline]
#[allow(clippy::unnecessary_wraps)]
fn rope_refcount(vtable: NonNull<JsStringVTable>) -> Option<usize> {
    // SAFETY: `vtable` belongs to a valid `RopeString`.
    let this: &RopeString = unsafe { vtable.cast().as_ref() };
    Some(this.refcount.get())
}

impl JsString {
    /// Returns the raw vtable pointer for internal string helpers.
    #[inline]
    pub(crate) const fn raw_vtable_ptr(&self) -> NonNull<JsStringVTable> {
        self.ptr
    }

    /// Returns the rope depth (`0` for flat strings or already-flattened ropes).
    #[inline]
    pub(crate) fn rope_depth(&self) -> u16 {
        if self.kind() == JsStringKind::Rope {
            // SAFETY: Just verified `kind() == JsStringKind::Rope`.
            unsafe { self.as_inner::<RopeString>().depth() }
        } else {
            0
        }
    }

    /// Returns `true` if this string is known to be Latin1 without flattening a rope.
    #[inline]
    pub(crate) fn is_latin1_hint(&self) -> bool {
        match self.kind() {
            JsStringKind::Latin1Sequence => true,
            JsStringKind::Utf16Sequence => false,
            JsStringKind::Rope => {
                // SAFETY: Just verified `kind() == JsStringKind::Rope`.
                unsafe { self.as_inner::<RopeString>().is_latin1() }
            }
            JsStringKind::Slice | JsStringKind::Static => self.as_str().is_latin1(),
        }
    }

    /// If this string is an unflattened rope, returns references to its left and right children.
    #[inline]
    pub(crate) fn as_unflattened_rope_children(&self) -> Option<(&JsString, &JsString)> {
        if self.kind() == JsStringKind::Rope {
            // SAFETY: Just verified `kind() == JsStringKind::Rope`.
            unsafe { self.as_inner::<RopeString>().unflattened_children() }
        } else {
            None
        }
    }
}
