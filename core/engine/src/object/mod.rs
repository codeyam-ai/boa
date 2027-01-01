//! Boa's representation of a JavaScript object and builtin object wrappers
//!
//! For the builtin object wrappers, please see [`object::builtins`][builtins] for implementors.

use datatypes::ObjectData;
pub use jsobject::{RecursionLimiter, Ref, RefMut};
pub use operations::IntegrityLevel;
pub use property_map::*;
use thin_vec::ThinVec;

use self::{internal_methods::ORDINARY_INTERNAL_METHODS, shape::Shape};
use crate::{
    Context, JsString, JsSymbol, JsValue,
    builtins::{OrdinaryObject, function::ConstructorKind},
    context::intrinsics::StandardConstructor,
    js_string,
    native_function::{NativeFunction, NativeFunctionObject},
    property::{Attribute, PropertyDescriptor, PropertyKey},
    realm::Realm,
    string::StaticJsStrings,
};

use boa_gc::{Finalize, Trace};
use std::{
    any::{Any, TypeId},
    fmt::Debug,
};

#[cfg(test)]
mod tests;

pub(crate) mod internal_methods;

pub mod builtins;
mod datatypes;
mod jsobject;
mod operations;
mod property_map;

pub mod shape;

pub(crate) use builtins::*;

pub use datatypes::JsData;
pub use jsobject::*;

/// Const `constructor`, usually set on prototypes as a key to point to their respective constructor object.
pub const CONSTRUCTOR: JsString = js_string!("constructor");

/// Const `prototype`, usually set on constructors as a key to point to their respective prototype object.
pub const PROTOTYPE: JsString = js_string!("prototype");

/// A type alias for an object prototype.
///
/// A `None` values means that the prototype is the `null` value.
pub type JsPrototype = Option<JsObject>;

/// Maximum number of property value slots stored inline in [`ObjectStorage`]
/// without a separate heap allocation.
pub(crate) const INLINE_STORAGE_CAPACITY: usize = 3;

/// Backing payload for [`ObjectStorage`] (24 bytes): either up to 3 inline
/// [`JsValue`] slots or a heap-allocated `Vec<JsValue>`.
#[repr(C)]
union ObjectStorageData {
    inline: [std::mem::ManuallyDrop<JsValue>; INLINE_STORAGE_CAPACITY],
    heap: std::mem::ManuallyDrop<Vec<JsValue>>,
}

/// The internal storage of an object's named property values, packed with the
/// object's `extensible` and `is_prototype` flags into the 6-byte header padding
/// alongside `is_heap` and `len`.
///
/// Up to 3 slots are stored inline (matching `Vec<JsValue>`'s 24-byte payload
/// plus an 8-byte tag/len/flags header = 32 bytes total, keeping
/// `GcBox<VTableObject<OrdinaryObject>>` in the 96-byte slab class with zero
/// secondary heap allocation for small objects, arrays, and closures). Objects
/// with 4 or more properties spill to a heap `Vec`.
///
/// The [`shape::Shape`] contains the property names and attributes.
#[repr(C)]
pub(crate) struct ObjectStorage {
    is_heap: bool,
    len: u8,
    pub(crate) extensible: bool,
    pub(crate) is_prototype: std::cell::Cell<bool>,
    data: ObjectStorageData,
}

#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
const _: () = assert!(size_of::<ObjectStorage>() == 32);

impl Debug for ObjectStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl Finalize for ObjectStorage {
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

impl Drop for ObjectStorage {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn drop(&mut self) {
        if !boa_gc::is_sweeping_thread() {
            if self.is_heap {
                // SAFETY: `self.is_heap` means `self.data.heap` is active and owned by `self`.
                unsafe {
                    std::mem::ManuallyDrop::drop(&mut self.data.heap);
                }
            } else {
                let n = usize::from(self.len);
                // SAFETY: `!self.is_heap` means `self.data.inline[..n]` are initialized.
                let slots = unsafe { &mut self.data.inline };
                for slot in &mut slots[..n] {
                    unsafe {
                        std::mem::ManuallyDrop::drop(slot);
                    }
                }
            }
        } else if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            let vec = unsafe { &mut *self.data.heap };
            for slot in vec.iter_mut() {
                unsafe {
                    slot.drop_during_gc_sweep();
                }
            }
            unsafe {
                vec.set_len(0);
                std::mem::ManuallyDrop::drop(&mut self.data.heap);
            }
        } else {
            let n = usize::from(self.len);
            // SAFETY: `!self.is_heap` means `self.data.inline[..n]` are initialized.
            let slots = unsafe { &mut self.data.inline };
            for slot in &mut slots[..n] {
                unsafe {
                    slot.drop_during_gc_sweep();
                }
            }
        }
    }
}

// SAFETY: Every live `JsValue` in `inline[..len]` or `heap` is traced.
unsafe impl Trace for ObjectStorage {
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
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            unsafe { !self.data.heap.is_empty() }
        } else {
            self.len > 0
        }
    }

    #[inline(always)]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            for slot in unsafe { &*self.data.heap } {
                unsafe { slot.trace(tracer) };
            }
        } else {
            let n = usize::from(self.len);
            // SAFETY: `!self.is_heap` and `n <= INLINE_STORAGE_CAPACITY`.
            for slot in unsafe { self.data.inline.get_unchecked(..n) } {
                unsafe { (**slot).trace(tracer) };
            }
        }
    }

    #[inline(always)]
    unsafe fn trace_non_roots(&self) {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            for slot in unsafe { &*self.data.heap } {
                unsafe { slot.trace_non_roots() };
            }
        } else {
            let n = usize::from(self.len);
            // SAFETY: `!self.is_heap` and `n <= INLINE_STORAGE_CAPACITY`.
            for slot in unsafe { self.data.inline.get_unchecked(..n) } {
                unsafe { (**slot).trace_non_roots() };
            }
        }
    }

    #[inline(always)]
    unsafe fn trace_non_roots_minor(&self) {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            for slot in unsafe { &*self.data.heap } {
                unsafe { slot.trace_non_roots_minor() };
            }
        } else {
            let n = usize::from(self.len);
            // SAFETY: `!self.is_heap` and `n <= INLINE_STORAGE_CAPACITY`.
            for slot in unsafe { self.data.inline.get_unchecked(..n) } {
                unsafe { (**slot).trace_non_roots_minor() };
            }
        }
    }

    #[inline(always)]
    fn run_finalizer(&self) {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            for slot in unsafe { &*self.data.heap } {
                slot.run_finalizer();
            }
        } else {
            let n = usize::from(self.len);
            // SAFETY: `!self.is_heap` and `n <= INLINE_STORAGE_CAPACITY`.
            for slot in unsafe { self.data.inline.get_unchecked(..n) } {
                (**slot).run_finalizer();
            }
        }
    }
}

impl Default for ObjectStorage {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectStorage {
    /// Creates an empty inline [`ObjectStorage`].
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            is_heap: false,
            len: 0,
            extensible: true,
            is_prototype: std::cell::Cell::new(false),
            data: ObjectStorageData {
                inline: [const { std::mem::ManuallyDrop::new(JsValue::undefined()) };
                    INLINE_STORAGE_CAPACITY],
            },
        }
    }

    /// Creates a heap-backed [`ObjectStorage`].
    #[inline]
    pub(crate) fn from_heap(vec: Vec<JsValue>) -> Self {
        Self {
            is_heap: true,
            len: 0,
            extensible: true,
            is_prototype: std::cell::Cell::new(false),
            data: ObjectStorageData {
                heap: std::mem::ManuallyDrop::new(vec),
            },
        }
    }

    /// Creates an inline [`ObjectStorage`] with `len <= INLINE_STORAGE_CAPACITY` slots.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn from_inline(len: u8, slots: [JsValue; INLINE_STORAGE_CAPACITY]) -> Self {
        debug_assert!(len as usize <= INLINE_STORAGE_CAPACITY);
        let [s0, s1, s2] = slots;
        Self {
            is_heap: false,
            len,
            extensible: true,
            is_prototype: std::cell::Cell::new(false),
            data: ObjectStorageData {
                inline: [
                    std::mem::ManuallyDrop::new(s0),
                    std::mem::ManuallyDrop::new(s1),
                    std::mem::ManuallyDrop::new(s2),
                ],
            },
        }
    }

    /// Creates an inline [`ObjectStorage`] with 2 populated slots.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn from_inline_2(s0: JsValue, s1: JsValue) -> Self {
        Self {
            is_heap: false,
            len: 2,
            extensible: true,
            is_prototype: std::cell::Cell::new(false),
            data: ObjectStorageData {
                inline: [
                    std::mem::ManuallyDrop::new(s0),
                    std::mem::ManuallyDrop::new(s1),
                    std::mem::ManuallyDrop::new(JsValue::undefined()),
                ],
            },
        }
    }

    /// Appends a property value, spilling to a heap `Vec` only when exceeding inline capacity.
    #[inline]
    pub(crate) fn push(&mut self, value: JsValue) {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            unsafe { (*self.data.heap).push(value) };
        } else {
            let idx = usize::from(self.len);
            if idx < INLINE_STORAGE_CAPACITY {
                // SAFETY: `!self.is_heap` and `idx < INLINE_STORAGE_CAPACITY`.
                unsafe {
                    self.data.inline[idx] = std::mem::ManuallyDrop::new(value);
                }
                self.len += 1;
            } else {
                self.spill_and_push(value);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn spill_and_push(&mut self, value: JsValue) {
        debug_assert!(!self.is_heap);
        let n = usize::from(self.len);
        let mut vec = Vec::with_capacity(INLINE_STORAGE_CAPACITY + 5);
        // SAFETY: `!self.is_heap` and each slot in `..n` is moved into `vec` once before
        // switching `self.data` to `heap`.
        unsafe {
            for slot in &mut self.data.inline[..n] {
                vec.push(std::mem::ManuallyDrop::take(slot));
            }
        }
        vec.push(value);
        self.is_heap = true;
        self.len = 0;
        self.data = ObjectStorageData {
            heap: std::mem::ManuallyDrop::new(vec),
        };
    }

    /// Inserts a property value at `index`, shifting subsequent slots right.
    pub(crate) fn insert(&mut self, index: usize, value: JsValue) {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            unsafe { (*self.data.heap).insert(index, value) };
        } else {
            let cur_len = usize::from(self.len);
            assert!(index <= cur_len);
            if cur_len < INLINE_STORAGE_CAPACITY {
                // SAFETY: `!self.is_heap` and `index <= cur_len < INLINE_STORAGE_CAPACITY`.
                unsafe {
                    let slots = &mut self.data.inline;
                    let mut i = cur_len;
                    while i > index {
                        let prev = std::mem::ManuallyDrop::take(&mut slots[i - 1]);
                        slots[i] = std::mem::ManuallyDrop::new(prev);
                        i -= 1;
                    }
                    slots[index] = std::mem::ManuallyDrop::new(value);
                }
                self.len += 1;
            } else {
                let mut vec = Vec::with_capacity(INLINE_STORAGE_CAPACITY + 5);
                // SAFETY: Moves all `cur_len` inline elements into `vec` before switching to heap.
                unsafe {
                    for slot in &mut self.data.inline[..cur_len] {
                        vec.push(std::mem::ManuallyDrop::take(slot));
                    }
                }
                vec.insert(index, value);
                self.is_heap = true;
                self.len = 0;
                self.data = ObjectStorageData {
                    heap: std::mem::ManuallyDrop::new(vec),
                };
            }
        }
    }

    /// Reserves capacity for at least `additional` more property values.
    #[inline]
    pub(crate) fn reserve(&mut self, additional: usize) {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            unsafe { (*self.data.heap).reserve(additional) };
        } else {
            let cur_len = usize::from(self.len);
            if cur_len.saturating_add(additional) > INLINE_STORAGE_CAPACITY {
                let mut vec = Vec::with_capacity(cur_len.saturating_add(additional));
                // SAFETY: Moves all `cur_len` inline elements into `vec` before switching to heap.
                unsafe {
                    for slot in &mut self.data.inline[..cur_len] {
                        vec.push(std::mem::ManuallyDrop::take(slot));
                    }
                }
                self.is_heap = true;
                self.len = 0;
                self.data = ObjectStorageData {
                    heap: std::mem::ManuallyDrop::new(vec),
                };
            }
        }
    }

    /// Removes and returns the property value at `index`, shifting subsequent slots left.
    pub(crate) fn remove(&mut self, index: usize) -> JsValue {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            unsafe { (*self.data.heap).remove(index) }
        } else {
            let cur_len = usize::from(self.len);
            assert!(index < cur_len);
            // SAFETY: `!self.is_heap`, `index < cur_len`, shifted slots move into vacated positions.
            let removed = unsafe {
                let slots = &mut self.data.inline;
                let removed = std::mem::ManuallyDrop::take(&mut slots[index]);
                let mut i = index;
                while i + 1 < cur_len {
                    let next = std::mem::ManuallyDrop::take(&mut slots[i + 1]);
                    slots[i] = std::mem::ManuallyDrop::new(next);
                    i += 1;
                }
                removed
            };
            self.len -= 1;
            removed
        }
    }
}

impl std::ops::Deref for ObjectStorage {
    type Target = [JsValue];

    #[inline(always)]
    fn deref(&self) -> &[JsValue] {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            unsafe { self.data.heap.as_slice() }
        } else {
            // SAFETY: `ManuallyDrop<JsValue>` is `#[repr(transparent)]` and `len <= INLINE_STORAGE_CAPACITY`.
            unsafe {
                std::slice::from_raw_parts(
                    self.data.inline.as_ptr().cast::<JsValue>(),
                    usize::from(self.len),
                )
            }
        }
    }
}

impl std::ops::DerefMut for ObjectStorage {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [JsValue] {
        if self.is_heap {
            // SAFETY: `self.is_heap` means `self.data.heap` is active.
            unsafe { (*self.data.heap).as_mut_slice() }
        } else {
            // SAFETY: `ManuallyDrop<JsValue>` is `#[repr(transparent)]` and `len <= INLINE_STORAGE_CAPACITY`.
            unsafe {
                std::slice::from_raw_parts_mut(
                    self.data.inline.as_mut_ptr().cast::<JsValue>(),
                    usize::from(self.len),
                )
            }
        }
    }
}

impl From<Vec<JsValue>> for ObjectStorage {
    #[inline]
    fn from(mut vec: Vec<JsValue>) -> Self {
        if vec.len() <= INLINE_STORAGE_CAPACITY {
            let len = vec.len() as u8;
            let mut slots = [const { std::mem::ManuallyDrop::new(JsValue::undefined()) };
                INLINE_STORAGE_CAPACITY];
            for (dst, src) in slots.iter_mut().zip(vec.drain(..)) {
                *dst = std::mem::ManuallyDrop::new(src);
            }
            Self {
                is_heap: false,
                len,
                extensible: true,
                is_prototype: std::cell::Cell::new(false),
                data: ObjectStorageData { inline: slots },
            }
        } else {
            Self::from_heap(vec)
        }
    }
}

impl From<[JsValue; 0]> for ObjectStorage {
    #[inline]
    fn from(_: [JsValue; 0]) -> Self {
        Self::new()
    }
}

impl From<[JsValue; 1]> for ObjectStorage {
    #[inline]
    fn from([v0]: [JsValue; 1]) -> Self {
        Self::from_inline(1, [v0, JsValue::undefined(), JsValue::undefined()])
    }
}

impl From<[JsValue; 2]> for ObjectStorage {
    #[inline]
    fn from([v0, v1]: [JsValue; 2]) -> Self {
        Self::from_inline_2(v0, v1)
    }
}

impl From<[JsValue; 3]> for ObjectStorage {
    #[inline]
    fn from([v0, v1, v2]: [JsValue; 3]) -> Self {
        Self::from_inline(3, [v0, v1, v2])
    }
}

/// This trait allows Rust types to be passed around as objects.
///
/// This is automatically implemented when a type implements `Any`, `Trace`, and `JsData`.
pub trait NativeObject: Any + Trace + JsData {
    /// Convert the Rust type which implements `NativeObject` to a `&dyn Any`.
    fn as_any(&self) -> &dyn Any;

    /// Convert the Rust type which implements `NativeObject` to a `&mut dyn Any`.
    fn as_mut_any(&mut self) -> &mut dyn Any;

    /// Gets the type name of the value.
    fn type_name_of_value(&self) -> &'static str;
}

// TODO: Use super trait casting in Rust 1.75
impl<T: Any + Trace + JsData> NativeObject for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_mut_any(&mut self) -> &mut dyn Any {
        self
    }

    fn type_name_of_value(&self) -> &'static str {
        fn name_of_val<T: ?Sized>(_val: &T) -> &'static str {
            std::any::type_name::<T>()
        }

        name_of_val(self)
    }
}

// TODO: Use super trait casting in Rust 1.75
impl dyn NativeObject {
    /// Returns `true` if the inner type is the same as `T`.
    #[inline]
    pub fn is<T: NativeObject>(&self) -> bool {
        // Get `TypeId` of the type this function is instantiated with.
        let t = TypeId::of::<T>();

        // Get `TypeId` of the type in the trait object (`self`).
        let concrete = self.type_id();

        // Compare both `TypeId`s on equality.
        t == concrete
    }

    /// Returns some reference to the inner value if it is of type `T`, or
    /// `None` if it isn't.
    #[inline]
    pub fn downcast_ref<T: NativeObject>(&self) -> Option<&T> {
        if self.is::<T>() {
            // SAFETY: just checked whether we are pointing to the correct type, and we can rely on
            // that check for memory safety because we have implemented NativeObject for all types; no other
            // impls can exist as they would conflict with our impl.
            unsafe { Some(self.downcast_ref_unchecked()) }
        } else {
            None
        }
    }

    /// Returns some mutable reference to the inner value if it is of type `T`, or
    /// `None` if it isn't.
    #[inline]
    pub fn downcast_mut<T: NativeObject>(&mut self) -> Option<&mut T> {
        if self.is::<T>() {
            // SAFETY: Already checked if inner type is T, so this is safe.
            unsafe { Some(self.downcast_mut_unchecked()) }
        } else {
            None
        }
    }

    /// Returns a reference to the inner value as type `dyn T`.
    ///
    /// # Safety
    ///
    /// The contained value must be of type `T`. Calling this method
    /// with the incorrect type is *undefined behavior*.
    #[inline]
    pub unsafe fn downcast_ref_unchecked<T: NativeObject>(&self) -> &T {
        debug_assert!(self.is::<T>());
        let ptr: *const dyn NativeObject = self;
        // SAFETY: caller guarantees that T is the correct type
        unsafe { &*ptr.cast::<T>() }
    }

    /// Returns a mutable reference to the inner value as type `dyn T`.
    ///
    /// # Safety
    ///
    /// The contained value must be of type `T`. Calling this method
    /// with the incorrect type is *undefined behavior*.
    #[inline]
    pub unsafe fn downcast_mut_unchecked<T: NativeObject>(&mut self) -> &mut T {
        debug_assert!(self.is::<T>());
        // SAFETY: caller guarantees that T is the correct type
        let ptr: *mut dyn NativeObject = self;
        unsafe { &mut *ptr.cast::<T>() }
    }
}

/// The internal representation of a JavaScript object.
#[derive(Debug, Finalize)]
// SAFETY: This type must use `#[repr(C)]` to prevent the compiler from reordering fields,
//         as it is used for casting between types.
#[repr(C)]
pub struct Object<T: ?Sized> {
    /// The collection of properties contained in the object (includes packed
    /// `extensible` and `is_prototype` flags inside `properties.storage`).
    pub(crate) properties: PropertyMap,
    /// The `[[PrivateElements]]` internal slot.
    private_elements: ThinVec<(PrivateName, PrivateElement)>,
    /// The inner object data
    data: ObjectData<T>,
}

#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
const _: () = assert!(size_of::<Object<OrdinaryObject>>() == 64);

// SAFETY: Traces all GC-managed fields (`properties`, `private_elements`, `data`).
// `extensible` and `is_prototype` contain no GC handles.
unsafe impl<T: Trace + ?Sized> Trace for Object<T> {
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        true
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
        self.data.as_ref().value_has_custom_finalizer()
    }

    #[inline]
    fn value_needs_finalize(&self) -> bool {
        true
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        unsafe {
            self.properties.trace(tracer);
            if !self.private_elements.is_empty() {
                self.private_elements.trace(tracer);
            }
            self.data.trace(tracer);
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        unsafe {
            self.properties.trace_non_roots();
            if !self.private_elements.is_empty() {
                self.private_elements.trace_non_roots();
            }
            self.data.trace_non_roots();
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn trace_non_roots_minor(&self) {
        unsafe {
            self.properties.trace_non_roots_minor();
            if !self.private_elements.is_empty() {
                self.private_elements.trace_non_roots_minor();
            }
            self.data.trace_non_roots_minor();
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        self.properties.run_finalizer();
        if !self.private_elements.is_empty() {
            self.private_elements.run_finalizer();
        }
        self.data.run_finalizer();
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn sweep_drop_in_place(&mut self) {
        // SAFETY: Caller guarantees GC sweep (`DropGuard`) is active and `self` is dropped once.
        unsafe {
            // Skip `properties.shape`: both `SharedShape` and `UniqueShape` contain only GC
            // handles that were already finalized in `run_finalizer`.
            if self.properties.storage.is_heap {
                let vec = &mut *self.properties.storage.data.heap;
                for slot in vec.iter_mut() {
                    slot.drop_during_gc_sweep();
                }
                vec.set_len(0);
                std::mem::ManuallyDrop::drop(&mut self.properties.storage.data.heap);
            } else {
                let n = usize::from(self.properties.storage.len);
                for slot in self.properties.storage.data.inline.get_unchecked_mut(..n) {
                    slot.drop_during_gc_sweep();
                }
            }
            if !matches!(&self.properties.indexed_properties, IndexedProperties::DenseI32(v) if v.capacity() == 0)
            {
                std::ptr::drop_in_place(&mut self.properties.indexed_properties);
            }
            if self.private_elements.capacity() != 0 {
                std::ptr::drop_in_place(&mut self.private_elements);
            }
            std::ptr::drop_in_place(&mut self.data);
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn sweep_finalize_and_drop_in_place(&mut self) {
        // SAFETY: Caller guarantees GC sweep (`DropGuard`) is active, this object has no
        // custom finalizer capable of resurrection, and `self` is finalized & dropped once.
        unsafe {
            self.properties.shape.run_finalizer();
            if self.properties.storage.is_heap {
                let vec = &mut *self.properties.storage.data.heap;
                for slot in vec.iter_mut() {
                    slot.finalize_and_drop_during_gc_sweep();
                }
                vec.set_len(0);
                std::mem::ManuallyDrop::drop(&mut self.properties.storage.data.heap);
            } else {
                let n = usize::from(self.properties.storage.len);
                for slot in self.properties.storage.data.inline.get_unchecked_mut(..n) {
                    slot.finalize_and_drop_during_gc_sweep();
                }
            }
            if !matches!(&self.properties.indexed_properties, IndexedProperties::DenseI32(v) if v.capacity() == 0)
            {
                if !matches!(
                    self.properties.indexed_properties,
                    IndexedProperties::DenseI32(_)
                        | IndexedProperties::DenseF64(_)
                        | IndexedProperties::HoleyDenseI32(_)
                ) {
                    self.properties.indexed_properties.run_finalizer();
                }
                std::ptr::drop_in_place(&mut self.properties.indexed_properties);
            }
            if self.private_elements.capacity() != 0 {
                if !self.private_elements.is_empty() {
                    self.private_elements.run_finalizer();
                }
                std::ptr::drop_in_place(&mut self.private_elements);
            }
            self.data.run_finalizer();
            std::ptr::drop_in_place(&mut self.data);
        }
    }
}

impl<T: Default> Default for Object<T> {
    fn default() -> Self {
        Self {
            properties: PropertyMap::default(),
            private_elements: ThinVec::new(),
            data: ObjectData::default(),
        }
    }
}

/// A Private Name.
#[derive(Clone, Debug, PartialEq, Eq, Trace, Finalize)]
pub struct PrivateName {
    /// The `[[Description]]` internal slot of the private name.
    description: JsString,

    /// The unique identifier of the private name.
    id: usize,
}

impl PrivateName {
    /// Create a new private name.
    pub(crate) const fn new(description: JsString, id: usize) -> Self {
        Self { description, id }
    }
}

/// The representation of private object elements.
#[derive(Clone, Debug, Trace, Finalize)]
pub enum PrivateElement {
    /// A private field.
    Field(JsValue),

    /// A private method.
    Method(JsObject),

    /// A private element accessor.
    Accessor {
        /// A getter function.
        getter: Option<JsObject>,

        /// A setter function.
        setter: Option<JsObject>,
    },
}

impl<T: ?Sized> Object<T> {
    /// Returns the shape of the object.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.properties.shape
    }

    /// Returns the data of the object.
    #[inline]
    #[must_use]
    pub fn data(&self) -> &T {
        self.data.as_ref()
    }

    /// Returns the data of the object.
    #[inline]
    #[must_use]
    pub fn data_mut(&mut self) -> &mut T {
        self.data.as_mut()
    }

    /// Gets the prototype instance of this object.
    #[inline]
    #[must_use]
    pub fn prototype(&self) -> JsPrototype {
        self.properties.shape.prototype()
    }

    /// Returns whether this object is extensible.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub(crate) fn extensible(&self) -> bool {
        self.properties.storage.extensible
    }

    /// Sets whether this object is extensible.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn set_extensible(&mut self, extensible: bool) {
        self.properties.storage.extensible = extensible;
    }

    /// Returns whether this object has been cached on a prototype chain in an inline cache.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub(crate) fn is_prototype(&self) -> bool {
        self.properties.storage.is_prototype.get()
    }

    /// Sets the prototype instance of the object.
    ///
    /// [More information][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-invariants-of-the-essential-internal-methods
    #[track_caller]
    pub fn set_prototype<O: Into<JsPrototype>>(&mut self, prototype: O) -> bool {
        let prototype = prototype.into();
        if self.extensible() {
            if self.is_prototype() {
                boa_gc::bump_collection_epoch();
            }
            self.properties.shape = self.properties.shape.change_prototype_transition(prototype);
            true
        } else {
            // If target is non-extensible, [[SetPrototypeOf]] must return false
            // unless V is the SameValue as the target's observed [[GetPrototypeOf]] value.
            self.prototype() == prototype
        }
    }

    /// Returns the properties of the object.
    #[inline]
    #[must_use]
    pub const fn properties(&self) -> &PropertyMap {
        &self.properties
    }

    #[inline]
    pub(crate) fn properties_mut(&mut self) -> &mut PropertyMap {
        if self.is_prototype() {
            boa_gc::bump_collection_epoch();
        }
        &mut self.properties
    }

    /// Marks this object as a cached prototype so any future property or prototype mutation
    /// invalidates epoch-keyed prototype inline caches.
    #[inline]
    pub(crate) fn mark_as_prototype(&self) {
        self.properties.storage.is_prototype.set(true);
    }

    /// Inserts a field in the object `properties` without checking if it's writable.
    ///
    /// If a field was already in the object with the same name, then `true` is returned
    /// otherwise, `false` is returned.
    pub(crate) fn insert<K, P>(&mut self, key: K, property: P) -> bool
    where
        K: Into<PropertyKey>,
        P: Into<PropertyDescriptor>,
    {
        if self.is_prototype() {
            boa_gc::bump_collection_epoch();
        }
        self.properties.insert(&key.into(), property.into())
    }

    /// Helper function for property removal without checking if it's configurable.
    ///
    /// Returns `true` if the property was removed, `false` otherwise.
    #[inline]
    pub(crate) fn remove(&mut self, key: &PropertyKey) -> bool {
        if self.is_prototype() {
            boa_gc::bump_collection_epoch();
        }
        self.properties.remove(key)
    }

    /// Append a private element to an object.
    pub(crate) fn append_private_element(&mut self, name: PrivateName, element: PrivateElement) {
        if let PrivateElement::Accessor { getter, setter } = &element {
            for (key, value) in &mut self.private_elements {
                if name == *key
                    && let PrivateElement::Accessor {
                        getter: existing_getter,
                        setter: existing_setter,
                    } = value
                {
                    if existing_getter.is_none() {
                        existing_getter.clone_from(getter);
                    }
                    if existing_setter.is_none() {
                        existing_setter.clone_from(setter);
                    }
                    return;
                }
            }
        }

        self.private_elements.push((name, element));
    }
}

/// The functions binding.
///
/// Specifies what is the name of the function object (`name` property),
/// and the binding name of the function object which can be different
/// from the function name.
///
/// The only way to construct this is with the `From` trait.
///
/// There are two implementations:
///  - From a single type `T` which implements `Into<FunctionBinding>` which sets the binding
///    name and the function name to the same value.
///  - From a tuple `(B: Into<PropertyKey>, N: Into<JsString>)`, where the `B` is the binding name
///    and the `N` is the function name.
#[derive(Debug, Clone)]
pub struct FunctionBinding {
    pub(crate) binding: PropertyKey,
    pub(crate) name: JsString,
}

impl From<JsString> for FunctionBinding {
    #[inline]
    fn from(name: JsString) -> Self {
        Self {
            binding: name.clone().into(),
            name,
        }
    }
}

impl From<JsSymbol> for FunctionBinding {
    #[inline]
    fn from(binding: JsSymbol) -> Self {
        Self {
            name: binding.fn_name(),
            binding: binding.into(),
        }
    }
}

impl<B, N> From<(B, N)> for FunctionBinding
where
    B: Into<PropertyKey>,
    N: Into<JsString>,
{
    fn from((binding, name): (B, N)) -> Self {
        Self {
            binding: binding.into(),
            name: name.into(),
        }
    }
}

/// Builder for creating native function objects
#[derive(Debug)]
pub struct FunctionObjectBuilder<'realm> {
    realm: &'realm Realm,
    function: NativeFunction,
    constructor: Option<ConstructorKind>,
    name: JsString,
    length: usize,
}

impl<'realm> FunctionObjectBuilder<'realm> {
    /// Create a new `FunctionBuilder` for creating a native function.
    #[inline]
    #[must_use]
    pub fn new(realm: &'realm Realm, function: NativeFunction) -> Self {
        Self {
            realm,
            function,
            constructor: None,
            name: js_string!(),
            length: 0,
        }
    }

    /// Specify the name property of object function object.
    ///
    /// The default is `""` (empty string).
    #[must_use]
    pub fn name<N>(mut self, name: N) -> Self
    where
        N: Into<JsString>,
    {
        self.name = name.into();
        self
    }

    /// Specify the length property of object function object.
    ///
    /// How many arguments this function takes.
    ///
    /// The default is `0`.
    #[inline]
    #[must_use]
    pub const fn length(mut self, length: usize) -> Self {
        self.length = length;
        self
    }

    /// Specify whether the object function object can be called with `new` keyword.
    ///
    /// The default is `false`.
    #[must_use]
    pub fn constructor(mut self, yes: bool) -> Self {
        self.constructor = yes.then_some(ConstructorKind::Base);
        self
    }

    /// Build the function object.
    #[must_use]
    pub fn build(self) -> JsFunction {
        let object = self.realm.intrinsics().templates().function().create(
            NativeFunctionObject {
                f: self.function,
                name: self.name.clone(),
                constructor: self.constructor,
                realm: Some(self.realm.clone()),
            },
            vec![self.length.into(), self.name.into()],
        );

        JsFunction::from_object_unchecked(object)
    }
}

/// Builder for creating objects with properties.
///
/// # Examples
///
/// ```
/// # use boa_engine::{
/// #     Context,
/// #     JsValue,
/// #     NativeFunction,
/// #     object::ObjectInitializer,
/// #     property::Attribute,
/// #     js_string,
/// # };
/// let mut context = Context::default();
/// let object = ObjectInitializer::new(&mut context)
///     .property(js_string!("hello"), js_string!("world"), Attribute::all())
///     .property(1, 1, Attribute::all())
///     .function(
///         NativeFunction::from_fn_ptr(|_, _, _| Ok(JsValue::undefined())),
///         js_string!("func"),
///         0,
///     )
///     .build();
/// ```
///
/// The equivalent in JavaScript would be:
/// ```text
/// let object = {
///     hello: "world",
///     "1": 1,
///     func: function() {}
/// }
/// ```
#[derive(Debug)]
pub struct ObjectInitializer<'ctx> {
    context: &'ctx mut Context,
    object: JsObject,
}

impl<'ctx> ObjectInitializer<'ctx> {
    /// Create a new `ObjectBuilder`.
    #[inline]
    pub fn new(context: &'ctx mut Context) -> Self {
        let object = JsObject::with_object_proto(context.intrinsics());
        Self { context, object }
    }

    /// Create a new `ObjectBuilder` with custom [`NativeObject`] data.
    pub fn with_native_data<T: NativeObject>(data: T, context: &'ctx mut Context) -> Self {
        let object = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().constructors().object().prototype(),
            data,
        )
        .upcast();
        Self { context, object }
    }

    /// Create a new `ObjectBuilder` with custom [`NativeObject`] data and custom prototype.
    pub fn with_native_data_and_proto<T: NativeObject>(
        data: T,
        proto: JsObject,
        context: &'ctx mut Context,
    ) -> Self {
        let object =
            JsObject::from_proto_and_data_with_shared_shape(context.root_shape(), proto, data)
                .upcast();
        Self { context, object }
    }

    /// Add a function to the object.
    pub fn function<B>(&mut self, function: NativeFunction, binding: B, length: usize) -> &mut Self
    where
        B: Into<FunctionBinding>,
    {
        let binding = binding.into();
        let function = FunctionObjectBuilder::new(self.context.realm(), function)
            .name(binding.name)
            .length(length)
            .constructor(false)
            .build();

        self.object.borrow_mut().insert(
            binding.binding,
            PropertyDescriptor::builder()
                .value(function)
                .writable(true)
                .enumerable(false)
                .configurable(true),
        );
        self
    }

    /// Add a property to the object.
    pub fn property<K, V>(&mut self, key: K, value: V, attribute: Attribute) -> &mut Self
    where
        K: Into<PropertyKey>,
        V: Into<JsValue>,
    {
        let property = PropertyDescriptor::builder()
            .value(value)
            .writable(attribute.writable())
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.object.borrow_mut().insert(key, property);
        self
    }

    /// Add new accessor property to the object.
    ///
    /// # Panics
    ///
    /// If both getter or setter are [`None`].
    pub fn accessor<K>(
        &mut self,
        key: K,
        get: Option<JsFunction>,
        set: Option<JsFunction>,
        attribute: Attribute,
    ) -> &mut Self
    where
        K: Into<PropertyKey>,
    {
        // Accessors should have at least one function.
        assert!(set.is_some() || get.is_some());

        let property = PropertyDescriptor::builder()
            .maybe_get(get)
            .maybe_set(set)
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.object.borrow_mut().insert(key, property);
        self
    }

    /// Build the object.
    #[inline]
    pub fn build(&mut self) -> JsObject {
        self.object.clone()
    }

    /// Gets the context used to create the object.
    #[inline]
    pub fn context(&mut self) -> &mut Context {
        self.context
    }
}

/// Builder for creating constructors objects, like `Array`.
#[derive(Debug)]
pub struct ConstructorBuilder<'ctx> {
    context: &'ctx mut Context,
    function: NativeFunction,
    constructor_object: Object<OrdinaryObject>,
    has_prototype_property: bool,
    prototype: Object<OrdinaryObject>,
    name: JsString,
    length: usize,
    callable: bool,
    kind: Option<ConstructorKind>,
    inherit: Option<JsPrototype>,
    custom_prototype: Option<JsPrototype>,
}

impl<'ctx> ConstructorBuilder<'ctx> {
    /// Create a new `ConstructorBuilder`.
    #[inline]
    pub fn new(context: &'ctx mut Context, function: NativeFunction) -> ConstructorBuilder<'ctx> {
        Self {
            context,
            function,
            constructor_object: Object {
                data: ObjectData::new(OrdinaryObject),
                properties: PropertyMap::default(),
                private_elements: ThinVec::new(),
            },
            prototype: Object {
                data: ObjectData::new(OrdinaryObject),
                properties: PropertyMap::default(),
                private_elements: ThinVec::new(),
            },
            length: 0,
            name: js_string!(),
            callable: true,
            kind: Some(ConstructorKind::Base),
            inherit: None,
            custom_prototype: None,
            has_prototype_property: true,
        }
    }

    /// Add new method to the constructors prototype.
    pub fn method<B>(&mut self, function: NativeFunction, binding: B, length: usize) -> &mut Self
    where
        B: Into<FunctionBinding>,
    {
        let binding = binding.into();
        let function = FunctionObjectBuilder::new(self.context.realm(), function)
            .name(binding.name)
            .length(length)
            .constructor(false)
            .build();

        self.prototype.insert(
            binding.binding,
            PropertyDescriptor::builder()
                .value(function)
                .writable(true)
                .enumerable(false)
                .configurable(true),
        );
        self
    }

    /// Add new static method to the constructors object itself.
    pub fn static_method<B>(
        &mut self,
        function: NativeFunction,
        binding: B,
        length: usize,
    ) -> &mut Self
    where
        B: Into<FunctionBinding>,
    {
        let binding = binding.into();
        let function = FunctionObjectBuilder::new(self.context.realm(), function)
            .name(binding.name)
            .length(length)
            .constructor(false)
            .build();

        self.constructor_object.insert(
            binding.binding,
            PropertyDescriptor::builder()
                .value(function)
                .writable(true)
                .enumerable(false)
                .configurable(true),
        );
        self
    }

    /// Add new data property to the constructor's prototype.
    pub fn property<K, V>(&mut self, key: K, value: V, attribute: Attribute) -> &mut Self
    where
        K: Into<PropertyKey>,
        V: Into<JsValue>,
    {
        let property = PropertyDescriptor::builder()
            .value(value)
            .writable(attribute.writable())
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.prototype.insert(key, property);
        self
    }

    /// Add new static data property to the constructor object itself.
    pub fn static_property<K, V>(&mut self, key: K, value: V, attribute: Attribute) -> &mut Self
    where
        K: Into<PropertyKey>,
        V: Into<JsValue>,
    {
        let property = PropertyDescriptor::builder()
            .value(value)
            .writable(attribute.writable())
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.constructor_object.insert(key, property);
        self
    }

    /// Add new accessor property to the constructor's prototype.
    pub fn accessor<K>(
        &mut self,
        key: K,
        get: Option<JsFunction>,
        set: Option<JsFunction>,
        attribute: Attribute,
    ) -> &mut Self
    where
        K: Into<PropertyKey>,
    {
        let property = PropertyDescriptor::builder()
            .maybe_get(get)
            .maybe_set(set)
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.prototype.insert(key, property);
        self
    }

    /// Add new static accessor property to the constructor object itself.
    pub fn static_accessor<K>(
        &mut self,
        key: K,
        get: Option<JsFunction>,
        set: Option<JsFunction>,
        attribute: Attribute,
    ) -> &mut Self
    where
        K: Into<PropertyKey>,
    {
        let property = PropertyDescriptor::builder()
            .maybe_get(get)
            .maybe_set(set)
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.constructor_object.insert(key, property);
        self
    }

    /// Add new property to the constructor's prototype.
    pub fn property_descriptor<K, P>(&mut self, key: K, property: P) -> &mut Self
    where
        K: Into<PropertyKey>,
        P: Into<PropertyDescriptor>,
    {
        let property = property.into();
        self.prototype.insert(key, property);
        self
    }

    /// Add new static property to the constructor object itself.
    pub fn static_property_descriptor<K, P>(&mut self, key: K, property: P) -> &mut Self
    where
        K: Into<PropertyKey>,
        P: Into<PropertyDescriptor>,
    {
        let property = property.into();
        self.constructor_object.insert(key, property);
        self
    }

    /// Specify how many arguments the constructor function takes.
    ///
    /// Default is `0`.
    #[inline]
    pub fn length(&mut self, length: usize) -> &mut Self {
        self.length = length;
        self
    }

    /// Specify the name of the constructor function.
    ///
    /// Default is `"[object]"`
    pub fn name<N>(&mut self, name: N) -> &mut Self
    where
        N: AsRef<str>,
    {
        self.name = name.as_ref().into();
        self
    }

    /// Specify whether the constructor function can be called.
    ///
    /// Default is `true`
    #[inline]
    pub fn callable(&mut self, callable: bool) -> &mut Self {
        self.callable = callable;
        self
    }

    /// Specify whether the constructor function can be called with `new` keyword.
    ///
    /// Default is `true`
    #[inline]
    pub fn constructor(&mut self, constructor: bool) -> &mut Self {
        self.kind = constructor.then_some(ConstructorKind::Base);
        self
    }

    /// Specify the parent prototype which objects created by this constructor
    /// inherit from.
    ///
    /// Default is `Object.prototype`
    pub fn inherit<O: Into<JsPrototype>>(&mut self, prototype: O) -> &mut Self {
        self.inherit = Some(prototype.into());
        self
    }

    /// Specify the `[[Prototype]]` internal field of this constructor.
    ///
    /// Default is `Function.prototype`
    pub fn custom_prototype<O: Into<JsPrototype>>(&mut self, prototype: O) -> &mut Self {
        self.custom_prototype = Some(prototype.into());
        self
    }

    /// Specify whether the constructor function has a 'prototype' property.
    ///
    /// Default is `true`
    #[inline]
    pub fn has_prototype_property(&mut self, has_prototype_property: bool) -> &mut Self {
        self.has_prototype_property = has_prototype_property;
        self
    }

    /// Return the current context.
    #[inline]
    pub fn context(&mut self) -> &mut Context {
        self.context
    }

    /// Build the constructor function object.
    #[must_use]
    pub fn build(mut self) -> StandardConstructor {
        let length = PropertyDescriptor::builder()
            .value(self.length)
            .writable(false)
            .enumerable(false)
            .configurable(true);
        let name = PropertyDescriptor::builder()
            .value(self.name.clone())
            .writable(false)
            .enumerable(false)
            .configurable(true);

        let prototype = {
            if let Some(proto) = self.inherit.take() {
                self.prototype.set_prototype(proto);
            } else {
                self.prototype.set_prototype(
                    self.context
                        .intrinsics()
                        .constructors()
                        .object()
                        .prototype(),
                );
            }

            JsObject::from_object_and_vtable(self.prototype, &ORDINARY_INTERNAL_METHODS)
        };

        let constructor = {
            let data = NativeFunctionObject {
                f: self.function,
                name: self.name.clone(),
                constructor: self.kind,
                realm: Some(self.context.realm().clone()),
            };
            let internal_methods = data.internal_methods();
            let mut constructor = Object {
                properties: self.constructor_object.properties,
                private_elements: self.constructor_object.private_elements,
                data: ObjectData::new(data),
            };

            constructor.insert(StaticJsStrings::LENGTH, length);
            constructor.insert(js_string!("name"), name);

            if let Some(proto) = self.custom_prototype.take() {
                constructor.set_prototype(proto);
            } else {
                constructor.set_prototype(
                    self.context
                        .intrinsics()
                        .constructors()
                        .function()
                        .prototype(),
                );
            }

            if self.has_prototype_property {
                constructor.insert(
                    PROTOTYPE,
                    PropertyDescriptor::builder()
                        .value(prototype.clone())
                        .writable(false)
                        .enumerable(false)
                        .configurable(false),
                );
            }

            JsObject::from_object_and_vtable(constructor, internal_methods)
        };

        {
            let mut prototype = prototype.borrow_mut();
            prototype.insert(
                CONSTRUCTOR,
                PropertyDescriptor::builder()
                    .value(constructor.clone())
                    .writable(true)
                    .enumerable(false)
                    .configurable(true),
            );
        }

        StandardConstructor::new(JsFunction::from_object_unchecked(constructor), prototype)
    }
}
