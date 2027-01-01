use super::{
    JsPrototype, ObjectStorage, PropertyDescriptor, PropertyKey,
    shape::{
        ChangeTransitionAction, RootShape, Shape, UniqueShape,
        property_table::PropertyTableInner,
        shared_shape::TransitionKey,
        slot::{Slot, SlotAttributes},
    },
};
use crate::value::JsVariant;
use crate::{JsValue, property::PropertyDescriptorBuilder};
use boa_gc::{Finalize, Trace};
use rustc_hash::FxHashMap;
use std::{collections::hash_map, iter::FusedIterator};
use thin_vec::ThinVec;

/// This represents all the indexed properties.
///
/// The index properties can be stored in two storage methods:
///
/// ## Dense Storage
///
/// Dense storage holds a contiguous array of properties where the index in the array is the key of the property.
/// These are known to be data descriptors with a value field, writable field set to `true`, configurable field set to `true`, enumerable field set to `true`.
///
/// Since we know the properties of the property descriptors (and they are all the same) we can omit it and just store only
/// the value field and construct the data property descriptor on demand.
///
/// ## Sparse Storage
///
/// This storage is used as a backup if the element keys are not continuous or the property descriptors
/// are not data descriptors with a value field, writable field set to `true`, configurable field set to `true`, enumerable field set to `true`.
///
/// This method uses more space, since we also have to store the property descriptors, not just the value.
/// Maximum hole gap allowed when transitioning `DenseI32` into `HoleyDenseI32`
/// instead of falling back to a hash-backed `SparseElement` map.
const HOLEY_DENSE_I32_MAX_GAP: u32 = 64;

/// Maximum index allowed in `HoleyDenseElement` flat storage before falling back to
/// `SparseElement(FxHashMap)`. Keeps integer-keyed lookup tables (`visited[id] = true`,
/// memo tables, etc.) at O(1) slice indexing without hashing or rehashing.
const HOLEY_DENSE_ELEMENT_MAX_INDEX: u32 = 16_384;

/// Contiguous hole-aware `i32` array storage for mostly-dense integer arrays with
/// small gaps (such as SHA-1 / MD5 padded message word buffers).
#[derive(Debug, Finalize)]
pub struct HoleyDenseI32Data {
    /// Contiguous elements where `None` represents an ECMAScript array hole.
    pub(crate) elements: ThinVec<Option<i32>>,
    /// Exact count of present (`Some`) entries for O(1) `is_empty()` and `ExactSizeIterator::len()`.
    pub(crate) count: usize,
}

/// Contiguous hole-aware `JsValue` storage for small integer-keyed objects and sparse arrays
/// (e.g. visited maps, memo tables) avoiding `FxHashMap` hashing and rehashing overhead.
#[derive(Debug, Trace, Finalize)]
pub struct HoleyDenseElementData {
    /// Contiguous elements where `None` represents a missing index / hole.
    pub(crate) elements: Vec<Option<JsValue>>,
    /// Exact count of present (`Some`) entries for O(1) `is_empty()` and `ExactSizeIterator::len()`.
    pub(crate) count: usize,
}

/// It is also slower because we need to do a hash lookup.
#[derive(Debug, Finalize)]
pub enum IndexedProperties {
    /// Dense [`i32`] storage.
    DenseI32(ThinVec<i32>),

    /// Dense [`f64`] storage.
    DenseF64(ThinVec<f64>),

    /// Dense [`JsValue`] storage.
    DenseElement(ThinVec<JsValue>),

    /// Contiguous `i32` storage that preserves holes (`None`) without hashing.
    HoleyDenseI32(Box<HoleyDenseI32Data>),

    /// Contiguous `JsValue` storage that preserves holes (`None`) without hashing.
    HoleyDenseElement(Box<HoleyDenseElementData>),

    /// Sparse storage that only keeps element values.
    SparseElement(Box<FxHashMap<u32, JsValue>>),

    /// Sparse storage that keeps full property descriptors.
    SparseProperty(Box<FxHashMap<u32, PropertyDescriptor>>),
}

unsafe impl Trace for IndexedProperties {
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

    boa_gc::custom_trace!(this, mark, {
        match this {
            Self::DenseI32(_) | Self::DenseF64(_) | Self::HoleyDenseI32(_) => {}
            Self::DenseElement(v) => mark(v),
            Self::HoleyDenseElement(h) => mark(h),
            Self::SparseElement(m) => mark(m),
            Self::SparseProperty(m) => mark(m),
        }
    });
}

impl Default for IndexedProperties {
    #[inline]
    fn default() -> Self {
        Self::DenseI32(ThinVec::new())
    }
}

#[inline]
fn push_tracked<T>(vec: &mut ThinVec<T>, val: T) {
    let old_cap = vec.capacity();
    vec.push(val);
    let new_cap = vec.capacity();
    if new_cap > old_cap && new_cap >= 256 {
        boa_gc::note_external_allocation((new_cap - old_cap) * size_of::<T>());
    }
}

impl IndexedProperties {
    /// Returns `true` if there are no indexed properties stored.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::DenseI32(vec) => vec.is_empty(),
            Self::DenseF64(vec) => vec.is_empty(),
            Self::DenseElement(vec) => vec.is_empty(),
            Self::HoleyDenseI32(h) => h.count == 0,
            Self::HoleyDenseElement(h) => h.count == 0,
            Self::SparseElement(map) => map.is_empty(),
            Self::SparseProperty(map) => map.is_empty(),
        }
    }

    /// Returns the length if indexed properties use dense contiguous storage, or `None` if sparse.
    #[inline]
    pub(crate) fn dense_len(&self) -> Option<usize> {
        match self {
            Self::DenseI32(vec) => Some(vec.len()),
            Self::DenseF64(vec) => Some(vec.len()),
            Self::DenseElement(vec) => Some(vec.len()),
            Self::HoleyDenseI32(_)
            | Self::HoleyDenseElement(_)
            | Self::SparseElement(_)
            | Self::SparseProperty(_) => None,
        }
    }

    pub(crate) fn from_dense_js_value(elements: ThinVec<JsValue>) -> Self {
        if elements.is_empty() {
            return Self::default();
        }
        if elements.capacity() >= 256 {
            boa_gc::note_external_allocation(elements.capacity() * size_of::<JsValue>());
        }
        Self::DenseElement(elements)
    }

    #[inline]
    fn property_simple_value(property: &PropertyDescriptor) -> Option<&JsValue> {
        if property.writable().unwrap_or(false)
            && property.enumerable().unwrap_or(false)
            && property.configurable().unwrap_or(false)
        {
            property.value()
        } else {
            None
        }
    }

    /// Get a property descriptor if it exists.
    fn get(&self, key: u32) -> Option<PropertyDescriptor> {
        let value = match self {
            Self::DenseI32(vec) => vec.get(key as usize).copied()?.into(),
            Self::DenseF64(vec) => vec.get(key as usize).copied()?.into(),
            Self::DenseElement(vec) => vec.get(key as usize)?.clone(),
            Self::HoleyDenseI32(h) => (*h.elements.get(key as usize)?)?.into(),
            Self::HoleyDenseElement(h) => h.elements.get(key as usize)?.as_ref()?.clone(),
            Self::SparseElement(map) => map.get(&key)?.clone(),
            Self::SparseProperty(map) => return map.get(&key).cloned(),
        };

        Some(
            PropertyDescriptorBuilder::new()
                .writable(true)
                .enumerable(true)
                .configurable(true)
                .value(value)
                .build(),
        )
    }

    /// Helper function for converting from a dense storage type to sparse storage type.
    fn convert_dense_to_sparse<T>(vec: &mut ThinVec<T>) -> FxHashMap<u32, PropertyDescriptor>
    where
        T: Into<JsValue>,
    {
        let data = std::mem::take(vec);

        data.into_iter()
            .enumerate()
            .map(|(index, value)| {
                (
                    index as u32,
                    PropertyDescriptorBuilder::new()
                        .writable(true)
                        .enumerable(true)
                        .configurable(true)
                        .value(value.into())
                        .build(),
                )
            })
            .collect()
    }

    fn convert_dense_to_sparse_values<T>(vec: &mut ThinVec<T>) -> FxHashMap<u32, JsValue>
    where
        T: Into<JsValue>,
    {
        let data = std::mem::take(vec);

        data.into_iter()
            .enumerate()
            .map(|(index, value)| (index as u32, value.into()))
            .collect()
    }

    fn convert_to_sparse_and_insert(&mut self, key: u32, property: PropertyDescriptor) -> bool {
        let mut descriptors = match self {
            Self::DenseI32(vec) => Self::convert_dense_to_sparse(vec),
            Self::DenseF64(vec) => Self::convert_dense_to_sparse(vec),
            Self::DenseElement(vec) => Self::convert_dense_to_sparse(vec),
            Self::HoleyDenseI32(h) => h
                .elements
                .iter()
                .enumerate()
                .filter_map(|(index, v)| {
                    (*v).map(|i| {
                        (
                            index as u32,
                            PropertyDescriptorBuilder::new()
                                .writable(true)
                                .enumerable(true)
                                .configurable(true)
                                .value(JsValue::from(i))
                                .build(),
                        )
                    })
                })
                .collect(),
            Self::HoleyDenseElement(h) => h
                .elements
                .iter()
                .enumerate()
                .filter_map(|(index, v)| {
                    v.as_ref().map(|val| {
                        (
                            index as u32,
                            PropertyDescriptorBuilder::new()
                                .writable(true)
                                .enumerable(true)
                                .configurable(true)
                                .value(val.clone())
                                .build(),
                        )
                    })
                })
                .collect(),
            Self::SparseElement(map) => map
                .iter()
                .map(|(&index, value)| {
                    (
                        index,
                        PropertyDescriptorBuilder::new()
                            .writable(true)
                            .enumerable(true)
                            .configurable(true)
                            .value(value.clone())
                            .build(),
                    )
                })
                .collect(),
            Self::SparseProperty(map) => {
                return map.insert(key, property).is_some();
            }
        };

        let replaced = descriptors.insert(key, property).is_some();
        *self = Self::SparseProperty(Box::new(descriptors));
        replaced
    }

    /// Inserts a property descriptor with the specified key.
    fn insert(&mut self, key: u32, property: PropertyDescriptor) -> bool {
        let Some(value) = Self::property_simple_value(&property) else {
            return self.convert_to_sparse_and_insert(key, property);
        };

        match self {
            // Fast Path: contiguous array access without creating holes.
            Self::DenseI32(vec) if key <= vec.len() as u32 => {
                let len = vec.len() as u32;

                if let Some(val) = value.as_i32() {
                    // If the key is pointing one past the last element, we push it!
                    //
                    // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                    if key == len {
                        push_tracked(vec, val);
                        return false;
                    }

                    // If the key points at an already taken index, set it.
                    vec[key as usize] = val;
                    return true;
                }

                if let Some(num) = value.as_number() {
                    let mut vec = vec.iter().copied().map(f64::from).collect::<ThinVec<_>>();

                    // If the key is pointing one past the last element, we push it!
                    //
                    // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                    if key == len {
                        vec.push(num);
                        *self = Self::DenseF64(vec);
                        return false;
                    }

                    // If the key points at an already taken index, set it.
                    vec[key as usize] = num;
                    *self = Self::DenseF64(vec);
                    return true;
                }

                let mut vec = vec
                    .iter()
                    .copied()
                    .map(JsValue::from)
                    .collect::<ThinVec<JsValue>>();

                // If the key is pointing one past the last element, we push it!
                //
                // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                if key == len {
                    vec.push(value.clone());
                    *self = Self::DenseElement(vec);
                    return false;
                }

                // If the key points at an already taken index, set it.
                vec[key as usize] = value.clone();
                *self = Self::DenseElement(vec);
                true
            }
            Self::DenseF64(vec) if key <= vec.len() as u32 => {
                let len = vec.len() as u32;

                if let Some(num) = value.as_number() {
                    // If the key is pointing one past the last element, we push it!
                    //
                    // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                    if key == len {
                        push_tracked(vec, num);
                        return false;
                    }

                    // If the key points at an already taken index, swap and return it.
                    vec[key as usize] = num;
                    return true;
                }

                let mut vec = vec
                    .iter()
                    .copied()
                    .map(JsValue::from)
                    .collect::<ThinVec<JsValue>>();

                // If the key is pointing one past the last element, we push it!
                //
                // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                if key == len {
                    vec.push(value.clone());
                    *self = Self::DenseElement(vec);
                    return false;
                }

                // If the key points at an already taken index, set it.
                vec[key as usize] = value.clone();
                *self = Self::DenseElement(vec);
                true
            }
            Self::DenseElement(vec) if key <= vec.len() as u32 => {
                let len = vec.len() as u32;

                // If the key is pointing one past the last element, we push it!
                //
                // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                if key == len {
                    push_tracked(vec, value.clone());
                    return false;
                }

                // If the key points at an already taken index, set it.
                vec[key as usize] = value.clone();
                true
            }
            // Creating a small hole in `DenseI32` with an `i32` value: keep O(1) slice indexing
            // via `HoleyDenseI32` instead of hashing every existing element into `FxHashMap`.
            Self::DenseI32(vec)
                if key - vec.len() as u32 <= HOLEY_DENSE_I32_MAX_GAP
                    && value.as_i32().is_some() =>
            {
                let iv = value.as_i32().expect("checked above");
                let old_len = vec.len();
                let target_len = key as usize + 1;
                let mut elements = ThinVec::with_capacity(target_len);
                for &v in vec.iter() {
                    elements.push(Some(v));
                }
                while elements.len() < key as usize {
                    elements.push(None);
                }
                elements.push(Some(iv));
                *self = Self::HoleyDenseI32(Box::new(HoleyDenseI32Data {
                    elements,
                    count: old_len + 1,
                }));
                false
            }
            Self::HoleyDenseI32(h) => {
                if let Some(iv) = value.as_i32()
                    && key <= h.elements.len() as u32 + HOLEY_DENSE_I32_MAX_GAP
                {
                    let idx = key as usize;
                    if idx < h.elements.len() {
                        let replaced = h.elements[idx].replace(iv).is_some();
                        if !replaced {
                            h.count += 1;
                        }
                        return replaced;
                    }
                    while h.elements.len() < idx {
                        h.elements.push(None);
                    }
                    h.elements.push(Some(iv));
                    h.count += 1;
                    return false;
                }
                let mut values: FxHashMap<u32, JsValue> = h
                    .elements
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| (*v).map(|n| (i as u32, JsValue::from(n))))
                    .collect();
                let replaced = values.insert(key, value.clone()).is_some();
                *self = Self::SparseElement(Box::new(values));
                replaced
            }
            Self::HoleyDenseElement(h) => {
                if key < HOLEY_DENSE_ELEMENT_MAX_INDEX {
                    let idx = key as usize;
                    if idx < h.elements.len() {
                        let replaced = h.elements[idx].replace(value.clone()).is_some();
                        if !replaced {
                            h.count += 1;
                        }
                        return replaced;
                    }
                    let new_len = idx + 1;
                    h.elements.resize(new_len, None);
                    h.elements[idx] = Some(value.clone());
                    h.count += 1;
                    return false;
                }
                let mut values: FxHashMap<u32, JsValue> = h
                    .elements
                    .drain(..)
                    .enumerate()
                    .filter_map(|(i, v)| v.map(|val| (i as u32, val)))
                    .collect();
                let replaced = values.insert(key, value.clone()).is_some();
                *self = Self::SparseElement(Box::new(values));
                replaced
            }
            // Creating a hole: transition dense storage into sparse element storage.
            Self::DenseI32(vec) => {
                let mut values = Self::convert_dense_to_sparse_values(vec);
                let replaced = values.insert(key, value.clone()).is_some();
                *self = Self::SparseElement(Box::new(values));
                replaced
            }
            Self::DenseF64(vec) => {
                let mut values = Self::convert_dense_to_sparse_values(vec);
                let replaced = values.insert(key, value.clone()).is_some();
                *self = Self::SparseElement(Box::new(values));
                replaced
            }
            Self::DenseElement(vec) => {
                let mut values = Self::convert_dense_to_sparse_values(vec);
                let replaced = values.insert(key, value.clone()).is_some();
                *self = Self::SparseElement(Box::new(values));
                replaced
            }
            Self::SparseElement(map) => map.insert(key, value.clone()).is_some(),
            Self::SparseProperty(map) => {
                let descriptor = PropertyDescriptorBuilder::new()
                    .value(value.clone())
                    .writable(true)
                    .enumerable(true)
                    .configurable(true)
                    .build();
                map.insert(key, descriptor).is_some()
            }
        }
    }

    fn convert_to_sparse_and_remove(&mut self, key: u32) -> bool {
        let mut descriptors = match self {
            IndexedProperties::DenseI32(vec) => Self::convert_dense_to_sparse_values(vec),
            IndexedProperties::DenseF64(vec) => Self::convert_dense_to_sparse_values(vec),
            IndexedProperties::DenseElement(vec) => Self::convert_dense_to_sparse_values(vec),
            IndexedProperties::HoleyDenseI32(h) => {
                if let Some(slot) = h.elements.get_mut(key as usize)
                    && slot.take().is_some()
                {
                    h.count -= 1;
                    return true;
                }
                return false;
            }
            IndexedProperties::HoleyDenseElement(h) => {
                if let Some(slot) = h.elements.get_mut(key as usize)
                    && slot.take().is_some()
                {
                    h.count -= 1;
                    return true;
                }
                return false;
            }
            IndexedProperties::SparseProperty(map) => return map.remove(&key).is_some(),
            IndexedProperties::SparseElement(map) => {
                return map.remove(&key).is_some();
            }
        };

        let removed = descriptors.remove(&key).is_some();
        *self = Self::SparseElement(Box::new(descriptors));
        removed
    }

    /// Removes a property descriptor with the specified key.
    fn remove(&mut self, key: u32) -> bool {
        match self {
            // Fast Paths: contiguous storage.
            //
            // If the key is pointing at the last element, then we pop it.
            Self::DenseI32(vec) if (key + 1) == vec.len() as u32 => {
                vec.pop();
                true
            }
            // If the key is out of range then don't do anything.
            Self::DenseI32(vec) if key >= vec.len() as u32 => false,
            Self::DenseF64(vec) if (key + 1) == vec.len() as u32 => {
                vec.pop();
                true
            }
            Self::DenseF64(vec) if key >= vec.len() as u32 => false,
            Self::DenseElement(vec) if (key + 1) == vec.len() as u32 => {
                vec.pop();
                true
            }
            Self::DenseElement(vec) if key >= vec.len() as u32 => false,
            Self::HoleyDenseI32(h) => {
                if let Some(slot) = h.elements.get_mut(key as usize)
                    && slot.take().is_some()
                {
                    h.count -= 1;
                    true
                } else {
                    false
                }
            }
            Self::HoleyDenseElement(h) => {
                if let Some(slot) = h.elements.get_mut(key as usize)
                    && slot.take().is_some()
                {
                    h.count -= 1;
                    true
                } else {
                    false
                }
            }
            // Slow Paths: non-contiguous storage.
            Self::SparseElement(map) => map.remove(&key).is_some(),
            Self::SparseProperty(map) => map.remove(&key).is_some(),
            _ => self.convert_to_sparse_and_remove(key),
        }
    }

    /// Check if we contain the key to a property descriptor.
    /// Returns `true` if `key` is stored in these indexed properties.
    #[inline]
    pub(crate) fn contains_key(&self, key: u32) -> bool {
        match self {
            Self::DenseI32(vec) => (0..vec.len() as u32).contains(&key),
            Self::DenseF64(vec) => (0..vec.len() as u32).contains(&key),
            Self::DenseElement(vec) => (0..vec.len() as u32).contains(&key),
            Self::HoleyDenseI32(h) => h.elements.get(key as usize).is_some_and(Option::is_some),
            Self::HoleyDenseElement(h) => h.elements.get(key as usize).is_some_and(Option::is_some),
            Self::SparseElement(map) => map.contains_key(&key),
            Self::SparseProperty(map) => map.contains_key(&key),
        }
    }

    /// Pushes a value to the end of the dense indexed properties.
    ///
    /// Returns `true` if the push succeeded (storage is dense), `false` if
    /// the storage is sparse and the caller should fall back to the slow path.
    ///
    /// Handles type transitions: `DenseI32` → `DenseF64` → `DenseElement`.
    pub(crate) fn push_dense(&mut self, value: &JsValue) -> bool {
        match self {
            Self::DenseI32(vec) => {
                if let Some(i) = value.as_i32() {
                    push_tracked(vec, i);
                } else if let Some(n) = value.as_number() {
                    let mut new_vec: ThinVec<f64> = vec.iter().copied().map(f64::from).collect();
                    push_tracked(&mut new_vec, n);
                    *self = Self::DenseF64(new_vec);
                } else {
                    let mut new_vec: ThinVec<JsValue> =
                        vec.iter().copied().map(JsValue::from).collect();
                    push_tracked(&mut new_vec, value.clone());
                    *self = Self::DenseElement(new_vec);
                }
                true
            }
            Self::DenseF64(vec) => {
                if let Some(n) = value.as_number() {
                    push_tracked(vec, n);
                } else {
                    let mut new_vec: ThinVec<JsValue> =
                        vec.iter().copied().map(JsValue::from).collect();
                    push_tracked(&mut new_vec, value.clone());
                    *self = Self::DenseElement(new_vec);
                }
                true
            }
            Self::DenseElement(vec) => {
                push_tracked(vec, value.clone());
                true
            }
            Self::HoleyDenseI32(_)
            | Self::HoleyDenseElement(_)
            | Self::SparseElement(_)
            | Self::SparseProperty(_) => false,
        }
    }

    /// Pops the last element from dense indexed storage without converting to sparse.
    #[inline]
    pub(crate) fn pop_dense(&mut self) -> Option<JsValue> {
        match self {
            Self::DenseI32(vec) => vec.pop().map(JsValue::from),
            Self::DenseF64(vec) => vec.pop().map(JsValue::from),
            Self::DenseElement(vec) => vec.pop(),
            Self::HoleyDenseI32(_)
            | Self::HoleyDenseElement(_)
            | Self::SparseElement(_)
            | Self::SparseProperty(_) => None,
        }
    }

    /// Transform this array into a sparse array if it isn't so already.
    pub(crate) fn transform_to_sparse(&mut self) {
        match &*self {
            Self::DenseI32(v) => {
                *self = Self::SparseElement(Box::new(
                    v.into_iter()
                        .copied()
                        .enumerate()
                        .map(|(i, v)| (i as u32, JsValue::from(v)))
                        .collect(),
                ));
            }
            Self::DenseF64(v) => {
                *self = Self::SparseElement(Box::new(
                    v.into_iter()
                        .copied()
                        .enumerate()
                        .map(|(i, v)| (i as u32, JsValue::from(v)))
                        .collect(),
                ));
            }
            Self::DenseElement(v) => {
                *self = Self::SparseElement(Box::new(
                    v.into_iter()
                        .enumerate()
                        .map(|(i, v)| (i as u32, v.clone()))
                        .collect(),
                ));
            }
            Self::HoleyDenseI32(h) => {
                *self = Self::SparseElement(Box::new(
                    h.elements
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| (*v).map(|n| (i as u32, JsValue::from(n))))
                        .collect(),
                ));
            }
            Self::HoleyDenseElement(h) => {
                *self = Self::SparseElement(Box::new(
                    h.elements
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| v.as_ref().map(|val| (i as u32, val.clone())))
                        .collect(),
                ));
            }
            _ => {}
        }
    }

    fn iter(&self) -> IndexProperties<'_> {
        match self {
            Self::DenseI32(vec) => IndexProperties::DenseI32(vec.iter().enumerate()),
            Self::DenseF64(vec) => IndexProperties::DenseF64(vec.iter().enumerate()),
            Self::DenseElement(vec) => IndexProperties::DenseElement(vec.iter().enumerate()),
            Self::HoleyDenseI32(h) => {
                IndexProperties::HoleyDenseI32(h.elements.iter().enumerate(), h.count)
            }
            Self::HoleyDenseElement(h) => {
                IndexProperties::HoleyDenseElement(h.elements.iter().enumerate(), h.count)
            }
            Self::SparseElement(map) => IndexProperties::SparseElement(map.iter()),
            Self::SparseProperty(map) => IndexProperties::SparseProperty(map.iter()),
        }
    }

    fn keys(&self) -> IndexPropertyKeys<'_> {
        match self {
            Self::DenseI32(vec) => IndexPropertyKeys::Dense(0..vec.len() as u32),
            Self::DenseF64(vec) => IndexPropertyKeys::Dense(0..vec.len() as u32),
            Self::DenseElement(vec) => IndexPropertyKeys::Dense(0..vec.len() as u32),
            Self::HoleyDenseI32(h) => {
                IndexPropertyKeys::HoleyDenseI32(h.elements.iter().enumerate(), h.count)
            }
            Self::HoleyDenseElement(h) => {
                IndexPropertyKeys::HoleyDenseElement(h.elements.iter().enumerate(), h.count)
            }
            Self::SparseElement(map) => IndexPropertyKeys::SparseElement(map.keys()),
            Self::SparseProperty(map) => IndexPropertyKeys::SparseProperty(map.keys()),
        }
    }

    fn values(&self) -> IndexPropertyValues<'_> {
        match self {
            Self::DenseI32(vec) => IndexPropertyValues::DenseI32(vec.iter()),
            Self::DenseF64(vec) => IndexPropertyValues::DenseF64(vec.iter()),
            Self::DenseElement(vec) => IndexPropertyValues::DenseElement(vec.iter()),
            Self::HoleyDenseI32(h) => {
                IndexPropertyValues::HoleyDenseI32(h.elements.iter(), h.count)
            }
            Self::HoleyDenseElement(h) => {
                IndexPropertyValues::HoleyDenseElement(h.elements.iter(), h.count)
            }
            Self::SparseElement(map) => IndexPropertyValues::SparseElement(map.values()),
            Self::SparseProperty(map) => IndexPropertyValues::SparseProperty(map.values()),
        }
    }
}

impl<'a> IntoIterator for &'a IndexedProperties {
    type IntoIter = IndexProperties<'a>;
    type Item = (u32, PropertyDescriptor);
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A [`PropertyMap`] contains all the properties of an object.
///
/// The property values are stored in different data structures based on keys.
#[derive(Default, Debug, Finalize)]
pub struct PropertyMap {
    /// Properties stored with integers as keys.
    pub(crate) indexed_properties: IndexedProperties,

    pub(crate) shape: Shape,
    pub(crate) storage: ObjectStorage,
}

// SAFETY: Traces `indexed_properties` (skipping GC-free numeric dense variants), `shape`, and `storage`.
unsafe impl Trace for PropertyMap {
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
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        unsafe {
            if !matches!(
                self.indexed_properties,
                IndexedProperties::DenseI32(_)
                    | IndexedProperties::DenseF64(_)
                    | IndexedProperties::HoleyDenseI32(_)
            ) {
                self.indexed_properties.trace(tracer);
            }
            self.shape.trace(tracer);
            self.storage.trace(tracer);
        }
    }

    #[inline(always)]
    unsafe fn trace_non_roots(&self) {
        unsafe {
            if !matches!(
                self.indexed_properties,
                IndexedProperties::DenseI32(_)
                    | IndexedProperties::DenseF64(_)
                    | IndexedProperties::HoleyDenseI32(_)
            ) {
                self.indexed_properties.trace_non_roots();
            }
            self.shape.trace_non_roots();
            self.storage.trace_non_roots();
        }
    }

    #[inline(always)]
    unsafe fn trace_non_roots_minor(&self) {
        unsafe {
            if !matches!(
                self.indexed_properties,
                IndexedProperties::DenseI32(_)
                    | IndexedProperties::DenseF64(_)
                    | IndexedProperties::HoleyDenseI32(_)
            ) {
                self.indexed_properties.trace_non_roots_minor();
            }
            self.shape.trace_non_roots_minor();
            self.storage.trace_non_roots_minor();
        }
    }

    #[inline(always)]
    fn run_finalizer(&self) {
        if !matches!(
            self.indexed_properties,
            IndexedProperties::DenseI32(_)
                | IndexedProperties::DenseF64(_)
                | IndexedProperties::HoleyDenseI32(_)
        ) {
            self.indexed_properties.run_finalizer();
        }
        self.shape.run_finalizer();
        self.storage.run_finalizer();
    }
}

impl PropertyMap {
    /// Create a new [`PropertyMap`].
    #[must_use]
    #[inline]
    pub fn new(shape: Shape, indexed_properties: IndexedProperties) -> Self {
        Self {
            indexed_properties,
            shape,
            storage: ObjectStorage::new(),
        }
    }

    /// Create a new [`PropertyMap`] with explicit pre-built storage.
    #[must_use]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn from_parts(
        shape: Shape,
        indexed_properties: IndexedProperties,
        storage: ObjectStorage,
    ) -> Self {
        Self {
            indexed_properties,
            shape,
            storage,
        }
    }

    /// Construct a [`PropertyMap`] with the given prototype with a unique [`Shape`].
    #[must_use]
    #[inline]
    pub fn from_prototype_unique_shape(prototype: JsPrototype) -> Self {
        Self {
            indexed_properties: IndexedProperties::default(),
            shape: UniqueShape::new(prototype, PropertyTableInner::default()).into(),
            storage: ObjectStorage::new(),
        }
    }

    /// Construct a [`PropertyMap`] with the given prototype with a shared shape [`Shape`].
    #[must_use]
    #[inline]
    pub fn from_prototype_with_shared_shape(
        root_shape: &RootShape,
        prototype: JsPrototype,
    ) -> Self {
        let shape = root_shape.shape().change_prototype_transition(prototype);
        Self {
            indexed_properties: IndexedProperties::default(),
            shape: shape.into(),
            storage: ObjectStorage::new(),
        }
    }

    /// Get the property with the given key from the [`PropertyMap`].
    #[must_use]
    pub fn get(&self, key: &PropertyKey) -> Option<PropertyDescriptor> {
        if let PropertyKey::Index(index) = key {
            return self.indexed_properties.get(index.get());
        }
        if let Some(slot) = self.shape.lookup(key) {
            return Some(self.get_storage(slot));
        }

        None
    }

    /// Get the property with the given key from the [`PropertyMap`].
    #[must_use]
    pub(crate) fn get_with_slot(
        &self,
        key: &PropertyKey,
        out_slot: &mut Slot,
    ) -> Option<PropertyDescriptor> {
        if let PropertyKey::Index(index) = key {
            return self.indexed_properties.get(index.get());
        }
        if let Some(slot) = self.shape.lookup(key) {
            out_slot.index = slot.index;

            // Remove all descriptor attributes, but keep inline caching bits.
            out_slot.attributes = (out_slot.attributes & SlotAttributes::INLINE_CACHE_BITS)
                | slot.attributes
                | SlotAttributes::FOUND;
            return Some(self.get_storage(slot));
        }

        None
    }

    /// Get the property with the given key from the [`PropertyMap`].
    #[must_use]
    pub(crate) fn get_storage(&self, Slot { index, attributes }: Slot) -> PropertyDescriptor {
        let index = index as usize;
        let mut builder = PropertyDescriptor::builder()
            .configurable(attributes.contains(SlotAttributes::CONFIGURABLE))
            .enumerable(attributes.contains(SlotAttributes::ENUMERABLE));
        if attributes.is_accessor_descriptor() {
            if attributes.has_get() {
                builder = builder.get(self.storage[index].clone());
            }
            if attributes.has_set() {
                builder = builder.set(self.storage[index + 1].clone());
            }
        } else {
            builder = builder.writable(attributes.contains(SlotAttributes::WRITABLE));
            builder = builder.value(self.storage[index].clone());
        }
        builder.build()
    }

    /// Insert the given property descriptor with the given key [`PropertyMap`].
    pub fn insert(&mut self, key: &PropertyKey, property: PropertyDescriptor) -> bool {
        let mut dummy_slot = Slot::new();
        self.insert_with_slot(key, property, &mut dummy_slot)
    }

    /// Insert the given property descriptor with the given key [`PropertyMap`].
    pub(crate) fn insert_with_slot(
        &mut self,
        key: &PropertyKey,
        property: PropertyDescriptor,
        out_slot: &mut Slot,
    ) -> bool {
        if let PropertyKey::Index(index) = key {
            return self.indexed_properties.insert(index.get(), property);
        }

        let attributes = property.to_slot_attributes();

        if let Some(slot) = self.shape.lookup(key) {
            let index = slot.index as usize;

            if slot.attributes != attributes {
                let key = TransitionKey {
                    property_key: key.clone(),
                    attributes,
                };
                let transition = self.shape.change_attributes_transition(key);
                self.shape = transition.shape;
                match transition.action {
                    ChangeTransitionAction::Nothing => {}
                    ChangeTransitionAction::Remove => {
                        self.storage.remove(slot.index as usize + 1);
                    }
                    ChangeTransitionAction::Insert => {
                        // insert after index which is (index + 1).
                        self.storage.insert(index, JsValue::undefined());
                    }
                }
            }

            if attributes.is_accessor_descriptor() {
                if attributes.has_get() {
                    self.storage[index] = property
                        .get()
                        .cloned()
                        .map(JsValue::new)
                        .unwrap_or_default();
                }
                if attributes.has_set() {
                    self.storage[index + 1] = property
                        .set()
                        .cloned()
                        .map(JsValue::new)
                        .unwrap_or_default();
                }
            } else {
                self.storage[index] = property.expect_value().clone();
            }
            out_slot.index = slot.index;
            out_slot.attributes =
                (out_slot.attributes & SlotAttributes::INLINE_CACHE_BITS) | attributes;
            return true;
        }

        self.insert_new_with_slot(key, property, out_slot);
        false
    }

    /// Inserts a non-index property known not to exist in `self.shape`, avoiding a second lookup.
    #[inline]
    pub(crate) fn insert_new_with_slot(
        &mut self,
        key: &PropertyKey,
        property: PropertyDescriptor,
        out_slot: &mut Slot,
    ) {
        let attributes = property.to_slot_attributes();
        let transition_key = TransitionKey {
            property_key: key.clone(),
            attributes,
        };
        self.shape = self.shape.insert_property_transition(transition_key);

        debug_assert_eq!(
            self.shape.lookup(key),
            Some(Slot {
                index: self.storage.len() as u32,
                attributes
            })
        );

        out_slot.index = self.storage.len() as u32;
        out_slot.attributes =
            (out_slot.attributes & SlotAttributes::INLINE_CACHE_BITS) | attributes;

        if attributes.is_accessor_descriptor() {
            self.storage.push(
                property
                    .get()
                    .cloned()
                    .map(JsValue::new)
                    .unwrap_or_default(),
            );
            self.storage.push(
                property
                    .set()
                    .cloned()
                    .map(JsValue::new)
                    .unwrap_or_default(),
            );
        } else {
            self.storage
                .push(property.value().cloned().unwrap_or_default());
        }
    }

    /// Remove the property with the given key from the [`PropertyMap`].
    pub fn remove(&mut self, key: &PropertyKey) -> bool {
        if let PropertyKey::Index(index) = key {
            return self.indexed_properties.remove(index.get());
        }
        if let Some(slot) = self.shape.lookup(key) {
            // shift all elements when removing.
            if slot.attributes.is_accessor_descriptor() {
                self.storage.remove(slot.index as usize + 1);
            }
            self.storage.remove(slot.index as usize);

            self.shape = self.shape.remove_property_transition(key);
            return true;
        }

        false
    }

    /// Overrides all the indexed properties, setting it to dense storage.
    pub(crate) fn override_indexed_properties(&mut self, properties: ThinVec<JsValue>) {
        self.indexed_properties = IndexedProperties::DenseElement(properties);
    }

    #[inline]
    pub(crate) fn get_dense_property(&self, index: u32) -> Option<JsValue> {
        let index = index as usize;
        match &self.indexed_properties {
            IndexedProperties::DenseI32(properties) => {
                properties.get(index).copied().map(JsValue::from)
            }
            IndexedProperties::DenseF64(properties) => {
                properties.get(index).copied().map(JsValue::from)
            }
            IndexedProperties::DenseElement(properties) => properties.get(index).cloned(),
            IndexedProperties::HoleyDenseI32(h) => {
                h.elements.get(index).copied().flatten().map(JsValue::from)
            }
            IndexedProperties::HoleyDenseElement(h) => {
                h.elements.get(index).and_then(Option::as_ref).cloned()
            }
            IndexedProperties::SparseProperty(_) | IndexedProperties::SparseElement(_) => None,
        }
    }

    /// Fast indexed read for both dense and sparse value-only storage.
    ///
    /// When `proto_has_no_indices` is `true`, missing elements (holes or out-of-bounds
    /// indices) resolve directly to `undefined` without walking the prototype chain.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn get_fast_indexed_property(
        &self,
        index: u32,
        proto_has_no_indices: bool,
    ) -> Option<JsValue> {
        let idx = index as usize;
        match &self.indexed_properties {
            IndexedProperties::DenseI32(properties) => match properties.get(idx) {
                Some(&v) => Some(JsValue::from(v)),
                None if proto_has_no_indices => Some(JsValue::undefined()),
                None => None,
            },
            IndexedProperties::DenseF64(properties) => match properties.get(idx) {
                Some(&v) => Some(JsValue::from(v)),
                None if proto_has_no_indices => Some(JsValue::undefined()),
                None => None,
            },
            IndexedProperties::DenseElement(properties) => match properties.get(idx) {
                Some(v) => Some(v.clone()),
                None if proto_has_no_indices => Some(JsValue::undefined()),
                None => None,
            },
            IndexedProperties::HoleyDenseI32(h) => match h.elements.get(idx) {
                Some(&Some(v)) => Some(JsValue::from(v)),
                _ if proto_has_no_indices => Some(JsValue::undefined()),
                _ => None,
            },
            IndexedProperties::HoleyDenseElement(h) => match h.elements.get(idx) {
                Some(Some(v)) => Some(v.clone()),
                _ if proto_has_no_indices => Some(JsValue::undefined()),
                _ => None,
            },
            IndexedProperties::SparseElement(map) => match map.get(&index) {
                Some(v) => Some(v.clone()),
                None if proto_has_no_indices => Some(JsValue::undefined()),
                None => None,
            },
            IndexedProperties::SparseProperty(_) => None,
        }
    }

    /// Fast-path `obj[index] = value` for an extensible ordinary non-Array object whose
    /// prototype chain has no indexed properties. Returns `false` when `SparseProperty`
    /// descriptors may enforce non-writable/accessor semantics and the caller must fall back
    /// to `ordinary_set`.
    #[inline]
    pub(crate) fn set_ordinary_indexed_value(&mut self, key: u32, value: &JsValue) -> bool {
        match &mut self.indexed_properties {
            IndexedProperties::HoleyDenseElement(h) if key < HOLEY_DENSE_ELEMENT_MAX_INDEX => {
                let idx = key as usize;
                if idx < h.elements.len() {
                    if h.elements[idx].replace(value.clone()).is_none() {
                        h.count += 1;
                    }
                    return true;
                }
                let new_len = idx + 1;
                h.elements.resize(new_len, None);
                h.elements[idx] = Some(value.clone());
                h.count += 1;
                true
            }
            IndexedProperties::SparseElement(map) => {
                map.insert(key, value.clone());
                true
            }
            IndexedProperties::SparseProperty(_) => false,
            IndexedProperties::DenseI32(vec)
                if vec.is_empty() && key > 0 && key < HOLEY_DENSE_ELEMENT_MAX_INDEX =>
            {
                let mut elements = vec![None; key as usize + 1];
                elements[key as usize] = Some(value.clone());
                self.indexed_properties =
                    IndexedProperties::HoleyDenseElement(Box::new(HoleyDenseElementData {
                        elements,
                        count: 1,
                    }));
                true
            }
            IndexedProperties::DenseI32(vec) if vec.is_empty() && key > 0 => {
                let mut map = FxHashMap::default();
                map.insert(key, value.clone());
                self.indexed_properties = IndexedProperties::SparseElement(Box::new(map));
                true
            }
            _ => {
                self.indexed_properties.insert(
                    key,
                    PropertyDescriptorBuilder::new()
                        .value(value.clone())
                        .writable(true)
                        .enumerable(true)
                        .configurable(true)
                        .build(),
                );
                true
            }
        }
    }

    #[inline]
    pub(crate) fn set_dense_property(&mut self, index: u32, value: &JsValue) -> bool {
        let index = index as usize;

        match &mut self.indexed_properties {
            IndexedProperties::DenseF64(properties) => {
                let Some(element) = properties.get_mut(index) else {
                    return false;
                };

                let Some(num) = value.as_number_cheap() else {
                    let mut properties = properties
                        .iter()
                        .copied()
                        .map(JsValue::from)
                        .collect::<ThinVec<_>>();
                    properties[index] = value.clone();
                    self.indexed_properties = IndexedProperties::DenseElement(properties);
                    return true;
                };

                *element = num;
                true
            }
            IndexedProperties::DenseI32(properties) => {
                let Some(element) = properties.get_mut(index) else {
                    return false;
                };
                if let Some(n) = value.as_i32() {
                    *element = n;
                    return true;
                }

                // If it can fit in a i32 and the truncated version is
                // equal to the original then it is an integer.
                let is_rational_integer = |n: f64| n.to_bits() == f64::from(n as i32).to_bits();

                let value = match value.variant() {
                    JsVariant::Integer32(n) => n,
                    JsVariant::Float64(n) if is_rational_integer(n) => n as i32,
                    JsVariant::Float64(value) => {
                        let mut properties = properties
                            .iter()
                            .copied()
                            .map(f64::from)
                            .collect::<ThinVec<_>>();
                        properties[index] = value;
                        self.indexed_properties = IndexedProperties::DenseF64(properties);

                        return true;
                    }
                    _ => {
                        let mut properties = properties
                            .iter()
                            .copied()
                            .map(JsValue::from)
                            .collect::<ThinVec<_>>();
                        properties[index] = value.clone();
                        self.indexed_properties = IndexedProperties::DenseElement(properties);

                        return true;
                    }
                };

                *element = value;
                true
            }
            IndexedProperties::DenseElement(properties) => {
                let Some(element) = properties.get_mut(index) else {
                    return false;
                };
                *element = value.clone();
                true
            }
            IndexedProperties::HoleyDenseI32(h) => {
                let Some(slot @ Some(_)) = h.elements.get_mut(index) else {
                    return false;
                };
                let Some(n) = value.as_i32() else {
                    return false;
                };
                *slot = Some(n);
                true
            }
            IndexedProperties::HoleyDenseElement(h) => {
                let Some(slot @ Some(_)) = h.elements.get_mut(index) else {
                    return false;
                };
                *slot = Some(value.clone());
                true
            }
            IndexedProperties::SparseProperty(_) | IndexedProperties::SparseElement(_) => false,
        }
    }

    /// Returns the vec of dense indexed properties if they exist.
    pub(crate) fn to_dense_indexed_properties(&self) -> Option<ThinVec<JsValue>> {
        match &self.indexed_properties {
            IndexedProperties::DenseI32(properties) => {
                Some(properties.iter().copied().map(JsValue::from).collect())
            }
            IndexedProperties::DenseF64(properties) => {
                Some(properties.iter().copied().map(JsValue::from).collect())
            }
            IndexedProperties::DenseElement(properties) => Some(properties.clone()),
            IndexedProperties::HoleyDenseI32(_)
            | IndexedProperties::HoleyDenseElement(_)
            | IndexedProperties::SparseProperty(_)
            | IndexedProperties::SparseElement(_) => None,
        }
    }

    /// Returns the vec of dense indexed properties if they exist.
    pub(crate) fn dense_indexed_properties_mut(&mut self) -> Option<&mut ThinVec<JsValue>> {
        if let IndexedProperties::DenseElement(properties) = &mut self.indexed_properties {
            Some(properties)
        } else {
            None
        }
    }

    /// An iterator visiting all indexed key-value pairs in arbitrary order. The iterator element type is `(&'a u32, &'a Property)`.
    ///
    /// This iterator does not recurse down the prototype chain.
    #[inline]
    #[must_use]
    pub fn index_properties(&self) -> IndexProperties<'_> {
        self.indexed_properties.iter()
    }

    /// An iterator visiting all index keys in arbitrary order. The iterator element type is `&'a u32`.
    ///
    /// This iterator does not recurse down the prototype chain.
    #[inline]
    #[must_use]
    pub fn index_property_keys(&self) -> IndexPropertyKeys<'_> {
        self.indexed_properties.keys()
    }

    /// An iterator visiting all index values in arbitrary order. The iterator element type is `&'a Property`.
    ///
    /// This iterator does not recurse down the prototype chain.
    #[inline]
    #[must_use]
    pub fn index_property_values(&self) -> IndexPropertyValues<'_> {
        self.indexed_properties.values()
    }

    /// Returns `true` if the given key is contained in the [`PropertyMap`].
    #[inline]
    #[must_use]
    pub fn contains_key(&self, key: &PropertyKey) -> bool {
        if let PropertyKey::Index(index) = key {
            return self.indexed_properties.contains_key(index.get());
        }
        if self.shape.lookup(key).is_some() {
            return true;
        }

        false
    }

    /// Visits every own enumerable string data property in insertion order without
    /// allocating `PropertyDescriptor`s. Returns `false` if any own enumerable string
    /// property is an accessor or if `f` returns `false`.
    #[inline]
    pub fn for_each_enumerable_string_data(
        &self,
        mut f: impl FnMut(&crate::JsString, &JsValue) -> bool,
    ) -> bool {
        let mut ok = true;
        self.shape.for_each_property(|key, slot| {
            if let PropertyKey::String(s) = key
                && slot.attributes.contains(SlotAttributes::ENUMERABLE)
            {
                if slot.attributes.is_accessor_descriptor() {
                    ok = false;
                    return false;
                }
                let val = &self.storage[slot.index as usize];
                if !f(s, val) {
                    ok = false;
                    return false;
                }
            }
            true
        });
        ok
    }

    /// Visits every own enumerable indexed data property in ascending `u32` order.
    /// Returns `false` if any own enumerable indexed property is an accessor or if `f` returns `false`.
    pub fn for_each_enumerable_index_data(&self, mut f: impl FnMut(u32, &JsValue) -> bool) -> bool {
        match &self.indexed_properties {
            IndexedProperties::DenseI32(vec) => {
                for (i, &n) in vec.iter().enumerate() {
                    let v = JsValue::from(n);
                    if !f(i as u32, &v) {
                        return false;
                    }
                }
                true
            }
            IndexedProperties::DenseF64(vec) => {
                for (i, &n) in vec.iter().enumerate() {
                    let v = JsValue::from(n);
                    if !f(i as u32, &v) {
                        return false;
                    }
                }
                true
            }
            IndexedProperties::DenseElement(vec) => {
                for (i, v) in vec.iter().enumerate() {
                    if !f(i as u32, v) {
                        return false;
                    }
                }
                true
            }
            IndexedProperties::HoleyDenseI32(h) => {
                for (i, opt) in h.elements.iter().enumerate() {
                    if let Some(n) = opt {
                        let v = JsValue::from(*n);
                        if !f(i as u32, &v) {
                            return false;
                        }
                    }
                }
                true
            }
            IndexedProperties::HoleyDenseElement(h) => {
                for (i, opt) in h.elements.iter().enumerate() {
                    if let Some(v) = opt
                        && !f(i as u32, v)
                    {
                        return false;
                    }
                }
                true
            }
            IndexedProperties::SparseElement(map) => {
                let mut keys: Vec<u32> = map.keys().copied().collect();
                keys.sort_unstable();
                for k in keys {
                    if !f(k, &map[&k]) {
                        return false;
                    }
                }
                true
            }
            IndexedProperties::SparseProperty(map) => {
                let mut keys: Vec<u32> = map.keys().copied().collect();
                keys.sort_unstable();
                for k in keys {
                    let desc = &map[&k];
                    if !desc.enumerable().unwrap_or(false) {
                        continue;
                    }
                    if !desc.is_data_descriptor() {
                        return false;
                    }
                    let v = desc.value().cloned().unwrap_or_default();
                    if !f(k, &v) {
                        return false;
                    }
                }
                true
            }
        }
    }

    /// Inserts or overwrites a writable, enumerable, configurable own data property.
    #[inline]
    pub fn insert_ordinary_data(&mut self, key: PropertyKey, value: JsValue) {
        if let PropertyKey::Index(index) = key {
            self.set_ordinary_indexed_value(index.get(), &value);
            return;
        }
        let attrs =
            SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE;
        if let Some(slot) = self.shape.lookup(&key) {
            if slot.attributes == attrs {
                self.storage[slot.index as usize] = value;
                return;
            }
            self.insert(
                &key,
                PropertyDescriptorBuilder::new()
                    .value(value)
                    .writable(true)
                    .enumerable(true)
                    .configurable(true)
                    .build(),
            );
            return;
        }
        self.shape = self.shape.insert_property_transition(TransitionKey {
            property_key: key,
            attributes: attrs,
        });
        self.storage.push(value);
    }

    /// Populates contiguous dense indexed elements and sets the `"length"` slot (`storage[0]`)
    /// on a freshly created default-shape `Array`.
    #[inline]
    pub fn set_dense_array_elements(&mut self, elements: Vec<JsValue>, len: u32) {
        let mut tv = ThinVec::with_capacity(elements.len());
        tv.extend(elements);
        self.indexed_properties = IndexedProperties::DenseElement(tv);
        if !self.storage.is_empty() {
            self.storage[0] = JsValue::from(len);
        }
    }
}

/// An iterator over the indexed property entries of an `Object`.
#[derive(Debug, Clone)]
pub enum IndexProperties<'a> {
    /// An iterator over dense i32, Vec backed indexed property entries of an `Object`.
    DenseI32(std::iter::Enumerate<std::slice::Iter<'a, i32>>),

    /// An iterator over dense f64, Vec backed indexed property entries of an `Object`.
    DenseF64(std::iter::Enumerate<std::slice::Iter<'a, f64>>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseElement(std::iter::Enumerate<std::slice::Iter<'a, JsValue>>),

    /// An iterator over hole-aware dense `i32` indexed property entries of an `Object`.
    HoleyDenseI32(
        std::iter::Enumerate<std::slice::Iter<'a, Option<i32>>>,
        usize,
    ),

    /// An iterator over hole-aware dense `JsValue` indexed property entries of an `Object`.
    HoleyDenseElement(
        std::iter::Enumerate<std::slice::Iter<'a, Option<JsValue>>>,
        usize,
    ),

    /// An iterator over sparse, `HashMap` backed indexed property entries storing raw values.
    SparseElement(hash_map::Iter<'a, u32, JsValue>),

    /// An iterator over sparse, `HashMap` backed indexed property entries storing descriptors.
    SparseProperty(hash_map::Iter<'a, u32, PropertyDescriptor>),
}

impl Iterator for IndexProperties<'_> {
    type Item = (u32, PropertyDescriptor);

    fn next(&mut self) -> Option<Self::Item> {
        let (index, value) = match self {
            Self::DenseI32(vec) => vec
                .next()
                .map(|(index, value)| (index, JsValue::from(*value)))?,
            Self::DenseF64(vec) => vec
                .next()
                .map(|(index, value)| (index, JsValue::from(*value)))?,
            Self::DenseElement(vec) => vec.next().map(|(index, value)| (index, value.clone()))?,
            Self::HoleyDenseI32(iter, remaining) => {
                for (index, val) in iter.by_ref() {
                    if let Some(n) = *val {
                        *remaining = remaining.saturating_sub(1);
                        return Some((
                            index as u32,
                            PropertyDescriptorBuilder::new()
                                .writable(true)
                                .configurable(true)
                                .enumerable(true)
                                .value(JsValue::from(n))
                                .build(),
                        ));
                    }
                }
                return None;
            }
            Self::HoleyDenseElement(iter, remaining) => {
                for (index, val) in iter.by_ref() {
                    if let Some(v) = val {
                        *remaining = remaining.saturating_sub(1);
                        return Some((
                            index as u32,
                            PropertyDescriptorBuilder::new()
                                .writable(true)
                                .configurable(true)
                                .enumerable(true)
                                .value(v.clone())
                                .build(),
                        ));
                    }
                }
                return None;
            }
            Self::SparseProperty(map) => {
                return map.next().map(|(index, value)| (*index, value.clone()));
            }
            Self::SparseElement(map) => map
                .next()
                .map(|(index, value)| (*index as usize, value.clone()))?,
        };

        Some((
            index as u32,
            PropertyDescriptorBuilder::new()
                .writable(true)
                .configurable(true)
                .enumerable(true)
                .value(value.clone())
                .build(),
        ))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::DenseI32(vec) => vec.size_hint(),
            Self::DenseF64(vec) => vec.size_hint(),
            Self::DenseElement(vec) => vec.size_hint(),
            Self::HoleyDenseI32(_, remaining) | Self::HoleyDenseElement(_, remaining) => {
                (*remaining, Some(*remaining))
            }
            Self::SparseProperty(map) => map.size_hint(),
            Self::SparseElement(map) => map.size_hint(),
        }
    }
}

impl ExactSizeIterator for IndexProperties<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::DenseI32(vec) => vec.len(),
            Self::DenseF64(vec) => vec.len(),
            Self::DenseElement(vec) => vec.len(),
            Self::HoleyDenseI32(_, remaining) | Self::HoleyDenseElement(_, remaining) => *remaining,
            Self::SparseProperty(map) => map.len(),
            Self::SparseElement(map) => map.len(),
        }
    }
}

impl FusedIterator for IndexProperties<'_> {}

/// An iterator over the index keys (`u32`) of an `Object`.
#[derive(Debug, Clone)]
pub enum IndexPropertyKeys<'a> {
    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    Dense(std::ops::Range<u32>),

    /// An iterator over hole-aware dense `i32` indexed keys.
    HoleyDenseI32(
        std::iter::Enumerate<std::slice::Iter<'a, Option<i32>>>,
        usize,
    ),

    /// An iterator over hole-aware dense `JsValue` indexed keys.
    HoleyDenseElement(
        std::iter::Enumerate<std::slice::Iter<'a, Option<JsValue>>>,
        usize,
    ),

    /// An iterator over sparse, `HashMap` backed indexed property entries of an `Object`.
    SparseProperty(hash_map::Keys<'a, u32, PropertyDescriptor>),

    /// An iterator over sparse, `HashMap` backed indexed property entries storing values.
    SparseElement(hash_map::Keys<'a, u32, JsValue>),
}

impl Iterator for IndexPropertyKeys<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Dense(vec) => vec.next(),
            Self::HoleyDenseI32(iter, remaining) => {
                for (index, val) in iter.by_ref() {
                    if val.is_some() {
                        *remaining = remaining.saturating_sub(1);
                        return Some(index as u32);
                    }
                }
                None
            }
            Self::HoleyDenseElement(iter, remaining) => {
                for (index, val) in iter.by_ref() {
                    if val.is_some() {
                        *remaining = remaining.saturating_sub(1);
                        return Some(index as u32);
                    }
                }
                None
            }
            Self::SparseProperty(map) => map.next().copied(),
            Self::SparseElement(map) => map.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Dense(vec) => vec.size_hint(),
            Self::HoleyDenseI32(_, remaining) | Self::HoleyDenseElement(_, remaining) => {
                (*remaining, Some(*remaining))
            }
            Self::SparseProperty(map) => map.size_hint(),
            Self::SparseElement(map) => map.size_hint(),
        }
    }
}

impl ExactSizeIterator for IndexPropertyKeys<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Dense(vec) => vec.len(),
            Self::HoleyDenseI32(_, remaining) | Self::HoleyDenseElement(_, remaining) => *remaining,
            Self::SparseProperty(map) => map.len(),
            Self::SparseElement(map) => map.len(),
        }
    }
}

impl FusedIterator for IndexPropertyKeys<'_> {}

/// An iterator over the index values (`Property`) of an `Object`.
#[derive(Debug, Clone)]
#[allow(variant_size_differences)]
pub enum IndexPropertyValues<'a> {
    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseI32(std::slice::Iter<'a, i32>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseF64(std::slice::Iter<'a, f64>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseElement(std::slice::Iter<'a, JsValue>),

    /// An iterator over hole-aware dense `i32` indexed values.
    HoleyDenseI32(std::slice::Iter<'a, Option<i32>>, usize),

    /// An iterator over hole-aware dense `JsValue` indexed values.
    HoleyDenseElement(std::slice::Iter<'a, Option<JsValue>>, usize),

    /// An iterator over sparse, `HashMap` backed indexed property entries of an `Object`.
    SparseProperty(hash_map::Values<'a, u32, PropertyDescriptor>),

    /// An iterator over sparse, `HashMap` backed indexed property entries storing values.
    SparseElement(hash_map::Values<'a, u32, JsValue>),
}

impl Iterator for IndexPropertyValues<'_> {
    type Item = PropertyDescriptor;

    fn next(&mut self) -> Option<Self::Item> {
        let value = match self {
            Self::DenseI32(vec) => vec.next().copied()?.into(),
            Self::DenseF64(vec) => vec.next().copied()?.into(),
            Self::DenseElement(vec) => vec.next().cloned()?,
            Self::HoleyDenseI32(iter, remaining) => {
                for val in iter.by_ref() {
                    if let Some(n) = *val {
                        *remaining = remaining.saturating_sub(1);
                        return Some(
                            PropertyDescriptorBuilder::new()
                                .writable(true)
                                .configurable(true)
                                .enumerable(true)
                                .value(JsValue::from(n))
                                .build(),
                        );
                    }
                }
                return None;
            }
            Self::HoleyDenseElement(iter, remaining) => {
                for val in iter.by_ref() {
                    if let Some(v) = val {
                        *remaining = remaining.saturating_sub(1);
                        return Some(
                            PropertyDescriptorBuilder::new()
                                .writable(true)
                                .configurable(true)
                                .enumerable(true)
                                .value(v.clone())
                                .build(),
                        );
                    }
                }
                return None;
            }
            Self::SparseProperty(map) => return map.next().cloned(),
            Self::SparseElement(map) => map.next().cloned()?,
        };

        Some(
            PropertyDescriptorBuilder::new()
                .writable(true)
                .configurable(true)
                .enumerable(true)
                .value(value)
                .build(),
        )
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::DenseI32(vec) => vec.size_hint(),
            Self::DenseF64(vec) => vec.size_hint(),
            Self::DenseElement(vec) => vec.size_hint(),
            Self::HoleyDenseI32(_, remaining) | Self::HoleyDenseElement(_, remaining) => {
                (*remaining, Some(*remaining))
            }
            Self::SparseProperty(map) => map.size_hint(),
            Self::SparseElement(map) => map.size_hint(),
        }
    }
}

impl ExactSizeIterator for IndexPropertyValues<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::DenseI32(vec) => vec.len(),
            Self::DenseF64(vec) => vec.len(),
            Self::DenseElement(vec) => vec.len(),
            Self::HoleyDenseI32(_, remaining) | Self::HoleyDenseElement(_, remaining) => *remaining,
            Self::SparseProperty(map) => map.len(),
            Self::SparseElement(map) => map.len(),
        }
    }
}
