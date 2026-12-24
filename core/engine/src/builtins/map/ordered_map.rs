//! Implements a map type that preserves insertion order.

use crate::{JsData, JsValue, JsVariant, object::JsObject};
use boa_gc::{ExternalBytes, Finalize, Trace, custom_trace};
use hashbrown::{HashTable, hash_table::Entry};
use rustc_hash::FxHasher;
use std::{
    fmt::Debug,
    hash::{Hash, Hasher},
};

#[inline(always)]
fn hash_i32(integer: i32) -> u64 {
    // Keep low bits cache-local for sequential integer keys while mixing the
    // upper 32 bits (used by SwissTable's top-7-bit SIMD `h2` control tag)
    // with the golden-ratio multiplier, and folding high bits down to break
    // up large power-of-two strides.
    let u = u64::from(integer.cast_unsigned());
    let h2 = u.wrapping_mul(0x9e37_79b9_7f4a_7c15) & !0xffff_ffffu64;
    let h1 = (u ^ (u >> 16) ^ (u >> 24)) & 0xffff_ffffu64;
    h2 | h1
}

/// Computes a fast 64-bit hash for `JsValue` consistent with `SameValueZero`.
///
/// Fast-paths `i32` values in two instructions without converting to `f64`, while
/// ensuring `Float64` values that represent exact `i32`s (including `-0.0` == `0`),
/// as well as all `NaN` bit patterns, hash identically to their `SameValueZero` equivalents.
#[inline(always)]
pub(crate) fn hash_js_value(value: &JsValue) -> u64 {
    if let Some(integer) = value.as_i32() {
        return hash_i32(integer);
    }
    hash_js_value_slow(value)
}

#[cold]
#[inline(never)]
fn hash_js_value_slow(value: &JsValue) -> u64 {
    match value.variant() {
        JsVariant::Integer32(integer) => hash_i32(integer),
        JsVariant::Float64(rational) => {
            let f = if rational == 0.0 { 0.0 } else { rational };
            let as_i32 = f as i32;
            if f64::from(as_i32) == f {
                return hash_i32(as_i32);
            }
            let bits = if f.is_nan() {
                f64::NAN.to_bits()
            } else {
                f.to_bits()
            };
            let p = (bits ^ (bits >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            p ^ (p >> 32)
        }
        JsVariant::Undefined => 0x243f_6a88_85a3_08d3,
        JsVariant::Null => 0x1319_8a2e_0370_7344,
        JsVariant::Boolean(b) => {
            if b {
                0xa409_3822_299f_31d0
            } else {
                0x082e_fa98_ec4e_6c89
            }
        }
        JsVariant::String(string) => {
            let mut hasher = FxHasher::default();
            string.hash(&mut hasher);
            let h = hasher.finish();
            h ^ (h >> 32)
        }
        JsVariant::BigInt(bigint) => {
            let mut hasher = FxHasher::default();
            bigint.hash(&mut hasher);
            let h = hasher.finish();
            h ^ (h >> 32)
        }
        JsVariant::Symbol(symbol) => {
            let mut hasher = FxHasher::default();
            Hash::hash(&symbol, &mut hasher);
            let h = hasher.finish();
            h ^ (h >> 32)
        }
        JsVariant::Object(object) => {
            let mut hasher = FxHasher::default();
            object.hash(&mut hasher);
            let h = hasher.finish();
            h ^ (h >> 32)
        }
    }
}

#[inline]
fn bit_is_deleted(deleted: &[u64], index: usize) -> bool {
    if deleted.is_empty() {
        return false;
    }
    let word = index >> 6;
    word < deleted.len() && ((deleted[word] >> (index & 63)) & 1) != 0
}

/// An insertion-order-preserving map backed by a compact 16-byte-bucket SwissTable
/// (`hashbrown::HashTable<(JsValue, V)>`) and an insertion-order key vector.
#[derive(Finalize, JsData)]
pub struct OrderedMap<V> {
    table: HashTable<(JsValue, V)>,
    /// Keys in insertion order. Deleted slots are marked in `deleted` and
    /// cleared to `JsValue::undefined()` so removed keys are not retained by GC.
    order: Vec<JsValue>,
    /// Bitset of deleted indices in `order`; stays empty until `remove` is called.
    deleted: Vec<u64>,
    /// Lazily populated `(hash, order_idx)` index built on the first `remove` of a large
    /// map (> 64 entries) to keep deletions O(1) without bloating `table` buckets.
    order_indices: Option<HashTable<(u64, usize)>>,
    lock: u32,
    empty_count: usize,
    external_bytes: ExternalBytes,
}

impl<V: Clone> Clone for OrderedMap<V> {
    fn clone(&self) -> Self {
        let mut cloned = Self {
            table: self.table.clone(),
            order: self.order.clone(),
            deleted: self.deleted.clone(),
            order_indices: None,
            lock: 0,
            empty_count: self.empty_count,
            external_bytes: ExternalBytes::default(),
        };
        cloned.sync_external_bytes();
        cloned
    }
}

unsafe impl<V: Trace> Trace for OrderedMap<V> {
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        V::has_custom_finalizer()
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
        Self::has_custom_finalizer()
    }
    #[inline]
    fn value_needs_finalize(&self) -> bool {
        true
    }

    custom_trace!(this, mark, {
        for (key, value) in &this.table {
            mark(key);
            mark(value);
        }
        for key in &this.order {
            mark(key);
        }
    });
}

impl<V: Debug> Debug for OrderedMap<V> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        formatter.debug_map().entries(self.iter()).finish()
    }
}

impl<V> Default for OrderedMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> OrderedMap<V> {
    /// Creates a new empty `OrderedMap`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            table: HashTable::new(),
            order: Vec::new(),
            deleted: Vec::new(),
            order_indices: None,
            lock: 0,
            empty_count: 0,
            external_bytes: ExternalBytes::default(),
        }
    }

    /// Creates a new empty `OrderedMap` with the specified capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let mut map = Self {
            table: HashTable::with_capacity(capacity),
            order: Vec::with_capacity(capacity),
            deleted: Vec::new(),
            order_indices: None,
            lock: 0,
            empty_count: 0,
            external_bytes: ExternalBytes::default(),
        };
        map.sync_external_bytes();
        map
    }

    #[cold]
    fn sync_external_bytes(&mut self) {
        let bytes = self.table.allocation_size()
            + self.order.capacity() * size_of::<JsValue>()
            + self.deleted.capacity() * size_of::<u64>()
            + self
                .order_indices
                .as_ref()
                .map_or(0, HashTable::allocation_size);
        self.external_bytes.set(bytes);
    }

    #[inline]
    fn is_deleted(&self, index: usize) -> bool {
        bit_is_deleted(&self.deleted, index)
    }

    #[inline]
    fn mark_deleted(&mut self, index: usize) {
        let word = index >> 6;
        if word >= self.deleted.len() {
            self.deleted.resize(word + 1, 0);
        }
        self.deleted[word] |= 1u64 << (index & 63);
    }

    fn compact(&mut self) {
        if self.empty_count == 0 {
            return;
        }
        if self.table.is_empty() {
            self.order.clear();
            self.deleted.clear();
            self.order_indices = None;
            self.empty_count = 0;
            return;
        }
        let mut write_idx = 0usize;
        for read_idx in 0..self.order.len() {
            if self.is_deleted(read_idx) {
                continue;
            }
            let key = std::mem::replace(&mut self.order[read_idx], JsValue::undefined());
            self.order[write_idx] = key;
            write_idx += 1;
        }
        self.order.truncate(write_idx);
        self.deleted.clear();
        self.order_indices = None;
        self.empty_count = 0;
    }

    fn find_and_remove_order_index(&mut self, key: &JsValue, hash: u64) -> Option<usize> {
        if let Some(oi) = &mut self.order_indices {
            let order = &self.order;
            let deleted = &self.deleted;
            if let Ok(occ) = oi.find_entry(hash, |&(_, idx)| {
                !bit_is_deleted(deleted, idx) && order[idx] == *key
            }) {
                let ((_, idx), _) = occ.remove();
                return Some(idx);
            }
            return None;
        }
        if self.order.len() <= 64 {
            for idx in 0..self.order.len() {
                if !self.is_deleted(idx) && self.order[idx] == *key {
                    return Some(idx);
                }
            }
            return None;
        }
        // Build the lazy side-index once for large maps so subsequent deletes are O(1).
        let mut oi = HashTable::with_capacity(self.table.len() + 1);
        let mut found = None;
        for idx in 0..self.order.len() {
            if self.is_deleted(idx) {
                continue;
            }
            if found.is_none() && self.order[idx] == *key {
                found = Some(idx);
            } else {
                let h = hash_js_value(&self.order[idx]);
                oi.insert_unique(h, (h, idx), |&(eh, _)| eh);
            }
        }
        self.order_indices = Some(oi);
        found
    }

    /// Return the number of key-value pairs in the map, including empty values.
    ///
    /// Computes in **O(1)** time.
    #[inline]
    #[must_use]
    pub fn full_len(&self) -> usize {
        self.order.len()
    }

    /// Gets the number of key-value pairs in the map, not including empty values.
    ///
    /// Computes in **O(1)** time.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Returns true if the map contains no elements.
    ///
    /// Computes in **O(1)** time.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Insert a key-value pair in the map.
    ///
    /// If an equivalent key already exists in the map: the key remains and
    /// retains in its place in the order, its corresponding value is updated
    /// with `value` and the older value is returned inside `Some(_)`.
    ///
    /// If no equivalent key existed in the map: the new key-value pair is
    /// inserted, last in order, and `None` is returned.
    ///
    /// Computes in **O(1)** time (amortized average).
    #[inline]
    pub fn insert(&mut self, key: JsValue, value: V) -> Option<V> {
        let hash = hash_js_value(&key);
        let old_order_cap = self.order.capacity();
        let old_table_cap = self.table.capacity();
        let res = match self
            .table
            .entry(hash, |e| e.0 == key, |e| hash_js_value(&e.0))
        {
            Entry::Occupied(mut occ) => Some(std::mem::replace(&mut occ.get_mut().1, value)),
            Entry::Vacant(vac) => {
                let order_idx = self.order.len();
                self.order.push(key.clone());
                if let Some(oi) = &mut self.order_indices {
                    oi.insert_unique(hash, (hash, order_idx), |&(h, _)| h);
                }
                vac.insert((key, value));
                None
            }
        };
        if self.order.capacity() != old_order_cap || self.table.capacity() != old_table_cap {
            self.sync_external_bytes();
        }
        res
    }

    /// Remove the key-value pair equivalent to `key` and return its value.
    ///
    /// Return `None` if `key` is not in map.
    ///
    /// Computes in **O(1)** time (amortized average).
    pub fn remove(&mut self, key: &JsValue) -> Option<V> {
        let hash = hash_js_value(key);
        let Ok(occ) = self.table.find_entry(hash, |e| e.0 == *key) else {
            return None;
        };
        let ((_, value), _) = occ.remove();
        if let Some(order_idx) = self.find_and_remove_order_index(key, hash) {
            self.order[order_idx] = JsValue::undefined();
            self.mark_deleted(order_idx);
            self.empty_count += 1;
            if self.lock == 0
                && (self.table.is_empty()
                    || (self.empty_count >= 16 && self.empty_count * 2 >= self.order.len()))
            {
                self.compact();
            }
        }
        Some(value)
    }

    /// Removes all elements from the map and resets the counter of
    /// empty entries.
    pub fn clear(&mut self) {
        self.table.clear();
        self.table.shrink_to(0, |e| hash_js_value(&e.0));
        self.order.clear();
        self.order.shrink_to_fit();
        self.deleted.clear();
        self.deleted.shrink_to_fit();
        self.order_indices = None;
        self.empty_count = 0;
        self.sync_external_bytes();
    }

    /// Return a reference to the value stored for `key`, if it is present,
    /// else `None`.
    ///
    /// Computes in **O(1)** time (average).
    #[inline]
    pub fn get(&self, key: &JsValue) -> Option<&V> {
        let hash = hash_js_value(key);
        self.table.find(hash, |e| e.0 == *key).map(|e| &e.1)
    }

    /// Get a key-value pair by index.
    ///
    /// Valid indices are `0 <= index < self.full_len()`.
    ///
    /// Computes in **O(1)** time (average).
    #[inline]
    #[must_use]
    pub fn get_index(&self, index: usize) -> Option<(&JsValue, &V)> {
        if index >= self.order.len() || self.is_deleted(index) {
            return None;
        }
        let key = &self.order[index];
        let hash = hash_js_value(key);
        self.table.find(hash, |e| e.0 == *key).map(|e| (&e.0, &e.1))
    }

    /// Return an iterator over the key-value pairs of the map, in their order.
    pub fn iter(&self) -> impl Iterator<Item = (&JsValue, &V)> {
        (0..self.order.len()).filter_map(|idx| self.get_index(idx))
    }

    /// Return `true` if an equivalent to `key` exists in the map.
    ///
    /// Computes in **O(1)** time (average).
    #[inline]
    #[must_use]
    pub fn contains_key(&self, key: &JsValue) -> bool {
        let hash = hash_js_value(key);
        self.table.find(hash, |e| e.0 == *key).is_some()
    }

    /// Increases the lock counter.
    ///
    /// This allows objects to be removed from the map during iteration without affecting the indexes until the iteration has completed.
    pub(crate) fn lock(&mut self) {
        self.lock += 1;
    }

    /// Decreases the lock counter and, if 0, removes all empty entries.
    pub(crate) fn unlock(&mut self) {
        self.lock -= 1;
        if self.lock == 0 {
            self.compact();
        }
    }
}

pub(crate) struct MapLock<'a, V: Trace + 'static>(&'a JsObject<OrderedMap<V>>);

impl<'a, V: Trace + 'static> MapLock<'a, V> {
    pub(crate) fn new(js_object: &'a JsObject<OrderedMap<V>>) -> Self {
        js_object.borrow_mut().data_mut().lock();
        Self(js_object)
    }
}

impl<V: Trace + 'static> Drop for MapLock<'_, V> {
    fn drop(&mut self) {
        self.0.borrow_mut().data_mut().unlock();
    }
}
