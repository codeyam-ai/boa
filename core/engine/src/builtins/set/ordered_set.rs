//! Implements a set type that preserves insertion order.

use crate::{JsData, JsValue, builtins::map::ordered_map::hash_js_value, object::JsObject};
use boa_gc::{ExternalBytes, Finalize, Trace, custom_trace};
use hashbrown::{HashTable, hash_table::Entry};
use std::fmt::Debug;

#[inline]
fn bit_is_deleted(deleted: &[u64], index: usize) -> bool {
    if deleted.is_empty() {
        return false;
    }
    let word = index >> 6;
    word < deleted.len() && ((deleted[word] >> (index & 63)) & 1) != 0
}

/// An insertion-order-preserving set backed by a compact 8-byte-bucket SwissTable
/// (`hashbrown::HashTable<JsValue>`) and an insertion-order value vector.
#[derive(Finalize, JsData)]
pub struct OrderedSet {
    table: HashTable<JsValue>,
    /// Values in insertion order. Deleted slots are marked in `deleted` and
    /// cleared to `JsValue::undefined()` so removed values are not retained by GC.
    order: Vec<JsValue>,
    /// Bitset of deleted indices in `order`; stays empty until `delete` is called.
    deleted: Vec<u64>,
    /// Lazily populated `(hash, order_idx)` index built on the first `delete` of a large
    /// set (> 64 entries) to keep deletions O(1) without bloating `table` buckets.
    order_indices: Option<HashTable<(u64, usize)>>,
    lock: u32,
    empty_count: usize,
    external_bytes: ExternalBytes,
}

impl Default for OrderedSet {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for OrderedSet {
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

unsafe impl Trace for OrderedSet {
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

    custom_trace!(this, mark, {
        for value in &this.table {
            mark(value);
        }
        for value in &this.order {
            mark(value);
        }
    });
}

impl Debug for OrderedSet {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        formatter.debug_set().entries(self.iter()).finish()
    }
}

impl OrderedSet {
    /// Creates a new empty `OrderedSet`.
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

    /// Creates a new empty `OrderedSet` with the specified capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let mut set = Self {
            table: HashTable::with_capacity(capacity),
            order: Vec::with_capacity(capacity),
            deleted: Vec::new(),
            order_indices: None,
            lock: 0,
            empty_count: 0,
            external_bytes: ExternalBytes::default(),
        };
        set.sync_external_bytes();
        set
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
            let value = std::mem::replace(&mut self.order[read_idx], JsValue::undefined());
            self.order[write_idx] = value;
            write_idx += 1;
        }
        self.order.truncate(write_idx);
        self.deleted.clear();
        self.order_indices = None;
        self.empty_count = 0;
    }

    fn find_and_remove_order_index(&mut self, value: &JsValue, hash: u64) -> Option<usize> {
        if let Some(oi) = &mut self.order_indices {
            let order = &self.order;
            let deleted = &self.deleted;
            if let Ok(occ) = oi.find_entry(hash, |&(_, idx)| {
                !bit_is_deleted(deleted, idx) && order[idx] == *value
            }) {
                let ((_, idx), _) = occ.remove();
                return Some(idx);
            }
            return None;
        }
        if self.order.len() <= 64 {
            for idx in 0..self.order.len() {
                if !self.is_deleted(idx) && self.order[idx] == *value {
                    return Some(idx);
                }
            }
            return None;
        }
        // Build the lazy side-index once for large sets so subsequent deletes are O(1).
        let mut oi = HashTable::with_capacity(self.table.len() + 1);
        let mut found = None;
        for idx in 0..self.order.len() {
            if self.is_deleted(idx) {
                continue;
            }
            if found.is_none() && self.order[idx] == *value {
                found = Some(idx);
            } else {
                let h = hash_js_value(&self.order[idx]);
                oi.insert_unique(h, (h, idx), |&(eh, _)| eh);
            }
        }
        self.order_indices = Some(oi);
        found
    }

    /// Return the number of elements in the set, including empty elements.
    ///
    /// Computes in **O(1)** time.
    #[inline]
    #[must_use]
    pub fn full_len(&self) -> usize {
        self.order.len()
    }

    /// Return the number of elements in the set.
    ///
    /// Computes in **O(1)** time.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Returns true if the set contains no elements.
    ///
    /// Computes in **O(1)** time.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Insert a value in the set.
    ///
    /// If an equivalent value already exists in the set, returns `false` leaving
    /// original value in the set and without altering its insertion order.
    ///
    /// If no equivalent value existed in the set, returns `true` and inserts
    /// the new value at the end of the set.
    ///
    /// Computes in **O(1)** time (amortized average).
    #[inline]
    pub fn add(&mut self, value: JsValue) -> bool {
        let hash = hash_js_value(&value);
        let old_order_cap = self.order.capacity();
        let old_table_cap = self.table.capacity();
        let inserted = match self.table.entry(hash, |e| *e == value, hash_js_value) {
            Entry::Occupied(_) => false,
            Entry::Vacant(vac) => {
                let order_idx = self.order.len();
                self.order.push(value.clone());
                if let Some(oi) = &mut self.order_indices {
                    oi.insert_unique(hash, (hash, order_idx), |&(h, _)| h);
                }
                vac.insert(value);
                true
            }
        };
        if self.order.capacity() != old_order_cap || self.table.capacity() != old_table_cap {
            self.sync_external_bytes();
        }
        inserted
    }

    /// Delete the `value` from the set and return true if successful.
    ///
    /// Return `false` if `value` is not in set.
    ///
    /// Computes in **O(1)** time (amortized average).
    pub fn delete(&mut self, value: &JsValue) -> bool {
        let hash = hash_js_value(value);
        let Ok(occ) = self.table.find_entry(hash, |e| *e == *value) else {
            return false;
        };
        occ.remove();
        if let Some(order_idx) = self.find_and_remove_order_index(value, hash) {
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
        true
    }

    /// Removes all elements in the set.
    #[inline]
    pub fn clear(&mut self) {
        self.table.clear();
        self.table.shrink_to(0, hash_js_value);
        self.order.clear();
        self.order.shrink_to_fit();
        self.deleted.clear();
        self.deleted.shrink_to_fit();
        self.order_indices = None;
        self.empty_count = 0;
        self.sync_external_bytes();
    }

    /// Checks if a given value is present in the set.
    ///
    /// Return `true` if `value` is present in set, false otherwise.
    ///
    /// Computes in **O(1)** time (average).
    #[inline]
    #[must_use]
    pub fn contains(&self, value: &JsValue) -> bool {
        let hash = hash_js_value(value);
        self.table.find(hash, |e| *e == *value).is_some()
    }

    /// Get a value by index.
    ///
    /// Valid indices are `0 <= index < self.full_len()`.
    ///
    /// Computes in **O(1)** time.
    #[inline]
    #[must_use]
    pub fn get_index(&self, index: usize) -> Option<&JsValue> {
        if index >= self.order.len() || self.is_deleted(index) {
            return None;
        }
        Some(&self.order[index])
    }

    /// Return an iterator over the values of the set, in their order.
    pub fn iter(&self) -> impl Iterator<Item = &JsValue> {
        (0..self.order.len()).filter_map(|idx| self.get_index(idx))
    }

    /// Increases the lock counter.
    ///
    /// This allows objects to be removed from the set during iteration without affecting the indexes until the iteration has completed.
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

pub(crate) struct SetLock<'a>(&'a JsObject<OrderedSet>);

impl<'a> SetLock<'a> {
    pub(crate) fn new(js_object: &'a JsObject<OrderedSet>) -> Self {
        js_object.borrow_mut().data_mut().lock();
        Self(js_object)
    }
}

impl Drop for SetLock<'_> {
    fn drop(&mut self) {
        self.0.borrow_mut().data_mut().unlock();
    }
}
