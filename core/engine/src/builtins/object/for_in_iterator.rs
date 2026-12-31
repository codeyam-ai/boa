//! This module implements the `ForInIterator` object.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma262/#sec-for-in-iterator-objects

use crate::{
    Context, JsData, JsResult, JsString, JsValue, NativeFunction,
    builtins::iterable::{IteratorRecord, create_iter_result_object},
    error::JsNativeError,
    js_string,
    object::{
        FunctionObjectBuilder, JsObject,
        IndexedProperties,
        internal_methods::{InternalMethodPropertyContext, ORDINARY_INTERNAL_METHODS},
    },
    property::PropertyKey,
};
use boa_gc::{Finalize, Trace};
use rustc_hash::FxHashSet;
use std::{collections::VecDeque, rc::Rc};

pub(crate) type CachedShapeKeys = Rc<(
    bool,
    Box<[(JsString, Option<(u32, crate::object::shape::slot::SlotAttributes)>)]>,
)>;

/// Allocation-light fast state for `for (var k in obj)` over an ordinary object
/// whose prototype chain has no enumerable own properties.
///
/// Avoids allocating a `ForInIterator` GC object, a per-loop `next` `NativeFunction`,
/// a `FxHashSet` of visited keys, and per-iteration `{ value, done }` result objects.
/// Any mid-loop shape mutation, indexed-property mutation, or prototype-chain mutation
/// falls back transparently to spec-exact `__get_own_property__` / prototype enumeration.
#[derive(Debug, Clone, Finalize, Trace)]
pub(crate) struct FastForIn {
    object: JsObject,
    /// `(has_own_has_own_property, keys)` where each entry is `(key, own_slot)` and
    /// `own_slot` is `Some((slot_index, attrs))` for own string properties collected
    /// from `object`'s shape (and `None` for indexed keys).
    #[unsafe_ignore_trace]
    keys: CachedShapeKeys,
    index: usize,
    current: JsValue,
    #[unsafe_ignore_trace]
    shape_addr: usize,
    #[unsafe_ignore_trace]
    proto_shape_addr: usize,
    #[unsafe_ignore_trace]
    grandproto_shape_addr: usize,
    #[unsafe_ignore_trace]
    had_indexed: bool,
    /// Exact dense indexed length when `had_indexed` is a pure dense storage, else `u32::MAX`.
    #[unsafe_ignore_trace]
    dense_indexed_len: u32,
    /// `true` when `object`'s prototype chain has no own `"hasOwnProperty"` shadowing
    /// `%Object.prototype%.hasOwnProperty` (which itself is verified intrinsic at call time).
    #[unsafe_ignore_trace]
    clean_hop_proto: bool,
    #[unsafe_ignore_trace]
    epoch: u64,
    /// Set once `object`'s own keys are exhausted if a prototype was mutated mid-loop
    /// and needs fallback prototype-chain enumeration.
    proto_fallback: Option<ForInIterator>,
    /// Keys already yielded from `object`, populated lazily only if `proto_fallback` activates.
    yielded_keys: Vec<JsString>,
}

impl FastForIn {
    /// Returns `true` if `obj` uses ordinary `[[OwnPropertyKeys]]`, `[[GetOwnProperty]]`,
    /// and `[[GetPrototypeOf]]`.
    #[inline]
    pub(crate) fn is_ordinary_for_in(obj: &JsObject) -> bool {
        let vt = obj.vtable();
        std::ptr::fn_addr_eq(
            vt.__own_property_keys__,
            ORDINARY_INTERNAL_METHODS.__own_property_keys__,
        ) && std::ptr::fn_addr_eq(
            vt.__get_own_property__,
            ORDINARY_INTERNAL_METHODS.__get_own_property__,
        ) && std::ptr::fn_addr_eq(
            vt.__get_prototype_of__,
            ORDINARY_INTERNAL_METHODS.__get_prototype_of__,
        )
    }

    /// Returns `true` if `obj` has zero enumerable own properties (string or indexed).
    #[inline]
    pub(crate) fn has_no_enumerable_own_properties(obj: &JsObject) -> bool {
        let borrowed = obj.borrow();
        let props = borrowed.properties();
        if !props.indexed_properties.is_empty() {
            match &props.indexed_properties {
                IndexedProperties::SparseProperty(map) => {
                    if map.values().any(|d| d.expect_enumerable()) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        let mut has_enum = false;
        borrowed.shape().for_each_property(|key, slot| {
            if matches!(key, PropertyKey::String(_))
                && slot
                    .attributes
                    .contains(crate::object::shape::slot::SlotAttributes::ENUMERABLE)
            {
                has_enum = true;
                return false;
            }
            true
        });
        !has_enum
    }

    /// Returns `true` if `Object.prototype` in `context`'s current realm has zero enumerable
    /// own properties and a `null` prototype, cached per `(collection_epoch, realm)`.
    #[inline]
    pub(crate) fn object_proto_has_no_enum(context: &Context) -> bool {
        let epoch = boa_gc::collection_epoch();
        let realm_addr = context.vm.frame().realm.addr() as usize;
        if context.vm.obj_proto_no_enum_epoch.get() == epoch
            && context.vm.obj_proto_no_enum_realm.get() == realm_addr
        {
            return context.vm.obj_proto_no_enum_val.get();
        }
        let obj_proto = context
            .intrinsics()
            .constructors()
            .object()
            .prototype_ref();
        obj_proto.borrow().mark_as_prototype();
        let ok = Self::is_ordinary_for_in(obj_proto)
            && obj_proto.prototype().is_none()
            && Self::has_no_enumerable_own_properties(obj_proto);
        context.vm.obj_proto_no_enum_epoch.set(epoch);
        context.vm.obj_proto_no_enum_realm.set(realm_addr);
        context.vm.obj_proto_no_enum_val.set(ok);
        ok
    }

    /// Attempts to construct a [`FastForIn`] for `object`. Returns `None` if `object`
    /// or any prototype on its chain is exotic (e.g. `Proxy`) or if any prototype has
    /// enumerable own properties.
    pub(crate) fn try_new(object: &JsObject, context: &Context) -> Option<Self> {
        if !Self::is_ordinary_for_in(object) {
            return None;
        }
        // Check prototype chain: fast-path direct `%Object.prototype%` via epoch cache
        // using zero-clone `as_ref_fast()` + `with_prototype()`.
        let obj_proto = context
            .intrinsics()
            .constructors()
            .object()
            .prototype_ref();
        let arr_proto = context
            .intrinsics()
            .constructors()
            .array()
            .prototype_ref();
        let mut direct_proto_shape_addr = 0usize;
        let mut grandproto_shape_addr = 0usize;
        let mut clean_hop_proto = false;
        let direct_fast = unsafe {
            object.as_ref_fast().shape().with_prototype(|proto| match proto {
                None => Ok(None),
                Some(p) if JsObject::equals(p, obj_proto) => Ok(Some(true)),
                Some(p) if JsObject::equals(p, arr_proto) => Ok(Some(false)),
                Some(p) => Err(p.clone()),
            })
        };
        match direct_fast {
            Ok(None) => {}
            Ok(Some(true)) => {
                if !Self::object_proto_has_no_enum(context) {
                    return None;
                }
                direct_proto_shape_addr = unsafe { obj_proto.as_ref_fast().shape().to_addr_usize() };
                clean_hop_proto = true;
            }
            Ok(Some(false)) => {
                if !Self::is_ordinary_for_in(arr_proto)
                    || !Self::has_no_enumerable_own_properties(arr_proto)
                    || !Self::object_proto_has_no_enum(context)
                {
                    return None;
                }
                let arr_ref = unsafe { arr_proto.as_ref_fast() };
                if !arr_ref
                    .shape()
                    .with_prototype(|gp| gp.is_some_and(|gp| JsObject::equals(gp, obj_proto)))
                {
                    return None;
                }
                direct_proto_shape_addr = arr_ref.shape().to_addr_usize();
                grandproto_shape_addr = unsafe { obj_proto.as_ref_fast().shape().to_addr_usize() };
                clean_hop_proto = true;
            }
            Err(first_proto) => {
                let mut cur_proto = Some(first_proto);
                let mut depth = 0u32;
                while let Some(proto) = cur_proto {
                    if JsObject::equals(&proto, obj_proto) {
                        if !Self::object_proto_has_no_enum(context) {
                            return None;
                        }
                        let p_addr = unsafe { proto.as_ref_fast().shape().to_addr_usize() };
                        if depth == 0 {
                            direct_proto_shape_addr = p_addr;
                            clean_hop_proto = true;
                        } else if depth == 1 {
                            grandproto_shape_addr = p_addr;
                        }
                        break;
                    }
                    if !Self::is_ordinary_for_in(&proto)
                        || !Self::has_no_enumerable_own_properties(&proto)
                    {
                        return None;
                    }
                    let p_addr = unsafe { proto.as_ref_fast().shape().to_addr_usize() };
                    if depth == 0 {
                        direct_proto_shape_addr = p_addr;
                    } else if depth == 1 {
                        grandproto_shape_addr = p_addr;
                    }
                    depth += 1;
                    if depth > 4 {
                        return None;
                    }
                    cur_proto = proto.prototype().clone();
                }
            }
        }
        let cur_epoch = boa_gc::collection_epoch();
        // Collect `object`'s own enumerable keys in spec order: ascending array indices, then
        // insertion-order enumerable string keys (along with their shape slot indices).
        // For non-indexed SharedShapes, reuse the per-VM shape-key cache via O(1) `Rc::clone`.
        let (keys, shape_addr, had_indexed, dense_indexed_len): (CachedShapeKeys, usize, bool, u32) = {
            let borrowed = object.borrow();
            let props = borrowed.properties();
            let had_indexed = !props.indexed_properties.is_empty();
            let shape = borrowed.shape();
            let shape_addr = shape.to_addr_usize();
            if !had_indexed && shape.is_shared() {
                let idx = (shape_addr >> 4) & (crate::vm::FOR_IN_KEYS_CACHE_SIZE - 1);
                let cached_hit = context
                    .vm
                    .for_in_keys_cache
                    .borrow()
                    .as_deref()
                    .and_then(|table| {
                        let entry = &table[idx];
                        (entry.0 == cur_epoch && entry.1 == shape_addr)
                            .then(|| entry.2.clone())
                    });
                if let Some(cached) = cached_hit {
                    (cached, shape_addr, false, 0)
                } else {
                    let mut vec = Vec::new();
                    let mut has_own_hop = false;
                    shape.for_each_property(|key, slot| {
                        if let PropertyKey::String(s) = key {
                            if s == &crate::js_str!("hasOwnProperty") {
                                has_own_hop = true;
                            }
                            if slot
                                .attributes
                                .contains(crate::object::shape::slot::SlotAttributes::ENUMERABLE)
                            {
                                vec.push((s.clone(), Some((slot.index, slot.attributes))));
                            }
                        }
                        true
                    });
                    let rc: CachedShapeKeys = Rc::new((has_own_hop, vec.into_boxed_slice()));
                    let mut guard = context.vm.for_in_keys_cache.borrow_mut();
                    let table = guard.get_or_insert_with(|| {
                        let empty: CachedShapeKeys = Rc::new((false, Box::new([])));
                        vec![(u64::MAX, 0usize, empty); crate::vm::FOR_IN_KEYS_CACHE_SIZE]
                            .into_boxed_slice()
                    });
                    table[idx] = (cur_epoch, shape_addr, rc.clone());
                    (rc, shape_addr, false, 0)
                }
            } else {
                let mut keys: Vec<(
                    JsString,
                    Option<(u32, crate::object::shape::slot::SlotAttributes)>,
                )> = Vec::new();
                let mut dense_len_u32 = u32::MAX;
                if had_indexed {
                    match &props.indexed_properties {
                        IndexedProperties::DenseI32(v) => {
                            dense_len_u32 = v.len() as u32;
                            keys.reserve(v.len());
                            for i in 0..v.len() as u32 {
                                keys.push((i.into(), None));
                            }
                        }
                        IndexedProperties::DenseF64(v) => {
                            dense_len_u32 = v.len() as u32;
                            keys.reserve(v.len());
                            for i in 0..v.len() as u32 {
                                keys.push((i.into(), None));
                            }
                        }
                        IndexedProperties::DenseElement(v) => {
                            dense_len_u32 = v.len() as u32;
                            keys.reserve(v.len());
                            for i in 0..v.len() as u32 {
                                keys.push((i.into(), None));
                            }
                        }
                        IndexedProperties::HoleyDenseI32(h) => {
                            keys.reserve(h.count);
                            for (i, slot) in h.elements.iter().enumerate() {
                                if slot.is_some() {
                                    keys.push(((i as u32).into(), None));
                                }
                            }
                        }
                        IndexedProperties::HoleyDenseElement(h) => {
                            keys.reserve(h.count);
                            for (i, slot) in h.elements.iter().enumerate() {
                                if slot.is_some() {
                                    keys.push(((i as u32).into(), None));
                                }
                            }
                        }
                        IndexedProperties::SparseElement(map) => {
                            let mut idxs: Vec<u32> = map.keys().copied().collect();
                            idxs.sort_unstable();
                            keys.reserve(idxs.len());
                            for i in idxs {
                                keys.push((i.into(), None));
                            }
                        }
                        IndexedProperties::SparseProperty(map) => {
                            let mut idxs: Vec<u32> = map
                                .iter()
                                .filter_map(|(&k, d)| d.expect_enumerable().then_some(k))
                                .collect();
                            idxs.sort_unstable();
                            keys.reserve(idxs.len());
                            for i in idxs {
                                keys.push((i.into(), None));
                            }
                        }
                    }
                }
                let mut has_own_hop = false;
                shape.for_each_property(|key, slot| {
                    if let PropertyKey::String(s) = key {
                        if s == &crate::js_str!("hasOwnProperty") {
                            has_own_hop = true;
                        }
                        if slot
                            .attributes
                            .contains(crate::object::shape::slot::SlotAttributes::ENUMERABLE)
                        {
                            keys.push((s.clone(), Some((slot.index, slot.attributes))));
                        }
                    }
                    true
                });
                (
                    Rc::new((has_own_hop, keys.into_boxed_slice())),
                    shape_addr,
                    had_indexed,
                    dense_len_u32,
                )
            }
        };
        Some(Self {
            object: object.clone(),
            keys,
            index: 0,
            current: JsValue::undefined(),
            shape_addr,
            proto_shape_addr: direct_proto_shape_addr,
            grandproto_shape_addr,
            had_indexed,
            dense_indexed_len,
            clean_hop_proto,
            epoch: cur_epoch,
            proto_fallback: None,
            yielded_keys: Vec::new(),
        })
    }

    /// Advances the fast `for..in` iterator by one step, returning `true` when done.
    pub(crate) fn step(&mut self, context: &mut Context) -> JsResult<bool> {
        if let Some(fallback) = &mut self.proto_fallback {
            return match fallback.next_key(context)? {
                Some(k) => {
                    self.current = JsValue::new(k);
                    Ok(false)
                }
                None => {
                    self.current = JsValue::undefined();
                    Ok(true)
                }
            };
        }

        let cur_epoch = boa_gc::collection_epoch();
        let unchanged = !self.had_indexed
            && self.epoch == cur_epoch
            && self.object.borrow().shape().to_addr_usize() == self.shape_addr;

        if unchanged {
            if self.index < self.keys.1.len() {
                let (k, slot_opt) = &self.keys.1[self.index];
                let k = k.clone();
                let slot_opt = *slot_opt;
                let clean_for_hop = self.clean_hop_proto && !self.keys.0;
                self.index += 1;
                let k_val = JsValue::new(k.clone());
                #[cfg(not(feature = "jsvalue-enum"))]
                if let Some((slot_idx, attrs)) = slot_opt {
                    context.vm.prop_key_cache.set(
                        crate::vm::PropKeyCacheEntry {
                            epoch: cur_epoch,
                            shape_addr: self.shape_addr,
                            key_bits: k_val.to_raw_bits(),
                            slot_index: slot_idx,
                            attrs,
                            clean_for_hop,
                        },
                        k,
                    );
                }
                self.current = k_val;
                return Ok(false);
            }
        } else {
            while self.index < self.keys.1.len() {
                let k = self.keys.1[self.index].0.clone();
                self.index += 1;
                let desc = self.object.__get_own_property__(
                    &PropertyKey::from(k.clone()),
                    &mut InternalMethodPropertyContext::new(context),
                )?;
                if let Some(d) = desc {
                    self.yielded_keys.push(k.clone());
                    if d.expect_enumerable() {
                        self.current = JsValue::new(k);
                        return Ok(false);
                    }
                }
            }
        }

        // Own keys exhausted. Check if prototype chain is still empty of enumerable keys.
        let proto = self.object.prototype().clone();
        let proto_unchanged = match &proto {
            None => self.proto_shape_addr == 0,
            Some(p) => {
                self.proto_shape_addr != 0
                    && self.epoch == cur_epoch
                    && p.borrow().shape().to_addr_usize() == self.proto_shape_addr
                    && p.borrow().properties().indexed_properties.is_empty()
                    && p.prototype().is_none()
            }
        };
        if proto_unchanged {
            self.current = JsValue::undefined();
            return Ok(true);
        }

        // Verify the entire current prototype chain; only activate fallback if a prototype
        // is exotic or now has enumerable keys.
        let mut needs_fallback = false;
        let mut cur = proto.clone();
        while let Some(p) = cur {
            if !Self::is_ordinary_for_in(&p) || !Self::has_no_enumerable_own_properties(&p) {
                needs_fallback = true;
                break;
            }
            cur = p.prototype().clone();
        }
        if !needs_fallback {
            self.current = JsValue::undefined();
            return Ok(true);
        }

        let Some(first_proto) = proto else {
            self.current = JsValue::undefined();
            return Ok(true);
        };
        let mut fallback = ForInIterator::new(JsValue::new(first_proto));
        // Mark all own keys we visited (both enumerable and non-enumerable if unchanged,
        // or the own keys from `object`) as visited so prototype keys shadowed by own keys
        // are not re-yielded.
        if self.yielded_keys.is_empty() {
            for (k, _) in self.keys.1.iter() {
                fallback.visited_keys.insert(k.clone());
            }
        } else {
            for k in &self.yielded_keys {
                fallback.visited_keys.insert(k.clone());
            }
        }
        // Also record any non-enumerable own string keys on `self.object` so shadowed
        // prototype keys stay hidden per spec.
        self.object.borrow().shape().for_each_property(|key, _| {
            if let PropertyKey::String(s) = key {
                fallback.visited_keys.insert(s.clone());
            }
            true
        });
        let next = fallback.next_key(context)?;
        self.proto_fallback = Some(fallback);
        match next {
            Some(k) => {
                self.current = JsValue::new(k);
                Ok(false)
            }
            None => {
                self.current = JsValue::undefined();
                Ok(true)
            }
        }
    }

    #[inline]
    pub(crate) fn current_value(&self) -> JsValue {
        self.current.clone()
    }

    /// Ultra-fast fused in-place step returning `Some(None)` on clean end-of-loop,
    /// `Some(Some(key_val))` directly (without storing/re-cloning `self.current`),
    /// or `None` when fallback needs `step()`.
    #[inline]
    pub(crate) fn try_step_fast_inline_value(
        &mut self,
        cur_epoch: u64,
        cache: &crate::vm::PropKeyCache,
    ) -> Option<Option<JsValue>> {
        if self.proto_fallback.is_some() || self.epoch != cur_epoch {
            return None;
        }
        let borrowed = unsafe { self.object.as_ref_fast() };
        if borrowed.shape().to_addr_usize() != self.shape_addr {
            return None;
        }
        if self.had_indexed {
            if self.dense_indexed_len == u32::MAX
                || borrowed.properties().indexed_properties.dense_len()
                    != Some(self.dense_indexed_len as usize)
            {
                return None;
            }
        } else if !borrowed.properties().indexed_properties.is_empty() {
            return None;
        }
        if self.index >= self.keys.1.len() {
            let grandproto_expected = self.grandproto_shape_addr;
            let proto_ok = borrowed.shape().with_prototype(|proto| match proto {
                None => self.proto_shape_addr == 0,
                Some(p) => {
                    if self.proto_shape_addr == 0 {
                        return false;
                    }
                    let pb = unsafe { p.as_ref_fast() };
                    if pb.shape().to_addr_usize() != self.proto_shape_addr
                        || !pb.properties().indexed_properties.is_empty()
                    {
                        return false;
                    }
                    pb.shape().with_prototype(|gp| match gp {
                        None => grandproto_expected == 0,
                        Some(gp) => {
                            if grandproto_expected == 0 {
                                return false;
                            }
                            let gpb = unsafe { gp.as_ref_fast() };
                            gpb.shape().to_addr_usize() == grandproto_expected
                                && gpb.properties().indexed_properties.is_empty()
                                && gpb.shape().with_prototype(|ggp| ggp.is_none())
                        }
                    })
                }
            });
            if proto_ok {
                return Some(None);
            }
            return None;
        }
        let (k, slot_opt) = unsafe { self.keys.1.get_unchecked(self.index) };
        let k_val = JsValue::new(k.clone());
        let slot_opt = *slot_opt;
        let clean_for_hop = self.clean_hop_proto && !self.keys.0;
        self.index += 1;
        #[cfg(not(feature = "jsvalue-enum"))]
        if let Some((slot_idx, attrs)) = slot_opt {
            cache.set(
                crate::vm::PropKeyCacheEntry {
                    epoch: cur_epoch,
                    shape_addr: self.shape_addr,
                    key_bits: k_val.to_raw_bits(),
                    slot_index: slot_idx,
                    attrs,
                    clean_for_hop,
                },
                k.clone(),
            );
        } else if clean_for_hop && self.had_indexed && self.dense_indexed_len != u32::MAX {
            cache.set(
                crate::vm::PropKeyCacheEntry {
                    epoch: cur_epoch,
                    shape_addr: self.shape_addr,
                    key_bits: k_val.to_raw_bits(),
                    slot_index: u32::MAX,
                    attrs: crate::object::shape::slot::SlotAttributes::empty(),
                    clean_for_hop: true,
                },
                k.clone(),
            );
        }
        let _ = cache;
        Some(Some(k_val))
    }

    /// Ultra-fast in-place step for an unchanged own-key `FastForIn` without borrowing `Context`.
    /// Supports both non-indexed ordinary objects and pure dense arrays.
    /// Returns `Some(false)` when a key was yielded, `Some(true)` on clean end-of-loop,
    /// or `None` when fallback needs `step()`.
    #[inline]
    pub(crate) fn try_step_fast_inline(
        &mut self,
        cur_epoch: u64,
        cache: &crate::vm::PropKeyCache,
    ) -> Option<bool> {
        if self.proto_fallback.is_some() || self.epoch != cur_epoch {
            return None;
        }
        let borrowed = self.object.borrow();
        if borrowed.shape().to_addr_usize() != self.shape_addr {
            return None;
        }
        if self.had_indexed {
            if self.dense_indexed_len == u32::MAX
                || borrowed.properties().indexed_properties.dense_len()
                    != Some(self.dense_indexed_len as usize)
            {
                return None;
            }
        } else if !borrowed.properties().indexed_properties.is_empty() {
            return None;
        }
        if self.index >= self.keys.1.len() {
            let grandproto_expected = self.grandproto_shape_addr;
            let proto_ok = borrowed.shape().with_prototype(|proto| match proto {
                None => self.proto_shape_addr == 0,
                Some(p) => {
                    if self.proto_shape_addr == 0 {
                        return false;
                    }
                    let pb = p.borrow();
                    if pb.shape().to_addr_usize() != self.proto_shape_addr
                        || !pb.properties().indexed_properties.is_empty()
                    {
                        return false;
                    }
                    pb.shape().with_prototype(|gp| match gp {
                        None => grandproto_expected == 0,
                        Some(gp) => {
                            if grandproto_expected == 0 {
                                return false;
                            }
                            let gpb = gp.borrow();
                            gpb.shape().to_addr_usize() == grandproto_expected
                                && gpb.properties().indexed_properties.is_empty()
                                && gpb.shape().with_prototype(|ggp| ggp.is_none())
                        }
                    })
                }
            });
            drop(borrowed);
            if proto_ok {
                self.current = JsValue::undefined();
                return Some(true);
            }
            return None;
        }
        drop(borrowed);
        let (k, slot_opt) = &self.keys.1[self.index];
        let k = k.clone();
        let slot_opt = *slot_opt;
        let clean_for_hop = self.clean_hop_proto && !self.keys.0;
        self.index += 1;
        let k_val = JsValue::new(k.clone());
        #[cfg(not(feature = "jsvalue-enum"))]
        if let Some((slot_idx, attrs)) = slot_opt {
            cache.set(
                crate::vm::PropKeyCacheEntry {
                    epoch: cur_epoch,
                    shape_addr: self.shape_addr,
                    key_bits: k_val.to_raw_bits(),
                    slot_index: slot_idx,
                    attrs,
                    clean_for_hop,
                },
                k,
            );
        } else if clean_for_hop && self.had_indexed && self.dense_indexed_len != u32::MAX {
            cache.set(
                crate::vm::PropKeyCacheEntry {
                    epoch: cur_epoch,
                    shape_addr: self.shape_addr,
                    key_bits: k_val.to_raw_bits(),
                    slot_index: u32::MAX,
                    attrs: crate::object::shape::slot::SlotAttributes::empty(),
                    clean_for_hop: true,
                },
                k,
            );
        }
        let _ = cache;
        self.current = k_val;
        Some(false)
    }

    /// Recycles a `Box<FastForIn>` into the VM's free-list pool so subsequent
    /// `for..in` loops avoid `malloc`/`free`.
    #[inline]
    pub(crate) fn recycle(mut boxed: Box<Self>, vm: &crate::vm::Vm) {
        let mut pool = vm.fast_for_in_pool.borrow_mut();
        if pool.len() < 32 {
            boxed.object = vm.frames[0].realm.global_object().clone();
            boxed.current = JsValue::undefined();
            boxed.proto_fallback = None;
            boxed.yielded_keys.clear();
            pool.push(boxed);
        }
    }
}

/// The `ForInIterator` object represents an iteration over some specific object.
/// It implements the iterator protocol.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-for-in-iterator-objects
#[derive(Debug, Clone, Finalize, Trace, JsData)]
pub(crate) struct ForInIterator {
    object: JsValue,
    visited_keys: FxHashSet<JsString>,
    remaining_keys: VecDeque<JsString>,
    object_was_visited: bool,
}

impl ForInIterator {
    fn new(object: JsValue) -> Self {
        Self {
            object,
            visited_keys: FxHashSet::default(),
            remaining_keys: VecDeque::default(),
            object_was_visited: false,
        }
    }

    /// Creates an [`IteratorRecord`] for `for..in`, using the zero-allocation [`FastForIn`]
    /// path for ordinary objects with empty-enumerable prototype chains and falling back
    /// to a full [`ForInIterator`] otherwise.
    pub(crate) fn create_for_in_record(object: JsObject, context: &Context) -> IteratorRecord {
        if let Some(fast) = FastForIn::try_new(&object, context) {
            let boxed = if let Some(mut recycled) = context.vm.fast_for_in_pool.borrow_mut().pop() {
                *recycled = fast;
                recycled
            } else {
                Box::new(fast)
            };
            return IteratorRecord::new_fast_for_in_boxed(object, boxed);
        }
        let (iterator, next_method) =
            Self::create_for_in_iterator(JsValue::new(object), context);
        IteratorRecord::new(iterator, next_method)
    }

    /// Advances `self` and returns the next enumerable key, or `None` when done.
    fn next_key(&mut self, context: &mut Context) -> JsResult<Option<JsString>> {
        let mut object = self.object.to_object(context)?;
        loop {
            if !self.object_was_visited {
                let keys = object
                    .__own_property_keys__(&mut InternalMethodPropertyContext::new(context))?;
                for k in keys {
                    match k {
                        PropertyKey::String(ref k) => {
                            self.remaining_keys.push_back(k.clone());
                        }
                        PropertyKey::Index(i) => {
                            self.remaining_keys.push_back(i.get().into());
                        }
                        PropertyKey::Symbol(_) => {}
                    }
                }
                self.object_was_visited = true;
            }
            while let Some(r) = self.remaining_keys.pop_front() {
                if !self.visited_keys.contains(&r)
                    && let Some(desc) = object.__get_own_property__(
                        &PropertyKey::from(r.clone()),
                        &mut InternalMethodPropertyContext::new(context),
                    )?
                {
                    self.visited_keys.insert(r.clone());
                    if desc.expect_enumerable() {
                        return Ok(Some(r));
                    }
                }
            }
            let proto = object.prototype().clone();
            match proto {
                Some(o) => {
                    object = o;
                }
                _ => {
                    return Ok(None);
                }
            }
            self.object = JsValue::new(object.clone());
            self.object_was_visited = false;
        }
    }

    /// `CreateForInIterator( object )`
    ///
    /// Creates a new iterator over the given object.
    ///
    /// Returns the iterator object and its `next` method as a pair,
    /// avoiding the need to look up `next` through the prototype chain.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createforiniterator
    pub(crate) fn create_for_in_iterator(
        object: JsValue,
        context: &Context,
    ) -> (JsObject, JsValue) {
        let iterator = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().constructors().iterator().prototype(),
            Self::new(object),
        )
        .upcast();

        let next_method =
            FunctionObjectBuilder::new(context.realm(), NativeFunction::from_fn_ptr(Self::next))
                .name(js_string!("next"))
                .length(0)
                .build();

        (iterator, next_method.into())
    }

    /// %ForInIteratorPrototype%.next( )
    ///
    /// Gets the next result in the object.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-%foriniteratorprototype%.next
    pub(crate) fn next(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let object = this.as_object();
        let mut iterator = object
            .as_ref()
            .and_then(|o| o.downcast_mut::<Self>())
            .ok_or_else(|| JsNativeError::typ().with_message("`this` is not a ForInIterator"))?;
        let mut object = iterator.object.to_object(context)?;
        loop {
            if !iterator.object_was_visited {
                let keys = object
                    .__own_property_keys__(&mut InternalMethodPropertyContext::new(context))?;
                for k in keys {
                    match k {
                        PropertyKey::String(ref k) => {
                            iterator.remaining_keys.push_back(k.clone());
                        }
                        PropertyKey::Index(i) => {
                            iterator.remaining_keys.push_back(i.get().into());
                        }
                        PropertyKey::Symbol(_) => {}
                    }
                }
                iterator.object_was_visited = true;
            }
            while let Some(r) = iterator.remaining_keys.pop_front() {
                if !iterator.visited_keys.contains(&r)
                    && let Some(desc) = object.__get_own_property__(
                        &PropertyKey::from(r.clone()),
                        &mut InternalMethodPropertyContext::new(context),
                    )?
                {
                    iterator.visited_keys.insert(r.clone());
                    if desc.expect_enumerable() {
                        return Ok(create_iter_result_object(JsValue::new(r), false, context));
                    }
                }
            }
            let proto = object.prototype().clone();
            match proto {
                Some(o) => {
                    object = o;
                }
                _ => {
                    return Ok(create_iter_result_object(
                        JsValue::undefined(),
                        true,
                        context,
                    ));
                }
            }
            iterator.object = JsValue::new(object.clone());
            iterator.object_was_visited = false;
        }
    }
}
