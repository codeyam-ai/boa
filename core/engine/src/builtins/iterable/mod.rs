//! Boa's implementation of ECMAScript's `IteratorRecord` and iterator prototype objects.

use crate::{
    Context, JsExpect, JsResult, JsValue,
    builtins::{
        BuiltInBuilder, IntrinsicObject, Promise,
        promise::{PromiseCapability, if_abrupt_reject_promise},
    },
    context::intrinsics::Intrinsics,
    error::JsNativeError,
    js_string,
    native_function::{CoroutineBranch, CoroutineState, NativeFunction},
    object::{FunctionObjectBuilder, JsObject},
    realm::Realm,
    symbol::JsSymbol,
    vm::CompletionRecord,
};
use boa_gc::{Finalize, Trace};

mod async_from_sync_iterator;
pub(crate) mod iterator_constructor;
pub(crate) mod iterator_helper;
mod iterator_prototype;
pub(crate) mod wrap_for_valid_iterator;

#[cfg(test)]
mod tests;

pub(crate) use async_from_sync_iterator::AsyncFromSyncIterator;
pub(crate) use iterator_prototype::Iterator;

/// `IfAbruptCloseIterator ( value, iteratorRecord )`
///
/// `IfAbruptCloseIterator` is a shorthand for a sequence of algorithm steps that use an `Iterator`
/// Record.
///
/// More information:
///  - [ECMA reference][spec]
///
///  [spec]: https://tc39.es/ecma262/#sec-ifabruptcloseiterator
macro_rules! if_abrupt_close_iterator {
    ($value:expr, $iterator_record:expr, $context:expr) => {
        match $value {
            // 1. If value is an abrupt completion, return ? IteratorClose(iteratorRecord, value).
            Err(err) => return $iterator_record.close(Err(err), $context),
            // 2. Else if value is a Completion Record, set value to value.
            Ok(value) => value,
        }
    };
}

// Export macro to crate level
pub(crate) use if_abrupt_close_iterator;

use super::OrdinaryObject;

/// The built-in iterator prototypes.
#[derive(Debug, Trace, Finalize)]
pub struct IteratorPrototypes {
    /// The `IteratorPrototype` object.
    iterator: JsObject,

    /// The `AsyncIteratorPrototype` object.
    async_iterator: JsObject,

    /// The `AsyncFromSyncIteratorPrototype` prototype object.
    async_from_sync_iterator: JsObject,

    /// The `ArrayIteratorPrototype` prototype object.
    array: JsObject,

    /// The `SetIteratorPrototype` prototype object.
    set: JsObject,

    /// The `StringIteratorPrototype` prototype object.
    string: JsObject,

    /// The `RegExpStringIteratorPrototype` prototype object.
    regexp_string: JsObject,

    /// The `MapIteratorPrototype` prototype object.
    map: JsObject,

    /// The `%SegmentIteratorPrototype%` prototype object.
    #[cfg(feature = "intl")]
    segment: JsObject,

    /// The `%IteratorHelperPrototype%` prototype object.
    iterator_helper: JsObject,

    /// The `%WrapForValidIteratorPrototype%` prototype object.
    wrap_for_valid_iterator: JsObject,
}

impl Default for IteratorPrototypes {
    fn default() -> Self {
        Self {
            iterator: JsObject::with_null_proto(),
            async_iterator: JsObject::with_null_proto(),
            async_from_sync_iterator: JsObject::with_null_proto(),
            array: JsObject::with_null_proto(),
            set: JsObject::with_null_proto(),
            string: JsObject::with_null_proto(),
            regexp_string: JsObject::with_null_proto(),
            map: JsObject::with_null_proto(),
            #[cfg(feature = "intl")]
            segment: JsObject::with_null_proto(),
            iterator_helper: JsObject::with_null_proto(),
            wrap_for_valid_iterator: JsObject::with_null_proto(),
        }
    }
}

impl IteratorPrototypes {
    /// Returns the `ArrayIteratorPrototype` object.
    #[inline]
    #[must_use]
    pub fn array(&self) -> JsObject {
        self.array.clone()
    }

    /// Returns the `AsyncIteratorPrototype` object.
    #[inline]
    #[must_use]
    pub fn async_iterator(&self) -> JsObject {
        self.async_iterator.clone()
    }

    /// Returns the `AsyncFromSyncIteratorPrototype` object.
    #[inline]
    #[must_use]
    pub fn async_from_sync_iterator(&self) -> JsObject {
        self.async_from_sync_iterator.clone()
    }

    /// Returns the `SetIteratorPrototype` object.
    #[inline]
    #[must_use]
    pub fn set(&self) -> JsObject {
        self.set.clone()
    }

    /// Returns the `StringIteratorPrototype` object.
    #[inline]
    #[must_use]
    pub fn string(&self) -> JsObject {
        self.string.clone()
    }

    /// Returns the `RegExpStringIteratorPrototype` object.
    #[inline]
    #[must_use]
    pub fn regexp_string(&self) -> JsObject {
        self.regexp_string.clone()
    }

    /// Returns the `MapIteratorPrototype` object.
    #[inline]
    #[must_use]
    pub fn map(&self) -> JsObject {
        self.map.clone()
    }

    /// Returns the `%SegmentIteratorPrototype%` object.
    #[inline]
    #[must_use]
    #[cfg(feature = "intl")]
    pub fn segment(&self) -> JsObject {
        self.segment.clone()
    }

    /// Returns the `%IteratorHelperPrototype%` object.
    #[inline]
    #[must_use]
    pub fn iterator_helper(&self) -> JsObject {
        self.iterator_helper.clone()
    }

    /// Returns the `%WrapForValidIteratorPrototype%` object.
    #[inline]
    #[must_use]
    pub fn wrap_for_valid_iterator(&self) -> JsObject {
        self.wrap_for_valid_iterator.clone()
    }
}

/// `%AsyncIteratorPrototype%` object
///
/// More information:
///  - [ECMA reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-asynciteratorprototype
pub(crate) struct AsyncIterator;

impl IntrinsicObject for AsyncIterator {
    fn init(realm: &Realm) {
        BuiltInBuilder::with_intrinsic::<Self>(realm)
            .static_method(|v, _, _| Ok(v.clone()), JsSymbol::async_iterator(), 0)
            .static_method(Self::async_dispose, JsSymbol::async_dispose(), 0)
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        intrinsics.objects().iterator_prototypes().async_iterator()
    }
}

impl AsyncIterator {
    /// `%AsyncIteratorPrototype% [ %Symbol.asyncDispose% ] ( )`
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-%asynciteratorprototype%-%symbol.asyncdispose%
    fn async_dispose(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let O be the this value.
        // 2. Let promiseCapability be ! NewPromiseCapability(%Promise%).
        let promise_capability = PromiseCapability::new(
            &context.intrinsics().constructors().promise().constructor(),
            context,
        )
        .js_expect("cannot fail with promise constructor")?;

        // 3. Let return be Completion(GetMethod(O, "return")).
        let r#return = this.get_method(js_string!("return"), context);

        // 4. IfAbruptRejectPromise(return, promiseCapability).
        let r#return = if_abrupt_reject_promise!(r#return, promise_capability, context);

        // 5. If return is undefined, then
        let Some(r#return) = r#return else {
            // a. Perform ! Call(promiseCapability.[[Resolve]], undefined, « undefined »).
            promise_capability
                .resolve()
                .call(&JsValue::undefined(), &[JsValue::undefined()], context)
                .js_expect("cannot fail according to spec")?;
            // 7. Return promiseCapability.[[Promise]].
            return Ok(promise_capability.promise().clone().into());
        };

        // 6. Else,
        // a. Let result be Completion(Call(return, O, « »)).
        let result = r#return.call(this, &[], context);

        // b. IfAbruptRejectPromise(result, promiseCapability).
        let result = if_abrupt_reject_promise!(result, promise_capability, context);

        // c. Let resultWrapper be Completion(PromiseResolve(%Promise%, result)).
        let result_wrapper = Promise::promise_resolve(
            &context.intrinsics().constructors().promise().constructor(),
            result,
            context,
        );

        // d. IfAbruptRejectPromise(resultWrapper, promiseCapability).
        let result_wrapper = if_abrupt_reject_promise!(result_wrapper, promise_capability, context);
        let result_wrapper = result_wrapper
            .downcast::<Promise>()
            .expect("%Promise% constructor must return a `Promise` object");

        // e. Let unwrap be a new Abstract Closure with no parameters that captures nothing
        //    and performs the following steps when called:
        //    i. Return undefined.
        // f. Let onFulfilled be CreateBuiltinFunction(unwrap, 1, "", « »).
        let on_fulfilled = FunctionObjectBuilder::new(
            context.realm(),
            NativeFunction::from_copy_closure(|_, _, _| Ok(JsValue::undefined())),
        )
        .name(js_string!())
        .length(1)
        .build();

        // g. Perform PerformPromiseThen(resultWrapper, onFulfilled, undefined, promiseCapability).
        Promise::perform_promise_then(
            &result_wrapper,
            Some(on_fulfilled),
            None,
            Some(promise_capability.clone()),
            context,
        );

        // 7. Return promiseCapability.[[Promise]].
        Ok(promise_capability.promise().clone().into())
    }
}

/// `CreateIterResultObject( value, done )`
///
/// Generates an object supporting the `IteratorResult` interface.
pub fn create_iter_result_object(value: JsValue, done: bool, context: &mut Context) -> JsValue {
    // 1. Assert: Type(done) is Boolean.
    // 2. Let obj be ! OrdinaryObjectCreate(%Object.prototype%).
    // 3. Perform ! CreateDataPropertyOrThrow(obj, "value", value).
    // 4. Perform ! CreateDataPropertyOrThrow(obj, "done", done).
    let obj = context
        .intrinsics()
        .templates()
        .iterator_result()
        .create(OrdinaryObject, vec![value, done.into()]);

    // 5. Return obj.
    obj.into()
}

/// Iterator hint for `GetIterator`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IteratorHint {
    /// Hints that the iterator should be sync.
    Sync,

    /// Hints that the iterator should be async.
    Async,
}

impl JsValue {
    /// `GetIteratorFromMethod ( obj, method )`
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-getiteratorfrommethod
    pub fn get_iterator_from_method(
        &self,
        method: &JsObject,
        context: &mut Context,
    ) -> JsResult<IteratorRecord> {
        // 1. Let iterator be ? Call(method, obj).
        let iterator = method.call(self, &[], context)?;
        // 2. If iterator is not an Object, throw a TypeError exception.
        let iterator_obj = iterator.as_object().ok_or_else(|| {
            JsNativeError::typ().with_message("returned iterator is not an object")
        })?;
        // 3. Let nextMethod be ? Get(iterator, "next").
        let next_method = iterator_obj.get(js_string!("next"), context)?;
        // 4. Let iteratorRecord be the Iterator Record { [[Iterator]]: iterator, [[NextMethod]]: nextMethod, [[Done]]: false }.
        // 5. Return iteratorRecord.
        Ok(IteratorRecord::new(iterator_obj.clone(), next_method))
    }

    /// `GetIterator ( obj, kind )`
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-getiterator
    pub fn get_iterator(
        &self,
        hint: IteratorHint,
        context: &mut Context,
    ) -> JsResult<IteratorRecord> {
        let method = match hint {
            // 1. If kind is async, then
            IteratorHint::Async => {
                // a. Let method be ? GetMethod(obj, %Symbol.asyncIterator%).
                let Some(method) = self.get_method(JsSymbol::async_iterator(), context)? else {
                    // b. If method is undefined, then
                    //     i. Let syncMethod be ? GetMethod(obj, %Symbol.iterator%).
                    let sync_method =
                        self.get_method(JsSymbol::iterator(), context)?
                            .ok_or_else(|| {
                                // ii. If syncMethod is undefined, throw a TypeError exception.
                                JsNativeError::typ().with_message(format!(
                                    "value with type `{}` is not iterable",
                                    self.type_of()
                                ))
                            })?;
                    // iii. Let syncIteratorRecord be ? GetIteratorFromMethod(obj, syncMethod).
                    let sync_iterator_record =
                        self.get_iterator_from_method(&sync_method, context)?;
                    // iv. Return CreateAsyncFromSyncIterator(syncIteratorRecord).
                    return Ok(AsyncFromSyncIterator::create(sync_iterator_record, context));
                };

                Some(method)
            }
            // 2. Else,
            IteratorHint::Sync => {
                // a. Let method be ? GetMethod(obj, %Symbol.iterator%).
                self.get_method(JsSymbol::iterator(), context)?
            }
        };

        let method = method.ok_or_else(|| {
            // 3. If method is undefined, throw a TypeError exception.
            JsNativeError::typ().with_message(format!(
                "value with type `{}` is not iterable",
                self.type_of()
            ))
        })?;

        // 4. Return ? GetIteratorFromMethod(obj, method).
        self.get_iterator_from_method(&method, context)
    }
}

/// The result of the iteration process.
#[derive(Debug, Clone, Trace, Finalize)]
pub struct IteratorResult {
    object: JsObject,
}

impl IteratorResult {
    /// Gets a new `IteratorResult` from a value. Returns `Err` if
    /// the value is not a [`JsObject`]
    pub(crate) fn from_value(value: JsValue) -> JsResult<Self> {
        if let Some(object) = value.into_object() {
            Ok(Self { object })
        } else {
            Err(JsNativeError::typ()
                .with_message("next value should be an object")
                .into())
        }
    }

    /// Gets the inner object of this `IteratorResult`.
    pub(crate) const fn object(&self) -> &JsObject {
        &self.object
    }

    /// `IteratorComplete ( iterResult )`
    ///
    /// The abstract operation `IteratorComplete` takes argument `iterResult` (an `Object`) and
    /// returns either a normal completion containing a `Boolean` or a throw completion.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-iteratorcomplete
    #[inline]
    pub fn complete(&self, context: &mut Context) -> JsResult<bool> {
        // 1. Return ToBoolean(? Get(iterResult, "done")).
        Ok(self.object.get(js_string!("done"), context)?.to_boolean())
    }

    /// `IteratorValue ( iterResult )`
    ///
    /// The abstract operation `IteratorValue` takes argument `iterResult` (an `Object`) and
    /// returns either a normal completion containing an ECMAScript language value or a throw
    /// completion.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-iteratorvalue
    #[inline]
    pub fn value(&self, context: &mut Context) -> JsResult<JsValue> {
        // 1. Return ? Get(iterResult, "value").
        self.object.get(js_string!("value"), context)
    }
}

/// Iterator Record
///
/// An Iterator Record is a Record value used to encapsulate an
/// `Iterator` or `AsyncIterator` along with the `next` method.
///
/// More information:
///  - [ECMA reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-iterator-records
#[derive(Clone, Debug, Finalize, Trace)]
pub struct IteratorRecord {
    /// `[[Iterator]]`
    ///
    /// An object that conforms to the `Iterator` or `AsyncIterator` interface.
    iterator: JsObject,

    /// `[[NextMethod]]`
    ///
    /// The `next` method of the `[[Iterator]]` object.
    next_method: JsValue,

    /// `[[Done]]`
    ///
    /// Whether the iterator has been closed.
    done: bool,

    /// The result of the last call to `next` (lazy to avoid allocating an empty
    /// placeholder object on every iterator creation).
    last_result: Option<IteratorResult>,

    /// Inline fast state for `for..in` loops, avoiding per-loop GC object /
    /// `NativeFunction` allocations and per-step `{ value, done }` objects.
    for_in: Option<Box<crate::builtins::object::for_in_iterator::FastForIn>>,

    /// Cached value yielded by an inline fast iterator step (e.g., dense `ArrayIterator`),
    /// avoiding allocating a `{ value, done }` `IteratorResult` object per step.
    fast_value: Option<JsValue>,

    /// Inline index for zero-allocation dense `Array` iteration (`u32::MAX` when inactive).
    /// While active, `iterator` stores the target `Array` object directly and `next_method`
    /// is `undefined` until materialized via [`Self::materialize_fast_array`].
    #[unsafe_ignore_trace]
    fast_array_idx: u32,
}

impl IteratorRecord {
    /// Creates a new `IteratorRecord` with the given iterator object, next method and `done` flag.
    #[inline]
    #[must_use]
    pub fn new(iterator: JsObject, next_method: JsValue) -> Self {
        Self {
            iterator,
            next_method,
            done: false,
            last_result: None,
            for_in: None,
            fast_value: None,
            fast_array_idx: u32::MAX,
        }
    }

    /// Creates an inline dense-array [`IteratorRecord`] without allocating an `ArrayIterator`
    /// GC object. Caller must have verified `%Array.prototype%[@@iterator]` and
    /// `%ArrayIteratorPrototype%.next` are intrinsic (and no `return` method on chain).
    #[inline]
    pub(crate) fn new_fast_array(array: JsObject) -> Self {
        Self {
            iterator: array,
            next_method: JsValue::undefined(),
            done: false,
            last_result: None,
            for_in: None,
            fast_value: None,
            fast_array_idx: 0,
        }
    }

    /// Creates a fast `for..in` [`IteratorRecord`] backed by a pooled `Box<FastForIn>`.
    #[inline]
    pub(crate) fn new_fast_for_in_boxed(
        object: JsObject,
        fast: Box<crate::builtins::object::for_in_iterator::FastForIn>,
    ) -> Self {
        Self {
            iterator: object,
            next_method: JsValue::undefined(),
            done: false,
            last_result: None,
            for_in: Some(fast),
            fast_value: None,
            fast_array_idx: u32::MAX,
        }
    }

    /// Returns `true` if this record is an inline zero-allocation dense array iterator.
    #[inline]
    pub(crate) const fn is_fast_array(&self) -> bool {
        self.fast_array_idx != u32::MAX
    }

    /// Materializes an inline `FastArrayIter` into a standard `ArrayIterator` object +
    /// intrinsic `next` method for slow-path operations (`IteratorPop`, sparse hole fallback,
    /// or custom `return` method added mid-loop).
    pub(crate) fn materialize_fast_array(&mut self, context: &Context) {
        if self.fast_array_idx == u32::MAX {
            return;
        }
        let idx = u64::from(self.fast_array_idx);
        let iter_obj = crate::builtins::array::ArrayIterator::create_array_iterator_at(
            self.iterator.clone(),
            crate::property::PropertyNameKind::Value,
            idx,
            self.done,
            context,
        );
        let next_fn = context
            .intrinsics()
            .objects()
            .iterator_prototypes()
            .array()
            .borrow()
            .properties()
            .get(&crate::property::PropertyKey::String(js_string!("next")))
            .and_then(|d| d.value().cloned())
            .unwrap_or_else(JsValue::undefined);
        self.iterator = iter_obj;
        self.next_method = next_fn;
        self.fast_array_idx = u32::MAX;
    }

    /// Ultra-fast fused in-place step for inline dense `Array` iteration, returning
    /// `Some(None)` on done, `Some(Some(val))` on yield, or `None` when the array has a
    /// hole / non-dense layout and must materialize.
    #[inline]
    pub(crate) fn try_step_fast_array_direct_value(
        &mut self,
        context: &Context,
    ) -> Option<Option<JsValue>> {
        if self.fast_array_idx == u32::MAX {
            return None;
        }
        if self.done {
            return Some(None);
        }
        let borrowed = unsafe { self.iterator.as_ref_fast() };
        let props = borrowed.properties();
        let len = props.storage[0]
            .as_i32()
            .and_then(|n| u32::try_from(n).ok())?;
        let idx = self.fast_array_idx;
        if idx >= len {
            self.done = true;
            return Some(None);
        }
        if let Some(val) = props.get_dense_property(idx) {
            self.fast_array_idx = idx + 1;
            self.done = false;
            return Some(Some(val));
        }
        if crate::builtins::Array::array_proto_chain_has_no_indices(context)
            && let Some(val) = props.get_fast_indexed_property(idx, true)
        {
            self.fast_array_idx = idx + 1;
            self.done = false;
            return Some(Some(val));
        }
        None
    }

    /// Returns any pooled [`FastForIn`] back to `vm`'s free list before dropping.
    #[inline]
    pub(crate) fn recycle_fast_for_in(&mut self, vm: &crate::vm::Vm) {
        if let Some(boxed) = self.for_in.take() {
            crate::builtins::object::for_in_iterator::FastForIn::recycle(boxed, vm);
        }
    }

    /// Get the `[[Iterator]]` field of the `IteratorRecord`.
    pub(crate) const fn iterator(&self) -> &JsObject {
        &self.iterator
    }

    /// Gets the `[[NextMethod]]` field of the `IteratorRecord`.
    pub(crate) const fn next_method(&self) -> &JsValue {
        &self.next_method
    }

    /// Gets the last result object of the iterator record.
    pub(crate) fn last_result_object(&self) -> JsObject {
        self.last_result
            .as_ref()
            .map_or_else(JsObject::with_null_proto, |r| r.object().clone())
    }

    /// Runs `f`, setting the `done` field of this `IteratorRecord` to `true` if `f` returns
    /// an error.
    fn set_done_on_err<R, F>(&mut self, f: F) -> JsResult<R>
    where
        F: FnOnce(&mut Self) -> JsResult<R>,
    {
        let result = f(self);
        if result.is_err() {
            self.done = true;
        }
        result
    }

    /// Gets the current value of the `IteratorRecord`.
    pub(crate) fn value(&mut self, context: &mut Context) -> JsResult<JsValue> {
        if let Some(fi) = &self.for_in {
            return Ok(fi.current_value());
        }
        if let Some(v) = &self.fast_value {
            return Ok(v.clone());
        }
        self.set_done_on_err(|iter| match &iter.last_result {
            Some(r) => r.value(context),
            None => Ok(JsValue::undefined()),
        })
    }

    /// Returns `true` if this record is backed by a [`FastForIn`] state.
    #[inline]
    pub(crate) const fn is_fast_for_in(&self) -> bool {
        self.for_in.is_some()
    }

    /// Returns a clone of the current value if backed by [`FastForIn`] or an inline
    /// fast iterator step.
    #[inline]
    pub(crate) fn fast_inline_value(&self) -> Option<JsValue> {
        if let Some(fi) = &self.for_in {
            return Some(fi.current_value());
        }
        self.fast_value.clone()
    }

    /// Ultra-fast fused in-place step for `FastForIn` returning `Some(None)` on done
    /// or `Some(Some(val))` directly without storing/re-cloning `current`.
    #[inline]
    pub(crate) fn try_step_fast_for_in_inline_value(
        &mut self,
        cur_epoch: u64,
        cache: &crate::vm::PropKeyCache,
    ) -> Option<Option<JsValue>> {
        let res = self
            .for_in
            .as_mut()?
            .try_step_fast_inline_value(cur_epoch, cache)?;
        self.done = res.is_none();
        Some(res)
    }

    /// Ultra-fast in-place step for `FastForIn` without borrowing `Context`.
    #[inline]
    pub(crate) fn try_step_fast_for_in_inline(
        &mut self,
        cur_epoch: u64,
        cache: &crate::vm::PropKeyCache,
    ) -> Option<bool> {
        let done = self.for_in.as_mut()?.try_step_fast_inline(cur_epoch, cache)?;
        self.done = done;
        Some(done)
    }

    /// Fast in-place step for a dense `ArrayIterator` whose `next_method` is the intrinsic
    /// `%ArrayIteratorPrototype%.next`, avoiding `{ value, done }` object allocation.
    #[inline]
    pub(crate) fn try_step_fast_array_inline(&mut self, context: &Context) -> Option<bool> {
        if self.for_in.is_some() {
            return None;
        }
        if self.fast_array_idx != u32::MAX {
            return match self.try_step_fast_array_direct_value(context)? {
                Some(val) => {
                    self.fast_value = Some(val);
                    self.last_result = None;
                    Some(false)
                }
                None => {
                    self.fast_value = Some(JsValue::undefined());
                    self.last_result = None;
                    Some(true)
                }
            };
        }
        let next_obj = self.next_method.as_object_borrowed()?;
        let native_call: fn(
            &JsObject,
            usize,
            &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
        ) -> JsResult<crate::object::internal_methods::CallValue> =
            crate::native_function::native_function_call;
        if !std::ptr::fn_addr_eq(next_obj.vtable().__call__, native_call) {
            return None;
        }
        let arr_iter_next: crate::native_function::NativeFunctionPointer =
            crate::builtins::array::ArrayIterator::next;
        let is_intrinsic_next = next_obj
            .downcast_ref::<crate::native_function::NativeFunctionObject>()
            .is_some_and(|nf| {
                nf.constructor.is_none()
                    && nf
                        .f
                        .as_fn_ptr()
                        .is_some_and(|p| std::ptr::fn_addr_eq(p, arr_iter_next))
            });
        if !is_intrinsic_next {
            return None;
        }
        let mut arr_iter = self
            .iterator
            .downcast_mut::<crate::builtins::array::ArrayIterator>()?;
        let step_res = arr_iter.try_step_dense_value(context)?;
        match step_res {
            Some(val) => {
                self.done = false;
                self.fast_value = Some(val);
                self.last_result = None;
                Some(false)
            }
            None => {
                self.done = true;
                self.fast_value = Some(JsValue::undefined());
                self.last_result = None;
                Some(true)
            }
        }
    }

    /// Get the `[[Done]]` field of the `IteratorRecord`.
    pub(crate) const fn done(&self) -> bool {
        self.done
    }

    /// Updates the current result value of this iterator record.
    pub(crate) fn update_result(&mut self, result: JsValue, context: &mut Context) -> JsResult<()> {
        self.fast_value = None;
        self.set_done_on_err(|iter| {
            // 3. If Type(result) is not Object, throw a TypeError exception.
            // 4. Return result.
            // `IteratorResult::from_value` does this for us.

            // `IteratorStep(iteratorRecord)`
            // https://tc39.es/ecma262/#sec-iteratorstep

            // 1. Let result be ? IteratorNext(iteratorRecord).
            let result = IteratorResult::from_value(result)?;
            // 2. Let done be ? IteratorComplete(result).
            // 3. If done is true, return false.
            iter.done = result.complete(context)?;

            iter.last_result = Some(result);

            Ok(())
        })
    }

    /// `IteratorNext ( iteratorRecord [ , value ] )`
    ///
    /// The abstract operation `IteratorNext` takes argument `iteratorRecord` (an `Iterator`
    /// Record) and optional argument `value` (an ECMAScript language value) and returns either a
    /// normal completion containing an `Object` or a throw completion.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-iteratornext
    pub(crate) fn next(
        &mut self,
        value: Option<&JsValue>,
        context: &mut Context,
    ) -> JsResult<IteratorResult> {
        // 1. If value is not present, then
        //     a. Let result be Completion(Call(iteratorRecord.[[NextMethod]], iteratorRecord.[[Iterator]])).
        // 2. Else,
        //     a. Let result be Completion(Call(iteratorRecord.[[NextMethod]], iteratorRecord.[[Iterator]], « value »)).
        // 3. If result is a throw completion, then
        //     a. Set iteratorRecord.[[Done]] to true.
        //     b. Return ? result.
        // 4. Set result to ! result.
        // 5. If result is not an Object, then
        //     a. Set iteratorRecord.[[Done]] to true.
        //     b. Throw a TypeError exception.
        // 6. Return result.
        // NOTE: In this case, `set_done_on_err` does all the heavylifting for us, which
        // simplifies the instructions below.
        if self.fast_array_idx != u32::MAX {
            self.materialize_fast_array(context);
        }
        self.set_done_on_err(|iter| {
            iter.next_method
                .call(
                    &iter.iterator.clone().into(),
                    value.map_or(&[], std::slice::from_ref),
                    context,
                )
                .and_then(IteratorResult::from_value)
        })
    }

    /// `IteratorStep ( iteratorRecord )`
    ///
    /// Updates the `IteratorRecord` and returns `true` if the next result record returned
    /// `done: true`, otherwise returns `false`. This differs slightly from the spec, but also
    /// simplifies some logic around iterators.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-iteratorstep
    pub(crate) fn step(&mut self, context: &mut Context) -> JsResult<bool> {
        if let Some(fi) = &mut self.for_in {
            match fi.step(context) {
                Ok(done) => {
                    self.done = done;
                    return Ok(done);
                }
                Err(err) => {
                    self.done = true;
                    return Err(err);
                }
            }
        }
        if let Some(done) = self.try_step_fast_array_inline(context) {
            return Ok(done);
        }
        if self.fast_array_idx != u32::MAX {
            self.materialize_fast_array(context);
        }
        self.fast_value = None;
        self.set_done_on_err(|iter| {
            // 1. Let result be ? IteratorNext(iteratorRecord).
            let result = iter.next(None, context)?;

            // 2. Let done be Completion(IteratorComplete(result)).
            // 3. If done is a throw completion, then
            //     a. Set iteratorRecord.[[Done]] to true.
            //     b. Return ? done.
            // 4. Set done to ! done.
            // 5. If done is true, then
            //     a. Set iteratorRecord.[[Done]] to true.
            //     b. Return done.
            iter.done = result.complete(context)?;

            iter.last_result = Some(result);

            // 6. Return result.
            Ok(iter.done)
        })
    }

    /// `IteratorStepValue ( iteratorRecord )`
    ///
    /// Updates the `IteratorRecord` and returns `Some(value)` if the next result record returned
    /// `done: true`, otherwise returns `None`.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-iteratorstepvalue
    pub(crate) fn step_value(&mut self, context: &mut Context) -> JsResult<Option<JsValue>> {
        // 1. Let result be ? IteratorStep(iteratorRecord).
        if self.step(context)? {
            // 2. If result is done, then
            //     a. Return done.
            Ok(None)
        } else {
            // 3. Let value be Completion(IteratorValue(result)).
            // 4. If value is a throw completion, then
            //     a. Set iteratorRecord.[[Done]] to true.
            // 5. Return ? value.
            self.value(context).map(Some)
        }
    }

    /// [`IfAbruptCloseIterator( value, iteratorRecord )`][spec], but
    /// adapted to be used inside `NativeCoroutine`.
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ifabruptcloseiterator
    pub(crate) fn if_abrupt_close_iterator(
        &self,
        completion: CompletionRecord,
        context: &mut Context,
    ) -> CoroutineState {
        // 1. Assert: value is a Completion Record.
        // 2. If value is an abrupt completion, return ? IteratorClose(iteratorRecord, value).
        // 3. Set value to ! value.
        match completion {
            CompletionRecord::Return(value) => {
                self.close(Ok(value), context).branch()?;
                CoroutineState::Break(Ok(()))
            }
            CompletionRecord::Throw(err) => self.close(Err(err), context).branch(),
            CompletionRecord::Normal(value) => CoroutineState::Continue(value),
        }
    }

    /// `IteratorClose ( iteratorRecord, completion )`
    ///
    /// The abstract operation `IteratorClose` takes arguments `iteratorRecord` (an
    /// [Iterator Record][Self]) and `completion` (a `Completion` Record) and returns a
    /// `Completion` Record. It is used to notify an iterator that it should perform any actions it
    /// would normally perform when it has reached its completed state.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    ///  [spec]: https://tc39.es/ecma262/#sec-iteratorclose
    pub(crate) fn close(
        &self,
        completion: JsResult<JsValue>,
        context: &mut Context,
    ) -> JsResult<JsValue> {
        if self.for_in.is_some() {
            return completion;
        }
        if self.fast_array_idx != u32::MAX {
            let ic_epoch = boa_gc::collection_epoch();
            let realm_addr = context.vm.frame().realm.addr() as usize;
            if OrdinaryObject::array_iter_next_if_intrinsic(context, ic_epoch, realm_addr).is_some()
            {
                return completion;
            }
            let mat = crate::builtins::array::ArrayIterator::create_array_iterator_at(
                self.iterator.clone(),
                crate::property::PropertyNameKind::Value,
                u64::from(self.fast_array_idx),
                self.done,
                context,
            );
            let inner_result = mat.get_method(js_string!("return"), context);
            let inner_result = match inner_result {
                Ok(Some(r)) => r.call(&mat.into(), &[], context),
                Ok(None) => return completion,
                Err(e) => {
                    completion?;
                    return Err(e);
                }
            };
            let completion = completion?;
            let inner_result = inner_result?;
            return if inner_result.is_object() {
                Ok(completion)
            } else {
                Err(JsNativeError::typ()
                    .with_message("inner result was not an object")
                    .into())
            };
        }
        // 1. Assert: Type(iteratorRecord.[[Iterator]]) is Object.

        // 2. Let iterator be iteratorRecord.[[Iterator]].
        let iterator = &self.iterator;

        // 3. Let innerResult be Completion(GetMethod(iterator, "return")).
        let inner_result = iterator.get_method(js_string!("return"), context);

        // 4. If innerResult.[[Type]] is normal, then
        let inner_result = match inner_result {
            Ok(inner_result) => {
                // a. Let return be innerResult.[[Value]].
                let r#return = inner_result;

                if let Some(r#return) = r#return {
                    // c. Set innerResult to Completion(Call(return, iterator)).
                    r#return.call(&iterator.clone().into(), &[], context)
                } else {
                    // b. If return is undefined, return ? completion.
                    return completion;
                }
            }
            Err(inner_result) => {
                // 5. If completion.[[Type]] is throw, return ? completion.
                completion?;

                // 6. If innerResult.[[Type]] is throw, return ? innerResult.
                return Err(inner_result);
            }
        };

        // 5. If completion.[[Type]] is throw, return ? completion.
        let completion = completion?;

        // 6. If innerResult.[[Type]] is throw, return ? innerResult.
        let inner_result = inner_result?;

        if inner_result.is_object() {
            // 8. Return ? completion.
            Ok(completion)
        } else {
            // 7. If Type(innerResult.[[Value]]) is not Object, throw a TypeError exception.
            Err(JsNativeError::typ()
                .with_message("inner result was not an object")
                .into())
        }
    }

    /// `IteratorToList ( iteratorRecord )`
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    ///  [spec]: https://tc39.es/ecma262/#sec-iteratortolist
    pub(crate) fn into_list(mut self, context: &mut Context) -> JsResult<Vec<JsValue>> {
        // 1. Let values be a new empty List.
        let mut values = Vec::new();

        // 2. Repeat,
        //     a. Let next be ? IteratorStepValue(iteratorRecord).
        while let Some(value) = self.step_value(context)? {
            // c. Append next to values.
            values.push(value);
        }

        //     b. If next is done, then
        //         i. Return values.
        Ok(values)
    }
}

/// `GetIteratorDirect ( obj )`
///
/// The abstract operation `GetIteratorDirect` takes argument `obj` (an Object)
/// and returns either a normal completion containing an Iterator Record or a
/// throw completion.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-getiteratordirect
pub(crate) fn get_iterator_direct(
    obj: &JsObject,
    context: &mut Context,
) -> JsResult<IteratorRecord> {
    // 1. Let nextMethod be ? Get(obj, "next").
    let next_method = obj.get(js_string!("next"), context)?;
    // 2. Let iteratorRecord be the Iterator Record { [[Iterator]]: obj, [[NextMethod]]: nextMethod, [[Done]]: false }.
    // 3. Return iteratorRecord.
    Ok(IteratorRecord::new(obj.clone(), next_method))
}

/// `GetIteratorFlattenable ( obj, stringHandling )`
///
/// The abstract operation `GetIteratorFlattenable` takes arguments `obj` (an ECMAScript
/// language value) and `stringHandling` (iterate-strings or reject-strings) and returns
/// either a normal completion containing an Iterator Record or a throw completion.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-getiteratorflattenable
pub(crate) fn get_iterator_flattenable(
    obj: &JsValue,
    iterate_strings: bool,
    context: &mut Context,
) -> JsResult<IteratorRecord> {
    // 1. If obj is not an Object, then
    if !obj.is_object() {
        // a. If stringHandling is reject-strings or obj is not a String, throw a TypeError exception.
        if !iterate_strings || !obj.is_string() {
            return Err(JsNativeError::typ()
                .with_message("GetIteratorFlattenable: value is not an object")
                .into());
        }
    }

    // 2. Let method be ? GetMethod(obj, @@iterator).
    let method = obj.get_method(JsSymbol::iterator(), context)?;

    match method {
        // 3. If method is undefined, then
        None => {
            // a. Let iterator be obj.
            let iterator = obj.as_object().ok_or_else(|| {
                JsNativeError::typ()
                    .with_message("GetIteratorFlattenable: value is not iterable and not an object")
            })?;

            // b. Return ? GetIteratorDirect(iterator).
            get_iterator_direct(&iterator, context)
        }
        // 4. Else,
        Some(method) => {
            // a. Let iterator be ? Call(method, obj).
            let iterator = method.call(obj, &[], context)?;

            // b. If iterator is not an Object, throw a TypeError exception.
            let iterator_obj = iterator.as_object().ok_or_else(|| {
                JsNativeError::typ()
                    .with_message("GetIteratorFlattenable: iterator result is not an object")
            })?;

            // c. Return ? GetIteratorDirect(iterator).
            get_iterator_direct(&iterator_obj, context)
        }
    }
}
