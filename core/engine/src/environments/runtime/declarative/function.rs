use boa_ast::scope::Scope;
use boa_gc::{Finalize, GcRefCell, Trace, custom_trace};
use std::cell::RefCell;

use crate::{JsNativeError, JsObject, JsResult, JsValue, builtins::function::OrdinaryFunction};

/// Inline-first storage for function environment bindings so small closures
/// (`<= 4` bindings) avoid a separate heap `Vec` allocation per call.
#[derive(Debug, Finalize)]
enum BindingsStorage {
    Inline([Option<JsValue>; 4], u8),
    Heap(Vec<Option<JsValue>>),
}

unsafe impl Trace for BindingsStorage {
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
        match this {
            Self::Inline(arr, len) => {
                for slot in &arr[..usize::from(*len)] {
                    mark(slot);
                }
            }
            Self::Heap(vec) => mark(vec),
        }
    });
}

impl BindingsStorage {
    #[inline]
    fn new(count: u32) -> Self {
        if count <= 4 {
            Self::Inline([None, None, None, None], count as u8)
        } else {
            Self::Heap(vec![None; count as usize])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Option<JsValue>] {
        match self {
            Self::Inline(arr, len) => &arr[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [Option<JsValue>] {
        match self {
            Self::Inline(arr, len) => &mut arr[..usize::from(*len)],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline(_, len) => usize::from(*len),
            Self::Heap(vec) => vec.len(),
        }
    }

    fn resize_none(&mut self, new_len: usize) {
        match self {
            Self::Inline(arr, len) => {
                let cur = usize::from(*len);
                if new_len <= cur {
                    return;
                }
                if new_len <= 4 {
                    *len = new_len as u8;
                } else {
                    let mut v = Vec::with_capacity(new_len);
                    for slot in &mut arr[..cur] {
                        v.push(slot.take());
                    }
                    v.resize(new_len, None);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(vec) => {
                if new_len > vec.len() {
                    vec.resize(new_len, None);
                }
            }
        }
    }
}

#[derive(Debug, Finalize)]
pub(crate) struct FunctionEnvironment {
    bindings: GcRefCell<BindingsStorage>,
    /// Lazily allocated `(deletable_bindings, deleted_bindings)` pair, populated only when
    /// direct sloppy `eval` extends the function environment at runtime.
    eval_deletable: RefCell<Option<Box<(Vec<bool>, Vec<bool>)>>>,
    slots: FunctionSlots,

    // Safety: Nothing in `Scope` needs tracing.
    scope: Scope,
}

unsafe impl Trace for FunctionEnvironment {
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        FunctionSlots::has_custom_finalizer()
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
        mark(&this.bindings);
        mark(&this.slots);
    });
}

impl FunctionEnvironment {
    /// Creates a new `FunctionEnvironment`.
    pub(crate) fn new(bindings_count: u32, slots: FunctionSlots, scope: Scope) -> Self {
        Self {
            bindings: GcRefCell::new(BindingsStorage::new(bindings_count)),
            eval_deletable: RefCell::new(None),
            slots,
            scope,
        }
    }

    /// Gets the slots of this function environment.
    pub(crate) const fn slots(&self) -> &FunctionSlots {
        &self.slots
    }

    /// Gets the compile time environment of this function environment.
    pub(crate) const fn compile(&self) -> &Scope {
        &self.scope
    }

    /// Gets the binding value from the environment by it's index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range or not initialized.
    #[track_caller]
    pub(crate) fn get(&self, index: u32) -> Option<JsValue> {
        self.bindings.borrow().as_slice()[index as usize].clone()
    }

    /// Sets the binding value from the environment by index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range.
    #[track_caller]
    pub(crate) fn set(&self, index: u32, value: JsValue) {
        self.bindings.borrow_mut().as_mut_slice()[index as usize] = Some(value);
    }

    /// Updates an initialized binding in-place with a single mutable borrow.
    #[inline]
    pub(crate) fn try_update_in_place<F>(&self, index: u32, f: F) -> bool
    where
        F: FnOnce(&JsValue) -> Option<JsValue>,
    {
        let mut bindings = self.bindings.borrow_mut();
        if let Some(slot) = bindings
            .as_mut_slice()
            .get_mut(index as usize)
            .and_then(Option::as_mut)
            && let Some(new_val) = f(slot)
        {
            *slot = new_val;
            return true;
        }
        false
    }

    pub(crate) fn extend_from_compile(&self) {
        let compile_bindings_len = self.scope.num_bindings() as usize;
        let mut bindings = self.bindings.borrow_mut();
        let bindings_len = bindings.len();

        if compile_bindings_len <= bindings_len {
            return;
        }

        bindings.resize_none(compile_bindings_len);

        let mut guard = self.eval_deletable.borrow_mut();
        let (deletable_bindings, _) =
            &mut **guard.get_or_insert_with(|| Box::new((Vec::new(), Vec::new())));
        if deletable_bindings.len() < bindings_len {
            deletable_bindings.resize(bindings_len, false);
        }
        deletable_bindings.resize(compile_bindings_len, true);
    }

    pub(crate) fn is_deleted_binding(&self, index: u32) -> bool {
        self.eval_deletable
            .borrow()
            .as_deref()
            .and_then(|(_, deleted)| deleted.get(index as usize).copied())
            .unwrap_or_default()
    }

    #[track_caller]
    pub(crate) fn restore_deleted_binding(&self, index: u32) {
        let index = index as usize;
        if let Some(pair) = self.eval_deletable.borrow_mut().as_deref_mut()
            && let Some(deleted) = pair.1.get_mut(index)
        {
            *deleted = false;
        }
    }

    #[track_caller]
    pub(crate) fn delete_binding(&self, index: u32) -> bool {
        let index = index as usize;
        let mut guard = self.eval_deletable.borrow_mut();
        let Some(pair) = guard.as_deref_mut() else {
            return false;
        };

        if pair.1.get(index).copied().unwrap_or_default() {
            return true;
        }

        if !pair.0.get(index).copied().unwrap_or_default() {
            return false;
        }

        self.bindings.borrow_mut().as_mut_slice()[index] = None;
        if pair.1.len() <= index {
            pair.1.resize(index + 1, false);
        }
        pair.1[index] = true;
        true
    }

    /// `BindThisValue`
    ///
    /// Sets the given value as the `this` binding of the environment.
    /// Returns `false` if the `this` binding has already been initialized.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-bindthisvalue
    pub(crate) fn bind_this_value(&self, value: JsObject) -> JsResult<()> {
        let mut this = self.slots.this.borrow_mut();
        match &*this {
            ThisBindingStatus::Lexical => {
                unreachable!("1. Assert: envRec.[[ThisBindingStatus]] is not lexical.")
            }
            ThisBindingStatus::Initialized(_) => {
                // 2. If envRec.[[ThisBindingStatus]] is initialized, throw a ReferenceError exception.
                return Err(JsNativeError::reference()
                    .with_message("cannot reinitialize `this` binding")
                    .into());
            }
            ThisBindingStatus::Uninitialized => {
                // 3. Set envRec.[[ThisValue]] to V.
                // 4. Set envRec.[[ThisBindingStatus]] to initialized.
                *this = ThisBindingStatus::Initialized(value.into());
            }
        }

        // 5. Return V.
        Ok(())
    }

    /// `HasSuperBinding`
    ///
    /// Returns `true` if the environment has a `super` binding.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-hassuperbinding
    ///
    /// # Panics
    ///
    /// Panics if the function object of the environment is not a function.
    #[track_caller]
    pub(crate) fn has_super_binding(&self) -> bool {
        // 1.If envRec.[[ThisBindingStatus]] is lexical, return false.
        if matches!(&*self.slots.this.borrow(), ThisBindingStatus::Lexical) {
            return false;
        }

        // 2. If envRec.[[FunctionObject]].[[HomeObject]] is undefined, return false; otherwise, return true.
        self.slots
            .function_object
            .downcast_ref::<OrdinaryFunction>()
            .expect("function object must be function")
            .get_home_object()
            .is_some()
    }

    /// `HasThisBinding`
    ///
    /// Returns `true` if the environment has a `this` binding.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-hasthisbinding
    pub(crate) fn has_this_binding(&self) -> bool {
        // 1. If envRec.[[ThisBindingStatus]] is lexical, return false; otherwise, return true.
        !matches!(&*self.slots.this.borrow(), ThisBindingStatus::Lexical)
    }

    /// `GetThisBinding`
    ///
    /// Returns the `this` binding of the current environment.
    ///
    /// Differs slightly from the spec where lexical this (arrow functions) doesn't get asserted,
    /// but instead is returned as `None`.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-getthisbinding
    pub(crate) fn get_this_binding(&self) -> JsResult<Option<JsValue>> {
        match &*self.slots.this.borrow() {
            ThisBindingStatus::Lexical => Ok(None),
            // 2. If envRec.[[ThisBindingStatus]] is uninitialized, throw a ReferenceError exception.
            ThisBindingStatus::Uninitialized => Err(JsNativeError::reference()
                .with_message(
                    "Must call super constructor in derived \
                    class before accessing 'this' or returning from derived constructor",
                )
                .into()),
            // 3. Return envRec.[[ThisValue]].
            ThisBindingStatus::Initialized(this) => Ok(Some(this.clone())),
        }
    }
}

/// Describes the status of a `this` binding in function environments.
#[derive(Clone, Debug, Finalize)]
pub(crate) enum ThisBindingStatus {
    /// Function doesn't have a `this` binding. (arrow functions and async arrow functions)
    Lexical,
    /// Function has a `this` binding, but is uninitialized. (derived constructors)
    Uninitialized,
    /// Function has an initialized `this` binding. (base constructors and most callable objects)
    Initialized(JsValue),
}

unsafe impl Trace for ThisBindingStatus {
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
        match this {
            Self::Initialized(obj) => mark(obj),
            Self::Lexical | Self::Uninitialized => {}
        }
    });
}

/// Holds the internal slots of a function environment.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct FunctionSlots {
    /// The `[[ThisValue]]` and `[[ThisBindingStatus]]`  internal slots.
    this: GcRefCell<ThisBindingStatus>,

    /// The `[[FunctionObject]]` internal slot.
    function_object: JsObject,

    /// The `[[NewTarget]]` internal slot.
    new_target: Option<JsObject>,
}

impl FunctionSlots {
    /// Creates a new `FunctionSluts`.
    pub(crate) fn new(
        this: ThisBindingStatus,
        function_object: JsObject,
        new_target: Option<JsObject>,
    ) -> Self {
        Self {
            this: GcRefCell::new(this),
            function_object,
            new_target,
        }
    }

    /// Returns the value of the `[[FunctionObject]]` internal slot.
    pub(crate) const fn function_object(&self) -> &JsObject {
        &self.function_object
    }

    /// Returns the value of the `[[NewTarget]]` internal slot.
    pub(crate) const fn new_target(&self) -> Option<&JsObject> {
        self.new_target.as_ref()
    }
}
