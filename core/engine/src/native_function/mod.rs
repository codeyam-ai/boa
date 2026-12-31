//! Boa's wrappers for native Rust functions to be compatible with ECMAScript calls.
//!
//! [`NativeFunction`] is the main type of this module, providing APIs to create native callables
//! from native Rust functions and closures.

use std::cell::RefCell;

use boa_gc::{Finalize, Gc, Trace, custom_trace};
use boa_string::JsString;

use crate::job::NativeAsyncJob;
use crate::object::internal_methods::InternalMethodCallContext;
use crate::value::JsVariant;
use crate::{
    Context, JsNativeError, JsObject, JsResult, JsValue,
    builtins::{OrdinaryObject, function::ConstructorKind},
    context::intrinsics::StandardConstructors,
    object::{
        FunctionObjectBuilder, JsData, JsFunction, JsPromise,
        internal_methods::{
            CallValue, InternalObjectMethods, ORDINARY_INTERNAL_METHODS,
            get_prototype_from_constructor,
        },
    },
    realm::Realm,
};

mod continuation;

pub(crate) use continuation::{CoroutineBranch, CoroutineState, NativeCoroutine};

/// The required signature for all native built-in function pointers.
///
/// # Arguments
///
/// - The first argument represents the `this` variable of every ECMAScript function.
///
/// - The second argument represents the list of all arguments passed to the function.
///
/// - The last argument is the engine [`Context`].
pub type NativeFunctionPointer = fn(&JsValue, &[JsValue], &mut Context) -> JsResult<JsValue>;

/// Fast 0-argument unboxed native function pointer. Returning `None` falls back to the general
/// `NativeFunctionPointer`.
pub type FastNativeFn0 = fn() -> Option<JsResult<JsValue>>;

/// Fast 1-argument unboxed `i32` native function pointer. Returning `None` falls back to the
/// general `NativeFunctionPointer`.
pub type FastNativeFn1I32 = fn(i32) -> Option<JsResult<JsValue>>;

/// Fast 1-argument borrowed `&JsString` native function pointer. Returning `None` falls back to
/// the general `NativeFunctionPointer`.
pub type FastNativeFn1Str = fn(&JsString) -> Option<JsResult<JsValue>>;

/// Fast 2-argument unboxed `(i32, bool)` native function pointer. Returning `None` falls back to
/// the general `NativeFunctionPointer`.
pub type FastNativeFn2I32Bool = fn(i32, bool) -> Option<JsResult<JsValue>>;

/// Fast 2-argument unboxed `(i32, &JsString)` native function pointer. Returning `None` falls back
/// to the general `NativeFunctionPointer`.
pub type FastNativeFn2I32Str = fn(i32, &JsString) -> Option<JsResult<JsValue>>;

/// Fast 3-argument unboxed `(i32, i32, bool)` native function pointer. Returning `None` falls back
/// to the general `NativeFunctionPointer`.
pub type FastNativeFn3I32I32Bool = fn(i32, i32, bool) -> Option<JsResult<JsValue>>;

/// Fast 3-argument unboxed `(i32, &JsString, &JsString)` native function pointer. Returning `None`
/// falls back to the general `NativeFunctionPointer`.
pub type FastNativeFn3I32StrStr = fn(i32, &JsString, &JsString) -> Option<JsResult<JsValue>>;

/// Fast stack-slice native function pointer invoked directly on a borrowed stack argument slice
/// without `ArrayVec` copying, shadow-stack pushes, or realm swaps when called in-realm.
pub type FastNativeSliceFn = fn(&[JsValue], &mut Context) -> JsResult<JsValue>;

/// Compact, copyable fast-dispatch descriptor for host natives registered via fixed-arity or
/// stack-slice entrypoints.
#[derive(Clone, Copy)]
pub(crate) enum FastNativeDispatch {
    Fn0(FastNativeFn0),
    F64_1(fn(f64) -> f64),
    I32_1(FastNativeFn1I32),
    Str1(FastNativeFn1Str),
    I32Bool(FastNativeFn2I32Bool),
    I32Str(FastNativeFn2I32Str),
    I32I32Bool(FastNativeFn3I32I32Bool),
    I32StrStr(FastNativeFn3I32StrStr),
    Slice(FastNativeSliceFn),
}

impl FastNativeDispatch {
    /// Attempts to invoke a non-context unboxed fast native directly from borrowed argument
    /// references without touching `Context` or cloning arguments. Returns `None` when the
    /// variant requires `Context`, argument types do not match, or the handler requested fallback.
    #[inline]
    pub(crate) fn try_call_no_ctx(
        self,
        a0: Option<&JsValue>,
        a1: Option<&JsValue>,
        a2: Option<&JsValue>,
    ) -> Option<JsResult<JsValue>> {
        #[inline(always)]
        fn exact_i32(v: &JsValue) -> Option<i32> {
            if let Some(i) = v.as_i32() {
                return Some(i);
            }
            let n = v.as_number()?;
            let i = n as i32;
            if f64::from(i) == n { Some(i) } else { None }
        }
        match self {
            Self::Fn0(f) => f(),
            Self::F64_1(f) => Some(Ok(JsValue::new(f(a0?.as_number_cheap()?)))),
            Self::I32_1(f) => f(exact_i32(a0?)?),
            Self::Str1(f) => f(&a0?.as_string()?),
            Self::I32Bool(f) => {
                let id = exact_i32(a0?)?;
                let flag = a1.is_some_and(JsValue::to_boolean);
                f(id, flag)
            }
            Self::I32Str(f) => {
                let id = exact_i32(a0?)?;
                let s = a1?.as_string()?;
                f(id, &s)
            }
            Self::I32I32Bool(f) => {
                let id = exact_i32(a0?)?;
                let dir = match a1 {
                    Some(v) => exact_i32(v)?,
                    None => 1,
                };
                let flag = a2.is_some_and(JsValue::to_boolean);
                f(id, dir, flag)
            }
            Self::I32StrStr(f) => {
                let id = exact_i32(a0?)?;
                let s1 = a1?.as_string()?;
                let s2 = a2?.as_string()?;
                f(id, &s1, &s2)
            }
            Self::Slice(_) => None,
        }
    }
}

trait TraceableClosure: Trace {
    fn call(&self, this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue>;
}

#[derive(Trace, Finalize)]
struct Closure<F, T>
where
    F: Fn(&JsValue, &[JsValue], &T, &mut Context) -> JsResult<JsValue>,
    T: Trace,
{
    // SAFETY: `NativeFunction`'s safe API ensures only `Copy` closures are stored; its unsafe API,
    // on the other hand, explains the invariants to hold in order for this to be safe, shifting
    // the responsibility to the caller.
    #[unsafe_ignore_trace]
    f: F,
    captures: T,
}

impl<F, T> TraceableClosure for Closure<F, T>
where
    F: Fn(&JsValue, &[JsValue], &T, &mut Context) -> JsResult<JsValue>,
    T: Trace,
{
    fn call(&self, this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        (self.f)(this, args, &self.captures, context)
    }
}

#[derive(Clone, Debug, Finalize)]
/// The data of an object containing a `NativeFunction`.
pub struct NativeFunctionObject {
    /// The rust function.
    pub(crate) f: NativeFunction,

    /// JavaScript name of the function.
    pub(crate) name: JsString,

    /// The kind of the function constructor if it is a constructor.
    pub(crate) constructor: Option<ConstructorKind>,

    /// The [`Realm`] in which the function is defined, or `None` if the realm is uninitialized.
    pub(crate) realm: Option<Realm>,
}

// SAFETY: this traces all fields that need to be traced by the GC.
unsafe impl Trace for NativeFunctionObject {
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
        mark(&this.f);
        mark(&this.realm);
    });
}

impl JsData for NativeFunctionObject {
    fn internal_methods(&self) -> &'static InternalObjectMethods {
        static FUNCTION: InternalObjectMethods = InternalObjectMethods {
            __call__: native_function_call,
            ..ORDINARY_INTERNAL_METHODS
        };

        static CONSTRUCTOR: InternalObjectMethods = InternalObjectMethods {
            __call__: native_function_call,
            __construct__: native_function_construct,
            ..ORDINARY_INTERNAL_METHODS
        };

        if self.constructor.is_some() {
            &CONSTRUCTOR
        } else {
            &FUNCTION
        }
    }
}

/// A callable Rust function that can be invoked by the engine.
///
/// `NativeFunction` functions are divided in two:
/// - Function pointers a.k.a common functions (see [`NativeFunctionPointer`]).
/// - Closure functions that can capture the current environment.
///
/// # Caveats
///
/// By limitations of the Rust language, the garbage collector currently cannot inspect closures
/// in order to trace their captured variables. This means that only [`Copy`] closures are 100% safe
/// to use. All other closures can also be stored in a `NativeFunction`, albeit by using an `unsafe`
/// API, but note that passing closures implicitly capturing traceable types could cause
/// **Undefined Behaviour**.
#[derive(Clone, Finalize)]
pub struct NativeFunction {
    inner: Inner,
}

#[derive(Clone)]
enum Inner {
    PointerFn(NativeFunctionPointer),
    FastNative {
        fast: FastNativeDispatch,
        fallback: NativeFunctionPointer,
    },
    Closure(Gc<dyn TraceableClosure>),
}

// Manual implementation because deriving `Trace` triggers the `single_use_lifetimes` lint.
// SAFETY: Only closures can contain `Trace` captures, so this implementation is safe.
unsafe impl Trace for NativeFunction {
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
        if let Inner::Closure(c) = &this.inner {
            mark(c);
        }
    });
}

impl std::fmt::Debug for NativeFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeFunction").finish_non_exhaustive()
    }
}

impl NativeFunction {
    /// Creates a `NativeFunction` from a function pointer.
    #[inline]
    pub fn from_fn_ptr(function: NativeFunctionPointer) -> Self {
        Self {
            inner: Inner::PointerFn(function),
        }
    }

    /// Creates a `NativeFunction` with a zero-argument unboxed fast path and a general fallback.
    #[inline]
    pub fn from_fast_fn0(fast: FastNativeFn0, fallback: NativeFunctionPointer) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::Fn0(fast),
                fallback,
            },
        }
    }

    /// Creates a `NativeFunction` with a 1-arg `f64 -> f64` pure numeric fast path and a general
    /// fallback (used by unary `Math.*` builtins).
    #[inline]
    pub(crate) fn from_fast_f64_1(fast: fn(f64) -> f64, fallback: NativeFunctionPointer) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::F64_1(fast),
                fallback,
            },
        }
    }

    /// Creates a `NativeFunction` with a 1-arg `i32` unboxed fast path and a general fallback.
    #[inline]
    pub fn from_fast_i32_1(fast: FastNativeFn1I32, fallback: NativeFunctionPointer) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::I32_1(fast),
                fallback,
            },
        }
    }

    /// Creates a `NativeFunction` with a 1-arg `&JsString` fast path and a general fallback.
    #[inline]
    pub fn from_fast_str_1(fast: FastNativeFn1Str, fallback: NativeFunctionPointer) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::Str1(fast),
                fallback,
            },
        }
    }

    /// Creates a `NativeFunction` with a 2-arg `(i32, bool)` unboxed fast path and a fallback.
    #[inline]
    pub fn from_fast_i32_bool(fast: FastNativeFn2I32Bool, fallback: NativeFunctionPointer) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::I32Bool(fast),
                fallback,
            },
        }
    }

    /// Creates a `NativeFunction` with a 2-arg `(i32, &JsString)` unboxed fast path and a fallback.
    #[inline]
    pub fn from_fast_i32_str(fast: FastNativeFn2I32Str, fallback: NativeFunctionPointer) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::I32Str(fast),
                fallback,
            },
        }
    }

    /// Creates a `NativeFunction` with a 3-arg `(i32, i32, bool)` unboxed fast path and a fallback.
    #[inline]
    pub fn from_fast_i32_i32_bool(
        fast: FastNativeFn3I32I32Bool,
        fallback: NativeFunctionPointer,
    ) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::I32I32Bool(fast),
                fallback,
            },
        }
    }

    /// Creates a `NativeFunction` with a 3-arg `(i32, &JsString, &JsString)` unboxed fast path
    /// and a fallback.
    #[inline]
    pub fn from_fast_i32_str_str(
        fast: FastNativeFn3I32StrStr,
        fallback: NativeFunctionPointer,
    ) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::I32StrStr(fast),
                fallback,
            },
        }
    }

    /// Creates a `NativeFunction` with a stack-slice fast path (no `ArrayVec` copy or shadow-stack
    /// churn when called in-realm) and a general fallback.
    #[inline]
    pub fn from_fast_slice(fast: FastNativeSliceFn, fallback: NativeFunctionPointer) -> Self {
        Self {
            inner: Inner::FastNative {
                fast: FastNativeDispatch::Slice(fast),
                fallback,
            },
        }
    }

    /// Returns the fast-native dispatch descriptor if this `NativeFunction` was registered via a
    /// fast-arity or stack-slice constructor.
    #[inline]
    pub(crate) const fn fast_dispatch(&self) -> Option<FastNativeDispatch> {
        match self.inner {
            Inner::FastNative { fast, .. } => Some(fast),
            Inner::PointerFn(_) | Inner::Closure(_) => None,
        }
    }

    /// Returns the raw function pointer if this `NativeFunction` wraps a plain or fast-dispatched
    /// function pointer.
    #[inline]
    pub(crate) const fn as_fn_ptr(&self) -> Option<NativeFunctionPointer> {
        match self.inner {
            Inner::PointerFn(f) | Inner::FastNative { fallback: f, .. } => Some(f),
            Inner::Closure(_) => None,
        }
    }

    /// Returns `true` if this `NativeFunction` wraps the exact function pointer `function`.
    #[inline]
    pub(crate) fn is_fn_ptr(&self, function: NativeFunctionPointer) -> bool {
        matches!(
            self.inner,
            Inner::PointerFn(ptr) | Inner::FastNative { fallback: ptr, .. }
                if std::ptr::fn_addr_eq(ptr, function)
        )
    }

    /// Creates a `NativeFunction` from a function returning a [`Future`]-like.
    ///
    /// The returned `NativeFunction` will return an ECMAScript `Promise` that will be fulfilled
    /// or rejected when the returned `Future` completes.
    ///
    /// If you only need to convert a `Future`-like into a [`JsPromise`], see
    /// [`JsPromise::from_async_fn`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::cell::RefCell;
    /// # use boa_engine::{
    /// #   JsValue,
    /// #   Context,
    /// #   JsResult,
    /// #   NativeFunction,
    /// #   JsArgs,
    /// # };
    /// async fn test(
    ///     _this: &JsValue,
    ///     args: &[JsValue],
    ///     context: &RefCell<&mut Context>,
    /// ) -> JsResult<JsValue> {
    ///     let arg = args.get_or_undefined(0).clone();
    ///     std::future::ready(()).await;
    ///     let value = arg.to_u32(&mut context.borrow_mut())?;
    ///     Ok(JsValue::from(value * 2))
    /// }
    /// NativeFunction::from_async_fn(test);
    /// ```
    pub fn from_async_fn<F>(f: F) -> Self
    where
        F: AsyncFn(&JsValue, &[JsValue], &RefCell<&mut Context>) -> JsResult<JsValue> + 'static,
        F: Copy,
    {
        Self::from_copy_closure(move |this, args, context| {
            let (promise, resolvers) = JsPromise::new_pending(context);
            let this = this.clone();
            let args = args.to_vec();

            context.enqueue_job(
                NativeAsyncJob::new(async move |context| {
                    let result = f(&this, &args, context).await;

                    let context = &mut context.borrow_mut();
                    match result {
                        Ok(v) => resolvers.resolve.call(&JsValue::undefined(), &[v], context),
                        Err(e) => {
                            let e = e.into_opaque(context)?;
                            resolvers.reject.call(&JsValue::undefined(), &[e], context)
                        }
                    }
                })
                .into(),
            );

            Ok(promise.into())
        })
    }

    /// Creates a `NativeFunction` from a `Copy` closure.
    pub fn from_copy_closure<F>(closure: F) -> Self
    where
        F: Fn(&JsValue, &[JsValue], &mut Context) -> JsResult<JsValue> + Copy + 'static,
    {
        // SAFETY: The `Copy` bound ensures there are no traceable types inside the closure.
        unsafe { Self::from_closure(closure) }
    }

    /// Creates a `NativeFunction` from a `Copy` closure and a list of traceable captures.
    pub fn from_copy_closure_with_captures<F, T>(closure: F, captures: T) -> Self
    where
        F: Fn(&JsValue, &[JsValue], &T, &mut Context) -> JsResult<JsValue> + Copy + 'static,
        T: Trace + 'static,
    {
        // SAFETY: The `Copy` bound ensures there are no traceable types inside the closure.
        unsafe { Self::from_closure_with_captures(closure, captures) }
    }

    /// Creates a new `NativeFunction` from a closure.
    ///
    /// # Safety
    ///
    /// Passing a closure that contains a captured variable that needs to be traced by the garbage
    /// collector could cause an use after free, memory corruption or other kinds of **Undefined
    /// Behaviour**. See <https://github.com/Manishearth/rust-gc/issues/50> for a technical explanation
    /// on why that is the case.
    pub unsafe fn from_closure<F>(closure: F) -> Self
    where
        F: Fn(&JsValue, &[JsValue], &mut Context) -> JsResult<JsValue> + 'static,
    {
        // SAFETY: The caller must ensure the invariants of the closure hold.
        unsafe {
            Self::from_closure_with_captures(
                move |this, args, (), context| closure(this, args, context),
                (),
            )
        }
    }

    /// Create a new `NativeFunction` from a closure and a list of traceable captures.
    ///
    /// # Safety
    ///
    /// Passing a closure that contains a captured variable that needs to be traced by the garbage
    /// collector could cause an use after free, memory corruption or other kinds of **Undefined
    /// Behaviour**. See <https://github.com/Manishearth/rust-gc/issues/50> for a technical explanation
    /// on why that is the case.
    pub unsafe fn from_closure_with_captures<F, T>(closure: F, captures: T) -> Self
    where
        F: Fn(&JsValue, &[JsValue], &T, &mut Context) -> JsResult<JsValue> + 'static,
        T: Trace + 'static,
    {
        // Hopefully, this unsafe operation will be replaced by the `CoerceUnsized` API in the
        // future: https://github.com/rust-lang/rust/issues/18598
        let ptr = Gc::into_raw(Gc::new(Closure {
            f: closure,
            captures,
        }));
        // SAFETY: The pointer returned by `into_raw` is only used to coerce to a trait object,
        // meaning this is safe.
        unsafe {
            Self {
                inner: Inner::Closure(Gc::from_raw(ptr)),
            }
        }
    }

    /// Calls this `NativeFunction`, forwarding the arguments to the corresponding function.
    #[inline]
    pub fn call(
        &self,
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        match self.inner {
            Inner::PointerFn(f) => f(this, args, context),
            Inner::FastNative { fast, fallback } => {
                if let FastNativeDispatch::Slice(f) = fast {
                    return f(args, context);
                }
                if let Some(res) = fast.try_call_no_ctx(args.first(), args.get(1), args.get(2)) {
                    return res;
                }
                fallback(this, args, context)
            }
            Inner::Closure(ref c) => c.call(this, args, context),
        }
    }

    /// Converts this `NativeFunction` into a `JsFunction` without setting its name or length.
    ///
    /// Useful to create functions that will only be used once, such as callbacks.
    #[must_use]
    pub fn to_js_function(self, realm: &Realm) -> JsFunction {
        FunctionObjectBuilder::new(realm, self).build()
    }
}

/// Call this object.
///
/// # Panics
///
/// Panics if the object is currently mutably borrowed.
// <https://tc39.es/ecma262/#sec-built-in-function-objects-call-thisargument-argumentslist>
pub(crate) fn native_function_call(
    obj: &JsObject,
    argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    enum NativeArgs {
        Inline(arrayvec::ArrayVec<JsValue, 8>),
        Heap(Vec<JsValue>),
    }

    impl NativeArgs {
        #[inline]
        fn as_slice(&self) -> &[JsValue] {
            match self {
                Self::Inline(v) => v.as_slice(),
                Self::Heap(v) => v.as_slice(),
            }
        }
    }

    let args = if argument_count <= 8 {
        NativeArgs::Inline(
            context
                .vm
                .stack
                .calling_convention_pop_arguments_inline::<8>(argument_count),
        )
    } else {
        NativeArgs::Heap(
            context
                .vm
                .stack
                .calling_convention_pop_arguments(argument_count),
        )
    };
    let _func = context.vm.stack.pop();
    let this = context.vm.stack.pop();

    // We technically don't need this since native functions don't push any new frames to the
    // vm, but we'll eventually have to combine the native stack with the vm stack.
    context.check_runtime_limits()?;
    let this_function_object = obj.clone();

    let (function, name, constructor, mut realm) = {
        let nf = obj
            .downcast_ref::<NativeFunctionObject>()
            .expect("the object should be a native function object");
        (
            nf.f.clone(),
            nf.name.clone(),
            nf.constructor,
            nf.realm.clone(),
        )
    };

    let frame_depth = context.vm.frames.len();
    let pc = context.vm.frame().pc;
    let native_source_info = context.native_source_info();
    context
        .vm
        .shadow_stack
        .push_native(frame_depth, pc, name, native_source_info);

    if let Some(ref mut realm) = realm {
        context.swap_realm(realm);
    }
    context.vm.native_active_function = Some(this_function_object);

    let result = if constructor.is_some() {
        function.call(&JsValue::undefined(), args.as_slice(), context)
    } else {
        function.call(&this, args.as_slice(), context)
    }
    .map_err(|err| err.inject_realm(context.realm().clone()));

    context.vm.native_active_function = None;
    if let Some(ref mut realm) = realm {
        context.swap_realm(realm);
    }

    context.vm.shadow_stack.pop_native();

    context.vm.stack.push(result?);

    Ok(CallValue::Complete)
}

/// Construct an instance of this object with the specified arguments.
///
/// # Panics
///
/// Panics if the object is currently mutably borrowed.
// <https://tc39.es/ecma262/#sec-built-in-function-objects-construct-argumentslist-newtarget>
fn native_function_construct(
    obj: &JsObject,
    argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    // We technically don't need this since native functions don't push any new frames to the
    // vm, but we'll eventually have to combine the native stack with the vm stack.
    context.check_runtime_limits()?;
    let this_function_object = obj.clone();

    let NativeFunctionObject {
        f: function,
        name,
        constructor,
        realm,
    } = obj
        .downcast_ref::<NativeFunctionObject>()
        .expect("the object should be a native function object")
        .clone();

    let frame_depth = context.vm.frames.len();
    let pc = context.vm.frame().pc;
    let native_source_info = context.native_source_info();
    context
        .vm
        .shadow_stack
        .push_native(frame_depth, pc, name, native_source_info);

    let mut realm = realm.unwrap_or_else(|| context.realm().clone());

    context.swap_realm(&mut realm);
    context.vm.native_active_function = Some(this_function_object);

    let new_target = context.vm.stack.pop();
    let args = context
        .vm
        .stack
        .calling_convention_pop_arguments(argument_count);
    let _func = context.vm.stack.pop();
    let _this = context.vm.stack.pop();

    let result = function
        .call(&new_target, &args, context)
        .map_err(|err| err.inject_realm(context.realm().clone()))
        .and_then(|v| match v.variant() {
            JsVariant::Object(o) => Ok(o.clone()),
            val => {
                if constructor.expect("must be a constructor").is_base() || val.is_undefined() {
                    let prototype = get_prototype_from_constructor(
                        &new_target,
                        StandardConstructors::object,
                        context,
                    )?;
                    Ok(JsObject::from_proto_and_data_with_shared_shape(
                        context.root_shape(),
                        prototype,
                        OrdinaryObject,
                    )
                    .upcast())
                } else {
                    Err(JsNativeError::typ()
                        .with_message("derived constructor can only return an Object or undefined")
                        .into())
                }
            }
        });

    context.vm.native_active_function = None;
    context.swap_realm(&mut realm);

    context.vm.shadow_stack.pop_native();

    context.vm.stack.push(result?);

    Ok(CallValue::Complete)
}
