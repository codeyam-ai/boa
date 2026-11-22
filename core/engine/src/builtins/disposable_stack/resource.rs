//! The `DisposeCapability` machinery shared by `DisposableStack`, `AsyncDisposableStack`
//! and the `using` / `await using` opcodes: resource records, `AddDisposableResource`
//! and (async) `DisposeResources`.
//!
//! [spec]: https://tc39.es/proposal-explicit-resource-management/#sec-disposecapability-records

use boa_gc::{Finalize, Trace};

use crate::{
    Context, JsArgs, JsData, JsNativeError, JsResult, JsValue,
    builtins::error::SuppressedError,
    native_function::NativeFunction,
    object::{JsObject, builtins::JsPromise},
    symbol::JsSymbol,
};

/// One entry of a `DisposeCapability`'s `[[DisposableResourceStack]]`.
#[derive(Debug, Clone, Trace, Finalize)]
pub(crate) struct DisposableResource {
    /// The `this` value the dispose method is called with.
    pub(super) this: JsValue,
    /// The dispose method; `None` is the "undefined method" of an `await using x = null`.
    pub(super) method: Option<JsObject>,
    /// The single argument `adopt` passes to its callback.
    pub(super) argument: Option<JsValue>,
    /// An async-hint resource whose method was the sync `@@dispose` fallback: its
    /// return value is ignored (awaited as `undefined`).
    pub(super) ignore_result: bool,
}

/// The `[[DisposeCapability]]` and `[[DisposableState]]` of a `DisposableStack`, an
/// `AsyncDisposableStack`, or a block/function/module scope with `using` declarations.
#[derive(Debug, Trace, Finalize, JsData)]
pub(crate) struct DisposableStackData {
    pub(super) resources: Vec<DisposableResource>,
    pub(super) disposed: bool,
    pub(super) is_async: bool,
}

impl DisposableStackData {
    pub(super) fn new(is_async: bool) -> Self {
        Self {
            resources: Vec::new(),
            disposed: false,
            is_async,
        }
    }

    /// Whether this capability disposes with the async hint.
    pub(crate) fn is_async(&self) -> bool {
        self.is_async
    }
}

/// `GetDisposeMethod ( V, hint )` + the `CreateDisposableResource` checks.
pub(super) fn create_disposable_resource(
    value: &JsValue,
    is_async: bool,
    context: &mut Context,
) -> JsResult<Option<DisposableResource>> {
    // 1. If V is either null or undefined: a sync resource is skipped, an async one is
    //    recorded with an undefined method so the scope still awaits once.
    if value.is_null_or_undefined() {
        if is_async {
            return Ok(Some(DisposableResource {
                this: JsValue::undefined(),
                method: None,
                argument: None,
                ignore_result: false,
            }));
        }
        return Ok(None);
    }

    // 2. If V is not an Object, throw a TypeError exception.
    if !value.is_object() {
        return Err(JsNativeError::typ()
            .with_message("using declarations require an object, null or undefined")
            .into());
    }

    let mut ignore_result = false;
    let method = if is_async {
        // a. Let method be ? GetMethod(V, @@asyncDispose).
        if let Some(method) = value.get_method(JsSymbol::async_dispose(), context)? {
            Some(method)
        } else {
            // b. If method is undefined, then let method be ? GetMethod(V, @@dispose),
            //    wrapped so its result is discarded.
            ignore_result = true;
            value.get_method(JsSymbol::dispose(), context)?
        }
    } else {
        value.get_method(JsSymbol::dispose(), context)?
    };

    // 3. If method is undefined, throw a TypeError exception.
    let Some(method) = method else {
        return Err(JsNativeError::typ()
            .with_message(if is_async {
                "the value of an await using declaration has no Symbol.asyncDispose or Symbol.dispose method"
            } else {
                "the value of a using declaration has no Symbol.dispose method"
            })
            .into());
    };

    Ok(Some(DisposableResource {
        this: value.clone(),
        method: Some(method),
        argument: None,
        ignore_result,
    }))
}

pub(super) fn data_of(scope: &JsObject) -> JsResult<boa_gc::GcRefMut<'_, DisposableStackData>> {
    scope.downcast_mut::<DisposableStackData>().ok_or_else(|| {
        JsNativeError::typ()
            .with_message("not a dispose scope")
            .into()
    })
}

/// Creates the hidden dispose scope a block with `using` declarations runs in.
pub(crate) fn create_dispose_scope(is_async: bool) -> JsObject {
    JsObject::from_proto_and_data(None, DisposableStackData::new(is_async)).upcast()
}

/// `AddDisposableResource ( disposeCapability, V, hint )` for a `using` / `await using`
/// declaration.
pub(crate) fn add_disposable_resource(
    scope: &JsObject,
    value: &JsValue,
    is_async: bool,
    context: &mut Context,
) -> JsResult<()> {
    if let Some(resource) = create_disposable_resource(value, is_async, context)? {
        data_of(scope)?.resources.push(resource);
    }
    Ok(())
}

/// Folds a new disposal error into the pending completion: the first error stands on its
/// own, every later one wraps the earlier as `SuppressedError(new, previous)`.
fn fold_error(completion: Option<JsValue>, error: JsValue, context: &mut Context) -> JsValue {
    match completion {
        Some(previous) => SuppressedError::create(error, previous, context),
        None => error,
    }
}

fn call_resource(resource: &DisposableResource, context: &mut Context) -> JsResult<JsValue> {
    let Some(method) = &resource.method else {
        return Ok(JsValue::undefined());
    };
    let result = match &resource.argument {
        Some(argument) => method.call(&resource.this, std::slice::from_ref(argument), context)?,
        None => method.call(&resource.this, &[], context)?,
    };
    if resource.ignore_result {
        return Ok(JsValue::undefined());
    }
    Ok(result)
}

pub(super) fn take_resources(scope: &JsObject) -> JsResult<Vec<DisposableResource>> {
    let mut data = data_of(scope)?;
    data.disposed = true;
    Ok(std::mem::take(&mut data.resources))
}

/// `DisposeResources ( disposeCapability, completion )`, synchronous hint.
///
/// `completion` is the pending thrown value, if the scope is exiting by `throw`.
pub(crate) fn dispose_resources(
    scope: &JsObject,
    completion: Option<JsValue>,
    context: &mut Context,
) -> JsResult<()> {
    let resources = take_resources(scope)?;
    let mut completion = completion;
    for resource in resources.iter().rev() {
        if let Err(error) = call_resource(resource, context) {
            let error = error.into_opaque(context)?;
            completion = Some(fold_error(completion, error, context));
        }
    }
    match completion {
        Some(error) => Err(crate::JsError::from_opaque(error)),
        None => Ok(()),
    }
}

#[derive(Debug, Trace, Finalize)]
struct AsyncDisposeState {
    remaining: Vec<DisposableResource>,
    completion: Option<JsValue>,
}

/// `DisposeResources ( disposeCapability, completion )`, async hint: returns a promise
/// that awaits each disposer in reverse order, and settles with the final completion.
pub(crate) fn async_dispose_resources(
    scope: &JsObject,
    completion: Option<JsValue>,
    context: &mut Context,
) -> JsResult<JsPromise> {
    // `async_dispose_step` pops from the end: the last added resource is disposed first.
    let remaining = take_resources(scope)?;
    async_dispose_step(remaining, completion, context)
}

fn async_dispose_step(
    mut remaining: Vec<DisposableResource>,
    mut completion: Option<JsValue>,
    context: &mut Context,
) -> JsResult<JsPromise> {
    while let Some(resource) = remaining.pop() {
        match call_resource(&resource, context) {
            Ok(result) => {
                // Await the disposer's result, then continue with the rest.
                let awaited = match JsPromise::resolve(result, context) {
                    Ok(promise) => promise,
                    Err(error) => {
                        let error = error.into_opaque(context)?;
                        completion = Some(fold_error(completion, error, context));
                        continue;
                    }
                };
                let state = AsyncDisposeState {
                    remaining,
                    completion,
                };
                let realm = context.realm().clone();
                let on_fulfilled = NativeFunction::from_copy_closure_with_captures(
                    |_, _, state: &AsyncDisposeState, context| {
                        let next = async_dispose_step(
                            state.remaining.clone(),
                            state.completion.clone(),
                            context,
                        )?;
                        Ok(next.into())
                    },
                    AsyncDisposeState {
                        remaining: state.remaining.clone(),
                        completion: state.completion.clone(),
                    },
                )
                .to_js_function(&realm);
                let on_rejected = NativeFunction::from_copy_closure_with_captures(
                    |_, args, state: &AsyncDisposeState, context| {
                        let completion = Some(fold_error(
                            state.completion.clone(),
                            args.get_or_undefined(0).clone(),
                            context,
                        ));
                        let next =
                            async_dispose_step(state.remaining.clone(), completion, context)?;
                        Ok(next.into())
                    },
                    state,
                )
                .to_js_function(&realm);
                return awaited.then(Some(on_fulfilled), Some(on_rejected), context);
            }
            Err(error) => {
                let error = error.into_opaque(context)?;
                completion = Some(fold_error(completion, error, context));
            }
        }
    }

    match completion {
        Some(error) => JsPromise::reject(crate::JsError::from_opaque(error), context),
        None => JsPromise::resolve(JsValue::undefined(), context),
    }
}
