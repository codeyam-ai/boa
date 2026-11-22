//! Opcodes behind `using` / `await using` declarations (Explicit Resource Management).

use crate::{
    Context, JsExpect, JsResult, JsValue,
    builtins::disposable_stack::{
        DisposableStackData, add_disposable_resource, async_dispose_resources,
        create_dispose_scope, dispose_resources,
    },
    object::JsObject,
    vm::opcode::{Operation, RegisterOperand},
};

fn scope_object(scope: RegisterOperand, context: &Context) -> JsResult<JsObject> {
    Ok(context
        .vm
        .get_register(scope.into())
        .as_object()
        .js_expect("dispose scope register must hold a dispose scope")?)
}

fn pending_error(
    has_error: RegisterOperand,
    error: RegisterOperand,
    context: &Context,
) -> Option<JsValue> {
    context
        .vm
        .get_register(has_error.into())
        .to_boolean()
        .then(|| context.vm.get_register(error.into()).clone())
}

/// `CreateDisposeScope` implements the Opcode Operation for `Opcode::CreateDisposeScope`
///
/// Operation:
///  - Store a new, empty sync dispose scope (a `DisposeCapability`) in dst.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CreateDisposeScope;

impl CreateDisposeScope {
    #[inline(always)]
    pub(crate) fn operation(dst: RegisterOperand, context: &mut Context) {
        context
            .vm
            .set_register(dst.into(), create_dispose_scope(false).into());
    }
}

impl Operation for CreateDisposeScope {
    const NAME: &'static str = "CreateDisposeScope";
    const INSTRUCTION: &'static str = "INST - CreateDisposeScope";
    const COST: u8 = 2;
}

/// `CreateAsyncDisposeScope` implements the Opcode Operation for `Opcode::CreateAsyncDisposeScope`
///
/// Operation:
///  - Store a new, empty async dispose scope in dst.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CreateAsyncDisposeScope;

impl CreateAsyncDisposeScope {
    #[inline(always)]
    pub(crate) fn operation(dst: RegisterOperand, context: &mut Context) {
        context
            .vm
            .set_register(dst.into(), create_dispose_scope(true).into());
    }
}

impl Operation for CreateAsyncDisposeScope {
    const NAME: &'static str = "CreateAsyncDisposeScope";
    const INSTRUCTION: &'static str = "INST - CreateAsyncDisposeScope";
    const COST: u8 = 2;
}

/// `AddDisposableResource` implements the Opcode Operation for `Opcode::AddDisposableResource`
///
/// Operation:
///  - `AddDisposableResource(scope, value, hint)`: the hint is the scope's.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AddDisposableResource;

impl AddDisposableResource {
    #[inline(always)]
    pub(crate) fn operation(
        (scope, value): (RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let scope = scope_object(scope, context)?;
        let value = context.vm.get_register(value.into()).clone();
        let is_async = scope
            .downcast_ref::<DisposableStackData>()
            .is_some_and(|data| data.is_async());
        add_disposable_resource(&scope, &value, is_async, context)
    }
}

impl Operation for AddDisposableResource {
    const NAME: &'static str = "AddDisposableResource";
    const INSTRUCTION: &'static str = "INST - AddDisposableResource";
    const COST: u8 = 4;
}

/// `DisposeResources` implements the Opcode Operation for `Opcode::DisposeResources`
///
/// Operation:
///  - Run `DisposeResources(scope, completion)` for a sync scope; throws the final
///    completion's error (the pending `error` when `has_error` is true, possibly wrapped
///    in `SuppressedError`s).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DisposeResources;

impl DisposeResources {
    #[inline(always)]
    pub(crate) fn operation(
        (scope, has_error, error): (RegisterOperand, RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let scope = scope_object(scope, context)?;
        let completion = pending_error(has_error, error, context);
        dispose_resources(&scope, completion, context)
    }
}

impl Operation for DisposeResources {
    const NAME: &'static str = "DisposeResources";
    const INSTRUCTION: &'static str = "INST - DisposeResources";
    const COST: u8 = 6;
}

/// `AsyncDisposeResources` implements the Opcode Operation for `Opcode::AsyncDisposeResources`
///
/// Operation:
///  - Start `DisposeResources(scope, completion)` for an async scope and store the promise
///    that settles with its final completion in dst; the compiler awaits it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AsyncDisposeResources;

impl AsyncDisposeResources {
    #[inline(always)]
    pub(crate) fn operation(
        (scope, has_error, error, dst): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let scope = scope_object(scope, context)?;
        let completion = pending_error(has_error, error, context);
        let promise = async_dispose_resources(&scope, completion, context)?;
        context.vm.set_register(dst.into(), promise.into());
        Ok(())
    }
}

impl Operation for AsyncDisposeResources {
    const NAME: &'static str = "AsyncDisposeResources";
    const INSTRUCTION: &'static str = "INST - AsyncDisposeResources";
    const COST: u8 = 6;
}
