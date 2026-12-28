use boa_ast::scope::{BindingLocator, BindingLocatorScope};

use crate::{
    Context, JsError, JsExpect, JsNativeError, JsResult,
    environments::Environment,
    vm::opcode::{IndexOperand, Operation, RegisterOperand},
};

/// `ThrowMutateImmutable` implements the Opcode Operation for `Opcode::ThrowMutateImmutable`
///
/// Operation:
///  - Throws an error because the binding access is illegal.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ThrowMutateImmutable;

impl ThrowMutateImmutable {
    #[inline(always)]
    pub(crate) fn operation(index: IndexOperand, context: &mut Context) -> JsError {
        let name = context
            .vm
            .frame()
            .code_block()
            .constant_string(index.into());

        JsNativeError::typ()
            .with_message(format!(
                "cannot mutate an immutable binding '{}'",
                name.to_std_string_escaped()
            ))
            .into()
    }
}

impl Operation for ThrowMutateImmutable {
    const NAME: &'static str = "ThrowMutateImmutable";
    const INSTRUCTION: &'static str = "INST - ThrowMutateImmutable";
    const COST: u8 = 2;
}

/// `SetName` implements the Opcode Operation for `Opcode::SetName`
///
/// Operation:
///  - Find a binding on the environment chain and assign its value.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetName;

impl SetName {
    #[inline(always)]
    pub(crate) fn operation(
        (value, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(value.into()).clone();
        let code_block = context.vm.frame().code_block();

        // Fast path: an initialized declarative binding needs no locator clone or lookup.
        let Err(value) =
            context.set_static_binding(&code_block.bindings[usize::from(index)], value)
        else {
            return Ok(());
        };

        let code_block = context.vm.frame().code_block();
        let mut binding_locator = code_block.bindings[usize::from(index)].clone();
        let strict = code_block.strict();

        context.find_runtime_binding(&mut binding_locator)?;

        // Fast path: a writable own data property of an ordinary global object.
        let Err(value) = context.set_global_object_binding_fast(&binding_locator, value) else {
            return Ok(());
        };

        verify_initialized(&binding_locator, context)?;

        context.set_binding(&binding_locator, value, strict)?;

        Ok(())
    }
}

impl Operation for SetName {
    const NAME: &'static str = "SetName";
    const INSTRUCTION: &'static str = "INST - SetName";
    const COST: u8 = 4;
}

/// `SetNameTake` implements the Opcode Operation for `Opcode::SetNameTake`.
///
/// Operation:
///  - Moves a value from a dead register into the named binding without ref-count churn.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetNameTake;

impl SetNameTake {
    #[inline(always)]
    pub(crate) fn operation(
        (value, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.take_register(value.into());
        let code_block = context.vm.frame().code_block();

        let Err(value) =
            context.set_static_binding(&code_block.bindings[usize::from(index)], value)
        else {
            return Ok(());
        };

        let code_block = context.vm.frame().code_block();
        let mut binding_locator = code_block.bindings[usize::from(index)].clone();
        let strict = code_block.strict();

        context.find_runtime_binding(&mut binding_locator)?;

        let Err(value) = context.set_global_object_binding_fast(&binding_locator, value) else {
            return Ok(());
        };

        verify_initialized(&binding_locator, context)?;

        context.set_binding(&binding_locator, value, strict)?;

        Ok(())
    }
}

impl Operation for SetNameTake {
    const NAME: &'static str = "SetNameTake";
    const INSTRUCTION: &'static str = "INST - SetNameTake";
    const COST: u8 = 4;
}

/// `SetNameByLocator` implements the Opcode Operation for `Opcode::SetNameByLocator`
///
/// Operation:
///  - Assigns a value to the binding pointed by the `current_binding` of the current frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetNameByLocator;

impl SetNameByLocator {
    #[inline(always)]
    pub(crate) fn operation(value: RegisterOperand, context: &mut Context) -> JsResult<()> {
        let frame = context.vm.frame_mut();
        let strict = frame.code_block.strict();
        let mut binding_locator = frame
            .binding_stack
            .pop()
            .js_expect("locator should have been popped before")?;
        let value = context.vm.get_register(value.into()).clone();

        if context.is_deleted_binding(&binding_locator) {
            context.find_runtime_binding(&mut binding_locator)?;
        }

        // Fast path: a writable own data property of an ordinary global object.
        let Err(value) = context.set_global_object_binding_fast(&binding_locator, value) else {
            return Ok(());
        };

        verify_initialized(&binding_locator, context)?;

        context.set_binding(&binding_locator, value, strict)?;

        Ok(())
    }
}

impl Operation for SetNameByLocator {
    const NAME: &'static str = "SetNameByLocator";
    const INSTRUCTION: &'static str = "INST - SetNameByLocator";
    const COST: u8 = 4;
}

/// Checks that the binding pointed by `locator` exists and is initialized.
fn verify_initialized(locator: &BindingLocator, context: &mut Context) -> JsResult<()> {
    if !context.is_initialized_binding(locator)? {
        let key = locator.name();
        let strict = context.vm.frame().code_block.strict();

        let message = match locator.scope() {
            BindingLocatorScope::GlobalObject if strict => Some(format!(
                "cannot assign to uninitialized global property `{}`",
                key.to_std_string_escaped()
            )),
            BindingLocatorScope::GlobalObject => None,
            BindingLocatorScope::GlobalDeclarative => Some(format!(
                "cannot assign to uninitialized binding `{}`",
                key.to_std_string_escaped()
            )),
            BindingLocatorScope::Stack(index) => match context.environment_expect(index) {
                Environment::Declarative(_) => Some(format!(
                    "cannot assign to uninitialized binding `{}`",
                    key.to_std_string_escaped()
                )),
                Environment::Object(_) if strict => Some(format!(
                    "cannot assign to uninitialized property `{}`",
                    key.to_std_string_escaped()
                )),
                Environment::Object(_) => None,
            },
        };

        if let Some(message) = message {
            return Err(JsNativeError::reference().with_message(message).into());
        }
    }

    if context.is_immutable_global_lexical(locator) {
        return Err(JsNativeError::typ()
            .with_message(format!(
                "cannot assign to constant binding '{}'",
                locator.name().to_std_string_escaped()
            ))
            .into());
    }

    Ok(())
}

/// Fused `binding += rhs` (or `binding = binding + rhs`) on a mutable lexical binding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AddAssignBinding;

impl AddAssignBinding {
    #[inline(always)]
    pub(crate) fn operation(
        (binding_index, rhs): (IndexOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let rhs_val = context.vm.get_register(rhs.into());
        let locator = &context.vm.frame().code_block().bindings[usize::from(binding_index)];
        if context.update_static_binding_fast(locator, |lhs| lhs.add_fast(rhs_val)) {
            return Ok(());
        }
        Self::slow_path(binding_index, rhs, context)
    }

    #[cold]
    #[inline(never)]
    fn slow_path(
        binding_index: IndexOperand,
        rhs: RegisterOperand,
        context: &mut Context,
    ) -> JsResult<()> {
        let rhs_val = context.vm.get_register(rhs.into()).clone();
        let code_block = context.vm.frame().code_block();
        let mut binding_locator = code_block.bindings[usize::from(binding_index)].clone();
        let strict = code_block.strict();

        context.find_runtime_binding(&mut binding_locator)?;
        let lhs = context.get_binding(&binding_locator)?.ok_or_else(|| {
            let name = binding_locator.name().to_std_string_escaped();
            JsNativeError::reference().with_message(format!("{name} is not defined"))
        })?;
        let value = lhs.add(&rhs_val, context)?;

        let Err(value) = context.set_global_object_binding_fast(&binding_locator, value) else {
            return Ok(());
        };
        verify_initialized(&binding_locator, context)?;
        context.set_binding(&binding_locator, value, strict)?;
        Ok(())
    }
}

impl Operation for AddAssignBinding {
    const NAME: &'static str = "AddAssignBinding";
    const INSTRUCTION: &'static str = "INST - AddAssignBinding";
    const COST: u8 = 4;
}

/// Fused `binding -= rhs` (or `binding = binding - rhs`) on a mutable lexical binding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SubAssignBinding;

impl SubAssignBinding {
    #[inline(always)]
    pub(crate) fn operation(
        (binding_index, rhs): (IndexOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let rhs_val = context.vm.get_register(rhs.into());
        let locator = &context.vm.frame().code_block().bindings[usize::from(binding_index)];
        if context.update_static_binding_fast(locator, |lhs| lhs.sub_fast(rhs_val)) {
            return Ok(());
        }
        Self::slow_path(binding_index, rhs, context)
    }

    #[cold]
    #[inline(never)]
    fn slow_path(
        binding_index: IndexOperand,
        rhs: RegisterOperand,
        context: &mut Context,
    ) -> JsResult<()> {
        let rhs_val = context.vm.get_register(rhs.into()).clone();
        let code_block = context.vm.frame().code_block();
        let mut binding_locator = code_block.bindings[usize::from(binding_index)].clone();
        let strict = code_block.strict();

        context.find_runtime_binding(&mut binding_locator)?;
        let lhs = context.get_binding(&binding_locator)?.ok_or_else(|| {
            let name = binding_locator.name().to_std_string_escaped();
            JsNativeError::reference().with_message(format!("{name} is not defined"))
        })?;
        let value = lhs.sub(&rhs_val, context)?;

        let Err(value) = context.set_global_object_binding_fast(&binding_locator, value) else {
            return Ok(());
        };
        verify_initialized(&binding_locator, context)?;
        context.set_binding(&binding_locator, value, strict)?;
        Ok(())
    }
}

impl Operation for SubAssignBinding {
    const NAME: &'static str = "SubAssignBinding";
    const INSTRUCTION: &'static str = "INST - SubAssignBinding";
    const COST: u8 = 4;
}
