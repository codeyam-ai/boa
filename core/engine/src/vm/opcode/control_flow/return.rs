use std::ops::ControlFlow;

use crate::{
    Context, JsNativeError,
    vm::{
        CompletionRecord,
        opcode::{Operation, RegisterOperand},
    },
};

/// `Return` implements the Opcode Operation for `Opcode::Return`
///
/// Operation:
///  - Return from a function.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Return;

impl Return {
    #[inline(always)]
    pub(crate) fn operation((): (), context: &mut Context) -> ControlFlow<CompletionRecord> {
        context.handle_return()
    }
}

impl Operation for Return {
    const NAME: &'static str = "Return";
    const INSTRUCTION: &'static str = "INST - Return";
    const COST: u8 = 4;
}

/// `ReturnValue` fuses `SetAccumulator(src)` + `CheckReturn` (when constructing) + `Return`
/// into a single opcode without pushing/popping the VM stack or cloning the register value.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReturnValue;

impl ReturnValue {
    #[inline(always)]
    pub(crate) fn operation(
        src: RegisterOperand,
        context: &mut Context,
    ) -> ControlFlow<CompletionRecord> {
        let value = context.vm.take_register(src.into());
        if context.vm.frame().construct() {
            context.vm.set_return_value(value);
            if let ControlFlow::Break(rec) = CheckReturn::operation((), context) {
                return ControlFlow::Break(rec);
            }
            return context.handle_return();
        }
        context.handle_return_with_value(value)
    }
}

impl Operation for ReturnValue {
    const NAME: &'static str = "ReturnValue";
    const INSTRUCTION: &'static str = "INST - ReturnValue";
    const COST: u8 = 4;
}

/// `CheckReturn` implements the Opcode Operation for `Opcode::CheckReturn`
///
/// Operation:
///  - Check return from a function.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CheckReturn;

impl CheckReturn {
    #[inline(always)]
    pub(crate) fn operation((): (), context: &mut Context) -> ControlFlow<CompletionRecord> {
        let frame = context.vm.frame();
        if !frame.construct() {
            return ControlFlow::Continue(());
        }
        let this = &context.vm.stack.get_this(frame);
        let result = context.vm.take_return_value();

        let result = if result.is_object() {
            result
        } else if !this.is_undefined() {
            this.clone()
        } else if !result.is_undefined() {
            context.vm.pending_exception = Some(
                // Avoid setting the realm here, since it needs to be set by the parent
                // execution context.
                JsNativeError::typ()
                    .with_message("derived constructor can only return an Object or undefined")
                    .into(),
            );
            return context.handle_throw();
        } else {
            let frame = context.vm.frame();
            if frame.has_this_value_cached() {
                this.clone()
            } else {
                match context.vm.frame().environments.get_this_binding() {
                    Err(err) => {
                        // Avoid setting the realm here, since it needs to be set by the parent
                        // execution context.
                        context.vm.pending_exception = Some(err);
                        return context.handle_throw();
                    }
                    Ok(Some(this)) => this,
                    Ok(None) => context.realm().global_this().clone().into(),
                }
            }
        };

        context.vm.set_return_value(result);
        ControlFlow::Continue(())
    }
}

impl Operation for CheckReturn {
    const NAME: &'static str = "CheckReturn";
    const INSTRUCTION: &'static str = "INST - CheckReturn";
    const COST: u8 = 3;
}

/// `SetAccumulator` implements the Opcode Operation for `Opcode::SetAccumulator`
///
/// Operation:
///  - Sets the accumulator value, which is the implicit return value of a function.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetAccumulator;

impl SetAccumulator {
    #[inline(always)]
    pub(crate) fn operation(register: RegisterOperand, context: &mut Context) {
        let value = context.vm.get_register(register.into());
        context.vm.set_return_value(value.clone());
    }
}

impl Operation for SetAccumulator {
    const NAME: &'static str = "SetAccumulator";
    const INSTRUCTION: &'static str = "INST - SetAccumulator";
    const COST: u8 = 2;
}

/// `SetAccumulatorTake` implements the Opcode Operation for `Opcode::SetAccumulatorTake`.
///
/// Operation:
///  - Moves the value out of a dead register into the accumulator, avoiding ref-count churn.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetAccumulatorTake;

impl SetAccumulatorTake {
    #[inline(always)]
    pub(crate) fn operation(register: RegisterOperand, context: &mut Context) {
        let value = context.vm.take_register(register.into());
        context.vm.set_return_value(value);
    }
}

impl Operation for SetAccumulatorTake {
    const NAME: &'static str = "SetAccumulatorTake";
    const INSTRUCTION: &'static str = "INST - SetAccumulatorTake";
    const COST: u8 = 2;
}

/// `Move` implements the Opcode Operation for `Opcode::Move`
///
/// Operation:
///  - Copies a value from register `src` to register `dst`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Move;

impl Move {
    #[inline(always)]
    pub(crate) fn operation((dst, src): (RegisterOperand, RegisterOperand), context: &mut Context) {
        let value = context.vm.get_register(src.into());
        context.vm.set_register(dst.into(), value.clone());
    }
}

impl Operation for Move {
    const NAME: &'static str = "Move";
    const INSTRUCTION: &'static str = "INST - Move";
    const COST: u8 = 2;
}

/// `MoveTake` implements the Opcode Operation for `Opcode::MoveTake`.
///
/// Operation:
///  - Moves a value from a dead source register `src` to `dst` (replacing `src` with `undefined`)
///    without incrementing or decrementing ref-counts.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoveTake;

impl MoveTake {
    #[inline(always)]
    pub(crate) fn operation((dst, src): (RegisterOperand, RegisterOperand), context: &mut Context) {
        let value = context.vm.take_register(src.into());
        context.vm.set_register(dst.into(), value);
    }
}

impl Operation for MoveTake {
    const NAME: &'static str = "MoveTake";
    const INSTRUCTION: &'static str = "INST - MoveTake";
    const COST: u8 = 2;
}

/// `PopIntoRegister` implements the Opcode Operation for `Opcode::PopIntoRegister`.
///
/// Operation:
///  - Pop a value from the stack and store it in a register.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PopIntoRegister;

impl PopIntoRegister {
    #[inline(always)]
    pub(crate) fn operation(dst: RegisterOperand, context: &mut Context) {
        let value = context.vm.stack.pop();
        context.vm.set_register(dst.into(), value);
    }
}

impl Operation for PopIntoRegister {
    const NAME: &'static str = "PopIntoRegister";
    const INSTRUCTION: &'static str = "INST - PopIntoRegister";
    const COST: u8 = 2;
}

/// `PushFromRegister` implements the Opcode Operation for `Opcode::PushFromRegister`.
///
/// Operation:
///  - Read a value from a register and push it onto the stack.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PushFromRegister;

impl PushFromRegister {
    #[inline(always)]
    pub(crate) fn operation(dst: RegisterOperand, context: &mut Context) {
        let value = context.vm.get_register(dst.into());
        context.vm.stack.push(value.clone());
    }
}

impl Operation for PushFromRegister {
    const NAME: &'static str = "PushFromRegister";
    const INSTRUCTION: &'static str = "INST - PushFromRegister";
    const COST: u8 = 2;
}

/// `PushFromRegisterTake` implements the Opcode Operation for `Opcode::PushFromRegisterTake`.
///
/// Operation:
///  - Move a value from a dead register onto the stack (replacing the register with `undefined`)
///    without ref-count churn.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PushFromRegisterTake;

impl PushFromRegisterTake {
    #[inline(always)]
    pub(crate) fn operation(src: RegisterOperand, context: &mut Context) {
        let value = context.vm.take_register(src.into());
        context.vm.stack.push(value);
    }
}

impl Operation for PushFromRegisterTake {
    const NAME: &'static str = "PushFromRegisterTake";
    const INSTRUCTION: &'static str = "INST - PushFromRegisterTake";
    const COST: u8 = 2;
}

/// `SetRegisterFromAccumulator` implements the Opcode Operation for `Opcode::SetRegisterFromAccumulator`
///
/// Operation:
///  - Sets the accumulator value, which is the implicit return value of a function.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetRegisterFromAccumulator;

impl SetRegisterFromAccumulator {
    #[inline(always)]
    pub(crate) fn operation(register: RegisterOperand, context: &mut Context) {
        context
            .vm
            .set_register(register.into(), context.vm.get_return_value());
    }
}

impl Operation for SetRegisterFromAccumulator {
    const NAME: &'static str = "SetRegisterFromAccumulator";
    const INSTRUCTION: &'static str = "INST - SetRegisterFromAccumulator";
    const COST: u8 = 2;
}
