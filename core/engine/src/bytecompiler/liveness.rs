//! Backward register liveness analysis and in-place move-at-last-use rewriting.
//!
//! Runs once per compiled [`CodeBlock`](crate::vm::CodeBlock) in
//! [`ByteCompiler::finish`](super::ByteCompiler::finish) after bytecode emission.
//! When a register read (`Move`, `PushFromRegister`, `SetAccumulator`,
//! `SetPropertyByName`, `SetThisPropertyByName`, or `SetName`) is the last use of
//! its source register along all reachable control-flow and exception-handler
//! paths, the opcode byte is rewritten in place to its same-width `*Take`
//! counterpart (`MoveTake`, `PushFromRegisterTake`, `SetAccumulatorTake`,
//! `SetPropertyByNameTake`, `SetThisPropertyByNameTake`, `SetNameTake`).
//!
//! Because every `*Take` opcode has the exact same operand encoding and byte width
//! as its non-taking counterpart, no jump targets, jump tables, exception handler
//! ranges, or source map entries need adjustment.

use crate::vm::{
    CallFrame, CodeBlockFlags, Handler,
    opcode::{Bytecode, Instruction, InstructionIterator, Opcode},
};

/// Upper bound on register count for running dataflow liveness analysis so
/// pathological auto-generated functions never incur quadratic compile cost.
const MAX_LIVENESS_REGISTERS: usize = 2048;

/// Maximum fixed-point dataflow iterations before bailing out conservatively.
const MAX_DATAFLOW_ITERS: usize = 64;

/// A candidate instruction that can be rewritten in place to a `*Take` opcode
/// if its source register is dead after the instruction.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    /// Byte offset of the opcode byte in `bytecode.bytes`.
    pc: u32,
    /// Source register read by the candidate instruction.
    src_reg: u32,
    /// Replacement opcode when `src_reg` is dead after this instruction.
    take_opcode: Opcode,
    /// True if the candidate instruction itself can throw before finishing,
    /// in which case `src_reg` must also be dead on enclosing exception handlers.
    can_throw: bool,
}

/// Decoded register & control-flow summary for one bytecode instruction.
struct InstSummary {
    /// Start byte offset of the instruction.
    pc: u32,
    /// First index into `InstTable::regs` for registers read by this instruction.
    use_start: u32,
    /// Number of registers read by this instruction.
    use_len: u16,
    /// First index into `InstTable::regs` for registers unconditionally overwritten.
    def_start: u32,
    /// Number of registers unconditionally overwritten on normal completion.
    def_len: u16,
    /// First index into `InstTable::targets` for explicit jump target byte offsets.
    target_start: u32,
    /// Number of explicit jump target byte offsets.
    target_len: u16,
    /// Whether control can fall through to `i + 1`.
    falls_through: bool,
    /// Whether the instruction can throw to an enclosing exception handler.
    can_throw: bool,
    /// Optional in-place `*Take` rewrite candidate.
    candidate: Option<Candidate>,
}

struct BasicBlock {
    /// Inclusive start instruction index.
    start: usize,
    /// Exclusive end instruction index.
    end: usize,
    /// Indices of normal control-flow successor blocks.
    normal_succ_start: usize,
    normal_succ_len: usize,
    /// Indices of exception-handler entry blocks covering this block.
    exc_succ_start: usize,
    exc_succ_len: usize,
}

/// Returns true if `reg` is an implicit VM-reserved register whose value may be
/// read by runtime machinery without an explicit register operand.
#[inline]
const fn is_protected_register(reg: u32, flags: CodeBlockFlags) -> bool {
    let r = reg as usize;
    if r == CallFrame::UNDEFINED_REGISTER_INDEX {
        return true;
    }
    if flags.contains(CodeBlockFlags::IS_ASYNC) {
        if r == CallFrame::PROMISE_CAPABILITY_PROMISE_REGISTER_INDEX
            || r == CallFrame::PROMISE_CAPABILITY_RESOLVE_REGISTER_INDEX
            || r == CallFrame::PROMISE_CAPABILITY_REJECT_REGISTER_INDEX
        {
            return true;
        }
        if flags.contains(CodeBlockFlags::IS_GENERATOR)
            && r == CallFrame::ASYNC_GENERATOR_OBJECT_REGISTER_INDEX
        {
            return true;
        }
    }
    false
}

/// Rewrites last-use register reads in `bytecode` to their ref-count-free `*Take`
/// counterparts in place.
#[allow(clippy::match_same_arms)]
pub(crate) fn rewrite_last_use_moves(
    bytecode: &mut Bytecode,
    register_count: u32,
    handlers: &[Handler],
    flags: CodeBlockFlags,
) {
    let reg_count = register_count as usize;
    if reg_count == 0 || reg_count > MAX_LIVENESS_REGISTERS || bytecode.bytes.is_empty() {
        return;
    }

    let mut insts: Vec<InstSummary> = Vec::new();
    let mut pcs: Vec<u32> = Vec::new();
    let mut regs: Vec<u32> = Vec::new();
    let mut targets: Vec<u32> = Vec::new();
    let mut has_candidate = false;

    let iter = InstructionIterator::new(bytecode);
    for (pc, _opcode, instruction) in iter {
        let pc_u32 = pc as u32;
        pcs.push(pc_u32);

        let use_start = regs.len() as u32;
        let mut def_start = 0u32;
        let mut def_len = 0u16;
        let target_start = targets.len() as u32;
        let mut falls_through = true;
        let mut can_throw = true;
        let mut candidate: Option<Candidate> = None;

        macro_rules! push_uses {
            ($($r:expr),* $(,)?) => {
                $(regs.push(u32::from($r));)*
            };
        }
        macro_rules! finish_uses_and_defs {
            ($($r:expr),* $(,)?) => {
                def_start = regs.len() as u32;
                $(regs.push(u32::from($r));)*
                def_len = (regs.len() as u32 - def_start) as u16;
            };
        }

        // Exhaustive match over every `Instruction` variant so adding a new opcode
        // without classifying its register effects fails to compile.
        match instruction {
            // Pure non-throwing stack/noop ops
            Instruction::Pop => {
                can_throw = false;
            }
            Instruction::StoreZero { dst }
            | Instruction::StoreOne { dst }
            | Instruction::StoreInt8 { dst, .. }
            | Instruction::StoreInt16 { dst, .. }
            | Instruction::StoreInt32 { dst, .. }
            | Instruction::StoreFloat { dst, .. }
            | Instruction::StoreDouble { dst, .. }
            | Instruction::StoreNan { dst }
            | Instruction::StorePositiveInfinity { dst }
            | Instruction::StoreNegativeInfinity { dst }
            | Instruction::StoreNull { dst }
            | Instruction::StoreTrue { dst }
            | Instruction::StoreFalse { dst }
            | Instruction::StoreUndefined { dst }
            | Instruction::StoreLiteral { dst, .. }
            | Instruction::PopIntoRegister { dst }
            | Instruction::SetRegisterFromAccumulator { dst }
            | Instruction::GetArgument { dst, .. } => {
                can_throw = false;
                finish_uses_and_defs!(dst);
            }

            // Pure DEF ops that may allocate / throw
            Instruction::StoreRegexp { dst, .. }
            | Instruction::StoreEmptyObject { dst }
            | Instruction::StoreNewArray { dst }
            | Instruction::GetName { dst, .. }
            | Instruction::GetNameGlobal { dst, .. }
            | Instruction::GetNameAndLocator { dst, .. }
            | Instruction::GetNameOrUndefined { dst, .. }
            | Instruction::DeleteName { dst, .. }
            | Instruction::Exception { dst }
            | Instruction::This { dst }
            | Instruction::ThisForObjectEnvironmentName { dst, .. }
            | Instruction::GetFunction { dst, .. }
            | Instruction::IteratorDone { dst }
            | Instruction::IteratorValue { dst }
            | Instruction::IteratorResult { dst }
            | Instruction::IteratorToArray { dst }
            | Instruction::IteratorStackEmpty { dst }
            | Instruction::RestParameterInit { dst }
            | Instruction::NewTarget { dst }
            | Instruction::ImportMeta { dst }
            | Instruction::CreateMappedArgumentsObject { dst }
            | Instruction::CreateUnmappedArgumentsObject { dst }
            | Instruction::GetThisPropertyByName { dst, .. }
            | Instruction::CreateDisposeScope { dst }
            | Instruction::CreateAsyncDisposeScope { dst } => {
                finish_uses_and_defs!(dst);
            }
            Instruction::GetFunctionObject { function_object } => {
                finish_uses_and_defs!(function_object);
            }
            Instruction::IteratorPop { iterator, next } => {
                finish_uses_and_defs!(iterator, next);
            }
            // Only `has_exception` / `called` are unconditionally written;
            // `exception` / `value` are conditionally written.
            Instruction::MaybeException { has_exception, .. } => {
                finish_uses_and_defs!(has_exception);
            }
            Instruction::IteratorReturn { called, .. } => {
                finish_uses_and_defs!(called);
            }

            // Rewrite candidates
            Instruction::Move { dst, src } => {
                can_throw = false;
                let dst_u = u32::from(dst);
                let src_u = u32::from(src);
                push_uses!(src);
                finish_uses_and_defs!(dst);
                if dst_u != src_u && !is_protected_register(src_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: src_u,
                        take_opcode: Opcode::MoveTake,
                        can_throw: false,
                    });
                    has_candidate = true;
                }
            }
            Instruction::MoveTake { dst, src } => {
                can_throw = false;
                push_uses!(src);
                finish_uses_and_defs!(dst);
            }
            Instruction::PushFromRegister { src } => {
                can_throw = false;
                let src_u = u32::from(src);
                push_uses!(src);
                if !is_protected_register(src_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: src_u,
                        take_opcode: Opcode::PushFromRegisterTake,
                        can_throw: false,
                    });
                    has_candidate = true;
                }
            }
            Instruction::PushFromRegisterTake { src } | Instruction::SetAccumulatorTake { src } => {
                can_throw = false;
                push_uses!(src);
            }
            Instruction::SetAccumulator { src } => {
                can_throw = false;
                let src_u = u32::from(src);
                push_uses!(src);
                if !is_protected_register(src_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: src_u,
                        take_opcode: Opcode::SetAccumulatorTake,
                        can_throw: false,
                    });
                    has_candidate = true;
                }
            }
            Instruction::SetPropertyByName { value, object, .. } => {
                let val_u = u32::from(value);
                let obj_u = u32::from(object);
                push_uses!(value, object);
                if val_u != obj_u && !is_protected_register(val_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: val_u,
                        take_opcode: Opcode::SetPropertyByNameTake,
                        can_throw: true,
                    });
                    has_candidate = true;
                }
            }
            Instruction::SetPropertyByNameTake { value, object, .. } => {
                push_uses!(value, object);
            }
            Instruction::SetThisPropertyByName { value, .. } => {
                let val_u = u32::from(value);
                push_uses!(value);
                if !is_protected_register(val_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: val_u,
                        take_opcode: Opcode::SetThisPropertyByNameTake,
                        can_throw: true,
                    });
                    has_candidate = true;
                }
            }
            Instruction::SetThisPropertyByNameTake { value, .. } => {
                push_uses!(value);
            }
            Instruction::SetName { src, .. } => {
                let src_u = u32::from(src);
                push_uses!(src);
                if !is_protected_register(src_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: src_u,
                        take_opcode: Opcode::SetNameTake,
                        can_throw: true,
                    });
                    has_candidate = true;
                }
            }
            Instruction::SetNameTake { src, .. } => {
                push_uses!(src);
            }

            // Binary / ternary ops with explicit dst + inputs
            Instruction::Add { dst, lhs, rhs }
            | Instruction::Sub { dst, lhs, rhs }
            | Instruction::Div { dst, lhs, rhs }
            | Instruction::Mul { dst, lhs, rhs }
            | Instruction::Mod { dst, lhs, rhs }
            | Instruction::Pow { dst, lhs, rhs }
            | Instruction::ShiftRight { dst, lhs, rhs }
            | Instruction::ShiftLeft { dst, lhs, rhs }
            | Instruction::UnsignedShiftRight { dst, lhs, rhs }
            | Instruction::BitOr { dst, lhs, rhs }
            | Instruction::BitAnd { dst, lhs, rhs }
            | Instruction::BitXor { dst, lhs, rhs }
            | Instruction::In { dst, lhs, rhs }
            | Instruction::Eq { dst, lhs, rhs }
            | Instruction::NotEq { dst, lhs, rhs }
            | Instruction::GreaterThan { dst, lhs, rhs }
            | Instruction::GreaterThanOrEq { dst, lhs, rhs }
            | Instruction::LessThan { dst, lhs, rhs }
            | Instruction::LessThanOrEq { dst, lhs, rhs }
            | Instruction::InstanceOf { dst, lhs, rhs } => {
                push_uses!(lhs, rhs);
                finish_uses_and_defs!(dst);
            }
            Instruction::AddMul { dst, acc, a, b } | Instruction::SubMul { dst, acc, a, b } => {
                push_uses!(acc, a, b);
                finish_uses_and_defs!(dst);
            }
            Instruction::MulAdd { dst, a, b, c } => {
                push_uses!(a, b, c);
                finish_uses_and_defs!(dst);
            }
            Instruction::AddImm { dst, lhs, .. }
            | Instruction::BitAndImm { dst, lhs, .. }
            | Instruction::ShiftRightImm { dst, lhs, .. }
            | Instruction::ShiftLeftImm { dst, lhs, .. } => {
                push_uses!(lhs);
                finish_uses_and_defs!(dst);
            }
            Instruction::StrictEq { dst, lhs, rhs }
            | Instruction::StrictNotEq { dst, lhs, rhs } => {
                can_throw = false;
                push_uses!(lhs, rhs);
                finish_uses_and_defs!(dst);
            }
            Instruction::InPrivate { dst, rhs, .. } => {
                push_uses!(rhs);
                finish_uses_and_defs!(dst);
            }
            Instruction::Inc { dst, src }
            | Instruction::Dec { dst, src }
            | Instruction::ToPropertyKey { dst, src }
            | Instruction::ToInt32 { dst, src } => {
                push_uses!(src);
                finish_uses_and_defs!(dst);
            }
            Instruction::GetLengthProperty { dst, value, .. }
            | Instruction::GetPropertyByName { dst, value, .. } => {
                push_uses!(value);
                finish_uses_and_defs!(dst);
            }
            Instruction::GetPropertyByNameWithThis {
                dst,
                receiver,
                value,
                ..
            } => {
                push_uses!(receiver, value);
                finish_uses_and_defs!(dst);
            }
            Instruction::GetPropertyByValue {
                dst,
                key,
                receiver,
                object,
            }
            | Instruction::GetPropertyByValuePush {
                dst,
                key,
                receiver,
                object,
            } => {
                push_uses!(key, receiver, object);
                finish_uses_and_defs!(dst);
            }
            Instruction::IncGetByVal { dst, key, object } => {
                push_uses!(key, object);
                finish_uses_and_defs!(dst, key);
            }
            Instruction::GetByValImm {
                dst, key, object, ..
            } => {
                push_uses!(key, object);
                finish_uses_and_defs!(dst);
            }
            Instruction::GetPrivateField { dst, object, .. } => {
                push_uses!(object);
                finish_uses_and_defs!(dst);
            }
            Instruction::StoreClassPrototype {
                dst,
                class,
                superclass,
            } => {
                push_uses!(class, superclass);
                finish_uses_and_defs!(dst);
            }
            Instruction::SetClassPrototype {
                dst,
                prototype,
                class,
            } => {
                push_uses!(prototype, class);
                finish_uses_and_defs!(dst);
            }
            Instruction::CallMethod0 { dst, object, .. } => {
                push_uses!(object);
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
            }
            Instruction::CallMethod1 {
                dst, object, arg, ..
            } => {
                let obj_u = u32::from(object);
                let arg_u = u32::from(arg);
                push_uses!(object, arg);
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
                if arg_u != obj_u && !is_protected_register(arg_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: arg_u,
                        take_opcode: Opcode::CallMethod1Take,
                        can_throw: true,
                    });
                    has_candidate = true;
                }
            }
            Instruction::CallMethod1Take {
                dst, object, arg, ..
            } => {
                push_uses!(object, arg);
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
            }
            Instruction::CallMethod2 {
                dst,
                object,
                arg0,
                arg1,
                ..
            } => {
                push_uses!(object, arg0, arg1);
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
            }
            Instruction::CallThisMethod0 { dst, .. }
            | Instruction::CallThisPropMethod0 { dst, .. } => {
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
            }
            Instruction::CallThisMethod1 { dst, arg0, .. } => {
                let arg_u = u32::from(arg0);
                push_uses!(arg0);
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
                if !is_protected_register(arg_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: arg_u,
                        take_opcode: Opcode::CallThisMethod1Take,
                        can_throw: true,
                    });
                    has_candidate = true;
                }
            }
            Instruction::CallThisPropMethod1 { dst, arg0, .. } => {
                let arg_u = u32::from(arg0);
                push_uses!(arg0);
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
                if !is_protected_register(arg_u, flags) {
                    candidate = Some(Candidate {
                        pc: pc_u32,
                        src_reg: arg_u,
                        take_opcode: Opcode::CallThisPropMethod1Take,
                        can_throw: true,
                    });
                    has_candidate = true;
                }
            }
            Instruction::CallThisMethod1Take { dst, arg0, .. }
            | Instruction::CallThisPropMethod1Take { dst, arg0, .. } => {
                push_uses!(arg0);
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
            }
            Instruction::CallThisMethod2 {
                dst, arg0, arg1, ..
            } => {
                push_uses!(arg0, arg1);
                if u32::from(dst) != u32::MAX {
                    finish_uses_and_defs!(dst);
                }
            }
            Instruction::GetThisProperty2 { dst, .. } => {
                finish_uses_and_defs!(dst);
            }
            Instruction::PropArith {
                kind,
                dst,
                obj1,
                obj2,
                a,
                b,
                ..
            } => match kind {
                0..=2 => {
                    push_uses!(obj1, obj2);
                    finish_uses_and_defs!(dst);
                }
                3..=4 => {
                    push_uses!(obj1, a, obj2);
                }
                5..=6 => {
                    push_uses!(obj1, a, obj2, b);
                }
                7..=8 => {
                    push_uses!(obj1, a);
                }
                9 => {
                    push_uses!(a);
                    finish_uses_and_defs!(dst);
                }
                10 => {
                    push_uses!(obj1, obj2, a);
                    finish_uses_and_defs!(dst);
                }
                11 => {
                    push_uses!(a);
                    finish_uses_and_defs!(dst);
                }
                12 => {
                    finish_uses_and_defs!(dst);
                }
                13 => {
                    push_uses!(a);
                    finish_uses_and_defs!(dst);
                }
                14..=15 => {
                    push_uses!(obj1, obj2);
                    finish_uses_and_defs!(dst);
                }
                _ => {}
            },
            Instruction::ConcatToString { dst, values } => {
                for v in &values {
                    regs.push(u32::from(*v));
                }
                finish_uses_and_defs!(dst);
            }
            Instruction::TemplateCreate { dst, values, .. } => {
                for v in &values {
                    regs.push(*v);
                }
                finish_uses_and_defs!(dst);
            }
            Instruction::AsyncDisposeResources {
                scope,
                has_error,
                error,
                dst,
            } => {
                push_uses!(scope, has_error, error);
                finish_uses_and_defs!(dst);
            }

            // In-place read-modify-write registers (read before write -> USE)
            Instruction::LogicalNot { value } | Instruction::IsObject { value } => {
                can_throw = false;
                push_uses!(value);
            }
            Instruction::BitNot { value }
            | Instruction::TypeOf { value }
            | Instruction::Pos { value }
            | Instruction::Neg { value }
            | Instruction::BindThisValue { value }
            | Instruction::CreateIteratorResult { value, .. } => {
                push_uses!(value);
            }
            Instruction::GetHomeObject { function } => {
                push_uses!(function);
            }
            Instruction::GetPrototype { object }
            | Instruction::GetMethod { object, .. }
            | Instruction::DeletePropertyByName { object, .. } => {
                push_uses!(object);
            }
            Instruction::DeletePropertyByValue { object, key } => {
                push_uses!(object, key);
            }
            Instruction::IteratorUpdateResult { result } => {
                push_uses!(result);
            }
            Instruction::ImportCall {
                specifier, options, ..
            } => {
                push_uses!(specifier, options);
            }

            // Pure USE ops (no register outputs)
            Instruction::SetHomeObject { function, home } => {
                push_uses!(function, home);
            }
            Instruction::SetPrototype { object, prototype } => {
                push_uses!(object, prototype);
            }
            Instruction::PushValueToArray { value, array } => {
                push_uses!(value, array);
            }
            Instruction::PushElisionToArray { array }
            | Instruction::PushIteratorToArray { array } => {
                push_uses!(array);
            }
            Instruction::DefInitVar { src, .. }
            | Instruction::PutLexicalValue { src, .. }
            | Instruction::SetNameByLocator { src }
            | Instruction::PushObjectEnvironment { src }
            | Instruction::CreateForInIterator { src }
            | Instruction::GetIterator { src }
            | Instruction::GetAsyncIterator { src }
            | Instruction::ValueNotNullOrUndefined { src }
            | Instruction::GeneratorYield { src }
            | Instruction::AsyncGeneratorYield { src }
            | Instruction::Await { src } => {
                push_uses!(src);
            }
            Instruction::SetPropertyByNameWithThis {
                value,
                receiver,
                object,
                ..
            } => {
                push_uses!(value, receiver, object);
            }
            Instruction::SetFunctionName { function, name, .. } => {
                push_uses!(function, name);
            }
            Instruction::DefineOwnPropertyByName { object, value, .. }
            | Instruction::DefineClassStaticMethodByName { value, object, .. }
            | Instruction::DefineClassMethodByName { value, object, .. }
            | Instruction::SetPropertyGetterByName { object, value, .. }
            | Instruction::DefineClassStaticGetterByName { value, object, .. }
            | Instruction::DefineClassGetterByName { value, object, .. }
            | Instruction::SetPropertySetterByName { object, value, .. }
            | Instruction::DefineClassStaticSetterByName { value, object, .. }
            | Instruction::DefineClassSetterByName { value, object, .. }
            | Instruction::SetPrivateField { value, object, .. }
            | Instruction::DefinePrivateField { object, value, .. }
            | Instruction::SetPrivateMethod { object, value, .. }
            | Instruction::SetPrivateSetter { object, value, .. }
            | Instruction::SetPrivateGetter { object, value, .. }
            | Instruction::PushClassFieldPrivate { object, value, .. }
            | Instruction::PushClassPrivateGetter { object, value, .. }
            | Instruction::PushClassPrivateSetter { object, value, .. } => {
                push_uses!(object, value);
            }
            Instruction::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
            } => {
                push_uses!(value, key, receiver, object);
            }
            Instruction::DefineOwnPropertyByValue { value, key, object }
            | Instruction::DefineClassStaticMethodByValue { value, key, object }
            | Instruction::DefineClassMethodByValue { value, key, object }
            | Instruction::SetPropertyGetterByValue { object, key, value }
            | Instruction::DefineClassStaticGetterByValue { value, key, object }
            | Instruction::DefineClassGetterByValue { value, key, object }
            | Instruction::SetPropertySetterByValue { object, key, value }
            | Instruction::DefineClassStaticSetterByValue { value, key, object }
            | Instruction::DefineClassSetterByValue { value, key, object } => {
                push_uses!(value, key, object);
            }
            Instruction::PushClassField {
                object,
                name,
                value,
                ..
            } => {
                push_uses!(object, name, value);
            }
            Instruction::PushClassPrivateMethod {
                object,
                proto,
                value,
                ..
            } => {
                push_uses!(object, proto, value);
            }
            Instruction::CopyDataProperties {
                object,
                source,
                excluded_keys,
            } => {
                push_uses!(object, source);
                for k in &excluded_keys {
                    regs.push(u32::from(*k));
                }
            }
            Instruction::IteratorPush { iterator, next } => {
                push_uses!(iterator, next);
            }
            Instruction::IteratorFinishAsyncNext { resume_kind, value } => {
                push_uses!(resume_kind, value);
            }
            Instruction::PushPrivateEnvironment { class, .. } => {
                push_uses!(class);
            }
            Instruction::AddAssignBinding { rhs, .. }
            | Instruction::SubAssignBinding { rhs, .. } => {
                push_uses!(rhs);
            }
            Instruction::PushMethodByName { value, .. } => {
                push_uses!(value);
            }
            Instruction::AddDisposableResource { scope, value }
            | Instruction::AddAsyncDisposableResource { scope, value } => {
                push_uses!(scope, value);
            }
            Instruction::DisposeResources {
                scope,
                has_error,
                error,
            } => {
                push_uses!(scope, has_error, error);
            }

            // Control-flow branches & jumps
            Instruction::Jump { address } => {
                can_throw = false;
                falls_through = false;
                targets.push(address.as_u32());
            }
            Instruction::JumpIfTrue { address, value }
            | Instruction::JumpIfFalse { address, value }
            | Instruction::JumpIfNotUndefined { address, value }
            | Instruction::JumpIfNullOrUndefined { address, value }
            | Instruction::JumpIfLooseNull { address, value }
            | Instruction::JumpIfNotLooseNull { address, value }
            | Instruction::LogicalAnd { address, value }
            | Instruction::LogicalOr { address, value }
            | Instruction::Coalesce { address, value } => {
                can_throw = false;
                push_uses!(value);
                targets.push(address.as_u32());
            }
            Instruction::JumpIfThisPropLooseNull { address, .. }
            | Instruction::JumpIfThisPropNotLooseNull { address, .. }
            | Instruction::JumpIfThisPropNotLooseEqGlobal { address, .. } => {
                targets.push(address.as_u32());
            }
            Instruction::JumpIfNotLessThan { address, lhs, rhs }
            | Instruction::JumpIfNotLessThanOrEqual { address, lhs, rhs }
            | Instruction::JumpIfNotGreaterThan { address, lhs, rhs }
            | Instruction::JumpIfNotGreaterThanOrEqual { address, lhs, rhs }
            | Instruction::JumpIfNotLooseEq { address, lhs, rhs }
            | Instruction::JumpIfLooseEq { address, lhs, rhs } => {
                push_uses!(lhs, rhs);
                targets.push(address.as_u32());
            }
            Instruction::JumpIfNotEqual { address, lhs, rhs } => {
                can_throw = false;
                push_uses!(lhs, rhs);
                targets.push(address.as_u32());
            }
            Instruction::Case {
                address,
                value,
                condition,
            } => {
                can_throw = false;
                push_uses!(value, condition);
                targets.push(address.as_u32());
            }
            Instruction::TemplateLookup { address, .. } => {
                // `dst` is only written on the jump path, never on fallthrough.
                can_throw = false;
                targets.push(address.as_u32());
            }
            Instruction::JumpTable { index, addresses } => {
                can_throw = false;
                regs.push(index);
                for addr in &addresses {
                    targets.push(addr.as_u32());
                }
            }
            Instruction::LoopIncJumpIfLessThan {
                address,
                counter,
                limit,
            }
            | Instruction::LoopIncJumpIfLessThanOrEqual {
                address,
                counter,
                limit,
            }
            | Instruction::LoopDecJumpIfGreaterThan {
                address,
                counter,
                limit,
            }
            | Instruction::LoopDecJumpIfGreaterThanOrEqual {
                address,
                counter,
                limit,
            }
            | Instruction::LoopAddAssignBindingIncLt {
                address,
                counter,
                limit,
                ..
            } => {
                push_uses!(counter, limit);
                targets.push(address.as_u32());
            }
            Instruction::LoopIncJumpIfLtBinding {
                address, counter, ..
            }
            | Instruction::LoopIncJumpIfLeBinding {
                address, counter, ..
            } => {
                push_uses!(counter);
                targets.push(address.as_u32());
            }
            Instruction::LoopAddAssignLocalIncLt {
                address,
                acc,
                counter,
                limit,
            } => {
                push_uses!(acc, counter, limit);
                targets.push(address.as_u32());
            }

            // Unconditional terminators (no fallthrough)
            Instruction::Throw { src } | Instruction::ReturnValue { src } => {
                falls_through = false;
                push_uses!(src);
            }
            Instruction::ReThrow
            | Instruction::ThrowNewTypeError { .. }
            | Instruction::ThrowNewReferenceError { .. }
            | Instruction::DeleteSuperThrow
            | Instruction::ThrowMutateImmutable { .. }
            | Instruction::Return
            | Instruction::AsyncGeneratorClose => {
                falls_through = false;
            }

            // Register-free instructions that fall through (and may throw)
            Instruction::DefVar { .. }
            | Instruction::DefEvalVar { .. }
            | Instruction::GetLocator { .. }
            | Instruction::SuperCall { .. }
            | Instruction::SuperCallSpread
            | Instruction::SuperCallDerived
            | Instruction::CallEval { .. }
            | Instruction::CallEvalSpread { .. }
            | Instruction::Call { .. }
            | Instruction::CallSpread
            | Instruction::New { .. }
            | Instruction::NewSpread
            | Instruction::CheckReturn
            | Instruction::Generator
            | Instruction::AsyncGenerator
            | Instruction::PushScope { .. }
            | Instruction::PopEnvironment
            | Instruction::IncrementLoopIteration
            | Instruction::IteratorNext
            | Instruction::CreatePromiseCapability
            | Instruction::PopPrivateEnvironment
            | Instruction::PushGlobalFunc { .. }
            | Instruction::PushThisMethodByName { .. }
            | Instruction::UpdateThisPropI8 { .. } => {}
        }

        let use_len = if def_len > 0 {
            (def_start - use_start) as u16
        } else {
            (regs.len() as u32 - use_start) as u16
        };
        let target_len = (targets.len() as u32 - target_start) as u16;

        insts.push(InstSummary {
            pc: pc_u32,
            use_start,
            use_len,
            def_start,
            def_len,
            target_start,
            target_len,
            falls_through,
            can_throw,
            candidate,
        });
    }

    if !has_candidate || insts.is_empty() {
        return;
    }

    let n = insts.len();

    // Mark basic block leaders:
    // - instruction 0
    // - every jump target
    // - every instruction immediately after a branch/terminator
    // - every handler start and end (so exception-handler membership is uniform within each block)
    let mut is_leader = vec![false; n];
    is_leader[0] = true;

    for (i, inst) in insts.iter().enumerate() {
        if inst.target_len > 0 || !inst.falls_through {
            if i + 1 < n {
                is_leader[i + 1] = true;
            }
            let ts = inst.target_start as usize;
            let te = ts + inst.target_len as usize;
            for &target_pc in &targets[ts..te] {
                if let Ok(idx) = pcs.binary_search(&target_pc) {
                    is_leader[idx] = true;
                }
            }
        }
    }

    for handler in handlers {
        if let Ok(idx) = pcs.binary_search(&handler.start.as_u32()) {
            is_leader[idx] = true;
        }
        if let Ok(idx) = pcs.binary_search(&handler.end.as_u32()) {
            is_leader[idx] = true;
        }
    }

    let mut block_starts: Vec<usize> = Vec::new();
    let mut inst_to_block = vec![0usize; n];
    for (i, &leader) in is_leader.iter().enumerate() {
        if leader {
            block_starts.push(i);
        }
        inst_to_block[i] = block_starts.len() - 1;
    }

    let num_blocks = block_starts.len();
    let mut normal_succs: Vec<usize> = Vec::new();
    let mut exc_succs: Vec<usize> = Vec::new();
    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(num_blocks);

    for b in 0..num_blocks {
        let start = block_starts[b];
        let end = if b + 1 < num_blocks {
            block_starts[b + 1]
        } else {
            n
        };
        let last = &insts[end - 1];

        let normal_succ_start = normal_succs.len();
        if last.falls_through && end < n {
            normal_succs.push(inst_to_block[end]);
        }
        let ts = last.target_start as usize;
        let te = ts + last.target_len as usize;
        for &target_pc in &targets[ts..te] {
            if let Ok(idx) = pcs.binary_search(&target_pc) {
                let succ = inst_to_block[idx];
                if !normal_succs[normal_succ_start..].contains(&succ) {
                    normal_succs.push(succ);
                }
            }
        }
        let normal_succ_len = normal_succs.len() - normal_succ_start;

        let exc_succ_start = exc_succs.len();
        if !handlers.is_empty() {
            let first_pc = insts[start].pc;
            for handler in handlers {
                if handler.contains(first_pc)
                    && let Ok(idx) = pcs.binary_search(&handler.handler().as_u32())
                {
                    let succ = inst_to_block[idx];
                    if !exc_succs[exc_succ_start..].contains(&succ) {
                        exc_succs.push(succ);
                    }
                }
            }
        }
        let exc_succ_len = exc_succs.len() - exc_succ_start;

        blocks.push(BasicBlock {
            start,
            end,
            normal_succ_start,
            normal_succ_len,
            exc_succ_start,
            exc_succ_len,
        });
    }

    if reg_count <= 64 {
        solve_and_rewrite_u64(bytecode, &insts, &regs, &blocks, &normal_succs, &exc_succs);
    } else {
        solve_and_rewrite_multi(
            bytecode,
            reg_count,
            &insts,
            &regs,
            &blocks,
            &normal_succs,
            &exc_succs,
        );
    }
}

/// Fast single-word (`u64`) backward dataflow solver for functions with <= 64 registers.
fn solve_and_rewrite_u64(
    bytecode: &mut Bytecode,
    insts: &[InstSummary],
    regs: &[u32],
    blocks: &[BasicBlock],
    normal_succs: &[usize],
    exc_succs: &[usize],
) {
    let num_blocks = blocks.len();
    let mut live_in = vec![0u64; num_blocks];

    let mut converged = false;
    for _ in 0..MAX_DATAFLOW_ITERS {
        let mut changed = false;
        for b in (0..num_blocks).rev() {
            let blk = &blocks[b];
            let mut live = 0u64;
            for &s in
                &normal_succs[blk.normal_succ_start..blk.normal_succ_start + blk.normal_succ_len]
            {
                live |= live_in[s];
            }
            let mut exc_live = 0u64;
            for &e in &exc_succs[blk.exc_succ_start..blk.exc_succ_start + blk.exc_succ_len] {
                exc_live |= live_in[e];
            }

            for inst in insts[blk.start..blk.end].iter().rev() {
                let ds = inst.def_start as usize;
                let de = ds + inst.def_len as usize;
                for &d in &regs[ds..de] {
                    live &= !(1u64 << d);
                }
                let us = inst.use_start as usize;
                let ue = us + inst.use_len as usize;
                for &u in &regs[us..ue] {
                    live |= 1u64 << u;
                }
                if inst.can_throw {
                    live |= exc_live;
                }
            }

            if live != live_in[b] {
                live_in[b] = live;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }

    if !converged {
        return;
    }

    for blk in blocks {
        let mut live = 0u64;
        for &s in &normal_succs[blk.normal_succ_start..blk.normal_succ_start + blk.normal_succ_len]
        {
            live |= live_in[s];
        }
        let mut exc_live = 0u64;
        for &e in &exc_succs[blk.exc_succ_start..blk.exc_succ_start + blk.exc_succ_len] {
            exc_live |= live_in[e];
        }

        for inst in insts[blk.start..blk.end].iter().rev() {
            if let Some(cand) = inst.candidate {
                let bit = 1u64 << cand.src_reg;
                let live_after = if cand.can_throw {
                    live | exc_live
                } else {
                    live
                };
                if (live_after & bit) == 0 {
                    bytecode.bytes[cand.pc as usize] = cand.take_opcode as u8;
                }
            }
            let ds = inst.def_start as usize;
            let de = ds + inst.def_len as usize;
            for &d in &regs[ds..de] {
                live &= !(1u64 << d);
            }
            let us = inst.use_start as usize;
            let ue = us + inst.use_len as usize;
            for &u in &regs[us..ue] {
                live |= 1u64 << u;
            }
            if inst.can_throw {
                live |= exc_live;
            }
        }
    }
}

/// Multi-word bitset backward dataflow solver for functions with 65..=2048 registers.
fn solve_and_rewrite_multi(
    bytecode: &mut Bytecode,
    reg_count: usize,
    insts: &[InstSummary],
    regs: &[u32],
    blocks: &[BasicBlock],
    normal_succs: &[usize],
    exc_succs: &[usize],
) {
    let words = reg_count.div_ceil(64);
    let num_blocks = blocks.len();
    let mut live_in = vec![0u64; num_blocks * words];
    let mut live = vec![0u64; words];
    let mut exc_live = vec![0u64; words];

    let mut converged = false;
    for _ in 0..MAX_DATAFLOW_ITERS {
        let mut changed = false;
        for b in (0..num_blocks).rev() {
            let blk = &blocks[b];
            live.fill(0);
            for &s in
                &normal_succs[blk.normal_succ_start..blk.normal_succ_start + blk.normal_succ_len]
            {
                let base = s * words;
                for w in 0..words {
                    live[w] |= live_in[base + w];
                }
            }
            exc_live.fill(0);
            for &e in &exc_succs[blk.exc_succ_start..blk.exc_succ_start + blk.exc_succ_len] {
                let base = e * words;
                for w in 0..words {
                    exc_live[w] |= live_in[base + w];
                }
            }

            for inst in insts[blk.start..blk.end].iter().rev() {
                let ds = inst.def_start as usize;
                let de = ds + inst.def_len as usize;
                for &d in &regs[ds..de] {
                    let d = d as usize;
                    if d < reg_count {
                        live[d / 64] &= !(1u64 << (d % 64));
                    }
                }
                let us = inst.use_start as usize;
                let ue = us + inst.use_len as usize;
                for &u in &regs[us..ue] {
                    let u = u as usize;
                    if u < reg_count {
                        live[u / 64] |= 1u64 << (u % 64);
                    }
                }
                if inst.can_throw {
                    for w in 0..words {
                        live[w] |= exc_live[w];
                    }
                }
            }

            let base = b * words;
            if live_in[base..base + words] != live[..] {
                live_in[base..base + words].copy_from_slice(&live);
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }

    if !converged {
        return;
    }

    for blk in blocks {
        live.fill(0);
        for &s in &normal_succs[blk.normal_succ_start..blk.normal_succ_start + blk.normal_succ_len]
        {
            let base = s * words;
            for w in 0..words {
                live[w] |= live_in[base + w];
            }
        }
        exc_live.fill(0);
        for &e in &exc_succs[blk.exc_succ_start..blk.exc_succ_start + blk.exc_succ_len] {
            let base = e * words;
            for w in 0..words {
                exc_live[w] |= live_in[base + w];
            }
        }

        for inst in insts[blk.start..blk.end].iter().rev() {
            if let Some(cand) = inst.candidate {
                let r = cand.src_reg as usize;
                if r < reg_count {
                    let w = r / 64;
                    let bit = 1u64 << (r % 64);
                    let is_live = if cand.can_throw {
                        ((live[w] | exc_live[w]) & bit) != 0
                    } else {
                        (live[w] & bit) != 0
                    };
                    if !is_live {
                        bytecode.bytes[cand.pc as usize] = cand.take_opcode as u8;
                    }
                }
            }
            let ds = inst.def_start as usize;
            let de = ds + inst.def_len as usize;
            for &d in &regs[ds..de] {
                let d = d as usize;
                if d < reg_count {
                    live[d / 64] &= !(1u64 << (d % 64));
                }
            }
            let us = inst.use_start as usize;
            let ue = us + inst.use_len as usize;
            for &u in &regs[us..ue] {
                let u = u as usize;
                if u < reg_count {
                    live[u / 64] |= 1u64 << (u % 64);
                }
            }
            if inst.can_throw {
                for w in 0..words {
                    live[w] |= exc_live[w];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::opcode::{Address, BytecodeEmitter, RegisterOperand};

    fn collect_opcodes(bytecode: &Bytecode) -> Vec<Opcode> {
        InstructionIterator::new(bytecode)
            .map(|(_, op, _)| op)
            .collect()
    }

    #[test]
    fn rewrites_last_use_move_and_preserves_live_use() {
        let mut emitter = BytecodeEmitter::new();
        let r1 = RegisterOperand::new(1);
        let r2 = RegisterOperand::new(2);
        let r3 = RegisterOperand::new(3);
        // r1 = 1; r2 = move(r1); r3 = move(r1); return(r2)
        emitter.emit_store_one(r1);
        emitter.emit_move(r2, r1); // r1 still live -> stays Move
        emitter.emit_move(r3, r1); // last use of r1 -> becomes MoveTake
        emitter.emit_set_accumulator(r2); // last use of r2 -> becomes SetAccumulatorTake
        emitter.emit_return();

        let mut bc = emitter.into_bytecode();
        rewrite_last_use_moves(&mut bc, 4, &[], CodeBlockFlags::empty());

        assert_eq!(
            collect_opcodes(&bc),
            vec![
                Opcode::StoreOne,
                Opcode::Move,
                Opcode::MoveTake,
                Opcode::SetAccumulatorTake,
                Opcode::Return,
            ]
        );
    }

    #[test]
    fn preserves_first_push_when_same_register_passed_twice() {
        let mut emitter = BytecodeEmitter::new();
        let r1 = RegisterOperand::new(1);
        emitter.emit_store_one(r1);
        emitter.emit_push_from_register(r1); // still needed by next push
        emitter.emit_push_from_register(r1); // last use -> PushFromRegisterTake
        emitter.emit_call(2u32.into());
        emitter.emit_return();

        let mut bc = emitter.into_bytecode();
        rewrite_last_use_moves(&mut bc, 2, &[], CodeBlockFlags::empty());

        assert_eq!(
            collect_opcodes(&bc),
            vec![
                Opcode::StoreOne,
                Opcode::PushFromRegister,
                Opcode::PushFromRegisterTake,
                Opcode::Call,
                Opcode::Return,
            ]
        );
    }

    #[test]
    fn loop_back_edge_keeps_loop_carried_reg_live_but_takes_per_iter_temp() {
        let mut emitter = BytecodeEmitter::new();
        let r_carried = RegisterOperand::new(1);
        let r_temp = RegisterOperand::new(2);
        let r_cond = RegisterOperand::new(3);

        emitter.emit_store_one(r_carried);
        let loop_head = emitter.next_opcode_location();
        emitter.emit_store_empty_object(r_temp);
        emitter.emit_push_from_register(r_carried); // live across back-edge -> PushFromRegister
        emitter.emit_push_from_register(r_temp); // overwritten next iteration -> PushFromRegisterTake
        emitter.emit_call(2u32.into());
        emitter.emit_pop();
        emitter.emit_jump_if_true(loop_head, r_cond);
        emitter.emit_return();

        let mut bc = emitter.into_bytecode();
        rewrite_last_use_moves(&mut bc, 4, &[], CodeBlockFlags::empty());

        assert_eq!(
            collect_opcodes(&bc),
            vec![
                Opcode::StoreOne,
                Opcode::StoreEmptyObject,
                Opcode::PushFromRegister,
                Opcode::PushFromRegisterTake,
                Opcode::Call,
                Opcode::Pop,
                Opcode::JumpIfTrue,
                Opcode::Return,
            ]
        );
    }

    #[test]
    fn exception_handler_keeps_register_live_across_throwing_try_body() {
        let mut emitter = BytecodeEmitter::new();
        let r_val = RegisterOperand::new(1);
        let r_obj = RegisterOperand::new(2);
        let r_dst = RegisterOperand::new(3);

        emitter.emit_store_empty_object(r_val);
        emitter.emit_store_empty_object(r_obj);
        let try_start = emitter.next_opcode_location();
        emitter.emit_set_property_by_name(r_val, r_obj, 0u32.into()); // can throw; r_val used in catch!
        emitter.emit_move(r_dst, r_val); // after throw site, no more throws -> r_val dead -> MoveTake
        let jump_over_catch = emitter.next_opcode_location();
        emitter.emit_jump(Address::new(0));
        let catch_start = emitter.next_opcode_location();
        emitter.emit_set_accumulator(r_val); // catch uses r_val -> SetAccumulatorTake
        let after_catch = emitter.next_opcode_location();
        emitter.patch_jump(jump_over_catch, after_catch);
        emitter.emit_return();

        let handlers = [Handler {
            start: try_start,
            end: catch_start,
            environment_count: 0,
        }];

        let mut bc = emitter.into_bytecode();
        rewrite_last_use_moves(&mut bc, 4, &handlers, CodeBlockFlags::empty());

        assert_eq!(
            collect_opcodes(&bc),
            vec![
                Opcode::StoreEmptyObject,
                Opcode::StoreEmptyObject,
                Opcode::SetPropertyByName, // kept non-taking because catch reads r_val!
                Opcode::MoveTake,
                Opcode::Jump,
                Opcode::SetAccumulatorTake,
                Opcode::Return,
            ]
        );
    }

    #[test]
    fn async_protected_registers_are_never_taken() {
        let mut emitter = BytecodeEmitter::new();
        let r1 = RegisterOperand::new(1); // PROMISE_CAPABILITY_PROMISE_REGISTER_INDEX
        let r5 = RegisterOperand::new(5);
        emitter.emit_push_from_register(r1);
        emitter.emit_push_from_register(r5);
        emitter.emit_return();

        let mut bc = emitter.into_bytecode();
        rewrite_last_use_moves(&mut bc, 6, &[], CodeBlockFlags::IS_ASYNC);

        assert_eq!(
            collect_opcodes(&bc),
            vec![
                Opcode::PushFromRegister,
                Opcode::PushFromRegisterTake,
                Opcode::Return,
            ]
        );
    }

    #[test]
    fn multi_word_bitset_rewrites_high_register_indices() {
        let mut emitter = BytecodeEmitter::new();
        let r70 = RegisterOperand::new(70);
        let r71 = RegisterOperand::new(71);
        emitter.emit_store_empty_object(r70);
        emitter.emit_move(r71, r70);
        emitter.emit_set_accumulator(r71);
        emitter.emit_return();

        let mut bc = emitter.into_bytecode();
        rewrite_last_use_moves(&mut bc, 72, &[], CodeBlockFlags::empty());

        assert_eq!(
            collect_opcodes(&bc),
            vec![
                Opcode::StoreEmptyObject,
                Opcode::MoveTake,
                Opcode::SetAccumulatorTake,
                Opcode::Return,
            ]
        );
    }
}
