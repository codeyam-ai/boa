//! Compile-time recognition and zero-frame execution of pure integer leaf functions.
//!
//! Functions whose bytecode performs only bounded integer/bitwise/shift/add/sub operations,
//! forward comparisons/branches, and (optionally) calls to other pure global integer functions
//! are compiled into a compact [`IntExprProgram`] on [`CodeBlock`]. At call sites (`Call` and
//! fused `PushGlobalFunc`), when all arguments are `Integer32`, the VM evaluates the program
//! directly on an uninitialized stack-allocated `[MaybeUninit<i64>; MAX_INT_REGS]` register file
//! (soundness statically proved by `defined_regs` during compilation) without pushing a call
//! frame, touching `JsValue` tags, or cloning/dropping heap pointers.
//!
//! Common two-argument 32-bit idioms (`WrapAdd32`: `(x + y) | 0` / `((x & 0xffffffff) + (y & 0xffffffff)) & 0xffffffff`,
//! and `Rotl32`: `(x << c) | (x >>> (32 - c))`) are additionally recognized as single-instruction
//! [`IntExprFastKind`] kernels that skip even the micro-op dispatch loop.

use std::{collections::HashMap, mem::MaybeUninit};

use boa_ast::scope::BindingLocator;

use crate::{
    Context, JsValue,
    builtins::function::OrdinaryFunction,
    realm::Realm,
    vm::{
        CodeBlock, CodeBlockFlags, Handler,
        opcode::{Bytecode, Instruction, InstructionIterator},
    },
};

/// Maximum virtual registers (locals + simulated call-arg stack) for an [`IntExprProgram`].
pub(crate) const MAX_INT_REGS: usize = 32;

/// Maximum parameters supported by an [`IntExprProgram`].
pub(crate) const MAX_INT_PARAMS: usize = 8;

/// Maximum nested global `IntExprProgram` call depth before falling back to the VM.
const MAX_CALL_DEPTH: u8 = 4;

/// Maximum bytecode operations in a single [`IntExprProgram`].
const MAX_INT_OPS: usize = 256;

/// Strict magnitude bound (`2^50 < 2^53`) ensuring every `i64` matches IEEE-754 `f64` exactly.
const SAFE_I64_LIMIT: i64 = 1i64 << 50;

/// Single-instruction fast kernels recognized directly from an [`IntExprProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntExprFastKind {
    /// Execute the `ops` micro-program.
    Generic,
    /// `return ((arg0 | 0) + (arg1 | 0)) | 0` -> `(arg0 as i32).wrapping_add(arg1 as i32)`.
    WrapAdd32,
    /// `return (arg0 << arg1) | (arg0 >>> (32 - arg1))` -> `(arg0 as i32).rotate_left(arg1 as u32)`.
    Rotl32,
}

/// Out-of-line metadata for a `CallGlobal` op so [`IntOp`] stays compact (8 bytes).
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntCallSite {
    pub(crate) ic_idx: u16,
    pub(crate) argc: u8,
    pub(crate) args: [u8; 7],
}

/// One compact (8-byte) unboxed `i64` micro-operation inside an [`IntExprProgram`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum IntOp {
    ConstI32 { dst: u8, val: i32 },
    ConstI64Pool { dst: u8, idx: u16 },
    Move { dst: u8, src: u8 },
    ToInt32 { dst: u8, src: u8 },
    BitNot { reg: u8 },
    BitAnd { dst: u8, lhs: u8, rhs: u8 },
    BitOr { dst: u8, lhs: u8, rhs: u8 },
    BitXor { dst: u8, lhs: u8, rhs: u8 },
    Shl { dst: u8, lhs: u8, rhs: u8 },
    Shr { dst: u8, lhs: u8, rhs: u8 },
    UShr { dst: u8, lhs: u8, rhs: u8 },
    BitAndImm { dst: u8, lhs: u8, rhs: i32 },
    ShlImm { dst: u8, lhs: u8, rhs: u8 },
    ShrImm { dst: u8, lhs: u8, rhs: u8 },
    Add { dst: u8, lhs: u8, rhs: u8 },
    AddImm { dst: u8, lhs: u8, rhs: i32 },
    Sub { dst: u8, lhs: u8, rhs: u8 },
    Jump { target: u16 },
    JumpIfNotLt { target: u16, lhs: u8, rhs: u8 },
    JumpIfNotLe { target: u16, lhs: u8, rhs: u8 },
    JumpIfNotGt { target: u16, lhs: u8, rhs: u8 },
    JumpIfNotGe { target: u16, lhs: u8, rhs: u8 },
    JumpIfNotEq { target: u16, lhs: u8, rhs: u8 },
    JumpIfEq { target: u16, lhs: u8, rhs: u8 },
    CallGlobal { dst: u8, site: u16 },
    Return { src: u8 },
    Bail,
}

const _: () = assert!(size_of::<IntOp>() <= 8);

/// Precompiled pure-integer micro-program attached to a [`CodeBlock`].
#[derive(Clone, Debug)]
pub(crate) struct IntExprProgram {
    pub(crate) fast_kind: IntExprFastKind,
    pub(crate) has_calls: bool,
    pub(crate) param_count: u8,
    pub(crate) param_regs: [u8; MAX_INT_PARAMS],
    pub(crate) ops: Box<[IntOp]>,
    pub(crate) call_sites: Box<[IntCallSite]>,
    pub(crate) i64_consts: Box<[i64]>,
}

/// Recognizes single-instruction [`IntExprFastKind`] kernels from a straight-line `ops` slice.
fn detect_fast_kind(
    param_count: u8,
    param_regs: &[u8; MAX_INT_PARAMS],
    ops: &[IntOp],
) -> IntExprFastKind {
    if param_count != 2 {
        return IntExprFastKind::Generic;
    }
    let p0 = param_regs[0];
    let p1 = param_regs[1];

    // Tiny symbolic tracker over straight-line ops (no jumps/calls) for exact pattern matching.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Sym {
        Unknown,
        Param(u8),
        Const32,
        ToI32Param(u8),
        AddParams,
        WrapAddParams,
        ShlP0P1,
        Sub32P1,
        UShrP0Sub32P1,
        RotlP0P1,
    }

    let mut syms = [Sym::Unknown; MAX_INT_REGS];
    syms[usize::from(p0)] = Sym::Param(0);
    syms[usize::from(p1)] = Sym::Param(1);

    let is_p0_or_i32 = |s: Sym| matches!(s, Sym::Param(0) | Sym::ToI32Param(0));
    let is_p1_or_i32 = |s: Sym| matches!(s, Sym::Param(1) | Sym::ToI32Param(1));

    for &op in ops {
        match op {
            IntOp::ConstI32 { dst, val } => {
                syms[usize::from(dst)] = if val == 32 {
                    Sym::Const32
                } else {
                    Sym::Unknown
                };
            }
            IntOp::Move { dst, src } => {
                syms[usize::from(dst)] = syms[usize::from(src)];
            }
            IntOp::ToInt32 { dst, src } => {
                syms[usize::from(dst)] = match syms[usize::from(src)] {
                    Sym::Param(0) | Sym::ToI32Param(0) => Sym::ToI32Param(0),
                    Sym::Param(1) | Sym::ToI32Param(1) => Sym::ToI32Param(1),
                    Sym::AddParams => Sym::WrapAddParams,
                    _ => Sym::Unknown,
                };
            }
            IntOp::Add { dst, lhs, rhs } => {
                let l = syms[usize::from(lhs)];
                let r = syms[usize::from(rhs)];
                syms[usize::from(dst)] = if (is_p0_or_i32(l) && is_p1_or_i32(r))
                    || (is_p0_or_i32(r) && is_p1_or_i32(l))
                {
                    Sym::AddParams
                } else {
                    Sym::Unknown
                };
            }
            IntOp::Sub { dst, lhs, rhs } => {
                let l = syms[usize::from(lhs)];
                let r = syms[usize::from(rhs)];
                syms[usize::from(dst)] = if l == Sym::Const32 && is_p1_or_i32(r) {
                    Sym::Sub32P1
                } else {
                    Sym::Unknown
                };
            }
            IntOp::Shl { dst, lhs, rhs } => {
                let l = syms[usize::from(lhs)];
                let r = syms[usize::from(rhs)];
                syms[usize::from(dst)] = if is_p0_or_i32(l) && is_p1_or_i32(r) {
                    Sym::ShlP0P1
                } else {
                    Sym::Unknown
                };
            }
            IntOp::UShr { dst, lhs, rhs } => {
                let l = syms[usize::from(lhs)];
                let r = syms[usize::from(rhs)];
                syms[usize::from(dst)] = if is_p0_or_i32(l) && r == Sym::Sub32P1 {
                    Sym::UShrP0Sub32P1
                } else {
                    Sym::Unknown
                };
            }
            IntOp::BitOr { dst, lhs, rhs } => {
                let l = syms[usize::from(lhs)];
                let r = syms[usize::from(rhs)];
                syms[usize::from(dst)] = if (l == Sym::ShlP0P1 && r == Sym::UShrP0Sub32P1)
                    || (r == Sym::ShlP0P1 && l == Sym::UShrP0Sub32P1)
                {
                    Sym::RotlP0P1
                } else {
                    Sym::Unknown
                };
            }
            IntOp::Return { src } => {
                return match syms[usize::from(src)] {
                    Sym::WrapAddParams => IntExprFastKind::WrapAdd32,
                    Sym::RotlP0P1 => IntExprFastKind::Rotl32,
                    _ => IntExprFastKind::Generic,
                };
            }
            _ => return IntExprFastKind::Generic,
        }
    }
    IntExprFastKind::Generic
}

/// Attempts to lower a pure-integer function's bytecode into an [`IntExprProgram`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn try_compile_int_expr(
    bytecode: &Bytecode,
    entry_pc: usize,
    register_count: u32,
    param_count: u8,
    param_regs: &[u8; MAX_INT_PARAMS],
    bindings: &[BindingLocator],
    handlers: &[Handler],
    flags: CodeBlockFlags,
) -> Option<Box<IntExprProgram>> {
    if !handlers.is_empty()
        || flags.intersects(
            CodeBlockFlags::SLOW_CALL_MASK
                | CodeBlockFlags::IS_DERIVED_CONSTRUCTOR
                | CodeBlockFlags::IS_GENERATOR
                | CodeBlockFlags::IS_ASYNC,
        )
        || param_count as usize > MAX_INT_PARAMS
        || register_count as usize > 24
    {
        return None;
    }

    let reg_base = register_count as usize;
    let mut ops: Vec<IntOp> = Vec::new();
    let mut call_sites: Vec<IntCallSite> = Vec::new();
    let mut i64_consts: Vec<i64> = Vec::new();
    let mut pc_to_op: HashMap<usize, u16> = HashMap::new();
    let mut pending_jumps: Vec<(usize, usize)> = Vec::new();
    let mut incoming_defined: HashMap<usize, u32> = HashMap::new();

    let mut defined_regs: u32 = 0;
    for &r in &param_regs[..usize::from(param_count)] {
        if usize::from(r) >= reg_base {
            return None;
        }
        defined_regs |= 1u32 << r;
    }

    struct PendingCall {
        ic_idx: u16,
        arg_start: usize,
    }
    let mut call_stack: Vec<PendingCall> = Vec::new();
    let mut val_stack: Vec<u8> = Vec::new();

    let mut reachable = true;
    let mut has_return = false;

    let mut iter = InstructionIterator::new(bytecode);
    while let Some((inst_pc, _opcode, instruction)) = iter.next() {
        if inst_pc < entry_pc {
            continue;
        }

        if let Some(&in_def) = incoming_defined.get(&inst_pc) {
            if !call_stack.is_empty() || !val_stack.is_empty() {
                return None;
            }
            if reachable {
                defined_regs &= in_def;
            } else {
                defined_regs = in_def;
                reachable = true;
            }
        }

        if !reachable {
            continue;
        }

        if ops.len() >= MAX_INT_OPS {
            return None;
        }
        let op_idx = u16::try_from(ops.len()).ok()?;
        pc_to_op.insert(inst_pc, op_idx);

        let check_reg = |r: u32| -> Option<u8> {
            let ru = r as usize;
            if ru < reg_base && ru < MAX_INT_REGS {
                Some(ru as u8)
            } else {
                None
            }
        };
        let is_def = |mask: u32, r: u8| -> bool { (mask & (1u32 << r)) != 0 };

        let mut record_jump = |target_pc: usize, cur_def: u32| -> Option<()> {
            if target_pc <= inst_pc || !call_stack.is_empty() || !val_stack.is_empty() {
                return None;
            }
            incoming_defined
                .entry(target_pc)
                .and_modify(|m| *m &= cur_def)
                .or_insert(cur_def);
            pending_jumps.push((ops.len(), target_pc));
            Some(())
        };

        match instruction {
            Instruction::StoreZero { dst } => {
                let d = check_reg(u32::from(dst))?;
                ops.push(IntOp::ConstI32 { dst: d, val: 0 });
                defined_regs |= 1u32 << d;
            }
            Instruction::StoreOne { dst } => {
                let d = check_reg(u32::from(dst))?;
                ops.push(IntOp::ConstI32 { dst: d, val: 1 });
                defined_regs |= 1u32 << d;
            }
            Instruction::StoreInt8 { dst, value } => {
                let d = check_reg(u32::from(dst))?;
                ops.push(IntOp::ConstI32 {
                    dst: d,
                    val: i32::from(value),
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::StoreInt16 { dst, value } => {
                let d = check_reg(u32::from(dst))?;
                ops.push(IntOp::ConstI32 {
                    dst: d,
                    val: i32::from(value),
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::StoreInt32 { dst, value } => {
                let d = check_reg(u32::from(dst))?;
                ops.push(IntOp::ConstI32 { dst: d, val: value });
                defined_regs |= 1u32 << d;
            }
            Instruction::StoreDouble { dst, value } => {
                if !value.is_finite()
                    || value.fract() != 0.0
                    || value.abs() >= SAFE_I64_LIMIT as f64
                    || value.to_bits() == (-0.0f64).to_bits()
                {
                    return None;
                }
                let d = check_reg(u32::from(dst))?;
                let v = value as i64;
                if let Ok(v32) = i32::try_from(v) {
                    ops.push(IntOp::ConstI32 { dst: d, val: v32 });
                } else {
                    let idx = u16::try_from(i64_consts.len()).ok()?;
                    i64_consts.push(v);
                    ops.push(IntOp::ConstI64Pool { dst: d, idx });
                }
                defined_regs |= 1u32 << d;
            }
            Instruction::Move { dst, src } | Instruction::MoveTake { dst, src } => {
                let d = check_reg(u32::from(dst))?;
                let s = check_reg(u32::from(src))?;
                if !is_def(defined_regs, s) {
                    return None;
                }
                ops.push(IntOp::Move { dst: d, src: s });
                defined_regs |= 1u32 << d;
            }
            Instruction::ToInt32 { dst, src } => {
                let d = check_reg(u32::from(dst))?;
                let s = check_reg(u32::from(src))?;
                if !is_def(defined_regs, s) {
                    return None;
                }
                ops.push(IntOp::ToInt32 { dst: d, src: s });
                defined_regs |= 1u32 << d;
            }
            Instruction::BitNot { value } => {
                let r = check_reg(u32::from(value))?;
                if !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::BitNot { reg: r });
            }
            Instruction::BitAnd { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::BitAnd {
                    dst: d,
                    lhs: l,
                    rhs: r,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::BitOr { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::BitOr {
                    dst: d,
                    lhs: l,
                    rhs: r,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::BitXor { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::BitXor {
                    dst: d,
                    lhs: l,
                    rhs: r,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::ShiftLeft { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::Shl {
                    dst: d,
                    lhs: l,
                    rhs: r,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::ShiftRight { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::Shr {
                    dst: d,
                    lhs: l,
                    rhs: r,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::UnsignedShiftRight { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::UShr {
                    dst: d,
                    lhs: l,
                    rhs: r,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::BitAndImm { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                if !is_def(defined_regs, l) {
                    return None;
                }
                ops.push(IntOp::BitAndImm {
                    dst: d,
                    lhs: l,
                    rhs,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::ShiftLeftImm { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                if !is_def(defined_regs, l) {
                    return None;
                }
                ops.push(IntOp::ShlImm {
                    dst: d,
                    lhs: l,
                    rhs,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::ShiftRightImm { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                if !is_def(defined_regs, l) {
                    return None;
                }
                ops.push(IntOp::ShrImm {
                    dst: d,
                    lhs: l,
                    rhs,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::Add { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::Add {
                    dst: d,
                    lhs: l,
                    rhs: r,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::AddImm { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                if !is_def(defined_regs, l) {
                    return None;
                }
                ops.push(IntOp::AddImm {
                    dst: d,
                    lhs: l,
                    rhs,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::Sub { dst, lhs, rhs } => {
                let d = check_reg(u32::from(dst))?;
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                ops.push(IntOp::Sub {
                    dst: d,
                    lhs: l,
                    rhs: r,
                });
                defined_regs |= 1u32 << d;
            }
            Instruction::Jump { address } => {
                record_jump(address.as_u32() as usize, defined_regs)?;
                ops.push(IntOp::Jump { target: 0 });
                reachable = false;
            }
            Instruction::JumpIfNotLessThan { address, lhs, rhs } => {
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                record_jump(address.as_u32() as usize, defined_regs)?;
                ops.push(IntOp::JumpIfNotLt {
                    target: 0,
                    lhs: l,
                    rhs: r,
                });
            }
            Instruction::JumpIfNotLessThanOrEqual { address, lhs, rhs } => {
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                record_jump(address.as_u32() as usize, defined_regs)?;
                ops.push(IntOp::JumpIfNotLe {
                    target: 0,
                    lhs: l,
                    rhs: r,
                });
            }
            Instruction::JumpIfNotGreaterThan { address, lhs, rhs } => {
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                record_jump(address.as_u32() as usize, defined_regs)?;
                ops.push(IntOp::JumpIfNotGt {
                    target: 0,
                    lhs: l,
                    rhs: r,
                });
            }
            Instruction::JumpIfNotGreaterThanOrEqual { address, lhs, rhs } => {
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                record_jump(address.as_u32() as usize, defined_regs)?;
                ops.push(IntOp::JumpIfNotGe {
                    target: 0,
                    lhs: l,
                    rhs: r,
                });
            }
            Instruction::JumpIfNotEqual { address, lhs, rhs }
            | Instruction::JumpIfNotLooseEq { address, lhs, rhs } => {
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                record_jump(address.as_u32() as usize, defined_regs)?;
                ops.push(IntOp::JumpIfNotEq {
                    target: 0,
                    lhs: l,
                    rhs: r,
                });
            }
            Instruction::JumpIfLooseEq { address, lhs, rhs } => {
                let l = check_reg(u32::from(lhs))?;
                let r = check_reg(u32::from(rhs))?;
                if !is_def(defined_regs, l) || !is_def(defined_regs, r) {
                    return None;
                }
                record_jump(address.as_u32() as usize, defined_regs)?;
                ops.push(IntOp::JumpIfEq {
                    target: 0,
                    lhs: l,
                    rhs: r,
                });
            }
            Instruction::PushGlobalFunc {
                binding_index,
                ic_index,
            } => {
                let b_usize = usize::from(binding_index);
                if !bindings.get(b_usize)?.is_global() {
                    return None;
                }
                let ic_idx = u16::try_from(usize::from(ic_index)).ok()?;
                call_stack.push(PendingCall {
                    ic_idx,
                    arg_start: val_stack.len(),
                });
            }
            Instruction::PushFromRegister { src } | Instruction::PushFromRegisterTake { src } => {
                if call_stack.is_empty() {
                    return None;
                }
                let s = check_reg(u32::from(src))?;
                if !is_def(defined_regs, s) {
                    return None;
                }
                let vslot = reg_base + val_stack.len();
                if vslot >= MAX_INT_REGS {
                    return None;
                }
                let vreg = vslot as u8;
                ops.push(IntOp::Move { dst: vreg, src: s });
                val_stack.push(vreg);
            }
            Instruction::Call { argument_count } => {
                let pending = call_stack.pop()?;
                let argc = usize::from(argument_count);
                if argc > 7 || val_stack.len() != pending.arg_start + argc {
                    return None;
                }
                let mut args = [0u8; 7];
                for i in 0..argc {
                    args[i] = val_stack[pending.arg_start + i];
                }
                val_stack.truncate(pending.arg_start);
                let dst_slot = reg_base + val_stack.len();
                if dst_slot >= MAX_INT_REGS {
                    return None;
                }
                let dst = dst_slot as u8;
                let site = u16::try_from(call_sites.len()).ok()?;
                call_sites.push(IntCallSite {
                    ic_idx: pending.ic_idx,
                    argc: argc as u8,
                    args,
                });
                ops.push(IntOp::CallGlobal { dst, site });
                val_stack.push(dst);
            }
            Instruction::PopIntoRegister { dst } => {
                let vreg = val_stack.pop()?;
                let d = check_reg(u32::from(dst))?;
                if let Some(IntOp::CallGlobal { dst: call_dst, .. }) = ops.last_mut()
                    && *call_dst == vreg
                {
                    *call_dst = d;
                } else {
                    ops.push(IntOp::Move { dst: d, src: vreg });
                }
                defined_regs |= 1u32 << d;
            }
            Instruction::Pop => {
                val_stack.pop()?;
            }
            Instruction::ReturnValue { src } => {
                let s = check_reg(u32::from(src))?;
                if !is_def(defined_regs, s) {
                    return None;
                }
                ops.push(IntOp::Return { src: s });
                has_return = true;
                reachable = false;
            }
            Instruction::CheckReturn => {}
            Instruction::Return => {
                ops.push(IntOp::Bail);
                reachable = false;
            }
            _ => return None,
        }
    }

    if !has_return || !call_stack.is_empty() || !val_stack.is_empty() {
        return None;
    }

    for (op_idx, target_byte_pc) in pending_jumps {
        let target_op = *pc_to_op.get(&target_byte_pc)?;
        match &mut ops[op_idx] {
            IntOp::Jump { target }
            | IntOp::JumpIfNotLt { target, .. }
            | IntOp::JumpIfNotLe { target, .. }
            | IntOp::JumpIfNotGt { target, .. }
            | IntOp::JumpIfNotGe { target, .. }
            | IntOp::JumpIfNotEq { target, .. }
            | IntOp::JumpIfEq { target, .. } => *target = target_op,
            _ => return None,
        }
    }

    let has_calls = !call_sites.is_empty();
    let fast_kind = if !has_calls {
        detect_fast_kind(param_count, param_regs, &ops)
    } else {
        IntExprFastKind::Generic
    };

    Some(Box::new(IntExprProgram {
        fast_kind,
        has_calls,
        param_count,
        param_regs: *param_regs,
        ops: ops.into_boxed_slice(),
        call_sites: call_sites.into_boxed_slice(),
        i64_consts: i64_consts.into_boxed_slice(),
    }))
}

/// Converts a bounded `i64` result back to a `JsValue` (`Integer32` if in range, else `Float64`).
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn i64_to_js_value(v: i64) -> JsValue {
    if let Ok(i) = i32::try_from(v) {
        JsValue::new(i)
    } else {
        JsValue::new(v as f64)
    }
}

/// Resolves a borrowed `JsValue` to a fast-callable `OrdinaryFunction` `CodeBlock` that carries
/// an [`IntExprProgram`], without cloning or touching any GC reference count.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn extract_int_expr_cb(
    val: &JsValue,
    caller_realm_addr: usize,
) -> Option<*const CodeBlock> {
    let func_obj = val.as_object_borrowed()?;
    let ordinary_call: fn(
        &crate::JsObject,
        usize,
        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
    ) -> crate::JsResult<crate::object::internal_methods::CallValue> =
        crate::builtins::function::function_call;
    if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
        return None;
    }
    unsafe {
        func_obj.with_ref_fast(|erased| {
            let typed: &crate::object::Object<OrdinaryFunction> =
                &*std::ptr::from_ref(erased).cast();
            let function = typed.data();
            if function
                .code
                .flags
                .get()
                .intersects(CodeBlockFlags::SLOW_CALL_MASK)
                || !function.environments.is_empty()
                || function.realm().addr() as usize != caller_realm_addr
                || function.code.int_expr.is_none()
            {
                return None;
            }
            Some(std::ptr::from_ref(&*function.code))
        })
    }
}

/// Hoisted read-only global lookup context shared across nested [`eval_int_expr_inner`] frames.
struct IntGlobalEnv<'a> {
    realm: &'a Realm,
    caller_realm_addr: usize,
    global_shape_addr: usize,
    global_storage: &'a [JsValue],
    ic_epoch: u64,
}

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn read_reg(regs: &[MaybeUninit<i64>; MAX_INT_REGS], idx: u8) -> i64 {
    // SAFETY: `try_compile_int_expr` statically verified `idx < MAX_INT_REGS` and that every
    // path reaching this read initialized `regs[idx]`.
    unsafe { regs.get_unchecked(usize::from(idx)).assume_init() }
}

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn write_reg(regs: &mut [MaybeUninit<i64>; MAX_INT_REGS], idx: u8, val: i64) {
    // SAFETY: `try_compile_int_expr` statically verified `idx < MAX_INT_REGS`.
    unsafe {
        regs.get_unchecked_mut(usize::from(idx)).write(val);
    }
}

/// Inner unboxed `i64` evaluator using hoisted [`IntGlobalEnv`] and uninitialized register file.
#[inline]
fn eval_int_expr_inner(
    cb: &CodeBlock,
    prog: &IntExprProgram,
    args: &[i64],
    global_env: Option<&IntGlobalEnv<'_>>,
    depth: u8,
) -> Option<i64> {
    let pcount = usize::from(prog.param_count);
    if args.len() < pcount {
        return None;
    }

    match prog.fast_kind {
        IntExprFastKind::WrapAdd32 => {
            let a0 = unsafe { *args.get_unchecked(0) } as i32;
            let a1 = unsafe { *args.get_unchecked(1) } as i32;
            return Some(i64::from(a0.wrapping_add(a1)));
        }
        IntExprFastKind::Rotl32 => {
            let a0 = unsafe { *args.get_unchecked(0) } as i32;
            let a1 = unsafe { *args.get_unchecked(1) } as u32;
            return Some(i64::from(a0.rotate_left(a1)));
        }
        IntExprFastKind::Generic => {}
    }

    let mut regs = [const { MaybeUninit::<i64>::uninit() }; MAX_INT_REGS];
    for i in 0..pcount {
        unsafe {
            write_reg(
                &mut regs,
                *prog.param_regs.get_unchecked(i),
                *args.get_unchecked(i),
            );
        }
    }

    let ops = &*prog.ops;
    let mut ip = 0usize;
    loop {
        match unsafe { *ops.get_unchecked(ip) } {
            IntOp::ConstI32 { dst, val } => {
                unsafe { write_reg(&mut regs, dst, i64::from(val)) };
                ip += 1;
            }
            IntOp::ConstI64Pool { dst, idx } => {
                let val = unsafe { *prog.i64_consts.get_unchecked(usize::from(idx)) };
                unsafe { write_reg(&mut regs, dst, val) };
                ip += 1;
            }
            IntOp::Move { dst, src } => {
                unsafe {
                    let v = read_reg(&regs, src);
                    write_reg(&mut regs, dst, v);
                }
                ip += 1;
            }
            IntOp::ToInt32 { dst, src } => {
                unsafe {
                    let v = i64::from(read_reg(&regs, src) as i32);
                    write_reg(&mut regs, dst, v);
                }
                ip += 1;
            }
            IntOp::BitNot { reg } => {
                unsafe {
                    let v = i64::from(!(read_reg(&regs, reg) as i32));
                    write_reg(&mut regs, reg, v);
                }
                ip += 1;
            }
            IntOp::BitAnd { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as i32) & (read_reg(&regs, rhs) as i32);
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::BitOr { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as i32) | (read_reg(&regs, rhs) as i32);
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::BitXor { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as i32) ^ (read_reg(&regs, rhs) as i32);
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::Shl { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as i32).wrapping_shl(read_reg(&regs, rhs) as u32);
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::Shr { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as i32).wrapping_shr(read_reg(&regs, rhs) as u32);
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::UShr { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as u32).wrapping_shr(read_reg(&regs, rhs) as u32);
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::BitAndImm { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as i32) & rhs;
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::ShlImm { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as i32).wrapping_shl(u32::from(rhs));
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::ShrImm { dst, lhs, rhs } => {
                unsafe {
                    let v = (read_reg(&regs, lhs) as i32).wrapping_shr(u32::from(rhs));
                    write_reg(&mut regs, dst, i64::from(v));
                }
                ip += 1;
            }
            IntOp::Add { dst, lhs, rhs } => {
                let v = unsafe { read_reg(&regs, lhs) + read_reg(&regs, rhs) };
                if v.abs() >= SAFE_I64_LIMIT {
                    return None;
                }
                unsafe { write_reg(&mut regs, dst, v) };
                ip += 1;
            }
            IntOp::AddImm { dst, lhs, rhs } => {
                let v = unsafe { read_reg(&regs, lhs) } + i64::from(rhs);
                if v.abs() >= SAFE_I64_LIMIT {
                    return None;
                }
                unsafe { write_reg(&mut regs, dst, v) };
                ip += 1;
            }
            IntOp::Sub { dst, lhs, rhs } => {
                let v = unsafe { read_reg(&regs, lhs) - read_reg(&regs, rhs) };
                if v.abs() >= SAFE_I64_LIMIT {
                    return None;
                }
                unsafe { write_reg(&mut regs, dst, v) };
                ip += 1;
            }
            IntOp::Jump { target } => {
                ip = usize::from(target);
            }
            IntOp::JumpIfNotLt { target, lhs, rhs } => {
                if unsafe { read_reg(&regs, lhs) < read_reg(&regs, rhs) } {
                    ip += 1;
                } else {
                    ip = usize::from(target);
                }
            }
            IntOp::JumpIfNotLe { target, lhs, rhs } => {
                if unsafe { read_reg(&regs, lhs) <= read_reg(&regs, rhs) } {
                    ip += 1;
                } else {
                    ip = usize::from(target);
                }
            }
            IntOp::JumpIfNotGt { target, lhs, rhs } => {
                if unsafe { read_reg(&regs, lhs) > read_reg(&regs, rhs) } {
                    ip += 1;
                } else {
                    ip = usize::from(target);
                }
            }
            IntOp::JumpIfNotGe { target, lhs, rhs } => {
                if unsafe { read_reg(&regs, lhs) >= read_reg(&regs, rhs) } {
                    ip += 1;
                } else {
                    ip = usize::from(target);
                }
            }
            IntOp::JumpIfNotEq { target, lhs, rhs } => {
                if unsafe { read_reg(&regs, lhs) == read_reg(&regs, rhs) } {
                    ip += 1;
                } else {
                    ip = usize::from(target);
                }
            }
            IntOp::JumpIfEq { target, lhs, rhs } => {
                if unsafe { read_reg(&regs, lhs) == read_reg(&regs, rhs) } {
                    ip = usize::from(target);
                } else {
                    ip += 1;
                }
            }
            IntOp::CallGlobal { dst, site } => {
                if depth >= MAX_CALL_DEPTH {
                    return None;
                }
                let genv = global_env?;
                let cs = unsafe { *prog.call_sites.get_unchecked(usize::from(site)) };
                let ic = unsafe { cb.ic.get_unchecked(usize::from(cs.ic_idx)) };
                if !ic.is_absent_from_global_lexical(genv.realm) {
                    return None;
                }
                let entry = ic.lookup_fast_slot(genv.global_shape_addr, genv.ic_epoch)?;
                if entry.proto_depth != 0 || entry.slot_attrs.is_accessor_descriptor() {
                    return None;
                }
                let slot_val =
                    unsafe { genv.global_storage.get_unchecked(entry.slot_index as usize) };
                let callee_cb = unsafe { &*extract_int_expr_cb(slot_val, genv.caller_realm_addr)? };
                let callee_prog = callee_cb.int_expr.as_deref()?;
                let n = usize::from(cs.argc);
                let res = match callee_prog.fast_kind {
                    IntExprFastKind::WrapAdd32 if n >= 2 => {
                        let a0 = unsafe { read_reg(&regs, cs.args[0]) } as i32;
                        let a1 = unsafe { read_reg(&regs, cs.args[1]) } as i32;
                        i64::from(a0.wrapping_add(a1))
                    }
                    IntExprFastKind::Rotl32 if n >= 2 => {
                        let a0 = unsafe { read_reg(&regs, cs.args[0]) } as i32;
                        let a1 = unsafe { read_reg(&regs, cs.args[1]) } as u32;
                        i64::from(a0.rotate_left(a1))
                    }
                    _ => {
                        let mut child_args = [0i64; 7];
                        for i in 0..n {
                            child_args[i] = unsafe { read_reg(&regs, *cs.args.get_unchecked(i)) };
                        }
                        eval_int_expr_inner(
                            callee_cb,
                            callee_prog,
                            &child_args[..n],
                            Some(genv),
                            depth + 1,
                        )?
                    }
                };
                unsafe { write_reg(&mut regs, dst, res) };
                ip += 1;
            }
            IntOp::Return { src } => {
                return Some(unsafe { read_reg(&regs, src) });
            }
            IntOp::Bail => {
                return None;
            }
        }
    }
}

/// Evaluates a call-free [`IntExprProgram`] directly on unboxed `i64` arguments.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn eval_int_expr_no_calls(
    cb: &CodeBlock,
    prog: &IntExprProgram,
    args: &[i64],
) -> Option<i64> {
    eval_int_expr_inner(cb, prog, args, None, 0)
}

/// Evaluates an [`IntExprProgram`] on unboxed `i64` arguments.
#[inline]
pub(crate) fn eval_int_expr_i64(
    cb: &CodeBlock,
    args: &[i64],
    ctx: &Context,
    ic_epoch: u64,
) -> Option<i64> {
    let prog = cb.int_expr.as_deref()?;
    if !prog.has_calls {
        return eval_int_expr_inner(cb, prog, args, None, 0);
    }
    let frame = ctx.vm.frame();
    let global_env = frame.realm.environment();
    if global_env.with() || global_env.poisoned() {
        return None;
    }
    let caller_realm_addr = frame.realm.addr() as usize;
    let global_obj = frame.realm.global_object();
    // SAFETY: `eval_int_expr_inner` performs strictly read-only global slot lookups, never
    // allocates, never triggers GC, and never re-entrantly mutates any JS object.
    unsafe {
        global_obj.with_ref_fast(|obj| {
            let genv = IntGlobalEnv {
                realm: &frame.realm,
                caller_realm_addr,
                global_shape_addr: obj.shape().to_addr_usize(),
                global_storage: &obj.properties().storage,
                ic_epoch,
            };
            eval_int_expr_inner(cb, prog, args, Some(&genv), 0)
        })
    }
}

/// Evaluates an [`IntExprProgram`] on a slice of [`JsValue`] arguments (from the VM stack).
#[inline]
pub(crate) fn eval_int_expr_js(
    cb: &CodeBlock,
    js_args: &[JsValue],
    ctx: &Context,
    ic_epoch: u64,
) -> Option<JsValue> {
    let prog = cb.int_expr.as_deref()?;
    let pcount = usize::from(prog.param_count);
    if js_args.len() < pcount {
        return None;
    }
    match prog.fast_kind {
        IntExprFastKind::WrapAdd32 => {
            let a0 = unsafe { js_args.get_unchecked(0) }.as_i32()?;
            let a1 = unsafe { js_args.get_unchecked(1) }.as_i32()?;
            return Some(JsValue::new(a0.wrapping_add(a1)));
        }
        IntExprFastKind::Rotl32 => {
            let a0 = unsafe { js_args.get_unchecked(0) }.as_i32()?;
            let a1 = unsafe { js_args.get_unchecked(1) }.as_i32()?;
            return Some(JsValue::new(a0.rotate_left(a1 as u32)));
        }
        IntExprFastKind::Generic => {}
    }
    let mut raw_args = [0i64; MAX_INT_PARAMS];
    for i in 0..pcount {
        let a = unsafe { js_args.get_unchecked(i) };
        if let Some(iv) = a.as_i32() {
            raw_args[i] = i64::from(iv);
        } else {
            return None;
        }
    }
    let res = eval_int_expr_i64(cb, &raw_args[..pcount], ctx, ic_epoch)?;
    Some(i64_to_js_value(res))
}
