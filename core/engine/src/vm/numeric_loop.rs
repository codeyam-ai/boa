//! Compile-time recognition and unboxed execution of straight-line numeric and
//! `TypedArray` counted inner loops.
//!
//! Counted `for` loops whose body is a single basic block of pure numeric,
//! bitwise/shift, local-move, and `TypedArray` element-access instructions are
//! compiled into a compact [`NumericLoop`] micro-program attached to [`CodeBlock`].
//! When the VM reaches a qualifying loop backedge, it validates all referenced
//! `TypedArray` views and live-in numeric scalars ONCE outside the loop, extracts
//! raw buffer pointers (deduplicating aliasing `ArrayBuffer`s), and executes the
//! remaining iterations in an unboxed `f64` register file with zero NaN-boxing,
//! zero `GcRefCell` borrow traffic, and exact bailout back to the interpreter on
//! any out-of-bounds access, loop-iteration limit, or interrupt safepoint.

use crate::{
    JsValue,
    builtins::{
        array_buffer::ArrayBuffer,
        number::f64_to_int32,
        typed_array::{TypedArray, TypedArrayKind},
    },
    object::JsObject,
    vm::{
        Handler,
        opcode::{Bytecode, Instruction, InstructionIterator},
    },
};

/// Maximum distinct scalar local registers in a single [`NumericLoop`].
/// Must be <= 64 (bitmask width) and < 128 (bit 7 encodes `MoveTake` in `move_pool`).
const MAX_SCALARS: usize = 64;

/// Maximum distinct `TypedArray` registers in a single [`NumericLoop`].
const MAX_TAS: usize = 8;

/// Maximum bytecode instructions in a single recognized loop body.
const MAX_BODY_OPS: usize = 128;

/// Maximum iterations per chunk when an interrupt hook is installed.
const INTERRUPT_CHUNK_ITERS: usize = 4096;

/// Bit set in `move_pool` source byte to mark a `MoveTake` (marks source undefined on exit).
const MOVE_TAKE_BIT: u8 = 0x80;

/// Loop backedge increment/decrement and comparison condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum LoopCond {
    /// `++counter < limit`
    IncLt,
    /// `++counter <= limit`
    IncLe,
    /// `--counter > limit`
    DecGt,
    /// `--counter >= limit`
    DecGe,
}

/// Compact (<= 8 bytes) unboxed micro-operation inside a [`NumericLoop`].
#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub(crate) enum NumericOp {
    ConstI16 {
        dst: u8,
        val: i16,
    },
    ConstPool {
        dst: u8,
        idx: u16,
    },
    Move {
        dst: u8,
        src: u8,
    },
    MoveTake {
        dst: u8,
        src: u8,
    },
    /// Fused run of consecutive `Move`/`MoveTake` ops in `move_pool[start..start + len]`.
    MoveRun {
        start: u16,
        len: u16,
    },
    Add {
        dst: u8,
        a: u8,
        b: u8,
    },
    Sub {
        dst: u8,
        a: u8,
        b: u8,
    },
    Mul {
        dst: u8,
        a: u8,
        b: u8,
    },
    Div {
        dst: u8,
        a: u8,
        b: u8,
    },
    AddMul {
        dst: u8,
        acc: u8,
        a: u8,
        b: u8,
    },
    SubMul {
        dst: u8,
        acc: u8,
        a: u8,
        b: u8,
    },
    /// Fused 4-term non-FMA dot product `(((a0*b0) + (a1*b1)) + (a2*b2)) + (a3*b3)`.
    Dot4 {
        dst: u8,
        idx: u16,
    },
    AddI16 {
        dst: u8,
        src: u8,
        imm: i16,
    },
    AddPool {
        dst: u8,
        src: u8,
        idx: u16,
    },
    Neg {
        reg: u8,
    },
    ToInt32 {
        dst: u8,
        src: u8,
    },
    BitNot {
        reg: u8,
    },
    BitAnd {
        dst: u8,
        a: u8,
        b: u8,
    },
    BitOr {
        dst: u8,
        a: u8,
        b: u8,
    },
    BitXor {
        dst: u8,
        a: u8,
        b: u8,
    },
    BitAndI16 {
        dst: u8,
        src: u8,
        imm: i16,
    },
    BitAndPool {
        dst: u8,
        src: u8,
        idx: u16,
    },
    Shl {
        dst: u8,
        a: u8,
        b: u8,
    },
    Shr {
        dst: u8,
        a: u8,
        b: u8,
    },
    UShr {
        dst: u8,
        a: u8,
        b: u8,
    },
    ShlImm {
        dst: u8,
        src: u8,
        shift: u8,
    },
    ShrImm {
        dst: u8,
        src: u8,
        shift: u8,
    },
    /// Peephole-fused `(src >> shift) & mask` for `0..=255` masks.
    ShrAndU8 {
        dst: u8,
        src: u8,
        shift: u8,
        mask: u8,
    },
    /// Peephole-fused 4-byte unpack: `x & 0xff`, `(x>>8)&0xff`, `(x>>16)&0xff`, `(x>>24)&0xff`.
    UnpackBytes4 {
        src: u8,
        idx: u16,
    },
    /// Peephole-fused `(a + b) << shift` (`shift == 0` is `ToInt32(a + b)`).
    AddShlImm {
        dst: u8,
        a: u8,
        b: u8,
        shift: u8,
    },
    /// Peephole-fused `acc + ((a + b) << shift)` via `u8x4_pool[idx] = [acc, a, b, shift]`.
    AccAddShlImm {
        dst: u8,
        idx: u16,
    },
    /// `dst = ta[idx + offset]` (bails to VM if index is non-integer or OOB).
    LoadTa {
        dst: u8,
        ta: u8,
        idx: u8,
        offset: i8,
    },
    /// `idx += 1; dst = ta[idx]` (bails before mutating `idx` if OOB).
    IncLoadTa {
        dst: u8,
        ta: u8,
        idx: u8,
    },
    /// `ta[idx + offset] = val` (bails to VM if index is non-integer or OOB).
    StoreTa {
        val: u8,
        ta: u8,
        idx: u8,
        offset: i8,
    },
    /// Contiguous 4-element `TypedArray` store `ta[idx + 0..=3] = [v0, v1, v2, v3]`.
    StoreTa4 {
        ta: u8,
        idx: u8,
        pool_idx: u16,
    },
}

const _: () = assert!(size_of::<NumericOp>() <= 8);

/// Precompiled straight-line numeric / `TypedArray` inner loop attached to a [`CodeBlock`].
#[derive(Clone, Debug)]
pub(crate) struct NumericLoop {
    pub(crate) body_start: u32,
    pub(crate) backedge_pc: u32,
    pub(crate) exit_pc: u32,
    pub(crate) cond: LoopCond,
    pub(crate) counter_slot: u8,
    pub(crate) limit_slot: u8,
    pub(crate) ta_written_mask: u8,
    pub(crate) input_mask: u64,
    pub(crate) written_mask: u64,
    pub(crate) taken_at_end: u64,
    pub(crate) scalar_vm_regs: Box<[u32]>,
    pub(crate) ta_vm_regs: Box<[u32]>,
    pub(crate) ops: Box<[NumericOp]>,
    pub(crate) orig_pcs: Box<[u32]>,
    pub(crate) const_pool: Box<[f64]>,
    pub(crate) i32_pool: Box<[i32]>,
    pub(crate) move_pool: Box<[(u8, u8)]>,
    pub(crate) dot4_pool: Box<[[u8; 8]]>,
    pub(crate) u8x4_pool: Box<[[u8; 4]]>,
}

/// Scans a finalized function's bytecode and compiles any qualifying straight-line
/// numeric / `TypedArray` counted inner loops into [`NumericLoop`] plans.
pub(crate) fn try_compile_numeric_loops(
    bytecode: &Bytecode,
    register_count: u32,
    handlers: &[Handler],
) -> Option<Box<[NumericLoop]>> {
    let mut decoded: Vec<(u32, Instruction)> = Vec::new();
    let mut iter = InstructionIterator::new(bytecode);
    while let Some((pc, _opcode, instr)) = iter.next() {
        decoded.push((pc as u32, instr));
    }
    if decoded.is_empty() {
        return None;
    }

    let mut backedges: Vec<(usize, u32, LoopCond, u32, u32)> = Vec::new();
    for (idx, &(pc, ref instr)) in decoded.iter().enumerate() {
        let matched = match *instr {
            Instruction::LoopIncJumpIfLessThan {
                address,
                counter,
                limit,
            } => Some((
                address.as_u32(),
                LoopCond::IncLt,
                u32::from(counter),
                u32::from(limit),
            )),
            Instruction::LoopIncJumpIfLessThanOrEqual {
                address,
                counter,
                limit,
            } => Some((
                address.as_u32(),
                LoopCond::IncLe,
                u32::from(counter),
                u32::from(limit),
            )),
            Instruction::LoopDecJumpIfGreaterThan {
                address,
                counter,
                limit,
            } => Some((
                address.as_u32(),
                LoopCond::DecGt,
                u32::from(counter),
                u32::from(limit),
            )),
            Instruction::LoopDecJumpIfGreaterThanOrEqual {
                address,
                counter,
                limit,
            } => Some((
                address.as_u32(),
                LoopCond::DecGe,
                u32::from(counter),
                u32::from(limit),
            )),
            _ => None,
        };
        if let Some((target, cond, counter, limit)) = matched
            && target < pc
        {
            backedges.push((idx, target, cond, counter, limit));
        }
    }
    if backedges.is_empty() {
        return None;
    }

    let mut loops = Vec::new();
    for (backedge_idx, body_start, cond, counter_reg, limit_reg) in backedges {
        let backedge_pc = decoded[backedge_idx].0;
        let overlaps_handler = handlers
            .iter()
            .any(|h| h.start.as_u32() <= backedge_pc && h.end.as_u32() > body_start);
        if overlaps_handler {
            continue;
        }
        let Ok(start_idx) = decoded.binary_search_by_key(&body_start, |&(pc, _)| pc) else {
            continue;
        };
        if start_idx >= backedge_idx || backedge_idx - start_idx > MAX_BODY_OPS {
            continue;
        }
        let exit_pc = decoded
            .get(backedge_idx + 1)
            .map_or(backedge_pc + 13, |&(pc, _)| pc);
        if let Some(plan) = compile_single_loop(
            &decoded,
            start_idx,
            backedge_idx,
            body_start,
            backedge_pc,
            exit_pc,
            cond,
            counter_reg,
            limit_reg,
            register_count,
        ) {
            loops.push(plan);
        }
    }

    if loops.is_empty() {
        None
    } else {
        Some(loops.into_boxed_slice())
    }
}

fn instr_may_read_reg(instr: &Instruction, target: u32) -> bool {
    match *instr {
        Instruction::StoreZero { .. }
        | Instruction::StoreOne { .. }
        | Instruction::StoreInt8 { .. }
        | Instruction::StoreInt16 { .. }
        | Instruction::StoreInt32 { .. }
        | Instruction::StoreFloat { .. }
        | Instruction::StoreDouble { .. }
        | Instruction::StoreNan { .. }
        | Instruction::StorePositiveInfinity { .. }
        | Instruction::StoreNegativeInfinity { .. }
        | Instruction::StoreNull { .. }
        | Instruction::StoreTrue { .. }
        | Instruction::StoreFalse { .. }
        | Instruction::StoreUndefined { .. }
        | Instruction::StoreLiteral { .. }
        | Instruction::StoreNewArray { .. }
        | Instruction::GetArgument { .. }
        | Instruction::GetName { .. }
        | Instruction::GetNameGlobal { .. }
        | Instruction::GetThisPropertyByName { .. }
        | Instruction::Jump { .. }
        | Instruction::CheckReturn
        | Instruction::Return
        | Instruction::IncrementLoopIteration => false,
        Instruction::Move { src, .. }
        | Instruction::MoveTake { src, .. }
        | Instruction::Inc { src, .. }
        | Instruction::Dec { src, .. }
        | Instruction::ToInt32 { src, .. }
        | Instruction::AddImm { lhs: src, .. }
        | Instruction::BitAndImm { lhs: src, .. }
        | Instruction::ShiftLeftImm { lhs: src, .. }
        | Instruction::ShiftRightImm { lhs: src, .. }
        | Instruction::ReturnValue { src }
        | Instruction::PushFromRegister { src }
        | Instruction::PushFromRegisterTake { src }
        | Instruction::SetAccumulator { src }
        | Instruction::SetAccumulatorTake { src }
        | Instruction::SetName { src, .. }
        | Instruction::SetNameTake { src, .. }
        | Instruction::SetThisPropertyByName { value: src, .. }
        | Instruction::SetThisPropertyByNameTake { value: src, .. }
        | Instruction::JumpIfTrue { value: src, .. }
        | Instruction::JumpIfFalse { value: src, .. }
        | Instruction::JumpIfNotUndefined { value: src, .. }
        | Instruction::JumpIfNullOrUndefined { value: src, .. }
        | Instruction::JumpIfLooseNull { value: src, .. }
        | Instruction::JumpIfNotLooseNull { value: src, .. }
        | Instruction::GetPropertyByName { value: src, .. }
        | Instruction::PushMethodByName { value: src, .. } => u32::from(src) == target,
        Instruction::Neg { value } | Instruction::BitNot { value } => u32::from(value) == target,
        Instruction::Add { lhs, rhs, .. }
        | Instruction::Sub { lhs, rhs, .. }
        | Instruction::Mul { lhs, rhs, .. }
        | Instruction::Div { lhs, rhs, .. }
        | Instruction::Mod { lhs, rhs, .. }
        | Instruction::Pow { lhs, rhs, .. }
        | Instruction::BitAnd { lhs, rhs, .. }
        | Instruction::BitOr { lhs, rhs, .. }
        | Instruction::BitXor { lhs, rhs, .. }
        | Instruction::ShiftLeft { lhs, rhs, .. }
        | Instruction::ShiftRight { lhs, rhs, .. }
        | Instruction::UnsignedShiftRight { lhs, rhs, .. }
        | Instruction::Eq { lhs, rhs, .. }
        | Instruction::NotEq { lhs, rhs, .. }
        | Instruction::StrictEq { lhs, rhs, .. }
        | Instruction::StrictNotEq { lhs, rhs, .. }
        | Instruction::LessThan { lhs, rhs, .. }
        | Instruction::LessThanOrEq { lhs, rhs, .. }
        | Instruction::GreaterThan { lhs, rhs, .. }
        | Instruction::GreaterThanOrEq { lhs, rhs, .. }
        | Instruction::JumpIfNotLessThan { lhs, rhs, .. }
        | Instruction::JumpIfNotLessThanOrEqual { lhs, rhs, .. }
        | Instruction::JumpIfNotGreaterThan { lhs, rhs, .. }
        | Instruction::JumpIfNotGreaterThanOrEqual { lhs, rhs, .. }
        | Instruction::LoopIncJumpIfLessThan {
            counter: lhs,
            limit: rhs,
            ..
        }
        | Instruction::LoopIncJumpIfLessThanOrEqual {
            counter: lhs,
            limit: rhs,
            ..
        }
        | Instruction::LoopDecJumpIfGreaterThan {
            counter: lhs,
            limit: rhs,
            ..
        }
        | Instruction::LoopDecJumpIfGreaterThanOrEqual {
            counter: lhs,
            limit: rhs,
            ..
        }
        | Instruction::IncGetByVal {
            key: lhs,
            object: rhs,
            ..
        }
        | Instruction::GetByValImm {
            key: lhs,
            object: rhs,
            ..
        }
        | Instruction::SetPropertyByName {
            value: lhs,
            object: rhs,
            ..
        }
        | Instruction::SetPropertyByNameTake {
            value: lhs,
            object: rhs,
            ..
        } => u32::from(lhs) == target || u32::from(rhs) == target,
        Instruction::AddMul { acc, a, b, .. } | Instruction::SubMul { acc, a, b, .. } => {
            u32::from(acc) == target || u32::from(a) == target || u32::from(b) == target
        }
        Instruction::MulAdd { a, b, c, .. } => {
            u32::from(a) == target || u32::from(b) == target || u32::from(c) == target
        }
        Instruction::GetPropertyByValue {
            key,
            receiver,
            object,
            ..
        } => {
            u32::from(key) == target || u32::from(receiver) == target || u32::from(object) == target
        }
        Instruction::SetPropertyByValue {
            value,
            key,
            receiver,
            object,
        } => {
            u32::from(value) == target
                || u32::from(key) == target
                || u32::from(receiver) == target
                || u32::from(object) == target
        }
        _ => true,
    }
}

/// Returns `true` if `instr` unconditionally overwrites `target` when executed.
/// Always called AFTER confirming `!instr_may_read_reg(instr, target)`.
fn instr_writes_reg(instr: &Instruction, target: u32) -> bool {
    match *instr {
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
        | Instruction::StoreNewArray { dst }
        | Instruction::GetArgument { dst, .. }
        | Instruction::GetName { dst, .. }
        | Instruction::GetNameGlobal { dst, .. }
        | Instruction::GetThisPropertyByName { dst, .. }
        | Instruction::GetPropertyByName { dst, .. }
        | Instruction::GetPropertyByValue { dst, .. }
        | Instruction::GetByValImm { dst, .. }
        | Instruction::IncGetByVal { dst, .. }
        | Instruction::Move { dst, .. }
        | Instruction::MoveTake { dst, .. }
        | Instruction::Inc { dst, .. }
        | Instruction::Dec { dst, .. }
        | Instruction::ToInt32 { dst, .. }
        | Instruction::AddImm { dst, .. }
        | Instruction::BitAndImm { dst, .. }
        | Instruction::ShiftLeftImm { dst, .. }
        | Instruction::ShiftRightImm { dst, .. }
        | Instruction::Add { dst, .. }
        | Instruction::Sub { dst, .. }
        | Instruction::Mul { dst, .. }
        | Instruction::Div { dst, .. }
        | Instruction::Mod { dst, .. }
        | Instruction::Pow { dst, .. }
        | Instruction::BitAnd { dst, .. }
        | Instruction::BitOr { dst, .. }
        | Instruction::BitXor { dst, .. }
        | Instruction::ShiftLeft { dst, .. }
        | Instruction::ShiftRight { dst, .. }
        | Instruction::UnsignedShiftRight { dst, .. }
        | Instruction::AddMul { dst, .. }
        | Instruction::MulAdd { dst, .. }
        | Instruction::SubMul { dst, .. } => u32::from(dst) == target,
        Instruction::Neg { value } | Instruction::BitNot { value } => u32::from(value) == target,
        _ => false,
    }
}

/// Forward CFG reachability proof: returns `true` iff VM register `target` is
/// guaranteed never read before being overwritten (or returning from the function)
/// along EVERY control-flow path starting at `decoded[start_pc_idx]`.
fn is_vm_reg_dead_from(decoded: &[(u32, Instruction)], target: u32, start_pc_idx: usize) -> bool {
    let mut visited = vec![false; decoded.len()];
    let mut stack = vec![start_pc_idx];
    while let Some(mut k) = stack.pop() {
        while k < decoded.len() {
            if visited[k] {
                break;
            }
            visited[k] = true;
            let instr = &decoded[k].1;
            if instr_may_read_reg(instr, target) {
                return false;
            }
            if instr_writes_reg(instr, target) {
                break;
            }
            match *instr {
                Instruction::Return
                | Instruction::ReturnValue { .. }
                | Instruction::CheckReturn => {
                    break;
                }
                Instruction::Jump { address } => {
                    let Ok(next) = decoded.binary_search_by_key(&address.as_u32(), |&(pc, _)| pc)
                    else {
                        return false;
                    };
                    k = next;
                }
                Instruction::JumpIfTrue { address, .. }
                | Instruction::JumpIfFalse { address, .. }
                | Instruction::JumpIfNotUndefined { address, .. }
                | Instruction::JumpIfNullOrUndefined { address, .. }
                | Instruction::JumpIfLooseNull { address, .. }
                | Instruction::JumpIfNotLooseNull { address, .. }
                | Instruction::JumpIfNotLessThan { address, .. }
                | Instruction::JumpIfNotLessThanOrEqual { address, .. }
                | Instruction::JumpIfNotGreaterThan { address, .. }
                | Instruction::JumpIfNotGreaterThanOrEqual { address, .. }
                | Instruction::LoopIncJumpIfLessThan { address, .. }
                | Instruction::LoopIncJumpIfLessThanOrEqual { address, .. }
                | Instruction::LoopDecJumpIfGreaterThan { address, .. }
                | Instruction::LoopDecJumpIfGreaterThanOrEqual { address, .. } => {
                    let Ok(branch) = decoded.binary_search_by_key(&address.as_u32(), |&(pc, _)| pc)
                    else {
                        return false;
                    };
                    stack.push(branch);
                    k += 1;
                }
                _ => {
                    // Non-control-flow instruction (we already verified !instr_may_read_reg
                    // which returns true for all unrecognized instructions).
                    k += 1;
                }
            }
        }
    }
    true
}

/// Returns `true` iff local scalar `slot` is provably dead immediately after
/// `ops[after_idx]`, checking both within the loop body (including wrap-around)
/// and on all CFG paths after loop exit (`decoded[backedge_idx + 1]`).
#[allow(clippy::too_many_arguments)]
fn is_slot_dead_after(
    ops: &[NumericOp],
    slot: u8,
    after_idx: usize,
    scalar_regs: &[u32],
    decoded: &[(u32, Instruction)],
    backedge_idx: usize,
    move_pool: &[(u8, u8)],
    dot4_pool: &[[u8; 8]],
    u8x4_pool: &[[u8; 4]],
) -> bool {
    let op_reads = |op: NumericOp| -> bool {
        let mut read = false;
        for_each_op_read(op, move_pool, dot4_pool, u8x4_pool, |r| {
            if r == slot {
                read = true;
            }
        });
        read
    };
    let op_writes = |op: NumericOp| -> bool {
        let mut def = 0u64;
        let mut wr = 0u64;
        let mut tk = 0u64;
        apply_op_writes(op, move_pool, u8x4_pool, &mut def, &mut wr, &mut tk);
        (wr >> slot) & 1 != 0
    };

    // 1. Forward scan inside the remaining loop body.
    for &op in &ops[after_idx + 1..] {
        if op_reads(op) {
            return false;
        }
        if op_writes(op) {
            return true;
        }
    }

    // 2. Check wrap-around to the start of the next iteration.
    for &op in &ops[..=after_idx] {
        if op_reads(op) {
            return false;
        }
        if op_writes(op) {
            break;
        }
    }

    // 3. Check all control-flow paths after the loop exits.
    is_vm_reg_dead_from(decoded, scalar_regs[slot as usize], backedge_idx + 1)
}

/// Runs general peephole fusions over a straight-line [`NumericOp`] basic block.
///
/// Every fusion preserves exact ECMAScript IEEE-754 and bailout semantics: an
/// intermediate register `t` is elided only when `t` is overwritten by the fused
/// instruction or proven dead after the fused consumer across the entire CFG.
#[allow(clippy::too_many_arguments)]
fn peephole_optimize(
    mut ops: Vec<NumericOp>,
    mut orig_pcs: Vec<u32>,
    scalar_regs: &[u32],
    decoded: &[(u32, Instruction)],
    backedge_idx: usize,
    move_pool: &mut Vec<(u8, u8)>,
    dot4_pool: &mut Vec<[u8; 8]>,
    u8x4_pool: &mut Vec<[u8; 4]>,
) -> (Vec<NumericOp>, Vec<u32>) {
    // Pass 1: Fuse `Dot4`, `UnpackBytes4`, `ConstI16 + Sub -> AddI16`, and `Add + ToInt32/ShlImm -> AddShlImm`.
    let mut out_ops = Vec::with_capacity(ops.len());
    let mut out_pcs = Vec::with_capacity(orig_pcs.len());
    let mut i = 0;
    while i < ops.len() {
        // 4-term non-FMA dot product: Mul + 3x AddMul.
        if i + 3 < ops.len()
            && let NumericOp::Mul {
                dst: t1,
                a: a0,
                b: b0,
            } = ops[i]
            && let NumericOp::AddMul {
                dst: t2,
                acc: acc1,
                a: a1,
                b: b1,
            } = ops[i + 1]
            && let NumericOp::AddMul {
                dst: t3,
                acc: acc2,
                a: a2,
                b: b2,
            } = ops[i + 2]
            && let NumericOp::AddMul {
                dst,
                acc: acc3,
                a: a3,
                b: b3,
            } = ops[i + 3]
            && acc1 == t1
            && acc2 == t2
            && acc3 == t3
            && ![a1, b1, a2, b2, a3, b3].contains(&t1)
            && ![a2, b2, a3, b3].contains(&t2)
            && ![a3, b3].contains(&t3)
            && (t1 == t2
                || t1 == t3
                || t1 == dst
                || is_slot_dead_after(
                    &ops,
                    t1,
                    i + 1,
                    scalar_regs,
                    decoded,
                    backedge_idx,
                    move_pool,
                    dot4_pool,
                    u8x4_pool,
                ))
            && (t2 == t3
                || t2 == dst
                || is_slot_dead_after(
                    &ops,
                    t2,
                    i + 2,
                    scalar_regs,
                    decoded,
                    backedge_idx,
                    move_pool,
                    dot4_pool,
                    u8x4_pool,
                ))
            && (t3 == dst
                || is_slot_dead_after(
                    &ops,
                    t3,
                    i + 3,
                    scalar_regs,
                    decoded,
                    backedge_idx,
                    move_pool,
                    dot4_pool,
                    u8x4_pool,
                ))
            && let Ok(pool_idx) = u16::try_from(dot4_pool.len())
        {
            dot4_pool.push([a0, b0, a1, b1, a2, b2, a3, b3]);
            out_ops.push(NumericOp::Dot4 { dst, idx: pool_idx });
            out_pcs.push(orig_pcs[i]);
            i += 4;
            continue;
        }

        // 4-byte RGBA/channel unpack: `x & 0xff`, `(x>>8)&0xff`, `(x>>16)&0xff`, `(x>>24)&0xff`.
        if i + 3 < ops.len()
            && let NumericOp::BitAndI16 {
                dst: d0,
                src: x0,
                imm: 0xff,
            } = ops[i]
            && let NumericOp::ShrAndU8 {
                dst: d1,
                src: x1,
                shift: 8,
                mask: 0xff,
            } = ops[i + 1]
            && let NumericOp::ShrAndU8 {
                dst: d2,
                src: x2,
                shift: 16,
                mask: 0xff,
            } = ops[i + 2]
            && let NumericOp::ShrAndU8 {
                dst: d3,
                src: x3,
                shift: 24,
                mask: 0xff,
            } = ops[i + 3]
            && x0 == x1
            && x0 == x2
            && x0 == x3
            && x0 != d0
            && x0 != d1
            && x0 != d2
            && let Ok(pool_idx) = u16::try_from(u8x4_pool.len())
        {
            u8x4_pool.push([d0, d1, d2, d3]);
            out_ops.push(NumericOp::UnpackBytes4 {
                src: x0,
                idx: pool_idx,
            });
            out_pcs.push(orig_pcs[i]);
            i += 4;
            continue;
        }

        // `ConstI16(t, v)` + `Sub(dst, lhs, t)` -> `AddI16(dst, lhs, -v)`.
        if i + 1 < ops.len()
            && let NumericOp::ConstI16 { dst: t, val } = ops[i]
            && let Some(neg) = val.checked_neg()
            && let NumericOp::Sub { dst, a: lhs, b } = ops[i + 1]
            && b == t
            && lhs != t
            && (t == dst
                || is_slot_dead_after(
                    &ops,
                    t,
                    i + 1,
                    scalar_regs,
                    decoded,
                    backedge_idx,
                    move_pool,
                    dot4_pool,
                    u8x4_pool,
                ))
        {
            out_ops.push(NumericOp::AddI16 {
                dst,
                src: lhs,
                imm: neg,
            });
            out_pcs.push(orig_pcs[i]);
            i += 2;
            continue;
        }

        // `Add(t, a, b)` + `ToInt32(dst, t)` / `ShlImm(dst, t, shift)` -> `AddShlImm`.
        if i + 1 < ops.len()
            && let NumericOp::Add { dst: t, a, b } = ops[i]
        {
            let fused_shift = match ops[i + 1] {
                NumericOp::ToInt32 { dst, src } if src == t => Some((dst, 0u8)),
                NumericOp::ShlImm { dst, src, shift } if src == t => Some((dst, shift)),
                _ => None,
            };
            if let Some((dst, shift)) = fused_shift
                && (t == dst
                    || is_slot_dead_after(
                        &ops,
                        t,
                        i + 1,
                        scalar_regs,
                        decoded,
                        backedge_idx,
                        move_pool,
                        dot4_pool,
                        u8x4_pool,
                    ))
            {
                out_ops.push(NumericOp::AddShlImm { dst, a, b, shift });
                out_pcs.push(orig_pcs[i]);
                i += 2;
                continue;
            }
        }

        out_ops.push(ops[i]);
        out_pcs.push(orig_pcs[i]);
        i += 1;
    }

    ops = out_ops;
    orig_pcs = out_pcs;

    // Pass 2: Fuse `AddShlImm(t, a, b, s)` + `Add(dst, acc, t)` -> `AccAddShlImm`,
    // contiguous `StoreTa(v0..v3, ta, idx, 0..=3)` -> `StoreTa4`,
    // and runs of >= 2 `Move`/`MoveTake` ops -> `MoveRun`.
    let mut out_ops2 = Vec::with_capacity(ops.len());
    let mut out_pcs2 = Vec::with_capacity(orig_pcs.len());
    let mut j = 0;
    while j < ops.len() {
        // `AddShlImm(t, a, b, shift)` + `Add(dst, acc, t)` -> `AccAddShlImm`.
        if j + 1 < ops.len()
            && let NumericOp::AddShlImm {
                dst: t,
                a,
                b,
                shift,
            } = ops[j]
            && let NumericOp::Add {
                dst,
                a: add_a,
                b: add_b,
            } = ops[j + 1]
            && (add_a == t || add_b == t)
            && !(add_a == t && add_b == t)
            && (t == dst
                || is_slot_dead_after(
                    &ops,
                    t,
                    j + 1,
                    scalar_regs,
                    decoded,
                    backedge_idx,
                    move_pool,
                    dot4_pool,
                    u8x4_pool,
                ))
            && let Ok(pool_idx) = u16::try_from(u8x4_pool.len())
        {
            let acc = if add_a == t { add_b } else { add_a };
            u8x4_pool.push([acc, a, b, shift]);
            out_ops2.push(NumericOp::AccAddShlImm { dst, idx: pool_idx });
            out_pcs2.push(orig_pcs[j]);
            j += 2;
            continue;
        }

        // 4 contiguous TypedArray stores `ta[idx + 0..=3]`.
        if j + 3 < ops.len()
            && let NumericOp::StoreTa {
                val: v0,
                ta: ta0,
                idx: i0,
                offset: 0,
            } = ops[j]
            && let NumericOp::StoreTa {
                val: v1,
                ta: ta1,
                idx: i1,
                offset: 1,
            } = ops[j + 1]
            && let NumericOp::StoreTa {
                val: v2,
                ta: ta2,
                idx: i2,
                offset: 2,
            } = ops[j + 2]
            && let NumericOp::StoreTa {
                val: v3,
                ta: ta3,
                idx: i3,
                offset: 3,
            } = ops[j + 3]
            && ta0 == ta1
            && ta0 == ta2
            && ta0 == ta3
            && i0 == i1
            && i0 == i2
            && i0 == i3
            && let Ok(pool_idx) = u16::try_from(u8x4_pool.len())
        {
            u8x4_pool.push([v0, v1, v2, v3]);
            out_ops2.push(NumericOp::StoreTa4 {
                ta: ta0,
                idx: i0,
                pool_idx,
            });
            out_pcs2.push(orig_pcs[j]);
            j += 4;
            continue;
        }

        // Run of >= 2 consecutive `Move` / `MoveTake` instructions -> `MoveRun`.
        if matches!(ops[j], NumericOp::Move { .. } | NumericOp::MoveTake { .. }) {
            let mut end = j + 1;
            while end < ops.len()
                && matches!(
                    ops[end],
                    NumericOp::Move { .. } | NumericOp::MoveTake { .. }
                )
            {
                end += 1;
            }
            let run_len = end - j;
            if run_len >= 2
                && let Ok(start) = u16::try_from(move_pool.len())
                && let Ok(len) = u16::try_from(run_len)
            {
                for &m in &ops[j..end] {
                    match m {
                        NumericOp::Move { dst, src } => move_pool.push((dst, src)),
                        NumericOp::MoveTake { dst, src } => {
                            move_pool.push((dst, src | MOVE_TAKE_BIT));
                        }
                        _ => unreachable!(),
                    }
                }
                out_ops2.push(NumericOp::MoveRun { start, len });
                out_pcs2.push(orig_pcs[j]);
                j = end;
                continue;
            }
        }

        out_ops2.push(ops[j]);
        out_pcs2.push(orig_pcs[j]);
        j += 1;
    }

    (out_ops2, out_pcs2)
}

#[allow(clippy::too_many_arguments)]
fn compile_single_loop(
    decoded: &[(u32, Instruction)],
    start_idx: usize,
    backedge_idx: usize,
    body_start: u32,
    backedge_pc: u32,
    exit_pc: u32,
    cond: LoopCond,
    counter_reg: u32,
    limit_reg: u32,
    register_count: u32,
) -> Option<NumericLoop> {
    let mut ta_regs: Vec<u32> = Vec::new();
    let mut ta_written_mask: u8 = 0;
    let mut scalar_regs: Vec<u32> = Vec::new();

    let alloc_ta = |ta_regs: &mut Vec<u32>, reg: u32| -> Option<u8> {
        if reg >= register_count {
            return None;
        }
        if let Some(pos) = ta_regs.iter().position(|&r| r == reg) {
            return Some(pos as u8);
        }
        if ta_regs.len() >= MAX_TAS {
            return None;
        }
        let slot = ta_regs.len() as u8;
        ta_regs.push(reg);
        Some(slot)
    };

    let alloc_scalar = |scalar_regs: &mut Vec<u32>, reg: u32| -> Option<u8> {
        if reg >= register_count {
            return None;
        }
        if let Some(pos) = scalar_regs.iter().position(|&r| r == reg) {
            return Some(pos as u8);
        }
        if scalar_regs.len() >= MAX_SCALARS {
            return None;
        }
        let slot = scalar_regs.len() as u8;
        scalar_regs.push(reg);
        Some(slot)
    };

    let counter_slot = alloc_scalar(&mut scalar_regs, counter_reg)?;
    let limit_slot = alloc_scalar(&mut scalar_regs, limit_reg)?;

    let mut ops: Vec<NumericOp> = Vec::with_capacity(backedge_idx - start_idx);
    let mut orig_pcs: Vec<u32> = Vec::with_capacity(backedge_idx - start_idx);
    let mut const_pool: Vec<f64> = Vec::new();
    let mut i32_pool: Vec<i32> = Vec::new();

    let add_const = |pool: &mut Vec<f64>, val: f64| -> Option<u16> {
        let bits = val.to_bits();
        if let Some(pos) = pool.iter().position(|v| v.to_bits() == bits) {
            return u16::try_from(pos).ok();
        }
        let idx = u16::try_from(pool.len()).ok()?;
        pool.push(val);
        Some(idx)
    };

    let add_i32 = |pool: &mut Vec<i32>, val: i32| -> Option<u16> {
        if let Some(pos) = pool.iter().position(|&v| v == val) {
            return u16::try_from(pos).ok();
        }
        let idx = u16::try_from(pool.len()).ok()?;
        pool.push(val);
        Some(idx)
    };

    let mut i = start_idx;
    while i < backedge_idx {
        let (pc, ref instr) = decoded[i];

        // Peephole: `ShiftRightImm(t, src, s)` + `BitAndImm(dst, t, m)` -> `ShrAndU8`
        if let Instruction::ShiftRightImm {
            dst: t_op,
            lhs: src_op,
            rhs: shift,
        } = *instr
            && i + 1 < backedge_idx
            && let Instruction::BitAndImm {
                dst: dst_op,
                lhs: and_lhs,
                rhs: mask,
            } = decoded[i + 1].1
            && u32::from(t_op) == u32::from(and_lhs)
            && (0..=255).contains(&mask)
            && (u32::from(t_op) == u32::from(dst_op)
                || is_vm_reg_dead_from(decoded, u32::from(t_op), i + 2))
        {
            let dst = alloc_scalar(&mut scalar_regs, u32::from(dst_op))?;
            let src = alloc_scalar(&mut scalar_regs, u32::from(src_op))?;
            ops.push(NumericOp::ShrAndU8 {
                dst,
                src,
                shift,
                mask: mask as u8,
            });
            orig_pcs.push(pc);
            i += 2;
            continue;
        }

        // Peephole: `AddImm(t, idx, off)` + `SetPropertyByValue(val, t, obj, obj)` -> `StoreTa`
        if let Instruction::AddImm {
            dst: t_op,
            lhs: idx_op,
            rhs: off,
        } = *instr
            && let Ok(off_i8) = i8::try_from(off)
            && i + 1 < backedge_idx
            && let Instruction::SetPropertyByValue {
                value: val_op,
                key: key_op,
                receiver: recv_op,
                object: obj_op,
            } = decoded[i + 1].1
            && u32::from(recv_op) == u32::from(obj_op)
            && u32::from(t_op) == u32::from(key_op)
            && u32::from(t_op) != u32::from(idx_op)
            && u32::from(t_op) != u32::from(val_op)
            && u32::from(t_op) != u32::from(obj_op)
            && is_vm_reg_dead_from(decoded, u32::from(t_op), i + 2)
        {
            let val = alloc_scalar(&mut scalar_regs, u32::from(val_op))?;
            let idx = alloc_scalar(&mut scalar_regs, u32::from(idx_op))?;
            let ta = alloc_ta(&mut ta_regs, u32::from(obj_op))?;
            ta_written_mask |= 1u8 << ta;
            ops.push(NumericOp::StoreTa {
                val,
                ta,
                idx,
                offset: off_i8,
            });
            orig_pcs.push(pc);
            i += 2;
            continue;
        }

        let op = match *instr {
            Instruction::StoreZero { dst } => NumericOp::ConstI16 {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                val: 0,
            },
            Instruction::StoreOne { dst } => NumericOp::ConstI16 {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                val: 1,
            },
            Instruction::StoreInt8 { value, dst } => NumericOp::ConstI16 {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                val: i16::from(value),
            },
            Instruction::StoreInt16 { value, dst } => NumericOp::ConstI16 {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                val: value,
            },
            Instruction::StoreInt32 { value, dst } => {
                let dst = alloc_scalar(&mut scalar_regs, u32::from(dst))?;
                if let Ok(v16) = i16::try_from(value) {
                    NumericOp::ConstI16 { dst, val: v16 }
                } else {
                    NumericOp::ConstPool {
                        dst,
                        idx: add_const(&mut const_pool, f64::from(value))?,
                    }
                }
            }
            Instruction::StoreFloat { value, dst } => NumericOp::ConstPool {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                idx: add_const(&mut const_pool, f64::from(value))?,
            },
            Instruction::StoreDouble { value, dst } => NumericOp::ConstPool {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                idx: add_const(&mut const_pool, value)?,
            },
            Instruction::Move { dst, src } => NumericOp::Move {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                src: alloc_scalar(&mut scalar_regs, u32::from(src))?,
            },
            Instruction::MoveTake { dst, src } => NumericOp::MoveTake {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                src: alloc_scalar(&mut scalar_regs, u32::from(src))?,
            },
            Instruction::Add { dst, lhs, rhs } => NumericOp::Add {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::Sub { dst, lhs, rhs } => NumericOp::Sub {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::Mul { dst, lhs, rhs } => NumericOp::Mul {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::Div { dst, lhs, rhs } => NumericOp::Div {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::AddMul { dst, acc, a, b } => NumericOp::AddMul {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                acc: alloc_scalar(&mut scalar_regs, u32::from(acc))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(a))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(b))?,
            },
            Instruction::MulAdd { dst, a, b, c } => NumericOp::AddMul {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                acc: alloc_scalar(&mut scalar_regs, u32::from(c))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(a))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(b))?,
            },
            Instruction::SubMul { dst, acc, a, b } => NumericOp::SubMul {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                acc: alloc_scalar(&mut scalar_regs, u32::from(acc))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(a))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(b))?,
            },
            Instruction::AddImm { dst, lhs, rhs } => {
                let dst = alloc_scalar(&mut scalar_regs, u32::from(dst))?;
                let src = alloc_scalar(&mut scalar_regs, u32::from(lhs))?;
                if let Ok(imm) = i16::try_from(rhs) {
                    NumericOp::AddI16 { dst, src, imm }
                } else {
                    NumericOp::AddPool {
                        dst,
                        src,
                        idx: add_const(&mut const_pool, f64::from(rhs))?,
                    }
                }
            }
            Instruction::Inc { dst, src } => NumericOp::AddI16 {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                src: alloc_scalar(&mut scalar_regs, u32::from(src))?,
                imm: 1,
            },
            Instruction::Dec { dst, src } => NumericOp::AddI16 {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                src: alloc_scalar(&mut scalar_regs, u32::from(src))?,
                imm: -1,
            },
            Instruction::Neg { value } => NumericOp::Neg {
                reg: alloc_scalar(&mut scalar_regs, u32::from(value))?,
            },
            Instruction::ToInt32 { dst, src } => NumericOp::ToInt32 {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                src: alloc_scalar(&mut scalar_regs, u32::from(src))?,
            },
            Instruction::BitNot { value } => NumericOp::BitNot {
                reg: alloc_scalar(&mut scalar_regs, u32::from(value))?,
            },
            Instruction::BitAnd { dst, lhs, rhs } => NumericOp::BitAnd {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::BitOr { dst, lhs, rhs } => NumericOp::BitOr {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::BitXor { dst, lhs, rhs } => NumericOp::BitXor {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::BitAndImm { dst, lhs, rhs } => {
                let dst = alloc_scalar(&mut scalar_regs, u32::from(dst))?;
                let src = alloc_scalar(&mut scalar_regs, u32::from(lhs))?;
                if let Ok(imm) = i16::try_from(rhs) {
                    NumericOp::BitAndI16 { dst, src, imm }
                } else {
                    NumericOp::BitAndPool {
                        dst,
                        src,
                        idx: add_i32(&mut i32_pool, rhs)?,
                    }
                }
            }
            Instruction::ShiftLeft { dst, lhs, rhs } => NumericOp::Shl {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::ShiftRight { dst, lhs, rhs } => NumericOp::Shr {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::UnsignedShiftRight { dst, lhs, rhs } => NumericOp::UShr {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                a: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                b: alloc_scalar(&mut scalar_regs, u32::from(rhs))?,
            },
            Instruction::ShiftLeftImm { dst, lhs, rhs } => NumericOp::ShlImm {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                src: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                shift: rhs,
            },
            Instruction::ShiftRightImm { dst, lhs, rhs } => NumericOp::ShrImm {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                src: alloc_scalar(&mut scalar_regs, u32::from(lhs))?,
                shift: rhs,
            },
            Instruction::GetPropertyByValue {
                dst,
                key,
                receiver,
                object,
            } => {
                if u32::from(receiver) != u32::from(object) {
                    return None;
                }
                NumericOp::LoadTa {
                    dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                    ta: alloc_ta(&mut ta_regs, u32::from(object))?,
                    idx: alloc_scalar(&mut scalar_regs, u32::from(key))?,
                    offset: 0,
                }
            }
            Instruction::GetByValImm {
                dst,
                key,
                object,
                offset,
                is_sub,
            } => {
                let signed = if is_sub != 0 {
                    offset.checked_neg()?
                } else {
                    offset
                };
                let off_i8 = i8::try_from(signed).ok()?;
                NumericOp::LoadTa {
                    dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                    ta: alloc_ta(&mut ta_regs, u32::from(object))?,
                    idx: alloc_scalar(&mut scalar_regs, u32::from(key))?,
                    offset: off_i8,
                }
            }
            Instruction::IncGetByVal { dst, key, object } => NumericOp::IncLoadTa {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                ta: alloc_ta(&mut ta_regs, u32::from(object))?,
                idx: alloc_scalar(&mut scalar_regs, u32::from(key))?,
            },
            Instruction::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
            } => {
                if u32::from(receiver) != u32::from(object) {
                    return None;
                }
                let ta = alloc_ta(&mut ta_regs, u32::from(object))?;
                ta_written_mask |= 1u8 << ta;
                NumericOp::StoreTa {
                    val: alloc_scalar(&mut scalar_regs, u32::from(value))?,
                    ta,
                    idx: alloc_scalar(&mut scalar_regs, u32::from(key))?,
                    offset: 0,
                }
            }
            _ => return None,
        };
        ops.push(op);
        orig_pcs.push(pc);
        i += 1;
    }

    if ops.is_empty() {
        return None;
    }

    // TypedArray registers and scalar registers must be completely disjoint.
    for &ta_r in &ta_regs {
        if scalar_regs.contains(&ta_r) {
            return None;
        }
    }

    // General basic-block peephole fusions (`Dot4`, `UnpackBytes4`, `AddShlImm`,
    // `AccAddShlImm`, `StoreTa4`, `MoveRun`, `ConstI16+Sub -> AddI16`).
    let mut move_pool: Vec<(u8, u8)> = Vec::new();
    let mut dot4_pool: Vec<[u8; 8]> = Vec::new();
    let mut u8x4_pool: Vec<[u8; 4]> = Vec::new();
    let (ops, orig_pcs) = peephole_optimize(
        ops,
        orig_pcs,
        &scalar_regs,
        decoded,
        backedge_idx,
        &mut move_pool,
        &mut dot4_pool,
        &mut u8x4_pool,
    );

    // Compute exact live-in (`input_mask`), `written_mask`, and `taken_at_end`.
    let mut defined_mask: u64 = 0;
    let mut input_mask: u64 = (1u64 << counter_slot) | (1u64 << limit_slot);
    let mut written_mask: u64 = 1u64 << counter_slot;
    let mut taken_mask: u64 = 0;

    for &op in &ops {
        let mut bad_read = false;
        if let NumericOp::MoveRun { start, len } = op {
            for &(dst, src_enc) in &move_pool[start as usize..start as usize + len as usize] {
                let src = src_enc & !MOVE_TAKE_BIT;
                if (taken_mask >> src) & 1 != 0 {
                    bad_read = true;
                    break;
                }
                if (defined_mask >> src) & 1 == 0 {
                    input_mask |= 1u64 << src;
                }
                defined_mask |= 1u64 << dst;
                written_mask |= 1u64 << dst;
                taken_mask &= !(1u64 << dst);
                if (src_enc & MOVE_TAKE_BIT) != 0 {
                    taken_mask |= 1u64 << src;
                }
            }
            if bad_read {
                return None;
            }
            continue;
        }
        for_each_op_read(op, &move_pool, &dot4_pool, &u8x4_pool, |r| {
            if (taken_mask >> r) & 1 != 0 {
                bad_read = true;
            }
            if (defined_mask >> r) & 1 == 0 {
                input_mask |= 1u64 << r;
            }
        });
        if bad_read {
            return None;
        }
        apply_op_writes(
            op,
            &move_pool,
            &u8x4_pool,
            &mut defined_mask,
            &mut written_mask,
            &mut taken_mask,
        );
    }

    if (taken_mask & input_mask) != 0 {
        return None;
    }

    Some(NumericLoop {
        body_start,
        backedge_pc,
        exit_pc,
        cond,
        counter_slot,
        limit_slot,
        ta_written_mask,
        input_mask,
        written_mask,
        taken_at_end: taken_mask,
        scalar_vm_regs: scalar_regs.into_boxed_slice(),
        ta_vm_regs: ta_regs.into_boxed_slice(),
        ops: ops.into_boxed_slice(),
        orig_pcs: orig_pcs.into_boxed_slice(),
        const_pool: const_pool.into_boxed_slice(),
        i32_pool: i32_pool.into_boxed_slice(),
        move_pool: move_pool.into_boxed_slice(),
        dot4_pool: dot4_pool.into_boxed_slice(),
        u8x4_pool: u8x4_pool.into_boxed_slice(),
    })
}

fn for_each_op_read(
    op: NumericOp,
    move_pool: &[(u8, u8)],
    dot4_pool: &[[u8; 8]],
    u8x4_pool: &[[u8; 4]],
    mut f: impl FnMut(u8),
) {
    match op {
        NumericOp::ConstI16 { .. } | NumericOp::ConstPool { .. } => {}
        NumericOp::Move { src, .. }
        | NumericOp::MoveTake { src, .. }
        | NumericOp::AddI16 { src, .. }
        | NumericOp::AddPool { src, .. }
        | NumericOp::ToInt32 { src, .. }
        | NumericOp::BitAndI16 { src, .. }
        | NumericOp::BitAndPool { src, .. }
        | NumericOp::ShlImm { src, .. }
        | NumericOp::ShrImm { src, .. }
        | NumericOp::ShrAndU8 { src, .. }
        | NumericOp::UnpackBytes4 { src, .. }
        | NumericOp::LoadTa { idx: src, .. }
        | NumericOp::IncLoadTa { idx: src, .. } => f(src),
        NumericOp::MoveRun { start, len } => {
            for &(_, src_enc) in &move_pool[start as usize..start as usize + len as usize] {
                f(src_enc & !MOVE_TAKE_BIT);
            }
        }
        NumericOp::Neg { reg } | NumericOp::BitNot { reg } => f(reg),
        NumericOp::Add { a, b, .. }
        | NumericOp::Sub { a, b, .. }
        | NumericOp::Mul { a, b, .. }
        | NumericOp::Div { a, b, .. }
        | NumericOp::BitAnd { a, b, .. }
        | NumericOp::BitOr { a, b, .. }
        | NumericOp::BitXor { a, b, .. }
        | NumericOp::Shl { a, b, .. }
        | NumericOp::Shr { a, b, .. }
        | NumericOp::UShr { a, b, .. }
        | NumericOp::AddShlImm { a, b, .. }
        | NumericOp::StoreTa { val: a, idx: b, .. } => {
            f(a);
            f(b);
        }
        NumericOp::AddMul { acc, a, b, .. } | NumericOp::SubMul { acc, a, b, .. } => {
            f(acc);
            f(a);
            f(b);
        }
        NumericOp::Dot4 { idx, .. } => {
            for r in dot4_pool[idx as usize] {
                f(r);
            }
        }
        NumericOp::AccAddShlImm { idx, .. } => {
            let [acc, a, b, _] = u8x4_pool[idx as usize];
            f(acc);
            f(a);
            f(b);
        }
        NumericOp::StoreTa4 { idx, pool_idx, .. } => {
            f(idx);
            for v in u8x4_pool[pool_idx as usize] {
                f(v);
            }
        }
    }
}

fn apply_op_writes(
    op: NumericOp,
    move_pool: &[(u8, u8)],
    u8x4_pool: &[[u8; 4]],
    defined_mask: &mut u64,
    written_mask: &mut u64,
    taken_mask: &mut u64,
) {
    let mut mark_write = |d: u8| {
        *defined_mask |= 1u64 << d;
        *written_mask |= 1u64 << d;
        *taken_mask &= !(1u64 << d);
    };
    match op {
        NumericOp::ConstI16 { dst, .. }
        | NumericOp::ConstPool { dst, .. }
        | NumericOp::Move { dst, .. }
        | NumericOp::Add { dst, .. }
        | NumericOp::Sub { dst, .. }
        | NumericOp::Mul { dst, .. }
        | NumericOp::Div { dst, .. }
        | NumericOp::AddMul { dst, .. }
        | NumericOp::SubMul { dst, .. }
        | NumericOp::Dot4 { dst, .. }
        | NumericOp::AddI16 { dst, .. }
        | NumericOp::AddPool { dst, .. }
        | NumericOp::ToInt32 { dst, .. }
        | NumericOp::BitAnd { dst, .. }
        | NumericOp::BitOr { dst, .. }
        | NumericOp::BitXor { dst, .. }
        | NumericOp::BitAndI16 { dst, .. }
        | NumericOp::BitAndPool { dst, .. }
        | NumericOp::Shl { dst, .. }
        | NumericOp::Shr { dst, .. }
        | NumericOp::UShr { dst, .. }
        | NumericOp::ShlImm { dst, .. }
        | NumericOp::ShrImm { dst, .. }
        | NumericOp::ShrAndU8 { dst, .. }
        | NumericOp::AddShlImm { dst, .. }
        | NumericOp::AccAddShlImm { dst, .. }
        | NumericOp::LoadTa { dst, .. } => mark_write(dst),
        NumericOp::Neg { reg } | NumericOp::BitNot { reg } => mark_write(reg),
        NumericOp::MoveTake { dst, src } => {
            mark_write(dst);
            *taken_mask |= 1u64 << src;
        }
        NumericOp::MoveRun { start, len } => {
            for &(dst, src_enc) in &move_pool[start as usize..start as usize + len as usize] {
                *defined_mask |= 1u64 << dst;
                *written_mask |= 1u64 << dst;
                *taken_mask &= !(1u64 << dst);
                if (src_enc & MOVE_TAKE_BIT) != 0 {
                    *taken_mask |= 1u64 << (src_enc & !MOVE_TAKE_BIT);
                }
            }
        }
        NumericOp::UnpackBytes4 { idx, .. } => {
            for d in u8x4_pool[idx as usize] {
                mark_write(d);
            }
        }
        NumericOp::IncLoadTa { dst, idx, .. } => {
            mark_write(dst);
            mark_write(idx);
        }
        NumericOp::StoreTa { .. } | NumericOp::StoreTa4 { .. } => {}
    }
}

/// Fast exact ECMAScript `ToInt32` for `f64`.
///
/// For any finite `f` in `[-2^53, 2^53]`, `(f as i64) as i32` wraps modulo `2^32`
/// identically to `ToInt32` (including `Uint32Array` values `>= 2^31` that would
/// saturate under `f as i32`).
#[inline(always)]
#[allow(clippy::inline_always)]
fn f64_to_i32_fast(f: f64) -> i32 {
    if (-9_007_199_254_740_992.0..=9_007_199_254_740_992.0).contains(&f) {
        (f as i64) as i32
    } else {
        f64_to_int32(f)
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn f64_to_js_value(v: f64) -> JsValue {
    let i = v as i32;
    if f64::from(i) == v && v.to_bits() != (-0.0_f64).to_bits() {
        JsValue::new(i)
    } else {
        JsValue::new(v)
    }
}

#[derive(Clone, Copy)]
struct TaView {
    ptr: *mut u8,
    len: u64,
    kind: TypedArrayKind,
}

impl TaView {
    const EMPTY: Self = Self {
        ptr: std::ptr::null_mut(),
        len: 0,
        kind: TypedArrayKind::Uint8,
    };

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn load(&self, index: usize) -> f64 {
        let base = self.ptr;
        match self.kind {
            TypedArrayKind::Float32 => {
                f64::from(unsafe { base.cast::<f32>().add(index).read_unaligned() })
            }
            TypedArrayKind::Float64 => unsafe { base.cast::<f64>().add(index).read_unaligned() },
            TypedArrayKind::Uint32 => {
                f64::from(unsafe { base.cast::<u32>().add(index).read_unaligned() })
            }
            TypedArrayKind::Int32 => {
                f64::from(unsafe { base.cast::<i32>().add(index).read_unaligned() })
            }
            TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
                f64::from(unsafe { *base.add(index) })
            }
            TypedArrayKind::Int8 => f64::from(unsafe { *base.cast::<i8>().add(index) }),
            TypedArrayKind::Uint16 => {
                f64::from(unsafe { base.cast::<u16>().add(index).read_unaligned() })
            }
            TypedArrayKind::Int16 => {
                f64::from(unsafe { base.cast::<i16>().add(index).read_unaligned() })
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn store(&self, index: usize, val: f64) {
        let base = self.ptr;
        match self.kind {
            TypedArrayKind::Float32 => unsafe {
                base.cast::<f32>().add(index).write_unaligned(val as f32);
            },
            TypedArrayKind::Float64 => unsafe {
                base.cast::<f64>().add(index).write_unaligned(val);
            },
            TypedArrayKind::Uint32 => {
                let n = f64_to_i32_fast(val) as u32;
                unsafe { base.cast::<u32>().add(index).write_unaligned(n) };
            }
            TypedArrayKind::Int32 => {
                let n = f64_to_i32_fast(val);
                unsafe { base.cast::<i32>().add(index).write_unaligned(n) };
            }
            TypedArrayKind::Uint8 => {
                let n = f64_to_i32_fast(val) as u8;
                unsafe { *base.add(index) = n };
            }
            TypedArrayKind::Int8 => {
                let n = (f64_to_i32_fast(val) as i8) as u8;
                unsafe { *base.add(index) = n };
            }
            TypedArrayKind::Uint8Clamped => {
                let clamped = if val.is_nan() || val <= 0.0 {
                    0
                } else if val >= 255.0 {
                    255
                } else {
                    val.round_ties_even() as u8
                };
                unsafe { *base.add(index) = clamped };
            }
            TypedArrayKind::Uint16 => {
                let n = f64_to_i32_fast(val) as u16;
                unsafe { base.cast::<u16>().add(index).write_unaligned(n) };
            }
            TypedArrayKind::Int16 => {
                let n = f64_to_i32_fast(val) as i16;
                unsafe { base.cast::<i16>().add(index).write_unaligned(n) };
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn store4(&self, index: usize, v0: f64, v1: f64, v2: f64, v3: f64) {
        let base = self.ptr;
        match self.kind {
            TypedArrayKind::Float32 => unsafe {
                let p = base.cast::<f32>().add(index);
                p.write_unaligned(v0 as f32);
                p.add(1).write_unaligned(v1 as f32);
                p.add(2).write_unaligned(v2 as f32);
                p.add(3).write_unaligned(v3 as f32);
            },
            TypedArrayKind::Float64 => unsafe {
                let p = base.cast::<f64>().add(index);
                p.write_unaligned(v0);
                p.add(1).write_unaligned(v1);
                p.add(2).write_unaligned(v2);
                p.add(3).write_unaligned(v3);
            },
            TypedArrayKind::Uint32 => unsafe {
                let p = base.cast::<u32>().add(index);
                p.write_unaligned(f64_to_i32_fast(v0) as u32);
                p.add(1).write_unaligned(f64_to_i32_fast(v1) as u32);
                p.add(2).write_unaligned(f64_to_i32_fast(v2) as u32);
                p.add(3).write_unaligned(f64_to_i32_fast(v3) as u32);
            },
            _ => unsafe {
                self.store(index, v0);
                self.store(index + 1, v1);
                self.store(index + 2, v2);
                self.store(index + 3, v3);
            },
        }
    }
}

#[cold]
#[inline(never)]
fn flush_registers(
    plan: &NumericLoop,
    regs: &[f64; MAX_SCALARS],
    stack: &mut [JsValue],
    rp: usize,
    written_mask: u64,
    taken_mask: u64,
) {
    let mut mask = written_mask | taken_mask;
    while mask != 0 {
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let vm_reg = plan.scalar_vm_regs[slot] as usize;
        let val = if (taken_mask >> slot) & 1 != 0 {
            JsValue::undefined()
        } else {
            f64_to_js_value(regs[slot])
        };
        unsafe {
            *stack.get_unchecked_mut(rp + vm_reg) = val;
        }
    }
}

#[cold]
#[inline(never)]
fn flush_on_bail(
    plan: &NumericLoop,
    regs: &[f64; MAX_SCALARS],
    stack: &mut [JsValue],
    rp: usize,
    iters_completed: usize,
    bail_op_idx: usize,
) {
    let mut defined = 0u64;
    let mut written = if iters_completed > 0 {
        plan.written_mask
    } else {
        0u64
    };
    let mut taken = if iters_completed > 0 {
        plan.taken_at_end
    } else {
        0u64
    };
    for &op in &plan.ops[..bail_op_idx] {
        apply_op_writes(
            op,
            &plan.move_pool,
            &plan.u8x4_pool,
            &mut defined,
            &mut written,
            &mut taken,
        );
    }
    flush_registers(plan, regs, stack, rp, written, taken);
}

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn rget(regs: *mut f64, slot: u8) -> f64 {
    // SAFETY: `compile_single_loop` statically guarantees every slot < MAX_SCALARS.
    unsafe { *regs.add(slot as usize) }
}

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn rset(regs: *mut f64, slot: u8, val: f64) {
    // SAFETY: `compile_single_loop` statically guarantees every slot < MAX_SCALARS.
    unsafe { *regs.add(slot as usize) = val };
}

/// Attempts to execute a precompiled [`NumericLoop`] at `backedge_pc`.
///
/// Returns `Some(next_pc)` if the loop ran (either completed to `exit_pc` or
/// bailed/paused cleanly to an exact interpreter PC with registers flushed), or
/// `None` if no plan matched or the entry guard failed before mutating state.
#[inline(never)]
pub(crate) fn try_exec_numeric_loop(
    loops: &[NumericLoop],
    backedge_pc: u32,
    stack: &mut [JsValue],
    rp: usize,
    loop_iter: &mut u64,
    max_loop_iter: u64,
    has_interrupt_hook: bool,
) -> Option<usize> {
    let plan = loops.iter().find(|l| l.backedge_pc == backedge_pc)?;

    // 1. Validate all TypedArray registers and extract raw buffer pointers,
    //    deduplicating shared ArrayBuffers so each buffer is borrowed at most once.
    let num_tas = plan.ta_vm_regs.len();
    let mut ta_views = [TaView::EMPTY; MAX_TAS];
    if num_tas > 0 {
        #[derive(Clone, Copy)]
        struct PendingTa {
            buf_id: usize,
            kind: TypedArrayKind,
            byte_offset: u64,
            array_length: Option<u64>,
        }
        #[derive(Clone, Copy)]
        struct UniqueBuf {
            buf_obj: *const JsObject<ArrayBuffer>,
            buf_id: usize,
            needs_mut: bool,
            base_ptr: *mut u8,
            buf_len: u64,
        }

        let mut pending: [Option<PendingTa>; MAX_TAS] = [None; MAX_TAS];
        let mut unique_bufs: [Option<UniqueBuf>; MAX_TAS] = [None; MAX_TAS];
        let mut unique_count = 0usize;

        for (slot, &vm_reg) in plan.ta_vm_regs.iter().enumerate() {
            let val = unsafe { stack.get_unchecked(rp + vm_reg as usize) };
            let obj = val.as_object_borrowed()?;
            if !obj.is_typed_array() {
                return None;
            }
            // SAFETY: `is_typed_array()` verified exact dynamic type, and no mutable borrow is live.
            // Both the `TypedArray` and its `viewed_array_buffer` are rooted via `stack[rp + vm_reg]`
            // and cannot move or be collected while this pure-numeric loop runs.
            let ta = unsafe { obj.downcast_ref_fast::<TypedArray>().data() };
            let (buf_obj, kind, byte_offset, array_length) = ta.fast_numeric_buffer_parts()?;
            let buf_obj_ptr = std::ptr::from_ref(buf_obj);
            let buf_id = std::ptr::from_ref(unsafe { buf_obj.as_ref_fast() }) as usize;
            let needs_mut = (plan.ta_written_mask >> slot) & 1 != 0;

            if let Some(existing) = unique_bufs[..unique_count]
                .iter_mut()
                .flatten()
                .find(|b| b.buf_id == buf_id)
            {
                existing.needs_mut |= needs_mut;
            } else {
                unique_bufs[unique_count] = Some(UniqueBuf {
                    buf_obj: buf_obj_ptr,
                    buf_id,
                    needs_mut,
                    base_ptr: std::ptr::null_mut(),
                    buf_len: 0,
                });
                unique_count += 1;
            }
            pending[slot] = Some(PendingTa {
                buf_id,
                kind,
                byte_offset,
                array_length,
            });
        }

        // Borrow each unique ArrayBuffer once to obtain a single provenance pointer.
        for ub in unique_bufs[..unique_count].iter_mut().flatten() {
            let buf_obj = unsafe { &*ub.buf_obj };
            if ub.needs_mut {
                // SAFETY: each `ub` is a distinct `ArrayBuffer` and no JS executes during the loop.
                let buf = unsafe { buf_obj.as_mut_fast().data_mut() };
                if buf.is_immutable() {
                    return None;
                }
                let slice = buf.bytes_mut()?;
                ub.base_ptr = slice.as_mut_ptr();
                ub.buf_len = slice.len() as u64;
            } else {
                let buf = unsafe { buf_obj.as_ref_fast().data() };
                let slice = buf.bytes()?;
                ub.base_ptr = slice.as_ptr().cast_mut();
                ub.buf_len = slice.len() as u64;
            }
        }

        for slot in 0..num_tas {
            let p = pending[slot].unwrap();
            let ub = unique_bufs[..unique_count]
                .iter()
                .flatten()
                .find(|b| b.buf_id == p.buf_id)
                .unwrap();
            let elem_size = p.kind.element_size();
            let len = if let Some(arr_len) = p.array_length {
                let byte_end = p.byte_offset.checked_add(arr_len.checked_mul(elem_size)?)?;
                if p.byte_offset > ub.buf_len || byte_end > ub.buf_len {
                    return None;
                }
                arr_len
            } else {
                if p.byte_offset > ub.buf_len {
                    return None;
                }
                (ub.buf_len - p.byte_offset) / elem_size
            };
            ta_views[slot] = TaView {
                ptr: unsafe { ub.base_ptr.add(p.byte_offset as usize) },
                len,
                kind: p.kind,
            };
        }
    }

    // 2. Validate & unbox all live-in scalar registers.
    let mut regs = [0.0_f64; MAX_SCALARS];
    let mut in_mask = plan.input_mask;
    while in_mask != 0 {
        let slot = in_mask.trailing_zeros() as usize;
        in_mask &= in_mask - 1;
        let vm_reg = plan.scalar_vm_regs[slot] as usize;
        let val = unsafe { stack.get_unchecked(rp + vm_reg) };
        let num = val.as_number_cheap()?;
        unsafe { *regs.get_unchecked_mut(slot) = num };
    }

    // 3. Execute the unboxed loop with zero register bounds checks.
    let ops = &*plan.ops;
    let consts = &*plan.const_pool;
    let i32s = &*plan.i32_pool;
    let move_pool = &*plan.move_pool;
    let dot4_pool = &*plan.dot4_pool;
    let u8x4_pool = &*plan.u8x4_pool;
    let c_slot = plan.counter_slot;
    let l_slot = plan.limit_slot;
    let cond = plan.cond;
    let chunk_limit = if has_interrupt_hook {
        INTERRUPT_CHUNK_ITERS
    } else {
        usize::MAX
    };
    let mut iters_completed: usize = 0;
    let rp_f64 = regs.as_mut_ptr();

    loop {
        for (op_idx, &op) in ops.iter().enumerate() {
            unsafe {
                match op {
                    NumericOp::ConstI16 { dst, val } => rset(rp_f64, dst, f64::from(val)),
                    NumericOp::ConstPool { dst, idx } => {
                        rset(rp_f64, dst, *consts.get_unchecked(idx as usize));
                    }
                    NumericOp::Move { dst, src } | NumericOp::MoveTake { dst, src } => {
                        rset(rp_f64, dst, rget(rp_f64, src));
                    }
                    NumericOp::MoveRun { start, len } => {
                        let s = start as usize;
                        let e = s + len as usize;
                        for &(dst, src_enc) in move_pool.get_unchecked(s..e) {
                            rset(rp_f64, dst, rget(rp_f64, src_enc & !MOVE_TAKE_BIT));
                        }
                    }
                    NumericOp::Add { dst, a, b } => {
                        rset(rp_f64, dst, rget(rp_f64, a) + rget(rp_f64, b));
                    }
                    NumericOp::Sub { dst, a, b } => {
                        rset(rp_f64, dst, rget(rp_f64, a) - rget(rp_f64, b));
                    }
                    NumericOp::Mul { dst, a, b } => {
                        rset(rp_f64, dst, rget(rp_f64, a) * rget(rp_f64, b));
                    }
                    NumericOp::Div { dst, a, b } => {
                        rset(rp_f64, dst, rget(rp_f64, a) / rget(rp_f64, b));
                    }
                    NumericOp::AddMul { dst, acc, a, b } => {
                        rset(
                            rp_f64,
                            dst,
                            (rget(rp_f64, a) * rget(rp_f64, b)) + rget(rp_f64, acc),
                        );
                    }
                    NumericOp::SubMul { dst, acc, a, b } => {
                        rset(
                            rp_f64,
                            dst,
                            rget(rp_f64, acc) - (rget(rp_f64, a) * rget(rp_f64, b)),
                        );
                    }
                    NumericOp::Dot4 { dst, idx } => {
                        let [a0, b0, a1, b1, a2, b2, a3, b3] =
                            *dot4_pool.get_unchecked(idx as usize);
                        let s1 = (rget(rp_f64, a0) * rget(rp_f64, b0))
                            + (rget(rp_f64, a1) * rget(rp_f64, b1));
                        let s2 = s1 + (rget(rp_f64, a2) * rget(rp_f64, b2));
                        let s3 = s2 + (rget(rp_f64, a3) * rget(rp_f64, b3));
                        rset(rp_f64, dst, s3);
                    }
                    NumericOp::AddI16 { dst, src, imm } => {
                        rset(rp_f64, dst, rget(rp_f64, src) + f64::from(imm));
                    }
                    NumericOp::AddPool { dst, src, idx } => {
                        let imm = *consts.get_unchecked(idx as usize);
                        rset(rp_f64, dst, rget(rp_f64, src) + imm);
                    }
                    NumericOp::Neg { reg } => rset(rp_f64, reg, -rget(rp_f64, reg)),
                    NumericOp::ToInt32 { dst, src } => {
                        rset(rp_f64, dst, f64::from(f64_to_i32_fast(rget(rp_f64, src))));
                    }
                    NumericOp::BitNot { reg } => {
                        rset(rp_f64, reg, f64::from(!f64_to_i32_fast(rget(rp_f64, reg))));
                    }
                    NumericOp::BitAnd { dst, a, b } => {
                        rset(
                            rp_f64,
                            dst,
                            f64::from(
                                f64_to_i32_fast(rget(rp_f64, a)) & f64_to_i32_fast(rget(rp_f64, b)),
                            ),
                        );
                    }
                    NumericOp::BitOr { dst, a, b } => {
                        rset(
                            rp_f64,
                            dst,
                            f64::from(
                                f64_to_i32_fast(rget(rp_f64, a)) | f64_to_i32_fast(rget(rp_f64, b)),
                            ),
                        );
                    }
                    NumericOp::BitXor { dst, a, b } => {
                        rset(
                            rp_f64,
                            dst,
                            f64::from(
                                f64_to_i32_fast(rget(rp_f64, a)) ^ f64_to_i32_fast(rget(rp_f64, b)),
                            ),
                        );
                    }
                    NumericOp::BitAndI16 { dst, src, imm } => {
                        rset(
                            rp_f64,
                            dst,
                            f64::from(f64_to_i32_fast(rget(rp_f64, src)) & i32::from(imm)),
                        );
                    }
                    NumericOp::BitAndPool { dst, src, idx } => {
                        let mask = *i32s.get_unchecked(idx as usize);
                        rset(
                            rp_f64,
                            dst,
                            f64::from(f64_to_i32_fast(rget(rp_f64, src)) & mask),
                        );
                    }
                    NumericOp::Shl { dst, a, b } => {
                        let x = f64_to_i32_fast(rget(rp_f64, a));
                        let y = f64_to_i32_fast(rget(rp_f64, b)) as u32;
                        rset(rp_f64, dst, f64::from(x.wrapping_shl(y)));
                    }
                    NumericOp::Shr { dst, a, b } => {
                        let x = f64_to_i32_fast(rget(rp_f64, a));
                        let y = f64_to_i32_fast(rget(rp_f64, b)) as u32;
                        rset(rp_f64, dst, f64::from(x.wrapping_shr(y)));
                    }
                    NumericOp::UShr { dst, a, b } => {
                        let x = f64_to_i32_fast(rget(rp_f64, a)) as u32;
                        let y = f64_to_i32_fast(rget(rp_f64, b)) as u32;
                        rset(rp_f64, dst, f64::from(x.wrapping_shr(y)));
                    }
                    NumericOp::ShlImm { dst, src, shift } => {
                        let x = f64_to_i32_fast(rget(rp_f64, src));
                        rset(rp_f64, dst, f64::from(x.wrapping_shl(u32::from(shift))));
                    }
                    NumericOp::ShrImm { dst, src, shift } => {
                        let x = f64_to_i32_fast(rget(rp_f64, src));
                        rset(rp_f64, dst, f64::from(x.wrapping_shr(u32::from(shift))));
                    }
                    NumericOp::ShrAndU8 {
                        dst,
                        src,
                        shift,
                        mask,
                    } => {
                        let x = f64_to_i32_fast(rget(rp_f64, src));
                        rset(
                            rp_f64,
                            dst,
                            f64::from(x.wrapping_shr(u32::from(shift)) & i32::from(mask)),
                        );
                    }
                    NumericOp::UnpackBytes4 { src, idx } => {
                        let [d0, d1, d2, d3] = *u8x4_pool.get_unchecked(idx as usize);
                        let v = f64_to_i32_fast(rget(rp_f64, src));
                        rset(rp_f64, d0, f64::from(v & 0xff));
                        rset(rp_f64, d1, f64::from((v >> 8) & 0xff));
                        rset(rp_f64, d2, f64::from((v >> 16) & 0xff));
                        rset(rp_f64, d3, f64::from((v >> 24) & 0xff));
                    }
                    NumericOp::AddShlImm { dst, a, b, shift } => {
                        let sum = rget(rp_f64, a) + rget(rp_f64, b);
                        let i = f64_to_i32_fast(sum).wrapping_shl(u32::from(shift));
                        rset(rp_f64, dst, f64::from(i));
                    }
                    NumericOp::AccAddShlImm { dst, idx } => {
                        let [acc, a, b, shift] = *u8x4_pool.get_unchecked(idx as usize);
                        let sum = rget(rp_f64, a) + rget(rp_f64, b);
                        let shifted = f64_to_i32_fast(sum).wrapping_shl(u32::from(shift));
                        rset(rp_f64, dst, rget(rp_f64, acc) + f64::from(shifted));
                    }
                    NumericOp::LoadTa {
                        dst,
                        ta,
                        idx,
                        offset,
                    } => {
                        let idx_f = if offset == 0 {
                            rget(rp_f64, idx)
                        } else {
                            rget(rp_f64, idx) + f64::from(offset)
                        };
                        let idx_i = idx_f as i64;
                        let view = ta_views.get_unchecked(ta as usize);
                        if (idx_i as u64) >= view.len || (idx_i as f64) != idx_f {
                            flush_on_bail(plan, &regs, stack, rp, iters_completed, op_idx);
                            return Some(plan.orig_pcs[op_idx] as usize);
                        }
                        rset(rp_f64, dst, view.load(idx_i as usize));
                    }
                    NumericOp::IncLoadTa { dst, ta, idx } => {
                        let next_f = rget(rp_f64, idx) + 1.0;
                        let idx_i = next_f as i64;
                        let view = ta_views.get_unchecked(ta as usize);
                        if (idx_i as u64) >= view.len || (idx_i as f64) != next_f {
                            flush_on_bail(plan, &regs, stack, rp, iters_completed, op_idx);
                            return Some(plan.orig_pcs[op_idx] as usize);
                        }
                        rset(rp_f64, idx, next_f);
                        rset(rp_f64, dst, view.load(idx_i as usize));
                    }
                    NumericOp::StoreTa {
                        val,
                        ta,
                        idx,
                        offset,
                    } => {
                        let idx_f = if offset == 0 {
                            rget(rp_f64, idx)
                        } else {
                            rget(rp_f64, idx) + f64::from(offset)
                        };
                        let idx_i = idx_f as i64;
                        let view = ta_views.get_unchecked(ta as usize);
                        if (idx_i as u64) >= view.len || (idx_i as f64) != idx_f {
                            flush_on_bail(plan, &regs, stack, rp, iters_completed, op_idx);
                            return Some(plan.orig_pcs[op_idx] as usize);
                        }
                        view.store(idx_i as usize, rget(rp_f64, val));
                    }
                    NumericOp::StoreTa4 { ta, idx, pool_idx } => {
                        let idx_f = rget(rp_f64, idx);
                        let idx_i = idx_f as i64;
                        let view = ta_views.get_unchecked(ta as usize);
                        if (idx_i as u64)
                            .checked_add(3)
                            .is_none_or(|end| end >= view.len)
                            || (idx_i as f64) != idx_f
                        {
                            flush_on_bail(plan, &regs, stack, rp, iters_completed, op_idx);
                            return Some(plan.orig_pcs[op_idx] as usize);
                        }
                        let [v0, v1, v2, v3] = *u8x4_pool.get_unchecked(pool_idx as usize);
                        view.store4(
                            idx_i as usize,
                            rget(rp_f64, v0),
                            rget(rp_f64, v1),
                            rget(rp_f64, v2),
                            rget(rp_f64, v3),
                        );
                    }
                }
            }
        }

        // Backedge: enforce runtime loop iteration limit before stepping.
        if *loop_iter > max_loop_iter {
            flush_registers(plan, &regs, stack, rp, plan.written_mask, plan.taken_at_end);
            return Some(plan.backedge_pc as usize);
        }
        *loop_iter = loop_iter.wrapping_add(1);
        iters_completed += 1;

        let keep_going = unsafe {
            match cond {
                LoopCond::IncLt => {
                    let next = rget(rp_f64, c_slot) + 1.0;
                    rset(rp_f64, c_slot, next);
                    next < rget(rp_f64, l_slot)
                }
                LoopCond::IncLe => {
                    let next = rget(rp_f64, c_slot) + 1.0;
                    rset(rp_f64, c_slot, next);
                    next <= rget(rp_f64, l_slot)
                }
                LoopCond::DecGt => {
                    let next = rget(rp_f64, c_slot) - 1.0;
                    rset(rp_f64, c_slot, next);
                    next > rget(rp_f64, l_slot)
                }
                LoopCond::DecGe => {
                    let next = rget(rp_f64, c_slot) - 1.0;
                    rset(rp_f64, c_slot, next);
                    next >= rget(rp_f64, l_slot)
                }
            }
        };

        if !keep_going {
            flush_registers(plan, &regs, stack, rp, plan.written_mask, plan.taken_at_end);
            return Some(plan.exit_pc as usize);
        }

        if iters_completed >= chunk_limit {
            flush_registers(plan, &regs, stack, rp, plan.written_mask, plan.taken_at_end);
            return Some(plan.body_start as usize);
        }
    }
}
