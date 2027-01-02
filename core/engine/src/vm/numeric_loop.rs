//! Compile-time recognition and unboxed execution of numeric, `TypedArray`, and
//! dense `Array` counted inner loops.
//!
//! Counted `for` loops whose body consists of pure numeric, bitwise/shift,
//! local-move, read-only static binding, forward intra-loop branch, `TypedArray`,
//! and dense `Array` (`DenseF64`/`DenseI32`) element-access instructions are
//! compiled into a compact [`NumericLoop`] micro-program attached to [`CodeBlock`].
//! When the VM reaches a qualifying loop backedge, it validates all referenced
//! `TypedArray` views, dense `Array`s, static declarative bindings, and live-in
//! numeric scalars ONCE outside the loop, extracts raw buffer/element pointers
//! (deduplicating aliasing `ArrayBuffer`s and `JsObject`s), and executes the
//! remaining iterations in an unboxed `f64` register file with zero NaN-boxing,
//! zero `GcRefCell` borrow traffic, and exact bailout back to the interpreter on
//! any out-of-bounds access, `DenseI32` promotion, loop-iteration limit, or
//! interrupt safepoint.

use std::collections::HashMap;

use boa_ast::scope::BindingLocatorScope;

use crate::{
    Context, JsValue,
    builtins::{
        array_buffer::ArrayBuffer,
        number::f64_to_int32,
        typed_array::{TypedArray, TypedArrayKind},
    },
    environments::{Environment, EnvironmentStack},
    object::{IndexedProperties, JsObject},
    vm::{
        CodeBlock, Handler,
        opcode::{Bytecode, Instruction, InstructionIterator, Opcode},
    },
};

/// Sentinel for `env_tag` in [`try_exec_numeric_loop`] indicating a materialized `CallFrame`.
pub(crate) const ENV_TAG_SLOW_FRAME: usize = 1;

/// Maximum distinct scalar local registers in a single [`NumericLoop`].
/// Must be <= 64 (bitmask width) and < 128 (bit 7 encodes `MoveTake` in `move_pool`).
const MAX_SCALARS: usize = 64;

/// Maximum distinct `TypedArray` / dense `Array` registers in a single [`NumericLoop`].
const MAX_TAS: usize = 8;

/// Maximum distinct read-only static declarative bindings in a single [`NumericLoop`].
const MAX_BINDINGS: usize = 8;

/// Maximum basic blocks in a single recognized loop body with forward branches.
const MAX_BLOCKS: usize = 32;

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
    /// `ta[idx + offset] = val` (bails to VM if index is non-integer, OOB, or `DenseI32` promotion).
    StoreTa {
        val: u8,
        ta: u8,
        idx: u8,
        offset: i8,
    },
    /// Contiguous 4-element store `ta[idx + 0..=3] = [v0, v1, v2, v3]`.
    StoreTa4 {
        ta: u8,
        idx: u8,
        pool_idx: u16,
    },
    /// `dst = binding_vals[idx]` (read-only static declarative binding unboxed at loop entry).
    LoadBinding {
        dst: u8,
        idx: u8,
    },
    /// Straight-line IEEE-754 clamp: `if reg < lo { reg = lo } else if reg > hi { reg = hi }`.
    Clamp {
        reg: u8,
        lo: u8,
        hi: u8,
    },
    /// Peephole-fused `idx += 1; dst = acc + ta[idx]` (bails before mutating `idx` if OOB).
    IncLoadAdd {
        dst: u8,
        acc: u8,
        ta: u8,
        idx: u8,
    },
    /// Peephole-fused `dst = ((a * b) + acc) * c` via `u8x4_pool[idx] = [acc, a, b, c]`.
    AddMulMul {
        dst: u8,
        idx: u16,
    },
    /// Peephole-fused `ta[idx] = val; dst = val` (`take_val` marks `val` taken on exit).
    StoreMove {
        dst: u8,
        val: u8,
        ta: u8,
        idx: u8,
        take_val: bool,
    },
    /// Peephole-fused `LoadTa(t, ta, idx, offset)` + `UnpackBytes4(t, [d0..d3])`.
    LoadTaUnpackBytes4 {
        ta: u8,
        idx: u8,
        offset: i8,
        pool_idx: u16,
    },
    /// Peephole-fused 4 parallel `Dot4` ops sharing 4 weights (with optional state shift).
    Dot4x4 {
        idx: u16,
    },
    /// Straight-line 4-register copy `[d0, s0, d1, s1, d2, s2, d3, s3]` in `dot4_pool[idx]`.
    Move4 {
        idx: u16,
    },
    /// Peephole-fused 4 contiguous loads + add + shift + integer sum pack into `dst`.
    LoadTa4AddPack {
        dst: u8,
        ta: u8,
        idx: u8,
        pool_idx: u16,
    },
    /// Peephole-fused 4 contiguous loads + add + shift + integer sum pack stored into `ta_dst[idx_dst]`.
    LoadTa4AddPackStore {
        ta_src: u8,
        idx_src: u8,
        ta_dst: u8,
        idx_dst: u8,
        pool_idx: u16,
    },
    /// Peephole-fused dual index update `r0 += imm0; r1 += imm1` (`r0 != r1`).
    Step2 {
        r0: u8,
        imm0: i8,
        r1: u8,
        imm1: i8,
    },
    /// Unconditional forward jump within the loop body.
    Jump {
        target_op: u16,
        target_block: u8,
    },
    /// Forward conditional jump when `!(lhs < rhs)`.
    JumpIfNotLt {
        target_op: u16,
        target_block: u8,
        lhs: u8,
        rhs: u8,
    },
    /// Forward conditional jump when `!(lhs <= rhs)`.
    JumpIfNotLe {
        target_op: u16,
        target_block: u8,
        lhs: u8,
        rhs: u8,
    },
    /// Forward conditional jump when `!(lhs > rhs)`.
    JumpIfNotGt {
        target_op: u16,
        target_block: u8,
        lhs: u8,
        rhs: u8,
    },
    /// Forward conditional jump when `!(lhs >= rhs)`.
    JumpIfNotGe {
        target_op: u16,
        target_block: u8,
        lhs: u8,
        rhs: u8,
    },
}

const _: () = assert!(size_of::<NumericOp>() <= 8);

/// Four parallel 4-term non-FMA dot products sharing 4 weight registers,
/// optionally fused with a trailing 4-lane state-shift (`shift_dst = dst; dst = result`)
/// and a secondary 4-lane state copy (`shift2_dst = shift2_src`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dot4x4Plan {
    pub(crate) dst: [u8; 4],
    pub(crate) w: [u8; 4],
    pub(crate) a0: [u8; 4],
    pub(crate) a1: [u8; 4],
    pub(crate) a2: [u8; 4],
    pub(crate) a3: [u8; 4],
    pub(crate) shift_dst: [u8; 4],
    pub(crate) shift2_dst: [u8; 4],
    pub(crate) shift2_src: [u8; 4],
    pub(crate) has_shift: bool,
    pub(crate) has_shift2: bool,
}

/// Fused 4-element contiguous load + add + shift + integer sum pack.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pack4Plan {
    pub(crate) addend: [u8; 4],
    pub(crate) shift: [u8; 4],
}

/// Loop-invariant per-iteration stride for an affine index register.
#[derive(Clone, Copy, Debug)]
pub(crate) enum IndexStep {
    Const(i16),
    RegPos(u8),
    RegNeg(u8),
}

/// Entry-time range-check descriptor proving an array access stays in bounds
/// and integer-indexed across every iteration of a straight-line counted loop.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundsCheckPlan {
    pub(crate) ta: u8,
    pub(crate) idx_slot: u8,
    pub(crate) step: IndexStep,
    pub(crate) min_off: i8,
    pub(crate) max_off: i8,
    pub(crate) written_before: bool,
}

/// Precompiled numeric / `TypedArray` / dense `Array` inner loop attached to a [`CodeBlock`].
#[derive(Clone, Debug)]
pub(crate) struct NumericLoop {
    pub(crate) body_start: u32,
    pub(crate) backedge_pc: u32,
    pub(crate) exit_pc: u32,
    pub(crate) cond: LoopCond,
    pub(crate) counter_slot: u8,
    pub(crate) limit_slot: u8,
    pub(crate) limit_is_binding: bool,
    pub(crate) has_branches: bool,
    pub(crate) counter_read_in_body: bool,
    pub(crate) ta_written_mask: u8,
    pub(crate) input_mask: u64,
    pub(crate) written_mask: u64,
    pub(crate) exit_written_mask: u64,
    pub(crate) taken_at_end: u64,
    pub(crate) scalar_vm_regs: Box<[u32]>,
    pub(crate) ta_vm_regs: Box<[u32]>,
    pub(crate) binding_indices: Box<[u32]>,
    pub(crate) ops: Box<[NumericOp]>,
    pub(crate) orig_pcs: Box<[u32]>,
    pub(crate) const_pool: Box<[f64]>,
    pub(crate) i32_pool: Box<[i32]>,
    pub(crate) move_pool: Box<[(u8, u8)]>,
    pub(crate) dot4_pool: Box<[[u8; 8]]>,
    pub(crate) u8x4_pool: Box<[[u8; 4]]>,
    pub(crate) dot4x4_pool: Box<[Dot4x4Plan]>,
    pub(crate) pack4_pool: Box<[Pack4Plan]>,
    pub(crate) bounds_checks: Option<Box<[BoundsCheckPlan]>>,
    /// Basic-block boundaries for loops with forward branches (`len == num_blocks + 1`, last == `ops.len()`).
    pub(crate) block_starts: Box<[u16]>,
    pub(crate) block_written: Box<[u64]>,
    pub(crate) block_taken_set: Box<[u64]>,
    pub(crate) block_taken_clear: Box<[u64]>,
}

/// Scans a finalized function's bytecode and compiles any qualifying numeric /
/// `TypedArray` / dense `Array` counted inner loops into [`NumericLoop`] plans.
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

    let mut backedges: Vec<(usize, u32, LoopCond, u32, u32, bool)> = Vec::new();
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
                false,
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
                false,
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
                false,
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
                false,
            )),
            Instruction::LoopIncJumpIfLtBinding {
                address,
                counter,
                limit_binding,
            } => Some((
                address.as_u32(),
                LoopCond::IncLt,
                u32::from(counter),
                u32::from(limit_binding),
                true,
            )),
            Instruction::LoopIncJumpIfLeBinding {
                address,
                counter,
                limit_binding,
            } => Some((
                address.as_u32(),
                LoopCond::IncLe,
                u32::from(counter),
                u32::from(limit_binding),
                true,
            )),
            _ => None,
        };
        if let Some((target, cond, counter, limit, limit_is_binding)) = matched
            && target < pc
        {
            backedges.push((idx, target, cond, counter, limit, limit_is_binding));
        }
    }
    if backedges.is_empty() {
        return None;
    }

    let mut loops = Vec::new();
    for (backedge_idx, body_start, cond, counter_reg, limit_ref, limit_is_binding) in backedges {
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
            limit_ref,
            limit_is_binding,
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
        }
        | Instruction::GetPropertyByValuePush {
            key,
            receiver,
            object,
            ..
        } => {
            u32::from(key) == target || u32::from(receiver) == target || u32::from(object) == target
        }
        Instruction::LoopIncJumpIfLtBinding { counter, .. }
        | Instruction::LoopIncJumpIfLeBinding { counter, .. } => u32::from(counter) == target,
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
        | Instruction::GetPropertyByValuePush { dst, .. }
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
                | Instruction::LoopDecJumpIfGreaterThanOrEqual { address, .. }
                | Instruction::LoopIncJumpIfLtBinding { address, .. }
                | Instruction::LoopIncJumpIfLeBinding { address, .. } => {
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
    dot4x4_pool: &[Dot4x4Plan],
    pack4_pool: &[Pack4Plan],
) -> bool {
    let op_reads = |op: NumericOp| -> bool {
        let mut read = false;
        for_each_op_read(
            op,
            move_pool,
            dot4_pool,
            u8x4_pool,
            dot4x4_pool,
            pack4_pool,
            |r| {
                if r == slot {
                    read = true;
                }
            },
        );
        read
    };
    let op_writes = |op: NumericOp| -> bool {
        let mut def = 0u64;
        let mut wr = 0u64;
        let mut tk = 0u64;
        apply_op_writes(
            op,
            move_pool,
            dot4_pool,
            u8x4_pool,
            dot4x4_pool,
            &mut def,
            &mut wr,
            &mut tk,
        );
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
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn peephole_optimize(
    mut ops: Vec<NumericOp>,
    mut orig_pcs: Vec<u32>,
    scalar_regs: &[u32],
    decoded: &[(u32, Instruction)],
    backedge_idx: usize,
    move_pool: &mut Vec<(u8, u8)>,
    dot4_pool: &mut Vec<[u8; 8]>,
    u8x4_pool: &mut Vec<[u8; 4]>,
    dot4x4_pool: &mut Vec<Dot4x4Plan>,
    pack4_pool: &mut Vec<Pack4Plan>,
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
                    dot4x4_pool,
                    pack4_pool,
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
                    dot4x4_pool,
                    pack4_pool,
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
                    dot4x4_pool,
                    pack4_pool,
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
                    dot4x4_pool,
                    pack4_pool,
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
                        dot4x4_pool,
                        pack4_pool,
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

    // Pass 2: Fuse `IncLoadAdd`, `AddMulMul`, `StoreMove`, `AccAddShlImm`, `StoreTa4`,
    // `LoadTaUnpackBytes4`, `Step2`, and `MoveRun`/`Move4`.
    let mut out_ops2 = Vec::with_capacity(ops.len());
    let mut out_pcs2 = Vec::with_capacity(orig_pcs.len());
    let mut j = 0;
    while j < ops.len() {
        // `LoadTa(t, ta, idx, offset)` + `UnpackBytes4(t, pool_idx)` -> `LoadTaUnpackBytes4`.
        if j + 1 < ops.len()
            && let NumericOp::LoadTa {
                dst: t,
                ta,
                idx,
                offset,
            } = ops[j]
            && let NumericOp::UnpackBytes4 { src, idx: pool_idx } = ops[j + 1]
            && src == t
            && (u8x4_pool[pool_idx as usize].contains(&t)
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
                    dot4x4_pool,
                    pack4_pool,
                ))
        {
            out_ops2.push(NumericOp::LoadTaUnpackBytes4 {
                ta,
                idx,
                offset,
                pool_idx,
            });
            out_pcs2.push(orig_pcs[j]);
            j += 2;
            continue;
        }

        // `IncLoadTa(t, ta, idx)` + `Add(dst, acc, t)` -> `IncLoadAdd`.
        if j + 1 < ops.len()
            && let NumericOp::IncLoadTa { dst: t, ta, idx } = ops[j]
            && t != idx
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
                    dot4x4_pool,
                    pack4_pool,
                ))
        {
            let acc = if add_a == t { add_b } else { add_a };
            out_ops2.push(NumericOp::IncLoadAdd { dst, acc, ta, idx });
            out_pcs2.push(orig_pcs[j]);
            j += 2;
            continue;
        }

        // `AddMul(t, acc, a, b)` + `Mul(dst, t, c)` -> `AddMulMul`.
        if j + 1 < ops.len()
            && let NumericOp::AddMul { dst: t, acc, a, b } = ops[j]
            && let NumericOp::Mul {
                dst,
                a: mul_a,
                b: mul_b,
            } = ops[j + 1]
            && (mul_a == t || mul_b == t)
            && !(mul_a == t && mul_b == t)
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
                    dot4x4_pool,
                    pack4_pool,
                ))
            && let Ok(pool_idx) = u16::try_from(u8x4_pool.len())
        {
            let c = if mul_a == t { mul_b } else { mul_a };
            u8x4_pool.push([acc, a, b, c]);
            out_ops2.push(NumericOp::AddMulMul { dst, idx: pool_idx });
            out_pcs2.push(orig_pcs[j]);
            j += 2;
            continue;
        }

        // `StoreTa(val, ta, idx, 0)` + `Move/MoveTake(dst, val)` -> `StoreMove`.
        if j + 1 < ops.len()
            && let NumericOp::StoreTa {
                val,
                ta,
                idx,
                offset: 0,
            } = ops[j]
            && let Some((dst, take_val)) = match ops[j + 1] {
                NumericOp::Move { dst, src } if src == val => Some((dst, false)),
                NumericOp::MoveTake { dst, src } if src == val => Some((dst, true)),
                _ => None,
            }
        {
            out_ops2.push(NumericOp::StoreMove {
                dst,
                val,
                ta,
                idx,
                take_val,
            });
            out_pcs2.push(orig_pcs[j]);
            j += 2;
            continue;
        }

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
                    dot4x4_pool,
                    pack4_pool,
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

        // Two consecutive independent self-increments `r0 += imm0; r1 += imm1` -> `Step2`.
        if j + 1 < ops.len()
            && let NumericOp::AddI16 {
                dst: r0,
                src: s0,
                imm: imm0,
            } = ops[j]
            && r0 == s0
            && let Ok(imm0_i8) = i8::try_from(imm0)
            && let NumericOp::AddI16 {
                dst: r1,
                src: s1,
                imm: imm1,
            } = ops[j + 1]
            && r1 == s1
            && r0 != r1
            && let Ok(imm1_i8) = i8::try_from(imm1)
        {
            out_ops2.push(NumericOp::Step2 {
                r0,
                imm0: imm0_i8,
                r1,
                imm1: imm1_i8,
            });
            out_pcs2.push(orig_pcs[j]);
            j += 2;
            continue;
        }

        // Run of >= 2 consecutive `Move` / `MoveTake` instructions -> `Move4` / `MoveRun`.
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
            if run_len == 4
                && let [
                    NumericOp::Move { dst: d0, src: s0 },
                    NumericOp::Move { dst: d1, src: s1 },
                    NumericOp::Move { dst: d2, src: s2 },
                    NumericOp::Move { dst: d3, src: s3 },
                ] = ops[j..end]
                && let Ok(pool_idx) = u16::try_from(dot4_pool.len())
            {
                dot4_pool.push([d0, s0, d1, s1, d2, s2, d3, s3]);
                out_ops2.push(NumericOp::Move4 { idx: pool_idx });
                out_pcs2.push(orig_pcs[j]);
                j = end;
                continue;
            }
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

    ops = out_ops2;
    orig_pcs = out_pcs2;

    // Pass 3: Fuse 4 parallel `Dot4`s with shared weights -> `Dot4x4` (and optional trailing
    // 8-move shift from `MoveRun`), and 4 contiguous `LoadTa` + `AddShlImm`/`AccAddShlImm`
    // (+ optional `StoreTa`) -> `LoadTa4AddPack` / `LoadTa4AddPackStore`.
    let mut out_ops3 = Vec::with_capacity(ops.len());
    let mut out_pcs3 = Vec::with_capacity(orig_pcs.len());
    let mut k = 0;
    while k < ops.len() {
        // 4 consecutive `Dot4` ops sharing the same 4 weights -> `Dot4x4`.
        if k + 3 < ops.len()
            && let NumericOp::Dot4 { dst: d0, idx: p0 } = ops[k]
            && let NumericOp::Dot4 { dst: d1, idx: p1 } = ops[k + 1]
            && let NumericOp::Dot4 { dst: d2, idx: p2 } = ops[k + 2]
            && let NumericOp::Dot4 { dst: d3, idx: p3 } = ops[k + 3]
        {
            let dst = [d0, d1, d2, d3];
            let entries = [
                dot4_pool[p0 as usize],
                dot4_pool[p1 as usize],
                dot4_pool[p2 as usize],
                dot4_pool[p3 as usize],
            ];
            let mut w = [0u8; 4];
            let mut a = [[0u8; 4]; 4];
            let mut shared_ok = true;
            for term in 0..4 {
                let x0 = entries[0][term * 2];
                let y0 = entries[0][term * 2 + 1];
                let match_weight = |cand: u8| -> Option<[u8; 4]> {
                    let mut vals = [0u8; 4];
                    for lane in 0..4 {
                        let lx = entries[lane][term * 2];
                        let ly = entries[lane][term * 2 + 1];
                        if ly == cand {
                            vals[lane] = lx;
                        } else if lx == cand {
                            vals[lane] = ly;
                        } else {
                            return None;
                        }
                    }
                    Some(vals)
                };
                if let Some(vals) = match_weight(y0) {
                    w[term] = y0;
                    a[term] = vals;
                } else if let Some(vals) = match_weight(x0) {
                    w[term] = x0;
                    a[term] = vals;
                } else {
                    shared_ok = false;
                    break;
                }
            }
            if shared_ok {
                // Verify no earlier lane's destination is read by any later lane.
                let mut indep_ok = true;
                for lane in 0..3 {
                    let d = dst[lane];
                    if w.contains(&d) {
                        indep_ok = false;
                        break;
                    }
                    for later in (lane + 1)..4 {
                        if a[0][later] == d
                            || a[1][later] == d
                            || a[2][later] == d
                            || a[3][later] == d
                        {
                            indep_ok = false;
                            break;
                        }
                    }
                    if !indep_ok {
                        break;
                    }
                }
                if indep_ok && let Ok(plan_idx) = u16::try_from(dot4x4_pool.len()) {
                    let mut plan = Dot4x4Plan {
                        dst,
                        w,
                        a0: a[0],
                        a1: a[1],
                        a2: a[2],
                        a3: a[3],
                        shift_dst: [0; 4],
                        shift2_dst: [0; 4],
                        shift2_src: [0; 4],
                        has_shift: false,
                        has_shift2: false,
                    };

                    // Check if immediately followed by a `MoveRun` whose first 8 moves
                    // shift `ppo[0..4] = po[0..4]; po[0..4] = dst[0..4]` with `dst[0..4]` dead
                    // (stripping `MOVE_TAKE_BIT` since `po` is overwritten immediately and `dst` is dead).
                    let mut consumed_move_run = false;
                    let mut trailing_op: Option<NumericOp> = None;
                    if k + 4 < ops.len()
                        && let NumericOp::MoveRun { start, len } = ops[k + 4]
                        && len >= 8
                    {
                        let s = start as usize;
                        let l = len as usize;
                        let mv = &move_pool[s..s + l];
                        let ppo = [mv[0].0, mv[1].0, mv[2].0, mv[3].0];
                        let po_src = [
                            mv[0].1 & !MOVE_TAKE_BIT,
                            mv[1].1 & !MOVE_TAKE_BIT,
                            mv[2].1 & !MOVE_TAKE_BIT,
                            mv[3].1 & !MOVE_TAKE_BIT,
                        ];
                        let po_dst = [mv[4].0, mv[5].0, mv[6].0, mv[7].0];
                        let co_src = [
                            mv[4].1 & !MOVE_TAKE_BIT,
                            mv[5].1 & !MOVE_TAKE_BIT,
                            mv[6].1 & !MOVE_TAKE_BIT,
                            mv[7].1 & !MOVE_TAKE_BIT,
                        ];
                        let distinct4 = |v: [u8; 4]| {
                            v[0] != v[1]
                                && v[0] != v[2]
                                && v[0] != v[3]
                                && v[1] != v[2]
                                && v[1] != v[3]
                                && v[2] != v[3]
                        };
                        let tail = &mv[8..];
                        if po_src == po_dst
                            && co_src == dst
                            && distinct4(ppo)
                            && distinct4(po_dst)
                            && distinct4(dst)
                            && !ppo.iter().any(|x| po_dst.contains(x) || dst.contains(x))
                            && !po_dst.iter().any(|x| dst.contains(x))
                            && !tail
                                .iter()
                                .any(|&(_, src)| dst.contains(&(src & !MOVE_TAKE_BIT)))
                            && dst.iter().all(|&d| {
                                tail.iter().any(|&(td, _)| td == d)
                                    || is_slot_dead_after(
                                        &ops,
                                        d,
                                        k + 4,
                                        scalar_regs,
                                        decoded,
                                        backedge_idx,
                                        move_pool,
                                        dot4_pool,
                                        u8x4_pool,
                                        dot4x4_pool,
                                        pack4_pool,
                                    )
                            })
                        {
                            plan.shift_dst = ppo;
                            plan.dst = po_dst;
                            plan.has_shift = true;
                            consumed_move_run = true;
                            let rem = l - 8;
                            // If exactly 4 trailing moves form a clean 4-lane copy `s2d = s2s`
                            // (with any `MoveTake` sources proven dead after `k + 4`), fold them
                            // into `Dot4x4` directly so the entire `MoveRun` disappears.
                            if rem == 4 {
                                let s2d = [tail[0].0, tail[1].0, tail[2].0, tail[3].0];
                                let s2s = [
                                    tail[0].1 & !MOVE_TAKE_BIT,
                                    tail[1].1 & !MOVE_TAKE_BIT,
                                    tail[2].1 & !MOVE_TAKE_BIT,
                                    tail[3].1 & !MOVE_TAKE_BIT,
                                ];
                                let tail_takes_ok = tail.iter().all(|&(_, raw_s)| {
                                    raw_s & MOVE_TAKE_BIT == 0
                                        || is_slot_dead_after(
                                            &ops,
                                            raw_s & !MOVE_TAKE_BIT,
                                            k + 4,
                                            scalar_regs,
                                            decoded,
                                            backedge_idx,
                                            move_pool,
                                            dot4_pool,
                                            u8x4_pool,
                                            dot4x4_pool,
                                            pack4_pool,
                                        )
                                });
                                if distinct4(s2d)
                                    && distinct4(s2s)
                                    && !s2d.iter().any(|x| s2s.contains(x))
                                    && !s2s.iter().any(|x| ppo.contains(x) || po_dst.contains(x))
                                    && tail_takes_ok
                                {
                                    plan.shift2_dst = s2d;
                                    plan.shift2_src = s2s;
                                    plan.has_shift2 = true;
                                } else if tail_takes_ok
                                    && let Ok(m4_idx) = u16::try_from(dot4_pool.len())
                                {
                                    dot4_pool.push([
                                        s2d[0], s2s[0], s2d[1], s2s[1], s2d[2], s2s[2], s2d[3],
                                        s2s[3],
                                    ]);
                                    trailing_op = Some(NumericOp::Move4 { idx: m4_idx });
                                } else {
                                    trailing_op = Some(NumericOp::MoveRun {
                                        start: start + 8,
                                        len: len - 8,
                                    });
                                }
                            } else if rem >= 2 {
                                trailing_op = Some(NumericOp::MoveRun {
                                    start: start + 8,
                                    len: len - 8,
                                });
                            } else if rem == 1 {
                                let (td, ts) = tail[0];
                                trailing_op = Some(if ts & MOVE_TAKE_BIT != 0 {
                                    NumericOp::MoveTake {
                                        dst: td,
                                        src: ts & !MOVE_TAKE_BIT,
                                    }
                                } else {
                                    NumericOp::Move { dst: td, src: ts }
                                });
                            }
                        }
                    }

                    dot4x4_pool.push(plan);
                    out_ops3.push(NumericOp::Dot4x4 { idx: plan_idx });
                    out_pcs3.push(orig_pcs[k]);
                    if consumed_move_run {
                        if let Some(top) = trailing_op {
                            out_ops3.push(top);
                            out_pcs3.push(orig_pcs[k + 4]);
                        }
                        k += 5;
                    } else {
                        k += 4;
                    }
                    continue;
                }
            }
        }

        // 4 contiguous loads + add + shift + integer sum pack -> `LoadTa4AddPack` / `LoadTa4AddPackStore`.
        if k + 7 < ops.len()
            && let NumericOp::LoadTa {
                dst: t0,
                ta,
                idx,
                offset: 0,
            } = ops[k]
            && let NumericOp::AddShlImm {
                dst: s0,
                a: a0,
                b: b0,
                shift: sh0,
            } = ops[k + 1]
            && ((a0 == t0 && b0 != t0) || (b0 == t0 && a0 != t0))
            && let NumericOp::LoadTa {
                dst: t1,
                ta: ta1,
                idx: idx1,
                offset: 1,
            } = ops[k + 2]
            && ta1 == ta
            && idx1 == idx
            && let NumericOp::AccAddShlImm { dst: s1, idx: p1 } = ops[k + 3]
            && let NumericOp::LoadTa {
                dst: t2,
                ta: ta2,
                idx: idx2,
                offset: 2,
            } = ops[k + 4]
            && ta2 == ta
            && idx2 == idx
            && let NumericOp::AccAddShlImm { dst: s2, idx: p2 } = ops[k + 5]
            && let NumericOp::LoadTa {
                dst: t3,
                ta: ta3,
                idx: idx3,
                offset: 3,
            } = ops[k + 6]
            && ta3 == ta
            && idx3 == idx
            && let NumericOp::AccAddShlImm { dst, idx: p3 } = ops[k + 7]
        {
            let add0 = if a0 == t0 { b0 } else { a0 };
            let [acc1, a1, b1, sh1] = u8x4_pool[p1 as usize];
            let [acc2, a2, b2, sh2] = u8x4_pool[p2 as usize];
            let [acc3, a3, b3, sh3] = u8x4_pool[p3 as usize];
            let m1 = acc1 == s0 && ((a1 == t1 && b1 != t1) || (b1 == t1 && a1 != t1));
            let m2 = acc2 == s1 && ((a2 == t2 && b2 != t2) || (b2 == t2 && a2 != t2));
            let m3 = acc3 == s2 && ((a3 == t3 && b3 != t3) || (b3 == t3 && a3 != t3));
            if m1 && m2 && m3 {
                let add1 = if a1 == t1 { b1 } else { a1 };
                let add2 = if a2 == t2 { b2 } else { a2 };
                let add3 = if a3 == t3 { b3 } else { a3 };
                let inputs = [idx, add0, add1, add2, add3];
                let temps = [
                    (t0, k + 1),
                    (s0, k + 3),
                    (t1, k + 3),
                    (s1, k + 5),
                    (t2, k + 5),
                    (s2, k + 7),
                    (t3, k + 7),
                ];
                let mut temps_ok = temps.iter().all(|&(t, _)| !inputs.contains(&t));
                if temps_ok {
                    // Check each temp is overwritten later in the 8 ops or dead after its last use.
                    let written_in_group = [t0, s0, t1, s1, t2, s2, t3, dst];
                    for (pos, &(t, last_use)) in temps.iter().enumerate() {
                        let overwritten_later = written_in_group[(pos + 1)..].contains(&t);
                        if !overwritten_later
                            && !is_slot_dead_after(
                                &ops,
                                t,
                                last_use,
                                scalar_regs,
                                decoded,
                                backedge_idx,
                                move_pool,
                                dot4_pool,
                                u8x4_pool,
                                dot4x4_pool,
                                pack4_pool,
                            )
                        {
                            temps_ok = false;
                            break;
                        }
                    }
                }
                if temps_ok && let Ok(pool_idx) = u16::try_from(pack4_pool.len()) {
                    // Check if immediately followed by `StoreTa(dst, ta_dst, idx_dst, 0)` with `dst` dead.
                    if k + 8 < ops.len()
                        && let NumericOp::StoreTa {
                            val,
                            ta: ta_dst,
                            idx: idx_dst,
                            offset: 0,
                        } = ops[k + 8]
                        && val == dst
                        && !temps.iter().any(|&(t, _)| t == idx_dst)
                        && dst != idx_dst
                        && is_slot_dead_after(
                            &ops,
                            dst,
                            k + 8,
                            scalar_regs,
                            decoded,
                            backedge_idx,
                            move_pool,
                            dot4_pool,
                            u8x4_pool,
                            dot4x4_pool,
                            pack4_pool,
                        )
                    {
                        pack4_pool.push(Pack4Plan {
                            addend: [add0, add1, add2, add3],
                            shift: [sh0, sh1, sh2, sh3],
                        });
                        out_ops3.push(NumericOp::LoadTa4AddPackStore {
                            ta_src: ta,
                            idx_src: idx,
                            ta_dst,
                            idx_dst,
                            pool_idx,
                        });
                        out_pcs3.push(orig_pcs[k]);
                        k += 9;
                        continue;
                    }

                    pack4_pool.push(Pack4Plan {
                        addend: [add0, add1, add2, add3],
                        shift: [sh0, sh1, sh2, sh3],
                    });
                    out_ops3.push(NumericOp::LoadTa4AddPack {
                        dst,
                        ta,
                        idx,
                        pool_idx,
                    });
                    out_pcs3.push(orig_pcs[k]);
                    k += 8;
                    continue;
                }
            }
        }

        out_ops3.push(ops[k]);
        out_pcs3.push(orig_pcs[k]);
        k += 1;
    }

    (out_ops3, out_pcs3)
}

/// Analyzes a straight-line loop's array accesses to determine whether every
/// element index is an affine induction variable whose range can be validated
/// once at loop entry (eliminating per-iteration bounds/integer checks).
fn analyze_straight_line_bounds(
    ops: &[NumericOp],
    cond: LoopCond,
    counter_slot: u8,
    limit_slot: u8,
    limit_is_binding: bool,
    written_mask: u64,
    move_pool: &[(u8, u8)],
    dot4_pool: &[[u8; 8]],
    u8x4_pool: &[[u8; 4]],
    dot4x4_pool: &[Dot4x4Plan],
) -> Option<Box<[BoundsCheckPlan]>> {
    // Reject if the loop body writes the loop counter or scalar limit.
    let mut body_written = 0u64;
    let mut tmp_def = 0u64;
    let mut tmp_taken = 0u64;
    for &op in ops {
        apply_op_writes(
            op,
            move_pool,
            dot4_pool,
            u8x4_pool,
            dot4x4_pool,
            &mut tmp_def,
            &mut body_written,
            &mut tmp_taken,
        );
    }
    if (body_written >> counter_slot) & 1 != 0 {
        return None;
    }
    if !limit_is_binding && (body_written >> limit_slot) & 1 != 0 {
        return None;
    }

    // Track single affine update per scalar slot: `(write_count, op_idx, step)`.
    let mut write_count = [0u8; MAX_SCALARS];
    let mut write_pos = [0usize; MAX_SCALARS];
    let mut write_step = [None::<IndexStep>; MAX_SCALARS];

    for (op_idx, &op) in ops.iter().enumerate() {
        let mut op_def = 0u64;
        let mut op_wr = 0u64;
        let mut op_tk = 0u64;
        apply_op_writes(
            op,
            move_pool,
            dot4_pool,
            u8x4_pool,
            dot4x4_pool,
            &mut op_def,
            &mut op_wr,
            &mut op_tk,
        );
        let mut m = op_wr;
        while m != 0 {
            let slot = m.trailing_zeros() as usize;
            m &= m - 1;
            write_count[slot] = write_count[slot].saturating_add(1);
            write_pos[slot] = op_idx;
        }
        match op {
            NumericOp::AddI16 { dst, src, imm } if dst == src => {
                write_step[dst as usize] = Some(IndexStep::Const(imm));
            }
            NumericOp::Step2 { r0, imm0, r1, imm1 } => {
                if r0 == r1 {
                    write_count[r0 as usize] = write_count[r0 as usize].saturating_add(1);
                } else {
                    write_step[r0 as usize] = Some(IndexStep::Const(i16::from(imm0)));
                    write_step[r1 as usize] = Some(IndexStep::Const(i16::from(imm1)));
                }
            }
            NumericOp::Add { dst, a, b } => {
                if dst == a && b != dst && b != counter_slot && (written_mask >> b) & 1 == 0 {
                    write_step[dst as usize] = Some(IndexStep::RegPos(b));
                } else if dst == b && a != dst && a != counter_slot && (written_mask >> a) & 1 == 0
                {
                    write_step[dst as usize] = Some(IndexStep::RegPos(a));
                }
            }
            NumericOp::Sub { dst, a, b }
                if dst == a && b != dst && b != counter_slot && (written_mask >> b) & 1 == 0 =>
            {
                write_step[dst as usize] = Some(IndexStep::RegNeg(b));
            }
            _ => {}
        }
    }

    let counter_step: i16 = match cond {
        LoopCond::IncLt | LoopCond::IncLe => 1,
        LoopCond::DecGt | LoopCond::DecGe => -1,
    };

    let mut checks: Vec<BoundsCheckPlan> = Vec::new();
    let mut push_access = |ta: u8, idx_slot: u8, min_off: i8, max_off: i8, op_idx: usize| -> bool {
        let s = idx_slot as usize;
        let (step, written_before) = if idx_slot == counter_slot {
            (IndexStep::Const(counter_step), false)
        } else if write_count[s] == 0 {
            (IndexStep::Const(0), false)
        } else if write_count[s] == 1 {
            let Some(st) = write_step[s] else {
                return false;
            };
            (st, write_pos[s] < op_idx)
        } else {
            return false;
        };
        checks.push(BoundsCheckPlan {
            ta,
            idx_slot,
            step,
            min_off,
            max_off,
            written_before,
        });
        true
    };

    for (op_idx, &op) in ops.iter().enumerate() {
        match op {
            NumericOp::LoadTa {
                ta, idx, offset, ..
            }
            | NumericOp::StoreTa {
                ta, idx, offset, ..
            }
            | NumericOp::LoadTaUnpackBytes4 {
                ta, idx, offset, ..
            } => {
                if !push_access(ta, idx, offset, offset, op_idx) {
                    return None;
                }
            }
            NumericOp::StoreMove { ta, idx, .. } => {
                if !push_access(ta, idx, 0, 0, op_idx) {
                    return None;
                }
            }
            NumericOp::StoreTa4 { ta, idx, .. } | NumericOp::LoadTa4AddPack { ta, idx, .. } => {
                if !push_access(ta, idx, 0, 3, op_idx) {
                    return None;
                }
            }
            NumericOp::LoadTa4AddPackStore {
                ta_src,
                idx_src,
                ta_dst,
                idx_dst,
                ..
            } => {
                if !push_access(ta_src, idx_src, 0, 3, op_idx)
                    || !push_access(ta_dst, idx_dst, 0, 0, op_idx)
                {
                    return None;
                }
            }
            NumericOp::IncLoadTa { .. } | NumericOp::IncLoadAdd { .. } => return None,
            _ => {}
        }
    }

    if checks.is_empty() {
        None
    } else {
        Some(checks.into_boxed_slice())
    }
}

#[derive(Clone, Copy)]
enum ClampBound {
    Reg(u32),
    Const { tmp: u32, val: f64 },
}

#[derive(Clone, Copy)]
struct ClampMatch {
    reg: u32,
    lo: ClampBound,
    hi: ClampBound,
    next_idx: usize,
}

fn instr_const_f64(instr: &Instruction) -> Option<(u32, f64)> {
    match *instr {
        Instruction::StoreZero { dst } => Some((u32::from(dst), 0.0)),
        Instruction::StoreOne { dst } => Some((u32::from(dst), 1.0)),
        Instruction::StoreInt8 { value, dst } => Some((u32::from(dst), f64::from(value))),
        Instruction::StoreInt16 { value, dst } => Some((u32::from(dst), f64::from(value))),
        Instruction::StoreInt32 { value, dst } => Some((u32::from(dst), f64::from(value))),
        Instruction::StoreFloat { value, dst } => Some((u32::from(dst), f64::from(value))),
        Instruction::StoreDouble { value, dst } => Some((u32::from(dst), value)),
        _ => None,
    }
}

/// Recognizes the diamond clamp idiom `if (x < lo) x = lo; else if (x > hi) x = hi;`
/// starting at `decoded[i]`, returning the matched register, bounds, and resume index.
fn try_match_clamp(
    decoded: &[(u32, Instruction)],
    i: usize,
    backedge_idx: usize,
    backedge_pc: u32,
    external_targets: &[u32],
) -> Option<ClampMatch> {
    let (reg, lo, l_else, l_end, else_idx) = if i + 4 < backedge_idx
        && let Some((lo_tmp, lo_val)) = instr_const_f64(&decoded[i].1)
        && let Instruction::JumpIfNotLessThan { address, lhs, rhs } = decoded[i + 1].1
        && u32::from(rhs) == lo_tmp
        && u32::from(lhs) != lo_tmp
        && let Some((dst2, lo_val2)) = instr_const_f64(&decoded[i + 2].1)
        && dst2 == u32::from(lhs)
        && lo_val2.to_bits() == lo_val.to_bits()
        && let Instruction::Jump { address: end_addr } = decoded[i + 3].1
    {
        (
            u32::from(lhs),
            ClampBound::Const {
                tmp: lo_tmp,
                val: lo_val,
            },
            address.as_u32(),
            end_addr.as_u32(),
            i + 4,
        )
    } else if i + 3 < backedge_idx
        && let Instruction::JumpIfNotLessThan { address, lhs, rhs } = decoded[i].1
        && u32::from(lhs) != u32::from(rhs)
        && let Instruction::Move { dst, src } = decoded[i + 1].1
        && u32::from(dst) == u32::from(lhs)
        && u32::from(src) == u32::from(rhs)
        && let Instruction::Jump { address: end_addr } = decoded[i + 2].1
    {
        (
            u32::from(lhs),
            ClampBound::Reg(u32::from(rhs)),
            address.as_u32(),
            end_addr.as_u32(),
            i + 3,
        )
    } else {
        return None;
    };

    if else_idx >= backedge_idx || decoded[else_idx].0 != l_else {
        return None;
    }

    let (hi, after_move) = if else_idx + 1 < backedge_idx
        && let Instruction::JumpIfNotGreaterThan { address, lhs, rhs } = decoded[else_idx].1
        && address.as_u32() == l_end
        && u32::from(lhs) == reg
        && u32::from(rhs) != reg
        && let Instruction::Move { dst, src } = decoded[else_idx + 1].1
        && u32::from(dst) == reg
        && u32::from(src) == u32::from(rhs)
    {
        (ClampBound::Reg(u32::from(rhs)), else_idx + 2)
    } else if else_idx + 2 < backedge_idx
        && let Some((hi_tmp, hi_val)) = instr_const_f64(&decoded[else_idx].1)
        && let Instruction::JumpIfNotGreaterThan { address, lhs, rhs } = decoded[else_idx + 1].1
        && address.as_u32() == l_end
        && u32::from(lhs) == reg
        && u32::from(rhs) == hi_tmp
        && hi_tmp != reg
        && let Some((dst2, hi_val2)) = instr_const_f64(&decoded[else_idx + 2].1)
        && dst2 == reg
        && hi_val2.to_bits() == hi_val.to_bits()
    {
        (
            ClampBound::Const {
                tmp: hi_tmp,
                val: hi_val,
            },
            else_idx + 3,
        )
    } else {
        return None;
    };

    let next_idx = if after_move < backedge_idx
        && let Instruction::Jump { address } = decoded[after_move].1
        && address.as_u32() == l_end
    {
        after_move + 1
    } else {
        after_move
    };

    let resume_pc = if next_idx < backedge_idx {
        decoded[next_idx].0
    } else if next_idx == backedge_idx {
        backedge_pc
    } else {
        return None;
    };
    if resume_pc != l_end {
        return None;
    }

    // Ensure no external jump targets any PC strictly inside `decoded[i + 1..next_idx]`.
    for &(inner_pc, _) in &decoded[i + 1..next_idx] {
        if external_targets.contains(&inner_pc) {
            return None;
        }
    }

    // If `hi` writes a constant temp register, ensure that temp is dead after the clamp
    // (because in the original JS it only ran on the `else` path).
    if let ClampBound::Const { tmp, .. } = hi
        && !is_vm_reg_dead_from(decoded, tmp, next_idx)
    {
        return None;
    }

    Some(ClampMatch {
        reg,
        lo,
        hi,
        next_idx,
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn compile_single_loop(
    decoded: &[(u32, Instruction)],
    start_idx: usize,
    backedge_idx: usize,
    body_start: u32,
    backedge_pc: u32,
    exit_pc: u32,
    cond: LoopCond,
    counter_reg: u32,
    limit_ref: u32,
    limit_is_binding: bool,
    register_count: u32,
) -> Option<NumericLoop> {
    // First identify all jump targets inside the body to detect clamp diamonds safely.
    let mut all_jump_sources: Vec<(usize, u32)> = Vec::new();
    for (idx, &(pc, ref instr)) in decoded[start_idx..backedge_idx].iter().enumerate() {
        match *instr {
            Instruction::Jump { address }
            | Instruction::JumpIfNotLessThan { address, .. }
            | Instruction::JumpIfNotLessThanOrEqual { address, .. }
            | Instruction::JumpIfNotGreaterThan { address, .. }
            | Instruction::JumpIfNotGreaterThanOrEqual { address, .. } => {
                let tgt = address.as_u32();
                if tgt <= pc || tgt > backedge_pc {
                    return None;
                }
                all_jump_sources.push((start_idx + idx, tgt));
            }
            _ => {}
        }
    }

    // Detect non-overlapping clamp diamonds (`if (x < lo) x = lo; else if (x > hi) x = hi;`).
    let mut clamps: Vec<(usize, ClampMatch)> = Vec::new();
    if !all_jump_sources.is_empty() {
        let mut scan = start_idx;
        while scan < backedge_idx {
            let ext_targets: Vec<u32> = all_jump_sources
                .iter()
                .filter(|&&(src_idx, _)| src_idx < scan)
                .map(|&(_, tgt)| tgt)
                .collect();
            if let Some(m) = try_match_clamp(decoded, scan, backedge_idx, backedge_pc, &ext_targets)
            {
                // Verify no later jump targets inside `scan + 1..m.next_idx` either.
                let targeted_from_after = all_jump_sources.iter().any(|&(src_idx, tgt)| {
                    src_idx >= m.next_idx
                        && decoded[scan + 1..m.next_idx]
                            .iter()
                            .any(|&(ipc, _)| ipc == tgt)
                });
                if !targeted_from_after {
                    clamps.push((scan, m));
                    scan = m.next_idx;
                    continue;
                }
            }
            scan += 1;
        }
    }

    // Remaining jumps outside folded clamp diamonds determine `has_branches`.
    let mut jump_target_pcs: Vec<u32> = Vec::new();
    let mut has_branches = false;
    for &(src_idx, tgt) in &all_jump_sources {
        let inside_clamp = clamps
            .iter()
            .any(|&(c_start, m)| src_idx >= c_start && src_idx < m.next_idx);
        if !inside_clamp {
            has_branches = true;
            if tgt < backedge_pc && !jump_target_pcs.contains(&tgt) {
                jump_target_pcs.push(tgt);
            }
        }
    }

    let mut ta_regs: Vec<u32> = Vec::new();
    let mut ta_written_mask: u8 = 0;
    let mut scalar_regs: Vec<u32> = Vec::new();
    let mut binding_indices: Vec<u32> = Vec::new();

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

    let alloc_binding = |bindings: &mut Vec<u32>, b_idx: u32| -> Option<u8> {
        if let Some(pos) = bindings.iter().position(|&b| b == b_idx) {
            return Some(pos as u8);
        }
        if bindings.len() >= MAX_BINDINGS {
            return None;
        }
        let slot = bindings.len() as u8;
        bindings.push(b_idx);
        Some(slot)
    };

    let counter_slot = alloc_scalar(&mut scalar_regs, counter_reg)?;
    let limit_slot = if limit_is_binding {
        alloc_binding(&mut binding_indices, limit_ref)?
    } else {
        alloc_scalar(&mut scalar_regs, limit_ref)?
    };

    let mut ops: Vec<NumericOp> = Vec::with_capacity(backedge_idx - start_idx);
    let mut orig_pcs: Vec<u32> = Vec::with_capacity(backedge_idx - start_idx);
    let mut const_pool: Vec<f64> = Vec::new();
    let mut i32_pool: Vec<i32> = Vec::new();
    let mut pc_to_op: HashMap<u32, u16> = HashMap::new();
    let mut pending_jumps: Vec<(usize, u32)> = Vec::new();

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
        if has_branches {
            pc_to_op.insert(pc, u16::try_from(ops.len()).ok()?);
        }

        // Fold matched diamond clamp `if (x < lo) x = lo; else if (x > hi) x = hi;`.
        if let Some(&(_, m)) = clamps.iter().find(|&&(c_start, _)| c_start == i) {
            let reg = alloc_scalar(&mut scalar_regs, m.reg)?;
            let lo = match m.lo {
                ClampBound::Reg(r) => alloc_scalar(&mut scalar_regs, r)?,
                ClampBound::Const { tmp, val } => {
                    let dst = alloc_scalar(&mut scalar_regs, tmp)?;
                    let c_op = if let Ok(v16) = i16::try_from(val as i64)
                        && f64::from(v16).to_bits() == val.to_bits()
                    {
                        NumericOp::ConstI16 { dst, val: v16 }
                    } else {
                        NumericOp::ConstPool {
                            dst,
                            idx: add_const(&mut const_pool, val)?,
                        }
                    };
                    ops.push(c_op);
                    orig_pcs.push(pc);
                    dst
                }
            };
            let hi = match m.hi {
                ClampBound::Reg(r) => alloc_scalar(&mut scalar_regs, r)?,
                ClampBound::Const { tmp, val } => {
                    let dst = alloc_scalar(&mut scalar_regs, tmp)?;
                    let c_op = if let Ok(v16) = i16::try_from(val as i64)
                        && f64::from(v16).to_bits() == val.to_bits()
                    {
                        NumericOp::ConstI16 { dst, val: v16 }
                    } else {
                        NumericOp::ConstPool {
                            dst,
                            idx: add_const(&mut const_pool, val)?,
                        }
                    };
                    ops.push(c_op);
                    orig_pcs.push(pc);
                    dst
                }
            };
            ops.push(NumericOp::Clamp { reg, lo, hi });
            orig_pcs.push(pc);
            i = m.next_idx;
            continue;
        }

        // Peephole: `ShiftRightImm(t, src, s)` + `BitAndImm(dst, t, m)` -> `ShrAndU8`
        if let Instruction::ShiftRightImm {
            dst: t_op,
            lhs: src_op,
            rhs: shift,
        } = *instr
            && i + 1 < backedge_idx
            && (!has_branches || !jump_target_pcs.contains(&decoded[i + 1].0))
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
            && (!has_branches || !jump_target_pcs.contains(&decoded[i + 1].0))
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
            Instruction::GetName { dst, binding_index } => NumericOp::LoadBinding {
                dst: alloc_scalar(&mut scalar_regs, u32::from(dst))?,
                idx: alloc_binding(&mut binding_indices, u32::from(binding_index))?,
            },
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
            Instruction::Jump { address } => {
                pending_jumps.push((ops.len(), address.as_u32()));
                NumericOp::Jump {
                    target_op: 0,
                    target_block: 0,
                }
            }
            Instruction::JumpIfNotLessThan { address, lhs, rhs } => {
                let l = alloc_scalar(&mut scalar_regs, u32::from(lhs))?;
                let r = alloc_scalar(&mut scalar_regs, u32::from(rhs))?;
                pending_jumps.push((ops.len(), address.as_u32()));
                NumericOp::JumpIfNotLt {
                    target_op: 0,
                    target_block: 0,
                    lhs: l,
                    rhs: r,
                }
            }
            Instruction::JumpIfNotLessThanOrEqual { address, lhs, rhs } => {
                let l = alloc_scalar(&mut scalar_regs, u32::from(lhs))?;
                let r = alloc_scalar(&mut scalar_regs, u32::from(rhs))?;
                pending_jumps.push((ops.len(), address.as_u32()));
                NumericOp::JumpIfNotLe {
                    target_op: 0,
                    target_block: 0,
                    lhs: l,
                    rhs: r,
                }
            }
            Instruction::JumpIfNotGreaterThan { address, lhs, rhs } => {
                let l = alloc_scalar(&mut scalar_regs, u32::from(lhs))?;
                let r = alloc_scalar(&mut scalar_regs, u32::from(rhs))?;
                pending_jumps.push((ops.len(), address.as_u32()));
                NumericOp::JumpIfNotGt {
                    target_op: 0,
                    target_block: 0,
                    lhs: l,
                    rhs: r,
                }
            }
            Instruction::JumpIfNotGreaterThanOrEqual { address, lhs, rhs } => {
                let l = alloc_scalar(&mut scalar_regs, u32::from(lhs))?;
                let r = alloc_scalar(&mut scalar_regs, u32::from(rhs))?;
                pending_jumps.push((ops.len(), address.as_u32()));
                NumericOp::JumpIfNotGe {
                    target_op: 0,
                    target_block: 0,
                    lhs: l,
                    rhs: r,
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

    // Sequence (TypedArray / Array) registers and scalar registers must be completely disjoint.
    for &ta_r in &ta_regs {
        if scalar_regs.contains(&ta_r) {
            return None;
        }
    }

    let mut move_pool: Vec<(u8, u8)> = Vec::new();
    let mut dot4_pool: Vec<[u8; 8]> = Vec::new();
    let mut u8x4_pool: Vec<[u8; 4]> = Vec::new();
    let mut dot4x4_pool: Vec<Dot4x4Plan> = Vec::new();
    let mut pack4_pool: Vec<Pack4Plan> = Vec::new();

    if !has_branches {
        // General basic-block peephole fusions (`Dot4`, `Dot4x4`, `UnpackBytes4`,
        // `LoadTaUnpackBytes4`, `AddShlImm`, `AccAddShlImm`, `LoadTa4AddPack`,
        // `LoadTa4AddPackStore`, `StoreTa4`, `Move4`, `MoveRun`, `Step2`).
        let (opt_ops, opt_pcs) = peephole_optimize(
            ops,
            orig_pcs,
            &scalar_regs,
            decoded,
            backedge_idx,
            &mut move_pool,
            &mut dot4_pool,
            &mut u8x4_pool,
            &mut dot4x4_pool,
            &mut pack4_pool,
        );
        ops = opt_ops;
        orig_pcs = opt_pcs;

        // Compute exact live-in (`input_mask`), `written_mask`, and `taken_at_end`.
        let mut defined_mask: u64 = 0;
        let mut input_mask: u64 = 1u64 << counter_slot;
        if !limit_is_binding {
            input_mask |= 1u64 << limit_slot;
        }
        let mut written_mask: u64 = 1u64 << counter_slot;
        let mut taken_mask: u64 = 0;
        let mut counter_read_in_body = false;

        for &op in &ops {
            let mut bad_read = false;
            if let NumericOp::MoveRun { start, len } = op {
                for &(dst, src_enc) in &move_pool[start as usize..start as usize + len as usize] {
                    let src = src_enc & !MOVE_TAKE_BIT;
                    if src == counter_slot {
                        counter_read_in_body = true;
                    }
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
            if let NumericOp::Move4 { idx } = op {
                let e = dot4_pool[idx as usize];
                for pair in 0..4 {
                    let dst = e[pair * 2];
                    let src = e[pair * 2 + 1];
                    if src == counter_slot {
                        counter_read_in_body = true;
                    }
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
                }
                if bad_read {
                    return None;
                }
                continue;
            }
            for_each_op_read(
                op,
                &move_pool,
                &dot4_pool,
                &u8x4_pool,
                &dot4x4_pool,
                &pack4_pool,
                |r| {
                    if r == counter_slot {
                        counter_read_in_body = true;
                    }
                    if (taken_mask >> r) & 1 != 0 {
                        bad_read = true;
                    }
                    if (defined_mask >> r) & 1 == 0 {
                        input_mask |= 1u64 << r;
                    }
                },
            );
            if bad_read {
                return None;
            }
            apply_op_writes(
                op,
                &move_pool,
                &dot4_pool,
                &u8x4_pool,
                &dot4x4_pool,
                &mut defined_mask,
                &mut written_mask,
                &mut taken_mask,
            );
        }

        if (taken_mask & input_mask) != 0 {
            return None;
        }

        let mut exit_written_mask = 0u64;
        let mut w_scan = written_mask;
        while w_scan != 0 {
            let slot = w_scan.trailing_zeros() as usize;
            w_scan &= w_scan - 1;
            if !is_vm_reg_dead_from(decoded, scalar_regs[slot], backedge_idx + 1) {
                exit_written_mask |= 1u64 << slot;
            }
        }

        let bounds_checks = analyze_straight_line_bounds(
            &ops,
            cond,
            counter_slot,
            limit_slot,
            limit_is_binding,
            written_mask,
            &move_pool,
            &dot4_pool,
            &u8x4_pool,
            &dot4x4_pool,
        );

        return Some(NumericLoop {
            body_start,
            backedge_pc,
            exit_pc,
            cond,
            counter_slot,
            limit_slot,
            limit_is_binding,
            has_branches: false,
            counter_read_in_body,
            ta_written_mask,
            input_mask,
            written_mask,
            exit_written_mask,
            taken_at_end: taken_mask,
            scalar_vm_regs: scalar_regs.into_boxed_slice(),
            ta_vm_regs: ta_regs.into_boxed_slice(),
            binding_indices: binding_indices.into_boxed_slice(),
            ops: ops.into_boxed_slice(),
            orig_pcs: orig_pcs.into_boxed_slice(),
            const_pool: const_pool.into_boxed_slice(),
            i32_pool: i32_pool.into_boxed_slice(),
            move_pool: move_pool.into_boxed_slice(),
            dot4_pool: dot4_pool.into_boxed_slice(),
            u8x4_pool: u8x4_pool.into_boxed_slice(),
            dot4x4_pool: dot4x4_pool.into_boxed_slice(),
            pack4_pool: pack4_pool.into_boxed_slice(),
            bounds_checks,
            block_starts: Box::new([]),
            block_written: Box::new([]),
            block_taken_set: Box::new([]),
            block_taken_clear: Box::new([]),
        });
    }

    // Branching forward-DAG body: partition into basic blocks, patch targets,
    // and run exact forward dataflow to validate live-in & MoveTake safety.
    let end_op = u16::try_from(ops.len()).ok()?;
    pc_to_op.insert(backedge_pc, end_op);

    let mut is_block_start = vec![false; ops.len() + 1];
    is_block_start[0] = true;
    is_block_start[ops.len()] = true;
    for &(jump_op_idx, target_pc) in &pending_jumps {
        let target_op = *pc_to_op.get(&target_pc)? as usize;
        is_block_start[target_op] = true;
        is_block_start[jump_op_idx + 1] = true;
    }

    let mut block_starts: Vec<u16> = Vec::new();
    let mut op_to_block: Vec<u8> = vec![0; ops.len() + 1];
    let mut cur_blk: u8 = 0;
    for idx in 0..=ops.len() {
        if is_block_start[idx] {
            if idx < ops.len() && block_starts.len() >= MAX_BLOCKS {
                return None;
            }
            cur_blk = block_starts.len() as u8;
            block_starts.push(idx as u16);
        }
        op_to_block[idx] = cur_blk;
    }
    let num_blocks = block_starts.len().checked_sub(1)?;
    if num_blocks == 0 || num_blocks > MAX_BLOCKS {
        return None;
    }

    for (jump_op_idx, target_pc) in pending_jumps {
        let target_op = *pc_to_op.get(&target_pc)?;
        let target_block = op_to_block[target_op as usize];
        match &mut ops[jump_op_idx] {
            NumericOp::Jump {
                target_op: t,
                target_block: tb,
            }
            | NumericOp::JumpIfNotLt {
                target_op: t,
                target_block: tb,
                ..
            }
            | NumericOp::JumpIfNotLe {
                target_op: t,
                target_block: tb,
                ..
            }
            | NumericOp::JumpIfNotGt {
                target_op: t,
                target_block: tb,
                ..
            }
            | NumericOp::JumpIfNotGe {
                target_op: t,
                target_block: tb,
                ..
            } => {
                *t = target_op;
                *tb = target_block;
            }
            _ => return None,
        }
    }

    // Forward DAG dataflow over basic blocks.
    let mut blk_in_reach = vec![false; num_blocks + 1];
    let mut blk_in_def = vec![u64::MAX; num_blocks + 1];
    let mut blk_in_taken = vec![0u64; num_blocks + 1];
    blk_in_reach[0] = true;
    blk_in_def[0] = 0u64;

    let mut input_mask: u64 = 1u64 << counter_slot;
    if !limit_is_binding {
        input_mask |= 1u64 << limit_slot;
    }
    let mut block_written = vec![0u64; num_blocks];
    let mut block_taken_set = vec![0u64; num_blocks];
    let mut block_taken_clear = vec![0u64; num_blocks];

    for b in 0..num_blocks {
        if !blk_in_reach[b] {
            // Unreachable block inside loop body: reject conservatively.
            return None;
        }
        let start = block_starts[b] as usize;
        let end = block_starts[b + 1] as usize;
        let mut def = blk_in_def[b];
        let mut taken = blk_in_taken[b];
        let mut bw = 0u64;
        let mut bts = 0u64;
        let mut btc = 0u64;

        for &op in &ops[start..end] {
            let mut bad_read = false;
            for_each_op_read(
                op,
                &move_pool,
                &dot4_pool,
                &u8x4_pool,
                &dot4x4_pool,
                &pack4_pool,
                |r| {
                    if (taken >> r) & 1 != 0 {
                        bad_read = true;
                    }
                    if (def >> r) & 1 == 0 {
                        input_mask |= 1u64 << r;
                    }
                },
            );
            if bad_read {
                return None;
            }
            let mut op_wr = 0u64;
            let mut op_tk = 0u64;
            apply_op_writes(
                op,
                &move_pool,
                &dot4_pool,
                &u8x4_pool,
                &dot4x4_pool,
                &mut def,
                &mut op_wr,
                &mut op_tk,
            );
            if op_wr != 0 {
                bw |= op_wr;
                taken &= !op_wr;
                bts &= !op_wr;
                btc |= op_wr;
            }
            if op_tk != 0 {
                taken |= op_tk;
                bts |= op_tk;
                btc &= !op_tk;
            }
        }

        block_written[b] = bw;
        block_taken_set[b] = bts;
        block_taken_clear[b] = btc;

        let propagate = |succ: usize,
                         def: u64,
                         taken: u64,
                         reach: &mut [bool],
                         in_def: &mut [u64],
                         in_taken: &mut [u64]| {
            if !reach[succ] {
                reach[succ] = true;
                in_def[succ] = def;
                in_taken[succ] = taken;
            } else {
                in_def[succ] &= def;
                in_taken[succ] |= taken;
            }
        };

        match ops[end - 1] {
            NumericOp::Jump { target_block, .. } => {
                propagate(
                    target_block as usize,
                    def,
                    taken,
                    &mut blk_in_reach,
                    &mut blk_in_def,
                    &mut blk_in_taken,
                );
            }
            NumericOp::JumpIfNotLt { target_block, .. }
            | NumericOp::JumpIfNotLe { target_block, .. }
            | NumericOp::JumpIfNotGt { target_block, .. }
            | NumericOp::JumpIfNotGe { target_block, .. } => {
                propagate(
                    target_block as usize,
                    def,
                    taken,
                    &mut blk_in_reach,
                    &mut blk_in_def,
                    &mut blk_in_taken,
                );
                propagate(
                    b + 1,
                    def,
                    taken,
                    &mut blk_in_reach,
                    &mut blk_in_def,
                    &mut blk_in_taken,
                );
            }
            _ => {
                propagate(
                    b + 1,
                    def,
                    taken,
                    &mut blk_in_reach,
                    &mut blk_in_def,
                    &mut blk_in_taken,
                );
            }
        }
    }

    if !blk_in_reach[num_blocks] || (blk_in_taken[num_blocks] & input_mask) != 0 {
        return None;
    }

    Some(NumericLoop {
        body_start,
        backedge_pc,
        exit_pc,
        cond,
        counter_slot,
        limit_slot,
        limit_is_binding,
        has_branches: true,
        counter_read_in_body: true,
        ta_written_mask,
        input_mask,
        written_mask: 1u64 << counter_slot,
        exit_written_mask: 1u64 << counter_slot,
        taken_at_end: 0,
        scalar_vm_regs: scalar_regs.into_boxed_slice(),
        ta_vm_regs: ta_regs.into_boxed_slice(),
        binding_indices: binding_indices.into_boxed_slice(),
        ops: ops.into_boxed_slice(),
        orig_pcs: orig_pcs.into_boxed_slice(),
        const_pool: const_pool.into_boxed_slice(),
        i32_pool: i32_pool.into_boxed_slice(),
        move_pool: move_pool.into_boxed_slice(),
        dot4_pool: dot4_pool.into_boxed_slice(),
        u8x4_pool: u8x4_pool.into_boxed_slice(),
        dot4x4_pool: dot4x4_pool.into_boxed_slice(),
        pack4_pool: pack4_pool.into_boxed_slice(),
        bounds_checks: None,
        block_starts: block_starts.into_boxed_slice(),
        block_written: block_written.into_boxed_slice(),
        block_taken_set: block_taken_set.into_boxed_slice(),
        block_taken_clear: block_taken_clear.into_boxed_slice(),
    })
}

fn for_each_op_read(
    op: NumericOp,
    move_pool: &[(u8, u8)],
    dot4_pool: &[[u8; 8]],
    u8x4_pool: &[[u8; 4]],
    dot4x4_pool: &[Dot4x4Plan],
    pack4_pool: &[Pack4Plan],
    mut f: impl FnMut(u8),
) {
    match op {
        NumericOp::ConstI16 { .. }
        | NumericOp::ConstPool { .. }
        | NumericOp::LoadBinding { .. }
        | NumericOp::Jump { .. } => {}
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
        | NumericOp::LoadTaUnpackBytes4 { idx: src, .. }
        | NumericOp::IncLoadTa { idx: src, .. } => f(src),
        NumericOp::MoveRun { start, len } => {
            for &(_, src_enc) in &move_pool[start as usize..start as usize + len as usize] {
                f(src_enc & !MOVE_TAKE_BIT);
            }
        }
        NumericOp::Move4 { idx } => {
            let e = dot4_pool[idx as usize];
            f(e[1]);
            f(e[3]);
            f(e[5]);
            f(e[7]);
        }
        NumericOp::Step2 { r0, r1, .. } => {
            f(r0);
            f(r1);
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
        | NumericOp::StoreTa { val: a, idx: b, .. }
        | NumericOp::IncLoadAdd { acc: a, idx: b, .. }
        | NumericOp::StoreMove { val: a, idx: b, .. }
        | NumericOp::JumpIfNotLt { lhs: a, rhs: b, .. }
        | NumericOp::JumpIfNotLe { lhs: a, rhs: b, .. }
        | NumericOp::JumpIfNotGt { lhs: a, rhs: b, .. }
        | NumericOp::JumpIfNotGe { lhs: a, rhs: b, .. } => {
            f(a);
            f(b);
        }
        NumericOp::AddMul { acc, a, b, .. } | NumericOp::SubMul { acc, a, b, .. } => {
            f(acc);
            f(a);
            f(b);
        }
        NumericOp::Clamp { reg, lo, hi } => {
            f(reg);
            f(lo);
            f(hi);
        }
        NumericOp::Dot4 { idx, .. } => {
            for r in dot4_pool[idx as usize] {
                f(r);
            }
        }
        NumericOp::Dot4x4 { idx } => {
            let p = dot4x4_pool[idx as usize];
            for r in p.w {
                f(r);
            }
            for r in p.a0 {
                f(r);
            }
            for r in p.a1 {
                f(r);
            }
            for r in p.a2 {
                f(r);
            }
            for r in p.a3 {
                f(r);
            }
            if p.has_shift {
                for r in p.dst {
                    f(r);
                }
            }
            if p.has_shift2 {
                for r in p.shift2_src {
                    f(r);
                }
            }
        }
        NumericOp::AddMulMul { idx, .. } => {
            for r in u8x4_pool[idx as usize] {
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
        NumericOp::LoadTa4AddPack { idx, pool_idx, .. } => {
            f(idx);
            for b in pack4_pool[pool_idx as usize].addend {
                f(b);
            }
        }
        NumericOp::LoadTa4AddPackStore {
            idx_src,
            idx_dst,
            pool_idx,
            ..
        } => {
            f(idx_src);
            f(idx_dst);
            for b in pack4_pool[pool_idx as usize].addend {
                f(b);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_op_writes(
    op: NumericOp,
    move_pool: &[(u8, u8)],
    dot4_pool: &[[u8; 8]],
    u8x4_pool: &[[u8; 4]],
    dot4x4_pool: &[Dot4x4Plan],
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
        | NumericOp::LoadTa { dst, .. }
        | NumericOp::LoadTa4AddPack { dst, .. }
        | NumericOp::LoadBinding { dst, .. }
        | NumericOp::AddMulMul { dst, .. } => mark_write(dst),
        NumericOp::Neg { reg } | NumericOp::BitNot { reg } | NumericOp::Clamp { reg, .. } => {
            mark_write(reg);
        }
        NumericOp::MoveTake { dst, src } => {
            mark_write(dst);
            *taken_mask |= 1u64 << src;
        }
        NumericOp::StoreMove {
            dst, val, take_val, ..
        } => {
            mark_write(dst);
            if take_val {
                *taken_mask |= 1u64 << val;
            }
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
        NumericOp::Move4 { idx } => {
            let e = dot4_pool[idx as usize];
            mark_write(e[0]);
            mark_write(e[2]);
            mark_write(e[4]);
            mark_write(e[6]);
        }
        NumericOp::Step2 { r0, r1, .. } => {
            mark_write(r0);
            mark_write(r1);
        }
        NumericOp::UnpackBytes4 { idx, .. }
        | NumericOp::LoadTaUnpackBytes4 { pool_idx: idx, .. } => {
            for d in u8x4_pool[idx as usize] {
                mark_write(d);
            }
        }
        NumericOp::Dot4x4 { idx } => {
            let p = dot4x4_pool[idx as usize];
            if p.has_shift {
                for d in p.shift_dst {
                    mark_write(d);
                }
            }
            for d in p.dst {
                mark_write(d);
            }
            if p.has_shift2 {
                for d in p.shift2_dst {
                    mark_write(d);
                }
            }
        }
        NumericOp::IncLoadTa { dst, idx, .. } | NumericOp::IncLoadAdd { dst, idx, .. } => {
            mark_write(dst);
            mark_write(idx);
        }
        NumericOp::StoreTa { .. }
        | NumericOp::StoreTa4 { .. }
        | NumericOp::LoadTa4AddPackStore { .. }
        | NumericOp::Jump { .. }
        | NumericOp::JumpIfNotLt { .. }
        | NumericOp::JumpIfNotLe { .. }
        | NumericOp::JumpIfNotGt { .. }
        | NumericOp::JumpIfNotGe { .. } => {}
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
    if f.abs() <= 9_007_199_254_740_992.0 {
        // SAFETY: `f.abs() <= 2^53` guarantees `f` is finite and within `[i64::MIN, i64::MAX]`.
        unsafe { f.to_int_unchecked::<i64>() as i32 }
    } else {
        f64_to_int32(f)
    }
}

/// Validates that `idx_f` is an exact non-negative integer strictly less than
/// `len_f64` (where `len_f64 <= 2^53`) without emitting a saturating float-to-int cast.
#[inline(always)]
#[allow(clippy::inline_always)]
fn checked_index(idx_f: f64, len_f64: f64) -> Option<usize> {
    if idx_f >= 0.0 && idx_f < len_f64 {
        // SAFETY: `0.0 <= idx_f < len_f64 <= 2^53` guarantees finite non-negative in `usize` range.
        let i = unsafe { idx_f.to_int_unchecked::<usize>() };
        if (i as f64) == idx_f {
            return Some(i);
        }
    }
    None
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

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum SeqKind {
    DenseF64,
    DenseI32,
    Float32,
    Float64,
    Uint32,
    Int32,
    Uint8,
    Int8,
    Uint8Clamped,
    Uint16,
    Int16,
}

impl SeqKind {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    const fn from_typed(kind: TypedArrayKind) -> Option<Self> {
        match kind {
            TypedArrayKind::Float32 => Some(Self::Float32),
            TypedArrayKind::Float64 => Some(Self::Float64),
            TypedArrayKind::Uint32 => Some(Self::Uint32),
            TypedArrayKind::Int32 => Some(Self::Int32),
            TypedArrayKind::Uint8 => Some(Self::Uint8),
            TypedArrayKind::Int8 => Some(Self::Int8),
            TypedArrayKind::Uint8Clamped => Some(Self::Uint8Clamped),
            TypedArrayKind::Uint16 => Some(Self::Uint16),
            TypedArrayKind::Int16 => Some(Self::Int16),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct SeqView {
    ptr: *mut u8,
    len: u64,
    len_f64: f64,
    len4_f64: f64,
    kind: SeqKind,
}

impl SeqView {
    const EMPTY: Self = Self {
        ptr: std::ptr::null_mut(),
        len: 0,
        len_f64: 0.0,
        len4_f64: 0.0,
        kind: SeqKind::DenseF64,
    };

    #[inline(always)]
    #[allow(clippy::inline_always)]
    const fn new(ptr: *mut u8, len: u64, kind: SeqKind) -> Self {
        let len_f64 = len as f64;
        let len4_f64 = if len >= 4 { (len - 3) as f64 } else { 0.0 };
        Self {
            ptr,
            len,
            len_f64,
            len4_f64,
            kind,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn load(&self, index: usize) -> f64 {
        let base = self.ptr;
        match self.kind {
            SeqKind::DenseF64 => unsafe { *base.cast::<f64>().add(index) },
            SeqKind::DenseI32 => f64::from(unsafe { *base.cast::<i32>().add(index) }),
            SeqKind::Float32 => {
                f64::from(unsafe { base.cast::<f32>().add(index).read_unaligned() })
            }
            SeqKind::Float64 => unsafe { base.cast::<f64>().add(index).read_unaligned() },
            SeqKind::Uint32 => f64::from(unsafe { base.cast::<u32>().add(index).read_unaligned() }),
            SeqKind::Int32 => f64::from(unsafe { base.cast::<i32>().add(index).read_unaligned() }),
            SeqKind::Uint8 | SeqKind::Uint8Clamped => f64::from(unsafe { *base.add(index) }),
            SeqKind::Int8 => f64::from(unsafe { *base.cast::<i8>().add(index) }),
            SeqKind::Uint16 => f64::from(unsafe { base.cast::<u16>().add(index).read_unaligned() }),
            SeqKind::Int16 => f64::from(unsafe { base.cast::<i16>().add(index).read_unaligned() }),
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn store(&self, index: usize, val: f64) -> bool {
        let base = self.ptr;
        match self.kind {
            SeqKind::DenseF64 => {
                unsafe { *base.cast::<f64>().add(index) = val };
                true
            }
            SeqKind::DenseI32 => {
                let i = val as i32;
                if f64::from(i) == val && val.to_bits() != (-0.0_f64).to_bits() {
                    unsafe { *base.cast::<i32>().add(index) = i };
                    true
                } else {
                    false
                }
            }
            SeqKind::Float32 => {
                unsafe { base.cast::<f32>().add(index).write_unaligned(val as f32) };
                true
            }
            SeqKind::Float64 => {
                unsafe { base.cast::<f64>().add(index).write_unaligned(val) };
                true
            }
            SeqKind::Uint32 => {
                let n = f64_to_i32_fast(val) as u32;
                unsafe { base.cast::<u32>().add(index).write_unaligned(n) };
                true
            }
            SeqKind::Int32 => {
                let n = f64_to_i32_fast(val);
                unsafe { base.cast::<i32>().add(index).write_unaligned(n) };
                true
            }
            SeqKind::Uint8 => {
                let n = f64_to_i32_fast(val) as u8;
                unsafe { *base.add(index) = n };
                true
            }
            SeqKind::Int8 => {
                let n = (f64_to_i32_fast(val) as i8) as u8;
                unsafe { *base.add(index) = n };
                true
            }
            SeqKind::Uint8Clamped => {
                let clamped = if val.is_nan() || val <= 0.0 {
                    0
                } else if val >= 255.0 {
                    255
                } else {
                    val.round_ties_even() as u8
                };
                unsafe { *base.add(index) = clamped };
                true
            }
            SeqKind::Uint16 => {
                let n = f64_to_i32_fast(val) as u16;
                unsafe { base.cast::<u16>().add(index).write_unaligned(n) };
                true
            }
            SeqKind::Int16 => {
                let n = f64_to_i32_fast(val) as i16;
                unsafe { base.cast::<i16>().add(index).write_unaligned(n) };
                true
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn store4(&self, index: usize, v0: f64, v1: f64, v2: f64, v3: f64) -> bool {
        let base = self.ptr;
        match self.kind {
            SeqKind::DenseF64 => {
                unsafe {
                    let p = base.cast::<f64>().add(index);
                    *p = v0;
                    *p.add(1) = v1;
                    *p.add(2) = v2;
                    *p.add(3) = v3;
                }
                true
            }
            SeqKind::DenseI32 => {
                let is_i32 = |v: f64| {
                    let i = v as i32;
                    f64::from(i) == v && v.to_bits() != (-0.0_f64).to_bits()
                };
                if !is_i32(v0) || !is_i32(v1) || !is_i32(v2) || !is_i32(v3) {
                    return false;
                }
                unsafe {
                    let p = base.cast::<i32>().add(index);
                    *p = v0 as i32;
                    *p.add(1) = v1 as i32;
                    *p.add(2) = v2 as i32;
                    *p.add(3) = v3 as i32;
                }
                true
            }
            SeqKind::Float32 => {
                unsafe {
                    let p = base.cast::<[f32; 4]>().byte_add(index * 4);
                    p.write_unaligned([v0 as f32, v1 as f32, v2 as f32, v3 as f32]);
                }
                true
            }
            SeqKind::Float64 => {
                unsafe {
                    let p = base.cast::<f64>().add(index);
                    p.write_unaligned(v0);
                    p.add(1).write_unaligned(v1);
                    p.add(2).write_unaligned(v2);
                    p.add(3).write_unaligned(v3);
                }
                true
            }
            SeqKind::Uint32 => {
                unsafe {
                    let p = base.cast::<u32>().add(index);
                    p.write_unaligned(f64_to_i32_fast(v0) as u32);
                    p.add(1).write_unaligned(f64_to_i32_fast(v1) as u32);
                    p.add(2).write_unaligned(f64_to_i32_fast(v2) as u32);
                    p.add(3).write_unaligned(f64_to_i32_fast(v3) as u32);
                }
                true
            }
            _ => unsafe {
                let _ = self.store(index, v0);
                let _ = self.store(index + 1, v1);
                let _ = self.store(index + 2, v2);
                let _ = self.store(index + 3, v3);
                true
            },
        }
    }
}

#[cold]
#[inline(never)]
fn flush_registers(
    plan: &NumericLoop,
    regs: *const f64,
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
            f64_to_js_value(unsafe { *regs.add(slot) })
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
    regs: *const f64,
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
            &plan.dot4_pool,
            &plan.u8x4_pool,
            &plan.dot4x4_pool,
            &mut defined,
            &mut written,
            &mut taken,
        );
    }
    flush_registers(plan, regs, stack, rp, written, taken);
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn flush_on_bail_cfg(
    plan: &NumericLoop,
    regs: *const f64,
    stack: &mut [JsValue],
    rp: usize,
    mut written: u64,
    mut taken: u64,
    cur_blk: usize,
    bail_op_idx: usize,
) {
    let mut defined = 0u64;
    let blk_start = plan.block_starts[cur_blk] as usize;
    for &op in &plan.ops[blk_start..bail_op_idx] {
        apply_op_writes(
            op,
            &plan.move_pool,
            &plan.dot4_pool,
            &plan.u8x4_pool,
            &plan.dot4x4_pool,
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

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn exec_unpack_bytes4_u32(rp_f64: *mut f64, v: u32, dsts: [u8; 4]) {
    let [d0, d1, d2, d3] = dsts;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{
            _mm_cvtepi32_pd, _mm_cvtsi32_si128, _mm_setzero_si128, _mm_srli_si128, _mm_storeh_pd,
            _mm_storel_pd, _mm_unpacklo_epi8, _mm_unpacklo_epi16,
        };
        let zero = _mm_setzero_si128();
        let x = _mm_cvtsi32_si128(v as i32);
        let x16 = _mm_unpacklo_epi8(x, zero);
        let x32 = _mm_unpacklo_epi16(x16, zero);
        let lo = _mm_cvtepi32_pd(x32);
        let hi = _mm_cvtepi32_pd(_mm_srli_si128::<8>(x32));
        _mm_storel_pd(rp_f64.add(d0 as usize), lo);
        _mm_storeh_pd(rp_f64.add(d1 as usize), lo);
        _mm_storel_pd(rp_f64.add(d2 as usize), hi);
        _mm_storeh_pd(rp_f64.add(d3 as usize), hi);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        rset(rp_f64, d0, f64::from(v & 0xff));
        rset(rp_f64, d1, f64::from((v >> 8) & 0xff));
        rset(rp_f64, d2, f64::from((v >> 16) & 0xff));
        rset(rp_f64, d3, f64::from(v >> 24));
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn exec_dot4x4(rp_f64: *mut f64, p: &Dot4x4Plan) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{
            _mm_add_pd, _mm_mul_pd, _mm_set_pd, _mm_set1_pd, _mm_storeh_pd, _mm_storel_pd,
        };
        let w0 = _mm_set1_pd(rget(rp_f64, p.w[0]));
        let w1 = _mm_set1_pd(rget(rp_f64, p.w[1]));
        let w2 = _mm_set1_pd(rget(rp_f64, p.w[2]));
        let w3 = _mm_set1_pd(rget(rp_f64, p.w[3]));

        let a0_01 = _mm_set_pd(rget(rp_f64, p.a0[1]), rget(rp_f64, p.a0[0]));
        let a1_01 = _mm_set_pd(rget(rp_f64, p.a1[1]), rget(rp_f64, p.a1[0]));
        let a2_01 = _mm_set_pd(rget(rp_f64, p.a2[1]), rget(rp_f64, p.a2[0]));
        let a3_01 = _mm_set_pd(rget(rp_f64, p.a3[1]), rget(rp_f64, p.a3[0]));
        let s01 = _mm_add_pd(
            _mm_add_pd(
                _mm_add_pd(_mm_mul_pd(a0_01, w0), _mm_mul_pd(a1_01, w1)),
                _mm_mul_pd(a2_01, w2),
            ),
            _mm_mul_pd(a3_01, w3),
        );

        let a0_23 = _mm_set_pd(rget(rp_f64, p.a0[3]), rget(rp_f64, p.a0[2]));
        let a1_23 = _mm_set_pd(rget(rp_f64, p.a1[3]), rget(rp_f64, p.a1[2]));
        let a2_23 = _mm_set_pd(rget(rp_f64, p.a2[3]), rget(rp_f64, p.a2[2]));
        let a3_23 = _mm_set_pd(rget(rp_f64, p.a3[3]), rget(rp_f64, p.a3[2]));
        let s23 = _mm_add_pd(
            _mm_add_pd(
                _mm_add_pd(_mm_mul_pd(a0_23, w0), _mm_mul_pd(a1_23, w1)),
                _mm_mul_pd(a2_23, w2),
            ),
            _mm_mul_pd(a3_23, w3),
        );

        if p.has_shift {
            rset(rp_f64, p.shift_dst[0], rget(rp_f64, p.dst[0]));
            rset(rp_f64, p.shift_dst[1], rget(rp_f64, p.dst[1]));
            rset(rp_f64, p.shift_dst[2], rget(rp_f64, p.dst[2]));
            rset(rp_f64, p.shift_dst[3], rget(rp_f64, p.dst[3]));
        }
        _mm_storel_pd(rp_f64.add(p.dst[0] as usize), s01);
        _mm_storeh_pd(rp_f64.add(p.dst[1] as usize), s01);
        _mm_storel_pd(rp_f64.add(p.dst[2] as usize), s23);
        _mm_storeh_pd(rp_f64.add(p.dst[3] as usize), s23);
        if p.has_shift2 {
            rset(rp_f64, p.shift2_dst[0], rget(rp_f64, p.shift2_src[0]));
            rset(rp_f64, p.shift2_dst[1], rget(rp_f64, p.shift2_src[1]));
            rset(rp_f64, p.shift2_dst[2], rget(rp_f64, p.shift2_src[2]));
            rset(rp_f64, p.shift2_dst[3], rget(rp_f64, p.shift2_src[3]));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let w0 = rget(rp_f64, p.w[0]);
        let w1 = rget(rp_f64, p.w[1]);
        let w2 = rget(rp_f64, p.w[2]);
        let w3 = rget(rp_f64, p.w[3]);
        let mut out = [0.0_f64; 4];
        for lane in 0..4 {
            let s1 = (rget(rp_f64, p.a0[lane]) * w0) + (rget(rp_f64, p.a1[lane]) * w1);
            let s2 = s1 + (rget(rp_f64, p.a2[lane]) * w2);
            out[lane] = s2 + (rget(rp_f64, p.a3[lane]) * w3);
        }
        if p.has_shift {
            for lane in 0..4 {
                rset(rp_f64, p.shift_dst[lane], rget(rp_f64, p.dst[lane]));
            }
        }
        for lane in 0..4 {
            rset(rp_f64, p.dst[lane], out[lane]);
        }
        if p.has_shift2 {
            for lane in 0..4 {
                rset(rp_f64, p.shift2_dst[lane], rget(rp_f64, p.shift2_src[lane]));
            }
        }
    }
}

/// Computes four shifted `ToInt32(l_k + b_k) << shift_k` terms from 4 loaded `f64`s.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn pack4_terms_from_f64(rp_f64: *mut f64, l: [f64; 4], p: &Pack4Plan) -> [i32; 4] {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{
            _mm_add_pd, _mm_and_pd, _mm_cmple_pd, _mm_cvtsi128_si64, _mm_cvttpd_epi32,
            _mm_movemask_pd, _mm_set_pd, _mm_set1_pd,
        };
        let s01 = _mm_add_pd(
            _mm_set_pd(l[1], l[0]),
            _mm_set_pd(rget(rp_f64, p.addend[1]), rget(rp_f64, p.addend[0])),
        );
        let s23 = _mm_add_pd(
            _mm_set_pd(l[3], l[2]),
            _mm_set_pd(rget(rp_f64, p.addend[3]), rget(rp_f64, p.addend[2])),
        );
        let abs_mask = _mm_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
        let lim = _mm_set1_pd(2_147_483_647.0);
        let ok = _mm_and_pd(
            _mm_cmple_pd(_mm_and_pd(s01, abs_mask), lim),
            _mm_cmple_pd(_mm_and_pd(s23, abs_mask), lim),
        );
        if _mm_movemask_pd(ok) == 0b11 {
            let i01 = _mm_cvtsi128_si64(_mm_cvttpd_epi32(s01)) as u64;
            let i23 = _mm_cvtsi128_si64(_mm_cvttpd_epi32(s23)) as u64;
            return [
                (i01 as i32).wrapping_shl(u32::from(p.shift[0])),
                ((i01 >> 32) as i32).wrapping_shl(u32::from(p.shift[1])),
                (i23 as i32).wrapping_shl(u32::from(p.shift[2])),
                ((i23 >> 32) as i32).wrapping_shl(u32::from(p.shift[3])),
            ];
        }
    }
    unsafe {
        [
            f64_to_i32_fast(l[0] + rget(rp_f64, p.addend[0])).wrapping_shl(u32::from(p.shift[0])),
            f64_to_i32_fast(l[1] + rget(rp_f64, p.addend[1])).wrapping_shl(u32::from(p.shift[1])),
            f64_to_i32_fast(l[2] + rget(rp_f64, p.addend[2])).wrapping_shl(u32::from(p.shift[2])),
            f64_to_i32_fast(l[3] + rget(rp_f64, p.addend[3])).wrapping_shl(u32::from(p.shift[3])),
        ]
    }
}

/// Fast path for `pack4` when loading 4 contiguous `f32`s from a `Float32Array`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn pack4_terms_from_f32_ptr(rp_f64: *mut f64, ptr: *const f32, p: &Pack4Plan) -> [i32; 4] {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{
            _mm_add_pd, _mm_and_pd, _mm_cmple_pd, _mm_cvtps_pd, _mm_cvtsi128_si64,
            _mm_cvttpd_epi32, _mm_loadu_ps, _mm_movehl_ps, _mm_movemask_pd, _mm_set_pd,
            _mm_set1_pd,
        };
        let vf = _mm_loadu_ps(ptr);
        let l01 = _mm_cvtps_pd(vf);
        let l23 = _mm_cvtps_pd(_mm_movehl_ps(vf, vf));
        let s01 = _mm_add_pd(
            l01,
            _mm_set_pd(rget(rp_f64, p.addend[1]), rget(rp_f64, p.addend[0])),
        );
        let s23 = _mm_add_pd(
            l23,
            _mm_set_pd(rget(rp_f64, p.addend[3]), rget(rp_f64, p.addend[2])),
        );
        let abs_mask = _mm_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
        let lim = _mm_set1_pd(2_147_483_647.0);
        let ok = _mm_and_pd(
            _mm_cmple_pd(_mm_and_pd(s01, abs_mask), lim),
            _mm_cmple_pd(_mm_and_pd(s23, abs_mask), lim),
        );
        if _mm_movemask_pd(ok) == 0b11 {
            let i01 = _mm_cvtsi128_si64(_mm_cvttpd_epi32(s01)) as u64;
            let i23 = _mm_cvtsi128_si64(_mm_cvttpd_epi32(s23)) as u64;
            return [
                (i01 as i32).wrapping_shl(u32::from(p.shift[0])),
                ((i01 >> 32) as i32).wrapping_shl(u32::from(p.shift[1])),
                (i23 as i32).wrapping_shl(u32::from(p.shift[2])),
                ((i23 >> 32) as i32).wrapping_shl(u32::from(p.shift[3])),
            ];
        }
        let [f0, f1, f2, f3] = ptr.cast::<[f32; 4]>().read_unaligned();
        [
            f64_to_i32_fast(f64::from(f0) + rget(rp_f64, p.addend[0]))
                .wrapping_shl(u32::from(p.shift[0])),
            f64_to_i32_fast(f64::from(f1) + rget(rp_f64, p.addend[1]))
                .wrapping_shl(u32::from(p.shift[1])),
            f64_to_i32_fast(f64::from(f2) + rget(rp_f64, p.addend[2]))
                .wrapping_shl(u32::from(p.shift[2])),
            f64_to_i32_fast(f64::from(f3) + rget(rp_f64, p.addend[3]))
                .wrapping_shl(u32::from(p.shift[3])),
        ]
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let [f0, f1, f2, f3] = ptr.cast::<[f32; 4]>().read_unaligned();
        pack4_terms_from_f64(
            rp_f64,
            [f64::from(f0), f64::from(f1), f64::from(f2), f64::from(f3)],
            p,
        )
    }
}

/// Executes one non-branching [`NumericOp`] against general [`SeqView`]s.
/// Returns `false` if the op must bail out cleanly to the interpreter at `orig_pcs[op_idx]`.
#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
unsafe fn exec_non_branch_op<const BOUNDS_PROVEN: bool>(
    op: NumericOp,
    rp_f64: *mut f64,
    consts: &[f64],
    i32s: &[i32],
    move_pool: &[(u8, u8)],
    dot4_pool: &[[u8; 8]],
    u8x4_pool: &[[u8; 4]],
    dot4x4_pool: &[Dot4x4Plan],
    pack4_pool: &[Pack4Plan],
    binding_vals: &[f64; MAX_BINDINGS],
    ta_views: &[SeqView; MAX_TAS],
) -> bool {
    unsafe {
        match op {
            NumericOp::ConstI16 { dst, val } => rset(rp_f64, dst, f64::from(val)),
            NumericOp::ConstPool { dst, idx } => {
                rset(rp_f64, dst, *consts.get_unchecked(idx as usize));
            }
            NumericOp::LoadBinding { dst, idx } => {
                rset(rp_f64, dst, *binding_vals.get_unchecked(idx as usize));
            }
            NumericOp::Clamp { reg, lo, hi } => {
                let v = rget(rp_f64, reg);
                let lo_v = rget(rp_f64, lo);
                let hi_v = rget(rp_f64, hi);
                if v < lo_v {
                    rset(rp_f64, reg, lo_v);
                } else if v > hi_v {
                    rset(rp_f64, reg, hi_v);
                }
            }
            NumericOp::Move { dst, src } | NumericOp::MoveTake { dst, src } => {
                rset(rp_f64, dst, rget(rp_f64, src));
            }
            NumericOp::Move4 { idx } => {
                let [d0, s0, d1, s1, d2, s2, d3, s3] = *dot4_pool.get_unchecked(idx as usize);
                rset(rp_f64, d0, rget(rp_f64, s0));
                rset(rp_f64, d1, rget(rp_f64, s1));
                rset(rp_f64, d2, rget(rp_f64, s2));
                rset(rp_f64, d3, rget(rp_f64, s3));
            }
            NumericOp::Step2 { r0, imm0, r1, imm1 } => {
                rset(rp_f64, r0, rget(rp_f64, r0) + f64::from(imm0));
                rset(rp_f64, r1, rget(rp_f64, r1) + f64::from(imm1));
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
            NumericOp::AddMulMul { dst, idx } => {
                let [acc, a, b, c] = *u8x4_pool.get_unchecked(idx as usize);
                rset(
                    rp_f64,
                    dst,
                    ((rget(rp_f64, a) * rget(rp_f64, b)) + rget(rp_f64, acc)) * rget(rp_f64, c),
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
                let [a0, b0, a1, b1, a2, b2, a3, b3] = *dot4_pool.get_unchecked(idx as usize);
                let s1 =
                    (rget(rp_f64, a0) * rget(rp_f64, b0)) + (rget(rp_f64, a1) * rget(rp_f64, b1));
                let s2 = s1 + (rget(rp_f64, a2) * rget(rp_f64, b2));
                let s3 = s2 + (rget(rp_f64, a3) * rget(rp_f64, b3));
                rset(rp_f64, dst, s3);
            }
            NumericOp::Dot4x4 { idx } => {
                exec_dot4x4(rp_f64, dot4x4_pool.get_unchecked(idx as usize));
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
                    f64::from(f64_to_i32_fast(rget(rp_f64, a)) & f64_to_i32_fast(rget(rp_f64, b))),
                );
            }
            NumericOp::BitOr { dst, a, b } => {
                rset(
                    rp_f64,
                    dst,
                    f64::from(f64_to_i32_fast(rget(rp_f64, a)) | f64_to_i32_fast(rget(rp_f64, b))),
                );
            }
            NumericOp::BitXor { dst, a, b } => {
                rset(
                    rp_f64,
                    dst,
                    f64::from(f64_to_i32_fast(rget(rp_f64, a)) ^ f64_to_i32_fast(rget(rp_f64, b))),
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
                let dsts = *u8x4_pool.get_unchecked(idx as usize);
                let v = f64_to_i32_fast(rget(rp_f64, src)) as u32;
                exec_unpack_bytes4_u32(rp_f64, v, dsts);
            }
            NumericOp::LoadTaUnpackBytes4 {
                ta,
                idx,
                offset,
                pool_idx,
            } => {
                let idx_f = if offset == 0 {
                    rget(rp_f64, idx)
                } else {
                    rget(rp_f64, idx) + f64::from(offset)
                };
                let view = ta_views.get_unchecked(ta as usize);
                let idx_u = if BOUNDS_PROVEN {
                    idx_f.to_int_unchecked::<usize>()
                } else {
                    let Some(i) = checked_index(idx_f, view.len_f64) else {
                        return false;
                    };
                    i
                };
                let v: u32 = if matches!(view.kind, SeqKind::Uint32 | SeqKind::Int32) {
                    view.ptr.cast::<u32>().add(idx_u).read_unaligned()
                } else {
                    f64_to_i32_fast(view.load(idx_u)) as u32
                };
                exec_unpack_bytes4_u32(rp_f64, v, *u8x4_pool.get_unchecked(pool_idx as usize));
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
            NumericOp::LoadTa4AddPack {
                dst,
                ta,
                idx,
                pool_idx,
            } => {
                let idx_f = rget(rp_f64, idx);
                let view = ta_views.get_unchecked(ta as usize);
                let si = if BOUNDS_PROVEN {
                    idx_f.to_int_unchecked::<usize>()
                } else {
                    let Some(i) = checked_index(idx_f, view.len4_f64) else {
                        return false;
                    };
                    i
                };
                let p = pack4_pool.get_unchecked(pool_idx as usize);
                let t = if view.kind == SeqKind::Float32 {
                    pack4_terms_from_f32_ptr(rp_f64, view.ptr.cast::<f32>().add(si), p)
                } else {
                    let l = [
                        view.load(si),
                        view.load(si + 1),
                        view.load(si + 2),
                        view.load(si + 3),
                    ];
                    pack4_terms_from_f64(rp_f64, l, p)
                };
                let sum =
                    (i64::from(t[0]) + i64::from(t[1]) + i64::from(t[2]) + i64::from(t[3])) as f64;
                rset(rp_f64, dst, sum);
            }
            NumericOp::LoadTa4AddPackStore {
                ta_src,
                idx_src,
                ta_dst,
                idx_dst,
                pool_idx,
            } => {
                let src_f = rget(rp_f64, idx_src);
                let dst_f = rget(rp_f64, idx_dst);
                let src_view = ta_views.get_unchecked(ta_src as usize);
                let dst_view = ta_views.get_unchecked(ta_dst as usize);
                let (si, di) = if BOUNDS_PROVEN {
                    (
                        src_f.to_int_unchecked::<usize>(),
                        dst_f.to_int_unchecked::<usize>(),
                    )
                } else {
                    let Some(s) = checked_index(src_f, src_view.len4_f64) else {
                        return false;
                    };
                    let Some(d) = checked_index(dst_f, dst_view.len_f64) else {
                        return false;
                    };
                    (s, d)
                };
                let p = pack4_pool.get_unchecked(pool_idx as usize);
                let t = if src_view.kind == SeqKind::Float32 {
                    pack4_terms_from_f32_ptr(rp_f64, src_view.ptr.cast::<f32>().add(si), p)
                } else {
                    let l = [
                        src_view.load(si),
                        src_view.load(si + 1),
                        src_view.load(si + 2),
                        src_view.load(si + 3),
                    ];
                    pack4_terms_from_f64(rp_f64, l, p)
                };
                if matches!(dst_view.kind, SeqKind::Uint32 | SeqKind::Int32) {
                    let packed = t[0]
                        .wrapping_add(t[1])
                        .wrapping_add(t[2])
                        .wrapping_add(t[3]) as u32;
                    dst_view.ptr.cast::<u32>().add(di).write_unaligned(packed);
                } else {
                    let sum =
                        (i64::from(t[0]) + i64::from(t[1]) + i64::from(t[2]) + i64::from(t[3]))
                            as f64;
                    if !dst_view.store(di, sum) {
                        return false;
                    }
                }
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
                let view = ta_views.get_unchecked(ta as usize);
                let idx_u = if BOUNDS_PROVEN {
                    idx_f.to_int_unchecked::<usize>()
                } else {
                    let Some(i) = checked_index(idx_f, view.len_f64) else {
                        return false;
                    };
                    i
                };
                rset(rp_f64, dst, view.load(idx_u));
            }
            NumericOp::IncLoadTa { dst, ta, idx } => {
                let next_f = rget(rp_f64, idx) + 1.0;
                let view = ta_views.get_unchecked(ta as usize);
                let Some(idx_u) = checked_index(next_f, view.len_f64) else {
                    return false;
                };
                rset(rp_f64, idx, next_f);
                rset(rp_f64, dst, view.load(idx_u));
            }
            NumericOp::IncLoadAdd { dst, acc, ta, idx } => {
                let next_f = rget(rp_f64, idx) + 1.0;
                let view = ta_views.get_unchecked(ta as usize);
                let Some(idx_u) = checked_index(next_f, view.len_f64) else {
                    return false;
                };
                rset(rp_f64, idx, next_f);
                rset(rp_f64, dst, rget(rp_f64, acc) + view.load(idx_u));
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
                let view = ta_views.get_unchecked(ta as usize);
                let idx_u = if BOUNDS_PROVEN {
                    idx_f.to_int_unchecked::<usize>()
                } else {
                    let Some(i) = checked_index(idx_f, view.len_f64) else {
                        return false;
                    };
                    i
                };
                if !view.store(idx_u, rget(rp_f64, val)) {
                    return false;
                }
            }
            NumericOp::StoreMove {
                dst, val, ta, idx, ..
            } => {
                let idx_f = rget(rp_f64, idx);
                let view = ta_views.get_unchecked(ta as usize);
                let idx_u = if BOUNDS_PROVEN {
                    idx_f.to_int_unchecked::<usize>()
                } else {
                    let Some(i) = checked_index(idx_f, view.len_f64) else {
                        return false;
                    };
                    i
                };
                let v = rget(rp_f64, val);
                if !view.store(idx_u, v) {
                    return false;
                }
                rset(rp_f64, dst, v);
            }
            NumericOp::StoreTa4 { ta, idx, pool_idx } => {
                let idx_f = rget(rp_f64, idx);
                let view = ta_views.get_unchecked(ta as usize);
                let idx_u = if BOUNDS_PROVEN {
                    idx_f.to_int_unchecked::<usize>()
                } else {
                    let Some(i) = checked_index(idx_f, view.len4_f64) else {
                        return false;
                    };
                    i
                };
                let [v0, v1, v2, v3] = *u8x4_pool.get_unchecked(pool_idx as usize);
                if view.kind == SeqKind::Float32 {
                    let p = view.ptr.cast::<[f32; 4]>().byte_add(idx_u * 4);
                    p.write_unaligned([
                        rget(rp_f64, v0) as f32,
                        rget(rp_f64, v1) as f32,
                        rget(rp_f64, v2) as f32,
                        rget(rp_f64, v3) as f32,
                    ]);
                } else if !view.store4(
                    idx_u,
                    rget(rp_f64, v0),
                    rget(rp_f64, v1),
                    rget(rp_f64, v2),
                    rget(rp_f64, v3),
                ) {
                    return false;
                }
            }
            NumericOp::Jump { .. }
            | NumericOp::JumpIfNotLt { .. }
            | NumericOp::JumpIfNotLe { .. }
            | NumericOp::JumpIfNotGt { .. }
            | NumericOp::JumpIfNotGe { .. } => unreachable!(),
        }
        true
    }
}

/// Register-resident SSE2 execution for proven-bounds 4-lane streaming IIR/FIR
/// `Dot4x4` loops. Keeps all 4 weights and the 16-scalar 4-channel recurrence
/// state in XMM registers across all `iters` iterations, preserving exact
/// IEEE-754 left-to-right non-FMA arithmetic and exact memory access order
/// (aliasing-safe via raw unaligned reads/writes).
#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(clippy::too_many_lines)]
unsafe fn try_run_streaming_dot4x4(
    plan: &NumericLoop,
    rp_f64: *mut f64,
    ta_views: &[SeqView; MAX_TAS],
    iters: usize,
) -> bool {
    use std::arch::x86_64::{
        _mm_add_pd, _mm_and_pd, _mm_cmple_pd, _mm_cvtepi32_pd, _mm_cvtpd_ps, _mm_cvtps_pd,
        _mm_cvtsi32_si128, _mm_cvtsi128_si64, _mm_cvttpd_epi32, _mm_loadu_ps, _mm_movehl_ps,
        _mm_movelh_ps, _mm_movemask_pd, _mm_mul_pd, _mm_set_pd, _mm_set1_pd, _mm_setzero_si128,
        _mm_srli_si128, _mm_storeh_pd, _mm_storel_pd, _mm_storeu_ps, _mm_unpacklo_epi8,
        _mm_unpacklo_epi16,
    };

    let ops = &*plan.ops;

    let disjoint_dot_state = |dp: &Dot4x4Plan, extra: &[u8]| -> bool {
        if !dp.has_shift || !dp.has_shift2 {
            return false;
        }
        // Require canonical 4-lane recurrence: a0 = curr_src, a1 = prev_src,
        // a2 = prev_out, a3 = prev_prev_out; shift_dst = a3, dst = a2,
        // shift2_dst = a1, shift2_src = a0.
        if dp.dst != dp.a2
            || dp.shift_dst != dp.a3
            || dp.shift2_dst != dp.a1
            || dp.shift2_src != dp.a0
        {
            return false;
        }
        // Verify all 16 state slots are pairwise distinct and disjoint from weights & indices.
        let mut state_mask = 0u64;
        for group in [dp.a0, dp.a1, dp.a2, dp.a3] {
            for r in group {
                let bit = 1u64 << r;
                if state_mask & bit != 0 {
                    return false;
                }
                state_mask |= bit;
            }
        }
        for &r in dp.w.iter().chain(extra.iter()) {
            if (state_mask >> r) & 1 != 0 {
                return false;
            }
        }
        true
    };

    // Shape 1 (Forward 4-lane streaming filter):
    //   [LoadTaUnpackBytes4, Dot4x4(shift+shift2), StoreTa4, Step2]
    if let [
        NumericOp::LoadTaUnpackBytes4 {
            ta: src_ta,
            idx: src_idx,
            offset: 0,
            pool_idx: unpack_idx,
        },
        NumericOp::Dot4x4 { idx: dot_idx },
        NumericOp::StoreTa4 {
            ta: line_ta,
            idx: line_idx,
            pool_idx: store_idx,
        },
        NumericOp::Step2 { r0, imm0, r1, imm1 },
    ] = *ops
    {
        let dp = unsafe { plan.dot4x4_pool.get_unchecked(dot_idx as usize) };
        let unpack_dst = unsafe { *plan.u8x4_pool.get_unchecked(unpack_idx as usize) };
        let store_vals = unsafe { *plan.u8x4_pool.get_unchecked(store_idx as usize) };
        let src_view = unsafe { ta_views.get_unchecked(src_ta as usize) };
        let line_view = unsafe { ta_views.get_unchecked(line_ta as usize) };
        let (src_step, line_step) = if r0 == src_idx && r1 == line_idx {
            (isize::from(imm0), isize::from(imm1))
        } else if r0 == line_idx && r1 == src_idx {
            (isize::from(imm1), isize::from(imm0))
        } else {
            return false;
        };
        if src_idx != line_idx
            && matches!(src_view.kind, SeqKind::Uint32 | SeqKind::Int32)
            && line_view.kind == SeqKind::Float32
            && unpack_dst == dp.a0
            && store_vals == dp.dst
            && disjoint_dot_state(dp, &[src_idx, line_idx])
        {
            unsafe {
                let w0 = _mm_set1_pd(rget(rp_f64, dp.w[0]));
                let w1 = _mm_set1_pd(rget(rp_f64, dp.w[1]));
                let w2 = _mm_set1_pd(rget(rp_f64, dp.w[2]));
                let w3 = _mm_set1_pd(rget(rp_f64, dp.w[3]));

                let mut ps01 = _mm_set_pd(rget(rp_f64, dp.a1[1]), rget(rp_f64, dp.a1[0]));
                let mut ps23 = _mm_set_pd(rget(rp_f64, dp.a1[3]), rget(rp_f64, dp.a1[2]));
                let mut po01 = _mm_set_pd(rget(rp_f64, dp.a2[1]), rget(rp_f64, dp.a2[0]));
                let mut po23 = _mm_set_pd(rget(rp_f64, dp.a2[3]), rget(rp_f64, dp.a2[2]));
                let mut ppo01 = _mm_set_pd(rget(rp_f64, dp.a3[1]), rget(rp_f64, dp.a3[0]));
                let mut ppo23 = _mm_set_pd(rget(rp_f64, dp.a3[3]), rget(rp_f64, dp.a3[2]));
                let mut last_cs01 = _mm_set_pd(rget(rp_f64, dp.a0[1]), rget(rp_f64, dp.a0[0]));
                let mut last_cs23 = _mm_set_pd(rget(rp_f64, dp.a0[3]), rget(rp_f64, dp.a0[2]));

                let src_i0 = rget(rp_f64, src_idx).to_int_unchecked::<usize>();
                let line_i0 = rget(rp_f64, line_idx).to_int_unchecked::<usize>();
                let mut sp = src_view.ptr.cast::<u32>().add(src_i0);
                let mut lp = line_view.ptr.cast::<f32>().add(line_i0);
                let zero = _mm_setzero_si128();

                for _ in 0..iters {
                    let px = sp.read_unaligned();
                    let x = _mm_cvtsi32_si128(px as i32);
                    let x16 = _mm_unpacklo_epi8(x, zero);
                    let x32 = _mm_unpacklo_epi16(x16, zero);
                    last_cs01 = _mm_cvtepi32_pd(x32);
                    last_cs23 = _mm_cvtepi32_pd(_mm_srli_si128::<8>(x32));

                    let n01 = _mm_add_pd(
                        _mm_add_pd(
                            _mm_add_pd(_mm_mul_pd(last_cs01, w0), _mm_mul_pd(ps01, w1)),
                            _mm_mul_pd(po01, w2),
                        ),
                        _mm_mul_pd(ppo01, w3),
                    );
                    let n23 = _mm_add_pd(
                        _mm_add_pd(
                            _mm_add_pd(_mm_mul_pd(last_cs23, w0), _mm_mul_pd(ps23, w1)),
                            _mm_mul_pd(po23, w2),
                        ),
                        _mm_mul_pd(ppo23, w3),
                    );

                    ppo01 = po01;
                    ppo23 = po23;
                    po01 = n01;
                    po23 = n23;
                    ps01 = last_cs01;
                    ps23 = last_cs23;

                    let f01 = _mm_cvtpd_ps(po01);
                    let f23 = _mm_cvtpd_ps(po23);
                    _mm_storeu_ps(lp, _mm_movelh_ps(f01, f23));

                    sp = sp.wrapping_offset(src_step);
                    lp = lp.wrapping_offset(line_step);
                }

                _mm_storel_pd(rp_f64.add(dp.a0[0] as usize), last_cs01);
                _mm_storeh_pd(rp_f64.add(dp.a0[1] as usize), last_cs01);
                _mm_storel_pd(rp_f64.add(dp.a0[2] as usize), last_cs23);
                _mm_storeh_pd(rp_f64.add(dp.a0[3] as usize), last_cs23);

                _mm_storel_pd(rp_f64.add(dp.a1[0] as usize), ps01);
                _mm_storeh_pd(rp_f64.add(dp.a1[1] as usize), ps01);
                _mm_storel_pd(rp_f64.add(dp.a1[2] as usize), ps23);
                _mm_storeh_pd(rp_f64.add(dp.a1[3] as usize), ps23);

                _mm_storel_pd(rp_f64.add(dp.a2[0] as usize), po01);
                _mm_storeh_pd(rp_f64.add(dp.a2[1] as usize), po01);
                _mm_storel_pd(rp_f64.add(dp.a2[2] as usize), po23);
                _mm_storeh_pd(rp_f64.add(dp.a2[3] as usize), po23);

                _mm_storel_pd(rp_f64.add(dp.a3[0] as usize), ppo01);
                _mm_storeh_pd(rp_f64.add(dp.a3[1] as usize), ppo01);
                _mm_storel_pd(rp_f64.add(dp.a3[2] as usize), ppo23);
                _mm_storeh_pd(rp_f64.add(dp.a3[3] as usize), ppo23);

                rset(
                    rp_f64,
                    src_idx,
                    rget(rp_f64, src_idx) + (src_step as f64) * (iters as f64),
                );
                rset(
                    rp_f64,
                    line_idx,
                    rget(rp_f64, line_idx) + (line_step as f64) * (iters as f64),
                );
                return true;
            }
        }
    }

    // Shape 2 (Reverse 4-lane streaming filter + accumulate-pack-store):
    //   [Dot4x4(shift+shift2), LoadTaUnpackBytes4, LoadTa4AddPackStore, Step2, Sub/Add/AddI16]
    if let [
        NumericOp::Dot4x4 { idx: dot_idx },
        NumericOp::LoadTaUnpackBytes4 {
            ta: src_ta,
            idx: src_idx,
            offset: 0,
            pool_idx: unpack_idx,
        },
        NumericOp::LoadTa4AddPackStore {
            ta_src: line_ta,
            idx_src: line_idx,
            ta_dst: out_ta,
            idx_dst: out_idx,
            pool_idx: pack_idx,
        },
        NumericOp::Step2 { r0, imm0, r1, imm1 },
        out_step_op,
    ] = *ops
    {
        let dp = unsafe { plan.dot4x4_pool.get_unchecked(dot_idx as usize) };
        let unpack_dst = unsafe { *plan.u8x4_pool.get_unchecked(unpack_idx as usize) };
        let pack = unsafe { plan.pack4_pool.get_unchecked(pack_idx as usize) };
        let src_view = unsafe { ta_views.get_unchecked(src_ta as usize) };
        let line_view = unsafe { ta_views.get_unchecked(line_ta as usize) };
        let out_view = unsafe { ta_views.get_unchecked(out_ta as usize) };
        let (src_step, line_step) = if r0 == src_idx && r1 == line_idx {
            (isize::from(imm0), isize::from(imm1))
        } else if r0 == line_idx && r1 == src_idx {
            (isize::from(imm1), isize::from(imm0))
        } else {
            return false;
        };
        let out_step: Option<(isize, Option<u8>)> = match out_step_op {
            NumericOp::Sub { dst, a, b } if dst == out_idx && a == out_idx && b != out_idx => {
                let sv = unsafe { rget(rp_f64, b) };
                Some((-(unsafe { sv.to_int_unchecked::<isize>() }), Some(b)))
            }
            NumericOp::Add { dst, a, b } if dst == out_idx && a == out_idx && b != out_idx => {
                let sv = unsafe { rget(rp_f64, b) };
                Some((unsafe { sv.to_int_unchecked::<isize>() }, Some(b)))
            }
            NumericOp::Add { dst, a, b } if dst == out_idx && b == out_idx && a != out_idx => {
                let sv = unsafe { rget(rp_f64, a) };
                Some((unsafe { sv.to_int_unchecked::<isize>() }, Some(a)))
            }
            NumericOp::AddI16 { dst, src, imm } if dst == out_idx && src == out_idx => {
                Some((isize::from(imm), None))
            }
            _ => None,
        };
        if let Some((out_step_i, step_reg)) = out_step {
            let extra_arr = [src_idx, line_idx, out_idx, step_reg.unwrap_or(src_idx)];
            let extra_slice = if step_reg.is_some() {
                &extra_arr[..4]
            } else {
                &extra_arr[..3]
            };
            if src_idx != line_idx
                && src_idx != out_idx
                && line_idx != out_idx
                && step_reg != Some(src_idx)
                && step_reg != Some(line_idx)
                && matches!(src_view.kind, SeqKind::Uint32 | SeqKind::Int32)
                && line_view.kind == SeqKind::Float32
                && matches!(out_view.kind, SeqKind::Uint32 | SeqKind::Int32)
                && unpack_dst == dp.a0
                && pack.addend == dp.dst
                && disjoint_dot_state(dp, extra_slice)
            {
                unsafe {
                    let w0 = _mm_set1_pd(rget(rp_f64, dp.w[0]));
                    let w1 = _mm_set1_pd(rget(rp_f64, dp.w[1]));
                    let w2 = _mm_set1_pd(rget(rp_f64, dp.w[2]));
                    let w3 = _mm_set1_pd(rget(rp_f64, dp.w[3]));

                    let mut cs01 = _mm_set_pd(rget(rp_f64, dp.a0[1]), rget(rp_f64, dp.a0[0]));
                    let mut cs23 = _mm_set_pd(rget(rp_f64, dp.a0[3]), rget(rp_f64, dp.a0[2]));
                    let mut ps01 = _mm_set_pd(rget(rp_f64, dp.a1[1]), rget(rp_f64, dp.a1[0]));
                    let mut ps23 = _mm_set_pd(rget(rp_f64, dp.a1[3]), rget(rp_f64, dp.a1[2]));
                    let mut po01 = _mm_set_pd(rget(rp_f64, dp.a2[1]), rget(rp_f64, dp.a2[0]));
                    let mut po23 = _mm_set_pd(rget(rp_f64, dp.a2[3]), rget(rp_f64, dp.a2[2]));
                    let mut ppo01 = _mm_set_pd(rget(rp_f64, dp.a3[1]), rget(rp_f64, dp.a3[0]));
                    let mut ppo23 = _mm_set_pd(rget(rp_f64, dp.a3[3]), rget(rp_f64, dp.a3[2]));

                    let src_i0 = rget(rp_f64, src_idx).to_int_unchecked::<usize>();
                    let line_i0 = rget(rp_f64, line_idx).to_int_unchecked::<usize>();
                    let out_i0 = rget(rp_f64, out_idx).to_int_unchecked::<usize>();
                    let mut sp = src_view.ptr.cast::<u32>().add(src_i0);
                    let mut lp = line_view.ptr.cast::<f32>().add(line_i0);
                    let mut op_ptr = out_view.ptr.cast::<u32>().add(out_i0);

                    let zero = _mm_setzero_si128();
                    let abs_mask = _mm_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
                    let lim = _mm_set1_pd(2_147_483_647.0);
                    let sh0 = u32::from(pack.shift[0]);
                    let sh1 = u32::from(pack.shift[1]);
                    let sh2 = u32::from(pack.shift[2]);
                    let sh3 = u32::from(pack.shift[3]);

                    for _ in 0..iters {
                        let n01 = _mm_add_pd(
                            _mm_add_pd(
                                _mm_add_pd(_mm_mul_pd(cs01, w0), _mm_mul_pd(ps01, w1)),
                                _mm_mul_pd(po01, w2),
                            ),
                            _mm_mul_pd(ppo01, w3),
                        );
                        let n23 = _mm_add_pd(
                            _mm_add_pd(
                                _mm_add_pd(_mm_mul_pd(cs23, w0), _mm_mul_pd(ps23, w1)),
                                _mm_mul_pd(po23, w2),
                            ),
                            _mm_mul_pd(ppo23, w3),
                        );

                        ppo01 = po01;
                        ppo23 = po23;
                        po01 = n01;
                        po23 = n23;
                        ps01 = cs01;
                        ps23 = cs23;

                        let px = sp.read_unaligned();
                        let x = _mm_cvtsi32_si128(px as i32);
                        let x16 = _mm_unpacklo_epi8(x, zero);
                        let x32 = _mm_unpacklo_epi16(x16, zero);
                        cs01 = _mm_cvtepi32_pd(x32);
                        cs23 = _mm_cvtepi32_pd(_mm_srli_si128::<8>(x32));

                        let vf = _mm_loadu_ps(lp);
                        let l01 = _mm_cvtps_pd(vf);
                        let l23 = _mm_cvtps_pd(_mm_movehl_ps(vf, vf));
                        let s01 = _mm_add_pd(l01, po01);
                        let s23 = _mm_add_pd(l23, po23);
                        let ok = _mm_and_pd(
                            _mm_cmple_pd(_mm_and_pd(s01, abs_mask), lim),
                            _mm_cmple_pd(_mm_and_pd(s23, abs_mask), lim),
                        );
                        let packed: u32 = if _mm_movemask_pd(ok) == 0b11 {
                            let i01 = _mm_cvtsi128_si64(_mm_cvttpd_epi32(s01)) as u64;
                            let i23 = _mm_cvtsi128_si64(_mm_cvttpd_epi32(s23)) as u64;
                            let t0 = (i01 as i32).wrapping_shl(sh0);
                            let t1 = ((i01 >> 32) as i32).wrapping_shl(sh1);
                            let t2 = (i23 as i32).wrapping_shl(sh2);
                            let t3 = ((i23 >> 32) as i32).wrapping_shl(sh3);
                            t0.wrapping_add(t1).wrapping_add(t2).wrapping_add(t3) as u32
                        } else {
                            let mut a01 = [0.0_f64; 2];
                            let mut a23 = [0.0_f64; 2];
                            _mm_storel_pd(a01.as_mut_ptr(), s01);
                            _mm_storeh_pd(a01.as_mut_ptr().add(1), s01);
                            _mm_storel_pd(a23.as_mut_ptr(), s23);
                            _mm_storeh_pd(a23.as_mut_ptr().add(1), s23);
                            let t0 = f64_to_i32_fast(a01[0]).wrapping_shl(sh0);
                            let t1 = f64_to_i32_fast(a01[1]).wrapping_shl(sh1);
                            let t2 = f64_to_i32_fast(a23[0]).wrapping_shl(sh2);
                            let t3 = f64_to_i32_fast(a23[1]).wrapping_shl(sh3);
                            t0.wrapping_add(t1).wrapping_add(t2).wrapping_add(t3) as u32
                        };
                        op_ptr.write_unaligned(packed);

                        sp = sp.wrapping_offset(src_step);
                        lp = lp.wrapping_offset(line_step);
                        op_ptr = op_ptr.wrapping_offset(out_step_i);
                    }

                    _mm_storel_pd(rp_f64.add(dp.a0[0] as usize), cs01);
                    _mm_storeh_pd(rp_f64.add(dp.a0[1] as usize), cs01);
                    _mm_storel_pd(rp_f64.add(dp.a0[2] as usize), cs23);
                    _mm_storeh_pd(rp_f64.add(dp.a0[3] as usize), cs23);

                    _mm_storel_pd(rp_f64.add(dp.a1[0] as usize), ps01);
                    _mm_storeh_pd(rp_f64.add(dp.a1[1] as usize), ps01);
                    _mm_storel_pd(rp_f64.add(dp.a1[2] as usize), ps23);
                    _mm_storeh_pd(rp_f64.add(dp.a1[3] as usize), ps23);

                    _mm_storel_pd(rp_f64.add(dp.a2[0] as usize), po01);
                    _mm_storeh_pd(rp_f64.add(dp.a2[1] as usize), po01);
                    _mm_storel_pd(rp_f64.add(dp.a2[2] as usize), po23);
                    _mm_storeh_pd(rp_f64.add(dp.a2[3] as usize), po23);

                    _mm_storel_pd(rp_f64.add(dp.a3[0] as usize), ppo01);
                    _mm_storeh_pd(rp_f64.add(dp.a3[1] as usize), ppo01);
                    _mm_storel_pd(rp_f64.add(dp.a3[2] as usize), ppo23);
                    _mm_storeh_pd(rp_f64.add(dp.a3[3] as usize), ppo23);

                    rset(
                        rp_f64,
                        src_idx,
                        rget(rp_f64, src_idx) + (src_step as f64) * (iters as f64),
                    );
                    rset(
                        rp_f64,
                        line_idx,
                        rget(rp_f64, line_idx) + (line_step as f64) * (iters as f64),
                    );
                    rset(
                        rp_f64,
                        out_idx,
                        rget(rp_f64, out_idx) + (out_step_i as f64) * (iters as f64),
                    );
                    return true;
                }
            }
        }
    }

    false
}

/// Portable register-resident fallback for non-`x86_64` targets (`aarch64`, `wasm32`, etc.).
#[cfg(not(target_arch = "x86_64"))]
#[inline]
#[allow(clippy::too_many_lines)]
unsafe fn try_run_streaming_dot4x4(
    plan: &NumericLoop,
    rp_f64: *mut f64,
    ta_views: &[SeqView; MAX_TAS],
    iters: usize,
) -> bool {
    let ops = &*plan.ops;
    let disjoint_dot_state = |dp: &Dot4x4Plan, extra: &[u8]| -> bool {
        if !dp.has_shift || !dp.has_shift2 {
            return false;
        }
        if dp.dst != dp.a2
            || dp.shift_dst != dp.a3
            || dp.shift2_dst != dp.a1
            || dp.shift2_src != dp.a0
        {
            return false;
        }
        let mut state_mask = 0u64;
        for group in [dp.a0, dp.a1, dp.a2, dp.a3] {
            for r in group {
                let bit = 1u64 << r;
                if state_mask & bit != 0 {
                    return false;
                }
                state_mask |= bit;
            }
        }
        for &r in dp.w.iter().chain(extra.iter()) {
            if (state_mask >> r) & 1 != 0 {
                return false;
            }
        }
        true
    };

    if let [
        NumericOp::LoadTaUnpackBytes4 {
            ta: src_ta,
            idx: src_idx,
            offset: 0,
            pool_idx: unpack_idx,
        },
        NumericOp::Dot4x4 { idx: dot_idx },
        NumericOp::StoreTa4 {
            ta: line_ta,
            idx: line_idx,
            pool_idx: store_idx,
        },
        NumericOp::Step2 { r0, imm0, r1, imm1 },
    ] = *ops
    {
        let dp = unsafe { plan.dot4x4_pool.get_unchecked(dot_idx as usize) };
        let unpack_dst = unsafe { *plan.u8x4_pool.get_unchecked(unpack_idx as usize) };
        let store_vals = unsafe { *plan.u8x4_pool.get_unchecked(store_idx as usize) };
        let src_view = unsafe { ta_views.get_unchecked(src_ta as usize) };
        let line_view = unsafe { ta_views.get_unchecked(line_ta as usize) };
        let (src_step, line_step) = if r0 == src_idx && r1 == line_idx {
            (isize::from(imm0), isize::from(imm1))
        } else if r0 == line_idx && r1 == src_idx {
            (isize::from(imm1), isize::from(imm0))
        } else {
            return false;
        };
        if src_idx != line_idx
            && matches!(src_view.kind, SeqKind::Uint32 | SeqKind::Int32)
            && line_view.kind == SeqKind::Float32
            && unpack_dst == dp.a0
            && store_vals == dp.dst
            && disjoint_dot_state(dp, &[src_idx, line_idx])
        {
            unsafe {
                let w = [
                    rget(rp_f64, dp.w[0]),
                    rget(rp_f64, dp.w[1]),
                    rget(rp_f64, dp.w[2]),
                    rget(rp_f64, dp.w[3]),
                ];
                let mut cs = [
                    rget(rp_f64, dp.a0[0]),
                    rget(rp_f64, dp.a0[1]),
                    rget(rp_f64, dp.a0[2]),
                    rget(rp_f64, dp.a0[3]),
                ];
                let mut ps = [
                    rget(rp_f64, dp.a1[0]),
                    rget(rp_f64, dp.a1[1]),
                    rget(rp_f64, dp.a1[2]),
                    rget(rp_f64, dp.a1[3]),
                ];
                let mut po = [
                    rget(rp_f64, dp.a2[0]),
                    rget(rp_f64, dp.a2[1]),
                    rget(rp_f64, dp.a2[2]),
                    rget(rp_f64, dp.a2[3]),
                ];
                let mut ppo = [
                    rget(rp_f64, dp.a3[0]),
                    rget(rp_f64, dp.a3[1]),
                    rget(rp_f64, dp.a3[2]),
                    rget(rp_f64, dp.a3[3]),
                ];
                let src_i0 = rget(rp_f64, src_idx).to_int_unchecked::<usize>();
                let line_i0 = rget(rp_f64, line_idx).to_int_unchecked::<usize>();
                let mut sp = src_view.ptr.cast::<u32>().add(src_i0);
                let mut lp = line_view.ptr.cast::<f32>().add(line_i0);

                for _ in 0..iters {
                    let px = sp.read_unaligned();
                    cs = [
                        f64::from(px & 0xff),
                        f64::from((px >> 8) & 0xff),
                        f64::from((px >> 16) & 0xff),
                        f64::from(px >> 24),
                    ];
                    let mut n = [0.0_f64; 4];
                    for lane in 0..4 {
                        n[lane] = (((cs[lane] * w[0]) + (ps[lane] * w[1])) + (po[lane] * w[2]))
                            + (ppo[lane] * w[3]);
                    }
                    ppo = po;
                    po = n;
                    ps = cs;
                    lp.cast::<[f32; 4]>().write_unaligned([
                        po[0] as f32,
                        po[1] as f32,
                        po[2] as f32,
                        po[3] as f32,
                    ]);
                    sp = sp.wrapping_offset(src_step);
                    lp = lp.wrapping_offset(line_step);
                }

                for lane in 0..4 {
                    rset(rp_f64, dp.a0[lane], cs[lane]);
                    rset(rp_f64, dp.a1[lane], ps[lane]);
                    rset(rp_f64, dp.a2[lane], po[lane]);
                    rset(rp_f64, dp.a3[lane], ppo[lane]);
                }
                rset(
                    rp_f64,
                    src_idx,
                    rget(rp_f64, src_idx) + (src_step as f64) * (iters as f64),
                );
                rset(
                    rp_f64,
                    line_idx,
                    rget(rp_f64, line_idx) + (line_step as f64) * (iters as f64),
                );
                return true;
            }
        }
    }

    if let [
        NumericOp::Dot4x4 { idx: dot_idx },
        NumericOp::LoadTaUnpackBytes4 {
            ta: src_ta,
            idx: src_idx,
            offset: 0,
            pool_idx: unpack_idx,
        },
        NumericOp::LoadTa4AddPackStore {
            ta_src: line_ta,
            idx_src: line_idx,
            ta_dst: out_ta,
            idx_dst: out_idx,
            pool_idx: pack_idx,
        },
        NumericOp::Step2 { r0, imm0, r1, imm1 },
        out_step_op,
    ] = *ops
    {
        let dp = unsafe { plan.dot4x4_pool.get_unchecked(dot_idx as usize) };
        let unpack_dst = unsafe { *plan.u8x4_pool.get_unchecked(unpack_idx as usize) };
        let pack = unsafe { plan.pack4_pool.get_unchecked(pack_idx as usize) };
        let src_view = unsafe { ta_views.get_unchecked(src_ta as usize) };
        let line_view = unsafe { ta_views.get_unchecked(line_ta as usize) };
        let out_view = unsafe { ta_views.get_unchecked(out_ta as usize) };
        let (src_step, line_step) = if r0 == src_idx && r1 == line_idx {
            (isize::from(imm0), isize::from(imm1))
        } else if r0 == line_idx && r1 == src_idx {
            (isize::from(imm1), isize::from(imm0))
        } else {
            return false;
        };
        let out_step: Option<(isize, Option<u8>)> = match out_step_op {
            NumericOp::Sub { dst, a, b } if dst == out_idx && a == out_idx && b != out_idx => {
                let sv = unsafe { rget(rp_f64, b) };
                Some((-(unsafe { sv.to_int_unchecked::<isize>() }), Some(b)))
            }
            NumericOp::Add { dst, a, b } if dst == out_idx && a == out_idx && b != out_idx => {
                let sv = unsafe { rget(rp_f64, b) };
                Some((unsafe { sv.to_int_unchecked::<isize>() }, Some(b)))
            }
            NumericOp::Add { dst, a, b } if dst == out_idx && b == out_idx && a != out_idx => {
                let sv = unsafe { rget(rp_f64, a) };
                Some((unsafe { sv.to_int_unchecked::<isize>() }, Some(a)))
            }
            NumericOp::AddI16 { dst, src, imm } if dst == out_idx && src == out_idx => {
                Some((isize::from(imm), None))
            }
            _ => None,
        };
        if let Some((out_step_i, step_reg)) = out_step {
            let extra_arr = [src_idx, line_idx, out_idx, step_reg.unwrap_or(src_idx)];
            let extra_slice = if step_reg.is_some() {
                &extra_arr[..4]
            } else {
                &extra_arr[..3]
            };
            if src_idx != line_idx
                && src_idx != out_idx
                && line_idx != out_idx
                && step_reg != Some(src_idx)
                && step_reg != Some(line_idx)
                && matches!(src_view.kind, SeqKind::Uint32 | SeqKind::Int32)
                && line_view.kind == SeqKind::Float32
                && matches!(out_view.kind, SeqKind::Uint32 | SeqKind::Int32)
                && unpack_dst == dp.a0
                && pack.addend == dp.dst
                && disjoint_dot_state(dp, extra_slice)
            {
                unsafe {
                    let w = [
                        rget(rp_f64, dp.w[0]),
                        rget(rp_f64, dp.w[1]),
                        rget(rp_f64, dp.w[2]),
                        rget(rp_f64, dp.w[3]),
                    ];
                    let mut cs = [
                        rget(rp_f64, dp.a0[0]),
                        rget(rp_f64, dp.a0[1]),
                        rget(rp_f64, dp.a0[2]),
                        rget(rp_f64, dp.a0[3]),
                    ];
                    let mut ps = [
                        rget(rp_f64, dp.a1[0]),
                        rget(rp_f64, dp.a1[1]),
                        rget(rp_f64, dp.a1[2]),
                        rget(rp_f64, dp.a1[3]),
                    ];
                    let mut po = [
                        rget(rp_f64, dp.a2[0]),
                        rget(rp_f64, dp.a2[1]),
                        rget(rp_f64, dp.a2[2]),
                        rget(rp_f64, dp.a2[3]),
                    ];
                    let mut ppo = [
                        rget(rp_f64, dp.a3[0]),
                        rget(rp_f64, dp.a3[1]),
                        rget(rp_f64, dp.a3[2]),
                        rget(rp_f64, dp.a3[3]),
                    ];
                    let src_i0 = rget(rp_f64, src_idx).to_int_unchecked::<usize>();
                    let line_i0 = rget(rp_f64, line_idx).to_int_unchecked::<usize>();
                    let out_i0 = rget(rp_f64, out_idx).to_int_unchecked::<usize>();
                    let mut sp = src_view.ptr.cast::<u32>().add(src_i0);
                    let mut lp = line_view.ptr.cast::<f32>().add(line_i0);
                    let mut op_ptr = out_view.ptr.cast::<u32>().add(out_i0);
                    let sh = [
                        u32::from(pack.shift[0]),
                        u32::from(pack.shift[1]),
                        u32::from(pack.shift[2]),
                        u32::from(pack.shift[3]),
                    ];

                    for _ in 0..iters {
                        let mut n = [0.0_f64; 4];
                        for lane in 0..4 {
                            n[lane] = (((cs[lane] * w[0]) + (ps[lane] * w[1])) + (po[lane] * w[2]))
                                + (ppo[lane] * w[3]);
                        }
                        ppo = po;
                        po = n;
                        ps = cs;
                        let px = sp.read_unaligned();
                        cs = [
                            f64::from(px & 0xff),
                            f64::from((px >> 8) & 0xff),
                            f64::from((px >> 16) & 0xff),
                            f64::from(px >> 24),
                        ];
                        let [f0, f1, f2, f3] = lp.cast::<[f32; 4]>().read_unaligned();
                        let t0 = f64_to_i32_fast(f64::from(f0) + po[0]).wrapping_shl(sh[0]);
                        let t1 = f64_to_i32_fast(f64::from(f1) + po[1]).wrapping_shl(sh[1]);
                        let t2 = f64_to_i32_fast(f64::from(f2) + po[2]).wrapping_shl(sh[2]);
                        let t3 = f64_to_i32_fast(f64::from(f3) + po[3]).wrapping_shl(sh[3]);
                        let packed = t0.wrapping_add(t1).wrapping_add(t2).wrapping_add(t3) as u32;
                        op_ptr.write_unaligned(packed);
                        sp = sp.wrapping_offset(src_step);
                        lp = lp.wrapping_offset(line_step);
                        op_ptr = op_ptr.wrapping_offset(out_step_i);
                    }

                    for lane in 0..4 {
                        rset(rp_f64, dp.a0[lane], cs[lane]);
                        rset(rp_f64, dp.a1[lane], ps[lane]);
                        rset(rp_f64, dp.a2[lane], po[lane]);
                        rset(rp_f64, dp.a3[lane], ppo[lane]);
                    }
                    rset(
                        rp_f64,
                        src_idx,
                        rget(rp_f64, src_idx) + (src_step as f64) * (iters as f64),
                    );
                    rset(
                        rp_f64,
                        line_idx,
                        rget(rp_f64, line_idx) + (line_step as f64) * (iters as f64),
                    );
                    rset(
                        rp_f64,
                        out_idx,
                        rget(rp_f64, out_idx) + (out_step_i as f64) * (iters as f64),
                    );
                    return true;
                }
            }
        }
    }

    false
}

/// Out-of-line straight-line execution for general `TypedArray` / mixed loops
/// when every array access was statically proven in-bounds at loop entry.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_proven_straight_line(
    plan: &NumericLoop,
    rp_f64: *mut f64,
    binding_vals: &[f64; MAX_BINDINGS],
    ta_views: &[SeqView; MAX_TAS],
    stack: &mut [JsValue],
    rp: usize,
    loop_iter: &mut u64,
    iters: usize,
) -> usize {
    let c_slot = plan.counter_slot;
    let c_step = match plan.cond {
        LoopCond::IncLt | LoopCond::IncLe => 1.0,
        LoopCond::DecGt | LoopCond::DecGe => -1.0,
    };

    if !plan.counter_read_in_body
        && !plan.dot4x4_pool.is_empty()
        && unsafe { try_run_streaming_dot4x4(plan, rp_f64, ta_views, iters) }
    {
        unsafe {
            rset(
                rp_f64,
                c_slot,
                rget(rp_f64, c_slot) + c_step * (iters as f64),
            );
        }
        *loop_iter = loop_iter.wrapping_add(iters as u64);
        if plan.exit_written_mask != 0 {
            flush_registers(plan, rp_f64, stack, rp, plan.exit_written_mask, 0);
        }
        return plan.exit_pc as usize;
    }

    let ops = &*plan.ops;
    let consts = &*plan.const_pool;
    let i32s = &*plan.i32_pool;
    let move_pool = &*plan.move_pool;
    let dot4_pool = &*plan.dot4_pool;
    let u8x4_pool = &*plan.u8x4_pool;
    let dot4x4_pool = &*plan.dot4x4_pool;
    let pack4_pool = &*plan.pack4_pool;

    if plan.counter_read_in_body {
        for _ in 0..iters {
            for &op in ops {
                let _ = unsafe {
                    exec_non_branch_op::<true>(
                        op,
                        rp_f64,
                        consts,
                        i32s,
                        move_pool,
                        dot4_pool,
                        u8x4_pool,
                        dot4x4_pool,
                        pack4_pool,
                        binding_vals,
                        ta_views,
                    )
                };
            }
            unsafe {
                rset(rp_f64, c_slot, rget(rp_f64, c_slot) + c_step);
            }
        }
    } else {
        for _ in 0..iters {
            for &op in ops {
                let _ = unsafe {
                    exec_non_branch_op::<true>(
                        op,
                        rp_f64,
                        consts,
                        i32s,
                        move_pool,
                        dot4_pool,
                        u8x4_pool,
                        dot4x4_pool,
                        pack4_pool,
                        binding_vals,
                        ta_views,
                    )
                };
            }
        }
        unsafe {
            rset(
                rp_f64,
                c_slot,
                rget(rp_f64, c_slot) + c_step * (iters as f64),
            );
        }
    }

    *loop_iter = loop_iter.wrapping_add(iters as u64);
    if plan.exit_written_mask != 0 {
        flush_registers(plan, rp_f64, stack, rp, plan.exit_written_mask, 0);
    }
    plan.exit_pc as usize
}

/// Out-of-line straight-line execution for general `TypedArray` / mixed loops
/// with per-access bounds and promotion bailout checks.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_general_straight_line(
    plan: &NumericLoop,
    rp_f64: *mut f64,
    binding_vals: &[f64; MAX_BINDINGS],
    ta_views: &[SeqView; MAX_TAS],
    stack: &mut [JsValue],
    rp: usize,
    loop_iter: &mut u64,
    max_loop_iter: u64,
    chunk_limit: usize,
) -> usize {
    let ops = &*plan.ops;
    let consts = &*plan.const_pool;
    let i32s = &*plan.i32_pool;
    let move_pool = &*plan.move_pool;
    let dot4_pool = &*plan.dot4_pool;
    let u8x4_pool = &*plan.u8x4_pool;
    let dot4x4_pool = &*plan.dot4x4_pool;
    let pack4_pool = &*plan.pack4_pool;
    let c_slot = plan.counter_slot;
    let l_slot = plan.limit_slot;
    let limit_is_binding = plan.limit_is_binding;
    let bound_limit = if limit_is_binding {
        binding_vals[l_slot as usize]
    } else {
        0.0
    };
    let cond = plan.cond;
    let mut iters_completed: usize = 0;

    loop {
        for (op_idx, &op) in ops.iter().enumerate() {
            if !unsafe {
                exec_non_branch_op::<false>(
                    op,
                    rp_f64,
                    consts,
                    i32s,
                    move_pool,
                    dot4_pool,
                    u8x4_pool,
                    dot4x4_pool,
                    pack4_pool,
                    binding_vals,
                    ta_views,
                )
            } {
                flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                return plan.orig_pcs[op_idx] as usize;
            }
        }

        if *loop_iter > max_loop_iter {
            flush_registers(
                plan,
                rp_f64,
                stack,
                rp,
                plan.written_mask,
                plan.taken_at_end,
            );
            return plan.backedge_pc as usize;
        }
        *loop_iter = loop_iter.wrapping_add(1);
        iters_completed += 1;

        let limit_val = if limit_is_binding {
            bound_limit
        } else {
            unsafe { rget(rp_f64, l_slot) }
        };
        let keep_going = unsafe {
            match cond {
                LoopCond::IncLt => {
                    let next = rget(rp_f64, c_slot) + 1.0;
                    rset(rp_f64, c_slot, next);
                    next < limit_val
                }
                LoopCond::IncLe => {
                    let next = rget(rp_f64, c_slot) + 1.0;
                    rset(rp_f64, c_slot, next);
                    next <= limit_val
                }
                LoopCond::DecGt => {
                    let next = rget(rp_f64, c_slot) - 1.0;
                    rset(rp_f64, c_slot, next);
                    next > limit_val
                }
                LoopCond::DecGe => {
                    let next = rget(rp_f64, c_slot) - 1.0;
                    rset(rp_f64, c_slot, next);
                    next >= limit_val
                }
            }
        };

        if !keep_going {
            if plan.exit_written_mask != 0 {
                flush_registers(plan, rp_f64, stack, rp, plan.exit_written_mask, 0);
            }
            return plan.exit_pc as usize;
        }

        if iters_completed >= chunk_limit {
            flush_registers(
                plan,
                rp_f64,
                stack,
                rp,
                plan.written_mask,
                plan.taken_at_end,
            );
            return plan.body_start as usize;
        }
    }
}

/// Validates at loop entry that every affine array access in `checks` stays
/// strictly within `[0, view.len)` with exact integer indices across all `iters`
/// remaining iterations, returning `Some(iters)` when proven safe.
#[inline]
unsafe fn try_prove_bounds(
    plan: &NumericLoop,
    checks: &[BoundsCheckPlan],
    rp_f64: *mut f64,
    binding_vals: &[f64; MAX_BINDINGS],
    ta_views: &[SeqView; MAX_TAS],
    loop_iter: u64,
    max_loop_iter: u64,
    chunk_limit: usize,
) -> Option<usize> {
    const SAFE_BOUND_F64: f64 = 1_125_899_906_842_624.0; // 2^50
    let c_f = unsafe { rget(rp_f64, plan.counter_slot) };
    let l_f = if plan.limit_is_binding {
        binding_vals[plan.limit_slot as usize]
    } else {
        unsafe { rget(rp_f64, plan.limit_slot) }
    };
    if !(c_f.abs() <= SAFE_BOUND_F64 && l_f.abs() <= SAFE_BOUND_F64) {
        return None;
    }
    let c = unsafe { c_f.to_int_unchecked::<i64>() };
    let l = unsafe { l_f.to_int_unchecked::<i64>() };
    if (c as f64) != c_f || (l as f64) != l_f {
        return None;
    }

    let raw_iters: i64 = match plan.cond {
        LoopCond::IncLt => {
            if c < l {
                l - c
            } else {
                1
            }
        }
        LoopCond::IncLe => {
            if c <= l {
                l - c + 1
            } else {
                1
            }
        }
        LoopCond::DecGt => {
            if c > l {
                c - l
            } else {
                1
            }
        }
        LoopCond::DecGe => {
            if c >= l {
                c - l + 1
            } else {
                1
            }
        }
    };
    let iters = usize::try_from(raw_iters).ok()?;
    if iters == 0 || iters > chunk_limit {
        return None;
    }
    let iters_u64 = iters as u64;
    if loop_iter > max_loop_iter || (max_loop_iter - loop_iter) < (iters_u64 - 1) {
        return None;
    }

    let iters_i128 = iters as i128;
    for check in checks {
        let idx_f = unsafe { rget(rp_f64, check.idx_slot) };
        if !(idx_f.abs() <= SAFE_BOUND_F64) {
            return None;
        }
        let idx0 = unsafe { idx_f.to_int_unchecked::<i64>() };
        if (idx0 as f64) != idx_f {
            return None;
        }
        let step: i64 = match check.step {
            IndexStep::Const(imm) => i64::from(imm),
            IndexStep::RegPos(r) => {
                let sf = unsafe { rget(rp_f64, r) };
                if !(sf.abs() <= SAFE_BOUND_F64) {
                    return None;
                }
                let si = unsafe { sf.to_int_unchecked::<i64>() };
                if (si as f64) != sf {
                    return None;
                }
                si
            }
            IndexStep::RegNeg(r) => {
                let sf = unsafe { rget(rp_f64, r) };
                if !(sf.abs() <= SAFE_BOUND_F64) {
                    return None;
                }
                let si = unsafe { sf.to_int_unchecked::<i64>() };
                if (si as f64) != sf {
                    return None;
                }
                -si
            }
        };
        let step_i128 = i128::from(step);
        let idx0_i128 = i128::from(idx0);
        // Ensure intermediate and post-loop f64 index values stay exact integers (< 2^52).
        if idx0_i128.abs() + iters_i128 * step_i128.abs() >= (1i128 << 52) {
            return None;
        }
        let first_base = if check.written_before {
            idx0_i128 + step_i128
        } else {
            idx0_i128
        };
        let last_base = if check.written_before {
            idx0_i128 + iters_i128 * step_i128
        } else {
            idx0_i128 + (iters_i128 - 1) * step_i128
        };
        let min_off = i128::from(check.min_off);
        let max_off = i128::from(check.max_off);
        let view_len = i128::from(unsafe { ta_views.get_unchecked(check.ta as usize).len });
        if first_base + min_off < 0
            || last_base + min_off < 0
            || first_base + max_off >= view_len
            || last_base + max_off >= view_len
        {
            return None;
        }
    }

    Some(iters)
}

/// Specialized straight-line kernel when every sequence register is a `DenseF64` JS `Array`.
/// Eliminates all per-access `SeqKind` dispatch and store-promotion branches.
#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_dense_f64_straight_line(
    plan: &NumericLoop,
    rp_f64: *mut f64,
    binding_vals: &[f64; MAX_BINDINGS],
    f64_views: &[(*mut f64, f64, f64); MAX_TAS],
    stack: &mut [JsValue],
    rp: usize,
    loop_iter: &mut u64,
    max_loop_iter: u64,
    chunk_limit: usize,
) -> usize {
    let ops = &*plan.ops;
    let consts = &*plan.const_pool;
    let i32s = &*plan.i32_pool;
    let move_pool = &*plan.move_pool;
    let dot4_pool = &*plan.dot4_pool;
    let u8x4_pool = &*plan.u8x4_pool;
    let dot4x4_pool = &*plan.dot4x4_pool;
    let pack4_pool = &*plan.pack4_pool;
    let c_slot = plan.counter_slot;
    let l_slot = plan.limit_slot;
    let limit_is_binding = plan.limit_is_binding;
    let bound_limit = if limit_is_binding {
        binding_vals[l_slot as usize]
    } else {
        0.0
    };
    let cond = plan.cond;
    let mut iters_completed: usize = 0;

    loop {
        for (op_idx, &op) in ops.iter().enumerate() {
            unsafe {
                match op {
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
                        let (ptr, len_f64, _) = *f64_views.get_unchecked(ta as usize);
                        let Some(idx_u) = checked_index(idx_f, len_f64) else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        rset(rp_f64, dst, *ptr.add(idx_u));
                    }
                    NumericOp::IncLoadTa { dst, ta, idx } => {
                        let next_f = rget(rp_f64, idx) + 1.0;
                        let (ptr, len_f64, _) = *f64_views.get_unchecked(ta as usize);
                        let Some(idx_u) = checked_index(next_f, len_f64) else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        rset(rp_f64, idx, next_f);
                        rset(rp_f64, dst, *ptr.add(idx_u));
                    }
                    NumericOp::IncLoadAdd { dst, acc, ta, idx } => {
                        let next_f = rget(rp_f64, idx) + 1.0;
                        let (ptr, len_f64, _) = *f64_views.get_unchecked(ta as usize);
                        let Some(idx_u) = checked_index(next_f, len_f64) else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        rset(rp_f64, idx, next_f);
                        rset(rp_f64, dst, rget(rp_f64, acc) + *ptr.add(idx_u));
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
                        let (ptr, len_f64, _) = *f64_views.get_unchecked(ta as usize);
                        let Some(idx_u) = checked_index(idx_f, len_f64) else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        *ptr.add(idx_u) = rget(rp_f64, val);
                    }
                    NumericOp::StoreMove {
                        dst, val, ta, idx, ..
                    } => {
                        let idx_f = rget(rp_f64, idx);
                        let (ptr, len_f64, _) = *f64_views.get_unchecked(ta as usize);
                        let Some(idx_u) = checked_index(idx_f, len_f64) else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        let v = rget(rp_f64, val);
                        *ptr.add(idx_u) = v;
                        rset(rp_f64, dst, v);
                    }
                    NumericOp::StoreTa4 { ta, idx, pool_idx } => {
                        let idx_f = rget(rp_f64, idx);
                        let (ptr, _, len4_f64) = *f64_views.get_unchecked(ta as usize);
                        let Some(idx_u) = checked_index(idx_f, len4_f64) else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        let [v0, v1, v2, v3] = *u8x4_pool.get_unchecked(pool_idx as usize);
                        let p = ptr.add(idx_u);
                        *p = rget(rp_f64, v0);
                        *p.add(1) = rget(rp_f64, v1);
                        *p.add(2) = rget(rp_f64, v2);
                        *p.add(3) = rget(rp_f64, v3);
                    }
                    NumericOp::LoadTaUnpackBytes4 {
                        ta,
                        idx,
                        offset,
                        pool_idx,
                    } => {
                        let idx_f = if offset == 0 {
                            rget(rp_f64, idx)
                        } else {
                            rget(rp_f64, idx) + f64::from(offset)
                        };
                        let (ptr, len_f64, _) = *f64_views.get_unchecked(ta as usize);
                        let Some(idx_u) = checked_index(idx_f, len_f64) else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        let v = f64_to_i32_fast(*ptr.add(idx_u)) as u32;
                        exec_unpack_bytes4_u32(
                            rp_f64,
                            v,
                            *u8x4_pool.get_unchecked(pool_idx as usize),
                        );
                    }
                    NumericOp::LoadTa4AddPack {
                        dst,
                        ta,
                        idx,
                        pool_idx,
                    } => {
                        let idx_f = rget(rp_f64, idx);
                        let (ptr, _, len4_f64) = *f64_views.get_unchecked(ta as usize);
                        let Some(si) = checked_index(idx_f, len4_f64) else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        let p = pack4_pool.get_unchecked(pool_idx as usize);
                        let l = [
                            *ptr.add(si),
                            *ptr.add(si + 1),
                            *ptr.add(si + 2),
                            *ptr.add(si + 3),
                        ];
                        let t = pack4_terms_from_f64(rp_f64, l, p);
                        let sum =
                            (i64::from(t[0]) + i64::from(t[1]) + i64::from(t[2]) + i64::from(t[3]))
                                as f64;
                        rset(rp_f64, dst, sum);
                    }
                    NumericOp::LoadTa4AddPackStore {
                        ta_src,
                        idx_src,
                        ta_dst,
                        idx_dst,
                        pool_idx,
                    } => {
                        let src_f = rget(rp_f64, idx_src);
                        let dst_f = rget(rp_f64, idx_dst);
                        let (sptr, _, slen4) = *f64_views.get_unchecked(ta_src as usize);
                        let (dptr, dlen, _) = *f64_views.get_unchecked(ta_dst as usize);
                        let (Some(si), Some(di)) =
                            (checked_index(src_f, slen4), checked_index(dst_f, dlen))
                        else {
                            flush_on_bail(plan, rp_f64, stack, rp, iters_completed, op_idx);
                            return plan.orig_pcs[op_idx] as usize;
                        };
                        let p = pack4_pool.get_unchecked(pool_idx as usize);
                        let l = [
                            *sptr.add(si),
                            *sptr.add(si + 1),
                            *sptr.add(si + 2),
                            *sptr.add(si + 3),
                        ];
                        let t = pack4_terms_from_f64(rp_f64, l, p);
                        let sum =
                            (i64::from(t[0]) + i64::from(t[1]) + i64::from(t[2]) + i64::from(t[3]))
                                as f64;
                        *dptr.add(di) = sum;
                    }
                    NumericOp::Dot4x4 { idx } => {
                        exec_dot4x4(rp_f64, dot4x4_pool.get_unchecked(idx as usize));
                    }
                    NumericOp::Move4 { idx } => {
                        let [d0, s0, d1, s1, d2, s2, d3, s3] =
                            *dot4_pool.get_unchecked(idx as usize);
                        rset(rp_f64, d0, rget(rp_f64, s0));
                        rset(rp_f64, d1, rget(rp_f64, s1));
                        rset(rp_f64, d2, rget(rp_f64, s2));
                        rset(rp_f64, d3, rget(rp_f64, s3));
                    }
                    NumericOp::Step2 { r0, imm0, r1, imm1 } => {
                        rset(rp_f64, r0, rget(rp_f64, r0) + f64::from(imm0));
                        rset(rp_f64, r1, rget(rp_f64, r1) + f64::from(imm1));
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
                    NumericOp::AddMulMul { dst, idx } => {
                        let [acc, a, b, c] = *u8x4_pool.get_unchecked(idx as usize);
                        rset(
                            rp_f64,
                            dst,
                            ((rget(rp_f64, a) * rget(rp_f64, b)) + rget(rp_f64, acc))
                                * rget(rp_f64, c),
                        );
                    }
                    NumericOp::SubMul { dst, acc, a, b } => {
                        rset(
                            rp_f64,
                            dst,
                            rget(rp_f64, acc) - (rget(rp_f64, a) * rget(rp_f64, b)),
                        );
                    }
                    NumericOp::Clamp { reg, lo, hi } => {
                        let v = rget(rp_f64, reg);
                        let lo_v = rget(rp_f64, lo);
                        let hi_v = rget(rp_f64, hi);
                        if v < lo_v {
                            rset(rp_f64, reg, lo_v);
                        } else if v > hi_v {
                            rset(rp_f64, reg, hi_v);
                        }
                    }
                    NumericOp::ToInt32 { dst, src } => {
                        rset(rp_f64, dst, f64::from(f64_to_i32_fast(rget(rp_f64, src))));
                    }
                    NumericOp::AddI16 { dst, src, imm } => {
                        rset(rp_f64, dst, rget(rp_f64, src) + f64::from(imm));
                    }
                    NumericOp::AddPool { dst, src, idx } => {
                        rset(
                            rp_f64,
                            dst,
                            rget(rp_f64, src) + *consts.get_unchecked(idx as usize),
                        );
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
                    NumericOp::ConstI16 { dst, val } => rset(rp_f64, dst, f64::from(val)),
                    NumericOp::ConstPool { dst, idx } => {
                        rset(rp_f64, dst, *consts.get_unchecked(idx as usize));
                    }
                    NumericOp::LoadBinding { dst, idx } => {
                        rset(rp_f64, dst, *binding_vals.get_unchecked(idx as usize));
                    }
                    NumericOp::Neg { reg } => rset(rp_f64, reg, -rget(rp_f64, reg)),
                    NumericOp::Dot4 { dst, idx } => {
                        let [a0, b0, a1, b1, a2, b2, a3, b3] =
                            *dot4_pool.get_unchecked(idx as usize);
                        let s1 = (rget(rp_f64, a0) * rget(rp_f64, b0))
                            + (rget(rp_f64, a1) * rget(rp_f64, b1));
                        let s2 = s1 + (rget(rp_f64, a2) * rget(rp_f64, b2));
                        let s3 = s2 + (rget(rp_f64, a3) * rget(rp_f64, b3));
                        rset(rp_f64, dst, s3);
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
                    NumericOp::Jump { .. }
                    | NumericOp::JumpIfNotLt { .. }
                    | NumericOp::JumpIfNotLe { .. }
                    | NumericOp::JumpIfNotGt { .. }
                    | NumericOp::JumpIfNotGe { .. } => unreachable!(),
                }
            }
        }

        if *loop_iter > max_loop_iter {
            flush_registers(
                plan,
                rp_f64,
                stack,
                rp,
                plan.written_mask,
                plan.taken_at_end,
            );
            return plan.backedge_pc as usize;
        }
        *loop_iter = loop_iter.wrapping_add(1);
        iters_completed += 1;

        let limit_val = if limit_is_binding {
            bound_limit
        } else {
            unsafe { rget(rp_f64, l_slot) }
        };
        let keep_going = unsafe {
            match cond {
                LoopCond::IncLt => {
                    let next = rget(rp_f64, c_slot) + 1.0;
                    rset(rp_f64, c_slot, next);
                    next < limit_val
                }
                LoopCond::IncLe => {
                    let next = rget(rp_f64, c_slot) + 1.0;
                    rset(rp_f64, c_slot, next);
                    next <= limit_val
                }
                LoopCond::DecGt => {
                    let next = rget(rp_f64, c_slot) - 1.0;
                    rset(rp_f64, c_slot, next);
                    next > limit_val
                }
                LoopCond::DecGe => {
                    let next = rget(rp_f64, c_slot) - 1.0;
                    rset(rp_f64, c_slot, next);
                    next >= limit_val
                }
            }
        };

        if !keep_going {
            if plan.exit_written_mask != 0 {
                flush_registers(plan, rp_f64, stack, rp, plan.exit_written_mask, 0);
            }
            return plan.exit_pc as usize;
        }

        if iters_completed >= chunk_limit {
            flush_registers(
                plan,
                rp_f64,
                stack,
                rp,
                plan.written_mask,
                plan.taken_at_end,
            );
            return plan.body_start as usize;
        }
    }
}

/// Out-of-line fast path for `Opcode::LoopIncJumpIfLtBinding` and
/// `Opcode::LoopIncJumpIfLeBinding`, keeping `Context::run`'s instruction cache
/// compact while supporting closure `FastFrame`s and entering [`try_exec_numeric_loop`].
#[inline(never)]
pub(crate) fn exec_loop_inc_jump_binding(
    ctx: &mut Context,
    cb_ptr: *const CodeBlock,
    pc: u32,
    rp: usize,
    loop_iter: &mut u64,
    env_tag: usize,
) -> Option<usize> {
    let max = ctx.vm.runtime_limits.loop_iteration_limit();
    if *loop_iter > max {
        return None;
    }
    let cb = unsafe { &*cb_ptr };
    let bytes = cb.bytecode.bytes.as_ptr();
    let pc_u = pc as usize;
    let is_le = unsafe { *bytes.add(pc_u) } == Opcode::LoopIncJumpIfLeBinding as u8;
    let target = unsafe { bytes.add(pc_u + 1).cast::<u32>().read_unaligned() } as usize;
    let c_r = unsafe { bytes.add(pc_u + 5).cast::<u32>().read_unaligned() } as usize;
    let b_idx = unsafe { bytes.add(pc_u + 9).cast::<u32>().read_unaligned() } as usize;
    let locator = unsafe { cb.bindings.get_unchecked(b_idx) };

    let lim_val = if env_tag == ENV_TAG_SLOW_FRAME
        || matches!(locator.scope(), BindingLocatorScope::GlobalDeclarative)
    {
        ctx.get_static_binding(locator)
    } else if env_tag != 0 {
        let global_env = ctx.vm.frame().realm.environment();
        unsafe { &*(env_tag as *const EnvironmentStack) }
            .get_static_binding_direct(global_env, locator)
    } else {
        None
    };

    let c = unsafe { ctx.vm.stack.stack.get_unchecked(rp + c_r).as_i32() }?;
    if c >= i32::MAX {
        return None;
    }
    let l = lim_val?.as_i32()?;

    *loop_iter = loop_iter.wrapping_add(1);
    let next = c + 1;
    unsafe {
        *ctx.vm.stack.stack.get_unchecked_mut(rp + c_r) = JsValue::new(next);
    }
    let keep_going = if is_le { next <= l } else { next < l };
    if keep_going {
        if cb.numeric_loops.is_some()
            && let Some(next_pc) = try_exec_numeric_loop(ctx, cb_ptr, pc, rp, loop_iter, env_tag)
        {
            return Some(next_pc);
        }
        Some(target)
    } else {
        Some(pc_u + 13)
    }
}

/// Attempts to execute a precompiled [`NumericLoop`] at `backedge_pc`.
///
/// `env_tag` encodes the active frame's environment pointer so the call fits in 6 registers:
/// - `0`: fast frame with null `cur_env_ptr` (global environment only)
/// - `ENV_TAG_SLOW_FRAME` (`1`): materialized `CallFrame` (`ctx.vm.frame().environments`)
/// - otherwise: aligned `*const EnvironmentStack` of the fast closure frame.
///
/// Returns `Some(next_pc)` if the loop ran (either completed to `exit_pc` or
/// bailed/paused cleanly to an exact interpreter PC with registers flushed), or
/// `None` if no plan matched or the entry guard failed before mutating state.
#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn try_exec_numeric_loop(
    ctx: &mut Context,
    cb_ptr: *const CodeBlock,
    backedge_pc: u32,
    rp: usize,
    loop_iter: &mut u64,
    env_tag: usize,
) -> Option<usize> {
    let cb = unsafe { &*cb_ptr };
    let loops = cb.numeric_loops.as_deref()?;
    let plan = loops.iter().find(|l| l.backedge_pc == backedge_pc)?;

    // 1. Validate & unbox read-only static declarative bindings once at loop entry.
    let mut binding_vals = [0.0_f64; MAX_BINDINGS];
    if !plan.binding_indices.is_empty() {
        let frame = ctx.vm.frame();
        let global_env = frame.realm.environment();
        if env_tag == 0 {
            if global_env.with() || global_env.poisoned() {
                return None;
            }
            for (slot, &b_idx) in plan.binding_indices.iter().enumerate() {
                let locator = cb.bindings.get(b_idx as usize)?;
                if !matches!(locator.scope(), BindingLocatorScope::GlobalDeclarative) {
                    return None;
                }
                let val = global_env.get(locator.binding_index())?;
                binding_vals[slot] = val.as_number_cheap()?;
            }
        } else if env_tag == ENV_TAG_SLOW_FRAME {
            for (slot, &b_idx) in plan.binding_indices.iter().enumerate() {
                let locator = cb.bindings.get(b_idx as usize)?;
                let val = ctx.get_static_binding(locator)?;
                binding_vals[slot] = val.as_number_cheap()?;
            }
        } else {
            let cur_env = unsafe { &*(env_tag as *const EnvironmentStack) };
            let top = cur_env.current_declarative_ref(global_env)?;
            if top.with() || top.poisoned() {
                return None;
            }
            for (slot, &b_idx) in plan.binding_indices.iter().enumerate() {
                let locator = cb.bindings.get(b_idx as usize)?;
                let val = match locator.scope() {
                    BindingLocatorScope::GlobalDeclarative => {
                        global_env.get(locator.binding_index())?
                    }
                    BindingLocatorScope::Stack(index) => match cur_env.get(index as usize)? {
                        Environment::Declarative(env) => {
                            if env.is_deleted_binding(locator.binding_index()) {
                                return None;
                            }
                            env.get(locator.binding_index())?
                        }
                        Environment::Object(_) => return None,
                    },
                    BindingLocatorScope::GlobalObject => return None,
                };
                binding_vals[slot] = val.as_number_cheap()?;
            }
        }
    }

    // 2. Validate all TypedArray / dense Array registers and extract raw pointers,
    //    deduplicating shared ArrayBuffers and aliased Array objects so each is borrowed once.
    let num_tas = plan.ta_vm_regs.len();
    let mut ta_views = [SeqView::EMPTY; MAX_TAS];
    let mut all_dense_f64 = num_tas > 0;
    let mut has_written_dense_i32 = false;
    if num_tas > 0 {
        #[derive(Clone, Copy)]
        enum PendingSeq {
            Typed {
                buf_idx: u8,
                kind: TypedArrayKind,
                seq_kind: SeqKind,
                byte_offset: u64,
                array_length: Option<u64>,
            },
            Array {
                arr_idx: u8,
            },
        }
        #[derive(Clone, Copy)]
        struct UniqueBuf {
            buf_obj: *const JsObject<ArrayBuffer>,
            buf_id: usize,
            needs_mut: bool,
            base_ptr: *mut u8,
            buf_len: u64,
        }
        #[derive(Clone, Copy)]
        struct UniqueArr {
            vm_reg: u32,
            obj_id: usize,
            needs_mut: bool,
            ptr: *mut u8,
            len: u64,
            kind: SeqKind,
        }

        let mut pending = [std::mem::MaybeUninit::<PendingSeq>::uninit(); MAX_TAS];
        let mut unique_bufs = [std::mem::MaybeUninit::<UniqueBuf>::uninit(); MAX_TAS];
        let mut unique_buf_count = 0usize;
        let mut unique_arrs = [std::mem::MaybeUninit::<UniqueArr>::uninit(); MAX_TAS];
        let mut unique_arr_count = 0usize;
        let mut default_array_shape: usize = 0;

        for (slot, &vm_reg) in plan.ta_vm_regs.iter().enumerate() {
            let val = unsafe { ctx.vm.stack.stack.get_unchecked(rp + vm_reg as usize) };
            let obj = val.as_object_borrowed()?;
            let needs_mut = (plan.ta_written_mask >> slot) & 1 != 0;

            if obj.is_array() {
                if default_array_shape == 0 {
                    default_array_shape = ctx
                        .vm
                        .frame()
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .to_addr_usize();
                }
                let obj_ref = unsafe { obj.as_ref_fast() };
                if obj_ref.shape().to_addr_usize() != default_array_shape {
                    return None;
                }
                if needs_mut && (!obj_ref.extensible() || obj_ref.is_prototype()) {
                    return None;
                }
                let obj_id = std::ptr::from_ref(obj_ref) as usize;
                let mut found = None;
                for pos in 0..unique_arr_count {
                    let u = unsafe { unique_arrs[pos].assume_init_mut() };
                    if u.obj_id == obj_id {
                        u.needs_mut |= needs_mut;
                        found = Some(pos as u8);
                        break;
                    }
                }
                let arr_idx = if let Some(idx) = found {
                    idx
                } else {
                    let pos = unique_arr_count;
                    unique_arrs[pos].write(UniqueArr {
                        vm_reg,
                        obj_id,
                        needs_mut,
                        ptr: std::ptr::null_mut(),
                        len: 0,
                        kind: SeqKind::DenseF64,
                    });
                    unique_arr_count += 1;
                    pos as u8
                };
                pending[slot].write(PendingSeq::Array { arr_idx });
            } else if obj.is_typed_array() {
                all_dense_f64 = false;
                let ta = unsafe { obj.downcast_ref_fast::<TypedArray>().data() };
                let (buf_obj, kind, byte_offset, array_length) = ta.fast_numeric_buffer_parts()?;
                let seq_kind = SeqKind::from_typed(kind)?;
                let buf_obj_ptr = std::ptr::from_ref(buf_obj);
                let buf_id = std::ptr::from_ref(unsafe { buf_obj.as_ref_fast() }) as usize;

                let mut found = None;
                for pos in 0..unique_buf_count {
                    let u = unsafe { unique_bufs[pos].assume_init_mut() };
                    if u.buf_id == buf_id {
                        u.needs_mut |= needs_mut;
                        found = Some(pos as u8);
                        break;
                    }
                }
                let buf_idx = if let Some(idx) = found {
                    idx
                } else {
                    let pos = unique_buf_count;
                    unique_bufs[pos].write(UniqueBuf {
                        buf_obj: buf_obj_ptr,
                        buf_id,
                        needs_mut,
                        base_ptr: std::ptr::null_mut(),
                        buf_len: 0,
                    });
                    unique_buf_count += 1;
                    pos as u8
                };
                pending[slot].write(PendingSeq::Typed {
                    buf_idx,
                    kind,
                    seq_kind,
                    byte_offset,
                    array_length,
                });
            } else {
                return None;
            }
        }

        // Borrow each unique ArrayBuffer once.
        for pos in 0..unique_buf_count {
            let ub = unsafe { unique_bufs[pos].assume_init_mut() };
            let buf_obj = unsafe { &*ub.buf_obj };
            if ub.needs_mut {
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

        // Borrow each unique JS Array once.
        for pos in 0..unique_arr_count {
            let ua = unsafe { unique_arrs[pos].assume_init_mut() };
            let val = unsafe { ctx.vm.stack.stack.get_unchecked(rp + ua.vm_reg as usize) };
            let arr_obj = val.as_object_borrowed()?;
            if ua.needs_mut {
                let obj_mut = unsafe { arr_obj.as_mut_fast() };
                match obj_mut.properties_mut().indexed_properties {
                    IndexedProperties::DenseF64(ref mut vec) => {
                        ua.ptr = vec.as_mut_ptr().cast::<u8>();
                        ua.len = vec.len() as u64;
                        ua.kind = SeqKind::DenseF64;
                    }
                    IndexedProperties::DenseI32(ref mut vec) => {
                        ua.ptr = vec.as_mut_ptr().cast::<u8>();
                        ua.len = vec.len() as u64;
                        ua.kind = SeqKind::DenseI32;
                        all_dense_f64 = false;
                        has_written_dense_i32 = true;
                    }
                    _ => return None,
                }
            } else {
                let obj_ref = unsafe { arr_obj.as_ref_fast() };
                match obj_ref.properties().indexed_properties {
                    IndexedProperties::DenseF64(ref vec) => {
                        ua.ptr = vec.as_ptr().cast_mut().cast::<u8>();
                        ua.len = vec.len() as u64;
                        ua.kind = SeqKind::DenseF64;
                    }
                    IndexedProperties::DenseI32(ref vec) => {
                        ua.ptr = vec.as_ptr().cast_mut().cast::<u8>();
                        ua.len = vec.len() as u64;
                        ua.kind = SeqKind::DenseI32;
                        all_dense_f64 = false;
                    }
                    _ => return None,
                }
            }
        }

        for slot in 0..num_tas {
            match unsafe { pending[slot].assume_init() } {
                PendingSeq::Typed {
                    buf_idx,
                    kind,
                    seq_kind,
                    byte_offset,
                    array_length,
                } => {
                    let ub = unsafe { unique_bufs[buf_idx as usize].assume_init() };
                    let elem_size = kind.element_size();
                    let len = if let Some(arr_len) = array_length {
                        let byte_end = byte_offset.checked_add(arr_len.checked_mul(elem_size)?)?;
                        if byte_offset > ub.buf_len || byte_end > ub.buf_len {
                            return None;
                        }
                        arr_len
                    } else {
                        if byte_offset > ub.buf_len {
                            return None;
                        }
                        (ub.buf_len - byte_offset) / elem_size
                    };
                    if len > (1u64 << 53) {
                        return None;
                    }
                    ta_views[slot] = SeqView::new(
                        unsafe { ub.base_ptr.add(byte_offset as usize) },
                        len,
                        seq_kind,
                    );
                }
                PendingSeq::Array { arr_idx } => {
                    let ua = unsafe { unique_arrs[arr_idx as usize].assume_init() };
                    if ua.len > (1u64 << 53) {
                        return None;
                    }
                    ta_views[slot] = SeqView::new(ua.ptr, ua.len, ua.kind);
                }
            }
        }
    }

    // 3. Validate & unbox all live-in scalar registers into an uninitialized stack file.
    let stack = &mut ctx.vm.stack.stack;
    let mut regs = std::mem::MaybeUninit::<[f64; MAX_SCALARS]>::uninit();
    let rp_f64 = regs.as_mut_ptr().cast::<f64>();
    let mut in_mask = plan.input_mask;
    while in_mask != 0 {
        let slot = in_mask.trailing_zeros() as usize;
        in_mask &= in_mask - 1;
        let vm_reg = plan.scalar_vm_regs[slot] as usize;
        let val = unsafe { stack.get_unchecked(rp + vm_reg) };
        let num = val.as_number_cheap()?;
        unsafe { *rp_f64.add(slot) = num };
    }

    // 4. Execute the unboxed loop.
    let max_loop_iter = ctx.vm.runtime_limits.loop_iteration_limit();
    let chunk_limit = if ctx.interrupt_hook.is_some() {
        INTERRUPT_CHUNK_ITERS
    } else {
        usize::MAX
    };

    if !plan.has_branches && all_dense_f64 {
        let mut f64_views = [(std::ptr::null_mut::<f64>(), 0.0_f64, 0.0_f64); MAX_TAS];
        for slot in 0..num_tas {
            f64_views[slot] = (
                ta_views[slot].ptr.cast::<f64>(),
                ta_views[slot].len_f64,
                ta_views[slot].len4_f64,
            );
        }
        return Some(run_dense_f64_straight_line(
            plan,
            rp_f64,
            &binding_vals,
            &f64_views,
            stack,
            rp,
            loop_iter,
            max_loop_iter,
            chunk_limit,
        ));
    }

    if !plan.has_branches {
        if !has_written_dense_i32
            && let Some(checks) = plan.bounds_checks.as_deref()
            && let Some(iters) = unsafe {
                try_prove_bounds(
                    plan,
                    checks,
                    rp_f64,
                    &binding_vals,
                    &ta_views,
                    *loop_iter,
                    max_loop_iter,
                    chunk_limit,
                )
            }
        {
            return Some(run_proven_straight_line(
                plan,
                rp_f64,
                &binding_vals,
                &ta_views,
                stack,
                rp,
                loop_iter,
                iters,
            ));
        }
        return Some(run_general_straight_line(
            plan,
            rp_f64,
            &binding_vals,
            &ta_views,
            stack,
            rp,
            loop_iter,
            max_loop_iter,
            chunk_limit,
        ));
    }

    let ops = &*plan.ops;
    let consts = &*plan.const_pool;
    let i32s = &*plan.i32_pool;
    let move_pool = &*plan.move_pool;
    let dot4_pool = &*plan.dot4_pool;
    let u8x4_pool = &*plan.u8x4_pool;
    let dot4x4_pool = &*plan.dot4x4_pool;
    let pack4_pool = &*plan.pack4_pool;
    let c_slot = plan.counter_slot;
    let l_slot = plan.limit_slot;
    let limit_is_binding = plan.limit_is_binding;
    let bound_limit = if limit_is_binding {
        binding_vals[l_slot as usize]
    } else {
        0.0
    };
    let cond = plan.cond;
    let mut iters_completed: usize = 0;

    // Forward-branching loop execution with O(1) per-block write/take tracking.
    let block_starts = &*plan.block_starts;
    let block_written = &*plan.block_written;
    let block_taken_set = &*plan.block_taken_set;
    let block_taken_clear = &*plan.block_taken_clear;
    let ops_len = ops.len();
    let mut written_so_far: u64 = 1u64 << c_slot;
    let mut taken_so_far: u64 = 0u64;

    loop {
        let mut op_idx: usize = 0;
        let mut cur_blk: usize = 0;
        let mut block_end: usize = unsafe { *block_starts.get_unchecked(1) as usize };

        while op_idx < ops_len {
            let op = unsafe { *ops.get_unchecked(op_idx) };
            match op {
                NumericOp::Jump {
                    target_op,
                    target_block,
                } => {
                    unsafe {
                        written_so_far |= *block_written.get_unchecked(cur_blk);
                        taken_so_far = (taken_so_far & !*block_taken_clear.get_unchecked(cur_blk))
                            | *block_taken_set.get_unchecked(cur_blk);
                    }
                    op_idx = target_op as usize;
                    cur_blk = target_block as usize;
                    if op_idx < ops_len {
                        block_end = unsafe { *block_starts.get_unchecked(cur_blk + 1) as usize };
                    }
                }
                NumericOp::JumpIfNotLt {
                    target_op,
                    target_block,
                    lhs,
                    rhs,
                } => {
                    unsafe {
                        written_so_far |= *block_written.get_unchecked(cur_blk);
                        taken_so_far = (taken_so_far & !*block_taken_clear.get_unchecked(cur_blk))
                            | *block_taken_set.get_unchecked(cur_blk);
                    }
                    if !unsafe { rget(rp_f64, lhs) < rget(rp_f64, rhs) } {
                        op_idx = target_op as usize;
                        cur_blk = target_block as usize;
                    } else {
                        op_idx += 1;
                        cur_blk += 1;
                    }
                    if op_idx < ops_len {
                        block_end = unsafe { *block_starts.get_unchecked(cur_blk + 1) as usize };
                    }
                }
                NumericOp::JumpIfNotLe {
                    target_op,
                    target_block,
                    lhs,
                    rhs,
                } => {
                    unsafe {
                        written_so_far |= *block_written.get_unchecked(cur_blk);
                        taken_so_far = (taken_so_far & !*block_taken_clear.get_unchecked(cur_blk))
                            | *block_taken_set.get_unchecked(cur_blk);
                    }
                    if !unsafe { rget(rp_f64, lhs) <= rget(rp_f64, rhs) } {
                        op_idx = target_op as usize;
                        cur_blk = target_block as usize;
                    } else {
                        op_idx += 1;
                        cur_blk += 1;
                    }
                    if op_idx < ops_len {
                        block_end = unsafe { *block_starts.get_unchecked(cur_blk + 1) as usize };
                    }
                }
                NumericOp::JumpIfNotGt {
                    target_op,
                    target_block,
                    lhs,
                    rhs,
                } => {
                    unsafe {
                        written_so_far |= *block_written.get_unchecked(cur_blk);
                        taken_so_far = (taken_so_far & !*block_taken_clear.get_unchecked(cur_blk))
                            | *block_taken_set.get_unchecked(cur_blk);
                    }
                    if !unsafe { rget(rp_f64, lhs) > rget(rp_f64, rhs) } {
                        op_idx = target_op as usize;
                        cur_blk = target_block as usize;
                    } else {
                        op_idx += 1;
                        cur_blk += 1;
                    }
                    if op_idx < ops_len {
                        block_end = unsafe { *block_starts.get_unchecked(cur_blk + 1) as usize };
                    }
                }
                NumericOp::JumpIfNotGe {
                    target_op,
                    target_block,
                    lhs,
                    rhs,
                } => {
                    unsafe {
                        written_so_far |= *block_written.get_unchecked(cur_blk);
                        taken_so_far = (taken_so_far & !*block_taken_clear.get_unchecked(cur_blk))
                            | *block_taken_set.get_unchecked(cur_blk);
                    }
                    if !unsafe { rget(rp_f64, lhs) >= rget(rp_f64, rhs) } {
                        op_idx = target_op as usize;
                        cur_blk = target_block as usize;
                    } else {
                        op_idx += 1;
                        cur_blk += 1;
                    }
                    if op_idx < ops_len {
                        block_end = unsafe { *block_starts.get_unchecked(cur_blk + 1) as usize };
                    }
                }
                other => {
                    if !unsafe {
                        exec_non_branch_op::<false>(
                            other,
                            rp_f64,
                            consts,
                            i32s,
                            move_pool,
                            dot4_pool,
                            u8x4_pool,
                            dot4x4_pool,
                            pack4_pool,
                            &binding_vals,
                            &ta_views,
                        )
                    } {
                        flush_on_bail_cfg(
                            plan,
                            rp_f64,
                            stack,
                            rp,
                            written_so_far,
                            taken_so_far,
                            cur_blk,
                            op_idx,
                        );
                        return Some(plan.orig_pcs[op_idx] as usize);
                    }
                    op_idx += 1;
                    if op_idx == block_end {
                        unsafe {
                            written_so_far |= *block_written.get_unchecked(cur_blk);
                            taken_so_far = (taken_so_far
                                & !*block_taken_clear.get_unchecked(cur_blk))
                                | *block_taken_set.get_unchecked(cur_blk);
                        }
                        cur_blk += 1;
                        if op_idx < ops_len {
                            block_end =
                                unsafe { *block_starts.get_unchecked(cur_blk + 1) as usize };
                        }
                    }
                }
            }
        }

        if *loop_iter > max_loop_iter {
            flush_registers(plan, rp_f64, stack, rp, written_so_far, taken_so_far);
            return Some(plan.backedge_pc as usize);
        }
        *loop_iter = loop_iter.wrapping_add(1);
        iters_completed += 1;

        let limit_val = if limit_is_binding {
            bound_limit
        } else {
            unsafe { rget(rp_f64, l_slot) }
        };
        let keep_going = unsafe {
            match cond {
                LoopCond::IncLt => {
                    let next = rget(rp_f64, c_slot) + 1.0;
                    rset(rp_f64, c_slot, next);
                    next < limit_val
                }
                LoopCond::IncLe => {
                    let next = rget(rp_f64, c_slot) + 1.0;
                    rset(rp_f64, c_slot, next);
                    next <= limit_val
                }
                LoopCond::DecGt => {
                    let next = rget(rp_f64, c_slot) - 1.0;
                    rset(rp_f64, c_slot, next);
                    next > limit_val
                }
                LoopCond::DecGe => {
                    let next = rget(rp_f64, c_slot) - 1.0;
                    rset(rp_f64, c_slot, next);
                    next >= limit_val
                }
            }
        };

        if !keep_going {
            flush_registers(plan, rp_f64, stack, rp, written_so_far, taken_so_far);
            return Some(plan.exit_pc as usize);
        }

        if iters_completed >= chunk_limit {
            flush_registers(plan, rp_f64, stack, rp, written_so_far, taken_so_far);
            return Some(plan.body_start as usize);
        }
    }
}
