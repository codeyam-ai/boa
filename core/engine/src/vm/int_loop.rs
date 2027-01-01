//! Compile-time recognition and unboxed execution of integer, dense-array,
//! string-code-unit, and pure `IntExprProgram` counted loops.
//!
//! Counted `for` loops (both bottom-tested `LoopIncJumpIf*` loops and top-tested
//! `Jump` backedge loops) whose bodies operate on unboxed integer scalars,
//! dense/holey `i32` JS `Array`s, read-only `JsString` code units (`.length` /
//! `.charCodeAt`), read-only global `i32` bindings, forward intra-loop `if/else`
//! branches, and pure global [`IntExprProgram`] calls are compiled into a compact
//! [`IntLoop`] micro-program attached to [`CodeBlock`].
//!
//! At a qualifying loop backedge (after iteration 0 has already run in the
//! interpreter, warming inline caches and dense array storage), the VM validates
//! all referenced arrays, strings, globals, and `IntExprProgram` callees ONCE
//! outside the loop and executes remaining iterations in an unboxed `i64`
//! register file with zero NaN-boxing, zero per-iteration `GcRefCell` borrows,
//! zero call-stack cloning/dropping, and exact bailout back to the interpreter on
//! any out-of-bounds access, hole, overflow, loop-iteration limit, or interrupt
//! safepoint.

use std::{collections::HashMap, rc::Rc};

use boa_ast::scope::BindingLocator;
use boa_string::JsStrVariant;

use crate::{
    Context, JsValue,
    environments::EnvironmentStack,
    object::IndexedProperties,
    vm::{
        CodeBlock, Handler,
        inline_cache::InlineCache,
        int_expr::{self, FlatIntExpr, IntExprFastKind, IntExprProgram, IntGlobalEnv},
        opcode::{Bytecode, Instruction, InstructionIterator},
    },
};

/// Maximum distinct scalar slots (VM scalar registers + expression scratch slots).
/// Must be `<= 64` so liveness and write tracking fit in a single `u64` bitmask.
const MAX_SCALARS: usize = 64;

/// Maximum distinct `Array` registers in a single [`IntLoop`].
const MAX_ARRS: usize = 4;

/// Maximum distinct read-only `JsString` registers in a single [`IntLoop`].
const MAX_STRS: usize = 2;

/// Maximum distinct read-only global `i32` bindings in a single [`IntLoop`].
const MAX_GLOBALS: usize = 8;

/// Maximum distinct global `IntExprProgram` callees validated at loop entry.
const MAX_CALL_TARGETS: usize = 16;

/// Maximum global `IntExprProgram` call sites in a single [`IntLoop`].
const MAX_CALL_SITES: usize = 128;

/// Maximum arguments to a global `IntExprProgram` call inside an [`IntLoop`].
const MAX_CALL_ARGS: usize = 7;

/// Maximum bytecode instructions in a single recognized loop body.
const MAX_BODY_OPS: usize = 1536;

/// Maximum basic blocks in a single recognized loop body.
const MAX_BLOCKS: usize = 32;

/// Maximum iterations per chunk when an interrupt hook is installed.
const INTERRUPT_CHUNK_ITERS: usize = 4096;

/// Strict magnitude bound (`2^50 < 2^53`) ensuring every `i64` matches IEEE-754 `f64` exactly.
const SAFE_I64_LIMIT: i64 = 1i64 << 50;

/// Sentinel stored in `scalar_vm_regs` for expression-internal scratch slots.
const SCRATCH_VM_REG: u32 = u32::MAX;

/// Loop backedge shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntLoopKind {
    /// Bottom-tested `++counter < limit`.
    BottomIncLt { counter: u8, limit: u8 },
    /// Bottom-tested `++counter <= limit`.
    BottomIncLe { counter: u8, limit: u8 },
    /// Top-tested loop whose backedge is a backward `Jump` and exits via `ExitIfNot*`.
    TopJump,
}

/// Out-of-line metadata for a global `IntExprProgram` call site inside an [`IntLoop`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntLoopCallSite {
    pub(crate) target: u8,
    pub(crate) argc: u8,
    pub(crate) args: [u8; MAX_CALL_ARGS],
}

/// Metadata for a read-only global `i32` binding loaded once at loop entry.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntLoopGlobal {
    pub(crate) ic_idx: u32,
}

/// One compact unboxed `i64` micro-operation inside an [`IntLoop`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum IntLoopOp {
    ConstI32 {
        dst: u8,
        val: i32,
    },
    GlobalI32 {
        dst: u8,
        global: u8,
    },
    Move {
        dst: u8,
        src: u8,
    },
    Add {
        dst: u8,
        a: u8,
        b: u8,
    },
    AddImm {
        dst: u8,
        src: u8,
        imm: i32,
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
    DivExact {
        dst: u8,
        a: u8,
        b: u8,
    },
    ModPos {
        dst: u8,
        a: u8,
        b: u8,
    },
    Inc {
        dst: u8,
        src: u8,
    },
    Dec {
        dst: u8,
        src: u8,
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
    BitAndImm {
        dst: u8,
        src: u8,
        imm: i32,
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
    Shl {
        dst: u8,
        a: u8,
        b: u8,
    },
    ShlImm {
        dst: u8,
        src: u8,
        shift: u8,
    },
    Shr {
        dst: u8,
        a: u8,
        b: u8,
    },
    ShrImm {
        dst: u8,
        src: u8,
        shift: u8,
    },
    UShr {
        dst: u8,
        a: u8,
        b: u8,
    },
    /// `dst = arr[idx + offset]`; bails on OOB or hole.
    LoadArrStrict {
        dst: u8,
        arr: u8,
        idx: u8,
        offset: i32,
    },
    /// `dst = arr[idx]` where `undefined` (OOB or hole) yields `0` because the result
    /// is immediately consumed by a bitwise/ToInt32 op under `array_proto_chain_has_no_indices`.
    LoadArrOrZero {
        dst: u8,
        arr: u8,
        idx: u8,
    },
    /// `arr[idx] = val` (in-place overwrite or contiguous append on `DenseI32`).
    StoreArr {
        arr: u8,
        idx: u8,
        val: u8,
    },
    /// `dst = arr.length` (cached JS array length, kept in sync on append).
    ArrLen {
        dst: u8,
        arr: u8,
    },
    /// `dst = str.length` (cached at loop entry).
    StrLen {
        dst: u8,
        str_slot: u8,
    },
    /// `dst = str.charCodeAt(idx)` (bails if `idx < 0` or `idx >= len`).
    StrCharCodeAt {
        dst: u8,
        str_slot: u8,
        idx: u8,
    },
    /// Pure global `IntExprProgram` call (`WrapAdd32`/`Rotl32` inline, generic via `eval_int_expr_no_calls`).
    CallGlobal {
        dst: u8,
        site: u8,
    },
    /// Forward jump within the loop body.
    Jump {
        target_op: u16,
        target_block: u8,
    },
    /// Forward conditional jumps within the loop body.
    JumpIfNotLt {
        target_op: u16,
        target_block: u8,
        lhs: u8,
        rhs: u8,
    },
    JumpIfNotLe {
        target_op: u16,
        target_block: u8,
        lhs: u8,
        rhs: u8,
    },
    JumpIfNotGt {
        target_op: u16,
        target_block: u8,
        lhs: u8,
        rhs: u8,
    },
    JumpIfNotGe {
        target_op: u16,
        target_block: u8,
        lhs: u8,
        rhs: u8,
    },
    /// Loop-exit conditional branches (for `TopJump` loops).
    ExitIfNotLt {
        lhs: u8,
        rhs: u8,
    },
    ExitIfNotLe {
        lhs: u8,
        rhs: u8,
    },
    ExitIfNotGt {
        lhs: u8,
        rhs: u8,
    },
    ExitIfNotGe {
        lhs: u8,
        rhs: u8,
    },
}

/// Bailout recovery metadata for each [`IntLoopOp`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct BailMeta {
    /// Exact bytecode PC to resume at in the interpreter.
    pub(crate) pc: u32,
    /// Op index within the current block up to which VM register writes must be flushed.
    pub(crate) flush_until_op: u16,
}

/// Precompiled unboxed integer/array/string/IntExpr loop attached to a [`CodeBlock`].
#[derive(Clone, Debug)]
pub(crate) struct IntLoop {
    pub(crate) header_pc: u32,
    pub(crate) backedge_pc: u32,
    pub(crate) exit_pc: u32,
    pub(crate) kind: IntLoopKind,
    pub(crate) input_mask: u64,
    pub(crate) scalar_vm_regs: Box<[u32]>,
    pub(crate) arr_vm_regs: Box<[u32]>,
    pub(crate) arr_written_mask: u8,
    pub(crate) str_vm_regs: Box<[u32]>,
    pub(crate) uses_char_code_at: bool,
    pub(crate) globals: Box<[IntLoopGlobal]>,
    pub(crate) call_targets: Box<[u32]>,
    pub(crate) call_sites: Box<[IntLoopCallSite]>,
    pub(crate) ops: Box<[IntLoopOp]>,
    pub(crate) bail_meta: Box<[BailMeta]>,
    /// Start op index of each basic block.
    pub(crate) block_starts: Box<[u16]>,
    /// Bitmask of non-scratch VM scalar slots written in each basic block.
    pub(crate) block_written: Box<[u64]>,
    /// Basic block index for each op (so fallthrough merges track `block_written` accurately).
    pub(crate) op_block: Box<[u8]>,
}

/// Scans a finalized function's bytecode and compiles qualifying integer/array/string
/// counted loops into [`IntLoop`] plans.
pub(crate) fn try_compile_int_loops(
    bytecode: &Bytecode,
    register_count: u32,
    bindings: &[BindingLocator],
    ic: &[InlineCache],
    handlers: &[Handler],
    numeric_backedges: &[u32],
) -> Option<Box<[IntLoop]>> {
    let mut decoded: Vec<(u32, Instruction)> = Vec::new();
    let mut iter = InstructionIterator::new(bytecode);
    while let Some((pc, _opcode, instr)) = iter.next() {
        decoded.push((pc as u32, instr));
    }
    if decoded.is_empty() {
        return None;
    }

    enum Candidate {
        BottomInc {
            backedge_idx: usize,
            body_start: u32,
            is_le: bool,
            counter_reg: u32,
            limit_reg: u32,
        },
        TopJump {
            backedge_idx: usize,
            header_start: u32,
        },
    }

    let mut candidates = Vec::new();
    for (idx, &(pc, ref instr)) in decoded.iter().enumerate() {
        if numeric_backedges.contains(&pc) {
            continue;
        }
        match *instr {
            Instruction::LoopIncJumpIfLessThan {
                address,
                counter,
                limit,
            } if address.as_u32() < pc => {
                candidates.push(Candidate::BottomInc {
                    backedge_idx: idx,
                    body_start: address.as_u32(),
                    is_le: false,
                    counter_reg: u32::from(counter),
                    limit_reg: u32::from(limit),
                });
            }
            Instruction::LoopIncJumpIfLessThanOrEqual {
                address,
                counter,
                limit,
            } if address.as_u32() < pc => {
                candidates.push(Candidate::BottomInc {
                    backedge_idx: idx,
                    body_start: address.as_u32(),
                    is_le: true,
                    counter_reg: u32::from(counter),
                    limit_reg: u32::from(limit),
                });
            }
            Instruction::Jump { address } if address.as_u32() < pc => {
                candidates.push(Candidate::TopJump {
                    backedge_idx: idx,
                    header_start: address.as_u32(),
                });
            }
            _ => {}
        }
    }

    if candidates.is_empty() {
        return None;
    }

    let mut loops = Vec::new();
    for cand in candidates {
        let (backedge_idx, start_pc, backedge_info) = match cand {
            Candidate::BottomInc {
                backedge_idx,
                body_start,
                is_le,
                counter_reg,
                limit_reg,
            } => (
                backedge_idx,
                body_start,
                Some((is_le, counter_reg, limit_reg)),
            ),
            Candidate::TopJump {
                backedge_idx,
                header_start,
            } => (backedge_idx, header_start, None),
        };
        let backedge_pc = decoded[backedge_idx].0;
        let overlaps_handler = handlers
            .iter()
            .any(|h| h.start.as_u32() <= backedge_pc && h.end.as_u32() > start_pc);
        if overlaps_handler {
            continue;
        }
        let Ok(start_idx) = decoded.binary_search_by_key(&start_pc, |&(pc, _)| pc) else {
            continue;
        };
        if start_idx >= backedge_idx || backedge_idx - start_idx > MAX_BODY_OPS {
            continue;
        }
        let Some(&(exit_pc, _)) = decoded.get(backedge_idx + 1) else {
            continue;
        };
        if let Some(plan) = compile_single_int_loop(
            &decoded,
            start_idx,
            backedge_idx,
            backedge_pc,
            exit_pc,
            backedge_info,
            register_count,
            bindings,
            ic,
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

/// Returns the non-scratch VM scalar slot written by `op`, if any.
#[inline]
fn op_written_vm_slot(op: IntLoopOp, scalar_vm_regs: &[u32]) -> Option<u8> {
    let dst = match op {
        IntLoopOp::ConstI32 { dst, .. }
        | IntLoopOp::GlobalI32 { dst, .. }
        | IntLoopOp::Move { dst, .. }
        | IntLoopOp::Add { dst, .. }
        | IntLoopOp::AddImm { dst, .. }
        | IntLoopOp::Sub { dst, .. }
        | IntLoopOp::Mul { dst, .. }
        | IntLoopOp::DivExact { dst, .. }
        | IntLoopOp::ModPos { dst, .. }
        | IntLoopOp::Inc { dst, .. }
        | IntLoopOp::Dec { dst, .. }
        | IntLoopOp::ToInt32 { dst, .. }
        | IntLoopOp::BitAnd { dst, .. }
        | IntLoopOp::BitAndImm { dst, .. }
        | IntLoopOp::BitOr { dst, .. }
        | IntLoopOp::BitXor { dst, .. }
        | IntLoopOp::Shl { dst, .. }
        | IntLoopOp::ShlImm { dst, .. }
        | IntLoopOp::Shr { dst, .. }
        | IntLoopOp::ShrImm { dst, .. }
        | IntLoopOp::UShr { dst, .. }
        | IntLoopOp::LoadArrStrict { dst, .. }
        | IntLoopOp::LoadArrOrZero { dst, .. }
        | IntLoopOp::ArrLen { dst, .. }
        | IntLoopOp::StrLen { dst, .. }
        | IntLoopOp::StrCharCodeAt { dst, .. }
        | IntLoopOp::CallGlobal { dst, .. } => dst,
        IntLoopOp::BitNot { reg } => reg,
        IntLoopOp::StoreArr { .. }
        | IntLoopOp::Jump { .. }
        | IntLoopOp::JumpIfNotLt { .. }
        | IntLoopOp::JumpIfNotLe { .. }
        | IntLoopOp::JumpIfNotGt { .. }
        | IntLoopOp::JumpIfNotGe { .. }
        | IntLoopOp::ExitIfNotLt { .. }
        | IntLoopOp::ExitIfNotLe { .. }
        | IntLoopOp::ExitIfNotGt { .. }
        | IntLoopOp::ExitIfNotGe { .. } => return None,
    };
    if scalar_vm_regs[dst as usize] != SCRATCH_VM_REG {
        Some(dst)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn compile_single_int_loop(
    decoded: &[(u32, Instruction)],
    start_idx: usize,
    backedge_idx: usize,
    backedge_pc: u32,
    exit_pc: u32,
    bottom_inc: Option<(bool, u32, u32)>,
    register_count: u32,
    bindings: &[BindingLocator],
    ic: &[InlineCache],
) -> Option<IntLoop> {
    let body_slice = &decoded[start_idx..backedge_idx];
    let loop_start_pc = decoded[start_idx].0;

    // 1. Pre-scan to classify Array and String registers deterministically before lowering.
    let mut arr_vm_regs: Vec<u32> = Vec::new();
    let mut arr_written_mask: u8 = 0;
    let mut str_vm_regs: Vec<u32> = Vec::new();
    let mut uses_char_code_at = false;
    let mut jump_target_pcs: Vec<u32> = Vec::new();

    let add_arr = |arrs: &mut Vec<u32>, reg: u32| -> Option<u8> {
        if reg >= register_count {
            return None;
        }
        if let Some(pos) = arrs.iter().position(|&r| r == reg) {
            return Some(pos as u8);
        }
        if arrs.len() >= MAX_ARRS {
            return None;
        }
        let slot = arrs.len() as u8;
        arrs.push(reg);
        Some(slot)
    };
    let add_str = |strs: &mut Vec<u32>, reg: u32| -> Option<u8> {
        if reg >= register_count {
            return None;
        }
        if let Some(pos) = strs.iter().position(|&r| r == reg) {
            return Some(pos as u8);
        }
        if strs.len() >= MAX_STRS {
            return None;
        }
        let slot = strs.len() as u8;
        strs.push(reg);
        Some(slot)
    };

    for &(pc, ref instr) in body_slice {
        match *instr {
            Instruction::GetPropertyByValue {
                receiver, object, ..
            }
            | Instruction::GetPropertyByValuePush {
                receiver, object, ..
            } => {
                if u32::from(receiver) != u32::from(object) {
                    return None;
                }
                add_arr(&mut arr_vm_regs, u32::from(object))?;
            }
            Instruction::GetByValImm { object, .. } => {
                add_arr(&mut arr_vm_regs, u32::from(object))?;
            }
            Instruction::SetPropertyByValue {
                receiver, object, ..
            } => {
                if u32::from(receiver) != u32::from(object) {
                    return None;
                }
                let s = add_arr(&mut arr_vm_regs, u32::from(object))?;
                arr_written_mask |= 1u8 << s;
            }
            Instruction::PushMethodByName { value, ic_index } => {
                let ic_entry = ic.get(u32::from(ic_index) as usize)?;
                if ic_entry.name != crate::js_str!("charCodeAt") {
                    return None;
                }
                add_str(&mut str_vm_regs, u32::from(value))?;
                uses_char_code_at = true;
            }
            Instruction::CallMethod1 {
                object, ic_index, ..
            }
            | Instruction::CallMethod1Take {
                object, ic_index, ..
            } => {
                let ic_entry = ic.get(u32::from(ic_index) as usize)?;
                if ic_entry.name != crate::js_str!("charCodeAt") {
                    return None;
                }
                add_str(&mut str_vm_regs, u32::from(object))?;
                uses_char_code_at = true;
            }
            Instruction::Jump { address } => {
                let tgt = address.as_u32();
                if tgt <= pc || tgt > backedge_pc {
                    return None;
                }
                if tgt < backedge_pc && !jump_target_pcs.contains(&tgt) {
                    jump_target_pcs.push(tgt);
                }
            }
            Instruction::JumpIfNotLessThan { address, .. }
            | Instruction::JumpIfNotLessThanOrEqual { address, .. }
            | Instruction::JumpIfNotGreaterThan { address, .. }
            | Instruction::JumpIfNotGreaterThanOrEqual { address, .. } => {
                let tgt = address.as_u32();
                if tgt == exit_pc {
                    if bottom_inc.is_some() {
                        return None;
                    }
                } else if tgt > pc && tgt <= backedge_pc {
                    if tgt < backedge_pc && !jump_target_pcs.contains(&tgt) {
                        jump_target_pcs.push(tgt);
                    }
                } else {
                    return None;
                }
            }
            _ => {}
        }
    }

    // Disjointness between Array and String roles.
    for &r in &arr_vm_regs {
        if str_vm_regs.contains(&r) {
            return None;
        }
    }

    // Must actually use at least one array, string, or global IntExpr call to be worthwhile.
    let mut scalar_vm_regs: Vec<u32> = Vec::new();
    let mut globals: Vec<IntLoopGlobal> = Vec::new();
    let mut call_targets: Vec<u32> = Vec::new();
    let mut call_sites: Vec<IntLoopCallSite> = Vec::new();
    let mut ops: Vec<IntLoopOp> = Vec::new();
    let mut bail_meta: Vec<BailMeta> = Vec::new();

    // Pending jump patches: (op_idx, target_pc)
    let mut pending_jumps: Vec<(usize, u32)> = Vec::new();
    // Map bytecode PC -> op index
    let mut pc_to_op: HashMap<u32, u16> = HashMap::new();
    // Conservative defined_mask at forward merge points
    let mut incoming_defined: HashMap<u32, u64> = HashMap::new();

    let mut input_mask: u64 = 0;
    let mut defined_mask: u64 = 0;

    let get_scalar_slot = |scalar_regs: &mut Vec<u32>,
                           arr_regs: &[u32],
                           str_regs: &[u32],
                           vm_reg: u32|
     -> Option<u8> {
        if vm_reg >= register_count || arr_regs.contains(&vm_reg) || str_regs.contains(&vm_reg) {
            return None;
        }
        if let Some(pos) = scalar_regs.iter().position(|&r| r == vm_reg) {
            return Some(pos as u8);
        }
        if scalar_regs.len() >= MAX_SCALARS {
            return None;
        }
        let slot = scalar_regs.len() as u8;
        scalar_regs.push(vm_reg);
        Some(slot)
    };

    let alloc_scratch = |scalar_regs: &mut Vec<u32>, busy_mask: u64| -> Option<u8> {
        for (idx, &vm_reg) in scalar_regs.iter().enumerate() {
            if vm_reg == SCRATCH_VM_REG && (busy_mask >> idx) & 1 == 0 {
                return Some(idx as u8);
            }
        }
        if scalar_regs.len() >= MAX_SCALARS {
            return None;
        }
        let slot = scalar_regs.len() as u8;
        scalar_regs.push(SCRATCH_VM_REG);
        Some(slot)
    };

    let kind = if let Some((is_le, counter_reg, limit_reg)) = bottom_inc {
        let c_slot = get_scalar_slot(&mut scalar_vm_regs, &arr_vm_regs, &str_vm_regs, counter_reg)?;
        let l_slot = get_scalar_slot(&mut scalar_vm_regs, &arr_vm_regs, &str_vm_regs, limit_reg)?;
        input_mask |= (1u64 << c_slot) | (1u64 << l_slot);
        defined_mask |= (1u64 << c_slot) | (1u64 << l_slot);
        if is_le {
            IntLoopKind::BottomIncLe {
                counter: c_slot,
                limit: l_slot,
            }
        } else {
            IntLoopKind::BottomIncLt {
                counter: c_slot,
                limit: l_slot,
            }
        }
    } else {
        IntLoopKind::TopJump
    };

    // Simulated call stack and value stack for nested pure global calls & `str.charCodeAt(...)`.
    enum PendingCall {
        Global { ic_idx: u32, arg_start: usize },
        StrCharCodeAt { str_slot: u8, arg_start: usize },
    }
    let mut call_stack: Vec<PendingCall> = Vec::new();
    let mut val_stack: Vec<u8> = Vec::new();

    // Atomic expression guard: active while `call_stack` is non-empty OR a `LoadArrOrZero`
    // temp is awaiting its consuming bitwise op (`bin[k] |= rhs`). While active, intermediate
    // writes go into fresh scratch slots so NO VM register in `regs` is mutated before the
    // expression finishes; on any bailout inside the guard, we resume cleanly at `start_pc`.
    struct ExprGuard {
        start_pc: u32,
        start_op_idx: u16,
        /// Maps VM register -> scratch slot for temps written inside this expression.
        remap: HashMap<u32, u8>,
        /// If `Some(vm_reg)`, awaiting the consuming bitwise op on `LoadArrOrZero`'s destination.
        or_zero_vm_reg: Option<u32>,
    }
    let mut expr_guard: Option<ExprGuard> = None;

    let mut has_exit_branch = false;
    let mut has_useful_work = false;

    let mut bi = 0usize;
    while bi < body_slice.len() {
        let (pc, ref instr) = body_slice[bi];

        if let Some(&in_def) = incoming_defined.get(&pc) {
            if !call_stack.is_empty() || !val_stack.is_empty() || expr_guard.is_some() {
                return None;
            }
            defined_mask &= in_def;
        }

        let op_idx = u16::try_from(ops.len()).ok()?;
        pc_to_op.insert(pc, op_idx);

        // Helpers to read/write scalar registers respecting `expr_guard`.
        macro_rules! read_scalar {
            ($vm_reg:expr) => {{
                let r: u32 = $vm_reg;
                if let Some(ref g) = expr_guard
                    && let Some(&scratch) = g.remap.get(&r)
                {
                    scratch
                } else {
                    let s = get_scalar_slot(&mut scalar_vm_regs, &arr_vm_regs, &str_vm_regs, r)?;
                    if (defined_mask >> s) & 1 == 0 {
                        input_mask |= 1u64 << s;
                        defined_mask |= 1u64 << s;
                    }
                    s
                }
            }};
        }

        macro_rules! scratch_busy_mask {
            () => {{
                let mut m = 0u64;
                for &s in &val_stack {
                    m |= 1u64 << s;
                }
                if let Some(ref g) = expr_guard {
                    for &s in g.remap.values() {
                        m |= 1u64 << s;
                    }
                }
                m
            }};
        }

        macro_rules! write_scalar {
            ($vm_reg:expr, $allow_commit:expr) => {{
                let r: u32 = $vm_reg;
                if arr_vm_regs.contains(&r) || str_vm_regs.contains(&r) {
                    return None;
                }
                if !$allow_commit && let Some(ref mut g) = expr_guard {
                    if let Some(&existing) = g.remap.get(&r)
                        && !val_stack.contains(&existing)
                    {
                        existing
                    } else {
                        let mut busy = 0u64;
                        for &s in &val_stack {
                            busy |= 1u64 << s;
                        }
                        for &s in g.remap.values() {
                            busy |= 1u64 << s;
                        }
                        let sc = alloc_scratch(&mut scalar_vm_regs, busy)?;
                        g.remap.insert(r, sc);
                        sc
                    }
                } else {
                    let s = get_scalar_slot(&mut scalar_vm_regs, &arr_vm_regs, &str_vm_regs, r)?;
                    defined_mask |= 1u64 << s;
                    s
                }
            }};
        }

        macro_rules! emit_op {
            ($op:expr) => {{
                let (b_pc, b_flush) = if let Some(ref g) = expr_guard {
                    (g.start_pc, g.start_op_idx)
                } else {
                    (pc, ops.len() as u16)
                };
                ops.push($op);
                bail_meta.push(BailMeta {
                    pc: b_pc,
                    flush_until_op: b_flush,
                });
            }};
        }

        match *instr {
            Instruction::IncrementLoopIteration => {
                if bottom_inc.is_some() || expr_guard.is_some() {
                    return None;
                }
            }
            Instruction::StoreZero { dst } => {
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ConstI32 { dst: d, val: 0 });
            }
            Instruction::StoreOne { dst } => {
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ConstI32 { dst: d, val: 1 });
            }
            Instruction::StoreInt8 { dst, value } => {
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ConstI32 {
                    dst: d,
                    val: i32::from(value),
                });
            }
            Instruction::StoreInt16 { dst, value } => {
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ConstI32 {
                    dst: d,
                    val: i32::from(value),
                });
            }
            Instruction::StoreInt32 { dst, value } => {
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ConstI32 { dst: d, val: value });
            }
            Instruction::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } => {
                let b_idx = u32::from(binding_index);
                let i_idx = u32::from(ic_index);
                if !bindings.get(b_idx as usize)?.is_global() {
                    return None;
                }
                let g_slot = if let Some(pos) = globals.iter().position(|g| g.ic_idx == i_idx) {
                    pos as u8
                } else {
                    if globals.len() >= MAX_GLOBALS {
                        return None;
                    }
                    let slot = globals.len() as u8;
                    globals.push(IntLoopGlobal { ic_idx: i_idx });
                    slot
                };
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::GlobalI32 {
                    dst: d,
                    global: g_slot,
                });
                has_useful_work = true;
            }
            Instruction::Move { dst, src } | Instruction::MoveTake { dst, src } => {
                let s = read_scalar!(u32::from(src));
                let d = write_scalar!(u32::from(dst), false);
                if d != s {
                    emit_op!(IntLoopOp::Move { dst: d, src: s });
                }
            }
            Instruction::Add { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::Add { dst: d, a, b });
            }
            Instruction::AddImm { dst, lhs, rhs } => {
                let s = read_scalar!(u32::from(lhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::AddImm {
                    dst: d,
                    src: s,
                    imm: rhs,
                });
            }
            Instruction::Sub { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::Sub { dst: d, a, b });
            }
            Instruction::Mul { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::Mul { dst: d, a, b });
            }
            Instruction::Div { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::DivExact { dst: d, a, b });
            }
            Instruction::Mod { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ModPos { dst: d, a, b });
            }
            Instruction::Inc { dst, src } => {
                let s = read_scalar!(u32::from(src));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::Inc { dst: d, src: s });
            }
            Instruction::Dec { dst, src } => {
                let s = read_scalar!(u32::from(src));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::Dec { dst: d, src: s });
            }
            Instruction::ToInt32 { dst, src } => {
                let s = read_scalar!(u32::from(src));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ToInt32 { dst: d, src: s });
            }
            Instruction::BitNot { value } => {
                let v = read_scalar!(u32::from(value));
                let d = write_scalar!(u32::from(value), false);
                if d != v {
                    emit_op!(IntLoopOp::Move { dst: d, src: v });
                }
                emit_op!(IntLoopOp::BitNot { reg: d });
            }
            Instruction::BitAnd { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let commits_or_zero = call_stack.is_empty()
                    && expr_guard
                        .as_ref()
                        .is_some_and(|g| g.or_zero_vm_reg == Some(u32::from(dst)));
                let d = write_scalar!(u32::from(dst), commits_or_zero);
                emit_op!(IntLoopOp::BitAnd { dst: d, a, b });
                if commits_or_zero {
                    expr_guard = None;
                }
            }
            Instruction::BitAndImm { dst, lhs, rhs } => {
                let s = read_scalar!(u32::from(lhs));
                let commits_or_zero = call_stack.is_empty()
                    && expr_guard
                        .as_ref()
                        .is_some_and(|g| g.or_zero_vm_reg == Some(u32::from(dst)));
                let d = write_scalar!(u32::from(dst), commits_or_zero);
                emit_op!(IntLoopOp::BitAndImm {
                    dst: d,
                    src: s,
                    imm: rhs,
                });
                if commits_or_zero {
                    expr_guard = None;
                }
            }
            Instruction::BitOr { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let commits_or_zero = call_stack.is_empty()
                    && expr_guard
                        .as_ref()
                        .is_some_and(|g| g.or_zero_vm_reg == Some(u32::from(dst)));
                let d = write_scalar!(u32::from(dst), commits_or_zero);
                emit_op!(IntLoopOp::BitOr { dst: d, a, b });
                if commits_or_zero {
                    expr_guard = None;
                }
            }
            Instruction::BitXor { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let commits_or_zero = call_stack.is_empty()
                    && expr_guard
                        .as_ref()
                        .is_some_and(|g| g.or_zero_vm_reg == Some(u32::from(dst)));
                let d = write_scalar!(u32::from(dst), commits_or_zero);
                emit_op!(IntLoopOp::BitXor { dst: d, a, b });
                if commits_or_zero {
                    expr_guard = None;
                }
            }
            Instruction::ShiftLeft { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::Shl { dst: d, a, b });
            }
            Instruction::ShiftLeftImm { dst, lhs, rhs } => {
                let s = read_scalar!(u32::from(lhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ShlImm {
                    dst: d,
                    src: s,
                    shift: rhs & 0x1f,
                });
            }
            Instruction::ShiftRight { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::Shr { dst: d, a, b });
            }
            Instruction::ShiftRightImm { dst, lhs, rhs } => {
                let s = read_scalar!(u32::from(lhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::ShrImm {
                    dst: d,
                    src: s,
                    shift: rhs & 0x1f,
                });
            }
            Instruction::UnsignedShiftRight { dst, lhs, rhs } => {
                let a = read_scalar!(u32::from(lhs));
                let b = read_scalar!(u32::from(rhs));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::UShr { dst: d, a, b });
            }
            Instruction::GetPropertyByValue {
                dst,
                key,
                receiver,
                object,
            } => {
                if u32::from(receiver) != u32::from(object) {
                    return None;
                }
                let arr_slot = arr_vm_regs.iter().position(|&r| r == u32::from(object))? as u8;
                let idx_slot = read_scalar!(u32::from(key));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::LoadArrStrict {
                    dst: d,
                    arr: arr_slot,
                    idx: idx_slot,
                    offset: 0,
                });
                has_useful_work = true;
            }
            Instruction::GetPropertyByValuePush {
                dst,
                key,
                receiver,
                object,
            } => {
                if u32::from(receiver) != u32::from(object) {
                    return None;
                }
                let arr_slot = arr_vm_regs.iter().position(|&r| r == u32::from(object))? as u8;
                let idx_slot = read_scalar!(u32::from(key));
                let dst_reg = u32::from(dst);
                // Detect compound bitwise assignment (`arr[k] |= rhs`, `&=`, `^=`):
                // `dst` is unread until a bitwise op in the same basic block that overwrites `dst`.
                let consumed_by_bitwise = expr_guard.is_none()
                    && call_stack.is_empty()
                    && is_consumed_by_bitwise_in_block(body_slice, bi + 1, dst_reg);
                if consumed_by_bitwise {
                    let guard_start = ops.len() as u16;
                    expr_guard = Some(ExprGuard {
                        start_pc: pc,
                        start_op_idx: guard_start,
                        remap: HashMap::new(),
                        or_zero_vm_reg: Some(dst_reg),
                    });
                    let d = write_scalar!(dst_reg, false);
                    emit_op!(IntLoopOp::LoadArrOrZero {
                        dst: d,
                        arr: arr_slot,
                        idx: idx_slot,
                    });
                } else {
                    let d = write_scalar!(dst_reg, false);
                    emit_op!(IntLoopOp::LoadArrStrict {
                        dst: d,
                        arr: arr_slot,
                        idx: idx_slot,
                        offset: 0,
                    });
                }
                has_useful_work = true;
            }
            Instruction::GetByValImm {
                dst,
                key,
                object,
                offset,
                is_sub,
            } => {
                let arr_slot = arr_vm_regs.iter().position(|&r| r == u32::from(object))? as u8;
                let signed_off = if is_sub != 0 {
                    offset.checked_neg()?
                } else {
                    offset
                };
                let idx_slot = read_scalar!(u32::from(key));
                let d = write_scalar!(u32::from(dst), false);
                emit_op!(IntLoopOp::LoadArrStrict {
                    dst: d,
                    arr: arr_slot,
                    idx: idx_slot,
                    offset: signed_off,
                });
                has_useful_work = true;
            }
            Instruction::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
            } => {
                if expr_guard.is_some() || !call_stack.is_empty() {
                    return None;
                }
                if u32::from(receiver) != u32::from(object) {
                    return None;
                }
                let arr_slot = arr_vm_regs.iter().position(|&r| r == u32::from(object))? as u8;
                let idx_slot = read_scalar!(u32::from(key));
                let val_slot = read_scalar!(u32::from(value));
                emit_op!(IntLoopOp::StoreArr {
                    arr: arr_slot,
                    idx: idx_slot,
                    val: val_slot,
                });
                has_useful_work = true;
            }
            Instruction::GetLengthProperty { dst, value, .. } => {
                let vreg = u32::from(value);
                if let Some(str_slot) = str_vm_regs.iter().position(|&r| r == vreg) {
                    let d = write_scalar!(u32::from(dst), false);
                    emit_op!(IntLoopOp::StrLen {
                        dst: d,
                        str_slot: str_slot as u8,
                    });
                } else if let Some(arr_slot) = arr_vm_regs.iter().position(|&r| r == vreg) {
                    let d = write_scalar!(u32::from(dst), false);
                    emit_op!(IntLoopOp::ArrLen {
                        dst: d,
                        arr: arr_slot as u8,
                    });
                } else {
                    return None;
                }
                has_useful_work = true;
            }
            Instruction::GetPropertyByName {
                dst,
                value,
                ic_index,
            } => {
                let ic_entry = ic.get(u32::from(ic_index) as usize)?;
                if ic_entry.name != crate::js_str!("length") {
                    return None;
                }
                let vreg = u32::from(value);
                if let Some(str_slot) = str_vm_regs.iter().position(|&r| r == vreg) {
                    let d = write_scalar!(u32::from(dst), false);
                    emit_op!(IntLoopOp::StrLen {
                        dst: d,
                        str_slot: str_slot as u8,
                    });
                } else if let Some(arr_slot) = arr_vm_regs.iter().position(|&r| r == vreg) {
                    let d = write_scalar!(u32::from(dst), false);
                    emit_op!(IntLoopOp::ArrLen {
                        dst: d,
                        arr: arr_slot as u8,
                    });
                } else {
                    return None;
                }
                has_useful_work = true;
            }
            Instruction::PushMethodByName { value, ic_index } => {
                let ic_entry = ic.get(u32::from(ic_index) as usize)?;
                if ic_entry.name != crate::js_str!("charCodeAt") {
                    return None;
                }
                let str_slot = str_vm_regs.iter().position(|&r| r == u32::from(value))? as u8;
                if expr_guard.is_none() {
                    expr_guard = Some(ExprGuard {
                        start_pc: pc,
                        start_op_idx: ops.len() as u16,
                        remap: HashMap::new(),
                        or_zero_vm_reg: None,
                    });
                }
                call_stack.push(PendingCall::StrCharCodeAt {
                    str_slot,
                    arg_start: val_stack.len(),
                });
                has_useful_work = true;
            }
            Instruction::CallMethod1 {
                dst,
                object,
                ic_index,
                arg,
            }
            | Instruction::CallMethod1Take {
                dst,
                object,
                ic_index,
                arg,
            } => {
                let ic_entry = ic.get(u32::from(ic_index) as usize)?;
                if ic_entry.name != crate::js_str!("charCodeAt") {
                    return None;
                }
                let str_slot = str_vm_regs.iter().position(|&r| r == u32::from(object))? as u8;
                let idx_slot = read_scalar!(u32::from(arg));
                let dst_raw = u32::from(dst);
                let d = if dst_raw == u32::MAX {
                    alloc_scratch(&mut scalar_vm_regs, scratch_busy_mask!())?
                } else {
                    write_scalar!(dst_raw, false)
                };
                emit_op!(IntLoopOp::StrCharCodeAt {
                    dst: d,
                    str_slot,
                    idx: idx_slot,
                });
                has_useful_work = true;
            }
            Instruction::PushGlobalFunc {
                binding_index,
                ic_index,
            } => {
                let b_idx = u32::from(binding_index);
                let i_idx = u32::from(ic_index);
                if !bindings.get(b_idx as usize)?.is_global() {
                    return None;
                }
                if expr_guard.is_none() {
                    expr_guard = Some(ExprGuard {
                        start_pc: pc,
                        start_op_idx: ops.len() as u16,
                        remap: HashMap::new(),
                        or_zero_vm_reg: None,
                    });
                }
                call_stack.push(PendingCall::Global {
                    ic_idx: i_idx,
                    arg_start: val_stack.len(),
                });
                has_useful_work = true;
            }
            Instruction::PushFromRegister { src } | Instruction::PushFromRegisterTake { src } => {
                if call_stack.is_empty() {
                    return None;
                }
                let s = read_scalar!(u32::from(src));
                val_stack.push(s);
            }
            Instruction::Call { argument_count } => {
                let argc = u32::from(argument_count) as usize;
                let pending = call_stack.pop()?;
                let arg_start = match pending {
                    PendingCall::Global { arg_start, .. }
                    | PendingCall::StrCharCodeAt { arg_start, .. } => arg_start,
                };
                if val_stack.len() != arg_start + argc {
                    return None;
                }

                // Peek at the next instruction to see if result pops into a register or discards.
                let next_pop = body_slice
                    .get(bi + 1)
                    .and_then(|&(_, ref next_i)| match *next_i {
                        Instruction::PopIntoRegister { dst } => Some(Some(u32::from(dst))),
                        Instruction::Pop => Some(None),
                        _ => None,
                    });
                // Only fuse `PopIntoRegister`/`Pop` when the target is not a jump target.
                let next_is_jump_target = body_slice
                    .get(bi + 1)
                    .is_some_and(|&(npc, _)| jump_target_pcs.contains(&npc));
                let pop_dst = if next_is_jump_target { None } else { next_pop };

                let finishes_guard = call_stack.is_empty()
                    && expr_guard
                        .as_ref()
                        .is_some_and(|g| g.or_zero_vm_reg.is_none());

                let res_slot = match pop_dst {
                    Some(Some(vm_dst)) => {
                        bi += 1;
                        write_scalar!(vm_dst, finishes_guard)
                    }
                    Some(None) => {
                        bi += 1;
                        alloc_scratch(&mut scalar_vm_regs, scratch_busy_mask!())?
                    }
                    None => {
                        if call_stack.is_empty() {
                            // Unconsumed value left on VM stack outside any enclosing call.
                            return None;
                        }
                        let sc = alloc_scratch(&mut scalar_vm_regs, scratch_busy_mask!())?;
                        val_stack.push(sc);
                        sc
                    }
                };

                match pending {
                    PendingCall::StrCharCodeAt { str_slot, .. } => {
                        if argc != 1 {
                            return None;
                        }
                        let idx_slot = if pop_dst.is_none() {
                            // We just pushed `res_slot`, so arg0 is at `arg_start`.
                            let arg0 = val_stack[arg_start];
                            val_stack.drain(arg_start..arg_start + 1);
                            arg0
                        } else {
                            val_stack.pop()?
                        };
                        emit_op!(IntLoopOp::StrCharCodeAt {
                            dst: res_slot,
                            str_slot,
                            idx: idx_slot,
                        });
                    }
                    PendingCall::Global { ic_idx, .. } => {
                        if argc > MAX_CALL_ARGS || call_sites.len() >= MAX_CALL_SITES {
                            return None;
                        }
                        let callee_name = &ic.get(ic_idx as usize)?.name;
                        let target_idx = if let Some(pos) = call_targets
                            .iter()
                            .position(|&existing| &ic[existing as usize].name == callee_name)
                        {
                            pos as u8
                        } else {
                            if call_targets.len() >= MAX_CALL_TARGETS {
                                return None;
                            }
                            let idx = call_targets.len() as u8;
                            call_targets.push(ic_idx);
                            idx
                        };
                        let mut args = [0u8; MAX_CALL_ARGS];
                        for (k, slot_out) in args[..argc].iter_mut().enumerate() {
                            *slot_out = val_stack[arg_start + k];
                        }
                        if pop_dst.is_none() {
                            // Replace the args slice with `res_slot` (already pushed at end).
                            val_stack.drain(arg_start..arg_start + argc);
                        } else {
                            val_stack.truncate(arg_start);
                        }
                        let site_idx = call_sites.len() as u8;
                        call_sites.push(IntLoopCallSite {
                            target: target_idx,
                            argc: argc as u8,
                            args,
                        });
                        emit_op!(IntLoopOp::CallGlobal {
                            dst: res_slot,
                            site: site_idx,
                        });
                    }
                }

                if finishes_guard {
                    expr_guard = None;
                }
            }
            Instruction::Jump { address } => {
                if !call_stack.is_empty() || !val_stack.is_empty() || expr_guard.is_some() {
                    return None;
                }
                let tgt = address.as_u32();
                if tgt <= pc || tgt > backedge_pc {
                    return None;
                }
                incoming_defined
                    .entry(tgt)
                    .and_modify(|m| *m &= defined_mask)
                    .or_insert(defined_mask);
                pending_jumps.push((ops.len(), tgt));
                emit_op!(IntLoopOp::Jump {
                    target_op: 0,
                    target_block: 0,
                });
            }
            Instruction::JumpIfNotLessThan { address, lhs, rhs }
            | Instruction::JumpIfNotLessThanOrEqual { address, lhs, rhs }
            | Instruction::JumpIfNotGreaterThan { address, lhs, rhs }
            | Instruction::JumpIfNotGreaterThanOrEqual { address, lhs, rhs } => {
                if !call_stack.is_empty() || !val_stack.is_empty() || expr_guard.is_some() {
                    return None;
                }
                let l = read_scalar!(u32::from(lhs));
                let r = read_scalar!(u32::from(rhs));
                let tgt = address.as_u32();
                if tgt == exit_pc {
                    has_exit_branch = true;
                    let op = match *instr {
                        Instruction::JumpIfNotLessThan { .. } => {
                            IntLoopOp::ExitIfNotLt { lhs: l, rhs: r }
                        }
                        Instruction::JumpIfNotLessThanOrEqual { .. } => {
                            IntLoopOp::ExitIfNotLe { lhs: l, rhs: r }
                        }
                        Instruction::JumpIfNotGreaterThan { .. } => {
                            IntLoopOp::ExitIfNotGt { lhs: l, rhs: r }
                        }
                        Instruction::JumpIfNotGreaterThanOrEqual { .. } => {
                            IntLoopOp::ExitIfNotGe { lhs: l, rhs: r }
                        }
                        _ => unreachable!(),
                    };
                    emit_op!(op);
                } else if tgt > pc && tgt <= backedge_pc {
                    incoming_defined
                        .entry(tgt)
                        .and_modify(|m| *m &= defined_mask)
                        .or_insert(defined_mask);
                    pending_jumps.push((ops.len(), tgt));
                    let op = match *instr {
                        Instruction::JumpIfNotLessThan { .. } => IntLoopOp::JumpIfNotLt {
                            target_op: 0,
                            target_block: 0,
                            lhs: l,
                            rhs: r,
                        },
                        Instruction::JumpIfNotLessThanOrEqual { .. } => IntLoopOp::JumpIfNotLe {
                            target_op: 0,
                            target_block: 0,
                            lhs: l,
                            rhs: r,
                        },
                        Instruction::JumpIfNotGreaterThan { .. } => IntLoopOp::JumpIfNotGt {
                            target_op: 0,
                            target_block: 0,
                            lhs: l,
                            rhs: r,
                        },
                        Instruction::JumpIfNotGreaterThanOrEqual { .. } => IntLoopOp::JumpIfNotGe {
                            target_op: 0,
                            target_block: 0,
                            lhs: l,
                            rhs: r,
                        },
                        _ => unreachable!(),
                    };
                    emit_op!(op);
                } else {
                    return None;
                }
            }
            _ => return None,
        }

        bi += 1;
    }

    if !call_stack.is_empty()
        || !val_stack.is_empty()
        || expr_guard.is_some()
        || ops.is_empty()
        || !has_useful_work
        || (arr_vm_regs.is_empty() && str_vm_regs.is_empty() && ops.len() < 2)
    {
        return None;
    }
    if matches!(kind, IntLoopKind::TopJump) && !has_exit_branch {
        return None;
    }

    // Also allow jumps targeting `backedge_pc` (jumping straight to the end of the body).
    let end_op = u16::try_from(ops.len()).ok()?;
    pc_to_op.insert(backedge_pc, end_op);

    // 2. Partition `ops` into basic blocks for exact O(1) per-block write-mask tracking.
    let mut is_block_start = vec![false; ops.len() + 1];
    is_block_start[0] = true;
    for &(jump_op_idx, target_pc) in &pending_jumps {
        let target_op = *pc_to_op.get(&target_pc)? as usize;
        is_block_start[target_op] = true;
        if jump_op_idx + 1 < ops.len() {
            is_block_start[jump_op_idx + 1] = true;
        }
    }
    let mut block_starts: Vec<u16> = Vec::new();
    let mut op_to_block: Vec<u8> = vec![0; ops.len() + 1];
    let mut cur_blk: u8 = 0;
    for i in 0..=ops.len() {
        if is_block_start[i] {
            if block_starts.len() >= MAX_BLOCKS {
                return None;
            }
            cur_blk = block_starts.len() as u8;
            block_starts.push(i as u16);
        }
        op_to_block[i] = cur_blk;
    }

    // Patch jump targets with `(target_op, target_block)`.
    for (jump_op_idx, target_pc) in pending_jumps {
        let target_op = *pc_to_op.get(&target_pc)?;
        let target_block = op_to_block[target_op as usize];
        match &mut ops[jump_op_idx] {
            IntLoopOp::Jump {
                target_op: t,
                target_block: tb,
            }
            | IntLoopOp::JumpIfNotLt {
                target_op: t,
                target_block: tb,
                ..
            }
            | IntLoopOp::JumpIfNotLe {
                target_op: t,
                target_block: tb,
                ..
            }
            | IntLoopOp::JumpIfNotGt {
                target_op: t,
                target_block: tb,
                ..
            }
            | IntLoopOp::JumpIfNotGe {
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

    // Compute per-block written VM scalar masks.
    let mut block_written = vec![0u64; block_starts.len()];
    let mut op_block = vec![0u8; ops.len()];
    for (idx, &op) in ops.iter().enumerate() {
        let b = op_to_block[idx];
        op_block[idx] = b;
        if let Some(slot) = op_written_vm_slot(op, &scalar_vm_regs) {
            block_written[b as usize] |= 1u64 << slot;
        }
    }

    Some(IntLoop {
        header_pc: loop_start_pc,
        backedge_pc,
        exit_pc,
        kind,
        input_mask,
        scalar_vm_regs: scalar_vm_regs.into_boxed_slice(),
        arr_vm_regs: arr_vm_regs.into_boxed_slice(),
        arr_written_mask,
        str_vm_regs: str_vm_regs.into_boxed_slice(),
        uses_char_code_at,
        globals: globals.into_boxed_slice(),
        call_targets: call_targets.into_boxed_slice(),
        call_sites: call_sites.into_boxed_slice(),
        ops: ops.into_boxed_slice(),
        bail_meta: bail_meta.into_boxed_slice(),
        block_starts: block_starts.into_boxed_slice(),
        block_written: block_written.into_boxed_slice(),
        op_block: op_block.into_boxed_slice(),
    })
}

/// Runtime view of one deduplicated JS `Array` object (`DenseI32` or read-only `HoleyDenseI32`).
#[derive(Clone, Copy)]
struct ArrView {
    vm_reg: u32,
    obj_id: usize,
    is_holey: bool,
    needs_mut: bool,
    ptr_dense: *mut i32,
    ptr_holey: *const Option<i32>,
    len: usize,
    cap: usize,
    synced_len: usize,
    js_len: u32,
    initial_js_len: u32,
}

impl ArrView {
    const EMPTY: Self = Self {
        vm_reg: 0,
        obj_id: 0,
        is_holey: false,
        needs_mut: false,
        ptr_dense: std::ptr::null_mut(),
        ptr_holey: std::ptr::null(),
        len: 0,
        cap: 0,
        synced_len: 0,
        js_len: 0,
        initial_js_len: 0,
    };

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn load_strict(&self, idx: usize) -> Option<i64> {
        if idx >= self.len {
            return None;
        }
        if self.is_holey {
            unsafe { (*self.ptr_holey.add(idx)).map(i64::from) }
        } else {
            Some(i64::from(unsafe { *self.ptr_dense.add(idx) }))
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn load_or_zero(&self, idx: usize) -> i64 {
        if idx >= self.len {
            return 0;
        }
        if self.is_holey {
            unsafe { (*self.ptr_holey.add(idx)).map_or(0, i64::from) }
        } else {
            i64::from(unsafe { *self.ptr_dense.add(idx) })
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_and_push_dense_i32(&mut self, stack: &[JsValue], rp: usize, val: i32) -> bool {
        // SAFETY: `stack[rp + self.vm_reg]` was validated as an extensible non-prototype
        // default-shape `Array` with `DenseI32` storage, deduplicated across all slots.
        let Some(obj) =
            unsafe { stack.get_unchecked(rp + self.vm_reg as usize) }.as_object_borrowed()
        else {
            return false;
        };
        let borrowed = unsafe { obj.as_mut_fast() };
        let props = borrowed.properties_mut();
        if self.len > self.synced_len
            && let IndexedProperties::DenseI32(ref mut vec) = props.indexed_properties
        {
            unsafe { vec.set_len(self.len) };
            self.synced_len = self.len;
        }
        if !props.indexed_properties.push_dense(&JsValue::new(val)) {
            return false;
        }
        if let IndexedProperties::DenseI32(ref mut vec) = props.indexed_properties {
            let new_len = vec.len();
            if new_len as u32 > self.js_len {
                self.js_len = new_len as u32;
            }
            if self.js_len > self.initial_js_len {
                props.storage[0] = self.js_len.into();
                self.initial_js_len = self.js_len;
            }
            self.ptr_dense = vec.as_mut_ptr();
            self.len = new_len;
            self.cap = vec.capacity();
            self.synced_len = new_len;
            true
        } else {
            false
        }
    }
}

/// Flushes buffered `ThinVec` lengths and JS `Array.length` slots for all mutated arrays.
#[inline]
fn sync_written_arrs(unique_arrs: &[ArrView], stack: &[JsValue], rp: usize) {
    for view in unique_arrs {
        if !view.needs_mut || (view.len == view.synced_len && view.js_len == view.initial_js_len) {
            continue;
        }
        let Some(obj) =
            unsafe { stack.get_unchecked(rp + view.vm_reg as usize) }.as_object_borrowed()
        else {
            continue;
        };
        let borrowed = unsafe { obj.as_mut_fast() };
        let props = borrowed.properties_mut();
        if view.len != view.synced_len
            && let IndexedProperties::DenseI32(ref mut vec) = props.indexed_properties
        {
            unsafe { vec.set_len(view.len) };
        }
        if view.js_len != view.initial_js_len {
            props.storage[0] = view.js_len.into();
        }
    }
}

/// Runtime view of one read-only flattened `JsString`.
#[derive(Clone, Copy)]
struct StrView {
    ptr: *const u8,
    len: usize,
    is_latin1: bool,
}

impl StrView {
    const EMPTY: Self = Self {
        ptr: std::ptr::null(),
        len: 0,
        is_latin1: true,
    };

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn code_unit_at(&self, idx: usize) -> i64 {
        if self.is_latin1 {
            i64::from(unsafe { *self.ptr.add(idx) })
        } else {
            #[allow(clippy::cast_ptr_alignment)]
            i64::from(unsafe { *self.ptr.cast::<u16>().add(idx) })
        }
    }
}

/// Dispatch kind for a pre-validated global `IntExprProgram` call target.
#[derive(Clone, Copy)]
enum ResolvedCallKind {
    WrapAdd32,
    Rotl32,
    Flat(*const FlatIntExpr),
    Generic(*const CodeBlock, *const IntExprProgram),
}

/// Pre-validated global `IntExprProgram` call target resolved once at loop entry.
#[derive(Clone, Copy)]
struct ResolvedCall {
    kind: ResolvedCallKind,
    param_count: u8,
}

impl ResolvedCall {
    const EMPTY: Self = Self {
        kind: ResolvedCallKind::WrapAdd32,
        param_count: 0,
    };
}

#[cold]
#[inline(never)]
fn flush_written_registers(
    plan: &IntLoop,
    regs: &[i64; MAX_SCALARS],
    stack: &mut [JsValue],
    rp: usize,
    mut mask: u64,
) {
    while mask != 0 {
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let vm_reg = plan.scalar_vm_regs[slot];
        if vm_reg == SCRATCH_VM_REG {
            continue;
        }
        let val = int_expr::i64_to_js_value(regs[slot]);
        unsafe {
            *stack.get_unchecked_mut(rp + vm_reg as usize) = val;
        }
    }
}

#[cold]
#[inline(never)]
fn flush_prefix_and_written(
    plan: &IntLoop,
    regs: &[i64; MAX_SCALARS],
    stack: &mut [JsValue],
    rp: usize,
    written_so_far: u64,
    cur_block: u8,
    until_op: usize,
) {
    let mut mask = written_so_far;
    let start = plan.block_starts[cur_block as usize] as usize;
    for &op in &plan.ops[start..until_op] {
        if let Some(slot) = op_written_vm_slot(op, &plan.scalar_vm_regs) {
            mask |= 1u64 << slot;
        }
    }
    flush_written_registers(plan, regs, stack, rp, mask);
}

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn rget(regs: *mut i64, slot: u8) -> i64 {
    unsafe { *regs.add(slot as usize) }
}

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn rset(regs: *mut i64, slot: u8, val: i64) {
    unsafe { *regs.add(slot as usize) = val };
}

/// Checks if a `GetPropertyByValuePush` destination register `dst_reg` is only
/// consumed by a bitwise op that overwrites `dst_reg` within the same basic block.
fn is_consumed_by_bitwise_in_block(
    body_slice: &[(u32, Instruction)],
    start_bi: usize,
    dst_reg: u32,
) -> bool {
    for &(_, ref instr) in &body_slice[start_bi..] {
        match *instr {
            Instruction::Jump { .. }
            | Instruction::JumpIfNotLessThan { .. }
            | Instruction::JumpIfNotLessThanOrEqual { .. }
            | Instruction::JumpIfNotGreaterThan { .. }
            | Instruction::JumpIfNotGreaterThanOrEqual { .. }
            | Instruction::SetPropertyByValue { .. } => return false,
            Instruction::BitOr { dst, lhs, rhs }
            | Instruction::BitAnd { dst, lhs, rhs }
            | Instruction::BitXor { dst, lhs, rhs } => {
                if u32::from(dst) == dst_reg
                    && (u32::from(lhs) == dst_reg || u32::from(rhs) == dst_reg)
                {
                    return true;
                }
                if u32::from(lhs) == dst_reg || u32::from(rhs) == dst_reg {
                    return false;
                }
            }
            Instruction::BitAndImm { dst, lhs, .. } => {
                if u32::from(dst) == dst_reg && u32::from(lhs) == dst_reg {
                    return true;
                }
                if u32::from(lhs) == dst_reg {
                    return false;
                }
            }
            // Any earlier read or overwrite of `dst_reg` disqualifies `LoadArrOrZero`.
            Instruction::Move { dst, src }
            | Instruction::MoveTake { dst, src }
            | Instruction::AddImm { dst, lhs: src, .. }
            | Instruction::ShiftLeftImm { dst, lhs: src, .. }
            | Instruction::ShiftRightImm { dst, lhs: src, .. }
            | Instruction::ToInt32 { dst, src }
            | Instruction::Inc { dst, src }
            | Instruction::Dec { dst, src } => {
                if u32::from(src) == dst_reg || u32::from(dst) == dst_reg {
                    return false;
                }
            }
            Instruction::PushFromRegister { src } | Instruction::PushFromRegisterTake { src } => {
                if u32::from(src) == dst_reg {
                    return false;
                }
            }
            Instruction::Add { dst, lhs, rhs }
            | Instruction::Sub { dst, lhs, rhs }
            | Instruction::Mul { dst, lhs, rhs }
            | Instruction::Div { dst, lhs, rhs }
            | Instruction::Mod { dst, lhs, rhs }
            | Instruction::ShiftLeft { dst, lhs, rhs }
            | Instruction::ShiftRight { dst, lhs, rhs }
            | Instruction::UnsignedShiftRight { dst, lhs, rhs } => {
                if u32::from(lhs) == dst_reg
                    || u32::from(rhs) == dst_reg
                    || u32::from(dst) == dst_reg
                {
                    return false;
                }
            }
            Instruction::StoreZero { dst }
            | Instruction::StoreOne { dst }
            | Instruction::StoreInt8 { dst, .. }
            | Instruction::StoreInt16 { dst, .. }
            | Instruction::StoreInt32 { dst, .. }
            | Instruction::GetNameGlobal { dst, .. }
            | Instruction::GetLengthProperty { dst, .. }
            | Instruction::GetPropertyByName { dst, .. }
            | Instruction::PopIntoRegister { dst } => {
                if u32::from(dst) == dst_reg {
                    return false;
                }
            }
            Instruction::GetPropertyByValue { dst, key, .. }
            | Instruction::GetPropertyByValuePush { dst, key, .. }
            | Instruction::GetByValImm { dst, key, .. } => {
                if u32::from(dst) == dst_reg || u32::from(key) == dst_reg {
                    return false;
                }
            }
            Instruction::CallMethod1 { dst, arg, .. }
            | Instruction::CallMethod1Take { dst, arg, .. } => {
                if u32::from(dst) == dst_reg || u32::from(arg) == dst_reg {
                    return false;
                }
            }
            _ => {}
        }
    }
    false
}

/// Sentinel for `env_tag` in [`try_exec_int_loop`] indicating a non-fast (materialized) frame.
pub(crate) const ENV_TAG_SLOW_FRAME: usize = 1;

/// Attempts to execute a precompiled [`IntLoop`] at `backedge_pc`.
///
/// `env_tag` encodes the active frame's environment pointer so the call fits in 6 registers:
/// - `0`: fast frame with null `cur_env_ptr` (global environment only)
/// - `ENV_TAG_SLOW_FRAME` (`1`): materialized `CallFrame` (`ctx.vm.frame().environments`)
/// - otherwise: aligned `*const EnvironmentStack` of the fast closure frame.
///
/// Returns `Some(next_pc)` if the loop ran (either completed to `exit_pc` or
/// bailed/paused cleanly to an exact interpreter PC with registers flushed), or
/// `None` if no plan matched or an entry guard failed before mutating any state.
#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn try_exec_int_loop(
    ctx: &mut Context,
    cb_ptr: *const CodeBlock,
    backedge_pc: u32,
    rp: usize,
    loop_iter: &mut u64,
    env_tag: usize,
) -> Option<usize> {
    let cb = unsafe { &*cb_ptr };
    let loops = cb.int_loops.as_deref()?;
    let plan = loops.iter().find(|l| l.backedge_pc == backedge_pc)?;
    let max_loop_iter = ctx.vm.runtime_limits.loop_iteration_limit();
    let ic_epoch = boa_gc::collection_epoch();

    // 1. Validate global environment once if the loop reads globals or calls global IntExprs.
    let needs_globals = !plan.globals.is_empty() || !plan.call_targets.is_empty();
    let mut global_vals = [0i64; MAX_GLOBALS];
    let mut resolved_targets = [ResolvedCall::EMPTY; MAX_CALL_TARGETS];
    let mut flat_keepalive: [Option<Rc<FlatIntExpr>>; MAX_CALL_TARGETS] =
        [const { None }; MAX_CALL_TARGETS];

    if needs_globals {
        let frame = ctx.vm.frame();
        let global_env = frame.realm.environment();
        let clean_env = if env_tag == 0 {
            !global_env.with() && !global_env.poisoned()
        } else if env_tag == ENV_TAG_SLOW_FRAME {
            frame
                .environments
                .current_declarative_ref(global_env)
                .is_some_and(|env| !env.with() && !env.poisoned())
        } else {
            unsafe { &*(env_tag as *const EnvironmentStack) }
                .current_declarative_ref(global_env)
                .is_some_and(|env| !env.with() && !env.poisoned())
        };
        if !clean_env {
            return None;
        }
        let caller_realm_addr = frame.realm.addr() as usize;
        let global_obj = frame.realm.global_object();
        let g_obj_ref = unsafe { global_obj.as_ref_fast() };
        let global_shape_addr = g_obj_ref.shape().to_addr_usize();
        let g_storage = &g_obj_ref.properties().storage;
        let genv = IntGlobalEnv {
            realm: &frame.realm,
            caller_realm_addr,
            global_shape_addr,
            global_storage: g_storage,
            ic_epoch,
        };

        for (slot, g) in plan.globals.iter().enumerate() {
            let ic = unsafe { cb.ic.get_unchecked(g.ic_idx as usize) };
            if !ic.is_absent_from_global_lexical(&frame.realm) {
                return None;
            }
            let entry = ic.lookup_fast_slot(global_shape_addr, ic_epoch)?;
            if entry.proto_depth != 0 || entry.slot_attrs.is_accessor_descriptor() {
                return None;
            }
            let val = unsafe { g_storage.get_unchecked(entry.slot_index as usize) };
            let iv = val.as_i32()?;
            global_vals[slot] = i64::from(iv);
        }

        for (slot, &ic_idx) in plan.call_targets.iter().enumerate() {
            let ic = unsafe { cb.ic.get_unchecked(ic_idx as usize) };
            if !ic.is_absent_from_global_lexical(&frame.realm) {
                return None;
            }
            let entry = ic.lookup_fast_slot(global_shape_addr, ic_epoch)?;
            if entry.proto_depth != 0 || entry.slot_attrs.is_accessor_descriptor() {
                return None;
            }
            let val = unsafe { g_storage.get_unchecked(entry.slot_index as usize) };
            let callee_cb_ptr = ic
                .lookup_global_fast_cb(global_shape_addr, ic_epoch, val)
                .or_else(|| int_expr::extract_int_expr_cb(val, caller_realm_addr))?;
            let callee_cb = unsafe { &*callee_cb_ptr };
            let callee_prog = callee_cb.int_expr.as_deref()?;
            let kind = if !callee_prog.has_calls {
                match callee_prog.fast_kind {
                    IntExprFastKind::WrapAdd32 => ResolvedCallKind::WrapAdd32,
                    IntExprFastKind::Rotl32 => ResolvedCallKind::Rotl32,
                    IntExprFastKind::Generic => {
                        ResolvedCallKind::Generic(callee_cb_ptr, std::ptr::from_ref(callee_prog))
                    }
                }
            } else {
                let flat_rc = int_expr::resolve_flat_int_expr(callee_cb, callee_prog, &genv)?;
                let flat_ptr = Rc::as_ptr(&flat_rc);
                flat_keepalive[slot] = Some(flat_rc);
                ResolvedCallKind::Flat(flat_ptr)
            };
            resolved_targets[slot] = ResolvedCall {
                kind,
                param_count: callee_prog.param_count,
            };
        }

        for cs in &plan.call_sites {
            let rc = resolved_targets[cs.target as usize];
            if cs.argc < rc.param_count {
                return None;
            }
        }
    }

    // 2. Validate `%String.prototype%.charCodeAt` once if the loop uses `str.charCodeAt`.
    if plan.uses_char_code_at
        && !crate::builtins::OrdinaryObject::is_str_proto_char_code_at_intrinsic(ctx)
    {
        return None;
    }

    // 3. Validate all read-only `JsString` registers and flatten them once.
    let mut str_views = [StrView::EMPTY; MAX_STRS];
    for (slot, &vm_reg) in plan.str_vm_regs.iter().enumerate() {
        let val = unsafe { ctx.vm.stack.stack.get_unchecked(rp + vm_reg as usize) };
        let s = val.as_string()?;
        let js_str = s.as_str();
        str_views[slot] = match js_str.variant() {
            JsStrVariant::Latin1(bytes) => StrView {
                ptr: bytes.as_ptr(),
                len: bytes.len(),
                is_latin1: true,
            },
            JsStrVariant::Utf16(units) => StrView {
                ptr: units.as_ptr().cast::<u8>(),
                len: units.len(),
                is_latin1: false,
            },
        };
    }

    // 4. Validate all `Array` registers and deduplicate aliased `JsObject`s.
    let mut unique_arrs = [ArrView::EMPTY; MAX_ARRS];
    let mut unique_arr_count = 0usize;
    let mut arr_slot_map = [0u8; MAX_ARRS];
    if !plan.arr_vm_regs.is_empty() {
        if !crate::builtins::Array::array_proto_chain_has_no_indices(ctx) {
            return None;
        }
        let default_array_shape = ctx
            .vm
            .frame()
            .realm
            .intrinsics()
            .templates()
            .array()
            .shape()
            .to_addr_usize();

        for (slot, &vm_reg) in plan.arr_vm_regs.iter().enumerate() {
            let val = unsafe { ctx.vm.stack.stack.get_unchecked(rp + vm_reg as usize) };
            let obj = val.as_object_borrowed()?;
            if !obj.is_array() {
                return None;
            }
            let obj_ref = unsafe { obj.as_ref_fast() };
            let obj_id = std::ptr::from_ref(obj_ref) as usize;
            let needs_mut = (plan.arr_written_mask >> slot) & 1 != 0;

            if let Some(existing_idx) = unique_arrs[..unique_arr_count]
                .iter()
                .position(|a| a.obj_id == obj_id)
            {
                if needs_mut && unique_arrs[existing_idx].is_holey {
                    return None;
                }
                if needs_mut && (!obj_ref.extensible || obj_ref.is_prototype.get()) {
                    return None;
                }
                if needs_mut {
                    unique_arrs[existing_idx].needs_mut = true;
                }
                arr_slot_map[slot] = existing_idx as u8;
                continue;
            }

            if obj_ref.shape().to_addr_usize() != default_array_shape {
                return None;
            }
            if needs_mut && (!obj_ref.extensible || obj_ref.is_prototype.get()) {
                return None;
            }
            let js_len = obj_ref
                .properties()
                .storage
                .first()
                .and_then(JsValue::as_i32)
                .and_then(|n| u32::try_from(n).ok())?;

            let view = if needs_mut {
                let obj_mut = unsafe { obj.as_mut_fast() };
                match obj_mut.properties_mut().indexed_properties {
                    IndexedProperties::DenseI32(ref mut vec) => {
                        let len = vec.len();
                        ArrView {
                            vm_reg,
                            obj_id,
                            is_holey: false,
                            needs_mut: true,
                            ptr_dense: vec.as_mut_ptr(),
                            ptr_holey: std::ptr::null(),
                            len,
                            cap: vec.capacity(),
                            synced_len: len,
                            js_len,
                            initial_js_len: js_len,
                        }
                    }
                    _ => return None,
                }
            } else {
                match obj_ref.properties().indexed_properties {
                    IndexedProperties::DenseI32(ref vec) => {
                        let len = vec.len();
                        ArrView {
                            vm_reg,
                            obj_id,
                            is_holey: false,
                            needs_mut: false,
                            ptr_dense: vec.as_ptr().cast_mut(),
                            ptr_holey: std::ptr::null(),
                            len,
                            cap: vec.capacity(),
                            synced_len: len,
                            js_len,
                            initial_js_len: js_len,
                        }
                    }
                    IndexedProperties::HoleyDenseI32(ref h) => {
                        let len = h.elements.len();
                        ArrView {
                            vm_reg,
                            obj_id,
                            is_holey: true,
                            needs_mut: false,
                            ptr_dense: std::ptr::null_mut(),
                            ptr_holey: h.elements.as_ptr(),
                            len,
                            cap: len,
                            synced_len: len,
                            js_len,
                            initial_js_len: js_len,
                        }
                    }
                    _ => return None,
                }
            };
            arr_slot_map[slot] = unique_arr_count as u8;
            unique_arrs[unique_arr_count] = view;
            unique_arr_count += 1;
        }
    }

    // 5. Validate & unbox all live-in scalar registers.
    let mut regs = [0i64; MAX_SCALARS];
    let mut in_mask = plan.input_mask;
    while in_mask != 0 {
        let slot = in_mask.trailing_zeros() as usize;
        in_mask &= in_mask - 1;
        let vm_reg = plan.scalar_vm_regs[slot] as usize;
        let val = unsafe { ctx.vm.stack.stack.get_unchecked(rp + vm_reg) };
        let iv = if let Some(i) = val.as_i32() {
            i64::from(i)
        } else if let Some(f) = val.as_number_cheap()
            && f.is_finite()
            && f.fract() == 0.0
            && f.abs() < SAFE_I64_LIMIT as f64
            && f.to_bits() != (-0.0_f64).to_bits()
        {
            f as i64
        } else {
            return None;
        };
        regs[slot] = iv;
    }

    // 6. Execute the unboxed integer loop, then guarantee written arrays are synced on exit/bailout!
    let next_pc = if plan.block_starts.len() == 1 {
        exec_int_loop_body::<true>(
            plan,
            &global_vals,
            &resolved_targets,
            &str_views,
            &mut unique_arrs,
            &arr_slot_map,
            &mut regs,
            &mut ctx.vm.stack.stack,
            rp,
            loop_iter,
            max_loop_iter,
            ctx.interrupt_hook.is_some(),
        )
    } else {
        exec_int_loop_body::<false>(
            plan,
            &global_vals,
            &resolved_targets,
            &str_views,
            &mut unique_arrs,
            &arr_slot_map,
            &mut regs,
            &mut ctx.vm.stack.stack,
            rp,
            loop_iter,
            max_loop_iter,
            ctx.interrupt_hook.is_some(),
        )
    };
    sync_written_arrs(&unique_arrs[..unique_arr_count], &ctx.vm.stack.stack, rp);
    drop(flat_keepalive);
    Some(next_pc)
}

#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn exec_int_loop_body<const SINGLE_BLOCK: bool>(
    plan: &IntLoop,
    global_vals: &[i64; MAX_GLOBALS],
    resolved_targets: &[ResolvedCall; MAX_CALL_TARGETS],
    str_views: &[StrView; MAX_STRS],
    unique_arrs: &mut [ArrView; MAX_ARRS],
    arr_slot_map: &[u8; MAX_ARRS],
    regs: &mut [i64; MAX_SCALARS],
    stack: &mut [JsValue],
    rp: usize,
    loop_iter: &mut u64,
    max_loop_iter: u64,
    has_interrupt_hook: bool,
) -> usize {
    let ops = &*plan.ops;
    let ops_len = ops.len();
    let call_sites = &*plan.call_sites;
    let block_written = &*plan.block_written;
    let op_block = &*plan.op_block;
    let chunk_limit = if has_interrupt_hook {
        INTERRUPT_CHUNK_ITERS
    } else {
        usize::MAX
    };
    let mut iters_completed: usize = 0;
    let mut written_so_far: u64 = 0;
    let rptr = regs.as_mut_ptr();

    loop {
        if matches!(plan.kind, IntLoopKind::TopJump) {
            if *loop_iter > max_loop_iter {
                flush_written_registers(plan, regs, stack, rp, written_so_far);
                return plan.header_pc as usize;
            }
            *loop_iter = loop_iter.wrapping_add(1);
        }

        let mut ip: usize = 0;
        let mut cur_block: u8 = 0;

        macro_rules! bail_at {
            ($op_idx:expr) => {{
                let meta = unsafe { *plan.bail_meta.get_unchecked($op_idx) };
                flush_prefix_and_written(
                    plan,
                    regs,
                    stack,
                    rp,
                    written_so_far,
                    cur_block,
                    meta.flush_until_op as usize,
                );
                return meta.pc as usize;
            }};
        }

        while ip < ops_len {
            if !SINGLE_BLOCK {
                let b = unsafe { *op_block.get_unchecked(ip) };
                if b != cur_block {
                    written_so_far |= unsafe { *block_written.get_unchecked(cur_block as usize) };
                    cur_block = b;
                }
            }
            match unsafe { *ops.get_unchecked(ip) } {
                IntLoopOp::ConstI32 { dst, val } => {
                    unsafe { rset(rptr, dst, i64::from(val)) };
                    ip += 1;
                }
                IntLoopOp::GlobalI32 { dst, global } => {
                    let v = unsafe { *global_vals.get_unchecked(global as usize) };
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::Move { dst, src } => {
                    unsafe { rset(rptr, dst, rget(rptr, src)) };
                    ip += 1;
                }
                IntLoopOp::Add { dst, a, b } => {
                    let v = unsafe { rget(rptr, a) + rget(rptr, b) };
                    if v.abs() >= SAFE_I64_LIMIT {
                        bail_at!(ip);
                    }
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::AddImm { dst, src, imm } => {
                    let v = unsafe { rget(rptr, src) + i64::from(imm) };
                    if v.abs() >= SAFE_I64_LIMIT {
                        bail_at!(ip);
                    }
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::Sub { dst, a, b } => {
                    let v = unsafe { rget(rptr, a) - rget(rptr, b) };
                    if v.abs() >= SAFE_I64_LIMIT {
                        bail_at!(ip);
                    }
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::Mul { dst, a, b } => {
                    let av = unsafe { rget(rptr, a) };
                    let bv = unsafe { rget(rptr, b) };
                    let Some(v) = av.checked_mul(bv) else {
                        bail_at!(ip);
                    };
                    if v.abs() >= SAFE_I64_LIMIT || (v == 0 && ((av < 0) ^ (bv < 0))) {
                        bail_at!(ip);
                    }
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::DivExact { dst, a, b } => {
                    let av = unsafe { rget(rptr, a) };
                    let bv = unsafe { rget(rptr, b) };
                    let q = if bv > 0 && (bv & (bv - 1)) == 0 && av >= 0 {
                        if (av & (bv - 1)) != 0 {
                            bail_at!(ip);
                        }
                        av >> bv.trailing_zeros()
                    } else {
                        if bv == 0 || (av == 0 && bv < 0) || av % bv != 0 {
                            bail_at!(ip);
                        }
                        av / bv
                    };
                    unsafe { rset(rptr, dst, q) };
                    ip += 1;
                }
                IntLoopOp::ModPos { dst, a, b } => {
                    let av = unsafe { rget(rptr, a) };
                    let bv = unsafe { rget(rptr, b) };
                    if av < 0 || bv <= 0 {
                        bail_at!(ip);
                    }
                    let rem = if (bv & (bv - 1)) == 0 {
                        av & (bv - 1)
                    } else {
                        av % bv
                    };
                    unsafe { rset(rptr, dst, rem) };
                    ip += 1;
                }
                IntLoopOp::Inc { dst, src } => {
                    let v = unsafe { rget(rptr, src) + 1 };
                    if v.abs() >= SAFE_I64_LIMIT {
                        bail_at!(ip);
                    }
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::Dec { dst, src } => {
                    let v = unsafe { rget(rptr, src) - 1 };
                    if v.abs() >= SAFE_I64_LIMIT {
                        bail_at!(ip);
                    }
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::ToInt32 { dst, src } => {
                    let v = i64::from(unsafe { rget(rptr, src) } as i32);
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::BitNot { reg } => {
                    let v = i64::from(!(unsafe { rget(rptr, reg) } as i32));
                    unsafe { rset(rptr, reg, v) };
                    ip += 1;
                }
                IntLoopOp::BitAnd { dst, a, b } => {
                    let v = (unsafe { rget(rptr, a) } as i32) & (unsafe { rget(rptr, b) } as i32);
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::BitAndImm { dst, src, imm } => {
                    let v = (unsafe { rget(rptr, src) } as i32) & imm;
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::BitOr { dst, a, b } => {
                    let v = (unsafe { rget(rptr, a) } as i32) | (unsafe { rget(rptr, b) } as i32);
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::BitXor { dst, a, b } => {
                    let v = (unsafe { rget(rptr, a) } as i32) ^ (unsafe { rget(rptr, b) } as i32);
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::Shl { dst, a, b } => {
                    let v = (unsafe { rget(rptr, a) } as i32)
                        .wrapping_shl(unsafe { rget(rptr, b) } as u32);
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::ShlImm { dst, src, shift } => {
                    let v = (unsafe { rget(rptr, src) } as i32).wrapping_shl(u32::from(shift));
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::Shr { dst, a, b } => {
                    let v = (unsafe { rget(rptr, a) } as i32)
                        .wrapping_shr(unsafe { rget(rptr, b) } as u32);
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::ShrImm { dst, src, shift } => {
                    let v = (unsafe { rget(rptr, src) } as i32).wrapping_shr(u32::from(shift));
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::UShr { dst, a, b } => {
                    let v = (unsafe { rget(rptr, a) } as u32)
                        .wrapping_shr(unsafe { rget(rptr, b) } as u32);
                    unsafe { rset(rptr, dst, i64::from(v)) };
                    ip += 1;
                }
                IntLoopOp::LoadArrStrict {
                    dst,
                    arr,
                    idx,
                    offset,
                } => {
                    let raw_idx = unsafe { rget(rptr, idx) } + i64::from(offset);
                    if raw_idx < 0 {
                        bail_at!(ip);
                    }
                    let u_idx = unsafe { *arr_slot_map.get_unchecked(arr as usize) } as usize;
                    let view = unsafe { unique_arrs.get_unchecked(u_idx) };
                    let Some(v) = (unsafe { view.load_strict(raw_idx as usize) }) else {
                        bail_at!(ip);
                    };
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::LoadArrOrZero { dst, arr, idx } => {
                    let raw_idx = unsafe { rget(rptr, idx) };
                    if raw_idx < 0 {
                        bail_at!(ip);
                    }
                    let u_idx = unsafe { *arr_slot_map.get_unchecked(arr as usize) } as usize;
                    let view = unsafe { unique_arrs.get_unchecked(u_idx) };
                    let v = unsafe { view.load_or_zero(raw_idx as usize) };
                    unsafe { rset(rptr, dst, v) };
                    ip += 1;
                }
                IntLoopOp::StoreArr { arr, idx, val } => {
                    let raw_idx = unsafe { rget(rptr, idx) };
                    let raw_val = unsafe { rget(rptr, val) };
                    let Ok(iv) = i32::try_from(raw_val) else {
                        bail_at!(ip);
                    };
                    if raw_idx < 0 {
                        bail_at!(ip);
                    }
                    let i = raw_idx as usize;
                    let u_idx = unsafe { *arr_slot_map.get_unchecked(arr as usize) } as usize;
                    let view = unsafe { unique_arrs.get_unchecked_mut(u_idx) };
                    if i < view.len {
                        unsafe { *view.ptr_dense.add(i) = iv };
                    } else if i == view.len {
                        if i < view.cap && i < u32::MAX as usize {
                            unsafe { *view.ptr_dense.add(i) = iv };
                            let new_len = i + 1;
                            view.len = new_len;
                            if new_len as u32 > view.js_len {
                                view.js_len = new_len as u32;
                            }
                        } else if !view.grow_and_push_dense_i32(stack, rp, iv) {
                            bail_at!(ip);
                        }
                    } else {
                        bail_at!(ip);
                    }
                    ip += 1;
                }
                IntLoopOp::ArrLen { dst, arr } => {
                    let u_idx = unsafe { *arr_slot_map.get_unchecked(arr as usize) } as usize;
                    let len = i64::from(unsafe { unique_arrs.get_unchecked(u_idx).js_len });
                    unsafe { rset(rptr, dst, len) };
                    ip += 1;
                }
                IntLoopOp::StrLen { dst, str_slot } => {
                    let len = unsafe { str_views.get_unchecked(str_slot as usize).len } as i64;
                    unsafe { rset(rptr, dst, len) };
                    ip += 1;
                }
                IntLoopOp::StrCharCodeAt { dst, str_slot, idx } => {
                    let raw_idx = unsafe { rget(rptr, idx) };
                    let sv = unsafe { str_views.get_unchecked(str_slot as usize) };
                    if raw_idx < 0 || (raw_idx as usize) >= sv.len {
                        bail_at!(ip);
                    }
                    let cu = unsafe { sv.code_unit_at(raw_idx as usize) };
                    unsafe { rset(rptr, dst, cu) };
                    ip += 1;
                }
                IntLoopOp::CallGlobal { dst, site } => {
                    let cs = unsafe { *call_sites.get_unchecked(site as usize) };
                    let rc = unsafe { *resolved_targets.get_unchecked(cs.target as usize) };
                    let res = match rc.kind {
                        ResolvedCallKind::WrapAdd32 => {
                            let a0 = unsafe { rget(rptr, cs.args[0]) } as i32;
                            let a1 = unsafe { rget(rptr, cs.args[1]) } as i32;
                            i64::from(a0.wrapping_add(a1))
                        }
                        ResolvedCallKind::Rotl32 => {
                            let a0 = unsafe { rget(rptr, cs.args[0]) } as i32;
                            let a1 = unsafe { rget(rptr, cs.args[1]) } as u32;
                            i64::from(a0.rotate_left(a1))
                        }
                        ResolvedCallKind::Flat(flat_ptr) => {
                            let n = usize::from(cs.argc);
                            let mut args = [0i64; MAX_CALL_ARGS];
                            for k in 0..n {
                                args[k] = unsafe { rget(rptr, *cs.args.get_unchecked(k)) };
                            }
                            let Some(v) =
                                int_expr::eval_flat_int_expr(unsafe { &*flat_ptr }, &args[..n])
                            else {
                                bail_at!(ip);
                            };
                            v
                        }
                        ResolvedCallKind::Generic(cb_ptr, prog_ptr) => {
                            let n = usize::from(cs.argc);
                            let mut args = [0i64; MAX_CALL_ARGS];
                            for k in 0..n {
                                args[k] = unsafe { rget(rptr, *cs.args.get_unchecked(k)) };
                            }
                            let Some(v) = int_expr::eval_int_expr_no_calls(
                                unsafe { &*cb_ptr },
                                unsafe { &*prog_ptr },
                                &args[..n],
                            ) else {
                                bail_at!(ip);
                            };
                            v
                        }
                    };
                    unsafe { rset(rptr, dst, res) };
                    ip += 1;
                }
                IntLoopOp::Jump {
                    target_op,
                    target_block,
                } => {
                    written_so_far |= unsafe { *block_written.get_unchecked(cur_block as usize) };
                    cur_block = target_block;
                    ip = target_op as usize;
                }
                IntLoopOp::JumpIfNotLt {
                    target_op,
                    target_block,
                    lhs,
                    rhs,
                } => {
                    if unsafe { rget(rptr, lhs) < rget(rptr, rhs) } {
                        ip += 1;
                    } else {
                        written_so_far |=
                            unsafe { *block_written.get_unchecked(cur_block as usize) };
                        cur_block = target_block;
                        ip = target_op as usize;
                    }
                }
                IntLoopOp::JumpIfNotLe {
                    target_op,
                    target_block,
                    lhs,
                    rhs,
                } => {
                    if unsafe { rget(rptr, lhs) <= rget(rptr, rhs) } {
                        ip += 1;
                    } else {
                        written_so_far |=
                            unsafe { *block_written.get_unchecked(cur_block as usize) };
                        cur_block = target_block;
                        ip = target_op as usize;
                    }
                }
                IntLoopOp::JumpIfNotGt {
                    target_op,
                    target_block,
                    lhs,
                    rhs,
                } => {
                    if unsafe { rget(rptr, lhs) > rget(rptr, rhs) } {
                        ip += 1;
                    } else {
                        written_so_far |=
                            unsafe { *block_written.get_unchecked(cur_block as usize) };
                        cur_block = target_block;
                        ip = target_op as usize;
                    }
                }
                IntLoopOp::JumpIfNotGe {
                    target_op,
                    target_block,
                    lhs,
                    rhs,
                } => {
                    if unsafe { rget(rptr, lhs) >= rget(rptr, rhs) } {
                        ip += 1;
                    } else {
                        written_so_far |=
                            unsafe { *block_written.get_unchecked(cur_block as usize) };
                        cur_block = target_block;
                        ip = target_op as usize;
                    }
                }
                IntLoopOp::ExitIfNotLt { lhs, rhs } => {
                    if unsafe { rget(rptr, lhs) < rget(rptr, rhs) } {
                        ip += 1;
                    } else {
                        flush_prefix_and_written(
                            plan,
                            regs,
                            stack,
                            rp,
                            written_so_far,
                            cur_block,
                            ip,
                        );
                        return plan.exit_pc as usize;
                    }
                }
                IntLoopOp::ExitIfNotLe { lhs, rhs } => {
                    if unsafe { rget(rptr, lhs) <= rget(rptr, rhs) } {
                        ip += 1;
                    } else {
                        flush_prefix_and_written(
                            plan,
                            regs,
                            stack,
                            rp,
                            written_so_far,
                            cur_block,
                            ip,
                        );
                        return plan.exit_pc as usize;
                    }
                }
                IntLoopOp::ExitIfNotGt { lhs, rhs } => {
                    if unsafe { rget(rptr, lhs) > rget(rptr, rhs) } {
                        ip += 1;
                    } else {
                        flush_prefix_and_written(
                            plan,
                            regs,
                            stack,
                            rp,
                            written_so_far,
                            cur_block,
                            ip,
                        );
                        return plan.exit_pc as usize;
                    }
                }
                IntLoopOp::ExitIfNotGe { lhs, rhs } => {
                    if unsafe { rget(rptr, lhs) >= rget(rptr, rhs) } {
                        ip += 1;
                    } else {
                        flush_prefix_and_written(
                            plan,
                            regs,
                            stack,
                            rp,
                            written_so_far,
                            cur_block,
                            ip,
                        );
                        return plan.exit_pc as usize;
                    }
                }
            }
        }

        // End of body reached: record the last executed block's writes.
        written_so_far |= unsafe { *block_written.get_unchecked(cur_block as usize) };
        iters_completed += 1;

        match plan.kind {
            IntLoopKind::BottomIncLt { counter, limit } => {
                if *loop_iter > max_loop_iter || iters_completed >= chunk_limit {
                    flush_written_registers(plan, regs, stack, rp, written_so_far);
                    return plan.backedge_pc as usize;
                }
                let c = unsafe { rget(rptr, counter) };
                if c >= i64::from(i32::MAX) {
                    flush_written_registers(plan, regs, stack, rp, written_so_far);
                    return plan.backedge_pc as usize;
                }
                let next = c + 1;
                unsafe { rset(rptr, counter, next) };
                written_so_far |= 1u64 << counter;
                *loop_iter = loop_iter.wrapping_add(1);
                if next >= unsafe { rget(rptr, limit) } {
                    flush_written_registers(plan, regs, stack, rp, written_so_far);
                    return plan.exit_pc as usize;
                }
            }
            IntLoopKind::BottomIncLe { counter, limit } => {
                if *loop_iter > max_loop_iter || iters_completed >= chunk_limit {
                    flush_written_registers(plan, regs, stack, rp, written_so_far);
                    return plan.backedge_pc as usize;
                }
                let c = unsafe { rget(rptr, counter) };
                if c >= i64::from(i32::MAX) {
                    flush_written_registers(plan, regs, stack, rp, written_so_far);
                    return plan.backedge_pc as usize;
                }
                let next = c + 1;
                unsafe { rset(rptr, counter, next) };
                written_so_far |= 1u64 << counter;
                *loop_iter = loop_iter.wrapping_add(1);
                if next > unsafe { rget(rptr, limit) } {
                    flush_written_registers(plan, regs, stack, rp, written_so_far);
                    return plan.exit_pc as usize;
                }
            }
            IntLoopKind::TopJump => {
                if iters_completed >= chunk_limit {
                    flush_written_registers(plan, regs, stack, rp, written_so_far);
                    return plan.backedge_pc as usize;
                }
            }
        }
    }
}
