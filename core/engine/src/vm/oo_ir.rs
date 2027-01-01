//! Generic compile-time / lazy quickened OO register-IR micro-VM (`OoProgram`).
//!
//! Ordinary JS functions (no closure scope, no `with`/direct `eval`, no exception
//! handlers, no lexical `this`, no generators/async) whose bytecode uses the
//! common object-oriented subset — own property reads/writes, global `var` reads,
//! dense `Array` element access, integer arithmetic/bitwise/comparisons,
//! loose-null/loose-eq/numeric branches, and 0..=2 argument method calls — are
//! lowered lazily into a compact, 8-byte fixed-width [`OoProgram`].
//!
//! When a hot backward `Opcode::Jump` is reached in `Context::run`, the VM
//! enters [`try_exec_oo_loop`], executing the loop and all qualifying nested
//! method calls inside a small, L1-icache-resident interpreter using:
//! - raw [`RawJsValueBits`] stack registers (zero `Clone`/`Drop` refcount traffic
//!   for local registers, receivers, arguments, and return values, while
//!   maintaining exact refcounts on heap slot writes and deferring non-object
//!   pointer drops until exit),
//! - a stack-allocated fixed call stack (`[OoFrame; MAX_OO_FRAMES]`),
//! - program-level epoch/realm/global-shape cache invalidation so hot property
//!   and global lookups require no per-op epoch checks,
//! - zero-frame inline execution for generic [`LeafFastPath`] callees,
//! - 4-way polymorphic method caches with contiguous cache-line entries, and
//! - exact frame materialization back to `Context::run` at the failing original
//!   bytecode PC on any cache miss, getter/setter, prototype write, non-i32
//!   arithmetic/overflow, OOB/holey array access, recursion/loop limit, or
//!   interrupt hook.

#![allow(clippy::similar_names)]

#[cfg(not(feature = "jsvalue-enum"))]
use std::cell::Cell;
use std::rc::Rc;

#[cfg(not(feature = "jsvalue-enum"))]
use crate::{
    Context, JsObject, JsValue,
    builtins::function::{OrdinaryFunction, ThisMode, function_call},
    object::{IndexedProperties, shape::slot::SlotAttributes},
    property::PropertyKey,
    value::RawJsValueBits,
    vm::{
        CallFrame, CallFrameFlags, CodeBlock, CodeBlockFlags, LeafFastPath,
        inline_cache::{has_ordinary_proto_lookup, has_ordinary_set},
        opcode::{Instruction, InstructionIterator, PropArith},
    },
};

/// Maximum VM register count per eligible [`OoProgram`].
#[cfg(not(feature = "jsvalue-enum"))]
const MAX_FRAME_REGS: usize = 32;

/// Maximum nested call depth inside [`try_exec_oo_loop`].
#[cfg(not(feature = "jsvalue-enum"))]
const MAX_OO_FRAMES: usize = 32;

/// Total raw register window capacity across all active [`OoFrame`]s.
#[cfg(not(feature = "jsvalue-enum"))]
const MAX_OO_REGS: usize = 512;

/// Maximum instructions in a single lowered [`OoProgram`] (fits in `u8` index `0..255`).
#[cfg(not(feature = "jsvalue-enum"))]
const MAX_OO_OPS: usize = 255;

/// Interrupt-hook check interval in backward jumps.
#[cfg(not(feature = "jsvalue-enum"))]
const INTERRUPT_CHECK_MASK: u32 = 0xFF;

/// Placeholder type when `jsvalue-enum` is enabled (accelerator is disabled).
#[cfg(feature = "jsvalue-enum")]
#[derive(Debug)]
pub(crate) struct OoProgram;

/// Compact 2-way own data-property quick cache.
///
/// Epoch/realm invalidation happens at the [`OoProgram`] level on program entry,
/// and read sites never share a cache slot with write sites, so hot lookups only
/// compare `shape0` (or `shape1`) and load `slot0` (or `slot1`).
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Debug)]
struct PropQuickCache {
    shape0: Cell<usize>,
    slot0: Cell<u32>,
    ic_idx: u16,
    shape1: Cell<usize>,
    slot1: Cell<u32>,
}

#[cfg(not(feature = "jsvalue-enum"))]
impl PropQuickCache {
    fn new(ic_idx: u16) -> Self {
        Self {
            shape0: Cell::new(0),
            slot0: Cell::new(0),
            ic_idx,
            shape1: Cell::new(0),
            slot1: Cell::new(0),
        }
    }

    #[inline]
    fn clear(&self) {
        self.shape0.set(0);
        self.shape1.set(0);
    }
}

/// One entry in a 4-way polymorphic method-call quick cache (32 bytes, contiguous).
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Debug)]
struct CallCacheEntry {
    shape: Cell<usize>,
    cb: Cell<*const CodeBlock>,
    prog: Cell<*const OoProgram>,
    func_bits: Cell<RawJsValueBits>,
}

#[cfg(not(feature = "jsvalue-enum"))]
impl CallCacheEntry {
    fn new() -> Self {
        Self {
            shape: Cell::new(0),
            cb: Cell::new(std::ptr::null()),
            prog: Cell::new(std::ptr::null()),
            func_bits: Cell::new(RawJsValueBits::EMPTY),
        }
    }
}

/// Compact 4-way polymorphic method-call quick cache (invalidated at [`OoProgram`] level).
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Debug)]
struct CallQuickCache {
    entries: [CallCacheEntry; 4],
    next: Cell<u8>,
}

#[cfg(not(feature = "jsvalue-enum"))]
impl CallQuickCache {
    fn new() -> Self {
        Self {
            entries: [
                CallCacheEntry::new(),
                CallCacheEntry::new(),
                CallCacheEntry::new(),
                CallCacheEntry::new(),
            ],
            next: Cell::new(0),
        }
    }

    #[inline]
    fn clear(&self) {
        for e in &self.entries {
            e.shape.set(0);
        }
        self.next.set(0);
    }
}

/// Comparison operator for [`OoOp::Cmp`] and [`OoOp::JumpIfNotCmp`].
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmpOp {
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    NotEq,
    StrictEq,
    StrictNotEq,
}

/// Receiver source for [`OoOp::CallMethod`].
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Clone, Copy, Debug)]
enum CallRecv {
    This,
    ThisProp { prop_cache: u8 },
    Reg(u8),
}

/// Argument source for [`OoOp::CallMethod`].
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Clone, Copy, Debug)]
enum CallArg {
    None,
    Reg(u8),
    ThisProp { prop_cache: u8 },
    Global(u8),
}

/// Out-of-line metadata for [`OoOp::CallMethod`] so [`OoOp`] stays 8 bytes.
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Clone, Copy, Debug)]
struct CallSiteMeta {
    dst: u8,
    argc: u8,
    ret_on_stack: bool,
    is_tail: bool,
    recv: CallRecv,
    method_ic: u16,
    call_cache: u8,
    /// Optional fused forward branch on the return value when executed via [`OoLeaf`]:
    /// `0` = none, `1` = jump if truthy, `2` = jump if falsy.
    branch_after: u8,
    branch_target: u8,
    arg0: CallArg,
    arg1: CallArg,
    /// Original Boa bytecode PC to resume at in caller after the call completes.
    /// When `ret_on_stack` is `true`, points to `PopIntoRegister` / `Pop`.
    caller_next_orig_pc: u32,
}

/// Zero-frame generic leaf summary derived from [`CodeBlock::leaf_fast_path`].
///
/// Executed directly inside `OoOp::CallMethod` without pushing an [`OoFrame`]
/// or clearing callee registers; falls back transparently to normal [`OoFrame`]
/// execution if any guard misses.
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Clone, Copy, Debug)]
enum OoLeaf {
    None,
    ReturnConst {
        val: RawJsValueBits,
    },
    ReturnThisProp {
        cache: u8,
    },
    SetThisPropConst {
        cache: u8,
        val: RawJsValueBits,
    },
    SetThisPropArg0 {
        cache: u8,
    },
    SetThisPropGlobal {
        cache: u8,
        g_idx: u8,
    },
    IncThisProp {
        cache: u8,
    },
    BitOpThisPropGlobal {
        cache: u8,
        g_idx: u8,
        is_and: bool,
    },
    BitTestOrEqThisPropGlobals {
        cache: u8,
        g_mask: u8,
        g_eq: u8,
    },
    CallThisProp0ReturnThisProp {
        prop_cache: u8,
        call_cache: u8,
        method_ic: u16,
        ret_cache: u8,
    },
    IncThisPropCallThisProp0ReturnThisProp2 {
        inc_cache: u8,
        prop_cache: u8,
        call_cache: u8,
        method_ic: u16,
        ret_c1: u8,
        ret_c2: u8,
    },
}

/// Compact 8-byte fixed-width instruction in an [`OoProgram`].
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Clone, Copy, Debug)]
enum OoOp {
    StoreConst {
        dst: u8,
        const_idx: u8,
    },
    LoadThis {
        dst: u8,
    },
    IncLoopIter,
    Move {
        dst: u8,
        src: u8,
    },
    GetThisProp {
        dst: u8,
        cache: u8,
    },
    SetThisProp {
        src: u8,
        cache: u8,
    },
    GetThisProp2 {
        dst: u8,
        c1: u8,
        c2: u8,
    },
    CopyThisProp2ToThisProp {
        c1: u8,
        c2: u8,
        dst_cache: u8,
        tmp_reg: u8,
    },
    UpdateThisPropI8 {
        cache: u8,
        delta: i8,
    },
    GetProp {
        dst: u8,
        obj: u8,
        cache: u8,
    },
    SetProp {
        obj: u8,
        src: u8,
        cache: u8,
    },
    GetThisPropAt {
        dst: u8,
        key: u8,
        cache: u8,
    },
    GetElem {
        dst: u8,
        obj: u8,
        key: u8,
    },
    SetElem {
        obj: u8,
        key: u8,
        val: u8,
    },
    GetGlobal {
        dst: u8,
        g_idx: u8,
    },
    Add {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    Sub {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    AddImm {
        dst: u8,
        src: u8,
        imm: i32,
    },
    BitAnd {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    BitOr {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    BitXor {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    BitAndImm {
        dst: u8,
        src: u8,
        imm: i32,
    },
    ShiftRight {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    ShiftLeft {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    ShiftRightImm {
        dst: u8,
        src: u8,
        imm: u8,
    },
    ShiftLeftImm {
        dst: u8,
        src: u8,
        imm: u8,
    },
    Inc {
        dst: u8,
        src: u8,
    },
    Dec {
        dst: u8,
        src: u8,
    },
    Cmp {
        dst: u8,
        lhs: u8,
        rhs: u8,
        op: CmpOp,
    },
    Jump {
        target: u8,
    },
    JumpIfBool {
        target: u8,
        val: u8,
        jump_on_true: bool,
    },
    JumpIfLooseNull {
        target: u8,
        val: u8,
        invert: bool,
    },
    JumpIfLooseEq {
        target: u8,
        lhs: u8,
        rhs: u8,
        invert: bool,
    },
    JumpIfThisPropLooseNull {
        target: u8,
        cache: u8,
        invert: bool,
    },
    JumpIfThisPropNotLooseEqGlobal {
        target: u8,
        cache: u8,
        g_idx: u8,
    },
    JumpIfNotCmp {
        target: u8,
        lhs: u8,
        rhs: u8,
        op: CmpOp,
    },
    LoopIncJumpIf {
        target: u8,
        counter: u8,
        limit: u8,
        le: bool,
    },
    CallMethod {
        site_idx: u8,
    },
    ReturnValue {
        src: u8,
    },
    ReturnUndefined,
}

#[cfg(not(feature = "jsvalue-enum"))]
const _: () = assert!(size_of::<OoOp>() == 8);

/// Lazily compiled quickened OO program attached to a [`CodeBlock`].
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Debug)]
pub(crate) struct OoProgram {
    // Program-level cache invalidation header (first cache line for `ensure_prog_valid`).
    cached_epoch: Cell<u64>,
    cached_realm: Cell<usize>,
    cached_global_shape: Cell<usize>,
    cached_global_lex_slots: Cell<usize>,
    ops: Box<[OoOp]>,
    orig_pcs: Box<[u32]>,
    consts: Box<[RawJsValueBits]>,
    reg_count: u8,
    param_count: u8,
    param_regs: [u8; 4],
    leaf: OoLeaf,
    globals: Box<[(u16, u16)]>,
    global_slots: Box<[Cell<u32>]>,
    prop_caches: Box<[PropQuickCache]>,
    call_sites: Box<[CallSiteMeta]>,
    call_caches: Box<[CallQuickCache]>,
    /// Pairs of `(orig_backedge_pc, oo_target_pc)` for backward `Jump` instructions.
    backedges: Box<[(u32, u8)]>,
    /// Consecutive non-productive bailout count; disables entry if a loop repeatedly bails
    /// on unsupported native/accessor callees.
    bailout_strikes: Cell<u8>,
}

/// Captured nested frame for exact materialization on bailout.
#[cfg(not(feature = "jsvalue-enum"))]
pub(crate) struct MaterializedOoFrame {
    this_val: JsValue,
    func_val: JsValue,
    regs: Vec<JsValue>,
    pc: u32,
    direct_ret_dst: u32,
    loop_iter: u64,
    is_strict: bool,
}

/// Bailout payload returned by [`try_exec_oo_loop`] when nested frames must be materialized.
#[cfg(not(feature = "jsvalue-enum"))]
pub(crate) struct OoBailout {
    pub(crate) base_pc: u32,
    pub(crate) nested_frames: Vec<MaterializedOoFrame>,
    pub(crate) deferred_drops: Vec<JsValue>,
}

/// Outcome of [`try_exec_oo_loop`].
#[cfg(not(feature = "jsvalue-enum"))]
pub(crate) enum OoOutcome {
    /// Loop or function is ineligible, or an entry guard failed before mutating state.
    Skip,
    /// Loop exited cleanly to `orig_pc` in frame 0 (registers already flushed).
    Completed(usize),
    /// Mid-execution bailout requiring frame materialization and resume in `Context::run`.
    Bailout(OoBailout),
}

#[cfg(feature = "jsvalue-enum")]
pub(crate) enum OoOutcome {
    Skip,
}

/// Returns or lazily compiles the [`OoProgram`] for `cb`.
#[cfg(not(feature = "jsvalue-enum"))]
#[inline]
fn get_or_compile_oo_program(cb: &CodeBlock) -> Option<*const OoProgram> {
    {
        let guard = cb.oo_ir.borrow();
        if let Some(ref opt) = *guard {
            return opt.as_deref().map(std::ptr::from_ref);
        }
    }
    compile_oo_program_cold(cb)
}

#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
fn compile_oo_program_cold(cb: &CodeBlock) -> Option<*const OoProgram> {
    let compiled = try_compile_oo_program(cb).map(Rc::new);
    let ptr = compiled.as_deref().map(std::ptr::from_ref);
    *cb.oo_ir.borrow_mut() = Some(compiled);
    ptr
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline]
fn bits_of_const(v: JsValue) -> RawJsValueBits {
    let raw = v.to_raw_bits();
    std::mem::forget(v);
    raw
}

#[cfg(not(feature = "jsvalue-enum"))]
fn try_compile_oo_program(cb: &CodeBlock) -> Option<OoProgram> {
    let flags = cb.flags.get();
    if flags.intersects(CodeBlockFlags::SLOW_CALL_MASK)
        || cb.this_mode == ThisMode::Lexical
        || !cb.handlers.is_empty()
        || cb.register_count as usize > MAX_FRAME_REGS
        || cb.simple_param_count > 4
    {
        return None;
    }

    let bytes = &cb.bytecode.bytes;
    if bytes.is_empty() {
        return None;
    }

    let entry_pc = usize::from(cb.simple_param_count) * 9;
    if entry_pc > bytes.len() {
        return None;
    }

    // Pass 1: decode all instructions from `entry_pc` onwards and collect jump target PCs.
    let mut decoded: Vec<(usize, usize, Instruction)> = Vec::with_capacity(64);
    let mut jump_targets: Vec<usize> = Vec::new();
    let mut iter = InstructionIterator::new(&cb.bytecode);
    while let Some((pc, _opcode, instr)) = iter.next() {
        let next_pc = iter.pc();
        if pc < entry_pc {
            continue;
        }
        if let Some(addr) = instr_jump_target(&instr) {
            jump_targets.push(addr);
        }
        decoded.push((pc, next_pc, instr));
        if decoded.len() > MAX_OO_OPS * 2 {
            return None;
        }
    }
    if decoded.is_empty() {
        return None;
    }
    jump_targets.sort_unstable();
    jump_targets.dedup();
    let is_jump_target = |pc: usize| jump_targets.binary_search(&pc).is_ok();

    let reg_count = cb.register_count as u8;
    let check_reg = |r: u32| -> Option<u8> {
        let r8 = u8::try_from(r).ok()?;
        (r8 < reg_count).then_some(r8)
    };

    let mut ops: Vec<OoOp> = Vec::with_capacity(decoded.len());
    let mut orig_pcs: Vec<u32> = Vec::with_capacity(decoded.len());
    let mut consts: Vec<RawJsValueBits> = Vec::new();
    let mut orig_pc_to_oo: Vec<(usize, u8)> = Vec::with_capacity(decoded.len());
    let mut patch_jumps: Vec<(usize, usize)> = Vec::new();
    let mut globals: Vec<(u16, u16)> = Vec::new();
    let mut prop_cache_ics: Vec<u16> = Vec::new();
    let mut call_sites: Vec<CallSiteMeta> = Vec::new();
    let mut extra_call_caches: usize = 0;
    let mut backedges: Vec<(u32, usize)> = Vec::new();

    let mut alloc_prop_cache = |ic: u32| -> Option<u8> {
        let ic16 = u16::try_from(ic).ok()?;
        if usize::from(ic16) >= cb.ic.len() {
            return None;
        }
        let id = u8::try_from(prop_cache_ics.len()).ok()?;
        prop_cache_ics.push(ic16);
        Some(id)
    };

    let mut intern_const = |bits: RawJsValueBits| -> Option<u8> {
        if let Some(pos) = consts.iter().position(|&b| b == bits) {
            return u8::try_from(pos).ok();
        }
        let id = u8::try_from(consts.len()).ok()?;
        consts.push(bits);
        Some(id)
    };

    let mut intern_global = |bind: u32, ic: u32| -> Option<u8> {
        let b16 = u16::try_from(bind).ok()?;
        let i16_ = u16::try_from(ic).ok()?;
        if !cb.bindings.get(usize::from(b16))?.is_global() {
            return None;
        }
        if usize::from(i16_) >= cb.ic.len() {
            return None;
        }
        if let Some(pos) = globals.iter().position(|&(b, i)| b == b16 && i == i16_) {
            return u8::try_from(pos).ok();
        }
        let idx = u8::try_from(globals.len()).ok()?;
        globals.push((b16, i16_));
        Some(idx)
    };

    let mut i = 0usize;
    while i < decoded.len() {
        let (pc, next_pc, ref instr) = decoded[i];
        let oo_idx = u8::try_from(ops.len()).ok()?;
        orig_pc_to_oo.push((pc, oo_idx));

        // Handle fused `PushMethodByName` / `PushThisMethodByName` + args + `Call` + `PopIntoRegister`/`Pop`.
        if matches!(
            instr,
            Instruction::PushMethodByName { .. } | Instruction::PushThisMethodByName { .. }
        ) {
            let (recv, method_ic) = match *instr {
                Instruction::PushMethodByName { value, ic_index } => (
                    CallRecv::Reg(check_reg(u32::from(value))?),
                    u16::try_from(u32::from(ic_index)).ok()?,
                ),
                Instruction::PushThisMethodByName { ic_index } => {
                    (CallRecv::This, u16::try_from(u32::from(ic_index)).ok()?)
                }
                _ => unreachable!(),
            };
            let mut j = i + 1;
            let mut args_arr = [CallArg::None; 2];
            let mut argc: u8 = 0;
            while j < decoded.len() && usize::from(argc) < 2 {
                let (j_pc, _, ref j_instr) = decoded[j];
                if is_jump_target(j_pc) {
                    return None;
                }
                match *j_instr {
                    Instruction::Call { .. } => break,
                    Instruction::PushFromRegister { src }
                    | Instruction::PushFromRegisterTake { src } => {
                        args_arr[usize::from(argc)] = CallArg::Reg(check_reg(u32::from(src))?);
                        argc += 1;
                        j += 1;
                    }
                    Instruction::GetThisPropertyByName { dst, ic_index }
                        if j + 1 < decoded.len() && !is_jump_target(decoded[j + 1].0) =>
                    {
                        if let Instruction::PushFromRegisterTake { src }
                        | Instruction::PushFromRegister { src } = decoded[j + 1].2
                            && u32::from(src) == u32::from(dst)
                        {
                            let p_cache = alloc_prop_cache(u32::from(ic_index))?;
                            args_arr[usize::from(argc)] = CallArg::ThisProp {
                                prop_cache: p_cache,
                            };
                            argc += 1;
                            j += 2;
                        } else {
                            return None;
                        }
                    }
                    Instruction::GetNameGlobal {
                        dst,
                        binding_index,
                        ic_index,
                    } if j + 1 < decoded.len() && !is_jump_target(decoded[j + 1].0) => {
                        if let Instruction::PushFromRegisterTake { src }
                        | Instruction::PushFromRegister { src } = decoded[j + 1].2
                            && u32::from(src) == u32::from(dst)
                        {
                            let g_idx =
                                intern_global(u32::from(binding_index), u32::from(ic_index))?;
                            args_arr[usize::from(argc)] = CallArg::Global(g_idx);
                            argc += 1;
                            j += 2;
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            if j + 1 >= decoded.len()
                || is_jump_target(decoded[j].0)
                || is_jump_target(decoded[j + 1].0)
            {
                return None;
            }
            let Instruction::Call { argument_count } = decoded[j].2 else {
                return None;
            };
            if u32::from(argument_count) != u32::from(argc) {
                return None;
            }
            let after_call_orig_pc = decoded[j].1 as u32;
            let dst = match decoded[j + 1].2 {
                Instruction::PopIntoRegister { dst } => check_reg(u32::from(dst))?,
                Instruction::Pop => u8::MAX,
                _ => return None,
            };
            let is_tail = dst != u8::MAX
                && j + 2 < decoded.len()
                && !is_jump_target(decoded[j + 2].0)
                && matches!(
                    decoded[j + 2].2,
                    Instruction::ReturnValue { src } if u32::from(src) == u32::from(dst)
                );
            let site_idx = u8::try_from(call_sites.len()).ok()?;
            call_sites.push(CallSiteMeta {
                dst,
                argc,
                ret_on_stack: true,
                is_tail,
                recv,
                method_ic,
                call_cache: site_idx,
                branch_after: 0,
                branch_target: 0,
                arg0: args_arr[0],
                arg1: args_arr[1],
                caller_next_orig_pc: after_call_orig_pc,
            });
            ops.push(OoOp::CallMethod { site_idx });
            orig_pcs.push(pc as u32);
            i = j + 2;
            continue;
        }

        // Fuse `GetThisProperty2` followed by `SetThisPropertyByNameTake` on the same temp register.
        if let Instruction::GetThisProperty2 {
            dst,
            prop_ic1,
            prop_ic2,
        } = *instr
            && i + 1 < decoded.len()
            && !is_jump_target(decoded[i + 1].0)
            && let Instruction::SetThisPropertyByNameTake { value, ic_index } = decoded[i + 1].2
            && u32::from(value) == u32::from(dst)
        {
            ops.push(OoOp::CopyThisProp2ToThisProp {
                c1: alloc_prop_cache(u32::from(prop_ic1))?,
                c2: alloc_prop_cache(u32::from(prop_ic2))?,
                dst_cache: alloc_prop_cache(u32::from(ic_index))?,
                tmp_reg: check_reg(u32::from(dst))?,
            });
            orig_pcs.push(pc as u32);
            if ops.len() > MAX_OO_OPS {
                return None;
            }
            i += 2;
            continue;
        }

        // Check `CheckReturn` followed by `Return`.
        if matches!(instr, Instruction::CheckReturn) {
            if i + 1 < decoded.len()
                && !is_jump_target(decoded[i + 1].0)
                && matches!(decoded[i + 1].2, Instruction::Return)
            {
                ops.push(OoOp::ReturnUndefined);
                orig_pcs.push(pc as u32);
                i += 2;
                continue;
            }
            return None;
        }

        let op = match *instr {
            Instruction::StoreUndefined { dst } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::undefined()))?,
            },
            Instruction::StoreNull { dst } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::null()))?,
            },
            Instruction::StoreTrue { dst } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::new(true)))?,
            },
            Instruction::StoreFalse { dst } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::new(false)))?,
            },
            Instruction::StoreZero { dst } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::new(0i32)))?,
            },
            Instruction::StoreOne { dst } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::new(1i32)))?,
            },
            Instruction::StoreInt8 { dst, value } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::new(i32::from(value))))?,
            },
            Instruction::StoreInt16 { dst, value } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::new(i32::from(value))))?,
            },
            Instruction::StoreInt32 { dst, value } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::new(value)))?,
            },
            Instruction::StoreDouble { dst, value } => OoOp::StoreConst {
                dst: check_reg(u32::from(dst))?,
                const_idx: intern_const(bits_of_const(JsValue::new(value)))?,
            },
            Instruction::Move { dst, src } | Instruction::MoveTake { dst, src } => OoOp::Move {
                dst: check_reg(u32::from(dst))?,
                src: check_reg(u32::from(src))?,
            },
            Instruction::This { dst } => OoOp::LoadThis {
                dst: check_reg(u32::from(dst))?,
            },
            Instruction::IncrementLoopIteration => OoOp::IncLoopIter,
            Instruction::GetThisPropertyByName { dst, ic_index } => OoOp::GetThisProp {
                dst: check_reg(u32::from(dst))?,
                cache: alloc_prop_cache(u32::from(ic_index))?,
            },
            Instruction::SetThisPropertyByName { value, ic_index }
            | Instruction::SetThisPropertyByNameTake { value, ic_index } => OoOp::SetThisProp {
                src: check_reg(u32::from(value))?,
                cache: alloc_prop_cache(u32::from(ic_index))?,
            },
            Instruction::GetThisProperty2 {
                dst,
                prop_ic1,
                prop_ic2,
            } => OoOp::GetThisProp2 {
                dst: check_reg(u32::from(dst))?,
                c1: alloc_prop_cache(u32::from(prop_ic1))?,
                c2: alloc_prop_cache(u32::from(prop_ic2))?,
            },
            Instruction::UpdateThisPropI8 { ic_index, delta } => OoOp::UpdateThisPropI8 {
                cache: alloc_prop_cache(u32::from(ic_index))?,
                delta,
            },
            Instruction::GetPropertyByName {
                dst,
                value,
                ic_index,
            } => OoOp::GetProp {
                dst: check_reg(u32::from(dst))?,
                obj: check_reg(u32::from(value))?,
                cache: alloc_prop_cache(u32::from(ic_index))?,
            },
            Instruction::SetPropertyByName {
                value,
                object,
                ic_index,
            }
            | Instruction::SetPropertyByNameTake {
                value,
                object,
                ic_index,
            } => OoOp::SetProp {
                obj: check_reg(u32::from(object))?,
                src: check_reg(u32::from(value))?,
                cache: alloc_prop_cache(u32::from(ic_index))?,
            },
            Instruction::PropArith {
                kind: PropArith::KIND_THIS_PROP_BY_VAL,
                dst,
                ic1,
                a,
                ..
            } => OoOp::GetThisPropAt {
                dst: check_reg(u32::from(dst))?,
                key: check_reg(u32::from(a))?,
                cache: alloc_prop_cache(u32::from(ic1))?,
            },
            Instruction::GetPropertyByValue {
                dst,
                key,
                receiver,
                object,
            } if u32::from(receiver) == u32::from(object) => OoOp::GetElem {
                dst: check_reg(u32::from(dst))?,
                obj: check_reg(u32::from(object))?,
                key: check_reg(u32::from(key))?,
            },
            Instruction::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
            } if u32::from(receiver) == u32::from(object) => OoOp::SetElem {
                obj: check_reg(u32::from(object))?,
                key: check_reg(u32::from(key))?,
                val: check_reg(u32::from(value))?,
            },
            Instruction::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } => OoOp::GetGlobal {
                dst: check_reg(u32::from(dst))?,
                g_idx: intern_global(u32::from(binding_index), u32::from(ic_index))?,
            },
            Instruction::Add { dst, lhs, rhs } => OoOp::Add {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
            },
            Instruction::Sub { dst, lhs, rhs } => OoOp::Sub {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
            },
            Instruction::AddImm { dst, lhs, rhs } => OoOp::AddImm {
                dst: check_reg(u32::from(dst))?,
                src: check_reg(u32::from(lhs))?,
                imm: rhs,
            },
            Instruction::BitAnd { dst, lhs, rhs } => OoOp::BitAnd {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
            },
            Instruction::BitOr { dst, lhs, rhs } => OoOp::BitOr {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
            },
            Instruction::BitXor { dst, lhs, rhs } => OoOp::BitXor {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
            },
            Instruction::BitAndImm { dst, lhs, rhs } => OoOp::BitAndImm {
                dst: check_reg(u32::from(dst))?,
                src: check_reg(u32::from(lhs))?,
                imm: rhs,
            },
            Instruction::ShiftRight { dst, lhs, rhs } => OoOp::ShiftRight {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
            },
            Instruction::ShiftLeft { dst, lhs, rhs } => OoOp::ShiftLeft {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
            },
            Instruction::ShiftRightImm { dst, lhs, rhs } => OoOp::ShiftRightImm {
                dst: check_reg(u32::from(dst))?,
                src: check_reg(u32::from(lhs))?,
                imm: rhs,
            },
            Instruction::ShiftLeftImm { dst, lhs, rhs } => OoOp::ShiftLeftImm {
                dst: check_reg(u32::from(dst))?,
                src: check_reg(u32::from(lhs))?,
                imm: rhs,
            },
            Instruction::Inc { dst, src } => OoOp::Inc {
                dst: check_reg(u32::from(dst))?,
                src: check_reg(u32::from(src))?,
            },
            Instruction::Dec { dst, src } => OoOp::Dec {
                dst: check_reg(u32::from(dst))?,
                src: check_reg(u32::from(src))?,
            },
            Instruction::LessThan { dst, lhs, rhs } => OoOp::Cmp {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
                op: CmpOp::Lt,
            },
            Instruction::GreaterThan { dst, lhs, rhs } => OoOp::Cmp {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
                op: CmpOp::Gt,
            },
            Instruction::LessThanOrEq { dst, lhs, rhs } => OoOp::Cmp {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
                op: CmpOp::Le,
            },
            Instruction::GreaterThanOrEq { dst, lhs, rhs } => OoOp::Cmp {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
                op: CmpOp::Ge,
            },
            Instruction::Eq { dst, lhs, rhs } => OoOp::Cmp {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
                op: CmpOp::Eq,
            },
            Instruction::NotEq { dst, lhs, rhs } => OoOp::Cmp {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
                op: CmpOp::NotEq,
            },
            Instruction::StrictEq { dst, lhs, rhs } => OoOp::Cmp {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
                op: CmpOp::StrictEq,
            },
            Instruction::StrictNotEq { dst, lhs, rhs } => OoOp::Cmp {
                dst: check_reg(u32::from(dst))?,
                lhs: check_reg(u32::from(lhs))?,
                rhs: check_reg(u32::from(rhs))?,
                op: CmpOp::StrictNotEq,
            },
            Instruction::Jump { address } => {
                let target_pc = address.as_u32() as usize;
                patch_jumps.push((ops.len(), target_pc));
                if target_pc < pc {
                    backedges.push((pc as u32, target_pc));
                }
                OoOp::Jump { target: 0 }
            }
            Instruction::JumpIfTrue { address, value }
            | Instruction::LogicalOr { address, value } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfBool {
                    target: 0,
                    val: check_reg(u32::from(value))?,
                    jump_on_true: true,
                }
            }
            Instruction::JumpIfFalse { address, value }
            | Instruction::LogicalAnd { address, value } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfBool {
                    target: 0,
                    val: check_reg(u32::from(value))?,
                    jump_on_true: false,
                }
            }
            Instruction::JumpIfLooseNull { address, value } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfLooseNull {
                    target: 0,
                    val: check_reg(u32::from(value))?,
                    invert: false,
                }
            }
            Instruction::JumpIfNotLooseNull { address, value } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfLooseNull {
                    target: 0,
                    val: check_reg(u32::from(value))?,
                    invert: true,
                }
            }
            Instruction::JumpIfLooseEq { address, lhs, rhs } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfLooseEq {
                    target: 0,
                    lhs: check_reg(u32::from(lhs))?,
                    rhs: check_reg(u32::from(rhs))?,
                    invert: false,
                }
            }
            Instruction::JumpIfNotLooseEq { address, lhs, rhs } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfLooseEq {
                    target: 0,
                    lhs: check_reg(u32::from(lhs))?,
                    rhs: check_reg(u32::from(rhs))?,
                    invert: true,
                }
            }
            Instruction::JumpIfThisPropLooseNull { address, ic_index } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfThisPropLooseNull {
                    target: 0,
                    cache: alloc_prop_cache(u32::from(ic_index))?,
                    invert: false,
                }
            }
            Instruction::JumpIfThisPropNotLooseNull { address, ic_index } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfThisPropLooseNull {
                    target: 0,
                    cache: alloc_prop_cache(u32::from(ic_index))?,
                    invert: true,
                }
            }
            Instruction::JumpIfThisPropNotLooseEqGlobal {
                address,
                this_ic,
                bind_index,
                global_ic,
            } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfThisPropNotLooseEqGlobal {
                    target: 0,
                    cache: alloc_prop_cache(u32::from(this_ic))?,
                    g_idx: intern_global(u32::from(bind_index), u32::from(global_ic))?,
                }
            }
            Instruction::JumpIfNotLessThan { address, lhs, rhs } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfNotCmp {
                    target: 0,
                    lhs: check_reg(u32::from(lhs))?,
                    rhs: check_reg(u32::from(rhs))?,
                    op: CmpOp::Lt,
                }
            }
            Instruction::JumpIfNotLessThanOrEqual { address, lhs, rhs } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfNotCmp {
                    target: 0,
                    lhs: check_reg(u32::from(lhs))?,
                    rhs: check_reg(u32::from(rhs))?,
                    op: CmpOp::Le,
                }
            }
            Instruction::JumpIfNotGreaterThan { address, lhs, rhs } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfNotCmp {
                    target: 0,
                    lhs: check_reg(u32::from(lhs))?,
                    rhs: check_reg(u32::from(rhs))?,
                    op: CmpOp::Gt,
                }
            }
            Instruction::JumpIfNotGreaterThanOrEqual { address, lhs, rhs } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::JumpIfNotCmp {
                    target: 0,
                    lhs: check_reg(u32::from(lhs))?,
                    rhs: check_reg(u32::from(rhs))?,
                    op: CmpOp::Ge,
                }
            }
            Instruction::LoopIncJumpIfLessThan {
                address,
                counter,
                limit,
            } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::LoopIncJumpIf {
                    target: 0,
                    counter: check_reg(u32::from(counter))?,
                    limit: check_reg(u32::from(limit))?,
                    le: false,
                }
            }
            Instruction::LoopIncJumpIfLessThanOrEqual {
                address,
                counter,
                limit,
            } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                OoOp::LoopIncJumpIf {
                    target: 0,
                    counter: check_reg(u32::from(counter))?,
                    limit: check_reg(u32::from(limit))?,
                    le: true,
                }
            }
            Instruction::CallThisMethod0 { dst, ic_index } => {
                let d = check_call_dst(u32::from(dst), reg_count)?;
                let is_tail = is_tail_after(&decoded, i, d, is_jump_target);
                let site_idx = u8::try_from(call_sites.len()).ok()?;
                call_sites.push(CallSiteMeta {
                    dst: d,
                    argc: 0,
                    ret_on_stack: false,
                    is_tail,
                    recv: CallRecv::This,
                    method_ic: u16::try_from(u32::from(ic_index)).ok()?,
                    call_cache: site_idx,
                    branch_after: 0,
                    branch_target: 0,
                    arg0: CallArg::None,
                    arg1: CallArg::None,
                    caller_next_orig_pc: next_pc as u32,
                });
                OoOp::CallMethod { site_idx }
            }
            Instruction::CallThisMethod1 {
                dst,
                ic_index,
                arg0,
            }
            | Instruction::CallThisMethod1Take {
                dst,
                ic_index,
                arg0,
            } => {
                let d = check_call_dst(u32::from(dst), reg_count)?;
                let is_tail = is_tail_after(&decoded, i, d, is_jump_target);
                let site_idx = u8::try_from(call_sites.len()).ok()?;
                call_sites.push(CallSiteMeta {
                    dst: d,
                    argc: 1,
                    ret_on_stack: false,
                    is_tail,
                    recv: CallRecv::This,
                    method_ic: u16::try_from(u32::from(ic_index)).ok()?,
                    call_cache: site_idx,
                    branch_after: 0,
                    branch_target: 0,
                    arg0: CallArg::Reg(check_reg(u32::from(arg0))?),
                    arg1: CallArg::None,
                    caller_next_orig_pc: next_pc as u32,
                });
                OoOp::CallMethod { site_idx }
            }
            Instruction::CallThisMethod2 {
                dst,
                ic_index,
                arg0,
                arg1,
            } => {
                let d = check_call_dst(u32::from(dst), reg_count)?;
                let is_tail = is_tail_after(&decoded, i, d, is_jump_target);
                let site_idx = u8::try_from(call_sites.len()).ok()?;
                call_sites.push(CallSiteMeta {
                    dst: d,
                    argc: 2,
                    ret_on_stack: false,
                    is_tail,
                    recv: CallRecv::This,
                    method_ic: u16::try_from(u32::from(ic_index)).ok()?,
                    call_cache: site_idx,
                    branch_after: 0,
                    branch_target: 0,
                    arg0: CallArg::Reg(check_reg(u32::from(arg0))?),
                    arg1: CallArg::Reg(check_reg(u32::from(arg1))?),
                    caller_next_orig_pc: next_pc as u32,
                });
                OoOp::CallMethod { site_idx }
            }
            Instruction::CallThisPropMethod0 {
                dst,
                prop_ic,
                method_ic,
            } => {
                let d = check_call_dst(u32::from(dst), reg_count)?;
                let is_tail = is_tail_after(&decoded, i, d, is_jump_target);
                let p_cache = alloc_prop_cache(u32::from(prop_ic))?;
                let site_idx = u8::try_from(call_sites.len()).ok()?;
                call_sites.push(CallSiteMeta {
                    dst: d,
                    argc: 0,
                    ret_on_stack: false,
                    is_tail,
                    recv: CallRecv::ThisProp {
                        prop_cache: p_cache,
                    },
                    method_ic: u16::try_from(u32::from(method_ic)).ok()?,
                    call_cache: site_idx,
                    branch_after: 0,
                    branch_target: 0,
                    arg0: CallArg::None,
                    arg1: CallArg::None,
                    caller_next_orig_pc: next_pc as u32,
                });
                OoOp::CallMethod { site_idx }
            }
            Instruction::CallThisPropMethod1 {
                dst,
                prop_ic,
                method_ic,
                arg0,
            }
            | Instruction::CallThisPropMethod1Take {
                dst,
                prop_ic,
                method_ic,
                arg0,
            } => {
                let d = check_call_dst(u32::from(dst), reg_count)?;
                let is_tail = is_tail_after(&decoded, i, d, is_jump_target);
                let p_cache = alloc_prop_cache(u32::from(prop_ic))?;
                let site_idx = u8::try_from(call_sites.len()).ok()?;
                call_sites.push(CallSiteMeta {
                    dst: d,
                    argc: 1,
                    ret_on_stack: false,
                    is_tail,
                    recv: CallRecv::ThisProp {
                        prop_cache: p_cache,
                    },
                    method_ic: u16::try_from(u32::from(method_ic)).ok()?,
                    call_cache: site_idx,
                    branch_after: 0,
                    branch_target: 0,
                    arg0: CallArg::Reg(check_reg(u32::from(arg0))?),
                    arg1: CallArg::None,
                    caller_next_orig_pc: next_pc as u32,
                });
                OoOp::CallMethod { site_idx }
            }
            Instruction::CallMethod0 {
                dst,
                object,
                ic_index,
            } => {
                let d = check_call_dst(u32::from(dst), reg_count)?;
                let is_tail = is_tail_after(&decoded, i, d, is_jump_target);
                let site_idx = u8::try_from(call_sites.len()).ok()?;
                call_sites.push(CallSiteMeta {
                    dst: d,
                    argc: 0,
                    ret_on_stack: false,
                    is_tail,
                    recv: CallRecv::Reg(check_reg(u32::from(object))?),
                    method_ic: u16::try_from(u32::from(ic_index)).ok()?,
                    call_cache: site_idx,
                    branch_after: 0,
                    branch_target: 0,
                    arg0: CallArg::None,
                    arg1: CallArg::None,
                    caller_next_orig_pc: next_pc as u32,
                });
                OoOp::CallMethod { site_idx }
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
                let d = check_call_dst(u32::from(dst), reg_count)?;
                let is_tail = is_tail_after(&decoded, i, d, is_jump_target);
                let site_idx = u8::try_from(call_sites.len()).ok()?;
                call_sites.push(CallSiteMeta {
                    dst: d,
                    argc: 1,
                    ret_on_stack: false,
                    is_tail,
                    recv: CallRecv::Reg(check_reg(u32::from(object))?),
                    method_ic: u16::try_from(u32::from(ic_index)).ok()?,
                    call_cache: site_idx,
                    branch_after: 0,
                    branch_target: 0,
                    arg0: CallArg::Reg(check_reg(u32::from(arg))?),
                    arg1: CallArg::None,
                    caller_next_orig_pc: next_pc as u32,
                });
                OoOp::CallMethod { site_idx }
            }
            Instruction::CallMethod2 {
                dst,
                object,
                ic_index,
                arg0,
                arg1,
            } => {
                let d = check_call_dst(u32::from(dst), reg_count)?;
                let is_tail = is_tail_after(&decoded, i, d, is_jump_target);
                let site_idx = u8::try_from(call_sites.len()).ok()?;
                call_sites.push(CallSiteMeta {
                    dst: d,
                    argc: 2,
                    ret_on_stack: false,
                    is_tail,
                    recv: CallRecv::Reg(check_reg(u32::from(object))?),
                    method_ic: u16::try_from(u32::from(ic_index)).ok()?,
                    call_cache: site_idx,
                    branch_after: 0,
                    branch_target: 0,
                    arg0: CallArg::Reg(check_reg(u32::from(arg0))?),
                    arg1: CallArg::Reg(check_reg(u32::from(arg1))?),
                    caller_next_orig_pc: next_pc as u32,
                });
                OoOp::CallMethod { site_idx }
            }
            Instruction::ReturnValue { src } => OoOp::ReturnValue {
                src: check_reg(u32::from(src))?,
            },
            Instruction::Return => OoOp::ReturnUndefined,
            _ => return None,
        };

        ops.push(op);
        orig_pcs.push(pc as u32);
        if ops.len() > MAX_OO_OPS {
            return None;
        }
        i += 1;
    }

    // Resolve all jump targets to `OoOp` indices.
    let resolve_target = |target_pc: usize| -> Option<u8> {
        orig_pc_to_oo
            .binary_search_by_key(&target_pc, |&(p, _)| p)
            .ok()
            .map(|idx| orig_pc_to_oo[idx].1)
    };
    for (op_idx, target_pc) in patch_jumps {
        let t = resolve_target(target_pc)?;
        match &mut ops[op_idx] {
            OoOp::Jump { target }
            | OoOp::JumpIfBool { target, .. }
            | OoOp::JumpIfLooseNull { target, .. }
            | OoOp::JumpIfLooseEq { target, .. }
            | OoOp::JumpIfThisPropLooseNull { target, .. }
            | OoOp::JumpIfThisPropNotLooseEqGlobal { target, .. }
            | OoOp::JumpIfNotCmp { target, .. }
            | OoOp::LoopIncJumpIf { target, .. } => *target = t,
            _ => return None,
        }
    }

    // Attach optional forward `JumpIfBool` metadata onto preceding `CallMethod` sites so
    // zero-frame `OoLeaf` calls can branch directly without an extra dispatch.
    for k in 0..ops.len().saturating_sub(1) {
        if let OoOp::CallMethod { site_idx } = ops[k]
            && let OoOp::JumpIfBool {
                target,
                val,
                jump_on_true,
            } = ops[k + 1]
            && usize::from(target) > k
            && !is_jump_target(orig_pcs[k + 1] as usize)
        {
            let site = &mut call_sites[usize::from(site_idx)];
            if site.dst == val {
                site.branch_after = if jump_on_true { 1 } else { 2 };
                site.branch_target = target;
            }
        }
    }

    let mut resolved_backedges: Vec<(u32, u8)> = Vec::with_capacity(backedges.len());
    for (orig_bpc, target_pc) in backedges {
        if let Some(t) = resolve_target(target_pc) {
            resolved_backedges.push((orig_bpc, t));
        }
    }

    let mut param_regs = [0u8; 4];
    for p in 0..usize::from(cb.simple_param_count) {
        let r = cb.simple_param_regs[p];
        if r >= reg_count {
            return None;
        }
        param_regs[p] = r;
    }

    // Derive an optional zero-frame `OoLeaf` summary from `cb.leaf_fast_path`,
    // allocating dedicated cache slots so read/write cache invariants stay disjoint.
    let leaf = match cb.leaf_fast_path {
        LeafFastPath::ReturnBool(b) => OoLeaf::ReturnConst {
            val: bits_of_const(JsValue::new(b)),
        },
        LeafFastPath::ReturnNull => OoLeaf::ReturnConst {
            val: bits_of_const(JsValue::null()),
        },
        LeafFastPath::ReturnUndefined => OoLeaf::ReturnConst {
            val: bits_of_const(JsValue::undefined()),
        },
        LeafFastPath::ReturnI32(v) => OoLeaf::ReturnConst {
            val: bits_of_const(JsValue::new(v)),
        },
        LeafFastPath::ReturnThisProp(ic) => {
            alloc_prop_cache(ic).map_or(OoLeaf::None, |cache| OoLeaf::ReturnThisProp { cache })
        }
        LeafFastPath::SetThisPropBool(ic, b) => {
            alloc_prop_cache(ic).map_or(OoLeaf::None, |cache| OoLeaf::SetThisPropConst {
                cache,
                val: bits_of_const(JsValue::new(b)),
            })
        }
        LeafFastPath::SetThisPropI32(ic, v) => {
            alloc_prop_cache(ic).map_or(OoLeaf::None, |cache| OoLeaf::SetThisPropConst {
                cache,
                val: bits_of_const(JsValue::new(v)),
            })
        }
        LeafFastPath::SetThisPropArg0(ic) => {
            alloc_prop_cache(ic).map_or(OoLeaf::None, |cache| OoLeaf::SetThisPropArg0 { cache })
        }
        LeafFastPath::SetThisPropGlobal {
            bind_idx,
            global_ic,
            set_ic,
        } => {
            if let (Some(cache), Some(g_idx)) = (
                alloc_prop_cache(u32::from(set_ic)),
                intern_global(u32::from(bind_idx), u32::from(global_ic)),
            ) {
                OoLeaf::SetThisPropGlobal { cache, g_idx }
            } else {
                OoLeaf::None
            }
        }
        LeafFastPath::IncThisProp(get_ic, set_ic) => {
            if cb
                .ic
                .get(get_ic as usize)
                .zip(cb.ic.get(set_ic as usize))
                .is_some_and(|(g, s)| g.name == s.name)
                && let Some(cache) = alloc_prop_cache(set_ic)
            {
                OoLeaf::IncThisProp { cache }
            } else {
                OoLeaf::None
            }
        }
        LeafFastPath::BitOpThisPropGlobal {
            get_ic,
            bind_idx,
            global_ic,
            set_ic,
            is_and,
        } => {
            if cb
                .ic
                .get(usize::from(get_ic))
                .zip(cb.ic.get(usize::from(set_ic)))
                .is_some_and(|(g, s)| g.name == s.name)
                && let (Some(cache), Some(g_idx)) = (
                    alloc_prop_cache(u32::from(set_ic)),
                    intern_global(u32::from(bind_idx), u32::from(global_ic)),
                )
            {
                OoLeaf::BitOpThisPropGlobal {
                    cache,
                    g_idx,
                    is_and,
                }
            } else {
                OoLeaf::None
            }
        }
        LeafFastPath::BitTestOrEqThisPropGlobals {
            get_ic,
            mask_bind,
            mask_ic,
            eq_bind,
            eq_ic,
        } => {
            if let (Some(cache), Some(g_mask), Some(g_eq)) = (
                alloc_prop_cache(u32::from(get_ic)),
                intern_global(u32::from(mask_bind), u32::from(mask_ic)),
                intern_global(u32::from(eq_bind), u32::from(eq_ic)),
            ) {
                OoLeaf::BitTestOrEqThisPropGlobals {
                    cache,
                    g_mask,
                    g_eq,
                }
            } else {
                OoLeaf::None
            }
        }
        LeafFastPath::CallThisProp0ReturnThisProp {
            prop_ic,
            method_ic,
            ret_prop_ic,
        } => {
            if let (Some(prop_cache), Some(ret_cache), Ok(call_cache)) = (
                alloc_prop_cache(u32::from(prop_ic)),
                alloc_prop_cache(u32::from(ret_prop_ic)),
                u8::try_from(call_sites.len() + extra_call_caches),
            ) {
                extra_call_caches += 1;
                OoLeaf::CallThisProp0ReturnThisProp {
                    prop_cache,
                    call_cache,
                    method_ic,
                    ret_cache,
                }
            } else {
                OoLeaf::None
            }
        }
        LeafFastPath::IncThisPropCallThisProp0ReturnThisProp2 {
            inc_get_ic,
            inc_set_ic,
            prop_ic,
            method_ic,
            ret_ic1,
            ret_ic2,
        } => {
            if cb
                .ic
                .get(usize::from(inc_get_ic))
                .zip(cb.ic.get(usize::from(inc_set_ic)))
                .is_some_and(|(g, s)| g.name == s.name)
                && let (
                    Some(inc_cache),
                    Some(prop_cache),
                    Some(ret_c1),
                    Some(ret_c2),
                    Ok(call_cache),
                ) = (
                    alloc_prop_cache(u32::from(inc_set_ic)),
                    alloc_prop_cache(u32::from(prop_ic)),
                    alloc_prop_cache(u32::from(ret_ic1)),
                    alloc_prop_cache(u32::from(ret_ic2)),
                    u8::try_from(call_sites.len() + extra_call_caches),
                )
            {
                extra_call_caches += 1;
                OoLeaf::IncThisPropCallThisProp0ReturnThisProp2 {
                    inc_cache,
                    prop_cache,
                    call_cache,
                    method_ic,
                    ret_c1,
                    ret_c2,
                }
            } else {
                OoLeaf::None
            }
        }
        _ => OoLeaf::None,
    };

    let global_slots = (0..globals.len())
        .map(|_| Cell::new(u32::MAX))
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let prop_caches = prop_cache_ics
        .into_iter()
        .map(PropQuickCache::new)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let call_caches = (0..(call_sites.len() + extra_call_caches))
        .map(|_| CallQuickCache::new())
        .collect::<Vec<_>>()
        .into_boxed_slice();

    Some(OoProgram {
        cached_epoch: Cell::new(u64::MAX),
        cached_realm: Cell::new(0),
        cached_global_shape: Cell::new(0),
        cached_global_lex_slots: Cell::new(usize::MAX),
        ops: ops.into_boxed_slice(),
        orig_pcs: orig_pcs.into_boxed_slice(),
        consts: consts.into_boxed_slice(),
        reg_count,
        param_count: cb.simple_param_count,
        param_regs,
        leaf,
        globals: globals.into_boxed_slice(),
        global_slots,
        prop_caches,
        call_sites: call_sites.into_boxed_slice(),
        call_caches,
        backedges: resolved_backedges.into_boxed_slice(),
        bailout_strikes: Cell::new(0),
    })
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline]
fn check_call_dst(dst: u32, reg_count: u8) -> Option<u8> {
    if dst == u32::MAX {
        return Some(u8::MAX);
    }
    let d8 = u8::try_from(dst).ok()?;
    (d8 < reg_count).then_some(d8)
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline]
fn is_tail_after(
    decoded: &[(usize, usize, Instruction)],
    i: usize,
    dst: u8,
    is_jump_target: impl Fn(usize) -> bool,
) -> bool {
    dst != u8::MAX
        && i + 1 < decoded.len()
        && !is_jump_target(decoded[i + 1].0)
        && matches!(
            decoded[i + 1].2,
            Instruction::ReturnValue { src } if u32::from(src) == u32::from(dst)
        )
}

#[cfg(not(feature = "jsvalue-enum"))]
fn instr_jump_target(instr: &Instruction) -> Option<usize> {
    match *instr {
        Instruction::Jump { address }
        | Instruction::JumpIfTrue { address, .. }
        | Instruction::JumpIfFalse { address, .. }
        | Instruction::LogicalOr { address, .. }
        | Instruction::LogicalAnd { address, .. }
        | Instruction::Coalesce { address, .. }
        | Instruction::JumpIfNotUndefined { address, .. }
        | Instruction::JumpIfLooseNull { address, .. }
        | Instruction::JumpIfNotLooseNull { address, .. }
        | Instruction::JumpIfLooseEq { address, .. }
        | Instruction::JumpIfNotLooseEq { address, .. }
        | Instruction::JumpIfThisPropLooseNull { address, .. }
        | Instruction::JumpIfThisPropNotLooseNull { address, .. }
        | Instruction::JumpIfThisPropNotLooseEqGlobal { address, .. }
        | Instruction::JumpIfNotLessThan { address, .. }
        | Instruction::JumpIfNotLessThanOrEqual { address, .. }
        | Instruction::JumpIfNotGreaterThan { address, .. }
        | Instruction::JumpIfNotGreaterThanOrEqual { address, .. }
        | Instruction::JumpIfNotEqual { address, .. }
        | Instruction::LoopIncJumpIfLessThan { address, .. }
        | Instruction::LoopIncJumpIfLessThanOrEqual { address, .. }
        | Instruction::LoopIncJumpIfLtBinding { address, .. }
        | Instruction::LoopIncJumpIfLeBinding { address, .. } => Some(address.as_u32() as usize),
        _ => None,
    }
}

/// Active call frame inside [`try_exec_oo_loop`].
#[cfg(not(feature = "jsvalue-enum"))]
#[derive(Clone, Copy)]
struct OoFrame {
    cb: *const CodeBlock,
    prog: *const OoProgram,
    this_bits: RawJsValueBits,
    this_shape: usize,
    this_storage: *mut JsValue,
    this_is_proto: bool,
    func_bits: RawJsValueBits,
    reg_base: u16,
    pc: u8,
    /// Return register in caller (`u8::MAX` = discard).
    ret_dst: u8,
    ret_on_stack: bool,
    is_tail: bool,
    caller_next_orig_pc: u32,
    loop_iter: u64,
}

#[cfg(not(feature = "jsvalue-enum"))]
impl OoFrame {
    const EMPTY: Self = Self {
        cb: std::ptr::null(),
        prog: std::ptr::null(),
        this_bits: RawJsValueBits::EMPTY,
        this_shape: 0,
        this_storage: std::ptr::null_mut(),
        this_is_proto: false,
        func_bits: RawJsValueBits::EMPTY,
        reg_base: 0,
        pc: 0,
        ret_dst: u8::MAX,
        ret_on_stack: false,
        is_tail: false,
        caller_next_orig_pc: 0,
        loop_iter: 0,
    };
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn ensure_prog_valid(
    prog: &OoProgram,
    ic_epoch: u64,
    realm_addr: usize,
    global_shape: usize,
    global_lex_slots: usize,
) {
    if prog.cached_epoch.get() == ic_epoch
        && prog.cached_realm.get() == realm_addr
        && prog.cached_global_shape.get() == global_shape
        && prog.cached_global_lex_slots.get() == global_lex_slots
    {
        return;
    }
    invalidate_prog_caches(prog, ic_epoch, realm_addr, global_shape, global_lex_slots);
}

#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
fn invalidate_prog_caches(
    prog: &OoProgram,
    ic_epoch: u64,
    realm_addr: usize,
    global_shape: usize,
    global_lex_slots: usize,
) {
    if prog.cached_epoch.get() != ic_epoch || prog.cached_realm.get() != realm_addr {
        for pc in &prog.prop_caches {
            pc.clear();
        }
        for cc in &prog.call_caches {
            cc.clear();
        }
    }
    for gs in &prog.global_slots {
        gs.set(u32::MAX);
    }
    prog.cached_epoch.set(ic_epoch);
    prog.cached_realm.set(realm_addr);
    prog.cached_global_shape.set(global_shape);
    prog.cached_global_lex_slots.set(global_lex_slots);
}

#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
fn drop_js_value_cold(val: JsValue) {
    drop(val);
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn clone_from_bits(bits: RawJsValueBits) -> JsValue {
    let borrowed = unsafe { JsValue::from_raw_bits_borrowed(bits) };
    if borrowed.is_pointer() {
        (*borrowed).clone()
    } else {
        std::mem::ManuallyDrop::into_inner(borrowed)
    }
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn write_heap_slot(
    slot_ptr: *mut JsValue,
    new_bits: RawJsValueBits,
    deferred_drops: &mut Vec<JsValue>,
) {
    let old_bits = unsafe { (*slot_ptr).to_raw_bits() };
    if old_bits == new_bits {
        return;
    }
    let old_b = unsafe { JsValue::from_raw_bits_borrowed(old_bits) };
    let new_b = unsafe { JsValue::from_raw_bits_borrowed(new_bits) };
    if !new_b.is_pointer() && !old_b.is_pointer() {
        // Primitive over primitive (i32/f64/bool/null/undefined): single 8-byte store.
        let nv = std::mem::ManuallyDrop::into_inner(new_b);
        unsafe { std::ptr::write(slot_ptr, nv) };
        return;
    }
    unsafe { write_heap_slot_pointer(slot_ptr, old_bits, new_bits, deferred_drops) };
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn write_heap_slot_pointer(
    slot_ptr: *mut JsValue,
    old_bits: RawJsValueBits,
    new_bits: RawJsValueBits,
    deferred_drops: &mut Vec<JsValue>,
) {
    let old_b = unsafe { JsValue::from_raw_bits_borrowed(old_bits) };
    let new_b = unsafe { JsValue::from_raw_bits_borrowed(new_bits) };
    // Fast inline path when both sides are either non-pointers or `JsObject`s (zero `drop_glue`).
    let new_ok = !new_b.is_pointer() || new_b.is_object();
    let old_ok = !old_b.is_pointer() || (old_b.is_object() && boa_gc::finalizer_safe());
    if new_ok && old_ok {
        let new_val = if new_b.is_pointer() {
            (*new_b).clone()
        } else {
            std::mem::ManuallyDrop::into_inner(new_b)
        };
        let old_val = unsafe { std::ptr::replace(slot_ptr, new_val) };
        if old_b.is_pointer() {
            unsafe { old_val.drop_pointer_when_finalizer_safe() };
        } else {
            std::mem::forget(old_val);
        }
        return;
    }
    unsafe { write_heap_slot_slow(slot_ptr, new_bits, deferred_drops) };
}

#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
unsafe fn write_heap_slot_slow(
    slot_ptr: *mut JsValue,
    new_bits: RawJsValueBits,
    deferred_drops: &mut Vec<JsValue>,
) {
    let new_val = unsafe { clone_from_bits(new_bits) };
    let old = unsafe { std::ptr::replace(slot_ptr, new_val) };
    if old.is_pointer() {
        if old.is_object() {
            if boa_gc::finalizer_safe() {
                unsafe { old.drop_pointer_when_finalizer_safe() };
            } else {
                drop_js_value_cold(old);
            }
        } else {
            deferred_drops.push(old);
        }
    } else {
        std::mem::forget(old);
    }
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn lookup_prop_slot_ptr<const WRITE: bool>(
    cb: &CodeBlock,
    prop_caches_ptr: *const PropQuickCache,
    cache_idx: u8,
    obj_bits: RawJsValueBits,
    shape_addr: usize,
    ic_epoch: u64,
) -> Option<usize> {
    let c = unsafe { &*prop_caches_ptr.add(usize::from(cache_idx)) };
    if c.shape0.get() == shape_addr {
        return Some(c.slot0.get() as usize);
    }
    if c.shape1.get() == shape_addr {
        return Some(c.slot1.get() as usize);
    }
    lookup_prop_slot_populate_bits::<WRITE>(cb, c, obj_bits, shape_addr, ic_epoch)
}

#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
fn lookup_prop_slot_populate_bits<const WRITE: bool>(
    cb: &CodeBlock,
    c: &PropQuickCache,
    obj_bits: RawJsValueBits,
    shape_addr: usize,
    ic_epoch: u64,
) -> Option<usize> {
    let ov = unsafe { JsValue::from_raw_bits_borrowed(obj_bits) };
    let obj_ref = ov.as_object_borrowed()?;
    lookup_prop_slot_populate::<WRITE>(cb, c, &obj_ref, shape_addr, ic_epoch)
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn lookup_prop_slot_obj<const WRITE: bool>(
    cb: &CodeBlock,
    prop_caches_ptr: *const PropQuickCache,
    cache_idx: u8,
    obj_ref: &JsObject,
    shape_addr: usize,
    ic_epoch: u64,
) -> Option<usize> {
    let c = unsafe { &*prop_caches_ptr.add(usize::from(cache_idx)) };
    if c.shape0.get() == shape_addr {
        return Some(c.slot0.get() as usize);
    }
    if c.shape1.get() == shape_addr {
        return Some(c.slot1.get() as usize);
    }
    lookup_prop_slot_populate::<WRITE>(cb, c, obj_ref, shape_addr, ic_epoch)
}

#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
fn lookup_prop_slot_populate<const WRITE: bool>(
    cb: &CodeBlock,
    c: &PropQuickCache,
    obj_ref: &JsObject,
    shape_addr: usize,
    ic_epoch: u64,
) -> Option<usize> {
    let ic = unsafe { cb.ic.get_unchecked(usize::from(c.ic_idx)) };
    let slot = if let Some(s) = ic.lookup_own_writable_slot(shape_addr, ic_epoch) {
        s
    } else if !WRITE && let Some(s) = ic.lookup_own_data_slot(shape_addr, ic_epoch) {
        s
    } else {
        let ok_vtable = if WRITE {
            has_ordinary_set(obj_ref)
        } else {
            has_ordinary_proto_lookup(obj_ref)
        };
        if !ok_vtable {
            return None;
        }
        let obj = unsafe { obj_ref.as_ref_fast() };
        let key = PropertyKey::String(ic.name.clone());
        let found = obj.shape().lookup(&key)?;
        if found.attributes.is_accessor_descriptor() {
            return None;
        }
        if WRITE && !found.attributes.contains(SlotAttributes::WRITABLE) {
            return None;
        }
        found.index as usize
    };
    let slot_u32 = slot as u32;
    if c.shape0.get() == 0 || c.shape0.get() == shape_addr {
        c.shape0.set(shape_addr);
        c.slot0.set(slot_u32);
    } else {
        c.shape1.set(shape_addr);
        c.slot1.set(slot_u32);
    }
    Some(slot)
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn read_global_bits_fast(
    cb: &CodeBlock,
    prog: &OoProgram,
    g_idx: u8,
    realm: &crate::realm::Realm,
    global_shape: usize,
    global_storage_ptr: *const JsValue,
    ic_epoch: u64,
) -> Option<RawJsValueBits> {
    let slot_cell = unsafe { prog.global_slots.get_unchecked(usize::from(g_idx)) };
    let slot = slot_cell.get();
    if slot != u32::MAX {
        return Some(unsafe { (*global_storage_ptr.add(slot as usize)).to_raw_bits() });
    }
    read_global_bits_populate(
        cb,
        prog,
        g_idx,
        slot_cell,
        realm,
        global_shape,
        global_storage_ptr,
        ic_epoch,
    )
}

#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn read_global_bits_populate(
    cb: &CodeBlock,
    prog: &OoProgram,
    g_idx: u8,
    slot_cell: &Cell<u32>,
    realm: &crate::realm::Realm,
    global_shape: usize,
    global_storage_ptr: *const JsValue,
    ic_epoch: u64,
) -> Option<RawJsValueBits> {
    let (bind_idx, ic_idx) = unsafe { *prog.globals.get_unchecked(usize::from(g_idx)) };
    if !unsafe { cb.bindings.get_unchecked(usize::from(bind_idx)) }.is_global() {
        return None;
    }
    let ic = unsafe { cb.ic.get_unchecked(usize::from(ic_idx)) };
    if !ic.is_absent_from_global_lexical(realm) {
        return None;
    }
    let slot = if let Some(s) = ic.lookup_own_data_slot(global_shape, ic_epoch) {
        s
    } else {
        let gobj_ref = realm.global_object();
        if !has_ordinary_proto_lookup(gobj_ref) {
            return None;
        }
        let gobj = unsafe { gobj_ref.as_ref_fast() };
        let key = PropertyKey::String(ic.name.clone());
        let found = gobj.shape().lookup(&key)?;
        if found.attributes.is_accessor_descriptor() {
            return None;
        }
        found.index as usize
    };
    slot_cell.set(slot as u32);
    Some(unsafe { (*global_storage_ptr.add(slot)).to_raw_bits() })
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn lookup_call_target_by_idx(
    cb: &CodeBlock,
    prog: &OoProgram,
    call_cache: u8,
    method_ic: u16,
    recv_bits: RawJsValueBits,
    shape_addr: usize,
    caller_realm_addr: usize,
    ic_epoch: u64,
) -> Option<(*const CodeBlock, *const OoProgram, RawJsValueBits)> {
    let c = unsafe { prog.call_caches.get_unchecked(usize::from(call_cache)) };
    let e0 = &c.entries[0];
    if e0.shape.get() == shape_addr {
        return Some((e0.cb.get(), e0.prog.get(), e0.func_bits.get()));
    }
    let e1 = &c.entries[1];
    if e1.shape.get() == shape_addr {
        return Some((e1.cb.get(), e1.prog.get(), e1.func_bits.get()));
    }
    let e2 = &c.entries[2];
    if e2.shape.get() == shape_addr {
        return Some((e2.cb.get(), e2.prog.get(), e2.func_bits.get()));
    }
    let e3 = &c.entries[3];
    if e3.shape.get() == shape_addr {
        return Some((e3.cb.get(), e3.prog.get(), e3.func_bits.get()));
    }
    lookup_call_target_populate(
        cb,
        c,
        method_ic,
        recv_bits,
        shape_addr,
        caller_realm_addr,
        ic_epoch,
    )
}

#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
fn lookup_call_target_populate(
    cb: &CodeBlock,
    c: &CallQuickCache,
    method_ic: u16,
    recv_bits: RawJsValueBits,
    shape_addr: usize,
    caller_realm_addr: usize,
    ic_epoch: u64,
) -> Option<(*const CodeBlock, *const OoProgram, RawJsValueBits)> {
    let rv = unsafe { JsValue::from_raw_bits_borrowed(recv_bits) };
    let recv_obj = rv.as_object_borrowed()?;
    let ic = unsafe { cb.ic.get_unchecked(usize::from(method_ic)) };
    let (callee_cb_ptr, func_bits) =
        if let Some(hit) = ic.lookup_fast_method(shape_addr, ic_epoch, caller_realm_addr) {
            hit
        } else {
            if !has_ordinary_proto_lookup(&recv_obj) {
                return None;
            }
            let key = PropertyKey::String(ic.name.clone());
            let mut cur_proto = {
                let r = unsafe { recv_obj.as_ref_fast() };
                if r.shape().lookup(&key).is_some() {
                    return None;
                }
                r.shape().prototype()
            };
            let mut resolved: Option<(*const CodeBlock, RawJsValueBits)> = None;
            let mut hops = 0usize;
            let ordinary_call: fn(
                &JsObject,
                usize,
                &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
            )
                -> crate::JsResult<crate::object::internal_methods::CallValue> = function_call;
            while let Some(proto) = cur_proto {
                if hops >= 6 || !has_ordinary_proto_lookup(&proto) {
                    return None;
                }
                hops += 1;
                let p_ref = unsafe { proto.as_ref_fast() };
                p_ref.mark_as_prototype();
                let p_shape = p_ref.shape();
                if let Some(slot) = p_shape.lookup(&key) {
                    if slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    let val = unsafe {
                        p_ref
                            .properties()
                            .storage
                            .get_unchecked(slot.index as usize)
                    };
                    let func_obj = val.as_object_borrowed()?;
                    if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
                        return None;
                    }
                    let func = func_obj.downcast_ref::<OrdinaryFunction>()?;
                    let cflags = func.code.flags.get();
                    if cflags.intersects(CodeBlockFlags::SLOW_CALL_MASK)
                        || !func.environments.is_empty()
                        || func.realm().addr() as usize != caller_realm_addr
                    {
                        return None;
                    }
                    resolved = Some((std::ptr::from_ref(&*func.code), val.to_raw_bits()));
                    break;
                }
                cur_proto = p_shape.prototype();
            }
            resolved?
        };
    let callee_prog_ptr = get_or_compile_oo_program(unsafe { &*callee_cb_ptr })?;
    for e in &c.entries {
        let cur = e.shape.get();
        if cur == 0 || cur == shape_addr {
            e.shape.set(shape_addr);
            e.cb.set(callee_cb_ptr);
            e.prog.set(callee_prog_ptr);
            e.func_bits.set(func_bits);
            return Some((callee_cb_ptr, callee_prog_ptr, func_bits));
        }
    }
    let idx = (c.next.get() as usize) & 3;
    let e = &c.entries[idx];
    e.shape.set(shape_addr);
    e.cb.set(callee_cb_ptr);
    e.prog.set(callee_prog_ptr);
    e.func_bits.set(func_bits);
    c.next.set(((idx + 1) & 3) as u8);
    Some((callee_cb_ptr, callee_prog_ptr, func_bits))
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn try_exec_oo_leaf(
    callee_cb: &CodeBlock,
    callee_prog: &OoProgram,
    recv_bits: RawJsValueBits,
    recv_shape: usize,
    recv_storage: *mut JsValue,
    recv_is_proto: bool,
    a0_bits: RawJsValueBits,
    realm: &crate::realm::Realm,
    caller_realm_addr: usize,
    global_shape: usize,
    global_lex_slots: usize,
    global_storage_ptr: *const JsValue,
    ic_epoch: u64,
    undef_bits: RawJsValueBits,
    true_bits: RawJsValueBits,
    false_bits: RawJsValueBits,
    deferred_drops: &mut Vec<JsValue>,
) -> Option<RawJsValueBits> {
    let pc_ptr = callee_prog.prop_caches.as_ptr();
    match callee_prog.leaf {
        OoLeaf::None => None,
        OoLeaf::ReturnConst { val } => Some(val),
        OoLeaf::ReturnThisProp { cache } => {
            let slot = lookup_prop_slot_ptr::<false>(
                callee_cb, pc_ptr, cache, recv_bits, recv_shape, ic_epoch,
            )?;
            Some(unsafe { (*recv_storage.add(slot)).to_raw_bits() })
        }
        OoLeaf::SetThisPropConst { cache, val } => {
            if recv_is_proto {
                return None;
            }
            let slot = lookup_prop_slot_ptr::<true>(
                callee_cb, pc_ptr, cache, recv_bits, recv_shape, ic_epoch,
            )?;
            unsafe { write_heap_slot(recv_storage.add(slot), val, deferred_drops) };
            Some(undef_bits)
        }
        OoLeaf::SetThisPropArg0 { cache } => {
            if recv_is_proto {
                return None;
            }
            let slot = lookup_prop_slot_ptr::<true>(
                callee_cb, pc_ptr, cache, recv_bits, recv_shape, ic_epoch,
            )?;
            unsafe { write_heap_slot(recv_storage.add(slot), a0_bits, deferred_drops) };
            Some(undef_bits)
        }
        OoLeaf::SetThisPropGlobal { cache, g_idx } => {
            if recv_is_proto {
                return None;
            }
            let val = read_global_bits_fast(
                callee_cb,
                callee_prog,
                g_idx,
                realm,
                global_shape,
                global_storage_ptr,
                ic_epoch,
            )?;
            let slot = lookup_prop_slot_ptr::<true>(
                callee_cb, pc_ptr, cache, recv_bits, recv_shape, ic_epoch,
            )?;
            unsafe { write_heap_slot(recv_storage.add(slot), val, deferred_drops) };
            Some(undef_bits)
        }
        OoLeaf::IncThisProp { cache } => {
            if recv_is_proto {
                return None;
            }
            let slot = lookup_prop_slot_ptr::<true>(
                callee_cb, pc_ptr, cache, recv_bits, recv_shape, ic_epoch,
            )?;
            let cur = (unsafe { (*recv_storage.add(slot)).as_i32() })?;
            let next = cur.checked_add(1)?;
            let nv = JsValue::new(next);
            let nb = nv.to_raw_bits();
            unsafe { std::ptr::write(recv_storage.add(slot), nv) };
            Some(nb)
        }
        OoLeaf::BitOpThisPropGlobal {
            cache,
            g_idx,
            is_and,
        } => {
            if recv_is_proto {
                return None;
            }
            let slot = lookup_prop_slot_ptr::<true>(
                callee_cb, pc_ptr, cache, recv_bits, recv_shape, ic_epoch,
            )?;
            let cur = (unsafe { (*recv_storage.add(slot)).as_i32() })?;
            let g_bits = read_global_bits_fast(
                callee_cb,
                callee_prog,
                g_idx,
                realm,
                global_shape,
                global_storage_ptr,
                ic_epoch,
            )?;
            let mask = (unsafe { JsValue::from_raw_bits_borrowed(g_bits).as_i32() })?;
            let next = if is_and { cur & mask } else { cur | mask };
            unsafe { std::ptr::write(recv_storage.add(slot), JsValue::new(next)) };
            Some(undef_bits)
        }
        OoLeaf::BitTestOrEqThisPropGlobals {
            cache,
            g_mask,
            g_eq,
        } => {
            let slot = lookup_prop_slot_ptr::<false>(
                callee_cb, pc_ptr, cache, recv_bits, recv_shape, ic_epoch,
            )?;
            let cur = (unsafe { (*recv_storage.add(slot)).as_i32() })?;
            let m_bits = read_global_bits_fast(
                callee_cb,
                callee_prog,
                g_mask,
                realm,
                global_shape,
                global_storage_ptr,
                ic_epoch,
            )?;
            let mask = (unsafe { JsValue::from_raw_bits_borrowed(m_bits).as_i32() })?;
            if (cur & mask) != 0 {
                return Some(true_bits);
            }
            let eq_bits = read_global_bits_fast(
                callee_cb,
                callee_prog,
                g_eq,
                realm,
                global_shape,
                global_storage_ptr,
                ic_epoch,
            )?;
            let eq_val = (unsafe { JsValue::from_raw_bits_borrowed(eq_bits).as_i32() })?;
            Some(if cur == eq_val { true_bits } else { false_bits })
        }
        OoLeaf::CallThisProp0ReturnThisProp {
            prop_cache,
            call_cache,
            method_ic,
            ret_cache,
        } => {
            let p_slot = lookup_prop_slot_ptr::<false>(
                callee_cb, pc_ptr, prop_cache, recv_bits, recv_shape, ic_epoch,
            )?;
            let inner_bits = unsafe { (*recv_storage.add(p_slot)).to_raw_bits() };
            let inner_v = unsafe { JsValue::from_raw_bits_borrowed(inner_bits) };
            let inner_ref = inner_v.as_object_borrowed()?;
            let (in_sh, in_st, in_pr) = {
                let io = unsafe { inner_ref.as_mut_fast() };
                (
                    io.shape().to_addr_usize(),
                    io.properties.storage.as_mut_ptr(),
                    io.is_prototype(),
                )
            };
            let (in_cb_ptr, in_prog_ptr, _) = lookup_call_target_by_idx(
                callee_cb,
                callee_prog,
                call_cache,
                method_ic,
                inner_bits,
                in_sh,
                caller_realm_addr,
                ic_epoch,
            )?;
            let in_cb = unsafe { &*in_cb_ptr };
            let in_prog = unsafe { &*in_prog_ptr };
            ensure_prog_valid(
                in_prog,
                ic_epoch,
                caller_realm_addr,
                global_shape,
                global_lex_slots,
            );
            let ret_slot = lookup_prop_slot_ptr::<false>(
                callee_cb, pc_ptr, ret_cache, recv_bits, recv_shape, ic_epoch,
            )?;
            // Only execute single-level inner leaves atomically so fallback leaves zero side effects.
            match in_prog.leaf {
                OoLeaf::BitOpThisPropGlobal {
                    cache: icache,
                    g_idx: ig,
                    is_and,
                } => {
                    if in_pr {
                        return None;
                    }
                    let islot = lookup_prop_slot_ptr::<true>(
                        in_cb,
                        in_prog.prop_caches.as_ptr(),
                        icache,
                        inner_bits,
                        in_sh,
                        ic_epoch,
                    )?;
                    let cur = (unsafe { (*in_st.add(islot)).as_i32() })?;
                    let g_bits = read_global_bits_fast(
                        in_cb,
                        in_prog,
                        ig,
                        realm,
                        global_shape,
                        global_storage_ptr,
                        ic_epoch,
                    )?;
                    let mask = (unsafe { JsValue::from_raw_bits_borrowed(g_bits).as_i32() })?;
                    let next = if is_and { cur & mask } else { cur | mask };
                    unsafe { std::ptr::write(in_st.add(islot), JsValue::new(next)) };
                }
                _ => return None,
            }
            Some(unsafe { (*recv_storage.add(ret_slot)).to_raw_bits() })
        }
        OoLeaf::IncThisPropCallThisProp0ReturnThisProp2 {
            inc_cache,
            prop_cache,
            call_cache,
            method_ic,
            ret_c1,
            ret_c2,
        } => {
            if recv_is_proto {
                return None;
            }
            let inc_slot = lookup_prop_slot_ptr::<true>(
                callee_cb, pc_ptr, inc_cache, recv_bits, recv_shape, ic_epoch,
            )?;
            let inc_cur = (unsafe { (*recv_storage.add(inc_slot)).as_i32() })?;
            let inc_next = inc_cur.checked_add(1)?;
            let p_slot = lookup_prop_slot_ptr::<false>(
                callee_cb, pc_ptr, prop_cache, recv_bits, recv_shape, ic_epoch,
            )?;
            if inc_slot == p_slot {
                return None;
            }
            let inner_bits = unsafe { (*recv_storage.add(p_slot)).to_raw_bits() };
            let inner_v = unsafe { JsValue::from_raw_bits_borrowed(inner_bits) };
            let inner_ref = inner_v.as_object_borrowed()?;
            let (in_sh, in_st, in_pr) = {
                let io = unsafe { inner_ref.as_mut_fast() };
                (
                    io.shape().to_addr_usize(),
                    io.properties.storage.as_mut_ptr(),
                    io.is_prototype(),
                )
            };
            let (in_cb_ptr, in_prog_ptr, _) = lookup_call_target_by_idx(
                callee_cb,
                callee_prog,
                call_cache,
                method_ic,
                inner_bits,
                in_sh,
                caller_realm_addr,
                ic_epoch,
            )?;
            let in_cb = unsafe { &*in_cb_ptr };
            let in_prog = unsafe { &*in_prog_ptr };
            ensure_prog_valid(
                in_prog,
                ic_epoch,
                caller_realm_addr,
                global_shape,
                global_lex_slots,
            );
            let OoLeaf::BitOpThisPropGlobal {
                cache: icache,
                g_idx: ig,
                is_and,
            } = in_prog.leaf
            else {
                return None;
            };
            if in_pr {
                return None;
            }
            let islot = lookup_prop_slot_ptr::<true>(
                in_cb,
                in_prog.prop_caches.as_ptr(),
                icache,
                inner_bits,
                in_sh,
                ic_epoch,
            )?;
            let in_cur = (unsafe { (*in_st.add(islot)).as_i32() })?;
            let g_bits = read_global_bits_fast(
                in_cb,
                in_prog,
                ig,
                realm,
                global_shape,
                global_storage_ptr,
                ic_epoch,
            )?;
            let mask = (unsafe { JsValue::from_raw_bits_borrowed(g_bits).as_i32() })?;
            let in_next = if is_and { in_cur & mask } else { in_cur | mask };

            // Pre-validate the return chain `this.<ret1>.<ret2>` before any mutation so
            // any guard failure leaves zero side effects.
            let r1_slot = lookup_prop_slot_ptr::<false>(
                callee_cb, pc_ptr, ret_c1, recv_bits, recv_shape, ic_epoch,
            )?;
            if r1_slot == inc_slot || (recv_storage == in_st && r1_slot == islot) {
                return None;
            }
            let mid_ref = (unsafe { (*recv_storage.add(r1_slot)).as_object_borrowed() })?;
            let mobj = unsafe { mid_ref.as_ref_fast() };
            let r2_slot = lookup_prop_slot_obj::<false>(
                callee_cb,
                pc_ptr,
                ret_c2,
                &mid_ref,
                mobj.shape().to_addr_usize(),
                ic_epoch,
            )?;
            // Commit both i32 updates and read the return value.
            unsafe {
                std::ptr::write(recv_storage.add(inc_slot), JsValue::new(inc_next));
                std::ptr::write(in_st.add(islot), JsValue::new(in_next));
                Some(
                    mobj.properties()
                        .storage
                        .get_unchecked(r2_slot)
                        .to_raw_bits(),
                )
            }
        }
    }
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn eval_loose_eq_no_dda(a_bits: RawJsValueBits, b_bits: RawJsValueBits) -> Option<bool> {
    let a = unsafe { JsValue::from_raw_bits_borrowed(a_bits) };
    let b = unsafe { JsValue::from_raw_bits_borrowed(b_bits) };
    if let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) {
        return Some(ai == bi);
    }
    if a.is_null_or_undefined() {
        return Some(b.is_null_or_undefined());
    }
    if b.is_null_or_undefined() {
        return Some(false);
    }
    if a_bits == b_bits && !a.is_number() {
        return Some(true);
    }
    if a.is_object() && b.is_object() {
        return Some(false);
    }
    if let (Some(ab), Some(bb)) = (a.as_boolean(), b.as_boolean()) {
        return Some(ab == bb);
    }
    None
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn eval_cmp_fast(a_bits: RawJsValueBits, b_bits: RawJsValueBits, op: CmpOp) -> Option<bool> {
    match op {
        CmpOp::Lt | CmpOp::Gt | CmpOp::Le | CmpOp::Ge => {
            let a = unsafe { JsValue::from_raw_bits_borrowed(a_bits) };
            let b = unsafe { JsValue::from_raw_bits_borrowed(b_bits) };
            let ai = a.as_i32()?;
            let bi = b.as_i32()?;
            Some(match op {
                CmpOp::Lt => ai < bi,
                CmpOp::Gt => ai > bi,
                CmpOp::Le => ai <= bi,
                CmpOp::Ge => ai >= bi,
                _ => unreachable!(),
            })
        }
        CmpOp::Eq => eval_loose_eq_no_dda(a_bits, b_bits),
        CmpOp::NotEq => eval_loose_eq_no_dda(a_bits, b_bits).map(|b| !b),
        CmpOp::StrictEq | CmpOp::StrictNotEq => {
            let a = unsafe { JsValue::from_raw_bits_borrowed(a_bits) };
            let b = unsafe { JsValue::from_raw_bits_borrowed(b_bits) };
            let eq = if let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) {
                ai == bi
            } else if a_bits == b_bits && !a.is_number() {
                true
            } else if (a.is_object() && b.is_object())
                || a.is_null_or_undefined()
                || b.is_null_or_undefined()
            {
                false
            } else {
                return None;
            };
            Some(if matches!(op, CmpOp::StrictEq) {
                eq
            } else {
                !eq
            })
        }
    }
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn eval_to_bool_fast(bits: RawJsValueBits) -> Option<bool> {
    let v = unsafe { JsValue::from_raw_bits_borrowed(bits) };
    if let Some(b) = v.as_boolean() {
        return Some(b);
    }
    if let Some(i) = v.as_i32() {
        return Some(i != 0);
    }
    if v.is_null_or_undefined() {
        return Some(false);
    }
    if v.is_object() {
        return Some(true);
    }
    None
}

/// Attempts to execute a hot OO loop starting at `backedge_pc` inside [`OoProgram`].
#[cfg(not(feature = "jsvalue-enum"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn try_exec_oo_loop(
    ctx: &mut Context,
    cb_ptr: *const CodeBlock,
    backedge_pc: u32,
    this_slot: usize,
    rp: usize,
    loop_iter: &mut u64,
    cur_is_fast: bool,
    current_depth: usize,
    recursion_limit: usize,
    caller_realm_addr: usize,
    ic_epoch: u64,
) -> OoOutcome {
    #[cfg(feature = "annex-b")]
    if crate::builtins::is_html_dda::IsHTMLDDA::any_created() {
        return OoOutcome::Skip;
    }
    let cb0 = unsafe { &*cb_ptr };
    let Some(prog0_ptr) = get_or_compile_oo_program(cb0) else {
        return OoOutcome::Skip;
    };
    let prog0 = unsafe { &*prog0_ptr };
    if prog0.call_sites.is_empty() || prog0.bailout_strikes.get() >= 16 {
        return OoOutcome::Skip;
    }
    let Some(&(_, start_oo_pc)) = prog0.backedges.iter().find(|&&(bpc, _)| bpc == backedge_pc)
    else {
        return OoOutcome::Skip;
    };

    // Validate receiver is an object and capture its shape/storage pointer once.
    let this0_bits = unsafe { ctx.vm.stack.stack.get_unchecked(this_slot).to_raw_bits() };
    let (this0_shape, this0_storage, this0_is_proto) = {
        let tv = unsafe { JsValue::from_raw_bits_borrowed(this0_bits) };
        let Some(obj_ref) = tv.as_object_borrowed() else {
            return OoOutcome::Skip;
        };
        let obj = unsafe { obj_ref.as_mut_fast() };
        (
            obj.shape().to_addr_usize(),
            obj.properties.storage.as_mut_ptr(),
            obj.is_prototype(),
        )
    };

    let array_proto_no_indices = crate::builtins::Array::array_proto_chain_has_no_indices(ctx);
    let max_loop_iter = ctx.vm.runtime_limits.loop_iteration_limit();
    let has_interrupt = ctx.interrupt_hook.is_some();

    let (realm_clone, global_shape, global_lex_slots, global_storage_ptr, default_array_shape) = {
        let frame = ctx.vm.frame();
        let global_env = frame.realm.environment();
        let clean_env = if cur_is_fast {
            !global_env.with() && !global_env.poisoned()
        } else {
            frame
                .environments
                .current_declarative_ref(global_env)
                .is_some_and(|env| !env.with() && !env.poisoned())
        };
        if !clean_env {
            return OoOutcome::Skip;
        }
        let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
        let gshape = gobj.shape().to_addr_usize();
        let gptr = gobj.properties().storage.as_ptr();
        let def_arr_shape = frame
            .realm
            .intrinsics()
            .templates()
            .array()
            .shape()
            .to_addr_usize();
        (
            frame.realm.clone(),
            gshape,
            frame.realm.global_lexical_slots(),
            gptr,
            def_arr_shape,
        )
    };

    ensure_prog_valid(
        prog0,
        ic_epoch,
        caller_realm_addr,
        global_shape,
        global_lex_slots,
    );

    let undef_bits = JsValue::undefined().to_raw_bits();
    let true_bits = JsValue::new(true).to_raw_bits();
    let false_bits = JsValue::new(false).to_raw_bits();

    let mut regs = [undef_bits; MAX_OO_REGS];
    let mut frames = [OoFrame::EMPTY; MAX_OO_FRAMES];
    let mut deferred_drops: Vec<JsValue> = Vec::new();

    // Seed frame 0 registers from the VM stack.
    let f0_regs = usize::from(prog0.reg_count);
    for (r, dst) in regs.iter_mut().take(f0_regs).enumerate() {
        *dst = unsafe { ctx.vm.stack.stack.get_unchecked(rp + r).to_raw_bits() };
    }

    let mut sp: usize = 0;
    let mut cur_cb: *const CodeBlock = cb_ptr;
    let mut cur_prog: *const OoProgram = prog0_ptr;
    let mut ops_ptr: *const OoOp = prog0.ops.as_ptr();
    let mut prop_caches_ptr: *const PropQuickCache = prog0.prop_caches.as_ptr();
    let mut cur_this: RawJsValueBits = this0_bits;
    let mut cur_this_shape: usize = this0_shape;
    let mut cur_this_storage: *mut JsValue = this0_storage;
    let mut cur_this_is_proto: bool = this0_is_proto;
    let mut cur_func: RawJsValueBits = RawJsValueBits::EMPTY;
    let mut reg_base: usize = 0;
    let mut pc: usize = usize::from(start_oo_pc);
    let mut cur_loop_iter: u64 = *loop_iter;
    let mut backedge_ticks: u32 = 0;
    let mut ran_backedges: u32 = 0;

    let completed_exit: bool;

    'exec: loop {
        let op = unsafe { *ops_ptr.add(pc) };

        match op {
            OoOp::StoreConst { dst, const_idx } => {
                let prog = unsafe { &*cur_prog };
                let val = unsafe { *prog.consts.get_unchecked(usize::from(const_idx)) };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) = val;
                }
                pc += 1;
            }
            OoOp::LoadThis { dst } => {
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) = cur_this;
                }
                pc += 1;
            }
            OoOp::IncLoopIter => {
                cur_loop_iter = cur_loop_iter.wrapping_add(1);
                if cur_loop_iter > max_loop_iter {
                    cur_loop_iter -= 1;
                    completed_exit = false;
                    break 'exec;
                }
                pc += 1;
            }
            OoOp::Move { dst, src } => {
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        *regs.get_unchecked(reg_base + usize::from(src));
                }
                pc += 1;
            }
            OoOp::GetThisProp { dst, cache } => {
                let cb = unsafe { &*cur_cb };
                let Some(slot) = lookup_prop_slot_ptr::<false>(
                    cb,
                    prop_caches_ptr,
                    cache,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let bits = unsafe { (*cur_this_storage.add(slot)).to_raw_bits() };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) = bits;
                }
                pc += 1;
            }
            OoOp::SetThisProp { src, cache } => {
                if cur_this_is_proto {
                    completed_exit = false;
                    break 'exec;
                }
                let cb = unsafe { &*cur_cb };
                let Some(slot) = lookup_prop_slot_ptr::<true>(
                    cb,
                    prop_caches_ptr,
                    cache,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let val_bits = unsafe { *regs.get_unchecked(reg_base + usize::from(src)) };
                unsafe {
                    write_heap_slot(cur_this_storage.add(slot), val_bits, &mut deferred_drops);
                }
                pc += 1;
            }
            OoOp::GetThisProp2 { dst, c1, c2 } => {
                let cb = unsafe { &*cur_cb };
                let Some(s1) = lookup_prop_slot_ptr::<false>(
                    cb,
                    prop_caches_ptr,
                    c1,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(mid_ref) = (unsafe { (*cur_this_storage.add(s1)).as_object_borrowed() })
                else {
                    completed_exit = false;
                    break 'exec;
                };
                let mobj = unsafe { mid_ref.as_ref_fast() };
                let Some(s2) = lookup_prop_slot_obj::<false>(
                    cb,
                    prop_caches_ptr,
                    c2,
                    &mid_ref,
                    mobj.shape().to_addr_usize(),
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let bits = unsafe { mobj.properties().storage.get_unchecked(s2).to_raw_bits() };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) = bits;
                }
                pc += 1;
            }
            OoOp::CopyThisProp2ToThisProp {
                c1,
                c2,
                dst_cache,
                tmp_reg,
            } => {
                if cur_this_is_proto {
                    completed_exit = false;
                    break 'exec;
                }
                let cb = unsafe { &*cur_cb };
                let Some(s1) = lookup_prop_slot_ptr::<false>(
                    cb,
                    prop_caches_ptr,
                    c1,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(mid_ref) = (unsafe { (*cur_this_storage.add(s1)).as_object_borrowed() })
                else {
                    completed_exit = false;
                    break 'exec;
                };
                let mobj = unsafe { mid_ref.as_ref_fast() };
                let Some(s2) = lookup_prop_slot_obj::<false>(
                    cb,
                    prop_caches_ptr,
                    c2,
                    &mid_ref,
                    mobj.shape().to_addr_usize(),
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(dst_slot) = lookup_prop_slot_ptr::<true>(
                    cb,
                    prop_caches_ptr,
                    dst_cache,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let bits = unsafe { mobj.properties().storage.get_unchecked(s2).to_raw_bits() };
                unsafe {
                    write_heap_slot(cur_this_storage.add(dst_slot), bits, &mut deferred_drops);
                    *regs.get_unchecked_mut(reg_base + usize::from(tmp_reg)) = undef_bits;
                }
                pc += 1;
            }
            OoOp::UpdateThisPropI8 { cache, delta } => {
                if cur_this_is_proto {
                    completed_exit = false;
                    break 'exec;
                }
                let cb = unsafe { &*cur_cb };
                let Some(slot) = lookup_prop_slot_ptr::<true>(
                    cb,
                    prop_caches_ptr,
                    cache,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(cur) = (unsafe { (*cur_this_storage.add(slot)).as_i32() }) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(next) = cur.checked_add(i32::from(delta)) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    std::ptr::write(cur_this_storage.add(slot), JsValue::new(next));
                }
                pc += 1;
            }
            OoOp::GetProp {
                dst,
                obj: obj_r,
                cache,
            } => {
                let ov = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(obj_r)),
                    )
                };
                let Some(obj_ref) = ov.as_object_borrowed() else {
                    completed_exit = false;
                    break 'exec;
                };
                let cb = unsafe { &*cur_cb };
                let obj = unsafe { obj_ref.as_ref_fast() };
                let Some(slot) = lookup_prop_slot_obj::<false>(
                    cb,
                    prop_caches_ptr,
                    cache,
                    &obj_ref,
                    obj.shape().to_addr_usize(),
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let bits = unsafe { obj.properties().storage.get_unchecked(slot).to_raw_bits() };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) = bits;
                }
                pc += 1;
            }
            OoOp::SetProp {
                obj: obj_r,
                src,
                cache,
            } => {
                let ov = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(obj_r)),
                    )
                };
                let Some(obj_ref) = ov.as_object_borrowed() else {
                    completed_exit = false;
                    break 'exec;
                };
                let (is_proto, sh) = {
                    let o = unsafe { obj_ref.as_ref_fast() };
                    (o.is_prototype(), o.shape().to_addr_usize())
                };
                if is_proto {
                    completed_exit = false;
                    break 'exec;
                }
                let cb = unsafe { &*cur_cb };
                let Some(slot) = lookup_prop_slot_obj::<true>(
                    cb,
                    prop_caches_ptr,
                    cache,
                    &obj_ref,
                    sh,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let obj = unsafe { obj_ref.as_mut_fast() };
                let val_bits = unsafe { *regs.get_unchecked(reg_base + usize::from(src)) };
                unsafe {
                    write_heap_slot(
                        obj.properties.storage.as_mut_ptr().add(slot),
                        val_bits,
                        &mut deferred_drops,
                    );
                }
                pc += 1;
            }
            OoOp::GetThisPropAt { dst, key, cache } => {
                let kv = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(key)),
                    )
                };
                let Some(idx_i32) = kv.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                if idx_i32 < 0 {
                    completed_exit = false;
                    break 'exec;
                }
                let idx = idx_i32 as usize;
                let cb = unsafe { &*cur_cb };
                let Some(slot) = lookup_prop_slot_ptr::<false>(
                    cb,
                    prop_caches_ptr,
                    cache,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(arr_ref) = (unsafe { (*cur_this_storage.add(slot)).as_object_borrowed() })
                else {
                    completed_exit = false;
                    break 'exec;
                };
                if !arr_ref.is_array() {
                    completed_exit = false;
                    break 'exec;
                }
                let arr_obj = unsafe { arr_ref.as_ref_fast() };
                let elem_bits = match &arr_obj.properties().indexed_properties {
                    IndexedProperties::DenseElement(v) => v.get(idx).map(JsValue::to_raw_bits),
                    IndexedProperties::DenseI32(v) => {
                        v.get(idx).copied().map(|x| JsValue::new(x).to_raw_bits())
                    }
                    IndexedProperties::DenseF64(v) => {
                        v.get(idx).copied().map(|x| JsValue::new(x).to_raw_bits())
                    }
                    IndexedProperties::HoleyDenseElement(h) => h
                        .elements
                        .get(idx)
                        .and_then(Option::as_ref)
                        .map(JsValue::to_raw_bits),
                    IndexedProperties::HoleyDenseI32(h) => h
                        .elements
                        .get(idx)
                        .copied()
                        .flatten()
                        .map(|x| JsValue::new(x).to_raw_bits()),
                    _ => None,
                };
                let Some(bits) = elem_bits.or_else(|| {
                    (array_proto_no_indices
                        && arr_obj.shape().to_addr_usize() == default_array_shape)
                        .then_some(undef_bits)
                }) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) = bits;
                }
                pc += 1;
            }
            OoOp::GetElem {
                dst,
                obj: obj_r,
                key,
            } => {
                let kv = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(key)),
                    )
                };
                let Some(idx_i32) = kv.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                if idx_i32 < 0 {
                    completed_exit = false;
                    break 'exec;
                }
                let idx = idx_i32 as usize;
                let ov = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(obj_r)),
                    )
                };
                let Some(arr_ref) = ov.as_object_borrowed() else {
                    completed_exit = false;
                    break 'exec;
                };
                if !arr_ref.is_array() {
                    completed_exit = false;
                    break 'exec;
                }
                let arr_obj = unsafe { arr_ref.as_ref_fast() };
                let elem_bits = match &arr_obj.properties().indexed_properties {
                    IndexedProperties::DenseI32(v) => {
                        v.get(idx).copied().map(|x| JsValue::new(x).to_raw_bits())
                    }
                    IndexedProperties::DenseElement(v) => v.get(idx).map(JsValue::to_raw_bits),
                    IndexedProperties::DenseF64(v) => {
                        v.get(idx).copied().map(|x| JsValue::new(x).to_raw_bits())
                    }
                    IndexedProperties::HoleyDenseI32(h) => h
                        .elements
                        .get(idx)
                        .copied()
                        .flatten()
                        .map(|x| JsValue::new(x).to_raw_bits()),
                    IndexedProperties::HoleyDenseElement(h) => h
                        .elements
                        .get(idx)
                        .and_then(Option::as_ref)
                        .map(JsValue::to_raw_bits),
                    _ => None,
                };
                let Some(bits) = elem_bits.or_else(|| {
                    (array_proto_no_indices
                        && arr_obj.shape().to_addr_usize() == default_array_shape)
                        .then_some(undef_bits)
                }) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) = bits;
                }
                pc += 1;
            }
            OoOp::SetElem {
                obj: obj_r,
                key,
                val,
            } => {
                let kv = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(key)),
                    )
                };
                let Some(idx_i32) = kv.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                if idx_i32 < 0 || !array_proto_no_indices {
                    completed_exit = false;
                    break 'exec;
                }
                let idx = idx_i32 as usize;
                let ov = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(obj_r)),
                    )
                };
                let Some(arr_ref) = ov.as_object_borrowed() else {
                    completed_exit = false;
                    break 'exec;
                };
                if !arr_ref.is_array() {
                    completed_exit = false;
                    break 'exec;
                }
                let arr_obj = unsafe { arr_ref.as_mut_fast() };
                if arr_obj.is_prototype() || arr_obj.shape().to_addr_usize() != default_array_shape
                {
                    completed_exit = false;
                    break 'exec;
                }
                let val_bits = unsafe { *regs.get_unchecked(reg_base + usize::from(val)) };
                let vv = unsafe { JsValue::from_raw_bits_borrowed(val_bits) };
                let ok = match &mut arr_obj.properties.indexed_properties {
                    IndexedProperties::DenseI32(v) => {
                        if let Some(iv) = vv.as_i32()
                            && idx < v.len()
                        {
                            v[idx] = iv;
                            true
                        } else {
                            false
                        }
                    }
                    IndexedProperties::HoleyDenseI32(h) => {
                        if let Some(iv) = vv.as_i32()
                            && idx < h.elements.len()
                        {
                            h.elements[idx] = Some(iv);
                            true
                        } else {
                            false
                        }
                    }
                    IndexedProperties::DenseElement(v) => {
                        if idx < v.len() {
                            unsafe {
                                write_heap_slot(
                                    v.as_mut_ptr().add(idx),
                                    val_bits,
                                    &mut deferred_drops,
                                );
                            }
                            true
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                if !ok {
                    completed_exit = false;
                    break 'exec;
                }
                pc += 1;
            }
            OoOp::GetGlobal { dst, g_idx } => {
                let cb = unsafe { &*cur_cb };
                let prog = unsafe { &*cur_prog };
                let Some(bits) = read_global_bits_fast(
                    cb,
                    prog,
                    g_idx,
                    &realm_clone,
                    global_shape,
                    global_storage_ptr,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) = bits;
                }
                pc += 1;
            }
            OoOp::Add { dst, lhs, rhs } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(lhs)),
                    )
                };
                let b = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(rhs)),
                    )
                };
                let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(res) = ai.checked_add(bi) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(res).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::Sub { dst, lhs, rhs } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(lhs)),
                    )
                };
                let b = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(rhs)),
                    )
                };
                let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(res) = ai.checked_sub(bi) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(res).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::AddImm { dst, src, imm } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(src)),
                    )
                };
                let Some(ai) = a.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(res) = ai.checked_add(imm) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(res).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::BitAnd { dst, lhs, rhs } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(lhs)),
                    )
                };
                let b = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(rhs)),
                    )
                };
                let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(ai & bi).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::BitOr { dst, lhs, rhs } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(lhs)),
                    )
                };
                let b = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(rhs)),
                    )
                };
                let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(ai | bi).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::BitXor { dst, lhs, rhs } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(lhs)),
                    )
                };
                let b = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(rhs)),
                    )
                };
                let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(ai ^ bi).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::BitAndImm { dst, src, imm } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(src)),
                    )
                };
                let Some(ai) = a.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(ai & imm).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::ShiftRight { dst, lhs, rhs } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(lhs)),
                    )
                };
                let b = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(rhs)),
                    )
                };
                let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(ai.wrapping_shr(bi as u32)).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::ShiftLeft { dst, lhs, rhs } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(lhs)),
                    )
                };
                let b = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(rhs)),
                    )
                };
                let (Some(ai), Some(bi)) = (a.as_i32(), b.as_i32()) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(ai.wrapping_shl(bi as u32)).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::ShiftRightImm { dst, src, imm } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(src)),
                    )
                };
                let Some(ai) = a.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(ai.wrapping_shr(u32::from(imm))).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::ShiftLeftImm { dst, src, imm } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(src)),
                    )
                };
                let Some(ai) = a.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(ai.wrapping_shl(u32::from(imm))).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::Inc { dst, src } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(src)),
                    )
                };
                let Some(ai) = a.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(res) = ai.checked_add(1) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(res).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::Dec { dst, src } => {
                let a = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(src)),
                    )
                };
                let Some(ai) = a.as_i32() else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(res) = ai.checked_sub(1) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        JsValue::new(res).to_raw_bits();
                }
                pc += 1;
            }
            OoOp::Cmp { dst, lhs, rhs, op } => {
                let a = unsafe { *regs.get_unchecked(reg_base + usize::from(lhs)) };
                let b = unsafe { *regs.get_unchecked(reg_base + usize::from(rhs)) };
                let Some(res) = eval_cmp_fast(a, b, op) else {
                    completed_exit = false;
                    break 'exec;
                };
                unsafe {
                    *regs.get_unchecked_mut(reg_base + usize::from(dst)) =
                        if res { true_bits } else { false_bits };
                }
                pc += 1;
            }
            OoOp::Jump { target } => {
                let t = usize::from(target);
                if t <= pc {
                    ran_backedges = ran_backedges.saturating_add(1);
                    backedge_ticks = backedge_ticks.wrapping_add(1);
                    if has_interrupt && (backedge_ticks & INTERRUPT_CHECK_MASK) == 0 {
                        if ctx.interrupt_hook.as_ref().is_some_and(|h| h()) {
                            completed_exit = false;
                            break 'exec;
                        }
                    }
                }
                pc = t;
            }
            OoOp::JumpIfBool {
                target,
                val,
                jump_on_true,
            } => {
                let v = unsafe { *regs.get_unchecked(reg_base + usize::from(val)) };
                let Some(b) = eval_to_bool_fast(v) else {
                    completed_exit = false;
                    break 'exec;
                };
                if b == jump_on_true {
                    let t = usize::from(target);
                    if t <= pc {
                        cur_loop_iter = cur_loop_iter.wrapping_add(1);
                        if cur_loop_iter > max_loop_iter {
                            cur_loop_iter -= 1;
                            completed_exit = false;
                            break 'exec;
                        }
                    }
                    pc = t;
                } else {
                    pc += 1;
                }
            }
            OoOp::JumpIfLooseNull {
                target,
                val,
                invert,
            } => {
                let v = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(val)),
                    )
                };
                let is_null = v.is_null_or_undefined();
                if is_null != invert {
                    let t = usize::from(target);
                    if t <= pc {
                        cur_loop_iter = cur_loop_iter.wrapping_add(1);
                        if cur_loop_iter > max_loop_iter {
                            cur_loop_iter -= 1;
                            completed_exit = false;
                            break 'exec;
                        }
                    }
                    pc = t;
                } else {
                    pc += 1;
                }
            }
            OoOp::JumpIfLooseEq {
                target,
                lhs,
                rhs,
                invert,
            } => {
                let a = unsafe { *regs.get_unchecked(reg_base + usize::from(lhs)) };
                let b = unsafe { *regs.get_unchecked(reg_base + usize::from(rhs)) };
                let Some(eq) = eval_loose_eq_no_dda(a, b) else {
                    completed_exit = false;
                    break 'exec;
                };
                if eq != invert {
                    let t = usize::from(target);
                    if t <= pc {
                        cur_loop_iter = cur_loop_iter.wrapping_add(1);
                        if cur_loop_iter > max_loop_iter {
                            cur_loop_iter -= 1;
                            completed_exit = false;
                            break 'exec;
                        }
                    }
                    pc = t;
                } else {
                    pc += 1;
                }
            }
            OoOp::JumpIfThisPropLooseNull {
                target,
                cache,
                invert,
            } => {
                let cb = unsafe { &*cur_cb };
                let Some(slot) = lookup_prop_slot_ptr::<false>(
                    cb,
                    prop_caches_ptr,
                    cache,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let is_null = unsafe { (*cur_this_storage.add(slot)).is_null_or_undefined() };
                if is_null != invert {
                    let t = usize::from(target);
                    if t <= pc {
                        cur_loop_iter = cur_loop_iter.wrapping_add(1);
                        if cur_loop_iter > max_loop_iter {
                            cur_loop_iter -= 1;
                            completed_exit = false;
                            break 'exec;
                        }
                    }
                    pc = t;
                } else {
                    pc += 1;
                }
            }
            OoOp::JumpIfThisPropNotLooseEqGlobal {
                target,
                cache,
                g_idx,
            } => {
                let cb = unsafe { &*cur_cb };
                let prog = unsafe { &*cur_prog };
                let Some(slot) = lookup_prop_slot_ptr::<false>(
                    cb,
                    prop_caches_ptr,
                    cache,
                    cur_this,
                    cur_this_shape,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(g_bits) = read_global_bits_fast(
                    cb,
                    prog,
                    g_idx,
                    &realm_clone,
                    global_shape,
                    global_storage_ptr,
                    ic_epoch,
                ) else {
                    completed_exit = false;
                    break 'exec;
                };
                let p_bits = unsafe { (*cur_this_storage.add(slot)).to_raw_bits() };
                let Some(eq) = eval_loose_eq_no_dda(p_bits, g_bits) else {
                    completed_exit = false;
                    break 'exec;
                };
                if !eq {
                    let t = usize::from(target);
                    if t <= pc {
                        cur_loop_iter = cur_loop_iter.wrapping_add(1);
                        if cur_loop_iter > max_loop_iter {
                            cur_loop_iter -= 1;
                            completed_exit = false;
                            break 'exec;
                        }
                    }
                    pc = t;
                } else {
                    pc += 1;
                }
            }
            OoOp::JumpIfNotCmp {
                target,
                lhs,
                rhs,
                op,
            } => {
                let a = unsafe { *regs.get_unchecked(reg_base + usize::from(lhs)) };
                let b = unsafe { *regs.get_unchecked(reg_base + usize::from(rhs)) };
                let Some(res) = eval_cmp_fast(a, b, op) else {
                    completed_exit = false;
                    break 'exec;
                };
                if !res {
                    let t = usize::from(target);
                    if t <= pc {
                        cur_loop_iter = cur_loop_iter.wrapping_add(1);
                        if cur_loop_iter > max_loop_iter {
                            cur_loop_iter -= 1;
                            completed_exit = false;
                            break 'exec;
                        }
                    }
                    pc = t;
                } else {
                    pc += 1;
                }
            }
            OoOp::LoopIncJumpIf {
                target,
                counter,
                limit,
                le,
            } => {
                let c_val = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(counter)),
                    )
                };
                let l_val = unsafe {
                    JsValue::from_raw_bits_borrowed(
                        *regs.get_unchecked(reg_base + usize::from(limit)),
                    )
                };
                let (Some(ci), Some(li)) = (c_val.as_i32(), l_val.as_i32()) else {
                    completed_exit = false;
                    break 'exec;
                };
                let Some(next) = ci.checked_add(1) else {
                    completed_exit = false;
                    break 'exec;
                };
                let cont = if le { next <= li } else { next < li };
                if cont {
                    cur_loop_iter = cur_loop_iter.wrapping_add(1);
                    if cur_loop_iter > max_loop_iter {
                        cur_loop_iter -= 1;
                        completed_exit = false;
                        break 'exec;
                    }
                    unsafe {
                        *regs.get_unchecked_mut(reg_base + usize::from(counter)) =
                            JsValue::new(next).to_raw_bits();
                    }
                    pc = usize::from(target);
                } else {
                    unsafe {
                        *regs.get_unchecked_mut(reg_base + usize::from(counter)) =
                            JsValue::new(next).to_raw_bits();
                    }
                    pc += 1;
                }
            }
            OoOp::CallMethod { site_idx } => {
                let prog = unsafe { &*cur_prog };
                let cb = unsafe { &*cur_cb };
                let site = unsafe { prog.call_sites.get_unchecked(usize::from(site_idx)) };
                // 1. Resolve receiver bits + shape/storage and lookup callee.
                let (
                    recv_bits,
                    recv_shape,
                    recv_storage,
                    recv_is_proto,
                    callee_cb_ptr,
                    callee_prog_ptr,
                    callee_func_bits,
                ) = match site.recv {
                    CallRecv::This => {
                        let Some((cb_p, pr_p, fb)) = lookup_call_target_by_idx(
                            cb,
                            prog,
                            site.call_cache,
                            site.method_ic,
                            cur_this,
                            cur_this_shape,
                            caller_realm_addr,
                            ic_epoch,
                        ) else {
                            completed_exit = false;
                            break 'exec;
                        };
                        (
                            cur_this,
                            cur_this_shape,
                            cur_this_storage,
                            cur_this_is_proto,
                            cb_p,
                            pr_p,
                            fb,
                        )
                    }
                    CallRecv::Reg(r) => {
                        let rb = unsafe { *regs.get_unchecked(reg_base + usize::from(r)) };
                        let rv = unsafe { JsValue::from_raw_bits_borrowed(rb) };
                        let Some(recv_obj) = rv.as_object_borrowed() else {
                            completed_exit = false;
                            break 'exec;
                        };
                        let (rsh, rst, rpr) = {
                            let ro = unsafe { recv_obj.as_mut_fast() };
                            (
                                ro.shape().to_addr_usize(),
                                ro.properties.storage.as_mut_ptr(),
                                ro.is_prototype(),
                            )
                        };
                        let Some((cb_p, pr_p, fb)) = lookup_call_target_by_idx(
                            cb,
                            prog,
                            site.call_cache,
                            site.method_ic,
                            rb,
                            rsh,
                            caller_realm_addr,
                            ic_epoch,
                        ) else {
                            completed_exit = false;
                            break 'exec;
                        };
                        (rb, rsh, rst, rpr, cb_p, pr_p, fb)
                    }
                    CallRecv::ThisProp { prop_cache } => {
                        let Some(slot) = lookup_prop_slot_ptr::<false>(
                            cb,
                            prop_caches_ptr,
                            prop_cache,
                            cur_this,
                            cur_this_shape,
                            ic_epoch,
                        ) else {
                            completed_exit = false;
                            break 'exec;
                        };
                        let rb = unsafe { (*cur_this_storage.add(slot)).to_raw_bits() };
                        let rv = unsafe { JsValue::from_raw_bits_borrowed(rb) };
                        let Some(recv_obj) = rv.as_object_borrowed() else {
                            completed_exit = false;
                            break 'exec;
                        };
                        let (rsh, rst, rpr) = {
                            let ro = unsafe { recv_obj.as_mut_fast() };
                            (
                                ro.shape().to_addr_usize(),
                                ro.properties.storage.as_mut_ptr(),
                                ro.is_prototype(),
                            )
                        };
                        let Some((cb_p, pr_p, fb)) = lookup_call_target_by_idx(
                            cb,
                            prog,
                            site.call_cache,
                            site.method_ic,
                            rb,
                            rsh,
                            caller_realm_addr,
                            ic_epoch,
                        ) else {
                            completed_exit = false;
                            break 'exec;
                        };
                        (rb, rsh, rst, rpr, cb_p, pr_p, fb)
                    }
                };
                // 2. Resolve arguments (strictly after method lookup, preserving JS eval order).
                let mut a0_bits = undef_bits;
                let mut a1_bits = undef_bits;
                if site.argc >= 1 {
                    let Some(bits) = resolve_call_arg(
                        site.arg0,
                        &regs,
                        reg_base,
                        cur_this,
                        cur_this_shape,
                        cur_this_storage,
                        cb,
                        prog,
                        prop_caches_ptr,
                        &realm_clone,
                        global_shape,
                        global_storage_ptr,
                        ic_epoch,
                    ) else {
                        completed_exit = false;
                        break 'exec;
                    };
                    a0_bits = bits;
                    if site.argc >= 2 {
                        let Some(bits1) = resolve_call_arg(
                            site.arg1,
                            &regs,
                            reg_base,
                            cur_this,
                            cur_this_shape,
                            cur_this_storage,
                            cb,
                            prog,
                            prop_caches_ptr,
                            &realm_clone,
                            global_shape,
                            global_storage_ptr,
                            ic_epoch,
                        ) else {
                            completed_exit = false;
                            break 'exec;
                        };
                        a1_bits = bits1;
                    }
                }
                // 3. Validate callee's program-level caches once on entry.
                let callee_prog = unsafe { &*callee_prog_ptr };
                ensure_prog_valid(
                    callee_prog,
                    ic_epoch,
                    caller_realm_addr,
                    global_shape,
                    global_lex_slots,
                );
                // 4. Zero-frame generic leaf execution when applicable.
                if !matches!(callee_prog.leaf, OoLeaf::None)
                    && current_depth + sp + 2 < recursion_limit
                    && let Some(ret_bits) = try_exec_oo_leaf(
                        unsafe { &*callee_cb_ptr },
                        callee_prog,
                        recv_bits,
                        recv_shape,
                        recv_storage,
                        recv_is_proto,
                        a0_bits,
                        &realm_clone,
                        caller_realm_addr,
                        global_shape,
                        global_lex_slots,
                        global_storage_ptr,
                        ic_epoch,
                        undef_bits,
                        true_bits,
                        false_bits,
                        &mut deferred_drops,
                    )
                {
                    if site.dst != u8::MAX {
                        unsafe {
                            *regs.get_unchecked_mut(reg_base + usize::from(site.dst)) = ret_bits;
                        }
                    }
                    if site.branch_after != 0
                        && let Some(b) = eval_to_bool_fast(ret_bits)
                    {
                        if b == (site.branch_after == 1) {
                            pc = usize::from(site.branch_target);
                        } else {
                            pc += 2;
                        }
                        continue;
                    }
                    pc += 1;
                    continue;
                }
                // 5. Push OoFrame and enter callee.
                let new_base = reg_base + usize::from(prog.reg_count);
                let callee_regs = usize::from(callee_prog.reg_count);
                if sp + 1 >= MAX_OO_FRAMES
                    || current_depth + sp + 1 >= recursion_limit
                    || new_base + callee_regs > MAX_OO_REGS
                {
                    completed_exit = false;
                    break 'exec;
                }
                frames[sp] = OoFrame {
                    cb: cur_cb,
                    prog: cur_prog,
                    this_bits: cur_this,
                    this_shape: cur_this_shape,
                    this_storage: cur_this_storage,
                    this_is_proto: cur_this_is_proto,
                    func_bits: cur_func,
                    reg_base: reg_base as u16,
                    pc: (pc + 1) as u8,
                    ret_dst: site.dst,
                    ret_on_stack: site.ret_on_stack,
                    is_tail: site.is_tail && sp > 0,
                    caller_next_orig_pc: site.caller_next_orig_pc,
                    loop_iter: cur_loop_iter,
                };
                sp += 1;
                // Initialize callee registers to `undefined` and place simple params.
                unsafe {
                    std::slice::from_raw_parts_mut(regs.as_mut_ptr().add(new_base), callee_regs)
                        .fill(undef_bits);
                }
                if callee_prog.param_count >= 1 && site.argc >= 1 {
                    unsafe {
                        *regs
                            .get_unchecked_mut(new_base + usize::from(callee_prog.param_regs[0])) =
                            a0_bits;
                    }
                    if callee_prog.param_count >= 2 && site.argc >= 2 {
                        unsafe {
                            *regs.get_unchecked_mut(
                                new_base + usize::from(callee_prog.param_regs[1]),
                            ) = a1_bits;
                        }
                    }
                }
                cur_cb = callee_cb_ptr;
                cur_prog = callee_prog_ptr;
                ops_ptr = callee_prog.ops.as_ptr();
                prop_caches_ptr = callee_prog.prop_caches.as_ptr();
                cur_this = recv_bits;
                cur_this_shape = recv_shape;
                cur_this_storage = recv_storage;
                cur_this_is_proto = recv_is_proto;
                cur_func = callee_func_bits;
                reg_base = new_base;
                pc = 0;
                cur_loop_iter = 0;
            }
            OoOp::ReturnValue { src } => {
                if sp == 0 {
                    completed_exit = true;
                    break 'exec;
                }
                let ret_bits = unsafe { *regs.get_unchecked(reg_base + usize::from(src)) };
                sp -= 1;
                let mut caller = unsafe { *frames.get_unchecked(sp) };
                while caller.is_tail && sp > 0 {
                    sp -= 1;
                    caller = unsafe { *frames.get_unchecked(sp) };
                }
                cur_cb = caller.cb;
                cur_prog = caller.prog;
                let caller_prog = unsafe { &*cur_prog };
                ops_ptr = caller_prog.ops.as_ptr();
                prop_caches_ptr = caller_prog.prop_caches.as_ptr();
                cur_this = caller.this_bits;
                cur_this_shape = caller.this_shape;
                cur_this_storage = caller.this_storage;
                cur_this_is_proto = caller.this_is_proto;
                cur_func = caller.func_bits;
                reg_base = usize::from(caller.reg_base);
                pc = usize::from(caller.pc);
                cur_loop_iter = caller.loop_iter;
                if caller.ret_dst != u8::MAX {
                    unsafe {
                        *regs.get_unchecked_mut(reg_base + usize::from(caller.ret_dst)) = ret_bits;
                    }
                }
            }
            OoOp::ReturnUndefined => {
                if sp == 0 {
                    completed_exit = true;
                    break 'exec;
                }
                sp -= 1;
                let mut caller = unsafe { *frames.get_unchecked(sp) };
                while caller.is_tail && sp > 0 {
                    sp -= 1;
                    caller = unsafe { *frames.get_unchecked(sp) };
                }
                cur_cb = caller.cb;
                cur_prog = caller.prog;
                let caller_prog = unsafe { &*cur_prog };
                ops_ptr = caller_prog.ops.as_ptr();
                prop_caches_ptr = caller_prog.prop_caches.as_ptr();
                cur_this = caller.this_bits;
                cur_this_shape = caller.this_shape;
                cur_this_storage = caller.this_storage;
                cur_this_is_proto = caller.this_is_proto;
                cur_func = caller.func_bits;
                reg_base = usize::from(caller.reg_base);
                pc = usize::from(caller.pc);
                cur_loop_iter = caller.loop_iter;
                if caller.ret_dst != u8::MAX {
                    unsafe {
                        *regs.get_unchecked_mut(reg_base + usize::from(caller.ret_dst)) =
                            undef_bits;
                    }
                }
            }
        }
    }

    let bail_orig_pc = unsafe { *(&*cur_prog).orig_pcs.get_unchecked(pc) };

    if completed_exit || ran_backedges >= 4 {
        prog0.bailout_strikes.set(0);
    } else {
        prog0
            .bailout_strikes
            .set(prog0.bailout_strikes.get().saturating_add(1));
    }

    // Flush frame 0 registers back to `ctx.vm.stack.stack` BEFORE dropping `deferred_drops`.
    let stack_ptr = ctx.vm.stack.stack.as_mut_ptr();
    for (r, &bits) in regs.iter().take(f0_regs).enumerate() {
        let new_val = unsafe { clone_from_bits(bits) };
        let old = unsafe { std::ptr::replace(stack_ptr.add(rp + r), new_val) };
        if old.is_pointer() {
            if boa_gc::finalizer_safe() {
                unsafe { old.drop_pointer_when_finalizer_safe() };
            } else {
                drop_js_value_cold(old);
            }
        } else {
            std::mem::forget(old);
        }
    }

    if completed_exit || sp == 0 {
        *loop_iter = cur_loop_iter;
        drop(deferred_drops);
        return OoOutcome::Completed(bail_orig_pc as usize);
    }

    // Cold path: capture nested frames `1..=sp` for exact materialization in `Context::run`.
    *loop_iter = frames[0].loop_iter;
    let base_pc = frames[0].caller_next_orig_pc;
    let mut nested_frames = Vec::with_capacity(sp);

    for depth in 1..=sp {
        let caller_of_this = frames[depth - 1];
        let (f_cb, f_prog, f_this, f_func, f_base, f_pc, f_loop_iter) = if depth < sp {
            let f = frames[depth];
            (
                f.cb,
                f.prog,
                f.this_bits,
                f.func_bits,
                usize::from(f.reg_base),
                f.caller_next_orig_pc,
                f.loop_iter,
            )
        } else {
            (
                cur_cb,
                cur_prog,
                cur_this,
                cur_func,
                reg_base,
                bail_orig_pc,
                cur_loop_iter,
            )
        };
        let n_regs = usize::from(unsafe { (*f_prog).reg_count });
        let mut owned_regs = Vec::with_capacity(n_regs);
        for r in 0..n_regs {
            owned_regs.push(unsafe { clone_from_bits(regs[f_base + r]) });
        }
        let direct_ret_dst = if caller_of_this.ret_on_stack {
            CallFrame::DIRECT_RET_STACK
        } else if caller_of_this.ret_dst == u8::MAX {
            CallFrame::DIRECT_RET_DISCARD
        } else {
            u32::from(caller_of_this.ret_dst)
        };
        nested_frames.push(MaterializedOoFrame {
            this_val: unsafe { clone_from_bits(f_this) },
            func_val: unsafe { clone_from_bits(f_func) },
            regs: owned_regs,
            pc: f_pc,
            direct_ret_dst,
            loop_iter: f_loop_iter,
            is_strict: unsafe { (*f_cb).strict() },
        });
    }

    OoOutcome::Bailout(OoBailout {
        base_pc,
        nested_frames,
        deferred_drops,
    })
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn resolve_call_arg(
    arg: CallArg,
    regs: &[RawJsValueBits; MAX_OO_REGS],
    reg_base: usize,
    cur_this: RawJsValueBits,
    cur_this_shape: usize,
    cur_this_storage: *mut JsValue,
    cb: &CodeBlock,
    prog: &OoProgram,
    prop_caches_ptr: *const PropQuickCache,
    realm: &crate::realm::Realm,
    global_shape: usize,
    global_storage_ptr: *const JsValue,
    ic_epoch: u64,
) -> Option<RawJsValueBits> {
    match arg {
        CallArg::None => Some(JsValue::undefined().to_raw_bits()),
        CallArg::Reg(r) => Some(unsafe { *regs.get_unchecked(reg_base + usize::from(r)) }),
        CallArg::ThisProp { prop_cache } => {
            let slot = lookup_prop_slot_ptr::<false>(
                cb,
                prop_caches_ptr,
                prop_cache,
                cur_this,
                cur_this_shape,
                ic_epoch,
            )?;
            Some(unsafe { (*cur_this_storage.add(slot)).to_raw_bits() })
        }
        CallArg::Global(g_idx) => read_global_bits_fast(
            cb,
            prog,
            g_idx,
            realm,
            global_shape,
            global_storage_ptr,
            ic_epoch,
        ),
    }
}

/// Pushes materialized nested [`OoFrame`]s onto `ctx.vm.frames` and `ctx.vm.stack`
/// after frame 0 has been materialized.
#[cfg(not(feature = "jsvalue-enum"))]
#[cold]
#[inline(never)]
pub(crate) fn materialize_nested_frames(ctx: &mut Context, bail: OoBailout) {
    let base_realm = ctx.vm.frame().realm.clone();
    let mut active_runnable = ctx.vm.frame().active_runnable.clone();
    for mf in bail.nested_frames {
        let fp = ctx.vm.stack.stack.len() as u32;
        let (code, environments, script_or_module) = {
            let func_obj = mf
                .func_val
                .as_object_borrowed()
                .expect("oo_ir nested frame function must be an object");
            let func = func_obj
                .downcast_ref::<OrdinaryFunction>()
                .expect("oo_ir nested frame function must be OrdinaryFunction");
            (
                func.code.clone(),
                func.environments.clone(),
                func.script_or_module.clone(),
            )
        };
        let runnable = if script_or_module.is_some() {
            active_runnable.clone_from(&script_or_module);
            script_or_module
        } else {
            active_runnable.clone()
        };
        let env_fp = environments.len() as u32;
        ctx.vm.stack.stack.push(mf.this_val);
        ctx.vm.stack.stack.push(mf.func_val);
        let rp = ctx.vm.stack.stack.len() as u32;
        ctx.vm.stack.stack.extend(mf.regs);

        let mut flags =
            CallFrameFlags::REGISTERS_ALREADY_PUSHED | CallFrameFlags::THIS_VALUE_CACHED;
        let _ = mf.is_strict;
        if code.this_mode == ThisMode::Lexical {
            flags.remove(CallFrameFlags::THIS_VALUE_CACHED);
        }
        let mut frame = CallFrame::new(code, runnable, environments, base_realm.clone())
            .with_argument_count(0)
            .with_env_fp(env_fp)
            .with_flags(flags);
        frame.fp = fp;
        frame.rp = rp;
        frame.pc = mf.pc;
        frame.loop_iteration_count = mf.loop_iter;
        frame.direct_ret_dst = mf.direct_ret_dst;
        ctx.vm.frames.push(frame);
    }
    drop(bail.deferred_drops);
}
