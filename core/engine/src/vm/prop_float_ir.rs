//! Compile-time unboxed floating-point object-array method accelerator (`PropFloatProgram`).
//!
//! Recognizes ordinary JS methods (no closure scope, no `with`/direct `eval`, no
//! exception handlers, no lexical `this`, no generators/async) that iterate over a
//! dense `this.<arr>` array of uniform-shape ordinary objects performing numeric
//! property reads/writes, floating-point arithmetic, and unary `Math.*` calls.
//!
//! Execution validates `this`, `this.<arr>`, all element objects' shared shapes,
//! own writable data slots, and numeric slot values **once** on entry, copies the
//! accessed object fields into a stack-resident unboxed `f64` buffer (deduplicating
//! aliased element references), executes the compact 8-byte register IR with zero
//! NaN-boxing / IC / `Shape` / `GcRefCell` traffic, and copies modified fields back
//! only on normal completion. Any guard miss, non-numeric value, getter/setter,
//! non-writable slot, prototype object, OOB index, loop-iteration limit, or
//! interrupt hook bails out before mutating any heap object, falling back to
//! `Context::run` with exact ECMAScript semantics.

#![allow(clippy::similar_names, clippy::many_single_char_names)]

use std::cell::Cell;

use boa_ast::scope::BindingLocator;
use boa_string::StaticJsStrings;

use crate::{
    Context, JsObject, JsValue,
    builtins::function::ThisMode,
    native_function::{FastNativeDispatch, NativeFunctionObject, native_function_call},
    object::{
        IndexedProperties, internal_methods::ORDINARY_INTERNAL_METHODS, shape::slot::SlotAttributes,
    },
    property::PropertyKey,
    vm::{
        CodeBlock, CodeBlockFlags, Handler, InlineCache,
        inline_cache::{has_ordinary_proto_lookup, has_ordinary_set},
        opcode::{Bytecode, Instruction, InstructionIterator, PropArith},
    },
};

/// Maximum VM register count supported by a [`PropFloatProgram`].
const MAX_REGS: usize = 32;

/// Maximum distinct accessed element property names per [`PropFloatProgram`].
const MAX_PROPS: usize = 16;

/// Maximum distinct global unary `Math.*` sites per [`PropFloatProgram`].
const MAX_MATH_SITES: usize = 8;

/// Maximum lowered IR instructions per [`PropFloatProgram`].
const MAX_OPS: usize = 256;

/// Maximum array length handled on the stack without heap allocation.
const MAX_ELEMS: usize = 64;

/// Maximum total staged `f64` fields (`unique_objs * num_props`) on the stack.
const MAX_FIELDS: usize = 512;

/// Interrupt-hook check cadence on backward loop edges.
const INTERRUPT_CHECK_MASK: u64 = 0xFF;

/// Compact 8-byte unboxed floating-point + object-property IR instruction.
#[derive(Clone, Copy, Debug)]
#[repr(u8)]
enum PropFloatOp {
    /// No-op (used for erased array-alias register moves).
    Nop,
    /// `fregs[dst] = consts[idx]`
    Const { dst: u8, idx: u16 },
    /// `fregs[dst] = fregs[src]`
    MoveNum { dst: u8, src: u8 },
    /// `obj_bases[dst] = obj_bases[src]`
    MoveObj { dst: u8, src: u8 },
    /// `fregs[dst] = arr_len as f64`
    LoadArrLen { dst: u8 },
    /// `obj_bases[dst] = elem_to_base[fregs[key]]`
    LoadArrElem { dst: u8, key: u8 },
    /// `fregs[dst] = fields[obj_bases[obj] + prop]`
    GetProp { dst: u8, obj: u8, prop: u8 },
    /// `fields[obj_bases[obj] + prop] = fregs[src]`
    SetProp { obj: u8, src: u8, prop: u8 },
    /// `fregs[dst] = fields[o1 + p1] - fields[o2 + p2]`
    SubProps {
        dst: u8,
        o1: u8,
        p1: u8,
        o2: u8,
        p2: u8,
    },
    /// Fused 3x `SubProps` sharing `(o1, o2)` with `[d0, p1_0, p2_0, d1, p1_1, p2_1, d2, p1_2, p2_2]` in `triples9[idx]`.
    SubProps3 { o1: u8, o2: u8, idx: u16 },
    /// `fregs[dst] = fields[o1 + p1] + fields[o2 + p2]`
    AddProps {
        dst: u8,
        o1: u8,
        p1: u8,
        o2: u8,
        p2: u8,
    },
    /// `fregs[dst] = fields[o1 + p1] * fields[o2 + p2]`
    MulProps {
        dst: u8,
        o1: u8,
        p1: u8,
        o2: u8,
        p2: u8,
    },
    /// `fields[o1 + p1] +=/-= fregs[a]`
    CompoundProp { o1: u8, p1: u8, a: u8, is_add: bool },
    /// `fields[o1 + p1] +=/-= fregs[a] * fields[o2 + p2]`
    CompoundMul1Prop {
        o1: u8,
        p1: u8,
        o2: u8,
        p2: u8,
        a: u8,
        is_add: bool,
    },
    /// Fused 3x `CompoundMul1Prop` sharing `(o1, o2, a, is_add)` with `[p1_0, p2_0, p1_1, p2_1, p1_2, p2_2]` in `triples6[idx]`.
    CompoundMul1Prop3 {
        o1: u8,
        o2: u8,
        a: u8,
        is_add: bool,
        idx: u16,
    },
    /// `fields[o1 + p1] +=/-= (fregs[a] * fields[o2 + p2]) * fregs[b]`
    CompoundMul2Prop {
        o1: u8,
        p1: u8,
        o2: u8,
        p2: u8,
        a: u8,
        b: u8,
        is_add: bool,
    },
    /// Fused 3x `CompoundMul2Prop` sharing `(o1, o2, b, is_add)` with `[p1_0, p2_0, a0, p1_1, p2_1, a1, p1_2, p2_2, a2]` in `triples9[idx]`.
    CompoundMul2Prop3 {
        o1: u8,
        o2: u8,
        b: u8,
        is_add: bool,
        idx: u16,
    },
    /// `fregs[dst] = fregs[num] / ((fregs[x] * fregs[x]) * fregs[x])`
    DivCube { dst: u8, num: u8, x: u8 },
    /// `fregs[dst] = math_fn[m_idx]((x*x + y*y) + z*z)`
    MathSumSq3 {
        dst: u8,
        m_idx: u8,
        x: u8,
        y: u8,
        z: u8,
    },
    /// `fregs[dst] = math_fn[m_idx](fregs[a])`
    MathUnary { dst: u8, m_idx: u8, a: u8 },
    /// `fregs[dst] = fregs[a] + fregs[b]`
    Add { dst: u8, a: u8, b: u8 },
    /// `fregs[dst] = fregs[a] - fregs[b]`
    Sub { dst: u8, a: u8, b: u8 },
    /// `fregs[dst] = fregs[a] * fregs[b]`
    Mul { dst: u8, a: u8, b: u8 },
    /// `fregs[dst] = fregs[a] / fregs[b]`
    Div { dst: u8, a: u8, b: u8 },
    /// `fregs[dst] = fregs[a] + consts[idx]`
    AddConst { dst: u8, a: u8, idx: u16 },
    /// `fregs[dst] = fregs[acc] + (fregs[a] * fregs[b])` (non-FMA)
    AddMul { dst: u8, acc: u8, a: u8, b: u8 },
    /// `fregs[dst] = (fregs[a] * fregs[b]) + fregs[c]` (non-FMA)
    MulAdd { dst: u8, a: u8, b: u8, c: u8 },
    /// `fregs[dst] = fregs[acc] - (fregs[a] * fregs[b])` (non-FMA)
    SubMul { dst: u8, acc: u8, a: u8, b: u8 },
    /// `fregs[reg] = -fregs[reg]`
    Neg { reg: u8 },
    /// `fregs[dst] = fregs[src] + 1.0`
    Inc { dst: u8, src: u8 },
    /// `fregs[dst] = fregs[src] - 1.0`
    Dec { dst: u8, src: u8 },
    /// Unconditional branch to `target`.
    Jump { target: u16 },
    /// Branch to `target` if `!(fregs[a] < fregs[b])`.
    JumpIfNotLt { target: u16, a: u8, b: u8 },
    /// Branch to `target` if `!(fregs[a] <= fregs[b])`.
    JumpIfNotLe { target: u16, a: u8, b: u8 },
    /// Branch to `target` if `!(fregs[a] > fregs[b])`.
    JumpIfNotGt { target: u16, a: u8, b: u8 },
    /// Branch to `target` if `!(fregs[a] >= fregs[b])`.
    JumpIfNotGe { target: u16, a: u8, b: u8 },
    /// `++loop_iter; fregs[counter] += 1.0; if fregs[counter] < fregs[limit] { goto target }`
    LoopIncJumpIfLt { target: u16, counter: u8, limit: u8 },
    /// `++loop_iter; fregs[counter] += 1.0; if fregs[counter] <= fregs[limit] { goto target }`
    LoopIncJumpIfLe { target: u16, counter: u8, limit: u8 },
    /// `++loop_iter; fregs[counter] -= 1.0; if fregs[counter] > fregs[limit] { goto target }`
    LoopDecJumpIfGt { target: u16, counter: u8, limit: u8 },
    /// `++loop_iter; fregs[counter] -= 1.0; if fregs[counter] >= fregs[limit] { goto target }`
    LoopDecJumpIfGe { target: u16, counter: u8, limit: u8 },
    /// `++loop_iter`
    IncLoopIter,
    /// Return numeric register `src`.
    ReturnNum { src: u8 },
    /// Return `undefined`.
    ReturnUndefined,
}

const _: () = assert!(size_of::<PropFloatOp>() == 8);

/// Metadata for a global unary `Math.<fn>` site (`KIND_CALL_GLOBAL_SUMSQ3` / `KIND_CALL_GLOBAL_1`).
#[derive(Clone, Copy, Debug)]
struct MathSiteMeta {
    global_ic: u16,
    prop_ic: u16,
}

/// Resolved unary Math function pointer plus a flag for hardware `f64::sqrt`.
type MathFnEntry = (fn(f64) -> f64, bool);

/// Cached resolved `FastNativeDispatch::F64_1` entry with live identity guards so
/// reassigning `globalThis.Math = ...` or `Math.sqrt = ...` invalidates immediately.
#[derive(Clone, Copy, Debug)]
struct ResolvedMathFn {
    global_slot: u32,
    math_bits: crate::value::RawJsValueBits,
    math_shape: usize,
    prop_slot: u32,
    fn_bits: crate::value::RawJsValueBits,
    func: fn(f64) -> f64,
    is_sqrt: bool,
}

/// Per-op register type requirements and definitions for forward dataflow verification.
#[derive(Clone, Copy, Default)]
struct OpTypeInfo {
    req_num: u32,
    req_obj: u32,
    req_arr: u32,
    def_num: u32,
    def_obj: u32,
    def_arr: u32,
    kill: u32,
    move_info: Option<(u8, u8, bool)>,
}

/// Precompiled unboxed float + object-array program attached to a [`CodeBlock`].
#[derive(Clone, Debug)]
pub(crate) struct PropFloatProgram {
    // Program-level cache invalidation header.
    cached_epoch: Cell<u64>,
    cached_realm: Cell<usize>,
    cached_global_shape: Cell<usize>,
    cached_global_lex_slots: Cell<usize>,

    // Cached `this.<arr>` own data slot keyed by `this` shared shape address.
    cached_this_shape: Cell<usize>,
    cached_arr_slot: Cell<u32>,

    // Cached element property slots keyed by uniform element shared shape address.
    cached_elem_shape: Cell<usize>,
    cached_elem_slots: [Cell<u32>; MAX_PROPS],

    // Cached resolved unary Math functions (valid when program header matches).
    cached_math_valid: Cell<bool>,
    cached_math_fns: [Cell<Option<ResolvedMathFn>>; MAX_MATH_SITES],

    // Static program metadata.
    ops: Box<[PropFloatOp]>,
    consts: Box<[f64]>,
    triples6: Box<[[u8; 6]]>,
    triples9: Box<[[u8; 9]]>,
    arr_ic: u16,
    elem_prop_ics: Box<[u16]>,
    written_prop_mask: u16,
    math_sites: Box<[MathSiteMeta]>,
    param_count: u8,
    param_regs: [u8; 2],
}

#[inline]
fn instr_jump_target(instr: &Instruction) -> Option<usize> {
    match *instr {
        Instruction::Jump { address }
        | Instruction::JumpIfNotLessThan { address, .. }
        | Instruction::JumpIfNotLessThanOrEqual { address, .. }
        | Instruction::JumpIfNotGreaterThan { address, .. }
        | Instruction::JumpIfNotGreaterThanOrEqual { address, .. }
        | Instruction::LoopIncJumpIfLessThan { address, .. }
        | Instruction::LoopIncJumpIfLessThanOrEqual { address, .. }
        | Instruction::LoopDecJumpIfGreaterThan { address, .. }
        | Instruction::LoopDecJumpIfGreaterThanOrEqual { address, .. } => {
            Some(address.as_u32() as usize)
        }
        _ => None,
    }
}

/// Attempts to compile a qualifying pure-numeric object-array method into a [`PropFloatProgram`].
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub(crate) fn try_compile_prop_float_program(
    bytecode: &Bytecode,
    register_count: u32,
    simple_param_count: u8,
    simple_param_regs: [u8; 8],
    bindings: &[BindingLocator],
    ic: &[InlineCache],
    handlers: &[Handler],
    flags: CodeBlockFlags,
    this_mode: &ThisMode,
) -> Option<PropFloatProgram> {
    if flags.intersects(CodeBlockFlags::SLOW_CALL_MASK)
        || *this_mode == ThisMode::Lexical
        || !handlers.is_empty()
        || register_count as usize > MAX_REGS
        || simple_param_count > 2
    {
        return None;
    }

    let bytes = &bytecode.bytes;
    let entry_pc = usize::from(simple_param_count) * 9;
    if bytes.is_empty() || entry_pc >= bytes.len() {
        return None;
    }

    // Pass 1: decode instructions from `entry_pc` onwards and collect jump targets.
    let mut decoded: Vec<(usize, Instruction)> = Vec::with_capacity(64);
    let mut jump_targets: Vec<usize> = Vec::new();
    let mut has_backedge = false;
    let iter = InstructionIterator::new(bytecode);
    for (pc, _opcode, instr) in iter {
        if pc < entry_pc {
            continue;
        }
        if let Some(addr) = instr_jump_target(&instr) {
            jump_targets.push(addr);
            if addr <= pc {
                has_backedge = true;
            }
        }
        decoded.push((pc, instr));
        if decoded.len() > MAX_OPS * 2 {
            return None;
        }
    }
    if decoded.is_empty() || !has_backedge {
        return None;
    }
    jump_targets.sort_unstable();
    jump_targets.dedup();
    let is_jump_target = |pc: usize| jump_targets.binary_search(&pc).is_ok();

    let reg_count = register_count as u8;
    let check_reg = |r: u32| -> Option<u8> {
        let r8 = u8::try_from(r).ok()?;
        (r8 < reg_count).then_some(r8)
    };

    let mut param_mask = 0u32;
    let mut param_regs = [0u8; 2];
    for p in 0..usize::from(simple_param_count) {
        let r = simple_param_regs[p];
        if r >= reg_count {
            return None;
        }
        param_regs[p] = r;
        param_mask |= 1u32 << r;
    }

    // Pass 2: lower to compact 8-byte `PropFloatOp`s, interning constants, container
    // property, element property names, and global unary Math sites.
    let mut arr_ic: Option<u16> = None;
    let mut ops: Vec<PropFloatOp> = Vec::with_capacity(decoded.len());
    let mut op_info: Vec<OpTypeInfo> = Vec::with_capacity(decoded.len());
    let mut consts: Vec<f64> = Vec::new();
    let mut elem_prop_ics: Vec<u16> = Vec::new();
    let mut written_prop_mask: u16 = 0;
    let mut math_sites: Vec<MathSiteMeta> = Vec::new();
    let mut orig_pc_to_op: Vec<(usize, u16)> = Vec::with_capacity(decoded.len());
    let mut patch_jumps: Vec<(usize, usize)> = Vec::new();

    let mut register_arr_ic = |candidate: u32| -> Option<()> {
        let c16 = u16::try_from(candidate).ok()?;
        let cand_name = &ic.get(usize::from(c16))?.name;
        if let Some(existing) = arr_ic {
            if ic[usize::from(existing)].name != *cand_name {
                return None;
            }
        } else {
            arr_ic = Some(c16);
        }
        Some(())
    };

    let mut intern_const = |v: f64| -> Option<u16> {
        let bits = v.to_bits();
        if let Some(pos) = consts.iter().position(|x| x.to_bits() == bits) {
            return u16::try_from(pos).ok();
        }
        let idx = u16::try_from(consts.len()).ok()?;
        consts.push(v);
        Some(idx)
    };

    let mut intern_prop = |ic_idx: u32, is_write: bool| -> Option<u8> {
        let ic16 = u16::try_from(ic_idx).ok()?;
        let name = &ic.get(usize::from(ic16))?.name;
        if is_write && *name == StaticJsStrings::LENGTH {
            return None;
        }
        let id = if let Some(pos) = elem_prop_ics
            .iter()
            .position(|&existing| ic[usize::from(existing)].name == *name)
        {
            pos as u8
        } else {
            if elem_prop_ics.len() >= MAX_PROPS {
                return None;
            }
            let pos = elem_prop_ics.len() as u8;
            elem_prop_ics.push(ic16);
            pos
        };
        if is_write {
            written_prop_mask |= 1u16 << id;
        }
        Some(id)
    };

    let mut intern_math = |bind_idx: u32, global_ic: u32, prop_ic: u32| -> Option<u8> {
        let b16 = u16::try_from(bind_idx).ok()?;
        let g16 = u16::try_from(global_ic).ok()?;
        let p16 = u16::try_from(prop_ic).ok()?;
        if !bindings.get(usize::from(b16))?.is_global() {
            return None;
        }
        if usize::from(g16) >= ic.len() || usize::from(p16) >= ic.len() {
            return None;
        }
        let gname = &ic[usize::from(g16)].name;
        let pname = &ic[usize::from(p16)].name;
        if let Some(pos) = math_sites.iter().position(|m| {
            ic[usize::from(m.global_ic)].name == *gname && ic[usize::from(m.prop_ic)].name == *pname
        }) {
            return Some(pos as u8);
        }
        if math_sites.len() >= MAX_MATH_SITES {
            return None;
        }
        let idx = math_sites.len() as u8;
        math_sites.push(MathSiteMeta {
            global_ic: g16,
            prop_ic: p16,
        });
        Some(idx)
    };

    let mut i = 0usize;
    while i < decoded.len() {
        let (pc, ref instr) = decoded[i];
        let op_idx = u16::try_from(ops.len()).ok()?;
        orig_pc_to_op.push((pc, op_idx));

        // Check `CheckReturn` followed by `Return`.
        if matches!(instr, Instruction::CheckReturn) {
            if i + 1 < decoded.len()
                && !is_jump_target(decoded[i + 1].0)
                && matches!(decoded[i + 1].1, Instruction::Return)
            {
                ops.push(PropFloatOp::ReturnUndefined);
                op_info.push(OpTypeInfo::default());
                i += 2;
                continue;
            }
            return None;
        }

        // Fuse `GetThisPropertyByName { dst: tmp, ic_index: ic1 }` + `GetLengthProperty { dst, value: tmp, ic_index: ic2 }`
        // (`this.<arr>.length`) directly into `LoadArrLen { dst }`.
        if let Instruction::GetThisPropertyByName {
            dst: tmp,
            ic_index: ic1,
        } = *instr
        {
            register_arr_ic(u32::from(ic1))?;
            if i + 1 < decoded.len()
                && !is_jump_target(decoded[i + 1].0)
                && let Instruction::GetLengthProperty {
                    dst,
                    value,
                    ic_index: ic2,
                } = decoded[i + 1].1
                && u32::from(value) == u32::from(tmp)
            {
                let p2 = ic.get(u32::from(ic2) as usize)?;
                if p2.name != StaticJsStrings::LENGTH {
                    return None;
                }
                let d = check_reg(u32::from(dst))?;
                let mut final_d = d;
                let mut step = 2usize;
                if i + 2 < decoded.len()
                    && !is_jump_target(decoded[i + 2].0)
                    && let Instruction::MoveTake { dst: md, src: ms } = decoded[i + 2].1
                    && u32::from(ms) == u32::from(dst)
                {
                    final_d = check_reg(u32::from(md))?;
                    step = 3;
                }
                ops.push(PropFloatOp::LoadArrLen { dst: final_d });
                op_info.push(OpTypeInfo {
                    def_num: 1u32 << final_d,
                    ..OpTypeInfo::default()
                });
                if ops.len() > MAX_OPS {
                    return None;
                }
                i += step;
                continue;
            }
            let d = check_reg(u32::from(tmp))?;
            ops.push(PropFloatOp::Nop);
            op_info.push(OpTypeInfo {
                def_arr: 1u32 << d,
                ..OpTypeInfo::default()
            });
            if ops.len() > MAX_OPS {
                return None;
            }
            i += 1;
            continue;
        }

        // Helper: peek if next instruction is a non-jump-target `MoveTake` consuming `tmp_dst`.
        let peek_move_take = |tmp_dst: u8, next_idx: usize| -> Option<u8> {
            if next_idx < decoded.len()
                && !is_jump_target(decoded[next_idx].0)
                && let Instruction::MoveTake { dst: md, src: ms } = decoded[next_idx].1
                && u32::from(ms) == u32::from(tmp_dst)
            {
                check_reg(u32::from(md))
            } else {
                None
            }
        };

        let mut step = 1usize;
        let (op, info) = match *instr {
            Instruction::StoreZero { dst } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::Const {
                        dst: d,
                        idx: intern_const(0.0)?,
                    },
                    OpTypeInfo {
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::StoreOne { dst } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::Const {
                        dst: d,
                        idx: intern_const(1.0)?,
                    },
                    OpTypeInfo {
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::StoreInt8 { dst, value } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::Const {
                        dst: d,
                        idx: intern_const(f64::from(value))?,
                    },
                    OpTypeInfo {
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::StoreInt16 { dst, value } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::Const {
                        dst: d,
                        idx: intern_const(f64::from(value))?,
                    },
                    OpTypeInfo {
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::StoreInt32 { dst, value } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::Const {
                        dst: d,
                        idx: intern_const(f64::from(value))?,
                    },
                    OpTypeInfo {
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::StoreFloat { dst, value } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::Const {
                        dst: d,
                        idx: intern_const(f64::from(value))?,
                    },
                    OpTypeInfo {
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::StoreDouble { dst, value } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::Const {
                        dst: d,
                        idx: intern_const(value)?,
                    },
                    OpTypeInfo {
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::Move { dst, src } | Instruction::MoveTake { dst, src } => {
                let d = check_reg(u32::from(dst))?;
                let s = check_reg(u32::from(src))?;
                let is_take = matches!(instr, Instruction::MoveTake { .. });
                let k = if is_take && d != s { 1u32 << s } else { 0 };
                // Patched to `MoveNum` / `MoveObj` / `Nop` after Pass 3 type dataflow.
                (
                    PropFloatOp::MoveNum { dst: d, src: s },
                    OpTypeInfo {
                        kill: k,
                        move_info: Some((d, s, is_take)),
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::GetThisProperty2 {
                dst,
                prop_ic1,
                prop_ic2,
            } => {
                register_arr_ic(u32::from(prop_ic1))?;
                let p2 = ic.get(u32::from(prop_ic2) as usize)?;
                if p2.name != StaticJsStrings::LENGTH {
                    return None;
                }
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::LoadArrLen { dst: d },
                    OpTypeInfo {
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::GetLengthProperty {
                dst,
                value,
                ic_index,
            } => {
                let o = check_reg(u32::from(value))?;
                let p = ic.get(u32::from(ic_index) as usize)?;
                if p.name != StaticJsStrings::LENGTH {
                    return None;
                }
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::LoadArrLen { dst: d },
                    OpTypeInfo {
                        req_arr: 1u32 << o,
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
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
                let o = check_reg(u32::from(object))?;
                let k = check_reg(u32::from(key))?;
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::LoadArrElem { dst: d, key: k },
                    OpTypeInfo {
                        req_arr: 1u32 << o,
                        req_num: 1u32 << k,
                        def_obj: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::GetPropertyByName {
                dst,
                value,
                ic_index,
            } => {
                let o = check_reg(u32::from(value))?;
                let p = intern_prop(u32::from(ic_index), false)?;
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                (
                    PropFloatOp::GetProp {
                        dst: d,
                        obj: o,
                        prop: p,
                    },
                    OpTypeInfo {
                        req_obj: 1u32 << o,
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::SetPropertyByName {
                value,
                object,
                ic_index,
            }
            | Instruction::SetPropertyByNameTake {
                value,
                object,
                ic_index,
            } => {
                let o = check_reg(u32::from(object))?;
                let v = check_reg(u32::from(value))?;
                let p = intern_prop(u32::from(ic_index), true)?;
                let k = if matches!(instr, Instruction::SetPropertyByNameTake { .. }) {
                    1u32 << v
                } else {
                    0
                };
                (
                    PropFloatOp::SetProp {
                        obj: o,
                        src: v,
                        prop: p,
                    },
                    OpTypeInfo {
                        req_obj: 1u32 << o,
                        req_num: 1u32 << v,
                        kill: k,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::PropArith {
                kind,
                dst,
                obj1,
                ic1,
                obj2,
                ic2,
                a,
                b,
            } => match kind {
                PropArith::KIND_SUB_PROPS
                | PropArith::KIND_ADD_PROPS
                | PropArith::KIND_MUL_PROPS => {
                    let mut d = check_reg(u32::from(dst))?;
                    if let Some(md) = peek_move_take(d, i + 1) {
                        d = md;
                        step = 2;
                    }
                    let o1 = check_reg(u32::from(obj1))?;
                    let o2 = check_reg(u32::from(obj2))?;
                    let p1 = intern_prop(u32::from(ic1), false)?;
                    let p2 = intern_prop(u32::from(ic2), false)?;
                    let op = match kind {
                        PropArith::KIND_SUB_PROPS => PropFloatOp::SubProps {
                            dst: d,
                            o1,
                            p1,
                            o2,
                            p2,
                        },
                        PropArith::KIND_ADD_PROPS => PropFloatOp::AddProps {
                            dst: d,
                            o1,
                            p1,
                            o2,
                            p2,
                        },
                        _ => PropFloatOp::MulProps {
                            dst: d,
                            o1,
                            p1,
                            o2,
                            p2,
                        },
                    };
                    (
                        op,
                        OpTypeInfo {
                            req_obj: (1u32 << o1) | (1u32 << o2),
                            def_num: 1u32 << d,
                            ..OpTypeInfo::default()
                        },
                    )
                }
                PropArith::KIND_ADD_PROP | PropArith::KIND_SUB_PROP => {
                    let o1 = check_reg(u32::from(obj1))?;
                    let p1 = intern_prop(u32::from(ic1), true)?;
                    let ar = check_reg(u32::from(a))?;
                    (
                        PropFloatOp::CompoundProp {
                            o1,
                            p1,
                            a: ar,
                            is_add: kind == PropArith::KIND_ADD_PROP,
                        },
                        OpTypeInfo {
                            req_obj: 1u32 << o1,
                            req_num: 1u32 << ar,
                            ..OpTypeInfo::default()
                        },
                    )
                }
                PropArith::KIND_ADD_MUL1_PROP | PropArith::KIND_SUB_MUL1_PROP => {
                    let o1 = check_reg(u32::from(obj1))?;
                    let p1 = intern_prop(u32::from(ic1), true)?;
                    let o2 = check_reg(u32::from(obj2))?;
                    let p2 = intern_prop(u32::from(ic2), false)?;
                    let ar = check_reg(u32::from(a))?;
                    (
                        PropFloatOp::CompoundMul1Prop {
                            o1,
                            p1,
                            o2,
                            p2,
                            a: ar,
                            is_add: kind == PropArith::KIND_ADD_MUL1_PROP,
                        },
                        OpTypeInfo {
                            req_obj: (1u32 << o1) | (1u32 << o2),
                            req_num: 1u32 << ar,
                            ..OpTypeInfo::default()
                        },
                    )
                }
                PropArith::KIND_ADD_MUL2_PROP | PropArith::KIND_SUB_MUL2_PROP => {
                    let o1 = check_reg(u32::from(obj1))?;
                    let p1 = intern_prop(u32::from(ic1), true)?;
                    let o2 = check_reg(u32::from(obj2))?;
                    let p2 = intern_prop(u32::from(ic2), false)?;
                    let ar = check_reg(u32::from(a))?;
                    let br = check_reg(u32::from(b))?;
                    (
                        PropFloatOp::CompoundMul2Prop {
                            o1,
                            p1,
                            o2,
                            p2,
                            a: ar,
                            b: br,
                            is_add: kind == PropArith::KIND_ADD_MUL2_PROP,
                        },
                        OpTypeInfo {
                            req_obj: (1u32 << o1) | (1u32 << o2),
                            req_num: (1u32 << ar) | (1u32 << br),
                            ..OpTypeInfo::default()
                        },
                    )
                }
                PropArith::KIND_THIS_PROP_BY_VAL => {
                    register_arr_ic(u32::from(ic1))?;
                    let mut d = check_reg(u32::from(dst))?;
                    if let Some(md) = peek_move_take(d, i + 1) {
                        d = md;
                        step = 2;
                    }
                    let kr = check_reg(u32::from(a))?;
                    (
                        PropFloatOp::LoadArrElem { dst: d, key: kr },
                        OpTypeInfo {
                            req_num: 1u32 << kr,
                            def_obj: 1u32 << d,
                            ..OpTypeInfo::default()
                        },
                    )
                }
                PropArith::KIND_CALL_GLOBAL_SUMSQ3 => {
                    let mut d = check_reg(u32::from(dst))?;
                    if let Some(md) = peek_move_take(d, i + 1) {
                        d = md;
                        step = 2;
                    }
                    let xr = check_reg(u32::from(obj1))?;
                    let yr = check_reg(u32::from(obj2))?;
                    let zr = check_reg(u32::from(a))?;
                    let m_idx = intern_math(u32::from(b), u32::from(ic1), u32::from(ic2))?;
                    (
                        PropFloatOp::MathSumSq3 {
                            dst: d,
                            m_idx,
                            x: xr,
                            y: yr,
                            z: zr,
                        },
                        OpTypeInfo {
                            req_num: (1u32 << xr) | (1u32 << yr) | (1u32 << zr),
                            def_num: 1u32 << d,
                            ..OpTypeInfo::default()
                        },
                    )
                }
                PropArith::KIND_CALL_GLOBAL_1 => {
                    let mut d = check_reg(u32::from(dst))?;
                    if let Some(md) = peek_move_take(d, i + 1) {
                        d = md;
                        step = 2;
                    }
                    let ar = check_reg(u32::from(a))?;
                    let m_idx = intern_math(u32::from(b), u32::from(ic1), u32::from(ic2))?;
                    (
                        PropFloatOp::MathUnary {
                            dst: d,
                            m_idx,
                            a: ar,
                        },
                        OpTypeInfo {
                            req_num: 1u32 << ar,
                            def_num: 1u32 << d,
                            ..OpTypeInfo::default()
                        },
                    )
                }
                _ => return None,
            },
            Instruction::Add { dst, lhs, rhs }
            | Instruction::Sub { dst, lhs, rhs }
            | Instruction::Mul { dst, lhs, rhs }
            | Instruction::Div { dst, lhs, rhs } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                let a = check_reg(u32::from(lhs))?;
                let b = check_reg(u32::from(rhs))?;
                let op = match *instr {
                    Instruction::Add { .. } => PropFloatOp::Add { dst: d, a, b },
                    Instruction::Sub { .. } => PropFloatOp::Sub { dst: d, a, b },
                    Instruction::Mul { .. } => PropFloatOp::Mul { dst: d, a, b },
                    _ => PropFloatOp::Div { dst: d, a, b },
                };
                (
                    op,
                    OpTypeInfo {
                        req_num: (1u32 << a) | (1u32 << b),
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::AddImm { dst, lhs, rhs } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                let a = check_reg(u32::from(lhs))?;
                let idx = intern_const(f64::from(rhs))?;
                (
                    PropFloatOp::AddConst { dst: d, a, idx },
                    OpTypeInfo {
                        req_num: 1u32 << a,
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::AddMul { dst, acc, a, b } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                let ac = check_reg(u32::from(acc))?;
                let ar = check_reg(u32::from(a))?;
                let br = check_reg(u32::from(b))?;
                (
                    PropFloatOp::AddMul {
                        dst: d,
                        acc: ac,
                        a: ar,
                        b: br,
                    },
                    OpTypeInfo {
                        req_num: (1u32 << ac) | (1u32 << ar) | (1u32 << br),
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::MulAdd { dst, a, b, c } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                let ar = check_reg(u32::from(a))?;
                let br = check_reg(u32::from(b))?;
                let cr = check_reg(u32::from(c))?;
                (
                    PropFloatOp::MulAdd {
                        dst: d,
                        a: ar,
                        b: br,
                        c: cr,
                    },
                    OpTypeInfo {
                        req_num: (1u32 << ar) | (1u32 << br) | (1u32 << cr),
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::SubMul { dst, acc, a, b } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                let ac = check_reg(u32::from(acc))?;
                let ar = check_reg(u32::from(a))?;
                let br = check_reg(u32::from(b))?;
                (
                    PropFloatOp::SubMul {
                        dst: d,
                        acc: ac,
                        a: ar,
                        b: br,
                    },
                    OpTypeInfo {
                        req_num: (1u32 << ac) | (1u32 << ar) | (1u32 << br),
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::Neg { value } => {
                let r = check_reg(u32::from(value))?;
                (
                    PropFloatOp::Neg { reg: r },
                    OpTypeInfo {
                        req_num: 1u32 << r,
                        def_num: 1u32 << r,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::Inc { dst, src } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                let s = check_reg(u32::from(src))?;
                (
                    PropFloatOp::Inc { dst: d, src: s },
                    OpTypeInfo {
                        req_num: 1u32 << s,
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::Dec { dst, src } => {
                let mut d = check_reg(u32::from(dst))?;
                if let Some(md) = peek_move_take(d, i + 1) {
                    d = md;
                    step = 2;
                }
                let s = check_reg(u32::from(src))?;
                (
                    PropFloatOp::Dec { dst: d, src: s },
                    OpTypeInfo {
                        req_num: 1u32 << s,
                        def_num: 1u32 << d,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::Jump { address } => {
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (PropFloatOp::Jump { target: 0 }, OpTypeInfo::default())
            }
            Instruction::JumpIfNotLessThan { address, lhs, rhs } => {
                let a = check_reg(u32::from(lhs))?;
                let b = check_reg(u32::from(rhs))?;
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (
                    PropFloatOp::JumpIfNotLt { target: 0, a, b },
                    OpTypeInfo {
                        req_num: (1u32 << a) | (1u32 << b),
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::JumpIfNotLessThanOrEqual { address, lhs, rhs } => {
                let a = check_reg(u32::from(lhs))?;
                let b = check_reg(u32::from(rhs))?;
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (
                    PropFloatOp::JumpIfNotLe { target: 0, a, b },
                    OpTypeInfo {
                        req_num: (1u32 << a) | (1u32 << b),
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::JumpIfNotGreaterThan { address, lhs, rhs } => {
                let a = check_reg(u32::from(lhs))?;
                let b = check_reg(u32::from(rhs))?;
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (
                    PropFloatOp::JumpIfNotGt { target: 0, a, b },
                    OpTypeInfo {
                        req_num: (1u32 << a) | (1u32 << b),
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::JumpIfNotGreaterThanOrEqual { address, lhs, rhs } => {
                let a = check_reg(u32::from(lhs))?;
                let b = check_reg(u32::from(rhs))?;
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (
                    PropFloatOp::JumpIfNotGe { target: 0, a, b },
                    OpTypeInfo {
                        req_num: (1u32 << a) | (1u32 << b),
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::LoopIncJumpIfLessThan {
                address,
                counter,
                limit,
            } => {
                let c = check_reg(u32::from(counter))?;
                let l = check_reg(u32::from(limit))?;
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (
                    PropFloatOp::LoopIncJumpIfLt {
                        target: 0,
                        counter: c,
                        limit: l,
                    },
                    OpTypeInfo {
                        req_num: (1u32 << c) | (1u32 << l),
                        def_num: 1u32 << c,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::LoopIncJumpIfLessThanOrEqual {
                address,
                counter,
                limit,
            } => {
                let c = check_reg(u32::from(counter))?;
                let l = check_reg(u32::from(limit))?;
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (
                    PropFloatOp::LoopIncJumpIfLe {
                        target: 0,
                        counter: c,
                        limit: l,
                    },
                    OpTypeInfo {
                        req_num: (1u32 << c) | (1u32 << l),
                        def_num: 1u32 << c,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::LoopDecJumpIfGreaterThan {
                address,
                counter,
                limit,
            } => {
                let c = check_reg(u32::from(counter))?;
                let l = check_reg(u32::from(limit))?;
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (
                    PropFloatOp::LoopDecJumpIfGt {
                        target: 0,
                        counter: c,
                        limit: l,
                    },
                    OpTypeInfo {
                        req_num: (1u32 << c) | (1u32 << l),
                        def_num: 1u32 << c,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::LoopDecJumpIfGreaterThanOrEqual {
                address,
                counter,
                limit,
            } => {
                let c = check_reg(u32::from(counter))?;
                let l = check_reg(u32::from(limit))?;
                patch_jumps.push((ops.len(), address.as_u32() as usize));
                (
                    PropFloatOp::LoopDecJumpIfGe {
                        target: 0,
                        counter: c,
                        limit: l,
                    },
                    OpTypeInfo {
                        req_num: (1u32 << c) | (1u32 << l),
                        def_num: 1u32 << c,
                        ..OpTypeInfo::default()
                    },
                )
            }
            Instruction::IncrementLoopIteration => {
                (PropFloatOp::IncLoopIter, OpTypeInfo::default())
            }
            Instruction::ReturnValue { src } => {
                let s = check_reg(u32::from(src))?;
                (
                    PropFloatOp::ReturnNum { src: s },
                    OpTypeInfo {
                        req_num: 1u32 << s,
                        ..OpTypeInfo::default()
                    },
                )
            }
            _ => return None,
        };

        ops.push(op);
        op_info.push(info);
        if ops.len() > MAX_OPS {
            return None;
        }
        i += step;
    }

    let arr_ic = arr_ic?;
    if ops.is_empty() || elem_prop_ics.is_empty() {
        return None;
    }

    // Patch jump targets from original bytecode PCs to lowered op indices.
    let ops_len = ops.len();
    let resolve_target = |target_pc: usize| -> Option<u16> {
        let pos = orig_pc_to_op
            .binary_search_by_key(&target_pc, |&(p, _)| p)
            .ok()?;
        let t = orig_pc_to_op[pos].1;
        (usize::from(t) < ops_len).then_some(t)
    };
    for (op_pos, target_pc) in patch_jumps {
        let t = resolve_target(target_pc)?;
        match &mut ops[op_pos] {
            PropFloatOp::Jump { target }
            | PropFloatOp::JumpIfNotLt { target, .. }
            | PropFloatOp::JumpIfNotLe { target, .. }
            | PropFloatOp::JumpIfNotGt { target, .. }
            | PropFloatOp::JumpIfNotGe { target, .. }
            | PropFloatOp::LoopIncJumpIfLt { target, .. }
            | PropFloatOp::LoopIncJumpIfLe { target, .. }
            | PropFloatOp::LoopDecJumpIfGt { target, .. }
            | PropFloatOp::LoopDecJumpIfGe { target, .. } => *target = t,
            _ => return None,
        }
    }

    // Every fallthrough must terminate cleanly at a `Return*` or `Jump`.
    if !matches!(
        ops.last(),
        Some(
            PropFloatOp::ReturnNum { .. } | PropFloatOp::ReturnUndefined | PropFloatOp::Jump { .. }
        )
    ) {
        return None;
    }

    // Pass 3: per-PC forward must-type dataflow over `(num, obj, arr)` register sets.
    // Allows temporary registers to be safely reused across numeric and object lifetimes
    // while proving every read is initialized with the exact required kind on all paths.
    let n = ops.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, op) in ops.iter().enumerate() {
        match *op {
            PropFloatOp::ReturnNum { .. } | PropFloatOp::ReturnUndefined => {}
            PropFloatOp::Jump { target } => {
                preds[usize::from(target)].push(idx);
            }
            PropFloatOp::JumpIfNotLt { target, .. }
            | PropFloatOp::JumpIfNotLe { target, .. }
            | PropFloatOp::JumpIfNotGt { target, .. }
            | PropFloatOp::JumpIfNotGe { target, .. }
            | PropFloatOp::LoopIncJumpIfLt { target, .. }
            | PropFloatOp::LoopIncJumpIfLe { target, .. }
            | PropFloatOp::LoopDecJumpIfGt { target, .. }
            | PropFloatOp::LoopDecJumpIfGe { target, .. } => {
                preds[usize::from(target)].push(idx);
                if idx + 1 < n {
                    preds[idx + 1].push(idx);
                } else {
                    return None;
                }
            }
            _ => {
                if idx + 1 < n {
                    preds[idx + 1].push(idx);
                } else {
                    return None;
                }
            }
        }
    }

    let mut reachable = vec![false; n];
    let mut work = vec![0usize];
    reachable[0] = true;
    while let Some(u) = work.pop() {
        let mut push_succ = |v: usize| {
            if !reachable[v] {
                reachable[v] = true;
                work.push(v);
            }
        };
        match ops[u] {
            PropFloatOp::ReturnNum { .. } | PropFloatOp::ReturnUndefined => {}
            PropFloatOp::Jump { target } => push_succ(usize::from(target)),
            PropFloatOp::JumpIfNotLt { target, .. }
            | PropFloatOp::JumpIfNotLe { target, .. }
            | PropFloatOp::JumpIfNotGt { target, .. }
            | PropFloatOp::JumpIfNotGe { target, .. }
            | PropFloatOp::LoopIncJumpIfLt { target, .. }
            | PropFloatOp::LoopIncJumpIfLe { target, .. }
            | PropFloatOp::LoopDecJumpIfGt { target, .. }
            | PropFloatOp::LoopDecJumpIfGe { target, .. } => {
                push_succ(usize::from(target));
                push_succ(u + 1);
            }
            _ => push_succ(u + 1),
        }
    }

    let transfer = |in_s: (u32, u32, u32), info: &OpTypeInfo| -> (u32, u32, u32) {
        let (mut rn, mut ro, mut ra) = in_s;
        if let Some((d, s, _)) = info.move_info {
            let db = 1u32 << d;
            let sb = 1u32 << s;
            let is_n = (rn & sb) != 0;
            let is_o = (ro & sb) != 0;
            let is_a = (ra & sb) != 0;
            rn &= !(info.kill | db);
            ro &= !(info.kill | db);
            ra &= !(info.kill | db);
            if is_n {
                rn |= db;
            } else if is_o {
                ro |= db;
            } else if is_a {
                ra |= db;
            }
            return (rn, ro, ra);
        }
        let all_defs = info.def_num | info.def_obj | info.def_arr;
        rn = (rn & !(info.kill | all_defs)) | info.def_num;
        ro = (ro & !(info.kill | all_defs)) | info.def_obj;
        ra = (ra & !(info.kill | all_defs)) | info.def_arr;
        (rn, ro, ra)
    };

    let mut in_state = vec![(u32::MAX, u32::MAX, u32::MAX); n];
    let mut out_state = vec![(u32::MAX, u32::MAX, u32::MAX); n];
    in_state[0] = (param_mask, 0, 0);
    out_state[0] = transfer(in_state[0], &op_info[0]);
    for _ in 0..=n {
        let mut changed = false;
        for idx in 0..n {
            if !reachable[idx] {
                continue;
            }
            let new_in = if idx == 0 {
                let mut m = (param_mask, 0u32, 0u32);
                for &p in &preds[0] {
                    if reachable[p] {
                        m.0 &= out_state[p].0;
                        m.1 &= out_state[p].1;
                        m.2 &= out_state[p].2;
                    }
                }
                m
            } else {
                let mut m = (u32::MAX, u32::MAX, u32::MAX);
                for &p in &preds[idx] {
                    if reachable[p] {
                        m.0 &= out_state[p].0;
                        m.1 &= out_state[p].1;
                        m.2 &= out_state[p].2;
                    }
                }
                m
            };
            let new_out = transfer(new_in, &op_info[idx]);
            if new_in != in_state[idx] || new_out != out_state[idx] {
                in_state[idx] = new_in;
                out_state[idx] = new_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Verify all type requirements and specialize `Move` ops into `MoveNum` / `MoveObj` / `Nop`.
    for idx in 0..n {
        if !reachable[idx] {
            continue;
        }
        let (in_n, in_o, in_a) = in_state[idx];
        let info = &op_info[idx];
        if let Some((d, s, _)) = info.move_info {
            let sb = 1u32 << s;
            if (in_n & sb) != 0 {
                ops[idx] = PropFloatOp::MoveNum { dst: d, src: s };
            } else if (in_o & sb) != 0 {
                ops[idx] = PropFloatOp::MoveObj { dst: d, src: s };
            } else if (in_a & sb) != 0 {
                ops[idx] = PropFloatOp::Nop;
            } else {
                return None;
            }
        } else if (in_n & info.req_num) != info.req_num
            || (in_o & info.req_obj) != info.req_obj
            || (in_a & info.req_arr) != info.req_arr
        {
            return None;
        }
    }

    // Pass 4: CFG-aware peephole fusion (`SubProps3`, `CompoundMul1Prop3`, `CompoundMul2Prop3`,
    // `DivCube`) to reduce indirect-branch dispatches in tight numeric object loops.
    let mut is_ir_target = vec![false; n];
    for op in &ops {
        if let PropFloatOp::Jump { target }
        | PropFloatOp::JumpIfNotLt { target, .. }
        | PropFloatOp::JumpIfNotLe { target, .. }
        | PropFloatOp::JumpIfNotGt { target, .. }
        | PropFloatOp::JumpIfNotGe { target, .. }
        | PropFloatOp::LoopIncJumpIfLt { target, .. }
        | PropFloatOp::LoopIncJumpIfLe { target, .. }
        | PropFloatOp::LoopDecJumpIfGt { target, .. }
        | PropFloatOp::LoopDecJumpIfGe { target, .. } = *op
        {
            is_ir_target[usize::from(target)] = true;
        }
    }

    // Backward numeric liveness over `ops` so `DivCube` only eliminates dead temp registers.
    let mut live_in = vec![0u32; n];
    let mut live_out = vec![0u32; n];
    for _ in 0..=n {
        let mut changed = false;
        for idx in (0..n).rev() {
            let mut out = 0u32;
            match ops[idx] {
                PropFloatOp::ReturnNum { .. } | PropFloatOp::ReturnUndefined => {}
                PropFloatOp::Jump { target } => out |= live_in[usize::from(target)],
                PropFloatOp::JumpIfNotLt { target, .. }
                | PropFloatOp::JumpIfNotLe { target, .. }
                | PropFloatOp::JumpIfNotGt { target, .. }
                | PropFloatOp::JumpIfNotGe { target, .. }
                | PropFloatOp::LoopIncJumpIfLt { target, .. }
                | PropFloatOp::LoopIncJumpIfLe { target, .. }
                | PropFloatOp::LoopDecJumpIfGt { target, .. }
                | PropFloatOp::LoopDecJumpIfGe { target, .. } => {
                    out |= live_in[usize::from(target)] | live_in[idx + 1];
                }
                _ => out |= live_in[idx + 1],
            }
            let (reads, writes) = match ops[idx] {
                PropFloatOp::MoveNum { dst, src } => (1u32 << src, 1u32 << dst),
                _ => (op_info[idx].req_num, op_info[idx].def_num),
            };
            let new_in = reads | (out & !writes);
            if out != live_out[idx] || new_in != live_in[idx] {
                live_out[idx] = out;
                live_in[idx] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut fused_ops: Vec<PropFloatOp> = Vec::with_capacity(n);
    let mut old_to_new: Vec<u16> = vec![u16::MAX; n];
    let mut triples6: Vec<[u8; 6]> = Vec::new();
    let mut triples9: Vec<[u8; 9]> = Vec::new();
    let mut k = 0usize;
    while k < n {
        let new_idx = u16::try_from(fused_ops.len()).ok()?;
        old_to_new[k] = new_idx;
        if k + 2 < n && !is_ir_target[k + 1] && !is_ir_target[k + 2] {
            if let (
                PropFloatOp::SubProps {
                    dst: d0,
                    o1,
                    p1: p1_0,
                    o2,
                    p2: p2_0,
                },
                PropFloatOp::SubProps {
                    dst: d1,
                    o1: o1_b,
                    p1: p1_1,
                    o2: o2_b,
                    p2: p2_1,
                },
                PropFloatOp::SubProps {
                    dst: d2,
                    o1: o1_c,
                    p1: p1_2,
                    o2: o2_c,
                    p2: p2_2,
                },
            ) = (ops[k], ops[k + 1], ops[k + 2])
                && o1 == o1_b
                && o1 == o1_c
                && o2 == o2_b
                && o2 == o2_c
                && let Ok(t_idx) = u16::try_from(triples9.len())
            {
                triples9.push([d0, p1_0, p2_0, d1, p1_1, p2_1, d2, p1_2, p2_2]);
                fused_ops.push(PropFloatOp::SubProps3 { o1, o2, idx: t_idx });
                k += 3;
                continue;
            }
            if let (
                PropFloatOp::CompoundMul1Prop {
                    o1,
                    p1: p1_0,
                    o2,
                    p2: p2_0,
                    a,
                    is_add,
                },
                PropFloatOp::CompoundMul1Prop {
                    o1: o1_b,
                    p1: p1_1,
                    o2: o2_b,
                    p2: p2_1,
                    a: a_b,
                    is_add: add_b,
                },
                PropFloatOp::CompoundMul1Prop {
                    o1: o1_c,
                    p1: p1_2,
                    o2: o2_c,
                    p2: p2_2,
                    a: a_c,
                    is_add: add_c,
                },
            ) = (ops[k], ops[k + 1], ops[k + 2])
                && o1 == o1_b
                && o1 == o1_c
                && o2 == o2_b
                && o2 == o2_c
                && a == a_b
                && a == a_c
                && is_add == add_b
                && is_add == add_c
                && let Ok(t_idx) = u16::try_from(triples6.len())
            {
                triples6.push([p1_0, p2_0, p1_1, p2_1, p1_2, p2_2]);
                fused_ops.push(PropFloatOp::CompoundMul1Prop3 {
                    o1,
                    o2,
                    a,
                    is_add,
                    idx: t_idx,
                });
                k += 3;
                continue;
            }
            if let (
                PropFloatOp::CompoundMul2Prop {
                    o1,
                    p1: p1_0,
                    o2,
                    p2: p2_0,
                    a: a0,
                    b,
                    is_add,
                },
                PropFloatOp::CompoundMul2Prop {
                    o1: o1_b,
                    p1: p1_1,
                    o2: o2_b,
                    p2: p2_1,
                    a: a1,
                    b: b_b,
                    is_add: add_b,
                },
                PropFloatOp::CompoundMul2Prop {
                    o1: o1_c,
                    p1: p1_2,
                    o2: o2_c,
                    p2: p2_2,
                    a: a2,
                    b: b_c,
                    is_add: add_c,
                },
            ) = (ops[k], ops[k + 1], ops[k + 2])
                && o1 == o1_b
                && o1 == o1_c
                && o2 == o2_b
                && o2 == o2_c
                && b == b_b
                && b == b_c
                && is_add == add_b
                && is_add == add_c
                && let Ok(t_idx) = u16::try_from(triples9.len())
            {
                triples9.push([p1_0, p2_0, a0, p1_1, p2_1, a1, p1_2, p2_2, a2]);
                fused_ops.push(PropFloatOp::CompoundMul2Prop3 {
                    o1,
                    o2,
                    b,
                    is_add,
                    idx: t_idx,
                });
                k += 3;
                continue;
            }
            if let (
                PropFloatOp::Mul {
                    dst: t1,
                    a: x0,
                    b: x1,
                },
                PropFloatOp::Mul {
                    dst: t2,
                    a: m1a,
                    b: m1b,
                },
                PropFloatOp::Div {
                    dst,
                    a: num,
                    b: div_b,
                },
            ) = (ops[k], ops[k + 1], ops[k + 2])
                && x0 == x1
                && ((m1a == t1 && m1b == x0) || (m1a == x0 && m1b == t1))
                && div_b == t2
                && t1 != x0
                && t1 != num
                && t2 != x0
                && t2 != num
                && (t1 == dst || (live_out[k + 2] & (1u32 << t1)) == 0)
                && (t2 == dst || (live_out[k + 2] & (1u32 << t2)) == 0)
            {
                fused_ops.push(PropFloatOp::DivCube { dst, num, x: x0 });
                k += 3;
                continue;
            }
        }
        fused_ops.push(ops[k]);
        k += 1;
    }

    // Remap branch targets into `fused_ops`.
    for op in &mut fused_ops {
        if let PropFloatOp::Jump { target }
        | PropFloatOp::JumpIfNotLt { target, .. }
        | PropFloatOp::JumpIfNotLe { target, .. }
        | PropFloatOp::JumpIfNotGt { target, .. }
        | PropFloatOp::JumpIfNotGe { target, .. }
        | PropFloatOp::LoopIncJumpIfLt { target, .. }
        | PropFloatOp::LoopIncJumpIfLe { target, .. }
        | PropFloatOp::LoopDecJumpIfGt { target, .. }
        | PropFloatOp::LoopDecJumpIfGe { target, .. } = op
        {
            let remapped = old_to_new[usize::from(*target)];
            if remapped == u16::MAX {
                return None;
            }
            *target = remapped;
        }
    }

    Some(PropFloatProgram {
        cached_epoch: Cell::new(u64::MAX),
        cached_realm: Cell::new(0),
        cached_global_shape: Cell::new(0),
        cached_global_lex_slots: Cell::new(usize::MAX),
        cached_this_shape: Cell::new(0),
        cached_arr_slot: Cell::new(0),
        cached_elem_shape: Cell::new(0),
        cached_elem_slots: std::array::from_fn(|_| Cell::new(0)),
        cached_math_valid: Cell::new(false),
        cached_math_fns: std::array::from_fn(|_| Cell::new(None)),
        ops: fused_ops.into_boxed_slice(),
        consts: consts.into_boxed_slice(),
        triples6: triples6.into_boxed_slice(),
        triples9: triples9.into_boxed_slice(),
        arr_ic,
        elem_prop_ics: elem_prop_ics.into_boxed_slice(),
        written_prop_mask,
        math_sites: math_sites.into_boxed_slice(),
        param_count: simple_param_count,
        param_regs,
    })
}

#[inline]
fn has_ordinary_get(obj: &JsObject) -> bool {
    let vt = obj.vtable();
    std::ptr::fn_addr_eq(vt.__get__, ORDINARY_INTERNAL_METHODS.__get__)
        && has_ordinary_proto_lookup(obj)
}

#[inline]
fn resolve_fast_native_f64_1(func_val: &JsValue, caller_realm_addr: usize) -> Option<MathFnEntry> {
    let func_obj = func_val.as_object_borrowed()?;
    let native_call: fn(
        &JsObject,
        usize,
        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
    ) -> crate::JsResult<crate::object::internal_methods::CallValue> = native_function_call;
    if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, native_call) {
        return None;
    }
    let nf = func_obj.downcast_ref::<NativeFunctionObject>()?;
    if nf.constructor.is_some() {
        return None;
    }
    if let Some(ref realm) = nf.realm
        && realm.addr() as usize != caller_realm_addr
    {
        return None;
    }
    match nf.f.fast_dispatch()? {
        FastNativeDispatch::F64_1(func) => {
            let sqrt_fn: fn(f64) -> f64 = f64::sqrt;
            Some((func, std::ptr::fn_addr_eq(func, sqrt_fn)))
        }
        _ => None,
    }
}

#[cold]
#[inline(never)]
fn resolve_math_sites_cold(
    cb: &CodeBlock,
    prog: &PropFloatProgram,
    realm: &crate::realm::Realm,
    gobj: &crate::object::Object<crate::object::ErasedObjectData>,
    caller_realm_addr: usize,
    math_fns: &mut [MathFnEntry; MAX_MATH_SITES],
) -> Option<()> {
    prog.cached_math_valid.set(false);
    for (idx, site) in prog.math_sites.iter().enumerate() {
        let g_ic = &cb.ic[usize::from(site.global_ic)];
        if !g_ic.is_absent_from_global_lexical(realm) {
            return None;
        }
        let gkey = PropertyKey::from(g_ic.name.clone());
        let gslot = gobj.shape().lookup(&gkey)?;
        if gslot.attributes.is_accessor_descriptor() {
            return None;
        }
        let target_val = gobj.properties().storage.get(gslot.index as usize)?;
        let t_ref = target_val.as_object_borrowed()?;
        if !has_ordinary_get(&t_ref) {
            return None;
        }
        let t_obj = t_ref.try_borrow().ok()?;
        let p_ic = &cb.ic[usize::from(site.prop_ic)];
        let pkey = PropertyKey::from(p_ic.name.clone());
        let pslot = t_obj.shape().lookup(&pkey)?;
        if pslot.attributes.is_accessor_descriptor() {
            return None;
        }
        let fn_val = t_obj.properties().storage.get(pslot.index as usize)?;
        let (func, is_sqrt) = resolve_fast_native_f64_1(fn_val, caller_realm_addr)?;
        prog.cached_math_fns[idx].set(Some(ResolvedMathFn {
            global_slot: gslot.index,
            math_bits: target_val.to_raw_bits(),
            math_shape: t_obj.shape().to_addr_usize(),
            prop_slot: pslot.index,
            fn_bits: fn_val.to_raw_bits(),
            func,
            is_sqrt,
        }));
        math_fns[idx] = (func, is_sqrt);
    }
    prog.cached_math_valid.set(true);
    Some(())
}

#[cold]
#[inline(never)]
fn resolve_elem_slots_cold(
    cb: &CodeBlock,
    prog: &PropFloatProgram,
    sh: &crate::object::shape::Shape,
    sh_addr: usize,
    elem_slots: &mut [usize; MAX_PROPS],
) -> Option<()> {
    for k in 0..prog.elem_prop_ics.len() {
        let key = PropertyKey::from(cb.ic[usize::from(prog.elem_prop_ics[k])].name.clone());
        let slot = sh.lookup(&key)?;
        if slot.attributes.is_accessor_descriptor() {
            return None;
        }
        if (prog.written_prop_mask & (1u16 << k)) != 0
            && !slot.attributes.contains(SlotAttributes::WRITABLE)
        {
            return None;
        }
        prog.cached_elem_slots[k].set(slot.index);
        elem_slots[k] = slot.index as usize;
    }
    prog.cached_elem_shape.set(sh_addr);
    Some(())
}

/// Executes a precompiled [`PropFloatProgram`] directly from a method call site.
///
/// Returns `Some(return_value)` on full completion, or `None` to bail out cleanly
/// (with zero mutations to any heap object) back to `Context::run`.
#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn exec_prop_float_program(
    cb_ptr: *const CodeBlock,
    this_ref: &JsObject,
    arg0_idx: Option<usize>,
    arg1_idx: Option<usize>,
    caller_realm_addr: usize,
    ic_epoch: u64,
    ctx: &mut Context,
) -> Option<JsValue> {
    let cb = unsafe { &*cb_ptr };
    let prog = cb.prop_float.as_deref()?;

    // Validate numeric parameter arguments first (cheapest reject for bad calls).
    let mut fregs = [0.0_f64; MAX_REGS];
    if prog.param_count >= 1 {
        let a0 = unsafe { ctx.vm.stack.stack.get_unchecked(arg0_idx?) }.as_number_cheap()?;
        fregs[usize::from(prog.param_regs[0])] = a0;
    }
    if prog.param_count >= 2 {
        let a1 = unsafe { ctx.vm.stack.stack.get_unchecked(arg1_idx?) }.as_number_cheap()?;
        fregs[usize::from(prog.param_regs[1])] = a1;
    }

    // Validate `this` is an ordinary object and resolve `this.<arr>` own data slot.
    if !has_ordinary_get(this_ref) {
        return None;
    }
    let frame = ctx.vm.frame();
    let global_env = frame.realm.environment();
    if global_env.with() || global_env.poisoned() {
        return None;
    }
    let global_lex_slots = frame.realm.global_lexical_slots();
    let default_array_shape = frame
        .realm
        .intrinsics()
        .templates()
        .array()
        .shape()
        .to_addr_usize();

    let math_header_valid = {
        let gobj = frame.realm.global_object().try_borrow().ok()?;
        let gshape = gobj.shape().to_addr_usize();
        let valid = prog.cached_epoch.get() == ic_epoch
            && prog.cached_realm.get() == caller_realm_addr
            && prog.cached_global_shape.get() == gshape
            && prog.cached_global_lex_slots.get() == global_lex_slots;
        if !valid {
            prog.cached_epoch.set(ic_epoch);
            prog.cached_realm.set(caller_realm_addr);
            prog.cached_global_shape.set(gshape);
            prog.cached_global_lex_slots.set(global_lex_slots);
            prog.cached_this_shape.set(0);
            prog.cached_elem_shape.set(0);
            prog.cached_math_valid.set(false);
        }
        valid
    };

    // Resolve and live-verify unary `Math.*` sites (global object & Math use UniqueShape,
    // so we check cached slot value bits + Math shape on every hit to catch reassignments).
    let mut math_fns: [MathFnEntry; MAX_MATH_SITES] = [(f64::sqrt, true); MAX_MATH_SITES];
    if !prog.math_sites.is_empty() {
        let gobj = frame.realm.global_object().try_borrow().ok()?;
        let mut all_hit = math_header_valid && prog.cached_math_valid.get();
        if all_hit {
            let gstorage = &gobj.properties().storage;
            for (idx, dst) in math_fns.iter_mut().take(prog.math_sites.len()).enumerate() {
                let Some(entry) = prog.cached_math_fns[idx].get() else {
                    all_hit = false;
                    break;
                };
                let Some(gval) = gstorage.get(entry.global_slot as usize) else {
                    all_hit = false;
                    break;
                };
                if gval.to_raw_bits() != entry.math_bits {
                    all_hit = false;
                    break;
                }
                let Some(t_ref) = gval.as_object_borrowed() else {
                    all_hit = false;
                    break;
                };
                let Ok(t_obj) = t_ref.try_borrow() else {
                    return None;
                };
                if t_obj.shape().to_addr_usize() != entry.math_shape {
                    all_hit = false;
                    break;
                }
                let Some(fval) = t_obj.properties().storage.get(entry.prop_slot as usize) else {
                    all_hit = false;
                    break;
                };
                if fval.to_raw_bits() != entry.fn_bits {
                    all_hit = false;
                    break;
                }
                *dst = (entry.func, entry.is_sqrt);
            }
        }
        if !all_hit {
            resolve_math_sites_cold(
                cb,
                prog,
                &frame.realm,
                &gobj,
                caller_realm_addr,
                &mut math_fns,
            )?;
        }
    }

    // Read `this.<arr>` own data slot without cloning/dropping the `JsObject` Gc handle.
    // SAFETY: `this_ref` stays rooted on the VM stack and no JS/GC runs during this call.
    let arr_obj_ref: std::mem::ManuallyDrop<JsObject> = {
        let this_obj = this_ref.try_borrow().ok()?;
        let this_shape = this_obj.shape();
        if !this_shape.is_shared() {
            return None;
        }
        let this_shape_addr = this_shape.to_addr_usize();
        let arr_slot = if this_shape_addr == prog.cached_this_shape.get() {
            prog.cached_arr_slot.get() as usize
        } else {
            let key = PropertyKey::from(cb.ic[usize::from(prog.arr_ic)].name.clone());
            let slot = this_shape.lookup(&key)?;
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            prog.cached_this_shape.set(this_shape_addr);
            prog.cached_arr_slot.set(slot.index);
            slot.index as usize
        };
        let borrowed = this_obj
            .properties()
            .storage
            .get(arr_slot)?
            .as_object_borrowed()?;
        std::mem::ManuallyDrop::new(unsafe { std::ptr::read(std::ptr::from_ref(&*borrowed)) })
    };

    if !arr_obj_ref.is_array() {
        return None;
    }

    let num_props = prog.elem_prop_ics.len();
    let has_writes = prog.written_prop_mask != 0;

    // Validate dense array, uniform element shape, slots, and copy-in all element `f64` fields
    // into uninitialized stack buffers (avoiding a 5 KiB memset on every hot method call).
    let mut fields_uninit = [std::mem::MaybeUninit::<f64>::uninit(); MAX_FIELDS];
    let mut elem_to_base_uninit = [std::mem::MaybeUninit::<u16>::uninit(); MAX_ELEMS];
    let mut unique_ptrs_uninit = [std::mem::MaybeUninit::<usize>::uninit(); MAX_ELEMS];
    let mut unique_storage_uninit = [std::mem::MaybeUninit::<*mut JsValue>::uninit(); MAX_ELEMS];
    let mut elem_slots = [0usize; MAX_PROPS];
    let arr_len: usize;
    let mut unique_count: usize = 0;

    {
        let arr_borrow = arr_obj_ref.try_borrow().ok()?;
        if arr_borrow.shape().to_addr_usize() != default_array_shape {
            return None;
        }
        let IndexedProperties::DenseElement(elems) = &arr_borrow.properties().indexed_properties
        else {
            return None;
        };
        arr_len = elems.len();
        if arr_len == 0 || arr_len > MAX_ELEMS || arr_len * num_props > MAX_FIELDS {
            return None;
        }
        // Verify `arr.length === elems.len()` (no trailing holes or length override).
        if arr_borrow
            .properties()
            .storage
            .first()
            .and_then(JsValue::as_i32)
            != Some(arr_len as i32)
        {
            return None;
        }

        // Resolve uniform element shape & slots from `elems[0]`.
        let elem0_ref = elems[0].as_object_borrowed()?;
        if !has_ordinary_get(&elem0_ref) || (has_writes && !has_ordinary_set(&elem0_ref)) {
            return None;
        }
        let uniform_shape_addr = {
            let e0 = elem0_ref.try_borrow().ok()?;
            if has_writes && e0.is_prototype() {
                return None;
            }
            let sh = e0.shape();
            if !sh.is_shared() {
                return None;
            }
            let sh_addr = sh.to_addr_usize();
            if sh_addr == prog.cached_elem_shape.get() {
                for k in 0..num_props {
                    elem_slots[k] = prog.cached_elem_slots[k].get() as usize;
                }
            } else {
                resolve_elem_slots_cold(cb, prog, sh, sh_addr, &mut elem_slots)?;
            }
            sh_addr
        };

        // Validate every element, deduplicate aliased references, and copy-in numeric fields.
        for (e_idx, elem_val) in elems.iter().enumerate() {
            let e_ref = elem_val.as_object_borrowed()?;
            let ptr_id = std::ptr::from_ref(&**e_ref.inner()) as usize;
            let mut found_dup = None;
            for u in 0..unique_count {
                if unsafe { unique_ptrs_uninit.get_unchecked(u).assume_init() } == ptr_id {
                    found_dup = Some(u);
                    break;
                }
            }
            if let Some(pos) = found_dup {
                elem_to_base_uninit[e_idx].write((pos * num_props) as u16);
                continue;
            }
            if !has_ordinary_get(&e_ref) || (has_writes && !has_ordinary_set(&e_ref)) {
                return None;
            }
            let storage_ptr = if has_writes {
                let mut e_mut = e_ref.try_borrow_mut().ok()?;
                if e_mut.is_prototype() || e_mut.shape().to_addr_usize() != uniform_shape_addr {
                    return None;
                }
                let base = unique_count * num_props;
                let storage = &mut e_mut.properties.storage;
                for k in 0..num_props {
                    let v = unsafe { storage.get_unchecked(elem_slots[k]) }.as_number_cheap()?;
                    fields_uninit[base + k].write(v);
                }
                storage.as_mut_ptr()
            } else {
                let e_ref_b = e_ref.try_borrow().ok()?;
                if e_ref_b.shape().to_addr_usize() != uniform_shape_addr {
                    return None;
                }
                let base = unique_count * num_props;
                let storage = &e_ref_b.properties().storage;
                for k in 0..num_props {
                    let v = unsafe { storage.get_unchecked(elem_slots[k]) }.as_number_cheap()?;
                    fields_uninit[base + k].write(v);
                }
                std::ptr::null_mut()
            };
            unique_ptrs_uninit[unique_count].write(ptr_id);
            unique_storage_uninit[unique_count].write(storage_ptr);
            elem_to_base_uninit[e_idx].write((unique_count * num_props) as u16);
            unique_count += 1;
        }
    }

    // SAFETY: Every element in `0..(unique_count * num_props)` and `0..arr_len` was initialized above.
    let fields: &mut [f64] = unsafe {
        std::slice::from_raw_parts_mut(
            fields_uninit.as_mut_ptr().cast::<f64>(),
            unique_count * num_props,
        )
    };
    let elem_to_base: &[u16] =
        unsafe { std::slice::from_raw_parts(elem_to_base_uninit.as_ptr().cast::<u16>(), arr_len) };

    // Execute the unboxed `PropFloatOp` IR on stack-resident `fregs` + `fields`.
    let max_loop_iter = ctx.vm.runtime_limits.loop_iteration_limit();
    let has_interrupt = ctx.interrupt_hook.is_some();
    let ops_ptr = prog.ops.as_ptr();
    let consts_ptr = prog.consts.as_ptr();
    let triples6_ptr = prog.triples6.as_ptr();
    let triples9_ptr = prog.triples9.as_ptr();
    let arr_len_f = arr_len as f64;
    let mut obj_bases = [0u16; MAX_REGS];
    let mut pc: usize = 0;
    let mut local_loop_iter: u64 = 0;

    let ret_val: JsValue = loop {
        let op = unsafe { *ops_ptr.add(pc) };
        match op {
            PropFloatOp::Nop => {
                pc += 1;
            }
            PropFloatOp::Const { dst, idx } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) = *consts_ptr.add(usize::from(idx));
                }
                pc += 1;
            }
            PropFloatOp::MoveNum { dst, src } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(src));
                }
                pc += 1;
            }
            PropFloatOp::MoveObj { dst, src } => {
                unsafe {
                    *obj_bases.get_unchecked_mut(usize::from(dst)) =
                        *obj_bases.get_unchecked(usize::from(src));
                }
                pc += 1;
            }
            PropFloatOp::LoadArrLen { dst } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) = arr_len_f;
                }
                pc += 1;
            }
            PropFloatOp::LoadArrElem { dst, key } => {
                let kf = unsafe { *fregs.get_unchecked(usize::from(key)) };
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::float_cmp
                )]
                let (ki, exact) = {
                    let ki = kf as usize;
                    (ki, (ki as f64) == kf)
                };
                if ki >= arr_len || !exact {
                    return None;
                }
                unsafe {
                    *obj_bases.get_unchecked_mut(usize::from(dst)) =
                        *elem_to_base.get_unchecked(ki);
                }
                pc += 1;
            }
            PropFloatOp::GetProp { dst, obj, prop } => {
                let base = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(obj))) };
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fields.get_unchecked(base + usize::from(prop));
                }
                pc += 1;
            }
            PropFloatOp::SetProp { obj, src, prop } => {
                let base = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(obj))) };
                unsafe {
                    *fields.get_unchecked_mut(base + usize::from(prop)) =
                        *fregs.get_unchecked(usize::from(src));
                }
                pc += 1;
            }
            PropFloatOp::SubProps {
                dst,
                o1,
                p1,
                o2,
                p2,
            } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                let b2 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o2))) };
                unsafe {
                    let v1 = *fields.get_unchecked(b1 + usize::from(p1));
                    let v2 = *fields.get_unchecked(b2 + usize::from(p2));
                    *fregs.get_unchecked_mut(usize::from(dst)) = v1 - v2;
                }
                pc += 1;
            }
            PropFloatOp::SubProps3 { o1, o2, idx } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                let b2 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o2))) };
                let t = unsafe { *triples9_ptr.add(usize::from(idx)) };
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(t[0])) = *fields
                        .get_unchecked(b1 + usize::from(t[1]))
                        - *fields.get_unchecked(b2 + usize::from(t[2]));
                    *fregs.get_unchecked_mut(usize::from(t[3])) = *fields
                        .get_unchecked(b1 + usize::from(t[4]))
                        - *fields.get_unchecked(b2 + usize::from(t[5]));
                    *fregs.get_unchecked_mut(usize::from(t[6])) = *fields
                        .get_unchecked(b1 + usize::from(t[7]))
                        - *fields.get_unchecked(b2 + usize::from(t[8]));
                }
                pc += 1;
            }
            PropFloatOp::AddProps {
                dst,
                o1,
                p1,
                o2,
                p2,
            } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                let b2 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o2))) };
                unsafe {
                    let v1 = *fields.get_unchecked(b1 + usize::from(p1));
                    let v2 = *fields.get_unchecked(b2 + usize::from(p2));
                    *fregs.get_unchecked_mut(usize::from(dst)) = v1 + v2;
                }
                pc += 1;
            }
            PropFloatOp::MulProps {
                dst,
                o1,
                p1,
                o2,
                p2,
            } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                let b2 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o2))) };
                unsafe {
                    let v1 = *fields.get_unchecked(b1 + usize::from(p1));
                    let v2 = *fields.get_unchecked(b2 + usize::from(p2));
                    *fregs.get_unchecked_mut(usize::from(dst)) = v1 * v2;
                }
                pc += 1;
            }
            PropFloatOp::CompoundProp { o1, p1, a, is_add } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                unsafe {
                    let delta = *fregs.get_unchecked(usize::from(a));
                    let slot = fields.get_unchecked_mut(b1 + usize::from(p1));
                    *slot = if is_add { *slot + delta } else { *slot - delta };
                }
                pc += 1;
            }
            PropFloatOp::CompoundMul1Prop {
                o1,
                p1,
                o2,
                p2,
                a,
                is_add,
            } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                let b2 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o2))) };
                unsafe {
                    let af = *fregs.get_unchecked(usize::from(a));
                    let v2 = *fields.get_unchecked(b2 + usize::from(p2));
                    let delta = af * v2;
                    let slot = fields.get_unchecked_mut(b1 + usize::from(p1));
                    *slot = if is_add { *slot + delta } else { *slot - delta };
                }
                pc += 1;
            }
            PropFloatOp::CompoundMul1Prop3 {
                o1,
                o2,
                a,
                is_add,
                idx,
            } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                let b2 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o2))) };
                let af = unsafe { *fregs.get_unchecked(usize::from(a)) };
                let t = unsafe { *triples6_ptr.add(usize::from(idx)) };
                unsafe {
                    let d0 = af * *fields.get_unchecked(b2 + usize::from(t[1]));
                    let s0 = fields.get_unchecked_mut(b1 + usize::from(t[0]));
                    *s0 = if is_add { *s0 + d0 } else { *s0 - d0 };
                    let d1 = af * *fields.get_unchecked(b2 + usize::from(t[3]));
                    let s1 = fields.get_unchecked_mut(b1 + usize::from(t[2]));
                    *s1 = if is_add { *s1 + d1 } else { *s1 - d1 };
                    let d2 = af * *fields.get_unchecked(b2 + usize::from(t[5]));
                    let s2 = fields.get_unchecked_mut(b1 + usize::from(t[4]));
                    *s2 = if is_add { *s2 + d2 } else { *s2 - d2 };
                }
                pc += 1;
            }
            PropFloatOp::CompoundMul2Prop {
                o1,
                p1,
                o2,
                p2,
                a,
                b,
                is_add,
            } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                let b2 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o2))) };
                unsafe {
                    let af = *fregs.get_unchecked(usize::from(a));
                    let v2 = *fields.get_unchecked(b2 + usize::from(p2));
                    let bf = *fregs.get_unchecked(usize::from(b));
                    let delta = (af * v2) * bf;
                    let slot = fields.get_unchecked_mut(b1 + usize::from(p1));
                    *slot = if is_add { *slot + delta } else { *slot - delta };
                }
                pc += 1;
            }
            PropFloatOp::CompoundMul2Prop3 {
                o1,
                o2,
                b,
                is_add,
                idx,
            } => {
                let b1 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o1))) };
                let b2 = unsafe { usize::from(*obj_bases.get_unchecked(usize::from(o2))) };
                let bf = unsafe { *fregs.get_unchecked(usize::from(b)) };
                let t = unsafe { *triples9_ptr.add(usize::from(idx)) };
                unsafe {
                    let d0 = (*fregs.get_unchecked(usize::from(t[2]))
                        * *fields.get_unchecked(b2 + usize::from(t[1])))
                        * bf;
                    let s0 = fields.get_unchecked_mut(b1 + usize::from(t[0]));
                    *s0 = if is_add { *s0 + d0 } else { *s0 - d0 };
                    let d1 = (*fregs.get_unchecked(usize::from(t[5]))
                        * *fields.get_unchecked(b2 + usize::from(t[4])))
                        * bf;
                    let s1 = fields.get_unchecked_mut(b1 + usize::from(t[3]));
                    *s1 = if is_add { *s1 + d1 } else { *s1 - d1 };
                    let d2 = (*fregs.get_unchecked(usize::from(t[8]))
                        * *fields.get_unchecked(b2 + usize::from(t[7])))
                        * bf;
                    let s2 = fields.get_unchecked_mut(b1 + usize::from(t[6]));
                    *s2 = if is_add { *s2 + d2 } else { *s2 - d2 };
                }
                pc += 1;
            }
            PropFloatOp::DivCube { dst, num, x } => {
                unsafe {
                    let xv = *fregs.get_unchecked(usize::from(x));
                    let d3 = (xv * xv) * xv;
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(num)) / d3;
                }
                pc += 1;
            }
            PropFloatOp::MathSumSq3 {
                dst,
                m_idx,
                x,
                y,
                z,
            } => {
                let (xf, yf, zf) = unsafe {
                    (
                        *fregs.get_unchecked(usize::from(x)),
                        *fregs.get_unchecked(usize::from(y)),
                        *fregs.get_unchecked(usize::from(z)),
                    )
                };
                let sum = (xf * xf + yf * yf) + zf * zf;
                let (mfunc, is_sqrt) = unsafe { *math_fns.get_unchecked(usize::from(m_idx)) };
                let res = if is_sqrt { sum.sqrt() } else { mfunc(sum) };
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) = res;
                }
                pc += 1;
            }
            PropFloatOp::MathUnary { dst, m_idx, a } => {
                let af = unsafe { *fregs.get_unchecked(usize::from(a)) };
                let (mfunc, is_sqrt) = unsafe { *math_fns.get_unchecked(usize::from(m_idx)) };
                let res = if is_sqrt { af.sqrt() } else { mfunc(af) };
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) = res;
                }
                pc += 1;
            }
            PropFloatOp::Add { dst, a, b } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(a)) + *fregs.get_unchecked(usize::from(b));
                }
                pc += 1;
            }
            PropFloatOp::Sub { dst, a, b } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(a)) - *fregs.get_unchecked(usize::from(b));
                }
                pc += 1;
            }
            PropFloatOp::Mul { dst, a, b } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(a)) * *fregs.get_unchecked(usize::from(b));
                }
                pc += 1;
            }
            PropFloatOp::Div { dst, a, b } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(a)) / *fregs.get_unchecked(usize::from(b));
                }
                pc += 1;
            }
            PropFloatOp::AddConst { dst, a, idx } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(a)) + *consts_ptr.add(usize::from(idx));
                }
                pc += 1;
            }
            PropFloatOp::AddMul { dst, acc, a, b } => {
                unsafe {
                    let ac = *fregs.get_unchecked(usize::from(acc));
                    let av = *fregs.get_unchecked(usize::from(a));
                    let bv = *fregs.get_unchecked(usize::from(b));
                    *fregs.get_unchecked_mut(usize::from(dst)) = ac + (av * bv);
                }
                pc += 1;
            }
            PropFloatOp::MulAdd { dst, a, b, c } => {
                unsafe {
                    let av = *fregs.get_unchecked(usize::from(a));
                    let bv = *fregs.get_unchecked(usize::from(b));
                    let cv = *fregs.get_unchecked(usize::from(c));
                    *fregs.get_unchecked_mut(usize::from(dst)) = (av * bv) + cv;
                }
                pc += 1;
            }
            PropFloatOp::SubMul { dst, acc, a, b } => {
                unsafe {
                    let ac = *fregs.get_unchecked(usize::from(acc));
                    let av = *fregs.get_unchecked(usize::from(a));
                    let bv = *fregs.get_unchecked(usize::from(b));
                    *fregs.get_unchecked_mut(usize::from(dst)) = ac - (av * bv);
                }
                pc += 1;
            }
            PropFloatOp::Neg { reg } => {
                unsafe {
                    let slot = fregs.get_unchecked_mut(usize::from(reg));
                    *slot = -*slot;
                }
                pc += 1;
            }
            PropFloatOp::Inc { dst, src } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(src)) + 1.0;
                }
                pc += 1;
            }
            PropFloatOp::Dec { dst, src } => {
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(dst)) =
                        *fregs.get_unchecked(usize::from(src)) - 1.0;
                }
                pc += 1;
            }
            PropFloatOp::Jump { target } => {
                let t = usize::from(target);
                if t <= pc
                    && has_interrupt
                    && (local_loop_iter & INTERRUPT_CHECK_MASK) == 0
                    && ctx.interrupt_hook.as_ref().is_some_and(|h| h())
                {
                    return None;
                }
                pc = t;
            }
            PropFloatOp::JumpIfNotLt { target, a, b } => {
                let (av, bv) = unsafe {
                    (
                        *fregs.get_unchecked(usize::from(a)),
                        *fregs.get_unchecked(usize::from(b)),
                    )
                };
                if av < bv {
                    pc += 1;
                } else {
                    pc = usize::from(target);
                }
            }
            PropFloatOp::JumpIfNotLe { target, a, b } => {
                let (av, bv) = unsafe {
                    (
                        *fregs.get_unchecked(usize::from(a)),
                        *fregs.get_unchecked(usize::from(b)),
                    )
                };
                if av <= bv {
                    pc += 1;
                } else {
                    pc = usize::from(target);
                }
            }
            PropFloatOp::JumpIfNotGt { target, a, b } => {
                let (av, bv) = unsafe {
                    (
                        *fregs.get_unchecked(usize::from(a)),
                        *fregs.get_unchecked(usize::from(b)),
                    )
                };
                if av > bv {
                    pc += 1;
                } else {
                    pc = usize::from(target);
                }
            }
            PropFloatOp::JumpIfNotGe { target, a, b } => {
                let (av, bv) = unsafe {
                    (
                        *fregs.get_unchecked(usize::from(a)),
                        *fregs.get_unchecked(usize::from(b)),
                    )
                };
                if av >= bv {
                    pc += 1;
                } else {
                    pc = usize::from(target);
                }
            }
            PropFloatOp::LoopIncJumpIfLt {
                target,
                counter,
                limit,
            } => {
                local_loop_iter = local_loop_iter.wrapping_add(1);
                if local_loop_iter > max_loop_iter {
                    return None;
                }
                let next = unsafe { *fregs.get_unchecked(usize::from(counter)) } + 1.0;
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(counter)) = next;
                }
                if next < unsafe { *fregs.get_unchecked(usize::from(limit)) } {
                    if has_interrupt
                        && (local_loop_iter & INTERRUPT_CHECK_MASK) == 0
                        && ctx.interrupt_hook.as_ref().is_some_and(|h| h())
                    {
                        return None;
                    }
                    pc = usize::from(target);
                } else {
                    pc += 1;
                }
            }
            PropFloatOp::LoopIncJumpIfLe {
                target,
                counter,
                limit,
            } => {
                local_loop_iter = local_loop_iter.wrapping_add(1);
                if local_loop_iter > max_loop_iter {
                    return None;
                }
                let next = unsafe { *fregs.get_unchecked(usize::from(counter)) } + 1.0;
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(counter)) = next;
                }
                if next <= unsafe { *fregs.get_unchecked(usize::from(limit)) } {
                    if has_interrupt
                        && (local_loop_iter & INTERRUPT_CHECK_MASK) == 0
                        && ctx.interrupt_hook.as_ref().is_some_and(|h| h())
                    {
                        return None;
                    }
                    pc = usize::from(target);
                } else {
                    pc += 1;
                }
            }
            PropFloatOp::LoopDecJumpIfGt {
                target,
                counter,
                limit,
            } => {
                local_loop_iter = local_loop_iter.wrapping_add(1);
                if local_loop_iter > max_loop_iter {
                    return None;
                }
                let next = unsafe { *fregs.get_unchecked(usize::from(counter)) } - 1.0;
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(counter)) = next;
                }
                if next > unsafe { *fregs.get_unchecked(usize::from(limit)) } {
                    if has_interrupt
                        && (local_loop_iter & INTERRUPT_CHECK_MASK) == 0
                        && ctx.interrupt_hook.as_ref().is_some_and(|h| h())
                    {
                        return None;
                    }
                    pc = usize::from(target);
                } else {
                    pc += 1;
                }
            }
            PropFloatOp::LoopDecJumpIfGe {
                target,
                counter,
                limit,
            } => {
                local_loop_iter = local_loop_iter.wrapping_add(1);
                if local_loop_iter > max_loop_iter {
                    return None;
                }
                let next = unsafe { *fregs.get_unchecked(usize::from(counter)) } - 1.0;
                unsafe {
                    *fregs.get_unchecked_mut(usize::from(counter)) = next;
                }
                if next >= unsafe { *fregs.get_unchecked(usize::from(limit)) } {
                    if has_interrupt
                        && (local_loop_iter & INTERRUPT_CHECK_MASK) == 0
                        && ctx.interrupt_hook.as_ref().is_some_and(|h| h())
                    {
                        return None;
                    }
                    pc = usize::from(target);
                } else {
                    pc += 1;
                }
            }
            PropFloatOp::IncLoopIter => {
                local_loop_iter = local_loop_iter.wrapping_add(1);
                if local_loop_iter > max_loop_iter {
                    return None;
                }
                pc += 1;
            }
            PropFloatOp::ReturnNum { src } => {
                break JsValue::new(unsafe { *fregs.get_unchecked(usize::from(src)) });
            }
            PropFloatOp::ReturnUndefined => {
                break JsValue::undefined();
            }
        }
    };

    // Normal completion: copy-out only modified property slots back to unique element objects.
    // Every written slot was verified on entry to hold a primitive number (non-pointer) and
    // no JS/GC ran during execution, so writing directly through `unique_storage` needs no Drop.
    if has_writes {
        for u in 0..unique_count {
            let storage_ptr = unsafe { unique_storage_uninit.get_unchecked(u).assume_init() };
            let base = u * num_props;
            let mut mask = prog.written_prop_mask;
            while mask != 0 {
                let k = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                unsafe {
                    let slot_mut = &mut *storage_ptr.add(elem_slots[k]);
                    let old_val =
                        std::mem::replace(slot_mut, JsValue::new(*fields.get_unchecked(base + k)));
                    std::mem::forget(old_val);
                }
            }
        }
    }

    Some(ret_val)
}
