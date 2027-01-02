//! `CodeBlock`
//!
//! This module is for the `CodeBlock` which implements a function representation in the VM

use crate::{
    Context, JsBigInt, JsString, JsValue, SpannedSourceText,
    builtins::{
        OrdinaryObject,
        function::{OrdinaryFunction, ThisMode},
    },
    object::JsObject,
};
use bitflags::bitflags;
use boa_ast::scope::{BindingLocator, Scope};
use boa_gc::{ExternalBytes, Finalize, Gc, GcRefCell, Trace, empty_trace};
use itertools::Itertools;
use std::{
    cell::{Cell, RefCell},
    fmt::Display,
    fmt::Write as _,
};
use thin_vec::ThinVec;

use super::{
    InlineCache,
    opcode::{Address, Bytecode, Instruction, InstructionIterator},
    source_info::{SourceInfo, SourceMap, SourcePath},
};

bitflags! {
    /// Flags for [`CodeBlock`].
    #[derive(Clone, Copy, Debug, Finalize)]
    pub(crate) struct CodeBlockFlags: u16 {
        /// Is this function in strict mode.
        const STRICT = 0b0000_0001;

        /// Indicates if the function is an expression and has a binding identifier.
        const HAS_BINDING_IDENTIFIER = 0b0000_0010;

        /// The `[[IsClassConstructor]]` internal slot.
        const IS_CLASS_CONSTRUCTOR = 0b0000_0100;

        /// The `[[ClassFieldInitializerName]]` internal slot.
        const IN_CLASS_FIELD_INITIALIZER = 0b0000_1000;

        /// `[[ConstructorKind]]`
        const IS_DERIVED_CONSTRUCTOR = 0b0001_0000;

        const IS_ASYNC = 0b0010_0000;
        const IS_GENERATOR = 0b0100_0000;

        /// Arrow and method functions don't have `"prototype"` property.
        const HAS_PROTOTYPE_PROPERTY = 0b1000_0000;

        /// If the function requires a function scope.
        const HAS_FUNCTION_SCOPE = 0b1_0000_0000;

        /// Bytecode has not been compiled yet; `CodeBlock::lazy` holds the AST + scopes.
        const IS_LAZY = 0b10_0000_0000;

        /// Trace instruction execution to `stdout`.
        #[cfg(feature = "trace")]
        const TRACEABLE = 0b1000_0000_0000_0000;
    }
}

impl CodeBlockFlags {
    /// Mask of flags that disqualify a [`CodeBlock`] from the fast inline-frame call path.
    pub(crate) const SLOW_CALL_MASK: Self = Self::IS_LAZY
        .union(Self::IS_CLASS_CONSTRUCTOR)
        .union(Self::HAS_BINDING_IDENTIFIER)
        .union(Self::HAS_FUNCTION_SCOPE)
        .union(Self::IS_ASYNC)
        .union(Self::IS_GENERATOR);

    /// Check if the [`CodeBlock`] has a function scope.
    #[must_use]
    pub(crate) fn has_function_scope(self) -> bool {
        self.contains(Self::HAS_FUNCTION_SCOPE)
    }
}

/// Value source for one property slot in [`LeafCtorFastPath`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LeafCtorArg {
    /// Stores `undefined`.
    #[default]
    Undefined,
    /// Stores argument `index` (or `undefined` if fewer arguments were passed).
    Param(u8),
    /// Stores `null`.
    Null,
    /// Stores a boolean literal.
    Bool(bool),
    /// Stores a small integer literal.
    I8(i8),
    /// Stores a newly allocated empty `Array` when global binding
    /// `(array_bind, array_ic)` on [`LeafCtorFastPath`] resolves to `%Array%`.
    NewEmptyArray,
}

/// Precomputed zero-frame fast path for simple property-initializing constructors
/// of the form `function C(a, b) { this.x = a; this.y = b; }` (1..=4 own data properties).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LeafCtorFastPath {
    /// Number of initialized properties (`0` disables the fast path; `1..=4` enables it).
    pub(crate) count: u8,
    /// Bit `i` is set when `args[i]` is a `Param(p)` that is not read by any later slot,
    /// allowing the VM to move the argument out of the call stack without ref-count traffic.
    pub(crate) take_mask: u8,
    /// Whether any slot uses [`LeafCtorArg::NewEmptyArray`].
    pub(crate) has_new_array: bool,
    /// Global binding index for `Array` when any slot uses [`LeafCtorArg::NewEmptyArray`].
    pub(crate) array_bind: u16,
    /// Inline-cache index for `Array` when any slot uses [`LeafCtorArg::NewEmptyArray`].
    pub(crate) array_ic: u16,
    /// Inline-cache indices on this [`CodeBlock`] whose names give each property key in order.
    pub(crate) ic_indices: [u32; 4],
    /// Value sources for each initialized property slot.
    pub(crate) args: [LeafCtorArg; 4],
}

/// Precomputed zero-frame fast path for trivial leaf JS functions/methods.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LeafFastPath {
    #[default]
    None,
    ReturnBool(bool),
    ReturnNull,
    ReturnUndefined,
    ReturnI32(i32),
    /// Body is `GetThisPropertyByName r, ic_idx; ReturnValue r;` (reads `this.<prop>`).
    ReturnThisProp(u32),
    /// Body is `GetThisPropertyByName r0, ic_idx; GetLengthProperty r1, r0, _; ReturnValue r1;`
    /// (reads `this.<prop>.length` on an Array property).
    ReturnThisPropLength(u32),
    /// Body is `GetArgument 0, r_i; GetThisPropertyByName r0, ic_idx; GetPropertyByValue r1, r_i, r0, r0; ReturnValue r1;`
    /// (reads `this.<prop>[arg0]` on a dense Array property).
    ReturnThisPropAt(u32),
    /// Body is `StoreFalse/StoreTrue r0; SetThisPropertyByName r0, ic_idx; CheckReturn; Return;`
    /// (sets a boolean field on `this` and returns `undefined`).
    SetThisPropBool(u32, bool),
    /// Body is `GetArgument 0, r_a; SetThisPropertyByName r_a, ic_idx; CheckReturn; Return;`
    /// (sets `this.<prop> = arg0` and returns `undefined`, e.g., trivial setter).
    SetThisPropArg0(u32),
    /// Body is `GetArgument 0, r_a; GetArgument 1, r_b; Sub r_d, r_a, r_b; ReturnValue r_d;`
    /// (or reversed `r_b - r_a`), used by `Array.prototype.sort` / `toSorted` numeric fast path.
    SubArgs {
        reversed: bool,
    },
    /// Body is `GetArgument 0, r_a; GetThisPropertyByName r0, prop_ic; CallMethod1 _, r0, push_ic, r_a; CheckReturn; Return;`
    /// (forwards a single-arg `.push(arg0)` onto an Array field on `this`).
    ThisPropArrayPush(u32, u32),
    /// Body is `GetThisPropertyByName r0, prop_ic; PushMethodByName r0, pop_ic; Call 0; PopIntoRegister r1; ReturnValue r1;`
    /// (returns `this.<prop>.pop()` on a dense Array field on `this`).
    ThisPropArrayPop(u32, u32),
    /// Body is `GetThisPropertyByName r0, ic_idx; Inc r1, r0; SetThisPropertyByName r1, set_ic_idx; ReturnValue r1;`
    /// (pre-increments an own i32 field on `this` and returns the new value).
    IncThisProp(u32, u32),
    /// Body is `StoreZero/StoreOne/StoreInt8 r0; SetThisPropertyByName r0, ic_idx; CheckReturn; Return;`
    /// (sets an integer constant field on `this` and returns `undefined`).
    SetThisPropI32(u32, i32),
    /// Body is `GetNameGlobal r0, bind, g_ic; SetThisPropertyByName r0, set_ic; CheckReturn; Return;`
    /// (sets a field on `this` from a global binding and returns `undefined`).
    SetThisPropGlobal {
        bind_idx: u16,
        global_ic: u16,
        set_ic: u16,
    },
    /// Body is `GetThisPropertyByName r1, get_ic; GetNameGlobal r2, bind, g_ic; BitOr/BitAnd r0, r1, r2; SetThisPropertyByName r0, set_ic; CheckReturn; Return;`
    /// (updates an own i32 bitmask field on `this` with a global mask and returns `undefined`).
    BitOpThisPropGlobal {
        get_ic: u16,
        bind_idx: u16,
        global_ic: u16,
        set_ic: u16,
        is_and: bool,
    },
    /// Body is `return (this.<prop> & MASK_GLOBAL) != 0 || (this.<prop> == EQ_GLOBAL);`
    /// (bitmask-or-equality state predicate on an own i32 field of `this`).
    BitTestOrEqThisPropGlobals {
        get_ic: u16,
        mask_bind: u16,
        mask_ic: u16,
        eq_bind: u16,
        eq_ic: u16,
    },
    /// Body is `return this.<prop> != GLOBAL.<member>;`
    ThisPropNotEqGlobalProp {
        this_ic: u16,
        bind_idx: u16,
        global_ic: u16,
        prop_ic: u16,
    },
    /// Body is `this.<prop> = GLOBAL.<member>;`
    SetThisPropGlobalProp {
        bind_idx: u16,
        global_ic: u16,
        prop_ic: u16,
        set_ic: u16,
    },
    /// Body is `return (this.<cond> == GLOBAL.<member>) ? this.<t> : this.<f>;`
    TernaryThisPropEqGlobalProp {
        this_ic: u16,
        bind_idx: u16,
        global_ic: u16,
        prop_ic: u16,
        true_ic: u16,
        false_ic: u16,
    },
    /// Body is `return this.<prop>.<method>(arg0);` (delegating 1-arg wrapper method).
    ForwardThisPropCall1 {
        prop_ic: u16,
        method_ic: u16,
    },
    /// Body is `return arg0.<prop0> <op> arg1.<prop1>;` (`op`: 0=`<`, 1=`>`, 2=`<=`, 3=`>=`).
    CompareArgsProp {
        prop_ic0: u16,
        prop_ic1: u16,
        op: u8,
    },
    /// Body is `this.<dst_m>().<dst_p> = this.<src_m>().<src_p>;`
    CopyThisMethodPropToThisMethodProp {
        dst_m_ic: u16,
        src_m_ic: u16,
        src_p_ic: u16,
        dst_p_ic: u16,
    },
    /// Body is `this.<prop>.<method>(); return this.<ret_prop>;`
    CallThisProp0ReturnThisProp {
        prop_ic: u16,
        method_ic: u16,
        ret_prop_ic: u16,
    },
    /// Body is `this.<inc>++; this.<prop>.<method>(); return this.<ret1>.<ret2>;`
    IncThisPropCallThisProp0ReturnThisProp2 {
        inc_get_ic: u16,
        inc_set_ic: u16,
        prop_ic: u16,
        method_ic: u16,
        ret_ic1: u16,
        ret_ic2: u16,
    },
    /// Body is `this.<method>().<prop> = arg0;`
    SetThisMethodPropArg0 {
        method_ic: u16,
        prop_ic: u16,
    },
    /// Body is `return this.<method>(arg0, arg1) ? arg0 : arg1;`
    SelectArgByThisMethod2 {
        method_ic: u16,
    },
    /// Body is `return Object.prototype.toString.call(arg0).slice(start, end);`.
    ObjectToStringSlice {
        bind_idx: u16,
        global_ic: u16,
        start: i8,
        end: i8,
    },
    /// Entry is `arg0.<prop> || ..., arg0.<prop>` or `return arg0.<prop> || ...;`:
    /// if `arg0.<prop>` is a truthy data property, returns it without pushing a frame.
    ReturnArgPropIfTruthy {
        prop_ic: u16,
    },
    /// Entry is `arg[arg_idx] === outer_binding && ...` (void return):
    /// if `arg[arg_idx] !== outer_binding`, returns `undefined` without pushing a frame.
    GuardArgStrictEqEnv {
        arg_idx: u8,
        bind_idx: u16,
    },
    /// Body is `return typeof arg0 === "<type>";`
    /// (`ty`: 0=number, 1=string, 2=boolean, 3=undefined, 4=object, 5=function, 6=symbol, 7=bigint).
    ReturnTypeOfArgEq {
        ty: u8,
    },
    /// Entry is `return (arg0 === arg1) || ...;`:
    /// if `arg0 === arg1`, returns `true` without pushing a frame; otherwise falls back.
    ReturnTrueIfArgsStrictEq,
    /// Entry is `if (arg[arg_idx] === null) return null;` (or `return arg[arg_idx] === null ? null : ...;`):
    /// if `arg[arg_idx] === null`, returns `null` without pushing a frame; otherwise enters at `non_null_pc`.
    ReturnNullIfArgNull {
        arg_idx: u8,
        non_null_pc: u16,
    },
    /// Entry is `++globalVar; if (!(arg0 instanceof GlobalCtor)) return arg0; ...body_pc...`:
    /// increments an own writable `i32` global counter and returns `arg0` without pushing a
    /// frame when `arg0` is a primitive, or enters directly at `body_pc` when `arg0` matches
    /// the cached direct-instance shape of `GlobalCtor`.
    IncGlobalAndReturnArgIfNotInstanceOf {
        bind_idx: u16,
        ctor_ic: u16,
        body_pc: u16,
    },
    /// Body is `while (list !== null) { if (list.<head>.<key> === key) return list.<head>; list = list.<next>; } return false|null|undefined;`
    /// (`not_found`: 0=false, 1=null, 2=undefined).
    AssocListLookup {
        key_arg: u8,
        list_arg: u8,
        head_ic: u16,
        key_ic: u16,
        next_ic: u16,
        not_found: u8,
    },
    /// Guard-entry fast path for 2-arg structural pair/tree functions whose entry checks:
    /// if `arg[first_arg] instanceof GlobalCtor`:
    ///   if `!(arg[second_arg] instanceof GlobalCtor)` -> return `false`
    ///   if `arg0.<prop> !== arg1.<prop>` -> return `false`
    /// When `not_first_pc != 0` / `match_pc != 0`, a non-instance first arg or matching heads
    /// enter the frame directly at that PC, skipping the already-verified guard opcodes.
    GuardPairHeadEq {
        first_arg: u8,
        ctor_ic: u16,
        prop_ic0: u16,
        prop_ic1: u16,
        not_first_pc: u16,
        match_pc: u16,
    },
    /// Entry is `if (!(arg[term_arg] instanceof GlobalCtor)) { var t = assocFn(arg[term_arg], arg[alist_arg]); return t !== false ? t.<val_prop> : arg[term_arg]; } else { ...body_pc... }`.
    /// When `arg[term_arg]` is a primitive and `assocFn` resolves to an `AssocListLookup`, executes
    /// the lookup and returns `t.<val_prop>` or `arg[term_arg]` without pushing a frame; when
    /// `arg[term_arg]` matches `GlobalCtor`'s cached direct-instance shape, enters at `body_pc`.
    AssocSubstOrEnter {
        alist_arg: u8,
        term_arg: u8,
        ctor_ic: u16,
        assoc_ic: u16,
        val_ic: u16,
        body_pc: u16,
    },
    /// Body is `if (this.<cond> == Global.<member>) { this.<d1>.<p> = this.<a1>.<p> * this.<b1>.<p> + this.<c1>.<p>; } else { this.<d2>.<p> = (this.<a2>.<p> - this.<c2>.<p>) / this.<b2>.<p>; }`
    /// with IC metadata stored out-of-line in [`CodeBlock::branch_affine`].
    BranchThisPropAffine,
    /// Body is `var excl = arg0.<p1>; var cc = arg0.<p2>; for (var i = 0; i < cc.<size>(); i++) { var c = cc.<at>(i); if (c != excl && c.<pred>()) arg1.<add>(c); }`
    /// with IC metadata stored out-of-line in [`CodeBlock::filter_push`].
    FilterObjCollectionPush,
    /// Precompiled unboxed float + object-array method stored out-of-line in [`CodeBlock::prop_float`].
    PropFloatProgram,
}

/// Out-of-line metadata for [`LeafFastPath::GuardPairHeadEq`] when its non-instance
/// branch checks `var t = assocFn(arg[first], globalList); if (t !== false) ... else if (isNumFn(arg[first])) ... else { globalList = new C(new C(arg[first], arg[second]), globalList); return true; }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GuardPairBindMeta {
    pub(crate) assoc_ic: u16,
    pub(crate) is_num_ic: u16,
    pub(crate) global_bind: u16,
}

/// Out-of-line metadata for [`LeafFastPath::FilterObjCollectionPush`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FilterObjCollectionPush {
    pub(crate) excl_ic: u16,
    pub(crate) coll_ic: u16,
    pub(crate) size_ic: u16,
    pub(crate) at_ic: u16,
    pub(crate) pred_ic: u16,
    pub(crate) add_ic: u16,
}

/// Out-of-line metadata for [`LeafFastPath::BranchThisPropAffine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BranchThisPropAffine {
    pub(crate) cond_ic: u16,
    pub(crate) bind_idx: u16,
    pub(crate) global_ic: u16,
    pub(crate) g_prop_ic: u16,
    pub(crate) t_dst_ic: u16,
    pub(crate) t_dst_p: u16,
    pub(crate) t_a_ic: u16,
    pub(crate) t_a_p: u16,
    pub(crate) t_b_ic: u16,
    pub(crate) t_b_p: u16,
    pub(crate) t_c_ic: u16,
    pub(crate) t_c_p: u16,
    pub(crate) f_dst_ic: u16,
    pub(crate) f_dst_p: u16,
    pub(crate) f_a_ic: u16,
    pub(crate) f_a_p: u16,
    pub(crate) f_c_ic: u16,
    pub(crate) f_c_p: u16,
    pub(crate) f_b_ic: u16,
    pub(crate) f_b_p: u16,
}

/// Precompiled descriptor for a simple indexed-collection method-dispatch loop:
/// `for (var i = 0; i < recv.<size_m>(); i++) { var c = recv.<at_m>(i); c.<exec_m>(); }`
/// (`r_recv == u32::MAX` denotes `this`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CollectionMethodLoop {
    pub(crate) backedge_pc: u32,
    pub(crate) exit_pc: u32,
    pub(crate) r_i: u32,
    pub(crate) r_lhs: u32,
    pub(crate) r_sz: u32,
    pub(crate) r_c: u32,
    pub(crate) r_c0: u32,
    pub(crate) r_recv: u32,
    pub(crate) size_ic: u32,
    pub(crate) at_ic: u32,
    pub(crate) exec_ic: u32,
}

impl LeafFastPath {
    /// Returns `true` for free-function / closure leaf fast paths handled by
    /// `try_exec_leaf_free_or_closure`, letting method-only leaf calls skip the
    /// outlined free/closure dispatcher completely.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) const fn is_free_or_closure(self) -> bool {
        matches!(
            self,
            Self::ObjectToStringSlice { .. }
                | Self::ReturnArgPropIfTruthy { .. }
                | Self::GuardArgStrictEqEnv { .. }
                | Self::ReturnTypeOfArgEq { .. }
                | Self::ReturnTrueIfArgsStrictEq
                | Self::ReturnNullIfArgNull { .. }
                | Self::IncGlobalAndReturnArgIfNotInstanceOf { .. }
                | Self::AssocListLookup { .. }
                | Self::GuardPairHeadEq { .. }
                | Self::AssocSubstOrEnter { .. }
        )
    }
}

// SAFETY: Nothing in CodeBlockFlags needs tracing, so this is safe.
unsafe impl Trace for CodeBlockFlags {
    empty_trace!();
}

/// This represents a range in the code that handles exception throws.
///
/// When a throw happens, we search for handler in the [`CodeBlock`] using
/// the [`CodeBlock::find_handler()`] method.
///
/// If any exception happens and gets caught by this handler, the `pc` will be set to `end` of the
/// [`Handler`] and remove any environments or stack values that where pushed after the handler.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Handler {
    pub(crate) start: Address,
    pub(crate) end: Address,
    pub(crate) environment_count: u32,
}

impl Handler {
    /// Get the handler address.
    pub(crate) const fn handler(&self) -> Address {
        self.end
    }

    /// Check if the provided `pc` is contained in the handler range.
    pub(crate) const fn contains(&self, pc: u32) -> bool {
        pc < self.end.as_u32() && pc >= self.start.as_u32()
    }
}

#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) enum Constant {
    /// Property field names and private names `[[description]]`s.
    String(JsString),
    Function(Gc<CodeBlock>),
    BigInt(#[unsafe_ignore_trace] JsBigInt),

    /// Declarative or function scope.
    // Safety: Nothing in `Scope` needs tracing, so this is safe.
    Scope(#[unsafe_ignore_trace] Scope),
}

/// Binding information about a global function.
#[derive(Copy, Clone, Debug, Trace, Finalize)]
#[boa_gc(empty_trace)]
pub(crate) struct GlobalFunctionBinding {
    /// The index of the global function's name in the constants array.
    pub(crate) name_index: u32,
    /// The index of the global function in the constants array
    pub(crate) function_index: u32,
}

/// The internal representation of a JavaScript function.
///
/// A `CodeBlock` is generated for each function compiled by the
/// [`ByteCompiler`](crate::bytecompiler::ByteCompiler). It stores the bytecode and the other
/// attributes of the function.
#[derive(Clone, Debug, Trace, Finalize)]
pub struct CodeBlock {
    #[unsafe_ignore_trace]
    pub(crate) flags: Cell<CodeBlockFlags>,

    /// The number of arguments expected.
    pub(crate) length: u32,

    pub(crate) parameter_length: u32,

    pub(crate) register_count: u32,

    /// Count (`0..=8`) of consecutive leading `GetArgument i, r_i` instructions that can be
    /// skipped on fast-frame entry by placing arguments directly into `r_i`.
    #[unsafe_ignore_trace]
    pub(crate) simple_param_count: u8,

    /// Destination register indices for the leading `simple_param_count` parameters.
    #[unsafe_ignore_trace]
    pub(crate) simple_param_regs: [u8; 8],

    /// Optional zero-frame leaf execution pattern recognized at compile time.
    #[unsafe_ignore_trace]
    pub(crate) leaf_fast_path: LeafFastPath,

    /// Optional out-of-line metadata for [`LeafFastPath::BranchThisPropAffine`].
    #[unsafe_ignore_trace]
    pub(crate) branch_affine: Option<Box<BranchThisPropAffine>>,

    /// Optional out-of-line metadata for [`LeafFastPath::FilterObjCollectionPush`].
    #[unsafe_ignore_trace]
    pub(crate) filter_push: Option<Box<FilterObjCollectionPush>>,

    /// Optional out-of-line metadata for [`LeafFastPath::GuardPairHeadEq`] non-instance bind fast path.
    #[unsafe_ignore_trace]
    pub(crate) guard_pair_bind: Option<Box<GuardPairBindMeta>>,

    /// Optional precompiled indexed-collection method-dispatch loop descriptor.
    #[unsafe_ignore_trace]
    pub(crate) collection_loop: Option<Box<CollectionMethodLoop>>,

    /// Optional precompiled pure-integer micro-program for zero-frame execution.
    #[unsafe_ignore_trace]
    pub(crate) int_expr: Option<Box<super::int_expr::IntExprProgram>>,

    /// Optional precompiled unboxed numeric / `TypedArray` counted inner loops.
    #[unsafe_ignore_trace]
    pub(crate) numeric_loops: Option<Box<[super::numeric_loop::NumericLoop]>>,

    /// Optional precompiled unboxed integer / dense-array / string / `IntExpr` counted loops.
    #[unsafe_ignore_trace]
    pub(crate) int_loops: Option<Box<[super::int_loop::IntLoop]>>,

    /// Lazily compiled quickened OO register-IR program for hot OO loop/method execution.
    #[unsafe_ignore_trace]
    pub(crate) oo_ir: RefCell<Option<Option<std::rc::Rc<super::oo_ir::OoProgram>>>>,

    /// Optional precompiled unboxed float + object-array method program.
    #[unsafe_ignore_trace]
    pub(crate) prop_float: Option<Box<super::prop_float_ir::PropFloatProgram>>,

    /// Optional precompiled generic recursive `for..in` graph walker or ID-minter plan.
    #[unsafe_ignore_trace]
    pub(crate) graph_walk: Option<Box<super::graph_walk::GraphWalkMeta>>,

    /// Optional zero-frame simple property-initializing constructor pattern recognized at compile time.
    #[unsafe_ignore_trace]
    pub(crate) leaf_ctor: LeafCtorFastPath,

    /// `[[ThisMode]]`
    pub(crate) this_mode: ThisMode,

    /// Used for constructing a `MappedArguments` object.
    #[unsafe_ignore_trace]
    pub(crate) mapped_arguments_binding_indices: ThinVec<Option<u32>>,

    /// Bytecode
    #[unsafe_ignore_trace]
    pub(crate) bytecode: Bytecode,

    pub(crate) constants: ThinVec<Constant>,

    /// Locators for all bindings in the codeblock.
    #[unsafe_ignore_trace]
    pub(crate) bindings: Box<[BindingLocator]>,

    /// Exception [`Handler`]s.
    #[unsafe_ignore_trace]
    pub(crate) handlers: ThinVec<Handler>,

    /// inline caching
    pub(crate) ic: Box<[InlineCache]>,

    /// Bytecode to source code mapping.
    pub(crate) source_info: SourceInfo,

    pub(crate) global_lexs: Box<[u32]>,
    pub(crate) global_fns: Box<[GlobalFunctionBinding]>,
    pub(crate) global_vars: Box<[u32]>,

    // Used for identifying anonymous functions in compiled output and call frames.
    pub(crate) debug_id: u64,

    /// Pending AST and scope metadata for lazily compiled functions (`CodeBlockFlags::IS_LAZY`).
    #[unsafe_ignore_trace]
    pub(crate) lazy: RefCell<Option<Box<crate::bytecompiler::LazyFunctionData>>>,

    /// Cached compiled `CodeBlock` populated on first invocation of a lazy stub.
    pub(crate) compiled: GcRefCell<Option<Gc<CodeBlock>>>,

    /// GC external-memory accounting for bytecode, constants, inline caches, and lazy AST payloads.
    #[unsafe_ignore_trace]
    pub(crate) external_bytes: RefCell<ExternalBytes>,

    #[cfg(feature = "trace")]
    #[unsafe_ignore_trace]
    pub(crate) traced: Cell<bool>,
}

/// ---- `CodeBlock` public API ----
impl CodeBlock {
    /// Estimates the external heap bytes owned directly by this `CodeBlock`'s buffers.
    pub(crate) fn estimate_external_bytes(
        bytecode_len: usize,
        constants_len: usize,
        bindings_len: usize,
        handlers_len: usize,
        ic_len: usize,
        has_lazy: bool,
    ) -> usize {
        bytecode_len
            + constants_len * size_of::<Constant>()
            + bindings_len * size_of::<BindingLocator>()
            + handlers_len * size_of::<Handler>()
            + ic_len * size_of::<InlineCache>()
            + if has_lazy { 2048 } else { 0 }
    }

    /// Creates a new `CodeBlock`.
    #[must_use]
    pub fn new(name: JsString, length: u32, strict: bool) -> Self {
        let mut flags = CodeBlockFlags::empty();
        flags.set(CodeBlockFlags::STRICT, strict);
        Self {
            bytecode: Bytecode::default(),
            constants: ThinVec::default(),
            bindings: Box::default(),
            flags: Cell::new(flags),
            length,
            register_count: 0,
            simple_param_count: 0,
            simple_param_regs: [0; 8],
            leaf_fast_path: LeafFastPath::None,
            branch_affine: None,
            filter_push: None,
            guard_pair_bind: None,
            collection_loop: None,
            int_expr: None,
            numeric_loops: None,
            int_loops: None,
            oo_ir: RefCell::new(None),
            prop_float: None,
            graph_walk: None,
            leaf_ctor: LeafCtorFastPath::default(),
            this_mode: ThisMode::Global,
            mapped_arguments_binding_indices: ThinVec::new(),
            parameter_length: 0,
            handlers: ThinVec::default(),
            ic: Box::default(),
            source_info: SourceInfo::new(
                SourceMap::new(Box::default(), SourcePath::None),
                name,
                SpannedSourceText::new_empty(),
            ),
            global_lexs: Box::default(),
            global_fns: Box::default(),
            global_vars: Box::default(),
            debug_id: CodeBlock::get_next_codeblock_id(),
            lazy: RefCell::new(None),
            compiled: GcRefCell::new(None),
            external_bytes: RefCell::new(ExternalBytes::default()),
            #[cfg(feature = "trace")]
            traced: Cell::new(false),
        }
    }

    /// Returns `true` if this `CodeBlock` is an uncompiled lazy function stub.
    #[inline]
    pub(crate) fn is_lazy(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::IS_LAZY)
    }

    /// Compiles a lazy `CodeBlock` stub on first call (or returns its cached compilation).
    #[cold]
    pub(crate) fn compile_lazy(&self, interner: &mut boa_interner::Interner) -> Gc<Self> {
        if let Some(compiled) = self.compiled.borrow().as_ref() {
            return compiled.clone();
        }
        let data = self
            .lazy
            .borrow_mut()
            .take()
            .expect("lazy CodeBlock must carry LazyFunctionData before first compile");
        self.external_bytes.borrow_mut().set(0);
        let compile_with_interner =
            |data: crate::bytecompiler::LazyFunctionData, interner: &mut boa_interner::Interner| {
                match data.body {
                    crate::bytecompiler::LazyFunctionBody::Parsed {
                        body,
                        scopes,
                        contains_direct_eval,
                    } => data.compiler.compile(
                        &data.parameters,
                        &body,
                        data.variable_environment,
                        data.lexical_environment,
                        &scopes,
                        contains_direct_eval,
                        interner,
                    ),
                    crate::bytecompiler::LazyFunctionBody::Prescanned {
                        body_span,
                        outer_scope,
                    } => {
                        let linear_offset = body_span.start().pos();
                        let parsed_body = if let Some(ascii) =
                            data.compiler.spanned_source_text.ascii_at(body_span)
                        {
                            let mut parser = boa_parser::Parser::new_without_source(
                                boa_parser::Source::from_utf8_slice(ascii),
                                linear_offset,
                            );
                            if data.compiler.strict {
                                parser.set_strict();
                            }
                            parser
                                .parse_function_body(interner, false, false)
                                .expect("pre-scanned function body must be valid ECMAScript")
                        } else {
                            let utf16 = data
                                .compiler
                                .spanned_source_text
                                .code_points_at(body_span)
                                .expect("pre-scanned function body must have source text");
                            // Pre-scanned function bodies are validated as pure ASCII (`< 0x80`);
                            // pack into a fast byte slice so `UTF8SliceInput` ASCII fast paths
                            // and recursive pre-scanning apply even when the enclosing script
                            // contains non-ASCII characters elsewhere.
                            let mut stack_buf = [0u8; 4096];
                            let mut heap_buf = Vec::new();
                            let ascii_bytes: &[u8] = if utf16.len() <= stack_buf.len() {
                                for (dst, &cu) in stack_buf.iter_mut().zip(utf16.iter()) {
                                    #[allow(clippy::cast_possible_truncation)]
                                    {
                                        *dst = cu as u8;
                                    }
                                }
                                &stack_buf[..utf16.len()]
                            } else {
                                heap_buf.reserve(utf16.len());
                                for &cu in utf16.iter() {
                                    #[allow(clippy::cast_possible_truncation)]
                                    heap_buf.push(cu as u8);
                                }
                                &heap_buf
                            };
                            let mut parser = boa_parser::Parser::new_without_source(
                                boa_parser::Source::from_utf8_slice(ascii_bytes),
                                linear_offset,
                            );
                            if data.compiler.strict {
                                parser.set_strict();
                            }
                            parser
                                .parse_function_body(interner, false, false)
                                .expect("pre-scanned function body must be valid ECMAScript")
                        };
                        let dummy_pos = boa_ast::Position::new(1, 1);
                        let is_strict = data.compiler.strict || parsed_body.strict();
                        let mut decl = boa_ast::function::FunctionDeclaration::new(
                            boa_ast::expression::Identifier::new(
                                boa_interner::Sym::EMPTY_STRING,
                                boa_ast::Span::new(dummy_pos, dummy_pos),
                            ),
                            data.parameters,
                            parsed_body,
                            body_span,
                        );
                        decl.analyze_scope(is_strict, &outer_scope, interner)
                            .expect("pre-scanned function body scope analysis must succeed");
                        data.compiler.compile(
                            decl.parameters(),
                            decl.body(),
                            data.variable_environment,
                            data.lexical_environment,
                            decl.scopes(),
                            decl.contains_direct_eval(),
                            interner,
                        )
                    }
                }
            };

        let compiled = if let Some(shared_interner) = data.interner.clone() {
            let mut guard = shared_interner.borrow_mut();
            let script_interner = guard
                .as_mut()
                .expect("reusable script lazy interner must be populated after compilation");
            compile_with_interner(*data, script_interner)
        } else {
            compile_with_interner(*data, interner)
        };
        let preserved = self.flags.get()
            & (CodeBlockFlags::IS_CLASS_CONSTRUCTOR
                | CodeBlockFlags::IS_DERIVED_CONSTRUCTOR
                | CodeBlockFlags::IN_CLASS_FIELD_INITIALIZER);
        if !preserved.is_empty() {
            compiled.flags.set(compiled.flags.get() | preserved);
        }
        *self.compiled.borrow_mut() = Some(compiled.clone());
        compiled
    }

    /// Retrieves the name associated with this code block.
    #[must_use]
    pub fn name(&self) -> &JsString {
        self.source_info.function_name()
    }

    /// Retrieves the path of this code block.
    #[must_use]
    pub fn path(&self) -> &SourcePath {
        self.source_info.map().path()
    }

    /// Check if the function is traced.
    #[cfg(feature = "trace")]
    pub(crate) fn traceable(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::TRACEABLE)
    }
    /// Enable or disable instruction tracing to `stdout`.
    #[cfg(feature = "trace")]
    #[inline]
    pub fn set_traceable(&self, value: bool) {
        let mut flags = self.flags.get();
        flags.set(CodeBlockFlags::TRACEABLE, value);
        self.flags.set(flags);
    }

    /// Check if the function is a class constructor.
    pub(crate) fn is_class_constructor(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::IS_CLASS_CONSTRUCTOR)
    }

    /// Check if the function is in strict mode.
    pub(crate) fn strict(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::STRICT)
    }

    /// Indicates if the function is an expression and has a binding identifier.
    pub(crate) fn has_binding_identifier(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::HAS_BINDING_IDENTIFIER)
    }

    /// Does this function have the `[[ClassFieldInitializerName]]` internal slot set to non-empty value.
    pub(crate) fn in_class_field_initializer(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::IN_CLASS_FIELD_INITIALIZER)
    }

    /// Returns true if this function is a derived constructor.
    pub(crate) fn is_derived_constructor(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::IS_DERIVED_CONSTRUCTOR)
    }

    /// Returns true if this function an async function.
    pub(crate) fn is_async(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::IS_ASYNC)
    }

    /// Returns true if this function an generator function.
    pub(crate) fn is_generator(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::IS_GENERATOR)
    }

    /// Returns true if this function a async generator function.
    pub(crate) fn is_async_generator(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::IS_ASYNC | CodeBlockFlags::IS_GENERATOR)
    }

    /// Returns true if this function an async function.
    pub(crate) fn is_ordinary(&self) -> bool {
        !self.is_async() && !self.is_generator()
    }

    /// Returns true if this function has the `"prototype"` property when function object is created.
    pub(crate) fn has_prototype_property(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::HAS_PROTOTYPE_PROPERTY)
    }

    /// Returns true if this function requires a function scope.
    pub(crate) fn has_function_scope(&self) -> bool {
        self.flags.get().has_function_scope()
    }

    /// Find exception [`Handler`] in the code block given the current program counter (`pc`).
    #[inline]
    pub(crate) fn find_handler(&self, pc: u32) -> Option<(usize, &Handler)> {
        self.handlers
            .iter()
            .enumerate()
            .rev()
            .find(|(_, handler)| handler.contains(pc))
    }

    /// Get the [`JsString`] constant from the [`CodeBlock`].
    ///
    /// # Panics
    ///
    /// If the type of the [`Constant`] is not [`Constant::String`].
    /// Or `index` is greater or equal to length of `constants`.
    pub(crate) fn constant_string(&self, index: usize) -> JsString {
        if let Some(Constant::String(value)) = self.constants.get(index) {
            return value.clone();
        }

        panic!("expected string constant at index {index}")
    }

    /// Get the function ([`Gc<CodeBlock>`]) constant from the [`CodeBlock`].
    ///
    /// # Panics
    ///
    /// If the type of the [`Constant`] is not [`Constant::Function`].
    /// Or `index` is greater or equal to length of `constants`.
    pub(crate) fn constant_function(&self, index: usize) -> Gc<Self> {
        if let Some(Constant::Function(value)) = self.constants.get(index) {
            return value.clone();
        }

        panic!("expected function constant at index {index}")
    }

    /// Get the [`Scope`] constant from the [`CodeBlock`].
    ///
    /// # Panics
    ///
    /// If the type of the [`Constant`] is not [`Constant::Scope`].
    /// Or `index` is greater or equal to length of `constants`.
    pub(crate) fn constant_scope(&self, index: usize) -> Scope {
        if let Some(Constant::Scope(value)) = self.constants.get(index) {
            return value.clone();
        }

        panic!("expected scope constant at index {index}")
    }

    pub(crate) fn source_info(&self) -> &SourceInfo {
        &self.source_info
    }

    pub(crate) fn get_next_codeblock_id() -> u64 {
        thread_local! {
            static CODEBLOCK_ID_COUNTER: Cell<u64> = const { Cell::new(0) };
        }

        CODEBLOCK_ID_COUNTER.with(|c| {
            let id = c.get();
            c.set(id + 1);
            id
        })
    }
}

/// ---- `CodeBlock` private API ----
impl CodeBlock {
    /// Get the operands after the `Opcode` pointed to by `pc` as a `String`.
    /// Modifies the `pc` to point to the next instruction.
    ///
    /// Returns an empty `String` if no operands are present.
    pub(crate) fn instruction_operands(&self, instruction: &Instruction) -> String {
        match instruction {
            Instruction::SetRegisterFromAccumulator { dst }
            | Instruction::PopIntoRegister { dst }
            | Instruction::StoreZero { dst }
            | Instruction::StoreOne { dst }
            | Instruction::StoreNan { dst }
            | Instruction::StorePositiveInfinity { dst }
            | Instruction::StoreNegativeInfinity { dst }
            | Instruction::StoreNull { dst }
            | Instruction::StoreTrue { dst }
            | Instruction::StoreFalse { dst }
            | Instruction::StoreUndefined { dst }
            | Instruction::Exception { dst }
            | Instruction::This { dst }
            | Instruction::NewTarget { dst }
            | Instruction::ImportMeta { dst }
            | Instruction::CreateMappedArgumentsObject { dst }
            | Instruction::CreateUnmappedArgumentsObject { dst }
            | Instruction::RestParameterInit { dst }
            | Instruction::StoreNewArray { dst } => format!("dst:{dst}"),
            Instruction::Add { lhs, rhs, dst }
            | Instruction::Sub { lhs, rhs, dst }
            | Instruction::Div { lhs, rhs, dst }
            | Instruction::Mul { lhs, rhs, dst }
            | Instruction::Mod { lhs, rhs, dst }
            | Instruction::Pow { lhs, rhs, dst }
            | Instruction::ShiftRight { lhs, rhs, dst }
            | Instruction::ShiftLeft { lhs, rhs, dst }
            | Instruction::UnsignedShiftRight { lhs, rhs, dst }
            | Instruction::BitOr { lhs, rhs, dst }
            | Instruction::BitAnd { lhs, rhs, dst }
            | Instruction::BitXor { lhs, rhs, dst }
            | Instruction::In { lhs, rhs, dst }
            | Instruction::Eq { lhs, rhs, dst }
            | Instruction::StrictEq { lhs, rhs, dst }
            | Instruction::NotEq { lhs, rhs, dst }
            | Instruction::StrictNotEq { lhs, rhs, dst }
            | Instruction::GreaterThan { lhs, rhs, dst }
            | Instruction::GreaterThanOrEq { lhs, rhs, dst }
            | Instruction::LessThan { lhs, rhs, dst }
            | Instruction::LessThanOrEq { lhs, rhs, dst }
            | Instruction::InstanceOf { lhs, rhs, dst } => {
                format!("lhs:{lhs}, rhs:{rhs}, dst:{dst}")
            }
            Instruction::AddMul { dst, acc, a, b } | Instruction::SubMul { dst, acc, a, b } => {
                format!("dst:{dst}, acc:{acc}, a:{a}, b:{b}")
            }
            Instruction::MulAdd { dst, a, b, c } => {
                format!("dst:{dst}, a:{a}, b:{b}, c:{c}")
            }
            Instruction::AddImm { dst, lhs, rhs } | Instruction::BitAndImm { dst, lhs, rhs } => {
                format!("dst:{dst}, lhs:{lhs}, rhs:{rhs}")
            }
            Instruction::ShiftRightImm { dst, lhs, rhs }
            | Instruction::ShiftLeftImm { dst, lhs, rhs } => {
                format!("dst:{dst}, lhs:{lhs}, rhs:{rhs}")
            }
            Instruction::InPrivate { dst, index, rhs } => {
                format!("rhs:{rhs}, index:{index}, dst:{dst}")
            }
            Instruction::Inc { src, dst }
            | Instruction::Dec { src, dst }
            | Instruction::Move { src, dst }
            | Instruction::MoveTake { src, dst }
            | Instruction::ToPropertyKey { src, dst } => {
                format!("src:{src}, dst:{dst}")
            }
            Instruction::SetFunctionName {
                function,
                name,
                prefix,
            } => {
                format!(
                    "function:{function}, name:{name}, prefix:{}",
                    match u32::from(*prefix) {
                        0 => "prefix:",
                        1 => "prefix: get",
                        2 => "prefix: set",
                        _ => unreachable!(),
                    }
                )
            }
            Instruction::StoreInt8 { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreInt16 { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreInt32 { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreFloat { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreDouble { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreLiteral { index, dst }
            | Instruction::ThisForObjectEnvironmentName { index, dst }
            | Instruction::GetFunction { index, dst }
            | Instruction::GetArgument { index, dst } => {
                format!("index:{index}, dst:{dst}")
            }
            Instruction::ThrowNewTypeError { message }
            | Instruction::ThrowNewReferenceError { message } => format!("message:{message}"),
            Instruction::StoreRegexp {
                pattern_index,
                flags_index,
                dst,
            } => {
                format!("pattern:{pattern_index}, flags:{flags_index}, dst:{dst}")
            }
            Instruction::Jump { address } => format!("address:{address}"),
            Instruction::JumpIfTrue { address, value }
            | Instruction::JumpIfFalse { address, value }
            | Instruction::JumpIfNotUndefined { address, value }
            | Instruction::JumpIfNullOrUndefined { address, value }
            | Instruction::JumpIfLooseNull { address, value }
            | Instruction::JumpIfNotLooseNull { address, value }
            | Instruction::LogicalAnd { address, value }
            | Instruction::LogicalOr { address, value }
            | Instruction::Coalesce { address, value } => {
                format!("value:{value}, address:{address}")
            }
            Instruction::JumpIfThisPropLooseNull { address, ic_index }
            | Instruction::JumpIfThisPropNotLooseNull { address, ic_index } => {
                format!("ic:{ic_index}, address:{address}")
            }
            Instruction::JumpIfThisPropNotLooseEqGlobal {
                address,
                this_ic,
                bind_index,
                global_ic,
            } => {
                format!(
                    "this_ic:{this_ic}, bind:{bind_index}, global_ic:{global_ic}, address:{address}"
                )
            }
            Instruction::JumpIfNotLessThan { address, lhs, rhs }
            | Instruction::JumpIfNotLessThanOrEqual { address, lhs, rhs }
            | Instruction::JumpIfNotGreaterThan { address, lhs, rhs }
            | Instruction::JumpIfNotGreaterThanOrEqual { address, lhs, rhs }
            | Instruction::JumpIfNotLooseEq { address, lhs, rhs }
            | Instruction::JumpIfLooseEq { address, lhs, rhs }
            | Instruction::JumpIfNotEqual { address, lhs, rhs } => {
                format!("lhs:{lhs}, rhs:{rhs}, address:{address}")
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
            } => {
                format!("counter:{counter}, limit:{limit}, address:{address}")
            }
            Instruction::LoopIncJumpIfLtBinding {
                address,
                counter,
                limit_binding,
            }
            | Instruction::LoopIncJumpIfLeBinding {
                address,
                counter,
                limit_binding,
            } => {
                let index = usize::from(*limit_binding);
                format!(
                    "counter:{counter}, binding:{index:04}:'{}', address:{address}",
                    self.bindings[index].name().to_std_string_escaped()
                )
            }
            Instruction::AddAssignBinding { binding_index, rhs }
            | Instruction::SubAssignBinding { binding_index, rhs } => {
                let index = usize::from(*binding_index);
                format!(
                    "binding:{index:04}:'{}', rhs:{rhs}",
                    self.bindings[index].name().to_std_string_escaped()
                )
            }
            Instruction::LoopAddAssignBindingIncLt {
                address,
                binding_index,
                counter,
                limit,
            } => {
                let index = usize::from(*binding_index);
                format!(
                    "binding:{index:04}:'{}', counter:{counter}, limit:{limit}, address:{address}",
                    self.bindings[index].name().to_std_string_escaped()
                )
            }
            Instruction::LoopAddAssignLocalIncLt {
                address,
                acc,
                counter,
                limit,
            } => {
                format!("acc:{acc}, counter:{counter}, limit:{limit}, address:{address}")
            }
            Instruction::ReturnValue { src } => format!("src:{src}"),
            Instruction::Case {
                address,
                value,
                condition,
            } => {
                format!("value:{value}, condition:{condition}, address:{address}")
            }
            Instruction::CallEval {
                argument_count,
                scope_index,
            } => {
                format!("argument_count:{argument_count}, scope_index:{scope_index}")
            }
            Instruction::CallEvalSpread { scope_index }
            | Instruction::PushScope { scope_index } => {
                format!("scope_index:{scope_index}")
            }
            Instruction::Call { argument_count }
            | Instruction::New { argument_count }
            | Instruction::SuperCall { argument_count } => {
                format!("argument_count:{argument_count}")
            }
            Instruction::DefVar { binding_index }
            | Instruction::DefEvalVar { binding_index }
            | Instruction::GetLocator { binding_index } => format!("binding_index:{binding_index}"),
            Instruction::DefInitVar { src, binding_index }
            | Instruction::PutLexicalValue { src, binding_index }
            | Instruction::SetName { src, binding_index }
            | Instruction::SetNameTake { src, binding_index } => {
                format!("src:{src}, binding_index:{binding_index}")
            }
            Instruction::GetName { dst, binding_index }
            | Instruction::GetNameAndLocator { dst, binding_index }
            | Instruction::GetNameOrUndefined { dst, binding_index }
            | Instruction::DeleteName { dst, binding_index } => {
                format!("dst:{dst}, binding_index:{binding_index}")
            }
            Instruction::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } => {
                format!("dst:{dst}, binding_index:{binding_index}, ic_index:{ic_index}")
            }
            Instruction::DefineOwnPropertyByName {
                object,
                value,
                name_index,
            }
            | Instruction::SetPropertyGetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::SetPropertySetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefinePrivateField {
                object,
                value,
                name_index,
            }
            | Instruction::SetPrivateMethod {
                object,
                value,
                name_index,
            }
            | Instruction::SetPrivateSetter {
                object,
                value,
                name_index,
            }
            | Instruction::SetPrivateGetter {
                object,
                value,
                name_index,
            }
            | Instruction::PushClassPrivateGetter {
                object,
                value,
                name_index,
            }
            | Instruction::PushClassPrivateSetter {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassStaticMethodByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassMethodByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassStaticGetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassGetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassStaticSetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassSetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::SetPrivateField {
                object,
                value,
                name_index,
            }
            | Instruction::PushClassFieldPrivate {
                object,
                value,
                name_index,
            } => {
                format!("object:{object}, value:{value}, name_index:{name_index}")
            }
            Instruction::GetPrivateField {
                dst,
                object,
                name_index,
            } => {
                format!("dst:{dst}, object:{object}, name_index:{name_index}")
            }
            Instruction::PushClassPrivateMethod {
                object,
                proto,
                value,
                name_index,
            } => {
                format!("object:{object}, proto:{proto}, value:{value}, name_index:{name_index}")
            }
            Instruction::ThrowMutateImmutable { index } => {
                format!("index:{index}")
            }
            Instruction::DeletePropertyByName { object, name_index }
            | Instruction::GetMethod { object, name_index } => {
                format!("object:{object}, name_index:{name_index}")
            }
            Instruction::GetLengthProperty {
                dst,
                value,
                ic_index,
            }
            | Instruction::GetPropertyByName {
                dst,
                value,
                ic_index,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, value:{value}, ic:{ic}")
            }
            Instruction::PushMethodByName { value, ic_index } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("value:{value}, ic:{ic}")
            }
            Instruction::PushGlobalFunc {
                binding_index,
                ic_index,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("binding:{binding_index}, ic:{ic}")
            }
            Instruction::GetThisPropertyByName { dst, ic_index } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, ic:{ic}")
            }
            Instruction::SetThisPropertyByName { value, ic_index }
            | Instruction::SetThisPropertyByNameTake { value, ic_index } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("value:{value}, ic:{ic}")
            }
            Instruction::PushThisMethodByName { ic_index } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("ic:{ic}")
            }
            Instruction::ToInt32 { dst, src } => {
                format!("dst:{dst}, src:{src}")
            }
            Instruction::CallMethod0 {
                dst,
                object,
                ic_index,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, object:{object}, ic:{ic}")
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
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, object:{object}, ic:{ic}, arg:{arg}")
            }
            Instruction::CallMethod2 {
                dst,
                object,
                ic_index,
                arg0,
                arg1,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, object:{object}, ic:{ic}, arg0:{arg0}, arg1:{arg1}")
            }
            Instruction::CallThisMethod0 { dst, ic_index } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, ic:{ic}")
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
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, ic:{ic}, arg0:{arg0}")
            }
            Instruction::CallThisMethod2 {
                dst,
                ic_index,
                arg0,
                arg1,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, ic:{ic}, arg0:{arg0}, arg1:{arg1}")
            }
            Instruction::CallThisPropMethod0 {
                dst,
                prop_ic,
                method_ic,
            } => {
                let p_ic = &self.ic[u32::from(*prop_ic) as usize];
                let m_ic = &self.ic[u32::from(*method_ic) as usize];
                format!("dst:{dst}, prop_ic:{p_ic}, method_ic:{m_ic}")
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
                let p_ic = &self.ic[u32::from(*prop_ic) as usize];
                let m_ic = &self.ic[u32::from(*method_ic) as usize];
                format!("dst:{dst}, prop_ic:{p_ic}, method_ic:{m_ic}, arg0:{arg0}")
            }
            Instruction::UpdateThisPropI8 { ic_index, delta } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("ic:{ic}, delta:{delta}")
            }
            Instruction::GetThisProperty2 {
                dst,
                prop_ic1,
                prop_ic2,
            } => {
                let ic1 = &self.ic[u32::from(*prop_ic1) as usize];
                let ic2 = &self.ic[u32::from(*prop_ic2) as usize];
                format!("dst:{dst}, prop_ic1:{ic1}, prop_ic2:{ic2}")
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
            } => {
                format!(
                    "kind:{kind}, dst:{dst}, obj1:{obj1}, ic1:{ic1}, obj2:{obj2}, ic2:{ic2}, a:{a}, b:{b}"
                )
            }
            Instruction::GetPropertyByNameWithThis {
                dst,
                receiver,
                value,
                ic_index,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, receiver:{receiver}, value:{value}, ic:{ic}")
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
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("object:{object}, value:{value}, ic:{ic}")
            }
            Instruction::SetPropertyByNameWithThis {
                value,
                receiver,
                object,
                ic_index,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("object:{object}, receiver:{receiver}, value:{value}, ic:{ic}")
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
                format!("dst:{dst}, object:{object}, receiver:{receiver}, key:{key}")
            }
            Instruction::IncGetByVal { dst, key, object } => {
                format!("dst:{dst}, object:{object}, key:{key}")
            }
            Instruction::GetByValImm {
                dst,
                key,
                object,
                offset,
                is_sub,
            } => {
                let op = if *is_sub != 0 { '-' } else { '+' };
                format!("dst:{dst}, object:{object}, key:{key} {op} {offset}")
            }
            Instruction::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
            } => {
                format!("object:{object}, receiver:{receiver}, key:{key}, value:{value}")
            }
            Instruction::DefineOwnPropertyByValue { value, key, object }
            | Instruction::DefineClassStaticMethodByValue { value, key, object }
            | Instruction::DefineClassMethodByValue { value, key, object }
            | Instruction::SetPropertyGetterByValue { value, key, object }
            | Instruction::DefineClassStaticGetterByValue { value, key, object }
            | Instruction::DefineClassGetterByValue { value, key, object }
            | Instruction::SetPropertySetterByValue { value, key, object }
            | Instruction::DefineClassStaticSetterByValue { value, key, object }
            | Instruction::DefineClassSetterByValue { value, key, object } => {
                format!("object:{object}, key:{key}, value:{value}")
            }
            Instruction::DeletePropertyByValue { key, object } => {
                format!("object:{object}, key:{key}")
            }
            Instruction::CreateIteratorResult { value, done } => {
                format!("value:{value}, done:{done}")
            }
            Instruction::StoreClassPrototype {
                dst,
                class,
                superclass,
            } => {
                format!("dst:{dst}, class:{class}, superclass:{superclass}")
            }
            Instruction::SetClassPrototype {
                dst,
                prototype,
                class,
            } => {
                format!("dst:{dst}, prototype:{prototype}, class:{class}")
            }
            Instruction::SetHomeObject { function, home } => {
                format!("function:{function}, home:{home}")
            }
            Instruction::GetHomeObject { function } => {
                format!("function:{function}")
            }
            Instruction::SetPrototype { object, prototype } => {
                format!("object:{object}, prototype:{prototype}")
            }
            Instruction::GetPrototype { object } => {
                format!("object:{object}")
            }
            Instruction::PushValueToArray { value, array } => {
                format!("value:{value}, array:{array}")
            }
            Instruction::CreateDisposeScope { dst }
            | Instruction::CreateAsyncDisposeScope { dst } => format!("dst:{dst}"),
            Instruction::AddDisposableResource { scope, value }
            | Instruction::AddAsyncDisposableResource { scope, value } => {
                format!("scope:{scope}, value:{value}")
            }
            Instruction::DisposeResources {
                scope,
                has_error,
                error,
            } => format!("scope:{scope}, has_error:{has_error}, error:{error}"),
            Instruction::AsyncDisposeResources {
                scope,
                has_error,
                error,
                dst,
            } => format!("scope:{scope}, has_error:{has_error}, error:{error}, dst:{dst}"),
            Instruction::PushElisionToArray { array }
            | Instruction::PushIteratorToArray { array } => {
                format!("array:{array}")
            }
            Instruction::TypeOf { value }
            | Instruction::LogicalNot { value }
            | Instruction::Pos { value }
            | Instruction::Neg { value }
            | Instruction::IsObject { value }
            | Instruction::BindThisValue { value }
            | Instruction::BitNot { value } => {
                format!("value:{value}")
            }
            Instruction::ImportCall {
                specifier,
                options,
                phase,
            } => {
                let phase_str = match u32::from(*phase) {
                    0 => "evaluation",
                    1 => "defer",
                    2 => "source",
                    _ => "unknown",
                };
                format!("specifier:{specifier}, options:{options}, phase:{phase_str}")
            }
            Instruction::PushClassField {
                object,
                name,
                value,
                is_anonymous_function,
            } => {
                format!(
                    "object:{object}, value:{value}, name:{name}, is_anonymous_function:{is_anonymous_function}"
                )
            }
            Instruction::MaybeException {
                has_exception,
                exception,
            } => {
                format!("has_exception:{has_exception}, exception:{exception}")
            }
            Instruction::SetAccumulator { src }
            | Instruction::SetAccumulatorTake { src }
            | Instruction::PushFromRegister { src }
            | Instruction::PushFromRegisterTake { src }
            | Instruction::Throw { src }
            | Instruction::SetNameByLocator { src }
            | Instruction::PushObjectEnvironment { src }
            | Instruction::CreateForInIterator { src }
            | Instruction::GetIterator { src }
            | Instruction::GetAsyncIterator { src }
            | Instruction::ValueNotNullOrUndefined { src }
            | Instruction::GeneratorYield { src }
            | Instruction::AsyncGeneratorYield { src }
            | Instruction::Await { src } => {
                format!("src:{src}")
            }
            Instruction::IteratorPush { iterator, next }
            | Instruction::IteratorPop { iterator, next } => {
                format!("iterator:{iterator}, next:{next}")
            }
            Instruction::IteratorUpdateResult { result } => {
                format!("result:{result}")
            }
            Instruction::IteratorDone { dst }
            | Instruction::IteratorValue { dst }
            | Instruction::IteratorResult { dst }
            | Instruction::IteratorToArray { dst }
            | Instruction::IteratorStackEmpty { dst }
            | Instruction::StoreEmptyObject { dst } => {
                format!("dst:{dst}")
            }
            Instruction::IteratorFinishAsyncNext { resume_kind, value } => {
                format!("resume_kind:{resume_kind}, value:{value}")
            }
            Instruction::IteratorReturn { value, called } => {
                format!("value:{value}, called:{called}")
            }
            Instruction::PushPrivateEnvironment {
                class,
                name_indices,
            } => {
                format!("class:{class}, names:{name_indices:?}")
            }
            Instruction::TemplateLookup { address, site, dst } => {
                format!("address:{address}, site:{site}, dst:{dst}")
            }
            Instruction::JumpTable { index, addresses } => {
                format!(
                    "index:{index}, jump_table:({})",
                    addresses.iter().format(", ")
                )
            }
            Instruction::ConcatToString { dst, values } => {
                format!("dst:{dst}, values:{values:?}")
            }
            Instruction::CopyDataProperties {
                object,
                source,
                excluded_keys,
            } => {
                format!("object:{object}, source:{source}, excluded_keys:{excluded_keys:?}")
            }
            Instruction::TemplateCreate { site, dst, values } => {
                format!("site:{site}, dst:{dst}, values:{values:?}")
            }
            Instruction::GetFunctionObject { function_object } => {
                format!("function_object:{function_object}")
            }
            Instruction::Pop
            | Instruction::DeleteSuperThrow
            | Instruction::ReThrow
            | Instruction::CheckReturn
            | Instruction::Return
            | Instruction::AsyncGeneratorClose
            | Instruction::CreatePromiseCapability
            | Instruction::PopEnvironment
            | Instruction::IncrementLoopIteration
            | Instruction::IteratorNext
            | Instruction::SuperCallDerived
            | Instruction::CallSpread
            | Instruction::NewSpread
            | Instruction::SuperCallSpread
            | Instruction::PopPrivateEnvironment
            | Instruction::Generator
            | Instruction::AsyncGenerator => String::new(),
        }
    }
}

impl Display for CodeBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = self.name();
        writeln!(
            f,
            "{:-^80}",
            format!(
                " Compiled Output: {} ",
                if name.is_empty() {
                    format!("[anon#{}]", self.debug_id)
                } else {
                    format!("'{}'", name.to_std_string_escaped())
                }
            ),
        )?;
        writeln!(
            f,
            "Location     Handler      Opcode                            Operands"
        )?;
        let mut iterator = InstructionIterator::new(&self.bytecode);
        while let Some((instruction_start_pc, opcode, instruction)) = iterator.next() {
            let opcode = opcode.as_str();
            let operands = self.instruction_operands(&instruction);
            let pc = iterator.pc();
            let handler = if let Some((i, handler)) = self.find_handler(instruction_start_pc as u32)
            {
                let border_char = if instruction_start_pc as u32 == u32::from(handler.start) {
                    '>'
                } else if pc as u32 == u32::from(handler.end) {
                    '<'
                } else {
                    ' '
                };
                format!("{border_char}{i:2}: {}", handler.handler())
            } else {
                "           ".to_string()
            };
            writeln!(
                f,
                "  {instruction_start_pc:>06x}    {handler}     {opcode:<32}  {operands}",
            )?;
        }
        writeln!(
            f,
            "\nRegister Count: {}, Flags: {:?}",
            self.register_count,
            self.flags.get()
        )?;
        f.write_str("Constants:")?;
        if self.constants.is_empty() {
            f.write_str(" <empty>\n")?;
        } else {
            f.write_char('\n')?;
            for (i, value) in self.constants.iter().enumerate() {
                write!(f, "    {i:04}: ")?;
                match value {
                    Constant::String(v) => {
                        writeln!(
                            f,
                            "[STRING] \"{}\"",
                            v.to_std_string_escaped().escape_debug()
                        )?;
                    }
                    Constant::BigInt(v) => writeln!(f, "[BIGINT] {v}n")?,
                    Constant::Function(code) => writeln!(
                        f,
                        "[FUNCTION] name: '{}' (length: {})",
                        code.name().to_std_string_escaped(),
                        code.length
                    )?,
                    Constant::Scope(v) => {
                        writeln!(
                            f,
                            "[SCOPE] index: {}, bindings: {}",
                            v.scope_index(),
                            v.num_bindings()
                        )?;
                    }
                }
            }
        }
        f.write_str("Bindings:")?;
        if self.bindings.is_empty() {
            f.write_str(" <empty>\n")?;
        } else {
            f.write_char('\n')?;
            for (i, binding_locator) in self.bindings.iter().enumerate() {
                writeln!(
                    f,
                    "    {i:04}: {}, scope: {:?}",
                    binding_locator.name().to_std_string_escaped(),
                    binding_locator.scope()
                )?;
            }
        }
        f.write_str("Handlers:")?;
        if self.handlers.is_empty() {
            f.write_str(" <empty>\n")?;
        } else {
            f.write_char('\n')?;
            for (i, handler) in self.handlers.iter().enumerate() {
                writeln!(
                    f,
                    "    {i:04}: Range: [{:04}, {:04}): Handler: {:04}, Environment: {:02}",
                    handler.start,
                    handler.end,
                    handler.handler(),
                    handler.environment_count,
                )?;
            }
        }
        f.write_str("Source Map:")?;
        if self.source_info().map().entries().is_empty() {
            f.write_str(" <empty>\n")?;
        } else {
            f.write_char('\n')?;

            let bytecode_len = self.bytecode.bytes.len() as u32;
            for (i, handler) in self.source_info().map().entries().windows(2).enumerate() {
                let current = handler[0];
                let next = handler.get(1);

                write!(
                    f,
                    "    {i:04}: {:?}: ",
                    current.pc..next.map_or(bytecode_len, |entry| entry.pc),
                )?;

                if let Some(position) = current.position {
                    writeln!(
                        f,
                        "({}, {})",
                        position.line_number(),
                        position.column_number()
                    )?;
                } else {
                    f.write_str("unknown")?;
                }
            }
        }
        Ok(())
    }
}

/// Creates a new function object.
///
/// This is used in cases that the prototype is not known if it's [`None`] or [`Some`].
///
/// If the prototype given is [`None`] it will use [`create_function_object_fast`]. Otherwise
/// it will construct the function from template objects that have all the fields except the
/// prototype, and will perform a prototype transition change to set the prototype.
///
/// This is slower than direct object template construction that is done in [`create_function_object_fast`].
pub(crate) fn create_function_object(
    code: Gc<CodeBlock>,
    prototype: JsObject,
    context: &mut Context,
) -> JsObject {
    let name: JsValue = code.name().clone().into();
    let length: JsValue = code.length.into();

    let script_or_module = context.get_active_script_or_module();

    let is_async = code.is_async();
    let is_generator = code.is_generator();
    let function = OrdinaryFunction::new(
        code,
        context.vm.frame().environments.snapshot_for_closure(),
        script_or_module,
        context.realm().clone(),
    );

    let templates = context.intrinsics().templates();

    let (mut template, storage, constructor_prototype) = if is_generator {
        let prototype = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            if is_async {
                context.intrinsics().objects().async_generator()
            } else {
                context.intrinsics().objects().generator()
            },
            OrdinaryObject,
        );

        (
            templates.function_with_prototype_without_proto().clone(),
            vec![length, name, prototype.into()],
            None,
        )
    } else if is_async {
        (
            templates.function_without_proto().clone(),
            vec![length, name],
            None,
        )
    } else {
        let constructor_prototype = templates
            .function_prototype()
            .create(OrdinaryObject, vec![JsValue::undefined()]);

        let template = templates.function_with_prototype_without_proto();

        (
            template.clone(),
            vec![length, name, constructor_prototype.clone().into()],
            Some(constructor_prototype),
        )
    };

    template.set_prototype(prototype);

    let constructor = template.create(function, storage);

    if let Some(constructor_prototype) = &constructor_prototype {
        constructor_prototype.borrow_mut().properties_mut().storage[0] = constructor.clone().into();
    }
    constructor
}

/// Creates a new function object.
///
/// This is preferred over [`create_function_object`] if prototype is [`None`],
/// because it constructs the function from a pre-initialized object template,
/// with all the properties and prototype set.
pub(crate) fn create_function_object_fast(code: Gc<CodeBlock>, context: &mut Context) -> JsObject {
    let environments = context.vm.frame().environments.snapshot_for_closure();
    let script_or_module = context.get_active_script_or_module();
    create_function_object_fast_with_env(code, environments, script_or_module, context)
}

/// Variant of [`create_function_object_fast`] taking pre-snapshotted `environments` and
/// `script_or_module` so batch global function instantiation avoids re-snapshotting per function.
pub(crate) fn create_function_object_fast_with_env(
    code: Gc<CodeBlock>,
    environments: crate::environments::EnvironmentStack,
    script_or_module: Option<crate::vm::ActiveRunnable>,
    context: &mut Context,
) -> JsObject {
    let name: JsValue = code.name().clone().into();
    let length: JsValue = code.length.into();

    let is_async = code.is_async();
    let is_generator = code.is_generator();
    let has_prototype_property = code.has_prototype_property();
    let is_class_constructor = code.is_class_constructor();
    let function = OrdinaryFunction::new(
        code,
        environments,
        script_or_module,
        context.realm().clone(),
    );

    if is_generator {
        let prototype = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            if is_async {
                context.intrinsics().objects().async_generator()
            } else {
                context.intrinsics().objects().generator()
            },
            OrdinaryObject,
        );
        let template = if is_async {
            context.intrinsics().templates().async_generator_function()
        } else {
            context.intrinsics().templates().generator_function()
        };

        template.create(function, [length, name, prototype.into()])
    } else if is_async {
        context
            .intrinsics()
            .templates()
            .async_function()
            .create(function, [length, name])
    } else if !has_prototype_property {
        context
            .intrinsics()
            .templates()
            .function()
            .create(function, [length, name])
    } else if is_class_constructor {
        // Class constructors keep eager `CONSTRUCTOR_METHODS` so `cached_instance_shape`
        // takes the ordinary `__get__` fast path.
        let prototype = context
            .intrinsics()
            .templates()
            .function_prototype()
            .create(OrdinaryObject, [JsValue::undefined()]);

        let constructor = context
            .intrinsics()
            .templates()
            .function_with_prototype()
            .create(function, [length, name, prototype.clone().into()]);

        prototype.borrow_mut().properties_mut().storage[0] = constructor.clone().into();

        constructor
    } else {
        // Defer `.prototype` object creation until the `prototype` property is actually
        // observed or the function is constructed (`new f()`), avoiding an extra `JsObject`
        // allocation for every uncalled function declaration.
        let function = function.with_lazy_prototype();
        context
            .intrinsics()
            .templates()
            .function()
            .create(function, [length, name])
    }
}
