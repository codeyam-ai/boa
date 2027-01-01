//! Boa's ECMAScript Virtual Machine
//!
//! The Virtual Machine (VM) handles generating instructions, then executing them.
//! This module will provide an instruction set for the AST to use, various traits,
//! plus an interpreter to execute those instructions

use crate::{
    Context, JsError, JsExpect, JsNativeError, JsObject, JsResult, JsString, JsValue, Module,
    builtins::promise::{PromiseCapability, ResolvingFunctions},
    environments::EnvironmentStack,
    error::RuntimeLimitError,
    object::JsFunction,
    realm::Realm,
    script::Script,
    vm::opcode::{OPCODE_HANDLERS, OPCODE_HANDLERS_BUDGET},
    vm::shadow_stack::ErrorStack,
};
use boa_gc::{Finalize, Gc, Trace, custom_trace};
use shadow_stack::ShadowStack;
use std::{future::Future, ops::ControlFlow, path::Path, pin::Pin, task};

#[cfg(feature = "trace")]
use crate::sys::time::Instant;

#[allow(unused_imports)]
pub(crate) use opcode::{Instruction, InstructionIterator, Opcode};

pub(crate) use {
    call_frame::CallFrameFlags,
    code_block::{
        BranchThisPropAffine, CodeBlockFlags, CollectionMethodLoop, Constant,
        FilterObjCollectionPush, Handler, LeafCtorArg, LeafCtorFastPath, LeafFastPath,
        create_function_object, create_function_object_fast,
    },
    completion_record::CompletionRecord,
    inline_cache::InlineCache,
};

pub use runtime_limits::RuntimeLimits;
pub use {
    call_frame::{CallFrame, GeneratorResumeKind},
    code_block::CodeBlock,
    source_info::{NativeSourceInfo, SourcePath},
};

pub(crate) use code_block::{GlobalFunctionBinding, create_function_object_fast_with_env};

mod call_frame;
mod code_block;
pub(crate) mod collection_loop;
mod completion_record;
pub(crate) mod graph_walk;
pub(crate) mod inline_cache;
pub(crate) mod int_expr;
pub(crate) mod int_loop;
pub(crate) mod numeric_loop;
mod runtime_limits;

pub(crate) mod opcode;
pub(crate) mod shadow_stack;
pub(crate) mod source_info;

#[cfg(feature = "flowgraph")]
pub mod flowgraph;

#[cfg(test)]
mod tests;

pub(crate) const FOR_IN_KEYS_CACHE_SIZE: usize = 2048;

/// Number of slots in the direct-mapped `new RegExp(pattern, flags)` compilation cache.
pub(crate) const REGEXP_CACHE_SIZE: usize = 1024;

/// Number of slots in the direct-mapped epoch-keyed shape->id_slot cache for `ForInGraphWalk`.
pub(crate) const GRAPH_WALK_ID_CACHE_SIZE: usize = 512;

/// Single-entry direct-mapped cache for `(shape_addr, key_bits) -> (slot_index, attrs)`
/// populated by `FastForIn` and `GetPropertyByValue` / `hasOwnProperty` so repeated
/// dynamic string-key accesses on the same `(object, key)` skip `SharedShape::lookup`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PropKeyCacheEntry {
    pub(crate) epoch: u64,
    pub(crate) shape_addr: usize,
    #[cfg(not(feature = "jsvalue-enum"))]
    pub(crate) key_bits: crate::value::RawJsValueBits,
    pub(crate) slot_index: u32,
    pub(crate) attrs: crate::object::shape::slot::SlotAttributes,
    /// `true` when `FastForIn` verified the object has no own `"hasOwnProperty"` and its
    /// prototype chain delegates directly to `%Object.prototype%` (or `%Array.prototype%`).
    pub(crate) clean_for_hop: bool,
}

impl PropKeyCacheEntry {
    pub(crate) const EMPTY: Self = Self {
        epoch: u64::MAX,
        shape_addr: 0,
        #[cfg(not(feature = "jsvalue-enum"))]
        key_bits: crate::value::RawJsValueBits::EMPTY,
        slot_index: 0,
        attrs: crate::object::shape::slot::SlotAttributes::empty(),
        clean_for_hop: false,
    };
}

/// 1-entry cache wrapper pairing [`PropKeyCacheEntry`] with an owned [`JsString`]
/// keepalive so the cached string's heap address cannot be freed and reused by a
/// different string while referenced by `key_bits`.
#[derive(Debug)]
pub(crate) struct PropKeyCache {
    entry: std::cell::Cell<PropKeyCacheEntry>,
    #[cfg(not(feature = "jsvalue-enum"))]
    keepalive: std::cell::RefCell<Option<JsString>>,
}

impl PropKeyCache {
    pub(crate) const fn new() -> Self {
        Self {
            entry: std::cell::Cell::new(PropKeyCacheEntry::EMPTY),
            #[cfg(not(feature = "jsvalue-enum"))]
            keepalive: std::cell::RefCell::new(None),
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn get(&self) -> PropKeyCacheEntry {
        self.entry.get()
    }

    #[cfg(not(feature = "jsvalue-enum"))]
    #[inline]
    pub(crate) fn set(&self, entry: PropKeyCacheEntry, key: JsString) {
        *self.keepalive.borrow_mut() = Some(key);
        self.entry.set(entry);
    }
}

/// Virtual Machine.
#[derive(Debug)]
pub struct Vm {
    /// The call frame stack.
    ///
    /// The current frame is always the last element. A dummy frame is always
    /// present at position 0 so the stack is never empty.
    pub(crate) frames: Vec<CallFrame>,

    pub(crate) stack: Stack,

    pub(crate) return_value: JsValue,

    /// When an error is thrown, the pending exception is set.
    ///
    /// If we throw an empty exception ([`None`]), this means that `return()` was called on a generator,
    /// propagating though the exception handlers and executing the finally code (if any).
    ///
    /// See [`ReThrow`](crate::vm::Opcode::ReThrow) and [`ReThrow`](crate::vm::Opcode::Exception) opcodes.
    ///
    /// This eliminates the conversion between [`crate::JsNativeError`] and [`crate::JsValue`] if not needed.
    pub(crate) pending_exception: Option<JsError>,
    pub(crate) runtime_limits: RuntimeLimits,

    /// This is used to assign a native (rust) function as the active function,
    /// because we don't push a frame for them.
    pub(crate) native_active_function: Option<JsObject>,

    /// Number of nested host calls that re-enter the VM via `Context::run()`.
    ///
    /// This is incremented by high-level host entry points such as
    /// [`JsObject::call`](crate::object::JsObject::call) and
    /// [`JsObject::construct`](crate::object::JsObject::construct).
    pub(crate) host_call_depth: usize,

    pub(crate) shadow_stack: ShadowStack,

    pub(crate) megamorphic_cache: inline_cache::MegamorphicCache,

    /// Epoch-keyed cache for `Array::array_proto_chain_has_no_indices`.
    pub(crate) array_proto_no_indices_epoch: std::cell::Cell<u64>,
    pub(crate) array_proto_no_indices_realm: std::cell::Cell<usize>,
    pub(crate) array_proto_no_indices_val: std::cell::Cell<bool>,

    /// Epoch-keyed cache of intrinsic `%Array.prototype%.push` and `%Array.prototype%.pop`
    /// raw value bits for 1-instruction identity checks in leaf array push/pop fast paths.
    pub(crate) array_methods_epoch: std::cell::Cell<u64>,
    pub(crate) array_methods_realm: std::cell::Cell<usize>,
    pub(crate) array_push_bits: std::cell::Cell<crate::value::RawJsValueBits>,
    pub(crate) array_pop_bits: std::cell::Cell<crate::value::RawJsValueBits>,

    /// Epoch-keyed cache for `%Object.prototype%` having zero enumerable own properties.
    pub(crate) obj_proto_no_enum_epoch: std::cell::Cell<u64>,
    pub(crate) obj_proto_no_enum_realm: std::cell::Cell<usize>,
    pub(crate) obj_proto_no_enum_val: std::cell::Cell<bool>,

    /// Epoch-keyed cache for `%String.prototype%.slice` being the intrinsic `String::slice`.
    pub(crate) str_proto_slice_epoch: std::cell::Cell<u64>,
    pub(crate) str_proto_slice_realm: std::cell::Cell<usize>,
    pub(crate) str_proto_slice_val: std::cell::Cell<bool>,

    /// Epoch-keyed cache for `%String.prototype%.charCodeAt` being the intrinsic `String::char_code_at`.
    pub(crate) str_proto_char_code_at_epoch: std::cell::Cell<u64>,
    pub(crate) str_proto_char_code_at_realm: std::cell::Cell<usize>,
    pub(crate) str_proto_char_code_at_val: std::cell::RefCell<Option<JsValue>>,

    /// Epoch-keyed cache for `%String.prototype%.charAt` being the intrinsic `String::char_at`.
    pub(crate) str_proto_char_at_epoch: std::cell::Cell<u64>,
    pub(crate) str_proto_char_at_realm: std::cell::Cell<usize>,
    pub(crate) str_proto_char_at_val: std::cell::RefCell<Option<JsValue>>,

    /// Epoch-keyed cache for core built-in prototypes having no `@@toStringTag`.
    pub(crate) builtin_protos_no_tag_epoch: std::cell::Cell<u64>,
    pub(crate) builtin_protos_no_tag_realm: std::cell::Cell<usize>,
    pub(crate) builtin_protos_no_tag_val: std::cell::Cell<bool>,

    /// Epoch-keyed cache for `Object.prototype.toString.call(x).slice(...)` intrinsic chain.
    pub(crate) obj_to_string_slice_epoch: std::cell::Cell<u64>,
    pub(crate) obj_to_string_slice_realm: std::cell::Cell<usize>,
    pub(crate) obj_to_string_slice_gshape: std::cell::Cell<usize>,
    pub(crate) obj_to_string_slice_glex: std::cell::Cell<usize>,
    pub(crate) obj_to_string_slice_val: std::cell::Cell<bool>,

    /// Epoch-keyed cache for `%Array.prototype%[@@iterator]` and `%ArrayIteratorPrototype%.next`.
    pub(crate) arr_iter_next_epoch: std::cell::Cell<u64>,
    pub(crate) arr_iter_next_realm: std::cell::Cell<usize>,
    pub(crate) arr_iter_next_val: std::cell::RefCell<Option<JsValue>>,

    /// Epoch-keyed cache for `%Object.prototype%.hasOwnProperty` being intrinsic and unshadowed on `%Array.prototype%`.
    pub(crate) obj_proto_hop_epoch: std::cell::Cell<u64>,
    pub(crate) obj_proto_hop_realm: std::cell::Cell<usize>,
    pub(crate) obj_proto_hop_val: std::cell::Cell<bool>,

    /// Epoch-keyed cache for `%Function.prototype%.call` being the intrinsic `BuiltInFunctionObject::call`.
    pub(crate) fn_proto_call_epoch: std::cell::Cell<u64>,
    pub(crate) fn_proto_call_realm: std::cell::Cell<usize>,
    pub(crate) fn_proto_call_addr: std::cell::Cell<usize>,
    pub(crate) fn_proto_call_val: std::cell::RefCell<Option<JsValue>>,

    /// Free-list pool of `Box<FastForIn>` allocations recycled across `for..in` loops.
    pub(crate) fast_for_in_pool:
        std::cell::RefCell<Vec<Box<crate::builtins::object::for_in_iterator::FastForIn>>>,

    /// 64-entry epoch-keyed cache of `(epoch, ctor_obj_addr, proto_obj_addr)` for native
    /// constructors (`RegExp`, `Array`, `Error`, host classes) in `Opcode::InstanceOf`.
    pub(crate) native_ctor_proto_cache: std::cell::Cell<[(u64, usize, usize); 64]>,

    /// Direct-mapped cache of compiled `new RegExp(pattern, flags)` inner state.
    pub(crate) regexp_cache: std::cell::RefCell<
        Option<Box<[Option<std::rc::Rc<crate::builtins::regexp::RegExpInner>>]>>,
    >,

    /// Direct-mapped cache of `(epoch, shape_addr) -> enumerable own keys` for `FastForIn`.
    pub(crate) for_in_keys_cache: std::cell::RefCell<
        Option<
            Box<
                [(
                    u64,
                    usize,
                    crate::builtins::object::for_in_iterator::CachedShapeKeys,
                )],
            >,
        >,
    >,

    /// Epoch-keyed cache for `%Object.prototype%` having no descriptor keys
    /// (`enumerable`, `configurable`, `value`, `writable`, `get`, `set`).
    pub(crate) obj_proto_no_desc_epoch: std::cell::Cell<u64>,
    pub(crate) obj_proto_no_desc_realm: std::cell::Cell<usize>,
    pub(crate) obj_proto_no_desc_val: std::cell::Cell<bool>,

    /// Direct-mapped cache of `(epoch, shape_addr, key_hash, slot_idx)` for `ForInGraphWalk::read_fast_id`.
    pub(crate) graph_walk_id_cache: std::cell::RefCell<Option<Box<[(u64, usize, u64, u32)]>>>,

    /// One-shot bypass flag set by `CloneRuntime::fallback_clone` so calling back into the
    /// clone function runs JS bytecode instead of re-entering `try_exec_for_in_graph_clone`.
    pub(crate) skip_graph_clone_once: bool,

    /// 1-entry cache for dynamic `(shape, string_key)` own-property lookups (`for..in` + `hasOwnProperty` + `obj[k]`).
    pub(crate) prop_key_cache: PropKeyCache,

    #[cfg(feature = "trace")]
    pub(crate) trace: bool,
    #[cfg(feature = "trace")]
    pub(crate) current_frame: Option<*const CallFrame>,
}

/// The stack holds the [`JsValue`]s for the calling convention and registers.
///
/// The stack is persistent across frames.
/// It's addressing is relative to the frame pointer (`fp`) in each [`CallFrame`].
///
/// The stack stores the following elements:
/// - The function prologue
///   - The `this` value of the function
///   - The function object itself
/// - The arguments of the function
/// - The register file for the frame
/// - Some manually pushed values like the return value of a function.
///
/// ```text
///  Stack: | this | func | arg1 | ... | argN | reg0 | reg1 | ... | regK |
///           ▲                                  ▲
///           └─ fp                              └─ rp
/// ```
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct Stack {
    pub(crate) stack: Vec<JsValue>,
}

impl Stack {
    /// Creates a new stack with the given capacity.
    fn new(capacity: usize) -> Self {
        Self {
            stack: Vec::with_capacity(capacity),
        }
    }

    /// Get a register value by index, relative to the given frame's `rp`.
    pub(crate) fn get_register(&self, frame: &CallFrame, index: usize) -> Option<&JsValue> {
        self.stack.get(frame.rp as usize + index)
    }

    /// Set a register value by index, relative to the given frame's `rp`.
    pub(crate) fn set_register(&mut self, frame: &CallFrame, index: usize, value: JsValue) {
        self.stack[frame.rp as usize + index] = value;
    }

    /// Truncate the stack to the given frame.
    pub(crate) fn truncate_to_frame(&mut self, frame: &CallFrame) {
        self.stack.truncate(frame.frame_pointer());
    }

    /// Split the stack at the given frame.
    pub(crate) fn split_off_frame(&mut self, frame: &CallFrame) -> Self {
        let frame_pointer = frame.frame_pointer();
        Self {
            stack: self.stack.split_off(frame_pointer),
        }
    }

    /// Get the `this` value of the given frame.
    pub(crate) fn get_this(&self, frame: &CallFrame) -> JsValue {
        self.stack[frame.this_index()].clone()
    }

    /// Set the `this` value of the given frame.
    pub(crate) fn set_this(&mut self, frame: &CallFrame, this: JsValue) {
        self.stack[frame.this_index()] = this;
    }

    /// Get the function object of the given frame.
    pub(crate) fn get_function(&self, frame: &CallFrame) -> Option<JsObject> {
        if let Some(object) = self.stack[frame.function_index()].as_object() {
            return Some(object.clone());
        }
        None
    }

    /// Get the function arguments of the given frame.
    pub(crate) fn get_arguments(&self, frame: &CallFrame) -> &[JsValue] {
        &self.stack[frame.arguments_range()]
    }

    /// Get a single function argument of the given frame by index.
    pub(crate) fn get_argument(&self, frame: &CallFrame, index: usize) -> Option<&JsValue> {
        self.get_arguments(frame).get(index)
    }

    /// Get the rest arguments of the given frame.
    pub(crate) fn pop_rest_arguments(&mut self, frame: &CallFrame) -> Option<Vec<JsValue>> {
        let argument_count = frame.argument_count as usize;
        let param_count = frame.code_block().parameter_length as usize;
        if argument_count < param_count {
            return None;
        }
        let args_start = frame.fp as usize + CallFrame::FUNCTION_PROLOGUE as usize;
        let args_end = args_start + argument_count;
        let rest_count = argument_count - param_count + 1;

        Some(
            self.stack
                .drain((args_end - rest_count)..args_end)
                .collect(),
        )
    }

    /// Push a value on the stack.
    pub(crate) fn push<T>(&mut self, value: T)
    where
        T: Into<JsValue>,
    {
        self.stack.push(value.into());
    }

    /// Pop a value off the stack.
    ///
    /// # Panics
    ///
    /// If there is nothing to pop, then this will panic.
    #[track_caller]
    pub(crate) fn pop(&mut self) -> JsValue {
        self.stack.pop().expect("stack was empty")
    }

    /// Pop the function arguments according to the calling convention.
    /// This will pop the last `argument_count` values from the stack.
    pub(crate) fn calling_convention_pop_arguments(
        &mut self,
        argument_count: usize,
    ) -> Vec<JsValue> {
        let index = self.stack.len() - argument_count;
        self.stack.split_off(index)
    }

    /// Pop up to `N` function arguments into a stack-allocated `ArrayVec` without heap allocation.
    #[inline]
    pub(crate) fn calling_convention_pop_arguments_inline<const N: usize>(
        &mut self,
        argument_count: usize,
    ) -> arrayvec::ArrayVec<JsValue, N> {
        debug_assert!(argument_count <= N);
        let index = self.stack.len() - argument_count;
        let mut out = arrayvec::ArrayVec::new();
        for v in self.stack.drain(index..) {
            // SAFETY: caller ensures `argument_count <= N`.
            unsafe { out.push_unchecked(v) };
        }
        out
    }

    /// Push the function arguments according to the calling convention.
    /// This will push the given values onto the stack.
    pub(crate) fn calling_convention_push_arguments(&mut self, values: &[JsValue]) {
        self.stack.extend_from_slice(values);
    }

    /// Get the function object at the top of the stack according to the calling convention.
    #[track_caller]
    pub(crate) fn calling_convention_get_function(&self, argument_count: usize) -> &JsValue {
        let index = self.stack.len() - 1 - argument_count;
        self.stack
            .get(index)
            .expect("invalid calling convention function index")
    }

    /// Set the function object value at the top of the stack according to the calling convention.
    #[track_caller]
    pub(crate) fn calling_convention_set_function(
        &mut self,
        argument_count: usize,
        function: JsValue,
    ) {
        let index = self.stack.len() - 1 - argument_count;
        self.stack[index] = function;
    }

    /// Set the `this` value at the top of the stack according to the calling convention.
    #[track_caller]
    pub(crate) fn calling_convention_set_this(&mut self, argument_count: usize, function: JsValue) {
        let index = self.stack.len() - 2 - argument_count;
        self.stack[index] = function;
    }

    /// Insert the function arguments at the top of the stack according to the calling convention.
    /// This will insert the given values at the position of the function arguments.
    pub(crate) fn calling_convention_insert_arguments(
        &mut self,
        existing_argument_count: usize,
        arguments: &[JsValue],
    ) {
        let index = self.stack.len() - existing_argument_count;
        self.stack.splice(index..index, arguments.iter().cloned());
    }

    #[cfg(feature = "trace")]
    const MAX_VALUE_LEN: usize = 18;
    #[cfg(feature = "trace")]
    const MAX_STACK_WIDTH: usize = 68;

    #[cfg(feature = "trace")]
    fn raw_value(value: &JsValue) -> String {
        match value {
            v if v.is_callable() => "func".to_string(),
            v if v.is_object() => "obj".to_string(),
            v if v.is_undefined() => "und".to_string(),
            v if v.is_null() => "null".to_string(),
            v => v.display().to_string(),
        }
    }

    #[cfg(feature = "trace")]
    fn truncate_display(val: &str) -> String {
        if val.len() <= Self::MAX_VALUE_LEN {
            return val.to_string();
        }
        let mut end = Self::MAX_VALUE_LEN - 2;
        while !val.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        format!("{}..", &val[..end])
    }

    #[cfg(feature = "trace")]
    fn display_trace(&self, frame: &CallFrame, frame_count: usize) -> String {
        let total = self.stack.len();
        if total == 0 {
            return "[ <empty> ]".to_string();
        }

        let mut groups: Vec<(String, usize, Option<usize>)> = Vec::new();
        let mut force_truncate = false;

        // Lazily group values to avoid eagerly evaluating `raw_value` for the entire stack.
        for (idx, v) in self.stack.iter().enumerate().rev() {
            let is_frame = frame.frame_pointer() == idx;
            let raw = Self::raw_value(v);

            if !is_frame
                && let Some(last) = groups.last_mut()
                && last.0 == raw
                && last.2.is_none()
            {
                last.1 += 1;
            } else {
                let marker = if is_frame { Some(frame_count) } else { None };
                groups.push((raw, 1, marker));

                // If groups is large enough to mathematically guarantee overflowing the display width,
                // we can stop evaluating to save instruction budget / time.
                if groups.len() > Self::MAX_STACK_WIDTH / 2 {
                    force_truncate = true;
                    break;
                }
            }
        }

        let mut string = String::from("[ ");
        let mut truncated = force_truncate;
        let suffix = format!(".. ({total} total) ]");

        for (i, (val, count, marker)) in groups.iter().enumerate() {
            let display_val = Self::truncate_display(val);
            let part = if *count > 1 {
                format!("{display_val} (x{count})")
            } else {
                display_val
            };

            let separator = if let Some(fc) = marker {
                format!(" |{fc}|")
            } else if i + 1 < groups.len() {
                ",".to_string()
            } else {
                String::new()
            };

            let addition = format!("{part}{separator} ");
            if string.len() + addition.len() + suffix.len() > Self::MAX_STACK_WIDTH {
                truncated = true;
                break;
            }
            string.push_str(&addition);
        }

        if truncated {
            string.push_str(&suffix);
        } else {
            string.push(']');
        }
        string
    }
}

/// Active runnable in the current vm context.
#[derive(Debug, Clone, Finalize)]
pub enum ActiveRunnable {
    /// A [**Script Record**](https://tc39.es/ecma262/#sec-script-records)
    Script(Script),
    /// A [**Source Text Module Record**](https://tc39.es/ecma262/#sec-source-text-module-records).
    Module(Module),
}

unsafe impl Trace for ActiveRunnable {
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        false
    }
    #[inline]
    fn needs_finalize() -> bool
    where
        Self: Sized,
    {
        true
    }
    #[inline]
    fn value_has_custom_finalizer(&self) -> bool {
        false
    }
    #[inline]
    fn value_needs_finalize(&self) -> bool {
        true
    }

    custom_trace!(this, mark, {
        match this {
            Self::Script(script) => mark(script),
            Self::Module(module) => mark(module),
        }
    });
}

impl ActiveRunnable {
    /// Gets the path of the runnable, if it has one.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        match self {
            Self::Script(script) => script.path(),
            Self::Module(module) => module.path(),
        }
    }
}

impl Vm {
    /// Creates a new virtual machine.
    pub(crate) fn new(realm: Realm) -> Self {
        let mut frames = Vec::with_capacity(64);
        frames.push(CallFrame::new(
            Gc::new(CodeBlock::new(JsString::default(), 0, true)),
            None,
            EnvironmentStack::new(),
            realm,
        ));
        Self {
            frames,
            stack: Stack::new(2048),
            return_value: JsValue::undefined(),
            pending_exception: None,
            runtime_limits: RuntimeLimits::default(),
            native_active_function: None,
            host_call_depth: 0,
            shadow_stack: ShadowStack::default(),
            megamorphic_cache: inline_cache::MegamorphicCache::default(),
            array_proto_no_indices_epoch: std::cell::Cell::new(u64::MAX),
            array_proto_no_indices_realm: std::cell::Cell::new(0),
            array_proto_no_indices_val: std::cell::Cell::new(false),
            array_methods_epoch: std::cell::Cell::new(u64::MAX),
            array_methods_realm: std::cell::Cell::new(0),
            array_push_bits: std::cell::Cell::new(crate::value::RawJsValueBits::EMPTY),
            array_pop_bits: std::cell::Cell::new(crate::value::RawJsValueBits::EMPTY),
            obj_proto_no_enum_epoch: std::cell::Cell::new(u64::MAX),
            obj_proto_no_enum_realm: std::cell::Cell::new(0),
            obj_proto_no_enum_val: std::cell::Cell::new(false),
            str_proto_slice_epoch: std::cell::Cell::new(u64::MAX),
            str_proto_slice_realm: std::cell::Cell::new(0),
            str_proto_slice_val: std::cell::Cell::new(false),
            str_proto_char_code_at_epoch: std::cell::Cell::new(u64::MAX),
            str_proto_char_code_at_realm: std::cell::Cell::new(0),
            str_proto_char_code_at_val: std::cell::RefCell::new(None),
            str_proto_char_at_epoch: std::cell::Cell::new(u64::MAX),
            str_proto_char_at_realm: std::cell::Cell::new(0),
            str_proto_char_at_val: std::cell::RefCell::new(None),
            builtin_protos_no_tag_epoch: std::cell::Cell::new(u64::MAX),
            builtin_protos_no_tag_realm: std::cell::Cell::new(0),
            builtin_protos_no_tag_val: std::cell::Cell::new(false),
            obj_to_string_slice_epoch: std::cell::Cell::new(u64::MAX),
            obj_to_string_slice_realm: std::cell::Cell::new(0),
            obj_to_string_slice_gshape: std::cell::Cell::new(0),
            obj_to_string_slice_glex: std::cell::Cell::new(0),
            obj_to_string_slice_val: std::cell::Cell::new(false),
            arr_iter_next_epoch: std::cell::Cell::new(u64::MAX),
            arr_iter_next_realm: std::cell::Cell::new(0),
            arr_iter_next_val: std::cell::RefCell::new(None),
            obj_proto_hop_epoch: std::cell::Cell::new(u64::MAX),
            obj_proto_hop_realm: std::cell::Cell::new(0),
            obj_proto_hop_val: std::cell::Cell::new(false),
            fn_proto_call_epoch: std::cell::Cell::new(u64::MAX),
            fn_proto_call_realm: std::cell::Cell::new(0),
            fn_proto_call_addr: std::cell::Cell::new(0),
            fn_proto_call_val: std::cell::RefCell::new(None),
            fast_for_in_pool: std::cell::RefCell::new(Vec::new()),
            native_ctor_proto_cache: std::cell::Cell::new([(u64::MAX, 0, 0); 64]),
            regexp_cache: std::cell::RefCell::new(None),
            for_in_keys_cache: std::cell::RefCell::new(None),
            obj_proto_no_desc_epoch: std::cell::Cell::new(u64::MAX),
            obj_proto_no_desc_realm: std::cell::Cell::new(0),
            obj_proto_no_desc_val: std::cell::Cell::new(false),
            graph_walk_id_cache: std::cell::RefCell::new(None),
            skip_graph_clone_once: false,
            prop_key_cache: PropKeyCache::new(),
            #[cfg(feature = "trace")]
            trace: false,
            #[cfg(feature = "trace")]
            current_frame: None,
        }
    }

    #[track_caller]
    #[inline]
    pub(crate) fn set_register(&mut self, index: usize, value: JsValue) {
        let rp = self.frame().rp as usize;
        debug_assert!(
            rp + index < self.stack.stack.len(),
            "register index out of bounds: rp {rp}, index {index}, stack len {}",
            self.stack.stack.len()
        );
        // SAFETY: Register indices are determined by the bytecode compiler and are
        // guaranteed to be within the register bounds for well-formed bytecode. The
        // debug_assert above catches any compiler bugs during development.
        unsafe {
            *self.stack.stack.get_unchecked_mut(rp + index) = value;
        }
    }

    #[track_caller]
    #[inline]
    pub(crate) fn get_register(&self, index: usize) -> &JsValue {
        let rp = self.frame().rp as usize;
        debug_assert!(
            rp + index < self.stack.stack.len(),
            "register index out of bounds: rp {rp}, index {index}, stack len {}",
            self.stack.stack.len()
        );
        // SAFETY: Register indices are determined by the bytecode compiler and are
        // guaranteed to be within the register bounds for well-formed bytecode. The
        // debug_assert above catches any compiler bugs during development.
        unsafe { self.stack.stack.get_unchecked(rp + index) }
    }

    /// Takes the value from a register, replacing it with `undefined`.
    ///
    /// Use this instead of `get_register().clone()` when the register value is
    /// consumed and won't be read again, to avoid unnecessary Gc refcount increments.
    #[track_caller]
    #[inline]
    pub(crate) fn take_register(&mut self, index: usize) -> JsValue {
        let rp = self.frame().rp as usize;
        debug_assert!(
            rp + index < self.stack.stack.len(),
            "register index out of bounds: rp {rp}, index {index}, stack len {}",
            self.stack.stack.len()
        );
        // SAFETY: Register indices are determined by the bytecode compiler and are
        // guaranteed to be within the register bounds for well-formed bytecode. The
        // debug_assert above catches any compiler bugs during development.
        unsafe { std::mem::take(self.stack.stack.get_unchecked_mut(rp + index)) }
    }

    /// Set the promise capability for the current frame.
    #[track_caller]
    pub(crate) fn set_promise_capability(
        &mut self,
        promise_capability: PromiseCapability,
    ) -> JsResult<()> {
        #[cfg(debug_assertions)]
        {
            if !self.frame().code_block().is_async() {
                return Err(crate::error::PanicError::new(
                    "only async functions and modules with a top-level-await \
                    can have a promise capability",
                )
                .into());
            }
        }

        let rp = self.frame().rp as usize;
        self.stack.stack[rp + CallFrame::PROMISE_CAPABILITY_PROMISE_REGISTER_INDEX] =
            promise_capability.promise.into();
        self.stack.stack[rp + CallFrame::PROMISE_CAPABILITY_RESOLVE_REGISTER_INDEX] =
            promise_capability.functions.resolve.into();
        self.stack.stack[rp + CallFrame::PROMISE_CAPABILITY_REJECT_REGISTER_INDEX] =
            promise_capability.functions.reject.into();

        Ok(())
    }

    /// Get the promise capability for the current frame.
    #[track_caller]
    pub(crate) fn get_promise_capability(&self) -> JsResult<PromiseCapability> {
        #[cfg(debug_assertions)]
        if !self.frame().code_block().is_async() {
            return Err(crate::error::PanicError::new(
                "cannot get promise capability from non-async code",
            )
            .into());
        }

        let rp = self.frame().rp as usize;
        let promise = self
            .stack
            .stack
            .get(rp + CallFrame::PROMISE_CAPABILITY_PROMISE_REGISTER_INDEX)
            .and_then(JsValue::as_object)
            .js_expect("registers must have a promise capability")?;
        let resolve = self
            .stack
            .stack
            .get(rp + CallFrame::PROMISE_CAPABILITY_RESOLVE_REGISTER_INDEX)
            .and_then(JsValue::as_object)
            .and_then(JsFunction::from_object)
            .js_expect("registers must have a resolve function")?;
        let reject = self
            .stack
            .stack
            .get(rp + CallFrame::PROMISE_CAPABILITY_REJECT_REGISTER_INDEX)
            .and_then(JsValue::as_object)
            .and_then(JsFunction::from_object)
            .js_expect("registers must have a reject function")?;

        Ok(PromiseCapability {
            promise,
            functions: ResolvingFunctions { resolve, reject },
        })
    }

    /// Get the async generator object for the current frame.
    #[track_caller]
    pub(crate) fn async_generator_object(&self) -> Option<JsObject> {
        if !self.frame().code_block().is_async_generator() {
            return None;
        }

        let rp = self.frame().rp as usize;
        self.stack
            .stack
            .get(rp + CallFrame::ASYNC_GENERATOR_OBJECT_REGISTER_INDEX)
            .expect("registers must have an async generator object")
            .as_object()
    }

    /// Retrieves the VM frame.
    ///
    /// NOTE: When you need a `&CallFrame` alongside a mutable borrow of another
    /// `Vm` field (e.g. `stack`), use `self.vm.frames.last().expect("frame must exist")` instead
    /// so that the borrow checker can split the borrows.
    #[track_caller]
    #[inline]
    pub(crate) fn frame(&self) -> &CallFrame {
        // SAFETY: `frames` always contains at least the dummy frame.
        unsafe { self.frames.last().unwrap_unchecked() }
    }

    /// Retrieves the VM frame mutably.
    ///
    /// NOTE: When you need a `&mut CallFrame` alongside a mutable borrow of another
    /// `Vm` field (e.g. `stack`), use `self.vm.frames.last_mut().expect("frame must exist")` instead
    /// so that the borrow checker can split the borrows.
    #[track_caller]
    #[inline]
    pub(crate) fn frame_mut(&mut self) -> &mut CallFrame {
        // SAFETY: `frames` always contains at least the dummy frame.
        unsafe { self.frames.last_mut().unwrap_unchecked() }
    }

    pub(crate) fn push_frame(&mut self, mut frame: CallFrame) {
        // Each function call starts with an implicit `undefined` return value.
        self.return_value = JsValue::undefined();

        // NOTE: We need to check if we already pushed the registers,
        //       since generator-like functions push the same call
        //       frame with pre-built stack and registers (fp and rp already set).
        if !frame.registers_already_pushed() {
            let current_stack_length = self.stack.stack.len() as u32;
            frame.fp = current_stack_length - frame.argument_count - CallFrame::FUNCTION_PROLOGUE;

            let register_count = frame.code_block.register_count as usize;
            frame.rp = self.stack.stack.len() as u32;
            self.stack.stack.resize(
                self.stack.stack.len() + register_count,
                JsValue::undefined(),
            );
        }

        // Keep carrying the last active runnable in case the current callframe
        // yields.
        if frame.active_runnable.is_none() {
            let current = self.frame();
            frame.active_runnable.clone_from(&current.active_runnable);
        }

        self.frames.push(frame);
    }

    pub(crate) fn push_frame_with_stack(
        &mut self,
        frame: CallFrame,
        this: JsValue,
        function: JsValue,
    ) {
        self.stack.push(this);
        self.stack.push(function);

        self.push_frame(frame);
    }

    pub(crate) fn pop_frame(&mut self) -> Option<CallFrame> {
        // Don't pop the dummy frame (index 0).
        if self.frames.len() <= 1 {
            return None;
        }
        self.frames.pop()
    }

    /// Handles an exception thrown at position `pc`.
    ///
    /// Returns `true` if the exception was handled, `false` otherwise.
    #[inline]
    pub(crate) fn handle_exception_at(&mut self, pc: u32) -> bool {
        let frame = self.frame_mut();
        let Some((_, handler)) = frame.code_block().find_handler(pc) else {
            return false;
        };

        let catch_address = handler.handler();
        let environment_sp = frame.env_fp + handler.environment_count;

        // Go to handler location.
        frame.pc = u32::from(catch_address);

        self.frame_mut()
            .environments
            .truncate(environment_sp as usize);

        true
    }

    pub(crate) fn get_return_value(&self) -> JsValue {
        self.return_value.clone()
    }

    pub(crate) fn set_return_value(&mut self, value: JsValue) {
        self.return_value = value;
    }

    pub(crate) fn take_return_value(&mut self) -> JsValue {
        std::mem::take(&mut self.return_value)
    }
}

#[allow(clippy::print_stdout)]
#[cfg(feature = "trace")]
impl Context {
    const COLUMN_WIDTH: usize = 26;
    const TIME_COLUMN_WIDTH: usize = Self::COLUMN_WIDTH / 2;
    const OPCODE_COLUMN_WIDTH: usize = Self::COLUMN_WIDTH;
    const OPERAND_COLUMN_WIDTH: usize = Self::COLUMN_WIDTH;
    const NUMBER_OF_COLUMNS: usize = 4;

    pub(crate) fn trace_call_frame(&self) {
        let frame = self.vm.frame();
        let msg = if self.vm.frames.is_empty() {
            " VM Start ".to_string()
        } else {
            format!(
                " Call Frame '{}'{} ",
                frame.code_block().name().to_std_string_escaped(),
                if frame.code_block().name().is_empty() {
                    format!(" [anon#{}]", frame.code_block().debug_id)
                } else {
                    String::new()
                }
            )
        };

        // Only print a functions compiled output if it has not been printed already
        if !frame.code_block.traced.get() {
            println!("{}", frame.code_block);
            frame.code_block.traced.set(true);
        }
        println!(
            "{msg:-^width$}",
            width = Self::COLUMN_WIDTH * Self::NUMBER_OF_COLUMNS - 10
        );
        println!(
            "{:<TIME_COLUMN_WIDTH$} {:<OPCODE_COLUMN_WIDTH$} {:<OPERAND_COLUMN_WIDTH$} Stack\n",
            "Time",
            "Opcode",
            "Operands",
            TIME_COLUMN_WIDTH = Self::TIME_COLUMN_WIDTH,
            OPCODE_COLUMN_WIDTH = Self::OPCODE_COLUMN_WIDTH,
            OPERAND_COLUMN_WIDTH = Self::OPERAND_COLUMN_WIDTH,
        );
    }

    fn trace_execute_instruction<F>(
        &mut self,
        f: F,
        opcode: Opcode,
    ) -> ControlFlow<CompletionRecord>
    where
        F: FnOnce(&mut Context, Opcode) -> ControlFlow<CompletionRecord>,
    {
        if self.vm.current_frame != Some(self.vm.frame()) {
            println!();
            self.trace_call_frame();
            self.vm.current_frame = Some(self.vm.frame());
        }
        let frame = self.vm.frame();
        let (instruction, _) = frame
            .code_block
            .bytecode
            .next_instruction(frame.pc as usize);
        let operands = self
            .vm
            .frame()
            .code_block()
            .instruction_operands(&instruction);

        let instant = Instant::now();
        let result = self.execute_instruction(f, opcode);
        let duration = instant.elapsed();

        let stack = self
            .vm
            .stack
            .display_trace(self.vm.frame(), self.vm.frames.len() - 1);

        println!(
            "{:<TIME_COLUMN_WIDTH$} {:<OPCODE_COLUMN_WIDTH$} {operands:<OPERAND_COLUMN_WIDTH$} {stack}",
            format!("{}μs", duration.as_micros()),
            opcode.as_str().to_string(),
            TIME_COLUMN_WIDTH = Self::TIME_COLUMN_WIDTH,
            OPCODE_COLUMN_WIDTH = Self::OPCODE_COLUMN_WIDTH,
            OPERAND_COLUMN_WIDTH = Self::OPERAND_COLUMN_WIDTH,
        );

        result
    }
}

impl Context {
    fn execute_instruction<F>(&mut self, f: F, opcode: Opcode) -> ControlFlow<CompletionRecord>
    where
        F: FnOnce(&mut Context, Opcode) -> ControlFlow<CompletionRecord>,
    {
        f(self, opcode)
    }

    fn execute_one<F>(&mut self, f: F, opcode: Opcode) -> ControlFlow<CompletionRecord>
    where
        F: FnOnce(&mut Context, Opcode) -> ControlFlow<CompletionRecord>,
    {
        #[cfg(feature = "fuzz")]
        {
            use crate::error::EngineError;
            if self.instructions_remaining == 0 {
                return ControlFlow::Break(CompletionRecord::Throw(
                    EngineError::NoInstructionsRemain.into(),
                ));
            }
            self.instructions_remaining -= 1;
        }

        #[cfg(feature = "trace")]
        if self.vm.trace || self.vm.frame().code_block.traceable() {
            self.trace_execute_instruction(f, opcode)
        } else {
            self.execute_instruction(f, opcode)
        }

        #[cfg(not(feature = "trace"))]
        self.execute_instruction(f, opcode)
    }

    fn handle_error(&mut self, mut err: JsError) -> ControlFlow<CompletionRecord> {
        // Capture the backtrace early, before any exception handler check,
        // so that errors caught by internal handlers (e.g. async module
        // evaluation) still carry source position information.
        if err.backtrace.is_none() {
            err.backtrace = Some(self.vm.shadow_stack.take(
                &self.vm.frames,
                self.vm.runtime_limits.backtrace_limit(),
                self.vm.frame().pc,
            ));
        }

        // If we hit the execution step limit, bubble up the error to the
        // (Rust) caller instead of trying to handle as an exception.
        if !err.is_catchable() {
            let mut frame = None;
            let mut env_fp = self.vm.frame().environments.len();
            loop {
                if self.vm.frame().exit_early() {
                    break;
                }

                env_fp = self.vm.frame().env_fp as usize;

                let Some(f) = self.vm.pop_frame() else {
                    break;
                };
                frame = Some(f);
            }
            self.vm.frame_mut().environments.truncate(env_fp);
            if let Some(frame) = frame {
                self.vm.stack.truncate_to_frame(&frame);
            }
            return ControlFlow::Break(CompletionRecord::Throw(err));
        }

        if let Some(native) = err.as_native_mut()
            && let ErrorStack::Position(position) = &mut native.stack.0
        {
            let backtrace = self.vm.shadow_stack.take_and_push(
                &self.vm.frames,
                self.vm.runtime_limits.backtrace_limit(),
                self.vm.frame().pc,
                position.clone(),
            );
            native.stack.0 = ErrorStack::Backtrace(backtrace);
        }

        // Note: -1 because we increment after fetching the opcode.
        let pc = self.vm.frame().pc.saturating_sub(1);
        if self.vm.handle_exception_at(pc) {
            self.vm.pending_exception = Some(err);
            return ControlFlow::Continue(());
        }

        // Inject realm before crossing the function boundary
        let err = err.inject_realm(self.realm().clone());

        self.vm.pending_exception = Some(err);
        self.handle_throw()
    }

    #[inline]
    fn handle_return(&mut self) -> ControlFlow<CompletionRecord> {
        let result = self.vm.take_return_value();
        self.handle_return_with_value(result)
    }

    #[inline]
    pub(crate) fn handle_return_with_value(
        &mut self,
        result: JsValue,
    ) -> ControlFlow<CompletionRecord> {
        let frame = self.vm.frames.last().expect("frame must exist");
        let flags = frame.flags;
        let fp = frame.fp as usize;

        if flags.contains(CallFrameFlags::REUSE_ON_RETURN) {
            let keep_len = frame.rp as usize + frame.code_block.register_count as usize;
            if self.vm.stack.stack.len() > keep_len {
                self.vm.stack.stack.truncate(keep_len);
            }
            return ControlFlow::Break(CompletionRecord::Return(result));
        }

        if flags.contains(CallFrameFlags::EXIT_EARLY) {
            self.vm.stack.stack.truncate(fp);
            return ControlFlow::Break(CompletionRecord::Return(result));
        }

        let popped = self.vm.pop_frame().expect("frame must exist");
        if popped.direct_ret_dst == CallFrame::DIRECT_RET_STACK {
            // Write return value directly into the callee's `this` slot and truncate above it,
            // avoiding a separate truncate + push capacity check on every JS return.
            self.vm.stack.stack[fp] = result;
            self.vm.stack.stack.truncate(fp + 1);
        } else if popped.direct_ret_dst == CallFrame::DIRECT_RET_DISCARD {
            drop(result);
            self.vm.stack.stack.truncate(fp);
        } else {
            let caller_rp = self.vm.frame().rp as usize;
            self.vm.stack.stack[caller_rp + popped.direct_ret_dst as usize] = result;
            self.vm.stack.stack.truncate(fp);
        }
        ControlFlow::Continue(())
    }

    fn handle_yield(&mut self) -> ControlFlow<CompletionRecord> {
        let result = self.vm.take_return_value();
        if self.vm.frame().exit_early() {
            return ControlFlow::Break(CompletionRecord::Normal(result));
        }

        let popped = self.vm.pop_frame().expect("frame must exist");
        if popped.direct_ret_dst == CallFrame::DIRECT_RET_STACK {
            self.vm.stack.push(result);
        } else if popped.direct_ret_dst == CallFrame::DIRECT_RET_DISCARD {
            drop(result);
        } else {
            let caller_rp = self.vm.frame().rp as usize;
            self.vm.stack.stack[caller_rp + popped.direct_ret_dst as usize] = result;
        }
        ControlFlow::Continue(())
    }

    fn handle_throw(&mut self) -> ControlFlow<CompletionRecord> {
        if self
            .vm
            .pending_exception
            .as_ref()
            .is_some_and(|err| err.backtrace.is_none())
        {
            let pc = self.vm.frames.last().expect("frame must exist").pc;
            let limit = self.vm.runtime_limits.backtrace_limit();
            let backtrace = self.vm.shadow_stack.take(&self.vm.frames, limit, pc);
            self.vm
                .pending_exception
                .as_mut()
                .expect("pending exception must exist")
                .backtrace = Some(backtrace);
        }

        let mut env_fp = self.vm.frame().env_fp;
        if self.vm.frame().exit_early() {
            self.vm.frame_mut().environments.truncate(env_fp as usize);
            let frame = self.vm.frames.last().expect("frame must exist");
            self.vm.stack.truncate_to_frame(frame);
            return ControlFlow::Break(CompletionRecord::Throw(
                self.vm
                    .pending_exception
                    .take()
                    .expect("Err must exist for a CompletionType::Throw"),
            ));
        }

        let mut frame = self.vm.pop_frame().expect("frame must exist");

        loop {
            env_fp = self.vm.frame().env_fp;
            let pc = self.vm.frame().pc;
            let exit_early = self.vm.frame().exit_early();

            if self.vm.handle_exception_at(pc) {
                return ControlFlow::Continue(());
            }

            if exit_early {
                return ControlFlow::Break(CompletionRecord::Throw(
                    self.vm
                        .pending_exception
                        .take()
                        .expect("Err must exist for a CompletionType::Throw"),
                ));
            }

            let Some(f) = self.vm.pop_frame() else {
                break;
            };
            frame = f;
        }
        self.vm.frame_mut().environments.truncate(env_fp as usize);
        self.vm.stack.truncate_to_frame(&frame);
        ControlFlow::Continue(())
    }

    /// Runs the current frame to completion, yielding to the caller each time `budget`
    /// "clock cycles" have passed.
    #[allow(clippy::future_not_send)]
    pub(crate) async fn run_async_with_budget(&mut self, budget: u32) -> CompletionRecord {
        let mut runtime_budget: u32 = budget;

        while let Some(byte) = self
            .vm
            .frame()
            .code_block
            .bytecode
            .bytes
            .get(self.vm.frame().pc as usize)
        {
            let opcode = Opcode::decode(*byte);

            match self.execute_one(
                |context, opcode| {
                    let frame = context.vm.frame();
                    let pc = frame.pc as usize;

                    OPCODE_HANDLERS_BUDGET[opcode as usize](context, pc, &mut runtime_budget)
                },
                opcode,
            ) {
                ControlFlow::Continue(()) => {}
                ControlFlow::Break(value) => return value,
            }

            if runtime_budget == 0 {
                runtime_budget = budget;
                yield_now().await;
            }
        }

        CompletionRecord::Throw(JsError::from_native(JsNativeError::error()))
    }

    pub(crate) fn run(&mut self) -> CompletionRecord {
        #[cfg(any(feature = "trace", feature = "fuzz"))]
        {
            let mut loop_count = 0u32;
            loop {
                let (byte, pc) = {
                    let frame = self.vm.frame();
                    let pc = frame.pc as usize;
                    let Some(&byte) = frame.code_block.bytecode.bytes.get(pc) else {
                        break;
                    };
                    (byte, pc)
                };

                loop_count = loop_count.wrapping_add(1);
                if loop_count.is_multiple_of(1024) {
                    boa_gc::maybe_collect();
                    if let Some(hook) = &self.interrupt_hook
                        && hook()
                    {
                        return CompletionRecord::Throw(
                            crate::error::EngineError::RuntimeLimit(RuntimeLimitError::TimeBudget)
                                .into(),
                        );
                    }
                }

                let opcode = Opcode::decode(byte);
                let flow = self.execute_one(
                    |context, opcode| OPCODE_HANDLERS[opcode as usize](context, pc),
                    opcode,
                );
                if let ControlFlow::Break(value) = flow {
                    return value;
                }
            }
            return CompletionRecord::Throw(JsError::from_native(JsNativeError::error()));
        }

        #[cfg(not(any(feature = "trace", feature = "fuzz")))]
        {
            use crate::object::shape::slot::SlotAttributes;

            const RET_TO_STACK: u32 = u32::MAX;
            const RET_DISCARD: u32 = u32::MAX - 1;
            const RET_DIRECT_DISCARD: u32 = u32::MAX - 2;
            const RET_DIRECT_REG_BIT: u32 = 1 << 30;
            const RET_TAIL_BIT: u32 = 1 << 29;

            #[inline(never)]
            fn drop_js_value_cold(val: JsValue) {
                if boa_gc::finalizer_safe() {
                    // SAFETY: `drop_js_value_cold` is only called when `val.is_pointer()` is true,
                    // and `finalizer_safe()` was just verified.
                    unsafe { val.drop_pointer_when_finalizer_safe() };
                } else {
                    drop(val);
                }
            }

            #[inline(always)]
            unsafe fn write_reg_cold(slot: *mut JsValue, val: JsValue) {
                let old = unsafe { std::ptr::read(slot) };
                unsafe { std::ptr::write(slot, val) };
                if old.is_pointer() {
                    drop_js_value_cold(old);
                } else {
                    std::mem::forget(old);
                }
            }

            #[cold]
            #[inline(never)]
            fn run_safepoint_cold(hook: &Option<std::rc::Rc<dyn Fn() -> bool>>) -> (bool, u64) {
                boa_gc::maybe_collect();
                let epoch = boa_gc::collection_epoch();
                (hook.as_ref().is_some_and(|h| h()), epoch)
            }

            #[inline(never)]
            unsafe fn fast_truncate_stack(stack: &mut Vec<JsValue>, new_len: usize) {
                let old_len = stack.len();
                let ptr = stack.as_mut_ptr();
                unsafe { stack.set_len(new_len) };
                let mut p = unsafe { ptr.add(new_len) };
                let end = unsafe { ptr.add(old_len) };
                if boa_gc::finalizer_safe() {
                    while p < end {
                        if unsafe { (*p).is_pointer() } {
                            let v = unsafe { std::ptr::read(p) };
                            unsafe { v.drop_pointer_when_finalizer_safe() };
                        }
                        p = unsafe { p.add(1) };
                    }
                } else {
                    while p < end {
                        if unsafe { (*p).is_pointer() } {
                            let v = unsafe { std::ptr::read(p) };
                            drop_js_value_cold(v);
                        }
                        p = unsafe { p.add(1) };
                    }
                }
            }

            #[inline]
            fn fast_push_undefineds(stack: &mut Vec<JsValue>, count: usize) {
                let old_len = stack.len();
                stack.reserve(count);
                let ptr = unsafe { stack.as_mut_ptr().add(old_len) };
                let mut i = 0;
                while i < count {
                    unsafe { std::ptr::write(ptr.add(i), JsValue::undefined()) };
                    i += 1;
                }
                unsafe { stack.set_len(old_len + count) };
            }

            #[inline]
            fn is_es6_tail_call_at(
                caller_cb: &CodeBlock,
                bytes_ptr: *const u8,
                bytes_len: usize,
                call_pc: usize,
                next_pc: usize,
                flags: CallFrameFlags,
            ) -> bool {
                if !caller_cb.flags.get().contains(CodeBlockFlags::STRICT)
                    || flags.intersects(
                        CallFrameFlags::CONSTRUCT
                            | CallFrameFlags::EXIT_EARLY
                            | CallFrameFlags::REUSE_ON_RETURN,
                    )
                {
                    return false;
                }
                if !(next_pc + 10 <= bytes_len
                    && unsafe { *bytes_ptr.add(next_pc) } == Opcode::PopIntoRegister as u8
                    && unsafe { *bytes_ptr.add(next_pc + 5) } == Opcode::ReturnValue as u8
                    && unsafe { bytes_ptr.add(next_pc + 1).cast::<u32>().read_unaligned() }
                        == unsafe { bytes_ptr.add(next_pc + 6).cast::<u32>().read_unaligned() })
                {
                    return false;
                }
                !caller_cb.handlers.iter().any(|h| {
                    (h.start.as_u32() as usize) <= call_pc && call_pc < (h.end.as_u32() as usize)
                })
            }

            #[inline]
            fn extract_fast_ordinary_or_closure(
                func_val: &JsValue,
                caller_realm_addr: usize,
            ) -> Option<(*const CodeBlock, *const EnvironmentStack)> {
                let func_obj = func_val.as_object_borrowed()?;
                let ordinary_call: fn(
                    &JsObject,
                    usize,
                    &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                )
                    -> JsResult<crate::object::internal_methods::CallValue> =
                    crate::builtins::function::function_call;
                if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
                    return None;
                }
                // SAFETY: `function_call` is exclusively installed on `OrdinaryFunction` objects,
                // and `function.environments` lives at a fixed GC-pinned address inside the
                // `GcBox<VTableObject<OrdinaryFunction>>` while `func_obj` stays rooted on the stack.
                unsafe {
                    func_obj.with_ref_fast(|erased| {
                        let typed: &crate::object::Object<
                            crate::builtins::function::OrdinaryFunction,
                        > = &*std::ptr::from_ref(erased).cast();
                        let function = typed.data();
                        let code_flags = function.code.flags.get();
                        if code_flags.intersects(
                            CodeBlockFlags::IS_LAZY
                                | CodeBlockFlags::IS_CLASS_CONSTRUCTOR
                                | CodeBlockFlags::HAS_FUNCTION_SCOPE
                                | CodeBlockFlags::IS_ASYNC
                                | CodeBlockFlags::IS_GENERATOR,
                        ) || function.realm().addr() as usize != caller_realm_addr
                        {
                            return None;
                        }
                        let env_ptr = if code_flags.contains(CodeBlockFlags::HAS_BINDING_IDENTIFIER)
                        {
                            let cached = function.cached_binding_env.get()?;
                            let global_env = function.realm().environment();
                            if global_env.poisoned()
                                || global_env.with()
                                || cached.has_object_environment()
                                || cached
                                    .current_declarative_ref(global_env)
                                    .is_none_or(|e| e.poisoned() || e.with())
                            {
                                return None;
                            }
                            std::ptr::from_ref(cached)
                        } else if function.environments.is_empty() {
                            std::ptr::null()
                        } else if function.environments.has_object_environment() {
                            return None;
                        } else {
                            std::ptr::from_ref(&function.environments)
                        };
                        Some((std::ptr::from_ref(&*function.code), env_ptr))
                    })
                }
            }

            #[inline]
            fn extract_fast_ordinary(
                func_val: &JsValue,
                caller_realm_addr: usize,
            ) -> Option<*const CodeBlock> {
                let func_obj = func_val.as_object_borrowed()?;
                let ordinary_call: fn(
                    &JsObject,
                    usize,
                    &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                )
                    -> JsResult<crate::object::internal_methods::CallValue> =
                    crate::builtins::function::function_call;
                if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
                    return None;
                }
                // SAFETY: `function_call` is exclusively installed on `OrdinaryFunction` objects,
                // and reading immutable fields on `OrdinaryFunction` does not re-borrow the object.
                unsafe {
                    func_obj.with_ref_fast(|erased| {
                        let typed: &crate::object::Object<
                            crate::builtins::function::OrdinaryFunction,
                        > = &*std::ptr::from_ref(erased).cast();
                        let function = typed.data();
                        let code_flags = function.code.flags.get();
                        if code_flags.intersects(CodeBlockFlags::SLOW_CALL_MASK)
                            || !function.environments.is_empty()
                            || function.realm().addr() as usize != caller_realm_addr
                        {
                            return None;
                        }
                        Some(std::ptr::from_ref(&*function.code))
                    })
                }
            }

            #[inline]
            fn extract_fast_ordinary_or_leaf(
                func_val: &JsValue,
                caller_realm_addr: usize,
            ) -> Option<(*const CodeBlock, bool)> {
                let func_obj = func_val.as_object_borrowed()?;
                let ordinary_call: fn(
                    &JsObject,
                    usize,
                    &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                )
                    -> JsResult<crate::object::internal_methods::CallValue> =
                    crate::builtins::function::function_call;
                if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
                    return None;
                }
                unsafe {
                    func_obj.with_ref_fast(|erased| {
                        let typed: &crate::object::Object<
                            crate::builtins::function::OrdinaryFunction,
                        > = &*std::ptr::from_ref(erased).cast();
                        let function = typed.data();
                        let code_flags = function.code.flags.get();
                        let has_env = !function.environments.is_empty();
                        if code_flags.intersects(CodeBlockFlags::SLOW_CALL_MASK)
                            || (has_env && function.code.leaf_fast_path == LeafFastPath::None)
                            || function.realm().addr() as usize != caller_realm_addr
                        {
                            return None;
                        }
                        Some((std::ptr::from_ref(&*function.code), has_env))
                    })
                }
            }

            #[inline]
            fn extract_fast_native(
                func_val: &JsValue,
                caller_realm_addr: usize,
            ) -> Option<crate::native_function::FastNativeDispatch> {
                let func_obj = func_val.as_object_borrowed()?;
                let native_call: fn(
                    &JsObject,
                    usize,
                    &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                )
                    -> JsResult<crate::object::internal_methods::CallValue> =
                    crate::native_function::native_function_call;
                if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, native_call) {
                    return None;
                }
                let nf = func_obj.downcast_ref::<crate::native_function::NativeFunctionObject>()?;
                if nf.constructor.is_some() {
                    return None;
                }
                if let Some(ref realm) = nf.realm
                    && realm.addr() as usize != caller_realm_addr
                {
                    return None;
                }
                nf.f.fast_dispatch()
            }

            #[inline]
            fn try_push_closure_accessor_frame(
                ctx: &mut Context,
                func_val: JsValue,
                this_val: JsValue,
                arg0: Option<JsValue>,
                direct_ret_dst: u32,
                caller_realm_addr: usize,
            ) -> bool {
                use crate::builtins::function::{OrdinaryFunction, ThisMode, function_call};

                let ordinary_call: fn(
                    &JsObject,
                    usize,
                    &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                )
                    -> JsResult<crate::object::internal_methods::CallValue> = function_call;

                let extracted = {
                    let Some(func_obj) = func_val.as_object_borrowed() else {
                        return false;
                    };
                    if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
                        return false;
                    }
                    let Some(function) = func_obj.downcast_ref::<OrdinaryFunction>() else {
                        return false;
                    };
                    if function
                        .code
                        .flags
                        .get()
                        .intersects(CodeBlockFlags::SLOW_CALL_MASK)
                        || function.realm().addr() as usize != caller_realm_addr
                    {
                        return false;
                    }
                    (
                        function.code.clone(),
                        function.environments.clone(),
                        function.script_or_module.clone(),
                        function.realm().clone(),
                    )
                };

                let (code, environments, script_or_module, realm) = extracted;
                let depth = (ctx.vm.frames.len() - 1) + ctx.vm.host_call_depth;
                let arg_count = usize::from(arg0.is_some());
                let stack_len = ctx.vm.stack.stack.len();
                if depth >= ctx.vm.runtime_limits.recursion_limit()
                    || stack_len + 2 + arg_count + code.register_count as usize
                        > ctx.vm.runtime_limits.stack_size_limit()
                {
                    return false;
                }

                let callee_flags = if code.this_mode == ThisMode::Lexical {
                    CallFrameFlags::empty()
                } else {
                    CallFrameFlags::THIS_VALUE_CACHED
                };
                let env_fp = environments.len() as u32;
                ctx.vm.stack.stack.push(this_val);
                ctx.vm.stack.stack.push(func_val);
                if let Some(a0) = arg0 {
                    ctx.vm.stack.stack.push(a0);
                }
                let mut frame = CallFrame::new(code, script_or_module, environments, realm)
                    .with_argument_count(arg_count as u32)
                    .with_env_fp(env_fp)
                    .with_flags(callee_flags);
                frame.direct_ret_dst = direct_ret_dst;
                ctx.vm.push_frame(frame);
                ctx.vm.return_value = JsValue::undefined();
                true
            }

            #[inline(never)]
            fn try_exec_leaf_method_on_obj_outline(
                cb_ptr: *const CodeBlock,
                obj_ref: &JsObject,
                arg0_idx: Option<usize>,
                arg1_idx: Option<usize>,
                caller_realm_addr: usize,
                ic_epoch: &mut u64,
                ctx: &mut Context,
            ) -> Option<JsValue> {
                try_exec_leaf_method_on_obj(
                    cb_ptr,
                    obj_ref,
                    arg0_idx,
                    arg1_idx,
                    caller_realm_addr,
                    ic_epoch,
                    ctx,
                )
            }

            #[inline(always)]
            fn try_exec_leaf_free_or_closure(
                cb_ptr: *const CodeBlock,
                callee_env_ptr: *const EnvironmentStack,
                arg0_idx: Option<usize>,
                arg1_idx: Option<usize>,
                caller_realm_addr: usize,
                ic_epoch: u64,
                ctx: &Context,
            ) -> Option<JsValue> {
                if !unsafe { (*cb_ptr).leaf_fast_path }.is_free_or_closure() {
                    return None;
                }
                let a0 = arg0_idx.map(|idx| unsafe { ctx.vm.stack.stack.get_unchecked(idx) });
                let a1 = arg1_idx.map(|idx| unsafe { ctx.vm.stack.stack.get_unchecked(idx) });
                try_exec_leaf_free_or_closure_vals(
                    cb_ptr,
                    callee_env_ptr,
                    a0,
                    a1,
                    caller_realm_addr,
                    ic_epoch,
                    ctx,
                )
            }

            #[inline(never)]
            fn try_exec_leaf_free_or_closure_vals(
                cb_ptr: *const CodeBlock,
                callee_env_ptr: *const EnvironmentStack,
                arg0_val: Option<&JsValue>,
                arg1_val: Option<&JsValue>,
                caller_realm_addr: usize,
                ic_epoch: u64,
                ctx: &Context,
            ) -> Option<JsValue> {
                let undef = JsValue::undefined();
                match unsafe { (*cb_ptr).leaf_fast_path } {
                    LeafFastPath::ObjectToStringSlice {
                        bind_idx,
                        global_ic,
                        start,
                        end,
                    } => {
                        let frame = ctx.vm.frame();
                        let global_env = frame.realm.environment();
                        if global_env.with() || global_env.poisoned() {
                            return None;
                        }
                        if !callee_env_ptr.is_null()
                            && unsafe { &*callee_env_ptr }
                                .current_declarative_ref(global_env)
                                .is_none_or(|env| env.with() || env.poisoned())
                        {
                            return None;
                        }
                        let g_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(global_ic as usize) };
                        let _ = bind_idx;
                        if !crate::builtins::OrdinaryObject::obj_to_string_slice_fast_check(
                            ctx,
                            ic_epoch,
                            caller_realm_addr,
                            g_ic,
                        ) {
                            return None;
                        }
                        let arg_val = arg0_val.unwrap_or(&undef);
                        if start == 8 && end == -1 {
                            return crate::builtins::OrdinaryObject::fast_to_string_tag_unchecked(
                                arg_val, ctx,
                            );
                        }
                        let full = crate::builtins::OrdinaryObject::fast_to_string(arg_val, ctx)?;
                        let s = full.as_string()?;
                        let len = s.len() as i64;
                        let i0 = i64::from(start);
                        let i1 = i64::from(end);
                        let from = if i0 < 0 {
                            (len + i0).max(0)
                        } else {
                            i0.min(len)
                        } as usize;
                        let to = if i1 < 0 {
                            (len + i1).max(0)
                        } else {
                            i1.min(len)
                        } as usize;
                        Some(if from >= to {
                            crate::js_string!().into()
                        } else {
                            unsafe { JsString::slice_unchecked(&s, from, to).into() }
                        })
                    }
                    LeafFastPath::ReturnArgPropIfTruthy { prop_ic } => {
                        let obj_ref = arg0_val?.as_object_borrowed()?;
                        if !std::ptr::fn_addr_eq(
                            obj_ref.vtable().__get__,
                            crate::object::internal_methods::ORDINARY_INTERNAL_METHODS.__get__,
                        ) {
                            return None;
                        }
                        let ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic as usize) };
                        let obj = unsafe { obj_ref.as_ref_fast() };
                        if let Some(slot_idx) =
                            ic.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                        {
                            let v = unsafe { obj.properties().storage.get_unchecked(slot_idx) };
                            return v.to_boolean().then(|| v.clone());
                        }
                        let (slot, val) =
                            ic.get_value_fast(obj, ic_epoch, &ctx.vm.megamorphic_cache)?;
                        if slot.attributes.has_get() && val.is_object() {
                            return None;
                        }
                        val.to_boolean().then_some(val)
                    }
                    LeafFastPath::GuardArgStrictEqEnv { arg_idx, bind_idx } => {
                        if callee_env_ptr.is_null() {
                            return None;
                        }
                        let frame = ctx.vm.frame();
                        let global_env = frame.realm.environment();
                        if global_env.with() || global_env.poisoned() {
                            return None;
                        }
                        let env_stack = unsafe { &*callee_env_ptr };
                        if env_stack
                            .current_declarative_ref(global_env)
                            .is_none_or(|env| env.with() || env.poisoned())
                        {
                            return None;
                        }
                        let locator =
                            unsafe { (&(*cb_ptr).bindings).get_unchecked(bind_idx as usize) };
                        let bound_val = env_stack.get_static_binding_direct(global_env, locator)?;
                        let arg_val = match arg_idx {
                            0 => arg0_val.unwrap_or(&undef),
                            1 => arg1_val.unwrap_or(&undef),
                            _ => return None,
                        };
                        (!arg_val.strict_equals(&bound_val)).then(JsValue::undefined)
                    }
                    LeafFastPath::ReturnTypeOfArgEq { ty } => {
                        let arg_val = arg0_val.unwrap_or(&undef);
                        let res = match ty {
                            0 => arg_val.is_number(),
                            1 => arg_val.is_string(),
                            2 => arg_val.is_boolean(),
                            3 => {
                                if arg_val.is_undefined() {
                                    true
                                } else if arg_val.is_object() {
                                    #[cfg(feature = "annex-b")]
                                    {
                                        arg_val.as_object_borrowed().is_some_and(|o| {
                                            o.is::<crate::builtins::is_html_dda::IsHTMLDDA>()
                                        })
                                    }
                                    #[cfg(not(feature = "annex-b"))]
                                    {
                                        false
                                    }
                                } else {
                                    false
                                }
                            }
                            4 => {
                                if arg_val.is_null() {
                                    true
                                } else if let Some(o) = arg_val.as_object_borrowed() {
                                    #[cfg(feature = "annex-b")]
                                    {
                                        !o.is_callable()
                                            && !o.is::<crate::builtins::is_html_dda::IsHTMLDDA>()
                                    }
                                    #[cfg(not(feature = "annex-b"))]
                                    {
                                        !o.is_callable()
                                    }
                                } else {
                                    false
                                }
                            }
                            5 => arg_val
                                .as_object_borrowed()
                                .is_some_and(|o| o.is_callable()),
                            6 => arg_val.is_symbol(),
                            7 => arg_val.is_bigint(),
                            _ => return None,
                        };
                        Some(JsValue::new(res))
                    }
                    LeafFastPath::ReturnTrueIfArgsStrictEq => {
                        let a0 = arg0_val.unwrap_or(&undef);
                        let a1 = arg1_val.unwrap_or(&undef);
                        a0.strict_equals(a1).then(|| JsValue::new(true))
                    }
                    LeafFastPath::AssocListLookup {
                        key_arg,
                        list_arg,
                        head_ic,
                        key_ic,
                        next_ic,
                        not_found,
                    } => {
                        let (k_opt, l_opt) = if key_arg == 0 && list_arg == 1 {
                            (arg0_val, arg1_val)
                        } else {
                            (arg1_val, arg0_val)
                        };
                        let key_val = k_opt.unwrap_or(&undef);
                        let mut cur_ptr: *const JsValue = l_opt.unwrap_or(&undef);
                        let cb = unsafe { &*cb_ptr };
                        let h_ic = unsafe { cb.ic.get_unchecked(usize::from(head_ic)) };
                        let k_ic = unsafe { cb.ic.get_unchecked(usize::from(key_ic)) };
                        let n_ic = unsafe { cb.ic.get_unchecked(usize::from(next_ic)) };
                        let ord_get =
                            crate::object::internal_methods::ORDINARY_INTERNAL_METHODS.__get__;
                        let max_steps = ctx.vm.runtime_limits.loop_iteration_limit().min(4096);
                        let mut steps = 0u64;
                        loop {
                            let cur = unsafe { &*cur_ptr };
                            if cur.is_null() {
                                return Some(match not_found {
                                    0 => JsValue::new(false),
                                    1 => JsValue::null(),
                                    _ => JsValue::undefined(),
                                });
                            }
                            if steps >= max_steps {
                                return None;
                            }
                            steps += 1;
                            let cur_obj_ref = cur.as_object_borrowed()?;
                            if !std::ptr::fn_addr_eq(cur_obj_ref.vtable().__get__, ord_get) {
                                return None;
                            }
                            let cur_obj = unsafe { cur_obj_ref.as_ref_fast() };
                            let cur_shape = cur_obj.shape().to_addr_usize();
                            let h_slot = h_ic.lookup_own_data_slot(cur_shape, ic_epoch)?;
                            let head_val =
                                unsafe { cur_obj.properties().storage.get_unchecked(h_slot) };
                            let head_obj_ref = head_val.as_object_borrowed()?;
                            if !std::ptr::fn_addr_eq(head_obj_ref.vtable().__get__, ord_get) {
                                return None;
                            }
                            let head_obj = unsafe { head_obj_ref.as_ref_fast() };
                            let k_slot = k_ic
                                .lookup_own_data_slot(head_obj.shape().to_addr_usize(), ic_epoch)?;
                            let cand_key =
                                unsafe { head_obj.properties().storage.get_unchecked(k_slot) };
                            if cand_key.strict_equals(key_val) {
                                return Some(head_val.clone());
                            }
                            let n_slot = n_ic.lookup_own_data_slot(cur_shape, ic_epoch)?;
                            cur_ptr = unsafe { cur_obj.properties().storage.get_unchecked(n_slot) };
                        }
                    }
                    LeafFastPath::GuardPairHeadEq {
                        first_arg,
                        ctor_ic,
                        prop_ic0,
                        prop_ic1,
                    } => {
                        if !callee_env_ptr.is_null() {
                            return None;
                        }
                        let frame = ctx.vm.frame();
                        let global_env = frame.realm.environment();
                        if global_env.with() || global_env.poisoned() {
                            return None;
                        }
                        let cb = unsafe { &*cb_ptr };
                        let c_ic = unsafe { cb.ic.get_unchecked(usize::from(ctor_ic)) };
                        if !c_ic.is_absent_from_global_lexical(&frame.realm) {
                            return None;
                        }
                        let g_obj = unsafe { frame.realm.global_object().as_ref_fast() };
                        let g_shape = g_obj.shape().to_addr_usize();
                        let ctor_slot = c_ic.lookup_own_data_slot(g_shape, ic_epoch)?;
                        let ctor_val =
                            unsafe { g_obj.properties().storage.get_unchecked(ctor_slot) };
                        let (proto_addr, cached_lhs_shape) =
                            c_ic.lookup_global_instanceof_proto(g_shape, ic_epoch, ctor_val)?;
                        let a0 = arg0_val.unwrap_or(&undef);
                        let a1 = arg1_val.unwrap_or(&undef);
                        let (first_val, second_val) =
                            if first_arg == 0 { (a0, a1) } else { (a1, a0) };
                        let ord_get_proto =
                            crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                .__get_prototype_of__;
                        // Check `first_val instanceof Ctor`: if not an instance, fall back to
                        // the normal frame to execute the non-instance branch.
                        let first_obj = first_val.as_object_borrowed()?;
                        if !std::ptr::fn_addr_eq(
                            first_obj.vtable().__get_prototype_of__,
                            ord_get_proto,
                        ) {
                            return None;
                        }
                        let f_lo = unsafe { first_obj.as_ref_fast() };
                        let f_shape = f_lo.shape().to_addr_usize();
                        let first_is_inst = if cached_lhs_shape != 0 && f_shape == cached_lhs_shape
                        {
                            true
                        } else {
                            match f_lo.shape().with_prototype(|p| match p {
                                None => Some(false),
                                Some(p)
                                    if std::ptr::from_ref(&**p.inner()) as usize == proto_addr =>
                                {
                                    Some(true)
                                }
                                Some(_) => None,
                            }) {
                                Some(true) => true,
                                _ => return None,
                            }
                        };
                        if !first_is_inst {
                            return None;
                        }
                        // Now `first_val` is confirmed an instance of `Ctor`.
                        // Check `second_val instanceof Ctor`: if not, return `false` immediately!
                        let Some(second_obj) = second_val.as_object_borrowed() else {
                            return Some(JsValue::new(false));
                        };
                        if !std::ptr::fn_addr_eq(
                            second_obj.vtable().__get_prototype_of__,
                            ord_get_proto,
                        ) {
                            return None;
                        }
                        let s_lo = unsafe { second_obj.as_ref_fast() };
                        let s_shape = s_lo.shape().to_addr_usize();
                        let second_is_inst = if cached_lhs_shape != 0 && s_shape == cached_lhs_shape
                        {
                            true
                        } else {
                            match s_lo.shape().with_prototype(|p| match p {
                                None => Ok(false),
                                Some(p)
                                    if std::ptr::from_ref(&**p.inner()) as usize == proto_addr =>
                                {
                                    Ok(true)
                                }
                                Some(p) => Err(p.clone()),
                            }) {
                                Ok(b) => b,
                                Err(mut cur) => loop {
                                    if !std::ptr::fn_addr_eq(
                                        cur.vtable().__get_prototype_of__,
                                        ord_get_proto,
                                    ) {
                                        return None;
                                    }
                                    let step = unsafe {
                                        cur.as_ref_fast().shape().with_prototype(|p| match p {
                                            None => Ok(false),
                                            Some(p)
                                                if std::ptr::from_ref(&**p.inner()) as usize
                                                    == proto_addr =>
                                            {
                                                Ok(true)
                                            }
                                            Some(p) => Err(p.clone()),
                                        })
                                    };
                                    match step {
                                        Ok(b) => break b,
                                        Err(next) => cur = next,
                                    }
                                },
                            }
                        };
                        if !second_is_inst {
                            return Some(JsValue::new(false));
                        }
                        // Both are instances: compare `arg0.<prop0> === arg1.<prop1>`.
                        let (a0_lo, a1_lo) = if first_arg == 0 {
                            (f_lo, s_lo)
                        } else {
                            (s_lo, f_lo)
                        };
                        let p_ic0 = unsafe { cb.ic.get_unchecked(usize::from(prop_ic0)) };
                        let p_ic1 = unsafe { cb.ic.get_unchecked(usize::from(prop_ic1)) };
                        let s0 =
                            p_ic0.lookup_own_data_slot(a0_lo.shape().to_addr_usize(), ic_epoch)?;
                        let s1 =
                            p_ic1.lookup_own_data_slot(a1_lo.shape().to_addr_usize(), ic_epoch)?;
                        let v0 = unsafe { a0_lo.properties().storage.get_unchecked(s0) };
                        let v1 = unsafe { a1_lo.properties().storage.get_unchecked(s1) };
                        (!v0.strict_equals(v1)).then(|| JsValue::new(false))
                    }
                    _ => None,
                }
            }

            #[inline(never)]
            fn try_exec_leaf_method(
                cb_ptr: *const CodeBlock,
                obj_idx: usize,
                arg0_idx: Option<usize>,
                arg1_idx: Option<usize>,
                caller_realm_addr: usize,
                ic_epoch: &mut u64,
                ctx: &mut Context,
            ) -> Option<JsValue> {
                let obj_ref = {
                    let borrowed = unsafe { ctx.vm.stack.stack.get_unchecked(obj_idx) }
                        .as_object_borrowed()?;
                    // SAFETY: `stack[obj_idx]` remains rooted across the non-reentrant leaf call.
                    std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*borrowed) })
                };
                try_exec_leaf_method_on_obj_outline(
                    cb_ptr,
                    &obj_ref,
                    arg0_idx,
                    arg1_idx,
                    caller_realm_addr,
                    ic_epoch,
                    ctx,
                )
            }

            #[inline(always)]
            fn try_exec_leaf_method_on_obj(
                cb_ptr: *const CodeBlock,
                obj_ref: &JsObject,
                arg0_idx: Option<usize>,
                arg1_idx: Option<usize>,
                caller_realm_addr: usize,
                ic_epoch: &mut u64,
                ctx: &mut Context,
            ) -> Option<JsValue> {
                let leaf = unsafe { (*cb_ptr).leaf_fast_path };
                match leaf {
                    LeafFastPath::None => None,
                    LeafFastPath::ReturnBool(b) => Some(JsValue::new(b)),
                    LeafFastPath::ReturnNull => Some(JsValue::null()),
                    LeafFastPath::ReturnUndefined => Some(JsValue::undefined()),
                    LeafFastPath::ReturnI32(n) => Some(JsValue::new(n)),
                    LeafFastPath::ReturnThisProp(ic_idx) => {
                        let prop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ic_idx as usize) };
                        let obj = unsafe { obj_ref.as_ref_fast() };
                        if let Some(slot_idx) =
                            prop_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)
                        {
                            return Some(unsafe {
                                obj.properties().storage.get_unchecked(slot_idx).clone()
                            });
                        }
                        let (slot, val) =
                            prop_ic.get_value_fast(obj, *ic_epoch, &ctx.vm.megamorphic_cache)?;
                        if !slot.attributes.has_get() || !val.is_object() {
                            Some(val)
                        } else {
                            None
                        }
                    }
                    LeafFastPath::ReturnThisPropLength(ic_idx) => {
                        let prop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ic_idx as usize) };
                        let obj = unsafe { obj_ref.as_ref_fast() };
                        if let Some(slot_idx) =
                            prop_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)
                        {
                            let arr = unsafe { obj.properties().storage.get_unchecked(slot_idx) }
                                .as_object_borrowed()?;
                            if arr.is_array() {
                                let a = unsafe { arr.as_ref_fast() };
                                return Some(unsafe {
                                    a.properties().storage.get_unchecked(0).clone()
                                });
                            }
                            return None;
                        }
                        let (slot, val) =
                            prop_ic.get_value_fast(obj, *ic_epoch, &ctx.vm.megamorphic_cache)?;
                        if slot.attributes.has_get() {
                            return None;
                        }
                        let arr = val.as_object_borrowed()?;
                        if arr.is_array() {
                            let a = unsafe { arr.as_ref_fast() };
                            Some(unsafe { a.properties().storage.get_unchecked(0).clone() })
                        } else {
                            None
                        }
                    }
                    LeafFastPath::ReturnThisPropAt(ic_idx) => {
                        let idx =
                            unsafe { ctx.vm.stack.stack.get_unchecked(arg0_idx?) }.as_i32()?;
                        if idx < 0 {
                            return None;
                        }
                        let prop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ic_idx as usize) };
                        let obj = unsafe { obj_ref.as_ref_fast() };
                        if let Some(slot_idx) =
                            prop_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)
                        {
                            let arr = unsafe { obj.properties().storage.get_unchecked(slot_idx) }
                                .as_object_borrowed()?;
                            if arr.is_array() {
                                let a = unsafe { arr.as_ref_fast() };
                                return a.properties().get_dense_property(idx as u32);
                            }
                            return None;
                        }
                        let (slot, val) =
                            prop_ic.get_value_fast(obj, *ic_epoch, &ctx.vm.megamorphic_cache)?;
                        if slot.attributes.has_get() {
                            return None;
                        }
                        let arr = val.as_object_borrowed()?;
                        if arr.is_array() {
                            let a = unsafe { arr.as_ref_fast() };
                            a.properties().get_dense_property(idx as u32)
                        } else {
                            None
                        }
                    }
                    LeafFastPath::BitTestOrEqThisPropGlobals {
                        get_ic,
                        mask_bind,
                        mask_ic,
                        eq_bind,
                        eq_ic,
                    } => {
                        let frame = ctx.vm.frame();
                        let global_env = frame.realm.environment();
                        if !global_env.with()
                            && !global_env.poisoned()
                            && unsafe {
                                (&(*cb_ptr).bindings)
                                    .get_unchecked(mask_bind as usize)
                                    .is_global()
                                    && (&(*cb_ptr).bindings)
                                        .get_unchecked(eq_bind as usize)
                                        .is_global()
                            }
                        {
                            let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(mask_ic as usize) };
                            let e_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(eq_ic as usize) };
                            if m_ic.is_absent_from_global_lexical(&frame.realm)
                                && e_ic.is_absent_from_global_lexical(&frame.realm)
                            {
                                let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
                                let gshape = gobj.shape().to_addr_usize();
                                if let Some(ms) = m_ic.lookup_own_data_slot(gshape, *ic_epoch)
                                    && let Some(es) = e_ic.lookup_own_data_slot(gshape, *ic_epoch)
                                    && let Some(mask) = unsafe {
                                        gobj.properties().storage.get_unchecked(ms).as_i32()
                                    }
                                    && let Some(eq_i) = unsafe {
                                        gobj.properties().storage.get_unchecked(es).as_i32()
                                    }
                                {
                                    let prop_ic =
                                        unsafe { (&(*cb_ptr).ic).get_unchecked(get_ic as usize) };
                                    let obj = unsafe { obj_ref.as_ref_fast() };
                                    if let Some(slot_idx) = prop_ic.lookup_own_data_slot(
                                        obj.shape().to_addr_usize(),
                                        *ic_epoch,
                                    ) && let Some(cur) = unsafe {
                                        obj.properties().storage.get_unchecked(slot_idx).as_i32()
                                    } {
                                        return Some(JsValue::new(
                                            (cur & mask) != 0 || cur == eq_i,
                                        ));
                                    }
                                }
                            }
                        }
                        try_exec_leaf_method_complex(
                            cb_ptr,
                            obj_ref,
                            arg0_idx,
                            arg1_idx,
                            caller_realm_addr,
                            ic_epoch,
                            ctx,
                        )
                    }
                    LeafFastPath::BitOpThisPropGlobal {
                        get_ic,
                        bind_idx,
                        global_ic,
                        set_ic,
                        is_and,
                    } => {
                        let frame = ctx.vm.frame();
                        let global_env = frame.realm.environment();
                        if !global_env.with()
                            && !global_env.poisoned()
                            && unsafe {
                                (&(*cb_ptr).bindings)
                                    .get_unchecked(bind_idx as usize)
                                    .is_global()
                            }
                        {
                            let gl_ic =
                                unsafe { (&(*cb_ptr).ic).get_unchecked(global_ic as usize) };
                            if gl_ic.is_absent_from_global_lexical(&frame.realm) {
                                let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
                                if let Some(gs) = gl_ic
                                    .lookup_own_data_slot(gobj.shape().to_addr_usize(), *ic_epoch)
                                    && let Some(rhs) = unsafe {
                                        gobj.properties().storage.get_unchecked(gs).as_i32()
                                    }
                                {
                                    let g_ic =
                                        unsafe { (&(*cb_ptr).ic).get_unchecked(get_ic as usize) };
                                    let s_ic =
                                        unsafe { (&(*cb_ptr).ic).get_unchecked(set_ic as usize) };
                                    let obj = unsafe { obj_ref.as_mut_fast() };
                                    let shape_addr = obj.shape().to_addr_usize();
                                    if let Some(gi) =
                                        g_ic.lookup_own_data_slot(shape_addr, *ic_epoch)
                                        && let Some(si) =
                                            s_ic.lookup_own_writable_slot(shape_addr, *ic_epoch)
                                        && gi == si
                                        && let Some(cur) = unsafe {
                                            obj.properties.storage.get_unchecked(gi).as_i32()
                                        }
                                    {
                                        let next = if is_and { cur & rhs } else { cur | rhs };
                                        if obj.is_prototype.get() {
                                            boa_gc::bump_collection_epoch();
                                            *ic_epoch = boa_gc::collection_epoch();
                                        }
                                        unsafe {
                                            std::ptr::write(
                                                obj.properties.storage.as_mut_ptr().add(gi),
                                                JsValue::new(next),
                                            );
                                        }
                                        return Some(JsValue::undefined());
                                    }
                                }
                            }
                        }
                        try_exec_leaf_method_complex(
                            cb_ptr,
                            obj_ref,
                            arg0_idx,
                            arg1_idx,
                            caller_realm_addr,
                            ic_epoch,
                            ctx,
                        )
                    }
                    LeafFastPath::TernaryThisPropEqGlobalProp {
                        this_ic,
                        bind_idx,
                        global_ic,
                        prop_ic,
                        true_ic,
                        false_ic,
                    } => {
                        let frame = ctx.vm.frame();
                        let global_env = frame.realm.environment();
                        if !global_env.with()
                            && !global_env.poisoned()
                            && unsafe {
                                (&(*cb_ptr).bindings)
                                    .get_unchecked(bind_idx as usize)
                                    .is_global()
                            }
                        {
                            let gl_ic =
                                unsafe { (&(*cb_ptr).ic).get_unchecked(global_ic as usize) };
                            let pr_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic as usize) };
                            if gl_ic.is_absent_from_global_lexical(&frame.realm) {
                                let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
                                if let Some(gs) = gl_ic
                                    .lookup_own_data_slot(gobj.shape().to_addr_usize(), *ic_epoch)
                                    && let Some(mid) = unsafe {
                                        gobj.properties()
                                            .storage
                                            .get_unchecked(gs)
                                            .as_object_borrowed()
                                    }
                                {
                                    let mobj = unsafe { mid.as_ref_fast() };
                                    if let Some(ps) = pr_ic.lookup_own_data_slot(
                                        mobj.shape().to_addr_usize(),
                                        *ic_epoch,
                                    ) && let Some(rhs) = unsafe {
                                        mobj.properties().storage.get_unchecked(ps).as_i32()
                                    } {
                                        let c_ic = unsafe {
                                            (&(*cb_ptr).ic).get_unchecked(this_ic as usize)
                                        };
                                        let obj = unsafe { obj_ref.as_ref_fast() };
                                        let shape_addr = obj.shape().to_addr_usize();
                                        if let Some(cs) =
                                            c_ic.lookup_own_data_slot(shape_addr, *ic_epoch)
                                            && let Some(lhs) = unsafe {
                                                obj.properties().storage.get_unchecked(cs).as_i32()
                                            }
                                        {
                                            let res_ic = unsafe {
                                                (&(*cb_ptr).ic).get_unchecked(if lhs == rhs {
                                                    true_ic as usize
                                                } else {
                                                    false_ic as usize
                                                })
                                            };
                                            if let Some(rs) =
                                                res_ic.lookup_own_data_slot(shape_addr, *ic_epoch)
                                            {
                                                return Some(unsafe {
                                                    obj.properties()
                                                        .storage
                                                        .get_unchecked(rs)
                                                        .clone()
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        try_exec_leaf_method_complex(
                            cb_ptr,
                            obj_ref,
                            arg0_idx,
                            arg1_idx,
                            caller_realm_addr,
                            ic_epoch,
                            ctx,
                        )
                    }
                    #[cfg(not(feature = "jsvalue-enum"))]
                    LeafFastPath::ForwardThisPropCall1 { prop_ic, method_ic } => {
                        if let Some(a0_idx) = arg0_idx {
                            let p_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic as usize) };
                            let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(method_ic as usize) };
                            let obj = unsafe { obj_ref.as_ref_fast() };
                            if let Some(slot) =
                                p_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)
                            {
                                let v = unsafe { obj.properties().storage.get_unchecked(slot) };
                                if let Some(target_obj) = v.as_object_borrowed() {
                                    let target_o = unsafe { target_obj.as_ref_fast() };
                                    if let Some((target_cb, _)) = m_ic.lookup_fast_method(
                                        target_o.shape().to_addr_usize(),
                                        *ic_epoch,
                                        caller_realm_addr,
                                    ) {
                                        if let LeafFastPath::ReturnThisPropAt(arr_ic_idx) =
                                            unsafe { (*target_cb).leaf_fast_path }
                                            && let Some(idx) = unsafe {
                                                ctx.vm.stack.stack.get_unchecked(a0_idx).as_i32()
                                            }
                                            && idx >= 0
                                        {
                                            let arr_ic = unsafe {
                                                (&(*target_cb).ic)
                                                    .get_unchecked(arr_ic_idx as usize)
                                            };
                                            if let Some(s) = arr_ic.lookup_own_data_slot(
                                                target_o.shape().to_addr_usize(),
                                                *ic_epoch,
                                            ) && let Some(arr) = unsafe {
                                                target_o
                                                    .properties()
                                                    .storage
                                                    .get_unchecked(s)
                                                    .as_object_borrowed()
                                            } && arr.is_array()
                                                && let Some(res) = unsafe {
                                                    arr.as_ref_fast()
                                                        .properties()
                                                        .get_dense_property(idx as u32)
                                                }
                                            {
                                                return Some(res);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        try_exec_leaf_method_complex(
                            cb_ptr,
                            obj_ref,
                            arg0_idx,
                            arg1_idx,
                            caller_realm_addr,
                            ic_epoch,
                            ctx,
                        )
                    }
                    #[cfg(not(feature = "jsvalue-enum"))]
                    LeafFastPath::ThisPropArrayPop(prop_ic_idx, pop_ic_idx) => {
                        let p_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic_idx as usize) };
                        let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(pop_ic_idx as usize) };
                        let obj = unsafe { obj_ref.as_ref_fast() };
                        if let Some(slot) =
                            p_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)
                        {
                            let v = unsafe { obj.properties().storage.get_unchecked(slot) };
                            if let Some(target_obj) = v.as_object_borrowed()
                                && !target_obj.is_array()
                            {
                                let target_o = unsafe { target_obj.as_ref_fast() };
                                if let Some((target_cb, _)) = m_ic.lookup_fast_method(
                                    target_o.shape().to_addr_usize(),
                                    *ic_epoch,
                                    caller_realm_addr,
                                ) && let LeafFastPath::ReturnThisPropLength(arr_ic_idx) =
                                    unsafe { (*target_cb).leaf_fast_path }
                                {
                                    let arr_ic = unsafe {
                                        (&(*target_cb).ic).get_unchecked(arr_ic_idx as usize)
                                    };
                                    if let Some(s) = arr_ic.lookup_own_data_slot(
                                        target_o.shape().to_addr_usize(),
                                        *ic_epoch,
                                    ) && let Some(arr) = unsafe {
                                        target_o
                                            .properties()
                                            .storage
                                            .get_unchecked(s)
                                            .as_object_borrowed()
                                    } && arr.is_array()
                                    {
                                        return Some(unsafe {
                                            arr.as_ref_fast()
                                                .properties()
                                                .storage
                                                .get_unchecked(0)
                                                .clone()
                                        });
                                    }
                                }
                            }
                        }
                        try_exec_leaf_method_complex(
                            cb_ptr,
                            obj_ref,
                            arg0_idx,
                            arg1_idx,
                            caller_realm_addr,
                            ic_epoch,
                            ctx,
                        )
                    }
                    _ => try_exec_leaf_method_complex(
                        cb_ptr,
                        obj_ref,
                        arg0_idx,
                        arg1_idx,
                        caller_realm_addr,
                        ic_epoch,
                        ctx,
                    ),
                }
            }

            #[inline(never)]
            fn try_exec_leaf_method_complex(
                cb_ptr: *const CodeBlock,
                obj_ref: &JsObject,
                arg0_idx: Option<usize>,
                arg1_idx: Option<usize>,
                caller_realm_addr: usize,
                ic_epoch: &mut u64,
                ctx: &mut Context,
            ) -> Option<JsValue> {
                #[inline(always)]
                fn read_global_fast(
                    cb_ptr: *const CodeBlock,
                    bind_idx: u16,
                    global_ic: u16,
                    ic_epoch: u64,
                    ctx: &Context,
                ) -> Option<JsValue> {
                    let locator = unsafe { (&(*cb_ptr).bindings).get_unchecked(bind_idx as usize) };
                    if !locator.is_global() {
                        return None;
                    }
                    let frame = ctx.vm.frame();
                    let global_env = frame.realm.environment();
                    if global_env.with() || global_env.poisoned() {
                        return None;
                    }
                    let g_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(global_ic as usize) };
                    if !g_ic.is_absent_from_global_lexical(&frame.realm) {
                        return None;
                    }
                    let global_obj = frame.realm.global_object();
                    unsafe {
                        global_obj.with_ref_fast(|obj| {
                            if let Some(slot_idx) =
                                g_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                            {
                                return Some(
                                    obj.properties().storage.get_unchecked(slot_idx).clone(),
                                );
                            }
                            let (slot, val) =
                                g_ic.get_value_fast(obj, ic_epoch, &ctx.vm.megamorphic_cache)?;
                            if slot.attributes.has_get() && val.is_object() {
                                return None;
                            }
                            Some(val)
                        })
                    }
                }

                #[inline(always)]
                fn read_global_i32_fast(
                    cb_ptr: *const CodeBlock,
                    bind_idx: u16,
                    global_ic: u16,
                    ic_epoch: u64,
                    ctx: &Context,
                ) -> Option<i32> {
                    let locator = unsafe { (&(*cb_ptr).bindings).get_unchecked(bind_idx as usize) };
                    if !locator.is_global() {
                        return None;
                    }
                    let frame = ctx.vm.frame();
                    let global_env = frame.realm.environment();
                    if global_env.with() || global_env.poisoned() {
                        return None;
                    }
                    let g_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(global_ic as usize) };
                    if !g_ic.is_absent_from_global_lexical(&frame.realm) {
                        return None;
                    }
                    let global_obj = frame.realm.global_object();
                    unsafe {
                        global_obj.with_ref_fast(|obj| {
                            if let Some(slot_idx) =
                                g_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                            {
                                return obj.properties().storage.get_unchecked(slot_idx).as_i32();
                            }
                            let (slot, val) =
                                g_ic.get_value_fast(obj, ic_epoch, &ctx.vm.megamorphic_cache)?;
                            if slot.attributes.has_get() && val.is_object() {
                                return None;
                            }
                            val.as_i32()
                        })
                    }
                }

                #[inline(always)]
                fn read_global_prop_fast(
                    cb_ptr: *const CodeBlock,
                    bind_idx: u16,
                    global_ic: u16,
                    prop_ic: u16,
                    ic_epoch: u64,
                    ctx: &Context,
                ) -> Option<JsValue> {
                    let locator = unsafe { (&(*cb_ptr).bindings).get_unchecked(bind_idx as usize) };
                    if !locator.is_global() {
                        return None;
                    }
                    let frame = ctx.vm.frame();
                    let global_env = frame.realm.environment();
                    if global_env.with() || global_env.poisoned() {
                        return None;
                    }
                    let g_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(global_ic as usize) };
                    if !g_ic.is_absent_from_global_lexical(&frame.realm) {
                        return None;
                    }
                    let p_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic as usize) };
                    let global_obj = frame.realm.global_object();
                    unsafe {
                        global_obj.with_ref_fast(|g_erased| {
                            if let Some(g_slot) = g_ic
                                .lookup_own_data_slot(g_erased.shape().to_addr_usize(), ic_epoch)
                            {
                                let g_val = g_erased.properties().storage.get_unchecked(g_slot);
                                if let Some(gobj) = g_val.as_object_borrowed() {
                                    return gobj.with_ref_fast(|obj| {
                                        if let Some(p_slot) = p_ic.lookup_own_data_slot(
                                            obj.shape().to_addr_usize(),
                                            ic_epoch,
                                        ) {
                                            return Some(
                                                obj.properties()
                                                    .storage
                                                    .get_unchecked(p_slot)
                                                    .clone(),
                                            );
                                        }
                                        let (slot, val) = p_ic.get_value_fast(
                                            obj,
                                            ic_epoch,
                                            &ctx.vm.megamorphic_cache,
                                        )?;
                                        if slot.attributes.has_get() && val.is_object() {
                                            return None;
                                        }
                                        Some(val)
                                    });
                                }
                                return None;
                            }
                            let (g_slot, gval) =
                                g_ic.get_value_fast(g_erased, ic_epoch, &ctx.vm.megamorphic_cache)?;
                            if g_slot.attributes.has_get() && gval.is_object() {
                                return None;
                            }
                            let gobj = gval.as_object_borrowed()?;
                            gobj.with_ref_fast(|obj| {
                                let (slot, val) =
                                    p_ic.get_value_fast(obj, ic_epoch, &ctx.vm.megamorphic_cache)?;
                                if slot.attributes.has_get() && val.is_object() {
                                    return None;
                                }
                                Some(val)
                            })
                        })
                    }
                }

                #[inline(always)]
                fn read_own_or_fast_val(
                    obj: &crate::object::Object<crate::object::ErasedObjectData>,
                    ic: &InlineCache,
                    ic_epoch: u64,
                    mega: &inline_cache::MegamorphicCache,
                ) -> Option<JsValue> {
                    if let Some(slot_idx) =
                        ic.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                    {
                        return Some(unsafe {
                            obj.properties().storage.get_unchecked(slot_idx).clone()
                        });
                    }
                    let (slot, val) = ic.get_value_fast(obj, ic_epoch, mega)?;
                    if !slot.attributes.has_get() || !val.is_object() {
                        Some(val)
                    } else {
                        None
                    }
                }

                match unsafe { (*cb_ptr).leaf_fast_path } {
                    LeafFastPath::SetThisPropBool(ic_idx, val_b) => {
                        let prop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ic_idx as usize) };
                        let old_opt: Option<JsValue> = unsafe {
                            obj_ref.with_mut_fast(|obj| {
                                let shape_addr = obj.shape().to_addr_usize();
                                let slot_idx = if let Some(si) =
                                    prop_ic.lookup_own_writable_slot(shape_addr, *ic_epoch)
                                {
                                    si
                                } else {
                                    let slot = prop_ic.get_slot_fast::<true>(
                                        obj.shape(),
                                        *ic_epoch,
                                        &ctx.vm.megamorphic_cache,
                                    )?;
                                    if slot.attributes.is_accessor_descriptor()
                                        || slot.attributes.contains(SlotAttributes::PROTOTYPE)
                                    {
                                        return None;
                                    }
                                    slot.index as usize
                                };
                                if obj.is_prototype.get() {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                debug_assert!(slot_idx < obj.properties.storage.len());
                                Some(std::mem::replace(
                                    obj.properties.storage.get_unchecked_mut(slot_idx),
                                    JsValue::new(val_b),
                                ))
                            })
                        };
                        if let Some(old) = old_opt {
                            if old.is_pointer() {
                                drop_js_value_cold(old);
                            } else {
                                std::mem::forget(old);
                            }
                            Some(JsValue::undefined())
                        } else {
                            None
                        }
                    }
                    LeafFastPath::SetThisPropArg0(ic_idx) => {
                        let a0_idx = arg0_idx?;
                        let prop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ic_idx as usize) };
                        let val = unsafe { ctx.vm.stack.stack.get_unchecked(a0_idx).clone() };
                        let old_opt: Option<JsValue> = unsafe {
                            obj_ref.with_mut_fast(|obj| {
                                let slot = prop_ic.get_slot_fast::<true>(
                                    obj.shape(),
                                    *ic_epoch,
                                    &ctx.vm.megamorphic_cache,
                                )?;
                                if slot.attributes.is_accessor_descriptor()
                                    || slot.attributes.contains(SlotAttributes::PROTOTYPE)
                                {
                                    return None;
                                }
                                if obj.is_prototype.get() {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                let slot_idx = slot.index as usize;
                                debug_assert!(slot_idx < obj.properties.storage.len());
                                Some(std::mem::replace(
                                    obj.properties.storage.get_unchecked_mut(slot_idx),
                                    val,
                                ))
                            })
                        };
                        if let Some(old) = old_opt {
                            if old.is_pointer() {
                                drop_js_value_cold(old);
                            } else {
                                std::mem::forget(old);
                            }
                            Some(JsValue::undefined())
                        } else {
                            None
                        }
                    }
                    LeafFastPath::SubArgs { .. } => None,
                    LeafFastPath::SetThisPropI32(ic_idx, val_i) => {
                        let prop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ic_idx as usize) };
                        let old_opt: Option<JsValue> = unsafe {
                            obj_ref.with_mut_fast(|obj| {
                                let slot = prop_ic.get_slot_fast::<true>(
                                    obj.shape(),
                                    *ic_epoch,
                                    &ctx.vm.megamorphic_cache,
                                )?;
                                if slot.attributes.is_accessor_descriptor()
                                    || slot.attributes.contains(SlotAttributes::PROTOTYPE)
                                {
                                    return None;
                                }
                                if obj.is_prototype.get() {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                let slot_idx = slot.index as usize;
                                debug_assert!(slot_idx < obj.properties.storage.len());
                                Some(std::mem::replace(
                                    obj.properties.storage.get_unchecked_mut(slot_idx),
                                    JsValue::new(val_i),
                                ))
                            })
                        };
                        if let Some(old) = old_opt {
                            if old.is_pointer() {
                                drop_js_value_cold(old);
                            } else {
                                std::mem::forget(old);
                            }
                            Some(JsValue::undefined())
                        } else {
                            None
                        }
                    }
                    LeafFastPath::SetThisPropGlobal {
                        bind_idx,
                        global_ic,
                        set_ic,
                    } => {
                        let val = read_global_fast(cb_ptr, bind_idx, global_ic, *ic_epoch, ctx)?;
                        let prop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(set_ic as usize) };
                        let old_opt: Option<JsValue> = unsafe {
                            obj_ref.with_mut_fast(|obj| {
                                let slot = prop_ic.get_slot_fast::<true>(
                                    obj.shape(),
                                    *ic_epoch,
                                    &ctx.vm.megamorphic_cache,
                                )?;
                                if slot.attributes.is_accessor_descriptor()
                                    || slot.attributes.contains(SlotAttributes::PROTOTYPE)
                                {
                                    return None;
                                }
                                if obj.is_prototype.get() {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                let slot_idx = slot.index as usize;
                                debug_assert!(slot_idx < obj.properties.storage.len());
                                Some(std::mem::replace(
                                    obj.properties.storage.get_unchecked_mut(slot_idx),
                                    val,
                                ))
                            })
                        };
                        if let Some(old) = old_opt {
                            if old.is_pointer() {
                                drop_js_value_cold(old);
                            } else {
                                std::mem::forget(old);
                            }
                            Some(JsValue::undefined())
                        } else {
                            None
                        }
                    }
                    LeafFastPath::BitOpThisPropGlobal {
                        get_ic,
                        bind_idx,
                        global_ic,
                        set_ic,
                        is_and,
                    } => {
                        let rhs =
                            read_global_i32_fast(cb_ptr, bind_idx, global_ic, *ic_epoch, ctx)?;
                        let g_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(get_ic as usize) };
                        let s_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(set_ic as usize) };
                        unsafe {
                            obj_ref.with_mut_fast(|obj| {
                                let shape_addr = obj.shape().to_addr_usize();
                                let slot_idx = if let Some(gi) =
                                    g_ic.lookup_own_data_slot(shape_addr, *ic_epoch)
                                    && let Some(si) =
                                        s_ic.lookup_own_writable_slot(shape_addr, *ic_epoch)
                                    && gi == si
                                {
                                    gi
                                } else {
                                    let shape = obj.shape();
                                    let gslot = g_ic.get_slot_fast::<false>(
                                        shape,
                                        *ic_epoch,
                                        &ctx.vm.megamorphic_cache,
                                    )?;
                                    let sslot = s_ic.get_slot_fast::<true>(
                                        shape,
                                        *ic_epoch,
                                        &ctx.vm.megamorphic_cache,
                                    )?;
                                    if gslot.attributes.is_accessor_descriptor()
                                        || gslot.attributes.contains(SlotAttributes::PROTOTYPE)
                                        || sslot.attributes.is_accessor_descriptor()
                                        || sslot.attributes.contains(SlotAttributes::PROTOTYPE)
                                        || gslot.index != sslot.index
                                    {
                                        return None;
                                    }
                                    gslot.index as usize
                                };
                                debug_assert!(slot_idx < obj.properties.storage.len());
                                let cur =
                                    obj.properties.storage.get_unchecked(slot_idx).as_i32()?;
                                let next = if is_and { cur & rhs } else { cur | rhs };
                                if obj.is_prototype.get() {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                std::ptr::write(
                                    obj.properties.storage.as_mut_ptr().add(slot_idx),
                                    JsValue::new(next),
                                );
                                Some(JsValue::undefined())
                            })
                        }
                    }
                    LeafFastPath::BitTestOrEqThisPropGlobals {
                        get_ic,
                        mask_bind,
                        mask_ic,
                        eq_bind,
                        eq_ic,
                    } => {
                        let mask =
                            read_global_i32_fast(cb_ptr, mask_bind, mask_ic, *ic_epoch, ctx)?;
                        let prop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(get_ic as usize) };
                        let cur = unsafe {
                            obj_ref.with_ref_fast(|obj| {
                                if let Some(slot_idx) = prop_ic
                                    .lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)
                                {
                                    return obj
                                        .properties()
                                        .storage
                                        .get_unchecked(slot_idx)
                                        .as_i32();
                                }
                                let (slot, val) = prop_ic.get_value_fast(
                                    obj,
                                    *ic_epoch,
                                    &ctx.vm.megamorphic_cache,
                                )?;
                                if slot.attributes.has_get() && val.is_object() {
                                    return None;
                                }
                                val.as_i32()
                            })
                        }?;
                        if (cur & mask) != 0 {
                            return Some(JsValue::new(true));
                        }
                        let eq_i = read_global_i32_fast(cb_ptr, eq_bind, eq_ic, *ic_epoch, ctx)?;
                        Some(JsValue::new(cur == eq_i))
                    }
                    LeafFastPath::ThisPropNotEqGlobalProp {
                        this_ic,
                        bind_idx,
                        global_ic,
                        prop_ic,
                    } => {
                        let rhs = read_global_prop_fast(
                            cb_ptr, bind_idx, global_ic, prop_ic, *ic_epoch, ctx,
                        )?;
                        let t_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(this_ic as usize) };
                        unsafe {
                            obj_ref.with_ref_fast(|obj| {
                                if let Some(slot_idx) = t_ic
                                    .lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)
                                {
                                    return obj
                                        .properties()
                                        .storage
                                        .get_unchecked(slot_idx)
                                        .equals_fast_bool(&rhs)
                                        .map(|eq| JsValue::new(!eq));
                                }
                                let (slot, val) =
                                    t_ic.get_value_fast(obj, *ic_epoch, &ctx.vm.megamorphic_cache)?;
                                if slot.attributes.has_get() && val.is_object() {
                                    return None;
                                }
                                val.equals_fast_bool(&rhs).map(|eq| JsValue::new(!eq))
                            })
                        }
                    }
                    LeafFastPath::SetThisPropGlobalProp {
                        bind_idx,
                        global_ic,
                        prop_ic,
                        set_ic,
                    } => {
                        let val = read_global_prop_fast(
                            cb_ptr, bind_idx, global_ic, prop_ic, *ic_epoch, ctx,
                        )?;
                        let s_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(set_ic as usize) };
                        let old_opt: Option<JsValue> = unsafe {
                            obj_ref.with_mut_fast(|obj| {
                                let shape_addr = obj.shape().to_addr_usize();
                                let slot_idx = if let Some(si) =
                                    s_ic.lookup_own_writable_slot(shape_addr, *ic_epoch)
                                {
                                    si
                                } else {
                                    let slot = s_ic.get_slot_fast::<true>(
                                        obj.shape(),
                                        *ic_epoch,
                                        &ctx.vm.megamorphic_cache,
                                    )?;
                                    if slot.attributes.is_accessor_descriptor()
                                        || slot.attributes.contains(SlotAttributes::PROTOTYPE)
                                    {
                                        return None;
                                    }
                                    slot.index as usize
                                };
                                if obj.is_prototype.get() {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                debug_assert!(slot_idx < obj.properties.storage.len());
                                Some(std::mem::replace(
                                    obj.properties.storage.get_unchecked_mut(slot_idx),
                                    val,
                                ))
                            })
                        };
                        if let Some(old) = old_opt {
                            if old.is_pointer() {
                                drop_js_value_cold(old);
                            } else {
                                std::mem::forget(old);
                            }
                            Some(JsValue::undefined())
                        } else {
                            None
                        }
                    }
                    LeafFastPath::TernaryThisPropEqGlobalProp {
                        this_ic,
                        bind_idx,
                        global_ic,
                        prop_ic,
                        true_ic,
                        false_ic,
                    } => {
                        let rhs = read_global_prop_fast(
                            cb_ptr, bind_idx, global_ic, prop_ic, *ic_epoch, ctx,
                        )?;
                        let c_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(this_ic as usize) };
                        unsafe {
                            obj_ref.with_ref_fast(|obj| {
                                let shape_addr = obj.shape().to_addr_usize();
                                let eq = if let Some(c_slot) =
                                    c_ic.lookup_own_data_slot(shape_addr, *ic_epoch)
                                {
                                    obj.properties()
                                        .storage
                                        .get_unchecked(c_slot)
                                        .equals_fast_bool(&rhs)?
                                } else {
                                    let (slot, val) = c_ic.get_value_fast(
                                        obj,
                                        *ic_epoch,
                                        &ctx.vm.megamorphic_cache,
                                    )?;
                                    if slot.attributes.has_get() && val.is_object() {
                                        return None;
                                    }
                                    val.equals_fast_bool(&rhs)?
                                };
                                let res_ic = (&(*cb_ptr).ic).get_unchecked(if eq {
                                    true_ic as usize
                                } else {
                                    false_ic as usize
                                });
                                read_own_or_fast_val(
                                    obj,
                                    res_ic,
                                    *ic_epoch,
                                    &ctx.vm.megamorphic_cache,
                                )
                            })
                        }
                    }
                    LeafFastPath::IncThisProp(get_ic_idx, set_ic_idx) => {
                        let get_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(get_ic_idx as usize) };
                        let set_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(set_ic_idx as usize) };
                        unsafe {
                            obj_ref.with_mut_fast(|obj| {
                                let gslot = get_ic.get_slot_fast::<false>(
                                    obj.shape(),
                                    *ic_epoch,
                                    &ctx.vm.megamorphic_cache,
                                )?;
                                let sslot = set_ic.get_slot_fast::<true>(
                                    obj.shape(),
                                    *ic_epoch,
                                    &ctx.vm.megamorphic_cache,
                                )?;
                                if gslot.attributes.is_accessor_descriptor()
                                    || gslot.attributes.contains(SlotAttributes::PROTOTYPE)
                                    || sslot.attributes.is_accessor_descriptor()
                                    || sslot.attributes.contains(SlotAttributes::PROTOTYPE)
                                    || gslot.index != sslot.index
                                {
                                    return None;
                                }
                                let slot_idx = gslot.index as usize;
                                debug_assert!(slot_idx < obj.properties.storage.len());
                                let cur =
                                    obj.properties.storage.get_unchecked(slot_idx).as_i32()?;
                                let next = cur.checked_add(1)?;
                                if obj.is_prototype.get() {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                std::ptr::write(
                                    obj.properties.storage.as_mut_ptr().add(slot_idx),
                                    JsValue::new(next),
                                );
                                Some(JsValue::new(next))
                            })
                        }
                    }
                    LeafFastPath::ThisPropArrayPush(prop_ic_idx, push_ic_idx) => {
                        let a0_idx = arg0_idx?;
                        let prop_ic =
                            unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic_idx as usize) };
                        let push_ic =
                            unsafe { (&(*cb_ptr).ic).get_unchecked(push_ic_idx as usize) };
                        #[cfg(not(feature = "jsvalue-enum"))]
                        let fast_mid_bits = unsafe {
                            obj_ref.with_ref_fast(|obj| {
                                let slot = prop_ic
                                    .lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)?;
                                let v = obj.properties().storage.get_unchecked(slot);
                                v.is_object().then(|| v.to_raw_bits())
                            })
                        };
                        #[cfg(not(feature = "jsvalue-enum"))]
                        if let Some(mid_bits) = fast_mid_bits {
                            let mid_val = unsafe { JsValue::from_raw_bits_borrowed(mid_bits) };
                            let arr_obj = mid_val.as_object_borrowed()?;
                            if !arr_obj.is_array() {
                                let shape_addr =
                                    unsafe { arr_obj.with_ref_fast(|o| o.shape().to_addr_usize()) };
                                if let Some(entry) = push_ic.lookup_fast_slot(shape_addr, *ic_epoch)
                                    && !entry.fast_cb.is_null()
                                    && push_ic.fast_realm_matches(caller_realm_addr)
                                {
                                    let target_cb = entry.fast_cb;
                                    if !matches!(
                                        unsafe { (*target_cb).leaf_fast_path },
                                        LeafFastPath::None
                                            | LeafFastPath::ForwardThisPropCall1 { .. }
                                    ) && try_exec_leaf_method_on_obj_outline(
                                        target_cb,
                                        &arr_obj,
                                        Some(a0_idx),
                                        None,
                                        caller_realm_addr,
                                        ic_epoch,
                                        ctx,
                                    )
                                    .is_some()
                                    {
                                        return Some(JsValue::undefined());
                                    }
                                }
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
                            let is_array_push = if let Some(entry) =
                                push_ic.lookup_fast_slot(default_array_shape, *ic_epoch)
                                && entry.proto_depth > 0
                                && !entry.slot_attrs.has_get()
                                && !entry.proto_val.is_empty()
                            {
                                if ctx.vm.array_methods_epoch.get() == *ic_epoch
                                    && ctx.vm.array_methods_realm.get() == caller_realm_addr
                                    && !ctx.vm.array_push_bits.get().is_empty()
                                {
                                    entry.proto_val == ctx.vm.array_push_bits.get()
                                } else {
                                    let native_call: fn(
                                        &JsObject,
                                        usize,
                                        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                    ) -> JsResult<
                                        crate::object::internal_methods::CallValue,
                                    > = crate::native_function::native_function_call;
                                    let array_push: crate::native_function::NativeFunctionPointer =
                                        crate::builtins::Array::push;
                                    let mv =
                                        unsafe { JsValue::from_raw_bits_borrowed(entry.proto_val) };
                                    let ok = mv.as_object_borrowed().is_some_and(|fo| {
                                        std::ptr::fn_addr_eq(fo.vtable().__call__, native_call)
                                            && fo
                                                .downcast_ref::<crate::native_function::NativeFunctionObject>()
                                                .is_some_and(|nf| {
                                                    nf.constructor.is_none()
                                                        && nf.f.as_fn_ptr().is_some_and(|p| {
                                                            std::ptr::fn_addr_eq(p, array_push)
                                                        })
                                                })
                                    });
                                    if ok {
                                        if ctx.vm.array_methods_epoch.get() != *ic_epoch
                                            || ctx.vm.array_methods_realm.get() != caller_realm_addr
                                        {
                                            ctx.vm.array_methods_epoch.set(*ic_epoch);
                                            ctx.vm.array_methods_realm.set(caller_realm_addr);
                                            ctx.vm
                                                .array_pop_bits
                                                .set(crate::value::RawJsValueBits::EMPTY);
                                        }
                                        ctx.vm.array_push_bits.set(entry.proto_val);
                                    }
                                    ok
                                }
                            } else {
                                let native_call: fn(
                                    &JsObject,
                                    usize,
                                    &mut crate::object::internal_methods::InternalMethodCallContext<
                                        '_,
                                    >,
                                ) -> JsResult<
                                    crate::object::internal_methods::CallValue,
                                > = crate::native_function::native_function_call;
                                let array_push: crate::native_function::NativeFunctionPointer =
                                    crate::builtins::Array::push;
                                unsafe {
                                    arr_obj.with_ref_fast(|arr_b| {
                                        if arr_b.shape().to_addr_usize() != default_array_shape {
                                            return false;
                                        }
                                        push_ic
                                            .with_value_ref(arr_b, |slot, mv| {
                                                if slot.attributes.has_get() {
                                                    return false;
                                                }
                                                let Some(fo) = mv.as_object_borrowed() else {
                                                    return false;
                                                };
                                                if !std::ptr::fn_addr_eq(
                                                    fo.vtable().__call__,
                                                    native_call,
                                                ) {
                                                    return false;
                                                }
                                                let Some(nf) = fo.downcast_ref::<crate::native_function::NativeFunctionObject>() else {
                                                    return false;
                                                };
                                                nf.constructor.is_none()
                                                    && nf.f.as_fn_ptr().is_some_and(|p| {
                                                        std::ptr::fn_addr_eq(p, array_push)
                                                    })
                                            })
                                            .unwrap_or(false)
                                    })
                                }
                            };
                            if !is_array_push
                                || !crate::builtins::Array::array_proto_chain_has_no_indices(ctx)
                            {
                                return None;
                            }
                            let arg_val = unsafe { ctx.vm.stack.stack.get_unchecked(a0_idx) };
                            let arr_b = unsafe { arr_obj.as_mut_fast() };
                            if !arr_b.extensible
                                || arr_b.shape().to_addr_usize() != default_array_shape
                            {
                                return None;
                            }
                            let was_proto = arr_b.is_prototype.get();
                            let props = arr_b.properties_mut();
                            let cur_len = props.storage[0]
                                .as_i32()
                                .and_then(|n| u32::try_from(n).ok())?;
                            if props.indexed_properties.dense_len() == Some(cur_len as usize)
                                && let Some(new_len) = cur_len.checked_add(1)
                                && props.indexed_properties.push_dense(arg_val)
                            {
                                props.storage[0] = new_len.into();
                                if was_proto {
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                return Some(JsValue::undefined());
                            }
                            return None;
                        }
                        None
                    }
                    LeafFastPath::ThisPropArrayPop(prop_ic_idx, pop_ic_idx) => {
                        let prop_ic =
                            unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic_idx as usize) };
                        let pop_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(pop_ic_idx as usize) };
                        #[cfg(not(feature = "jsvalue-enum"))]
                        let fast_mid_bits = unsafe {
                            obj_ref.with_ref_fast(|obj| {
                                let slot = prop_ic
                                    .lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)?;
                                let v = obj.properties().storage.get_unchecked(slot);
                                v.is_object().then(|| v.to_raw_bits())
                            })
                        };
                        #[cfg(not(feature = "jsvalue-enum"))]
                        if let Some(mid_bits) = fast_mid_bits {
                            let mid_val = unsafe { JsValue::from_raw_bits_borrowed(mid_bits) };
                            let arr_obj = mid_val.as_object_borrowed()?;
                            if !arr_obj.is_array() {
                                let shape_addr =
                                    unsafe { arr_obj.with_ref_fast(|o| o.shape().to_addr_usize()) };
                                if let Some(entry) = pop_ic.lookup_fast_slot(shape_addr, *ic_epoch)
                                    && !entry.fast_cb.is_null()
                                    && pop_ic.fast_realm_matches(caller_realm_addr)
                                {
                                    let target_cb = entry.fast_cb;
                                    if !matches!(
                                        unsafe { (*target_cb).leaf_fast_path },
                                        LeafFastPath::None
                                            | LeafFastPath::ThisPropArrayPop(_, _)
                                            | LeafFastPath::ForwardThisPropCall1 { .. }
                                    ) {
                                        return try_exec_leaf_method_on_obj_outline(
                                            target_cb,
                                            &arr_obj,
                                            None,
                                            None,
                                            caller_realm_addr,
                                            ic_epoch,
                                            ctx,
                                        );
                                    }
                                }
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
                            let is_array_pop = if let Some(entry) =
                                pop_ic.lookup_fast_slot(default_array_shape, *ic_epoch)
                                && entry.proto_depth > 0
                                && !entry.slot_attrs.has_get()
                                && !entry.proto_val.is_empty()
                            {
                                if ctx.vm.array_methods_epoch.get() == *ic_epoch
                                    && ctx.vm.array_methods_realm.get() == caller_realm_addr
                                    && !ctx.vm.array_pop_bits.get().is_empty()
                                {
                                    entry.proto_val == ctx.vm.array_pop_bits.get()
                                } else {
                                    let native_call: fn(
                                        &JsObject,
                                        usize,
                                        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                    ) -> JsResult<
                                        crate::object::internal_methods::CallValue,
                                    > = crate::native_function::native_function_call;
                                    let array_pop: crate::native_function::NativeFunctionPointer =
                                        crate::builtins::Array::pop;
                                    let mv =
                                        unsafe { JsValue::from_raw_bits_borrowed(entry.proto_val) };
                                    let ok = mv.as_object_borrowed().is_some_and(|fo| {
                                        std::ptr::fn_addr_eq(fo.vtable().__call__, native_call)
                                            && fo
                                                .downcast_ref::<crate::native_function::NativeFunctionObject>()
                                                .is_some_and(|nf| {
                                                    nf.constructor.is_none()
                                                        && nf.f.as_fn_ptr().is_some_and(|p| {
                                                            std::ptr::fn_addr_eq(p, array_pop)
                                                        })
                                                })
                                    });
                                    if ok {
                                        if ctx.vm.array_methods_epoch.get() != *ic_epoch
                                            || ctx.vm.array_methods_realm.get() != caller_realm_addr
                                        {
                                            ctx.vm.array_methods_epoch.set(*ic_epoch);
                                            ctx.vm.array_methods_realm.set(caller_realm_addr);
                                            ctx.vm
                                                .array_push_bits
                                                .set(crate::value::RawJsValueBits::EMPTY);
                                        }
                                        ctx.vm.array_pop_bits.set(entry.proto_val);
                                    }
                                    ok
                                }
                            } else {
                                let native_call: fn(
                                    &JsObject,
                                    usize,
                                    &mut crate::object::internal_methods::InternalMethodCallContext<
                                        '_,
                                    >,
                                ) -> JsResult<
                                    crate::object::internal_methods::CallValue,
                                > = crate::native_function::native_function_call;
                                let array_pop: crate::native_function::NativeFunctionPointer =
                                    crate::builtins::Array::pop;
                                unsafe {
                                    arr_obj.with_ref_fast(|arr_b| {
                                        if arr_b.shape().to_addr_usize() != default_array_shape {
                                            return false;
                                        }
                                        pop_ic
                                            .with_value_ref(arr_b, |slot, mv| {
                                                if slot.attributes.has_get() {
                                                    return false;
                                                }
                                                let Some(fo) = mv.as_object_borrowed() else {
                                                    return false;
                                                };
                                                if !std::ptr::fn_addr_eq(
                                                    fo.vtable().__call__,
                                                    native_call,
                                                ) {
                                                    return false;
                                                }
                                                let Some(nf) = fo.downcast_ref::<crate::native_function::NativeFunctionObject>() else {
                                                    return false;
                                                };
                                                nf.constructor.is_none()
                                                    && nf.f.as_fn_ptr().is_some_and(|p| {
                                                        std::ptr::fn_addr_eq(p, array_pop)
                                                    })
                                            })
                                            .unwrap_or(false)
                                    })
                                }
                            };
                            if !is_array_pop
                                || !crate::builtins::Array::array_proto_chain_has_no_indices(ctx)
                            {
                                return None;
                            }
                            let arr_b = unsafe { arr_obj.as_mut_fast() };
                            if !arr_b.extensible
                                || arr_b.shape().to_addr_usize() != default_array_shape
                            {
                                return None;
                            }
                            let was_proto = arr_b.is_prototype.get();
                            let props = arr_b.properties_mut();
                            let cur_len = props.storage[0]
                                .as_i32()
                                .and_then(|n| u32::try_from(n).ok())?;
                            if cur_len == 0 {
                                return Some(JsValue::undefined());
                            }
                            if props.indexed_properties.dense_len() == Some(cur_len as usize) {
                                let val = props.indexed_properties.pop_dense()?;
                                props.storage[0] = (cur_len - 1).into();
                                if was_proto {
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                return Some(val);
                            }
                            return None;
                        }
                        None
                    }
                    LeafFastPath::ForwardThisPropCall1 { prop_ic, method_ic } => {
                        let a0_idx = arg0_idx?;
                        let p_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic as usize) };
                        let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(method_ic as usize) };
                        #[cfg(not(feature = "jsvalue-enum"))]
                        let fast_mid_bits = {
                            let obj = unsafe { obj_ref.as_ref_fast() };
                            p_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)
                                .and_then(|slot| {
                                    let v = unsafe { obj.properties().storage.get_unchecked(slot) };
                                    v.is_object().then(|| v.to_raw_bits())
                                })
                        };
                        #[cfg(not(feature = "jsvalue-enum"))]
                        if let Some(mid_bits) = fast_mid_bits {
                            let mid_val = unsafe { JsValue::from_raw_bits_borrowed(mid_bits) };
                            let target_obj = mid_val.as_object_borrowed()?;
                            let shape_addr =
                                unsafe { target_obj.as_ref_fast().shape().to_addr_usize() };
                            if let Some((target_cb, _)) =
                                m_ic.lookup_fast_method(shape_addr, *ic_epoch, caller_realm_addr)
                            {
                                match unsafe { (*target_cb).leaf_fast_path } {
                                    LeafFastPath::None
                                    | LeafFastPath::ForwardThisPropCall1 { .. }
                                    | LeafFastPath::ThisPropArrayPop(_, _) => {}
                                    LeafFastPath::ThisPropArrayPush(_, _) => {
                                        return try_exec_leaf_method_complex(
                                            target_cb,
                                            &target_obj,
                                            Some(a0_idx),
                                            None,
                                            caller_realm_addr,
                                            ic_epoch,
                                            ctx,
                                        );
                                    }
                                    _ => {
                                        return try_exec_leaf_method_on_obj_outline(
                                            target_cb,
                                            &target_obj,
                                            Some(a0_idx),
                                            None,
                                            caller_realm_addr,
                                            ic_epoch,
                                            ctx,
                                        );
                                    }
                                }
                            }
                        }
                        None
                    }
                    LeafFastPath::CompareArgsProp {
                        prop_ic0,
                        prop_ic1,
                        op,
                    } => {
                        let a0_idx = arg0_idx?;
                        let a1_idx = arg1_idx?;
                        let ic0 = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic0 as usize) };
                        let ic1 = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic1 as usize) };
                        let o0 = unsafe { ctx.vm.stack.stack.get_unchecked(a0_idx) }
                            .as_object_borrowed()?;
                        let v0 = unsafe {
                            o0.with_ref_fast(|obj| {
                                read_own_or_fast_val(obj, ic0, *ic_epoch, &ctx.vm.megamorphic_cache)
                            })
                        }?;
                        drop(o0);
                        let o1 = unsafe { ctx.vm.stack.stack.get_unchecked(a1_idx) }
                            .as_object_borrowed()?;
                        let v1 = unsafe {
                            o1.with_ref_fast(|obj| {
                                read_own_or_fast_val(obj, ic1, *ic_epoch, &ctx.vm.megamorphic_cache)
                            })
                        }?;
                        drop(o1);
                        if let (Some(l), Some(r)) = (v0.as_i32(), v1.as_i32()) {
                            let b = match op {
                                0 => l < r,
                                1 => l > r,
                                2 => l <= r,
                                _ => l >= r,
                            };
                            return Some(JsValue::new(b));
                        }
                        if let (Some(l), Some(r)) = (v0.as_number_cheap(), v1.as_number_cheap()) {
                            let b = match op {
                                0 => l < r,
                                1 => l > r,
                                2 => l <= r,
                                _ => l >= r,
                            };
                            return Some(JsValue::new(b));
                        }
                        None
                    }
                    #[cfg(not(feature = "jsvalue-enum"))]
                    LeafFastPath::CopyThisMethodPropToThisMethodProp {
                        dst_m_ic,
                        src_m_ic,
                        src_p_ic,
                        dst_p_ic,
                    } => {
                        let shape_addr = unsafe { obj_ref.as_ref_fast().shape().to_addr_usize() };
                        let dm_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(dst_m_ic as usize) };
                        let sm_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(src_m_ic as usize) };
                        let (dst_cb, _) =
                            dm_ic.lookup_fast_method(shape_addr, *ic_epoch, caller_realm_addr)?;
                        let (src_cb, _) =
                            sm_ic.lookup_fast_method(shape_addr, *ic_epoch, caller_realm_addr)?;
                        let dst_leaf = unsafe { (*dst_cb).leaf_fast_path };
                        let src_leaf = unsafe { (*src_cb).leaf_fast_path };
                        // Zero-clone fast path when both methods are `TernaryThisPropEqGlobalProp`
                        // sharing the same condition (e.g. `this.output().value = this.input().value`).
                        if let (
                            LeafFastPath::TernaryThisPropEqGlobalProp {
                                this_ic: d_this_ic,
                                bind_idx: d_bind,
                                global_ic: d_gic,
                                prop_ic: d_pic,
                                true_ic: d_true,
                                false_ic: d_false,
                            },
                            LeafFastPath::TernaryThisPropEqGlobalProp {
                                this_ic: s_this_ic,
                                bind_idx: s_bind,
                                global_ic: s_gic,
                                prop_ic: s_pic,
                                true_ic: s_true,
                                false_ic: s_false,
                            },
                        ) = (dst_leaf, src_leaf)
                        {
                            let frame = ctx.vm.frame();
                            let global_env = frame.realm.environment();
                            if !global_env.with()
                                && !global_env.poisoned()
                                && unsafe {
                                    (&(*dst_cb).bindings)
                                        .get_unchecked(d_bind as usize)
                                        .is_global()
                                        && (&(*src_cb).bindings)
                                            .get_unchecked(s_bind as usize)
                                            .is_global()
                                }
                            {
                                let dg_ic =
                                    unsafe { (&(*dst_cb).ic).get_unchecked(d_gic as usize) };
                                let dp_g = unsafe { (&(*dst_cb).ic).get_unchecked(d_pic as usize) };
                                let sg_ic =
                                    unsafe { (&(*src_cb).ic).get_unchecked(s_gic as usize) };
                                let sp_g = unsafe { (&(*src_cb).ic).get_unchecked(s_pic as usize) };
                                if dg_ic.is_absent_from_global_lexical(&frame.realm)
                                    && sg_ic.is_absent_from_global_lexical(&frame.realm)
                                {
                                    let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
                                    let gsh = gobj.shape().to_addr_usize();
                                    let g_storage = &gobj.properties().storage;
                                    if let Some(dgs) = dg_ic.lookup_own_data_slot(gsh, *ic_epoch)
                                        && let Some(dmid) = unsafe { g_storage.get_unchecked(dgs) }
                                            .as_object_borrowed()
                                        && let Some(sgs) =
                                            sg_ic.lookup_own_data_slot(gsh, *ic_epoch)
                                        && let Some(smid) = unsafe { g_storage.get_unchecked(sgs) }
                                            .as_object_borrowed()
                                    {
                                        let dmo = unsafe { dmid.as_ref_fast() };
                                        let smo = unsafe { smid.as_ref_fast() };
                                        if let Some(dps) = dp_g.lookup_own_data_slot(
                                            dmo.shape().to_addr_usize(),
                                            *ic_epoch,
                                        ) && let Some(d_rhs) =
                                            unsafe { dmo.properties().storage.get_unchecked(dps) }
                                                .as_i32()
                                            && let Some(sps) = sp_g.lookup_own_data_slot(
                                                smo.shape().to_addr_usize(),
                                                *ic_epoch,
                                            )
                                            && let Some(s_rhs) = unsafe {
                                                smo.properties().storage.get_unchecked(sps)
                                            }
                                            .as_i32()
                                        {
                                            let dc_ic = unsafe {
                                                (&(*dst_cb).ic).get_unchecked(d_this_ic as usize)
                                            };
                                            let sc_ic = unsafe {
                                                (&(*src_cb).ic).get_unchecked(s_this_ic as usize)
                                            };
                                            let pair_bits = {
                                                let obj = unsafe { obj_ref.as_ref_fast() };
                                                let ost = &obj.properties().storage;
                                                if let Some(dcs) = dc_ic
                                                    .lookup_own_data_slot(shape_addr, *ic_epoch)
                                                    && let Some(d_lhs) =
                                                        unsafe { ost.get_unchecked(dcs) }.as_i32()
                                                    && let Some(scs) = sc_ic
                                                        .lookup_own_data_slot(shape_addr, *ic_epoch)
                                                    && let Some(s_lhs) =
                                                        unsafe { ost.get_unchecked(scs) }.as_i32()
                                                {
                                                    let dres_ic = unsafe {
                                                        (&(*dst_cb).ic).get_unchecked(
                                                            if d_lhs == d_rhs {
                                                                d_true as usize
                                                            } else {
                                                                d_false as usize
                                                            },
                                                        )
                                                    };
                                                    let sres_ic = unsafe {
                                                        (&(*src_cb).ic).get_unchecked(
                                                            if s_lhs == s_rhs {
                                                                s_true as usize
                                                            } else {
                                                                s_false as usize
                                                            },
                                                        )
                                                    };
                                                    if let Some(drs) = dres_ic
                                                        .lookup_own_data_slot(shape_addr, *ic_epoch)
                                                        && let Some(srs) = sres_ic
                                                            .lookup_own_data_slot(
                                                                shape_addr, *ic_epoch,
                                                            )
                                                    {
                                                        let dv = unsafe { ost.get_unchecked(drs) };
                                                        let sv = unsafe { ost.get_unchecked(srs) };
                                                        if dv.is_object() && sv.is_object() {
                                                            Some((
                                                                dv.to_raw_bits(),
                                                                sv.to_raw_bits(),
                                                            ))
                                                        } else {
                                                            None
                                                        }
                                                    } else {
                                                        None
                                                    }
                                                } else {
                                                    None
                                                }
                                            };
                                            if let Some((dst_bits, src_bits)) = pair_bits {
                                                let dst_v = unsafe {
                                                    JsValue::from_raw_bits_borrowed(dst_bits)
                                                };
                                                let src_v = unsafe {
                                                    JsValue::from_raw_bits_borrowed(src_bits)
                                                };
                                                let dst_obj = dst_v.as_object_borrowed()?;
                                                let src_obj = src_v.as_object_borrowed()?;
                                                let sp_ic = unsafe {
                                                    (&(*cb_ptr).ic).get_unchecked(src_p_ic as usize)
                                                };
                                                let dp_ic = unsafe {
                                                    (&(*cb_ptr).ic).get_unchecked(dst_p_ic as usize)
                                                };
                                                let val = {
                                                    let so = unsafe { src_obj.as_ref_fast() };
                                                    let s = sp_ic.lookup_own_data_slot(
                                                        so.shape().to_addr_usize(),
                                                        *ic_epoch,
                                                    )?;
                                                    unsafe {
                                                        so.properties()
                                                            .storage
                                                            .get_unchecked(s)
                                                            .clone()
                                                    }
                                                };
                                                let old = {
                                                    let do_obj = unsafe { dst_obj.as_mut_fast() };
                                                    if do_obj.is_prototype.get() {
                                                        return None;
                                                    }
                                                    let s = dp_ic.lookup_own_writable_slot(
                                                        do_obj.shape().to_addr_usize(),
                                                        *ic_epoch,
                                                    )?;
                                                    unsafe {
                                                        std::mem::replace(
                                                            do_obj
                                                                .properties
                                                                .storage
                                                                .get_unchecked_mut(s),
                                                            val,
                                                        )
                                                    }
                                                };
                                                if old.is_pointer() {
                                                    if boa_gc::finalizer_safe() {
                                                        unsafe {
                                                            old.drop_pointer_when_finalizer_safe()
                                                        };
                                                    } else {
                                                        drop_js_value_cold(old);
                                                    }
                                                } else {
                                                    std::mem::forget(old);
                                                }
                                                return Some(JsValue::undefined());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let is_pure_read = |l: LeafFastPath| {
                            matches!(
                                l,
                                LeafFastPath::ReturnThisProp(_)
                                    | LeafFastPath::TernaryThisPropEqGlobalProp { .. }
                            )
                        };
                        if !is_pure_read(dst_leaf) || !is_pure_read(src_leaf) {
                            return None;
                        }
                        let dst_val = try_exec_leaf_method_on_obj_outline(
                            dst_cb,
                            obj_ref,
                            None,
                            None,
                            caller_realm_addr,
                            ic_epoch,
                            ctx,
                        )?;
                        let src_val = try_exec_leaf_method_on_obj_outline(
                            src_cb,
                            obj_ref,
                            None,
                            None,
                            caller_realm_addr,
                            ic_epoch,
                            ctx,
                        )?;
                        let dst_obj = dst_val.as_object_borrowed()?;
                        let src_obj = src_val.as_object_borrowed()?;
                        let sp_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(src_p_ic as usize) };
                        let dp_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(dst_p_ic as usize) };
                        let val = unsafe {
                            src_obj.with_ref_fast(|so| {
                                let s = sp_ic
                                    .lookup_own_data_slot(so.shape().to_addr_usize(), *ic_epoch)?;
                                Some(so.properties().storage.get_unchecked(s).clone())
                            })
                        }?;
                        let old_opt = unsafe {
                            dst_obj.with_mut_fast(|do_obj| {
                                if do_obj.is_prototype.get() {
                                    return None;
                                }
                                let s = dp_ic.lookup_own_writable_slot(
                                    do_obj.shape().to_addr_usize(),
                                    *ic_epoch,
                                )?;
                                Some(std::mem::replace(
                                    do_obj.properties.storage.get_unchecked_mut(s),
                                    val,
                                ))
                            })
                        };
                        if let Some(old) = old_opt {
                            if old.is_pointer() {
                                if boa_gc::finalizer_safe() {
                                    unsafe { old.drop_pointer_when_finalizer_safe() };
                                } else {
                                    drop_js_value_cold(old);
                                }
                            } else {
                                std::mem::forget(old);
                            }
                            return Some(JsValue::undefined());
                        }
                        None
                    }
                    #[cfg(not(feature = "jsvalue-enum"))]
                    LeafFastPath::CallThisProp0ReturnThisProp {
                        prop_ic,
                        method_ic,
                        ret_prop_ic,
                    } => {
                        let p_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic as usize) };
                        let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(method_ic as usize) };
                        let r_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ret_prop_ic as usize) };
                        let (mid_bits, ret_slot) = {
                            let obj = unsafe { obj_ref.as_ref_fast() };
                            let sh = obj.shape().to_addr_usize();
                            let ps = p_ic.lookup_own_data_slot(sh, *ic_epoch)?;
                            let rs = r_ic.lookup_own_data_slot(sh, *ic_epoch)?;
                            let v = unsafe { obj.properties().storage.get_unchecked(ps) };
                            v.is_object().then(|| (v.to_raw_bits(), rs))
                        }?;
                        let mid_val = unsafe { JsValue::from_raw_bits_borrowed(mid_bits) };
                        let mid_obj = mid_val.as_object_borrowed()?;
                        let mid_shape = unsafe { mid_obj.as_ref_fast().shape().to_addr_usize() };
                        let (target_cb, _) =
                            m_ic.lookup_fast_method(mid_shape, *ic_epoch, caller_realm_addr)?;
                        let leaf_done = if let LeafFastPath::BitOpThisPropGlobal {
                            get_ic,
                            bind_idx,
                            global_ic,
                            set_ic,
                            is_and,
                        } = unsafe { (*target_cb).leaf_fast_path }
                        {
                            let frame = ctx.vm.frame();
                            let global_env = frame.realm.environment();
                            if !global_env.with()
                                && !global_env.poisoned()
                                && unsafe {
                                    (&(*target_cb).bindings)
                                        .get_unchecked(bind_idx as usize)
                                        .is_global()
                                }
                            {
                                let gl_ic =
                                    unsafe { (&(*target_cb).ic).get_unchecked(global_ic as usize) };
                                if gl_ic.is_absent_from_global_lexical(&frame.realm) {
                                    let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
                                    if let Some(gs) = gl_ic.lookup_own_data_slot(
                                        gobj.shape().to_addr_usize(),
                                        *ic_epoch,
                                    ) && let Some(rhs) = unsafe {
                                        gobj.properties().storage.get_unchecked(gs).as_i32()
                                    } {
                                        let g_ic = unsafe {
                                            (&(*target_cb).ic).get_unchecked(get_ic as usize)
                                        };
                                        let s_ic = unsafe {
                                            (&(*target_cb).ic).get_unchecked(set_ic as usize)
                                        };
                                        let mo = unsafe { mid_obj.as_mut_fast() };
                                        if let Some(gi) =
                                            g_ic.lookup_own_data_slot(mid_shape, *ic_epoch)
                                            && let Some(si) =
                                                s_ic.lookup_own_writable_slot(mid_shape, *ic_epoch)
                                            && gi == si
                                            && let Some(cur) = unsafe {
                                                mo.properties.storage.get_unchecked(gi).as_i32()
                                            }
                                        {
                                            let next = if is_and { cur & rhs } else { cur | rhs };
                                            if mo.is_prototype.get() {
                                                boa_gc::bump_collection_epoch();
                                                *ic_epoch = boa_gc::collection_epoch();
                                            }
                                            unsafe {
                                                std::ptr::write(
                                                    mo.properties.storage.as_mut_ptr().add(gi),
                                                    JsValue::new(next),
                                                );
                                            }
                                            true
                                        } else {
                                            false
                                        }
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !leaf_done {
                            if !matches!(
                                unsafe { (*target_cb).leaf_fast_path },
                                LeafFastPath::BitOpThisPropGlobal { .. }
                                    | LeafFastPath::SetThisPropBool(..)
                                    | LeafFastPath::SetThisPropI32(..)
                                    | LeafFastPath::SetThisPropGlobal { .. }
                            ) {
                                return None;
                            }
                            drop(try_exec_leaf_method_on_obj_outline(
                                target_cb,
                                &mid_obj,
                                None,
                                None,
                                caller_realm_addr,
                                ic_epoch,
                                ctx,
                            )?);
                        }
                        let obj = unsafe { obj_ref.as_ref_fast() };
                        Some(unsafe { obj.properties().storage.get_unchecked(ret_slot).clone() })
                    }
                    #[cfg(not(feature = "jsvalue-enum"))]
                    LeafFastPath::IncThisPropCallThisProp0ReturnThisProp2 {
                        inc_get_ic,
                        inc_set_ic,
                        prop_ic,
                        method_ic,
                        ret_ic1,
                        ret_ic2,
                    } => {
                        let ig_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(inc_get_ic as usize) };
                        let is_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(inc_set_ic as usize) };
                        let p_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic as usize) };
                        let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(method_ic as usize) };
                        let r1_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ret_ic1 as usize) };
                        let r2_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(ret_ic2 as usize) };
                        let (inc_slot, next_i32, mid_bits, ret1_bits) = {
                            let obj = unsafe { obj_ref.as_ref_fast() };
                            if obj.is_prototype.get() {
                                return None;
                            }
                            let sh = obj.shape().to_addr_usize();
                            let igs = ig_ic.lookup_own_data_slot(sh, *ic_epoch)?;
                            let iss = is_ic.lookup_own_writable_slot(sh, *ic_epoch)?;
                            if igs != iss {
                                return None;
                            }
                            let cur =
                                unsafe { obj.properties().storage.get_unchecked(igs).as_i32()? };
                            let next = cur.checked_add(1)?;
                            let ps = p_ic.lookup_own_data_slot(sh, *ic_epoch)?;
                            let mv = unsafe { obj.properties().storage.get_unchecked(ps) };
                            if !mv.is_object() {
                                return None;
                            }
                            let r1s = r1_ic.lookup_own_data_slot(sh, *ic_epoch)?;
                            let r1v = unsafe { obj.properties().storage.get_unchecked(r1s) };
                            if !r1v.is_object() {
                                return None;
                            }
                            (igs, next, mv.to_raw_bits(), r1v.to_raw_bits())
                        };
                        let mid_val = unsafe { JsValue::from_raw_bits_borrowed(mid_bits) };
                        let mid_obj = mid_val.as_object_borrowed()?;
                        if *mid_obj == *obj_ref {
                            return None;
                        }
                        let ret1_val = unsafe { JsValue::from_raw_bits_borrowed(ret1_bits) };
                        let ret1_obj = ret1_val.as_object_borrowed()?;
                        let ret2_slot = {
                            let o = unsafe { ret1_obj.as_ref_fast() };
                            r2_ic.lookup_own_data_slot(o.shape().to_addr_usize(), *ic_epoch)?
                        };
                        let mid_shape = unsafe { mid_obj.as_ref_fast().shape().to_addr_usize() };
                        let (target_cb, _) =
                            m_ic.lookup_fast_method(mid_shape, *ic_epoch, caller_realm_addr)?;
                        let leaf_done = if let LeafFastPath::BitOpThisPropGlobal {
                            get_ic,
                            bind_idx,
                            global_ic,
                            set_ic,
                            is_and,
                        } = unsafe { (*target_cb).leaf_fast_path }
                        {
                            let frame = ctx.vm.frame();
                            let global_env = frame.realm.environment();
                            if !global_env.with()
                                && !global_env.poisoned()
                                && unsafe {
                                    (&(*target_cb).bindings)
                                        .get_unchecked(bind_idx as usize)
                                        .is_global()
                                }
                            {
                                let gl_ic =
                                    unsafe { (&(*target_cb).ic).get_unchecked(global_ic as usize) };
                                if gl_ic.is_absent_from_global_lexical(&frame.realm) {
                                    let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
                                    if let Some(gs) = gl_ic.lookup_own_data_slot(
                                        gobj.shape().to_addr_usize(),
                                        *ic_epoch,
                                    ) && let Some(rhs) = unsafe {
                                        gobj.properties().storage.get_unchecked(gs).as_i32()
                                    } {
                                        let g_ic = unsafe {
                                            (&(*target_cb).ic).get_unchecked(get_ic as usize)
                                        };
                                        let s_ic = unsafe {
                                            (&(*target_cb).ic).get_unchecked(set_ic as usize)
                                        };
                                        let mo = unsafe { mid_obj.as_mut_fast() };
                                        if let Some(gi) =
                                            g_ic.lookup_own_data_slot(mid_shape, *ic_epoch)
                                            && let Some(si) =
                                                s_ic.lookup_own_writable_slot(mid_shape, *ic_epoch)
                                            && gi == si
                                            && let Some(cur) = unsafe {
                                                mo.properties.storage.get_unchecked(gi).as_i32()
                                            }
                                        {
                                            let next = if is_and { cur & rhs } else { cur | rhs };
                                            if mo.is_prototype.get() {
                                                boa_gc::bump_collection_epoch();
                                                *ic_epoch = boa_gc::collection_epoch();
                                            }
                                            unsafe {
                                                std::ptr::write(
                                                    mo.properties.storage.as_mut_ptr().add(gi),
                                                    JsValue::new(next),
                                                );
                                            }
                                            true
                                        } else {
                                            false
                                        }
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !leaf_done {
                            if !matches!(
                                unsafe { (*target_cb).leaf_fast_path },
                                LeafFastPath::BitOpThisPropGlobal { .. }
                                    | LeafFastPath::SetThisPropBool(..)
                                    | LeafFastPath::SetThisPropI32(..)
                                    | LeafFastPath::SetThisPropGlobal { .. }
                            ) {
                                return None;
                            }
                            drop(try_exec_leaf_method_on_obj_outline(
                                target_cb,
                                &mid_obj,
                                None,
                                None,
                                caller_realm_addr,
                                ic_epoch,
                                ctx,
                            )?);
                        }
                        unsafe {
                            let obj = obj_ref.as_mut_fast();
                            std::ptr::write(
                                obj.properties.storage.as_mut_ptr().add(inc_slot),
                                JsValue::new(next_i32),
                            );
                            let ro = ret1_obj.as_ref_fast();
                            Some(ro.properties().storage.get_unchecked(ret2_slot).clone())
                        }
                    }
                    #[cfg(not(feature = "jsvalue-enum"))]
                    LeafFastPath::SetThisMethodPropArg0 { method_ic, prop_ic } => {
                        let a0_idx = arg0_idx?;
                        let shape_addr = unsafe { obj_ref.as_ref_fast().shape().to_addr_usize() };
                        let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(method_ic as usize) };
                        let (target_cb, _) =
                            m_ic.lookup_fast_method(shape_addr, *ic_epoch, caller_realm_addr)?;
                        if !matches!(
                            unsafe { (*target_cb).leaf_fast_path },
                            LeafFastPath::ReturnThisProp(_)
                                | LeafFastPath::TernaryThisPropEqGlobalProp { .. }
                        ) {
                            return None;
                        }
                        let dst_val = try_exec_leaf_method_on_obj_outline(
                            target_cb,
                            obj_ref,
                            None,
                            None,
                            caller_realm_addr,
                            ic_epoch,
                            ctx,
                        )?;
                        let dst_obj = dst_val.as_object_borrowed()?;
                        let p_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(prop_ic as usize) };
                        let val = unsafe { ctx.vm.stack.stack.get_unchecked(a0_idx).clone() };
                        let old = {
                            let do_obj = unsafe { dst_obj.as_mut_fast() };
                            if do_obj.is_prototype.get() {
                                return None;
                            }
                            let s = p_ic.lookup_own_writable_slot(
                                do_obj.shape().to_addr_usize(),
                                *ic_epoch,
                            )?;
                            unsafe {
                                std::mem::replace(
                                    do_obj.properties.storage.get_unchecked_mut(s),
                                    val,
                                )
                            }
                        };
                        if old.is_pointer() {
                            if boa_gc::finalizer_safe() {
                                unsafe { old.drop_pointer_when_finalizer_safe() };
                            } else {
                                drop_js_value_cold(old);
                            }
                        } else {
                            std::mem::forget(old);
                        }
                        Some(JsValue::undefined())
                    }
                    #[cfg(not(feature = "jsvalue-enum"))]
                    LeafFastPath::SelectArgByThisMethod2 { method_ic } => {
                        let a0_idx = arg0_idx?;
                        let a1_idx = arg1_idx?;
                        let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(method_ic as usize) };
                        let target_cb = {
                            let obj = unsafe { obj_ref.as_ref_fast() };
                            let shape_addr = obj.shape().to_addr_usize();
                            if let Some((cb, _)) =
                                m_ic.lookup_fast_method(shape_addr, *ic_epoch, caller_realm_addr)
                            {
                                cb
                            } else if let Some(s) = m_ic.lookup_own_data_slot(shape_addr, *ic_epoch)
                            {
                                extract_fast_ordinary(
                                    unsafe { obj.properties().storage.get_unchecked(s) },
                                    caller_realm_addr,
                                )?
                            } else {
                                return None;
                            }
                        };
                        let LeafFastPath::CompareArgsProp {
                            prop_ic0,
                            prop_ic1,
                            op,
                        } = (unsafe { (*target_cb).leaf_fast_path })
                        else {
                            return None;
                        };
                        let ic0 = unsafe { (&(*target_cb).ic).get_unchecked(prop_ic0 as usize) };
                        let ic1 = unsafe { (&(*target_cb).ic).get_unchecked(prop_ic1 as usize) };
                        let o0 = unsafe { ctx.vm.stack.stack.get_unchecked(a0_idx) }
                            .as_object_borrowed()?;
                        let v0 = {
                            let obj = unsafe { o0.as_ref_fast() };
                            let s =
                                ic0.lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)?;
                            unsafe { obj.properties().storage.get_unchecked(s).as_i32()? }
                        };
                        let o1 = unsafe { ctx.vm.stack.stack.get_unchecked(a1_idx) }
                            .as_object_borrowed()?;
                        let v1 = {
                            let obj = unsafe { o1.as_ref_fast() };
                            let s =
                                ic1.lookup_own_data_slot(obj.shape().to_addr_usize(), *ic_epoch)?;
                            unsafe { obj.properties().storage.get_unchecked(s).as_i32()? }
                        };
                        let pick_first = match op {
                            0 => v0 < v1,
                            1 => v0 > v1,
                            2 => v0 <= v1,
                            _ => v0 >= v1,
                        };
                        let pick_idx = if pick_first { a0_idx } else { a1_idx };
                        Some(unsafe { ctx.vm.stack.stack.get_unchecked(pick_idx).clone() })
                    }
                    LeafFastPath::BranchThisPropAffine => {
                        collection_loop::exec_branch_this_prop_affine(
                            cb_ptr, obj_ref, *ic_epoch, ctx,
                        )
                        .map(|()| JsValue::undefined())
                    }
                    LeafFastPath::FilterObjCollectionPush => {
                        let a0_idx = arg0_idx?;
                        let a1_idx = arg1_idx?;
                        collection_loop::exec_filter_obj_collection_push(
                            cb_ptr,
                            a0_idx,
                            a1_idx,
                            caller_realm_addr,
                            *ic_epoch,
                            ctx,
                        )
                        .map(|()| JsValue::undefined())
                    }
                    _ => None,
                }
            }

            #[inline]
            fn verify_leaf_ctor_new_arrays(
                ctor_cb: *const CodeBlock,
                leaf_ctor: &LeafCtorFastPath,
                ic_epoch: u64,
                ctx: &Context,
            ) -> bool {
                let n = leaf_ctor.count as usize;
                for i in 0..n {
                    if matches!(leaf_ctor.args[i], LeafCtorArg::NewEmptyArray) {
                        let bind_idx = leaf_ctor.array_bind;
                        let global_ic = leaf_ctor.array_ic;
                        let frame = ctx.vm.frame();
                        let global_env = frame.realm.environment();
                        if global_env.with() || global_env.poisoned() {
                            return false;
                        }
                        if !unsafe {
                            (&(*ctor_cb).bindings)
                                .get_unchecked(bind_idx as usize)
                                .is_global()
                        } {
                            return false;
                        }
                        let g_ic = unsafe { (&(*ctor_cb).ic).get_unchecked(global_ic as usize) };
                        if !g_ic.is_absent_from_global_lexical(&frame.realm) {
                            return false;
                        }
                        let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
                        let Some(gs) =
                            g_ic.lookup_own_data_slot(gobj.shape().to_addr_usize(), ic_epoch)
                        else {
                            return false;
                        };
                        let arr_ctor = frame
                            .realm
                            .intrinsics()
                            .constructors()
                            .array()
                            .constructor();
                        let matches_arr = unsafe { gobj.properties().storage.get_unchecked(gs) }
                            .as_object_borrowed()
                            .is_some_and(|o| JsObject::equals(&o, &arr_ctor));
                        if !matches_arr {
                            return false;
                        }
                        break;
                    }
                }
                true
            }

            #[inline]
            #[allow(clippy::too_many_arguments)]
            fn push_call_frame_slots_from_regs(
                stack: &mut Vec<JsValue>,
                this_val: JsValue,
                func_val: JsValue,
                argc: u8,
                arg0_idx: usize,
                arg1_idx: usize,
                take_arg0: bool,
                cb_ptr: *const CodeBlock,
            ) -> (usize, usize, usize, usize) {
                let cb = unsafe { &*cb_ptr };
                let base = stack.len();
                let arg_len = argc as usize;
                let reg_count = cb.register_count as usize;
                let param_count = cb.simple_param_count as usize;
                if param_count > 0 {
                    let new_rp = base + 2;
                    let total = 2 + reg_count;
                    stack.reserve(total);
                    let base_ptr = stack.as_mut_ptr();
                    unsafe {
                        let ptr = base_ptr.add(base);
                        std::ptr::write(ptr, this_val);
                        std::ptr::write(ptr.add(1), func_val);
                        let reg_ptr = ptr.add(2);
                        for i in 0..reg_count {
                            std::ptr::write(reg_ptr.add(i), JsValue::undefined());
                        }
                        if arg_len >= 1 {
                            let a0 = if take_arg0 {
                                std::ptr::replace(base_ptr.add(arg0_idx), JsValue::undefined())
                            } else {
                                (&*base_ptr.add(arg0_idx)).clone()
                            };
                            let r0 = cb.simple_param_regs[0] as usize;
                            std::ptr::write(reg_ptr.add(r0), a0);
                            if arg_len >= 2 && param_count >= 2 {
                                let a1 = (&*base_ptr.add(arg1_idx)).clone();
                                let r1 = cb.simple_param_regs[1] as usize;
                                std::ptr::write(reg_ptr.add(r1), a1);
                            }
                        }
                        stack.set_len(base + total);
                        (base, new_rp, 0, param_count * 9)
                    }
                } else {
                    let new_rp = base + 2 + arg_len;
                    let total = 2 + arg_len + reg_count;
                    stack.reserve(total);
                    let base_ptr = stack.as_mut_ptr();
                    unsafe {
                        let ptr = base_ptr.add(base);
                        std::ptr::write(ptr, this_val);
                        std::ptr::write(ptr.add(1), func_val);
                        if arg_len >= 1 {
                            let a0 = if take_arg0 {
                                std::ptr::replace(base_ptr.add(arg0_idx), JsValue::undefined())
                            } else {
                                (&*base_ptr.add(arg0_idx)).clone()
                            };
                            std::ptr::write(ptr.add(2), a0);
                            if arg_len >= 2 {
                                let a1 = (&*base_ptr.add(arg1_idx)).clone();
                                std::ptr::write(ptr.add(3), a1);
                            }
                        }
                        let reg_ptr = ptr.add(2 + arg_len);
                        for i in 0..reg_count {
                            std::ptr::write(reg_ptr.add(i), JsValue::undefined());
                        }
                        stack.set_len(base + total);
                        (base, new_rp, arg_len, 0)
                    }
                }
            }

            #[inline]
            fn push_call_frame_slots(
                stack: &mut Vec<JsValue>,
                this_val: JsValue,
                func_val: JsValue,
                args: &mut [JsValue],
                cb_ptr: *const CodeBlock,
            ) -> (usize, usize, usize, usize) {
                let cb = unsafe { &*cb_ptr };
                let base = stack.len();
                let arg_len = args.len();
                let reg_count = cb.register_count as usize;
                let param_count = cb.simple_param_count as usize;
                if param_count > 0 {
                    let new_rp = base + 2;
                    let total = 2 + reg_count;
                    stack.reserve(total);
                    let ptr = unsafe { stack.as_mut_ptr().add(base) };
                    unsafe {
                        std::ptr::write(ptr, this_val);
                        std::ptr::write(ptr.add(1), func_val);
                        let reg_ptr = ptr.add(2);
                        for i in 0..reg_count {
                            std::ptr::write(reg_ptr.add(i), JsValue::undefined());
                        }
                        let n = arg_len.min(param_count);
                        for i in 0..n {
                            let r = cb.simple_param_regs[i] as usize;
                            std::ptr::write(reg_ptr.add(r), std::mem::take(&mut args[i]));
                        }
                        stack.set_len(base + total);
                        (base, new_rp, 0, param_count * 9)
                    }
                } else {
                    let new_rp = base + 2 + arg_len;
                    let total = 2 + arg_len + reg_count;
                    stack.reserve(total);
                    let ptr = unsafe { stack.as_mut_ptr().add(base) };
                    unsafe {
                        std::ptr::write(ptr, this_val);
                        std::ptr::write(ptr.add(1), func_val);
                        for (i, arg) in args.iter_mut().enumerate() {
                            std::ptr::write(ptr.add(2 + i), std::mem::take(arg));
                        }
                        let reg_ptr = ptr.add(2 + arg_len);
                        for i in 0..reg_count {
                            std::ptr::write(reg_ptr.add(i), JsValue::undefined());
                        }
                        stack.set_len(base + total);
                        (base, new_rp, arg_len, 0)
                    }
                }
            }

            #[inline(always)]
            fn is_push_reg_opcode(byte: u8) -> bool {
                byte == Opcode::PushFromRegister as u8 || byte == Opcode::PushFromRegisterTake as u8
            }

            #[inline(always)]
            unsafe fn read_or_take_reg(stack: &mut [JsValue], idx: usize, take: bool) -> JsValue {
                if take {
                    unsafe { std::ptr::replace(stack.as_mut_ptr().add(idx), JsValue::undefined()) }
                } else {
                    unsafe { stack.get_unchecked(idx).clone() }
                }
            }

            enum FastSetOutcome {
                Done,
                CallSetter(JsValue),
                Miss,
            }

            #[inline(never)]
            fn fast_set_prop_by_name_slow<const TAKE: bool>(
                base: *mut JsValue,
                obj_ref: &JsObject,
                val_idx: usize,
                ic: &InlineCache,
                ic_epoch: &mut u64,
                mega: &inline_cache::MegamorphicCache,
                is_strict: bool,
            ) -> FastSetOutcome {
                enum SetOutcome {
                    Replaced(JsValue),
                    Added,
                    CallSetter(JsValue),
                    IgnoredAccessor,
                    Miss,
                }
                let outcome = unsafe {
                    obj_ref.with_mut_fast(|obj| {
                        let shape = obj.shape();
                        // Constructor / object-literal property additions: when this IC has
                        // recorded transitions, probe the transition cache before falling into
                        // `get_setter_with_table_slow` (sound because every `from_shape` in the
                        // transition cache was verified absent on its whole prototype chain at
                        // `*ic_epoch`).
                        if ic.has_transitions.get()
                            && obj.extensible
                            && inline_cache::has_ordinary_set(obj_ref)
                            && let Some((to_shape, expected_len)) =
                                ic.get_transition_fast(shape, *ic_epoch)
                            && obj.properties.storage.len() == expected_len
                        {
                            let val = if TAKE {
                                std::ptr::replace(base.add(val_idx), JsValue::undefined())
                            } else {
                                (&*base.add(val_idx)).clone()
                            };
                            if obj.is_prototype.get() {
                                boa_gc::bump_collection_epoch();
                                *ic_epoch = boa_gc::collection_epoch();
                            }
                            obj.properties.shape = to_shape;
                            obj.properties.storage.push(val);
                            return SetOutcome::Added;
                        }
                        if let Some((slot, setter_opt)) = ic.get_setter_fast(obj, *ic_epoch, mega) {
                            if !slot.attributes.is_accessor_descriptor() {
                                let val = if TAKE {
                                    std::ptr::replace(base.add(val_idx), JsValue::undefined())
                                } else {
                                    (&*base.add(val_idx)).clone()
                                };
                                let slot_idx = slot.index as usize;
                                if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                                    let old = shape.with_prototype(|prototype| {
                                        let mut prototype = prototype
                                            .expect("prototype should have value")
                                            .borrow_mut();
                                        let was_proto = prototype.is_prototype.get();
                                        let props = prototype.properties_mut();
                                        if was_proto {
                                            *ic_epoch = boa_gc::collection_epoch();
                                        }
                                        std::mem::replace(&mut props.storage[slot_idx], val)
                                    });
                                    return SetOutcome::Replaced(old);
                                }
                                if obj.is_prototype.get() {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                debug_assert!(slot_idx < obj.properties.storage.len());
                                let old = std::mem::replace(
                                    obj.properties.storage.get_unchecked_mut(slot_idx),
                                    val,
                                );
                                return SetOutcome::Replaced(old);
                            }
                            if slot.attributes.has_set()
                                && let Some(setter) = setter_opt
                                && setter.is_object()
                            {
                                return SetOutcome::CallSetter(setter);
                            }
                            if !is_strict {
                                if TAKE {
                                    let old =
                                        std::ptr::replace(base.add(val_idx), JsValue::undefined());
                                    return SetOutcome::Replaced(old);
                                }
                                return SetOutcome::IgnoredAccessor;
                            }
                            return SetOutcome::Miss;
                        } else if obj.extensible
                            && inline_cache::has_ordinary_set(obj_ref)
                            && let Some((to_shape, expected_len)) =
                                ic.get_transition_fast(shape, *ic_epoch)
                            && obj.properties.storage.len() == expected_len
                        {
                            let val = if TAKE {
                                std::ptr::replace(base.add(val_idx), JsValue::undefined())
                            } else {
                                (&*base.add(val_idx)).clone()
                            };
                            if obj.is_prototype.get() {
                                boa_gc::bump_collection_epoch();
                                *ic_epoch = boa_gc::collection_epoch();
                            }
                            obj.properties.shape = to_shape;
                            obj.properties.storage.push(val);
                            return SetOutcome::Added;
                        }
                        SetOutcome::Miss
                    })
                };
                match outcome {
                    SetOutcome::Replaced(old) => {
                        if old.is_pointer() {
                            drop_js_value_cold(old);
                        } else {
                            std::mem::forget(old);
                        }
                        FastSetOutcome::Done
                    }
                    SetOutcome::Added | SetOutcome::IgnoredAccessor => FastSetOutcome::Done,
                    SetOutcome::CallSetter(setter) => FastSetOutcome::CallSetter(setter),
                    SetOutcome::Miss => FastSetOutcome::Miss,
                }
            }

            #[inline(always)]
            fn fast_set_prop_by_name<const TAKE: bool>(
                stack: &mut [JsValue],
                obj_idx: usize,
                val_idx: usize,
                ic: &InlineCache,
                mut ic_epoch: u64,
                mega: &inline_cache::MegamorphicCache,
                is_strict: bool,
            ) -> (FastSetOutcome, u64) {
                let base = stack.as_mut_ptr();
                let Some(obj_ref) = (unsafe { (&*base.add(obj_idx)).as_object_borrowed() }) else {
                    return (FastSetOutcome::Miss, ic_epoch);
                };
                let old_opt = {
                    let obj = unsafe { obj_ref.as_mut_fast() };
                    let shape_addr = obj.shape().to_addr_usize();
                    if let Some(slot_idx) = ic.lookup_own_writable_slot(shape_addr, ic_epoch)
                        && !obj.is_prototype.get()
                    {
                        let val = unsafe {
                            if TAKE {
                                std::ptr::replace(base.add(val_idx), JsValue::undefined())
                            } else {
                                (&*base.add(val_idx)).clone()
                            }
                        };
                        debug_assert!(slot_idx < obj.properties.storage.len());
                        Some(unsafe {
                            std::mem::replace(
                                obj.properties.storage.get_unchecked_mut(slot_idx),
                                val,
                            )
                        })
                    } else {
                        None
                    }
                };
                if let Some(old) = old_opt {
                    if old.is_pointer() {
                        drop_js_value_cold(old);
                    } else {
                        std::mem::forget(old);
                    }
                    (FastSetOutcome::Done, ic_epoch)
                } else {
                    let res = fast_set_prop_by_name_slow::<TAKE>(
                        base,
                        &obj_ref,
                        val_idx,
                        ic,
                        &mut ic_epoch,
                        mega,
                        is_strict,
                    );
                    (res, ic_epoch)
                }
            }

            #[derive(Clone, Copy)]
            struct FastFrame {
                fp: u32,
                this_slot: u32,
                rp: u32,
                arg_count: u32,
                pc: u32,
                ret_dst: u32,
                loop_iteration_count: u64,
                code_block: *const CodeBlock,
                func_bits: crate::value::RawJsValueBits,
                env_ptr: *const EnvironmentStack,
                flags: CallFrameFlags,
            }

            #[inline(always)]
            fn fast_env_is_clean(
                cur_is_fast: bool,
                cur_env_ptr: *const EnvironmentStack,
                frame: &CallFrame,
                global_env: &Gc<crate::environments::DeclarativeEnvironment>,
            ) -> bool {
                if cur_is_fast {
                    if cur_env_ptr.is_null() {
                        !global_env.with() && !global_env.poisoned()
                    } else {
                        unsafe { &*cur_env_ptr }
                            .current_declarative_ref(global_env)
                            .is_some_and(|env| !env.with() && !env.poisoned())
                    }
                } else {
                    frame
                        .environments
                        .current_declarative_ref(global_env)
                        .is_some_and(|env| !env.with() && !env.poisoned())
                }
            }

            #[derive(Clone, Copy)]
            struct FastGlobalLocator {
                frame_depth: u32,
                binding_index: u32,
                slot_index: u32,
                shape_addr: usize,
                realm_addr: usize,
                global_lex_slots: usize,
                epoch: u64,
            }

            #[derive(Clone, Copy, Default)]
            struct GlobalBindingCacheEntry {
                code_block_ptr: usize,
                binding_index: u32,
                slot_index: u32,
                global_shape_addr: usize,
                realm_addr: usize,
                global_lex_slots: usize,
                epoch: u64,
            }

            #[inline]
            fn flush_fast_locators(
                vm: &mut Vm,
                fast_locators: &mut arrayvec::ArrayVec<FastGlobalLocator, 16>,
            ) {
                for fl in fast_locators.drain(..) {
                    let frame_idx = (fl.frame_depth as usize) - 1;
                    let frame = &mut vm.frames[frame_idx];
                    let locator = frame.code_block.bindings[fl.binding_index as usize].clone();
                    frame.binding_stack.push(locator);
                }
            }

            #[cold]
            #[inline(never)]
            fn materialize_fast_frames(
                vm: &mut Vm,
                fast_frames: &mut arrayvec::ArrayVec<FastFrame, 128>,
                cur: FastFrame,
                fast_locators: &mut arrayvec::ArrayVec<FastGlobalLocator, 16>,
                fast_iterators: &mut Vec<(u16, crate::builtins::iterable::IteratorRecord)>,
            ) {
                let base_realm = vm.frame().realm.clone();
                let mut active_runnable = vm.frame().active_runnable.clone();
                let first_pushed_idx = vm.frames.len();
                for ff in fast_frames.drain(..).chain(std::iter::once(cur)) {
                    if ff.this_slot != ff.fp {
                        vm.stack.stack[ff.fp as usize] =
                            vm.stack.stack[ff.this_slot as usize].clone();
                    }
                    #[cfg(not(feature = "jsvalue-enum"))]
                    if !ff.func_bits.is_empty() {
                        vm.stack.stack[ff.fp as usize + 1] =
                            unsafe { (*JsValue::from_raw_bits_borrowed(ff.func_bits)).clone() };
                    }
                    let (code, environments, script_or_module) = {
                        let func_obj = vm.stack.stack[ff.fp as usize + 1]
                            .as_object_borrowed()
                            .expect("fast frame function slot must hold OrdinaryFunction");
                        let func = func_obj
                            .downcast_ref::<crate::builtins::function::OrdinaryFunction>()
                            .expect("fast frame function must be OrdinaryFunction");
                        let envs = if func.code.has_binding_identifier() && !ff.env_ptr.is_null() {
                            unsafe { (&*ff.env_ptr).clone() }
                        } else {
                            func.environments.clone()
                        };
                        (func.code.clone(), envs, func.script_or_module.clone())
                    };
                    let mut frame_flags = ff.flags | CallFrameFlags::REGISTERS_ALREADY_PUSHED;
                    if !frame_flags.contains(CallFrameFlags::THIS_VALUE_CACHED)
                        && code.this_mode != crate::builtins::function::ThisMode::Lexical
                        && !code.strict()
                        && vm.stack.stack[ff.fp as usize].is_null_or_undefined()
                    {
                        vm.stack.stack[ff.fp as usize] = base_realm.global_this().clone().into();
                        frame_flags |= CallFrameFlags::THIS_VALUE_CACHED;
                    }
                    let runnable = if script_or_module.is_some() {
                        active_runnable = script_or_module.clone();
                        script_or_module
                    } else {
                        active_runnable.clone()
                    };
                    let env_fp = environments.len() as u32;
                    let mut frame =
                        CallFrame::new(code, runnable, environments, base_realm.clone())
                            .with_argument_count(ff.arg_count)
                            .with_env_fp(env_fp)
                            .with_flags(frame_flags);
                    frame.fp = ff.fp;
                    frame.rp = ff.rp;
                    frame.pc = ff.pc;
                    frame.loop_iteration_count = ff.loop_iteration_count;
                    if ff.ret_dst == RET_DIRECT_DISCARD {
                        frame.direct_ret_dst = CallFrame::DIRECT_RET_DISCARD;
                    } else if ff.ret_dst >= RET_DIRECT_REG_BIT && ff.ret_dst < RET_DIRECT_DISCARD {
                        frame.direct_ret_dst = ff.ret_dst & !(RET_DIRECT_REG_BIT | RET_TAIL_BIT);
                    }
                    vm.frames.push(frame);
                }
                if !fast_iterators.is_empty() {
                    for (depth, it) in fast_iterators.drain(..) {
                        let target_idx = first_pushed_idx + (depth as usize) - 1;
                        vm.frames[target_idx].iterators.push(it);
                    }
                }
                if !fast_locators.is_empty() {
                    flush_fast_locators(vm, fast_locators);
                }
            }

            #[inline]
            fn resolve_global_var_slot(
                ctx: &Context,
                code_block_ptr: *const CodeBlock,
                bind_idx: usize,
                cur_is_fast: bool,
                cur_env_ptr: *const EnvironmentStack,
                ic_epoch: u64,
                cache: &mut [GlobalBindingCacheEntry; 64],
            ) -> Option<(u32, usize, usize, usize)> {
                let frame = ctx.vm.frame();
                let global_env = frame.realm.environment();
                if !fast_env_is_clean(cur_is_fast, cur_env_ptr, frame, global_env) {
                    return None;
                }
                let realm = &frame.realm;
                let realm_addr = realm.addr() as usize;
                let global_lex_slots = realm.global_lexical_slots();
                let global_obj = realm.global_object();
                let global_shape_addr =
                    unsafe { global_obj.with_ref_fast(|obj| obj.shape().to_addr_usize()) };
                let cache_idx =
                    (((code_block_ptr as usize) >> 4) ^ bind_idx.wrapping_mul(0x9E37_79B9)) & 63;
                let entry = unsafe { cache.get_unchecked_mut(cache_idx) };
                if entry.code_block_ptr == code_block_ptr as usize
                    && entry.binding_index == bind_idx as u32
                    && entry.epoch == ic_epoch
                    && entry.global_shape_addr == global_shape_addr
                    && entry.realm_addr == realm_addr
                    && entry.global_lex_slots == global_lex_slots
                {
                    return Some((
                        entry.slot_index,
                        global_shape_addr,
                        realm_addr,
                        global_lex_slots,
                    ));
                }

                // Cold miss: validate global-object binding and populate cache.
                let locator = unsafe { (&(*code_block_ptr).bindings).get_unchecked(bind_idx) };
                if !matches!(
                    locator.scope(),
                    boa_ast::scope::BindingLocatorScope::GlobalObject
                ) {
                    return None;
                }
                let ord_set = crate::object::internal_methods::ORDINARY_INTERNAL_METHODS.__set__;
                let ord_get = crate::object::internal_methods::ORDINARY_INTERNAL_METHODS.__get__;
                let ord_has =
                    crate::object::internal_methods::ORDINARY_INTERNAL_METHODS.__has_property__;
                let vt = global_obj.vtable();
                if !std::ptr::fn_addr_eq(vt.__set__, ord_set)
                    || !std::ptr::fn_addr_eq(vt.__get__, ord_get)
                    || !std::ptr::fn_addr_eq(vt.__has_property__, ord_has)
                {
                    return None;
                }
                if global_lex_slots > 0 && realm.global_lexical(locator.name()).is_some() {
                    return None;
                }
                let key = crate::property::PropertyKey::from(locator.name().clone());
                let slot = unsafe { global_obj.with_ref_fast(|obj| obj.shape().lookup(&key)) }?;
                if slot.attributes.is_accessor_descriptor()
                    || !slot.attributes.contains(SlotAttributes::WRITABLE)
                {
                    return None;
                }
                *entry = GlobalBindingCacheEntry {
                    code_block_ptr: code_block_ptr as usize,
                    binding_index: bind_idx as u32,
                    slot_index: slot.index,
                    global_shape_addr,
                    realm_addr,
                    global_lex_slots,
                    epoch: ic_epoch,
                };
                Some((slot.index, global_shape_addr, realm_addr, global_lex_slots))
            }

            macro_rules! read_u32 {
                ($ptr:expr, $off:expr) => {
                    unsafe { $ptr.add($off).cast::<u32>().read_unaligned() }
                };
            }

            macro_rules! peek_ret_dst {
                ($ptr:expr, $len:expr, $next_pc:expr) => {{
                    if $next_pc < $len {
                        let nb = unsafe { *$ptr.add($next_pc) };
                        if nb == Opcode::PopIntoRegister as u8 && $next_pc + 5 <= $len {
                            read_u32!($ptr, $next_pc + 1)
                        } else if nb == Opcode::Pop as u8 {
                            RET_DISCARD
                        } else {
                            RET_TO_STACK
                        }
                    } else {
                        RET_TO_STACK
                    }
                }};
            }

            macro_rules! peek_ret_dst_tail {
                ($ptr:expr, $len:expr, $next_pc:expr, $allow_tail:expr) => {{
                    if $next_pc < $len {
                        let nb = unsafe { *$ptr.add($next_pc) };
                        if nb == Opcode::PopIntoRegister as u8 && $next_pc + 5 <= $len {
                            let r = read_u32!($ptr, $next_pc + 1);
                            if $allow_tail
                                && $next_pc + 10 <= $len
                                && unsafe { *$ptr.add($next_pc + 5) } == Opcode::ReturnValue as u8
                                && read_u32!($ptr, $next_pc + 6) == r
                            {
                                RET_TAIL_BIT | r
                            } else {
                                r
                            }
                        } else if nb == Opcode::Pop as u8 {
                            RET_DISCARD
                        } else {
                            RET_TO_STACK
                        }
                    } else {
                        RET_TO_STACK
                    }
                }};
            }

            let mut safepoint_ticks: u32 = 0;
            let mut fast_frames: arrayvec::ArrayVec<FastFrame, 128> = arrayvec::ArrayVec::new();
            let mut fast_locators: arrayvec::ArrayVec<FastGlobalLocator, 16> =
                arrayvec::ArrayVec::new();
            let mut fast_iterators: Vec<(u16, crate::builtins::iterable::IteratorRecord)> =
                Vec::new();
            let mut global_var_cache = [GlobalBindingCacheEntry::default(); 64];

            'reload_frame: loop {
                let mut ic_epoch = boa_gc::collection_epoch();
                let caller_realm_addr = self.vm.frame().realm.addr() as usize;
                let recursion_limit = self.vm.runtime_limits.recursion_limit();
                let stack_size_limit = self.vm.runtime_limits.stack_size_limit();
                let mut base_frame_depth = (self.vm.frames.len() - 1) + self.vm.host_call_depth;
                let (
                    mut fp,
                    mut rp,
                    mut arg_count,
                    mut pc,
                    mut loop_iter,
                    mut flags,
                    mut code_block_ptr,
                    mut bytes_ptr,
                    mut bytes_len,
                ) = {
                    let frame = self.vm.frame();
                    let cb_ptr: *const CodeBlock = &*frame.code_block;
                    let bytes = &frame.code_block.bytecode.bytes;
                    (
                        frame.fp as usize,
                        frame.rp as usize,
                        frame.argument_count as usize,
                        frame.pc as usize,
                        frame.loop_iteration_count,
                        frame.flags,
                        cb_ptr,
                        bytes.as_ptr(),
                        bytes.len(),
                    )
                };
                let mut this_slot = fp;
                let mut cur_is_fast = false;
                let mut ret_dst: u32 = RET_TO_STACK;
                let mut cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                let mut cur_env_ptr: *const EnvironmentStack = std::ptr::null();

                struct AccessorReq {
                    is_setter: bool,
                    take: bool,
                    obj_stack_idx: usize,
                    dst_or_val_idx: usize,
                    next_pc: usize,
                    accessor_val: JsValue,
                }

                struct DirectCallReq {
                    /// Stack slot of `this` if borrowed (`usize::MAX` if receiver is in `mid_bits`).
                    borrow_slot: usize,
                    mid_bits: crate::value::RawJsValueBits,
                    ic_idx: usize,
                    dst_raw: u32,
                    next_pc: usize,
                    argc: u8,
                    arg0_idx: usize,
                    arg1_idx: usize,
                    is_call_method1: bool,
                    take_arg0: bool,
                }

                #[inline(never)]
                fn exec_call_method1_fast(
                    ctx: &mut Context,
                    code_block_ptr: *const CodeBlock,
                    ic_idx: usize,
                    obj_idx: usize,
                    arg_idx: usize,
                    ic_epoch: u64,
                ) -> Option<JsValue> {
                    let default_array_shape = ctx
                        .vm
                        .frame()
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .to_addr_usize();
                    let ic = unsafe { &(*code_block_ptr).ic[ic_idx] };
                    let stack = &ctx.vm.stack.stack;
                    let obj_val = unsafe { stack.get_unchecked(obj_idx) };
                    if let Some(s) = obj_val.as_string() {
                        let pos_opt = {
                            let arg = unsafe { stack.get_unchecked(arg_idx) };
                            if let Some(i) = arg.as_i32() {
                                Some(i64::from(i))
                            } else if let Some(n) = arg.as_number_cheap() {
                                if n.is_nan() {
                                    Some(0)
                                } else if n.is_finite() {
                                    Some(n.trunc() as i64)
                                } else {
                                    Some(-1)
                                }
                            } else if arg.is_undefined() {
                                Some(0)
                            } else {
                                None
                            }
                        };
                        if let Some(pos) = pos_opt {
                            if ic.name == crate::js_str!("charCodeAt")
                                && crate::builtins::OrdinaryObject::is_str_proto_char_code_at_intrinsic(ctx)
                            {
                                return Some(if pos >= 0 && (pos as usize) < s.len() {
                                    JsValue::from(i32::from(unsafe {
                                        s.code_unit_at(pos as usize).unwrap_unchecked()
                                    }))
                                } else {
                                    JsValue::nan()
                                });
                            }
                            if ic.name == crate::js_str!("charAt")
                                && crate::builtins::OrdinaryObject::is_str_proto_char_at_intrinsic(
                                    ctx,
                                )
                            {
                                return Some(if pos >= 0 && (pos as usize) < s.len() {
                                    let cu =
                                        unsafe { s.code_unit_at(pos as usize).unwrap_unchecked() };
                                    if cu < 128 {
                                        crate::string::StaticJsStrings::ascii_char(cu as u8).into()
                                    } else {
                                        JsString::from(&[cu][..]).into()
                                    }
                                } else {
                                    crate::js_string!().into()
                                });
                            }
                        }
                        return None;
                    }
                    let obj_ref = obj_val.as_object_borrowed()?;
                    let native_call: fn(
                        &JsObject,
                        usize,
                        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                    )
                        -> JsResult<crate::object::internal_methods::CallValue> =
                        crate::native_function::native_function_call;
                    if obj_ref.is_array() {
                        let mut borrowed = obj_ref.borrow_mut();
                        let fn_ptr = ic
                            .with_value_ref_with_mega(
                                &borrowed,
                                ic_epoch,
                                &ctx.vm.megamorphic_cache,
                                |slot, mv| {
                                    if slot.attributes.has_get() {
                                        return None;
                                    }
                                    let fo = mv.as_object_borrowed()?;
                                    if !std::ptr::fn_addr_eq(fo.vtable().__call__, native_call) {
                                        return None;
                                    }
                                    let nf = fo.downcast_ref::<
                                        crate::native_function::NativeFunctionObject,
                                    >()?;
                                    if nf.constructor.is_some() {
                                        return None;
                                    }
                                    nf.f.as_fn_ptr()
                                },
                            )
                            .flatten()?;
                        let array_push: crate::native_function::NativeFunctionPointer =
                            crate::builtins::Array::push;
                        if std::ptr::fn_addr_eq(fn_ptr, array_push)
                            && borrowed.extensible
                            && borrowed.shape().to_addr_usize() == default_array_shape
                            && crate::builtins::Array::array_proto_chain_has_no_indices(ctx)
                        {
                            let props = borrowed.properties_mut();
                            let cur_len = props.storage[0]
                                .as_i32()
                                .and_then(|n| u32::try_from(n).ok())?;
                            if props.indexed_properties.dense_len() == Some(cur_len as usize)
                                && let Some(new_len) = cur_len.checked_add(1)
                                && props
                                    .indexed_properties
                                    .push_dense(unsafe { stack.get_unchecked(arg_idx) })
                            {
                                props.storage[0] = new_len.into();
                                return Some(JsValue::from(new_len));
                            }
                        }
                        let has_own_prop: crate::native_function::NativeFunctionPointer =
                            crate::builtins::OrdinaryObject::has_own_property;
                        if std::ptr::fn_addr_eq(fn_ptr, has_own_prop) {
                            drop(borrowed);
                            return crate::builtins::OrdinaryObject::fast_has_own_property(
                                &obj_ref,
                                unsafe { stack.get_unchecked(arg_idx) },
                                &ctx.vm,
                            )
                            .map(JsValue::from);
                        }
                        None
                    } else {
                        let borrowed = obj_ref.borrow();
                        let fn_ptr = ic
                            .with_value_ref_with_mega(
                                &borrowed,
                                ic_epoch,
                                &ctx.vm.megamorphic_cache,
                                |slot, mv| {
                                    if slot.attributes.has_get() {
                                        return None;
                                    }
                                    let fo = mv.as_object_borrowed()?;
                                    if !std::ptr::fn_addr_eq(fo.vtable().__call__, native_call) {
                                        return None;
                                    }
                                    let nf = fo.downcast_ref::<
                                        crate::native_function::NativeFunctionObject,
                                    >()?;
                                    if nf.constructor.is_some() {
                                        return None;
                                    }
                                    nf.f.as_fn_ptr()
                                },
                            )
                            .flatten()?;
                        drop(borrowed);
                        let has_own_prop: crate::native_function::NativeFunctionPointer =
                            crate::builtins::OrdinaryObject::has_own_property;
                        if std::ptr::fn_addr_eq(fn_ptr, has_own_prop) {
                            return crate::builtins::OrdinaryObject::fast_has_own_property(
                                &obj_ref,
                                unsafe { stack.get_unchecked(arg_idx) },
                                &ctx.vm,
                            )
                            .map(JsValue::from);
                        }
                        let fn_proto_call: crate::native_function::NativeFunctionPointer =
                            crate::builtins::function::BuiltInFunctionObject::call;
                        if std::ptr::fn_addr_eq(fn_ptr, fn_proto_call) {
                            if std::ptr::fn_addr_eq(obj_ref.vtable().__call__, native_call)
                                && let Some(nf) = obj_ref
                                    .downcast_ref::<crate::native_function::NativeFunctionObject>(
                                )
                                && nf.constructor.is_none()
                                && let Some(target_ptr) = nf.f.as_fn_ptr()
                            {
                                let obj_to_string: crate::native_function::NativeFunctionPointer =
                                    crate::builtins::OrdinaryObject::to_string;
                                if std::ptr::fn_addr_eq(target_ptr, obj_to_string) {
                                    return crate::builtins::OrdinaryObject::fast_to_string(
                                        unsafe { stack.get_unchecked(arg_idx) },
                                        ctx,
                                    );
                                }
                            }
                        }
                        let map_get: crate::native_function::NativeFunctionPointer =
                            crate::builtins::Map::get;
                        let map_has: crate::native_function::NativeFunctionPointer =
                            crate::builtins::Map::has;
                        let set_has: crate::native_function::NativeFunctionPointer =
                            crate::builtins::Set::has;
                        let set_add: crate::native_function::NativeFunctionPointer =
                            crate::builtins::Set::add;
                        if std::ptr::fn_addr_eq(fn_ptr, map_get) {
                            let map = obj_ref
                                .downcast_ref::<crate::builtins::map::ordered_map::OrderedMap<JsValue>>()?;
                            return Some(
                                map.get(unsafe { stack.get_unchecked(arg_idx) })
                                    .cloned()
                                    .unwrap_or_default(),
                            );
                        }
                        if std::ptr::fn_addr_eq(fn_ptr, map_has) {
                            let map = obj_ref
                                .downcast_ref::<crate::builtins::map::ordered_map::OrderedMap<JsValue>>()?;
                            return Some(JsValue::from(
                                map.contains_key(unsafe { stack.get_unchecked(arg_idx) }),
                            ));
                        }
                        if std::ptr::fn_addr_eq(fn_ptr, set_has) {
                            let set = obj_ref
                                .downcast_ref::<crate::builtins::set::ordered_set::OrderedSet>()?;
                            return Some(JsValue::from(
                                set.contains(unsafe { stack.get_unchecked(arg_idx) }),
                            ));
                        }
                        if std::ptr::fn_addr_eq(fn_ptr, set_add) {
                            let mut set = obj_ref
                                .downcast_mut::<crate::builtins::set::ordered_set::OrderedSet>()?;
                            let raw = unsafe { stack.get_unchecked(arg_idx).clone() };
                            let val = if raw.as_i32().is_some() {
                                raw
                            } else {
                                crate::builtins::canonicalize_keyed_collection_key(raw)
                            };
                            set.add(val);
                            drop(set);
                            return Some(unsafe { stack.get_unchecked(obj_idx).clone() });
                        }
                        if let Some(n) = unsafe { stack.get_unchecked(arg_idx) }.as_number_cheap() {
                            let math_sqrt: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::sqrt;
                            let math_exp: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::exp;
                            let math_abs: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::abs;
                            let math_floor: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::floor;
                            let math_ceil: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::ceil;
                            let math_trunc: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::trunc;
                            let math_fround: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::fround;
                            let math_sin: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::sin;
                            let math_cos: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::cos;
                            let math_log: crate::native_function::NativeFunctionPointer =
                                crate::builtins::Math::log;
                            if std::ptr::fn_addr_eq(fn_ptr, math_sqrt) {
                                return Some(JsValue::new(n.sqrt()));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_exp) {
                                return Some(JsValue::new(n.exp()));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_abs) {
                                return Some(JsValue::new(n.abs()));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_floor) {
                                return Some(JsValue::new(n.floor()));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_ceil) {
                                return Some(JsValue::new(n.ceil()));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_trunc) {
                                return Some(JsValue::new(n.trunc()));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_fround) {
                                return Some(JsValue::new(f64::from(n as f32)));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_sin) {
                                return Some(JsValue::new(n.sin()));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_cos) {
                                return Some(JsValue::new(n.cos()));
                            }
                            if std::ptr::fn_addr_eq(fn_ptr, math_log) {
                                return Some(JsValue::new(n.ln()));
                            }
                        }
                        None
                    }
                }

                enum PushMethodResult {
                    Done(usize),
                    EnterFrame {
                        new_fp: usize,
                        new_this_slot: usize,
                        new_rp: usize,
                        new_argc: usize,
                        entry_pc: usize,
                        next_pc: usize,
                        callee_ret_dst: u32,
                        new_flags: CallFrameFlags,
                        cb_ptr: *const CodeBlock,
                        func_bits: crate::value::RawJsValueBits,
                    },
                    Throw(usize, JsError),
                    Miss,
                }

                #[inline(never)]
                #[allow(clippy::too_many_arguments)]
                fn exec_push_method_fast(
                    ctx: &mut Context,
                    code_block_ptr: *const CodeBlock,
                    bytes_ptr: *const u8,
                    bytes_len: usize,
                    op_end_pc: usize,
                    obj_slot: usize,
                    this_slot: usize,
                    rp: usize,
                    ic_idx: usize,
                    caller_realm_addr: usize,
                    flags: CallFrameFlags,
                    cur_is_fast: bool,
                    cur_env_ptr: *const EnvironmentStack,
                    can_push_frame: bool,
                    stack_size_limit: usize,
                    ic_epoch: &mut u64,
                ) -> PushMethodResult {
                    let next_b = if op_end_pc < bytes_len {
                        unsafe { *bytes_ptr.add(op_end_pc) }
                    } else {
                        0
                    };

                    #[cfg(not(feature = "jsvalue-enum"))]
                    if (next_b == Opcode::GetThisProperty2 as u8
                        || next_b == Opcode::GetPropertyByName as u8
                        || (next_b == Opcode::GetThisPropertyByName as u8
                            && op_end_pc + 14 < bytes_len
                            && {
                                let b2 = unsafe { *bytes_ptr.add(op_end_pc + 14) };
                                b2 == Opcode::GetThisProperty2 as u8
                                    || b2 == Opcode::GetPropertyByName as u8
                                    || b2 == Opcode::GetThisPropertyByName as u8
                            }))
                        && unsafe { ctx.vm.stack.stack.get_unchecked(obj_slot).is_object() }
                    {
                        let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                        if let Some((leaf_res, next_pc)) =
                            collection_loop::try_exec_fused_method_call2_leaf(
                                code_block_ptr,
                                bytes_ptr,
                                bytes_len,
                                op_end_pc,
                                obj_slot,
                                ic,
                                this_slot,
                                rp,
                                flags,
                                caller_realm_addr,
                                *ic_epoch,
                                ctx,
                            )
                        {
                            let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                            if rd < RET_DISCARD {
                                unsafe {
                                    write_reg_cold(
                                        ctx.vm.stack.stack.as_mut_ptr().add(rp + rd as usize),
                                        leaf_res,
                                    );
                                }
                                return PushMethodResult::Done(next_pc + 5);
                            } else if rd == RET_DISCARD {
                                if leaf_res.is_pointer() {
                                    drop_js_value_cold(leaf_res);
                                } else {
                                    std::mem::forget(leaf_res);
                                }
                                return PushMethodResult::Done(next_pc + 1);
                            }
                            ctx.vm.stack.stack.push(leaf_res);
                            return PushMethodResult::Done(next_pc);
                        }
                    }

                    let obj_val = unsafe { ctx.vm.stack.stack.get_unchecked(obj_slot) };
                    let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                    let Some(obj_ref) = obj_val.as_object_borrowed() else {
                        if obj_val.is_string() {
                            let fast_str_fn = if ic.name == crate::js_str!("charCodeAt") {
                                crate::builtins::OrdinaryObject::str_proto_char_code_at_if_intrinsic(
                                    ctx,
                                )
                            } else if ic.name == crate::js_str!("charAt") {
                                crate::builtins::OrdinaryObject::str_proto_char_at_if_intrinsic(ctx)
                            } else {
                                None
                            };
                            if let Some(str_fn) = fast_str_fn {
                                let this_val =
                                    unsafe { ctx.vm.stack.stack.get_unchecked(obj_slot).clone() };
                                ctx.vm.stack.stack.push(this_val);
                                ctx.vm.stack.stack.push(str_fn);
                                return PushMethodResult::Done(op_end_pc);
                            }
                            let str_proto = ctx
                                .vm
                                .frame()
                                .realm
                                .intrinsics()
                                .constructors()
                                .string()
                                .prototype();
                            if let Some((slot, result)) = unsafe {
                                str_proto.with_ref_fast(|obj| {
                                    ic.get_value_fast(obj, *ic_epoch, &ctx.vm.megamorphic_cache)
                                })
                            } && (!slot.attributes.has_get() || !result.is_object())
                            {
                                let this_val =
                                    unsafe { ctx.vm.stack.stack.get_unchecked(obj_slot).clone() };
                                ctx.vm.stack.stack.push(this_val);
                                ctx.vm.stack.stack.push(result);
                                return PushMethodResult::Done(op_end_pc);
                            }
                            if let Some(desc) = str_proto
                                .borrow()
                                .properties()
                                .get(&crate::property::PropertyKey::String(ic.name.clone()))
                                && let Some(val) = desc.value()
                            {
                                let result = val.clone();
                                let this_val =
                                    unsafe { ctx.vm.stack.stack.get_unchecked(obj_slot).clone() };
                                ctx.vm.stack.stack.push(this_val);
                                ctx.vm.stack.stack.push(result);
                                return PushMethodResult::Done(op_end_pc);
                            }
                        }
                        return PushMethodResult::Miss;
                    };

                    #[cfg(not(feature = "jsvalue-enum"))]
                    if next_b == Opcode::GetThisPropertyByName as u8
                        || next_b == Opcode::GetNameGlobal as u8
                    {
                        let b = next_b;
                        let ext_info: Option<(u8, usize, usize, usize, usize, bool, usize)> = if b
                            == Opcode::GetThisPropertyByName as u8
                            && flags.contains(CallFrameFlags::THIS_VALUE_CACHED)
                            && op_end_pc + 19 <= bytes_len
                            && unsafe { *bytes_ptr.add(op_end_pc + 9) }
                                == Opcode::PushFromRegisterTake as u8
                            && read_u32!(bytes_ptr, op_end_pc + 1)
                                == read_u32!(bytes_ptr, op_end_pc + 10)
                        {
                            let p_ic_idx = read_u32!(bytes_ptr, op_end_pc + 5) as usize;
                            if unsafe { *bytes_ptr.add(op_end_pc + 14) } == Opcode::Call as u8
                                && read_u32!(bytes_ptr, op_end_pc + 15) == 1
                            {
                                Some((1, p_ic_idx, 0, 1, 0, false, op_end_pc + 19))
                            } else if op_end_pc + 24 <= bytes_len
                                && is_push_reg_opcode(unsafe { *bytes_ptr.add(op_end_pc + 14) })
                                && unsafe { *bytes_ptr.add(op_end_pc + 19) } == Opcode::Call as u8
                                && read_u32!(bytes_ptr, op_end_pc + 20) == 2
                            {
                                let take_a1 = unsafe { *bytes_ptr.add(op_end_pc + 14) }
                                    == Opcode::PushFromRegisterTake as u8;
                                let a1_r = read_u32!(bytes_ptr, op_end_pc + 15) as usize;
                                Some((1, p_ic_idx, 0, 2, a1_r, take_a1, op_end_pc + 24))
                            } else {
                                None
                            }
                        } else if b == Opcode::GetNameGlobal as u8
                            && op_end_pc + 23 <= bytes_len
                            && unsafe { *bytes_ptr.add(op_end_pc + 13) }
                                == Opcode::PushFromRegisterTake as u8
                            && read_u32!(bytes_ptr, op_end_pc + 1)
                                == read_u32!(bytes_ptr, op_end_pc + 14)
                            && unsafe { *bytes_ptr.add(op_end_pc + 18) } == Opcode::Call as u8
                            && read_u32!(bytes_ptr, op_end_pc + 19) == 1
                        {
                            let bind_idx = read_u32!(bytes_ptr, op_end_pc + 5) as usize;
                            let g_ic_idx = read_u32!(bytes_ptr, op_end_pc + 9) as usize;
                            Some((2, g_ic_idx, bind_idx, 1, 0, false, op_end_pc + 23))
                        } else {
                            None
                        };
                        if let Some((
                            a0_kind,
                            a0_ic_idx,
                            a0_bind_idx,
                            argc,
                            a1_r,
                            take_a1,
                            next_pc,
                        )) = ext_info
                        {
                            let shape_addr =
                                unsafe { obj_ref.as_ref_fast().shape().to_addr_usize() };
                            if let Some((cb_ptr, proto_val_raw)) =
                                ic.lookup_fast_method(shape_addr, *ic_epoch, caller_realm_addr)
                            {
                                let a0_opt = if a0_kind == 1 {
                                    let p_ic =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(a0_ic_idx) };
                                    unsafe { ctx.vm.stack.stack.get_unchecked(this_slot) }
                                        .as_object_borrowed()
                                        .and_then(|to| {
                                            let o = unsafe { to.as_ref_fast() };
                                            let s = p_ic.lookup_own_data_slot(
                                                o.shape().to_addr_usize(),
                                                *ic_epoch,
                                            )?;
                                            Some(unsafe {
                                                o.properties().storage.get_unchecked(s).clone()
                                            })
                                        })
                                } else {
                                    let locator =
                                        unsafe { &(*code_block_ptr).bindings[a0_bind_idx] };
                                    let frame = ctx.vm.frame();
                                    let global_env = frame.realm.environment();
                                    let clean_env = fast_env_is_clean(
                                        cur_is_fast,
                                        cur_env_ptr,
                                        frame,
                                        global_env,
                                    );
                                    if locator.is_global() && clean_env {
                                        let g_ic = unsafe {
                                            (&(*code_block_ptr).ic).get_unchecked(a0_ic_idx)
                                        };
                                        if g_ic.is_absent_from_global_lexical(&frame.realm) {
                                            let gobj = unsafe {
                                                frame.realm.global_object().as_ref_fast()
                                            };
                                            g_ic.lookup_own_data_slot(
                                                gobj.shape().to_addr_usize(),
                                                *ic_epoch,
                                            )
                                            .map(
                                                |s| unsafe {
                                                    gobj.properties()
                                                        .storage
                                                        .get_unchecked(s)
                                                        .clone()
                                                },
                                            )
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                };
                                if let Some(a0_val) = a0_opt {
                                    let cb = unsafe { &*cb_ptr };
                                    let stack_len = ctx.vm.stack.stack.len();
                                    if can_push_frame
                                        && stack_len + 2 + argc + cb.register_count as usize
                                            <= stack_size_limit
                                    {
                                        drop(obj_ref);
                                        let allow_tail = cur_is_fast
                                            && !flags.contains(CallFrameFlags::CONSTRUCT);
                                        let callee_ret_dst = peek_ret_dst_tail!(
                                            bytes_ptr, bytes_len, next_pc, allow_tail
                                        );
                                        let is_lexical = cb.this_mode
                                            == crate::builtins::function::ThisMode::Lexical;
                                        let new_flags = if is_lexical {
                                            CallFrameFlags::empty()
                                        } else {
                                            CallFrameFlags::THIS_VALUE_CACHED
                                        };
                                        let obj_is_taken =
                                            argc == 2 && take_a1 && (rp + a1_r) == obj_slot;
                                        let borrow_this = !is_lexical && !obj_is_taken;
                                        let this_val = if borrow_this {
                                            JsValue::undefined()
                                        } else {
                                            unsafe {
                                                ctx.vm.stack.stack.get_unchecked(obj_slot).clone()
                                            }
                                        };
                                        let a1_opt = if argc == 2 {
                                            Some(unsafe {
                                                read_or_take_reg(
                                                    &mut ctx.vm.stack.stack,
                                                    rp + a1_r,
                                                    take_a1,
                                                )
                                            })
                                        } else {
                                            None
                                        };
                                        let reg_count = cb.register_count as usize;
                                        let param_count = cb.simple_param_count as usize;
                                        let (new_fp, new_rp, new_argc, entry_pc) = if param_count
                                            > 0
                                        {
                                            let total = 2 + reg_count;
                                            ctx.vm.stack.stack.reserve(total);
                                            unsafe {
                                                let ptr =
                                                    ctx.vm.stack.stack.as_mut_ptr().add(stack_len);
                                                std::ptr::write(ptr, this_val);
                                                std::ptr::write(ptr.add(1), JsValue::undefined());
                                                let reg_ptr = ptr.add(2);
                                                for i in 0..reg_count {
                                                    std::ptr::write(
                                                        reg_ptr.add(i),
                                                        JsValue::undefined(),
                                                    );
                                                }
                                                std::ptr::write(
                                                    reg_ptr.add(cb.simple_param_regs[0] as usize),
                                                    a0_val,
                                                );
                                                if let Some(a1_val) = a1_opt {
                                                    if param_count >= 2 {
                                                        std::ptr::write(
                                                            reg_ptr.add(
                                                                cb.simple_param_regs[1] as usize,
                                                            ),
                                                            a1_val,
                                                        );
                                                    } else {
                                                        drop(a1_val);
                                                    }
                                                }
                                                ctx.vm.stack.stack.set_len(stack_len + total);
                                            }
                                            (stack_len, stack_len + 2, 0, param_count * 9)
                                        } else {
                                            let total = 2 + argc + reg_count;
                                            ctx.vm.stack.stack.reserve(total);
                                            unsafe {
                                                let ptr =
                                                    ctx.vm.stack.stack.as_mut_ptr().add(stack_len);
                                                std::ptr::write(ptr, this_val);
                                                std::ptr::write(ptr.add(1), JsValue::undefined());
                                                std::ptr::write(ptr.add(2), a0_val);
                                                if let Some(a1_val) = a1_opt {
                                                    std::ptr::write(ptr.add(3), a1_val);
                                                }
                                                let reg_ptr = ptr.add(2 + argc);
                                                for i in 0..reg_count {
                                                    std::ptr::write(
                                                        reg_ptr.add(i),
                                                        JsValue::undefined(),
                                                    );
                                                }
                                                ctx.vm.stack.stack.set_len(stack_len + total);
                                            }
                                            (stack_len, stack_len + 2 + argc, argc, 0)
                                        };
                                        let new_this_slot =
                                            if borrow_this { obj_slot } else { new_fp };
                                        return PushMethodResult::EnterFrame {
                                            new_fp,
                                            new_this_slot,
                                            new_rp,
                                            new_argc,
                                            entry_pc,
                                            next_pc,
                                            callee_ret_dst,
                                            new_flags,
                                            cb_ptr,
                                            func_bits: proto_val_raw,
                                        };
                                    }
                                }
                            }
                        }
                    }

                    let fused_info: Option<(usize, usize, usize, usize, u8, usize)> = if next_b
                        == Opcode::Call as u8
                        && op_end_pc + 5 <= bytes_len
                        && read_u32!(bytes_ptr, op_end_pc + 1) == 0
                    {
                        Some((0, 0, 0, 0, 0, op_end_pc + 5))
                    } else if is_push_reg_opcode(next_b) {
                        if op_end_pc + 10 <= bytes_len
                            && unsafe { *bytes_ptr.add(op_end_pc + 5) } == Opcode::Call as u8
                            && read_u32!(bytes_ptr, op_end_pc + 6) == 1
                        {
                            let tm = u8::from(next_b == Opcode::PushFromRegisterTake as u8);
                            Some((
                                1,
                                read_u32!(bytes_ptr, op_end_pc + 1) as usize,
                                0,
                                0,
                                tm,
                                op_end_pc + 10,
                            ))
                        } else if op_end_pc + 15 <= bytes_len
                            && is_push_reg_opcode(unsafe { *bytes_ptr.add(op_end_pc + 5) })
                            && unsafe { *bytes_ptr.add(op_end_pc + 10) } == Opcode::Call as u8
                            && read_u32!(bytes_ptr, op_end_pc + 11) == 2
                        {
                            let tm = u8::from(next_b == Opcode::PushFromRegisterTake as u8)
                                | (u8::from(
                                    unsafe { *bytes_ptr.add(op_end_pc + 5) }
                                        == Opcode::PushFromRegisterTake as u8,
                                ) << 1);
                            Some((
                                2,
                                read_u32!(bytes_ptr, op_end_pc + 1) as usize,
                                read_u32!(bytes_ptr, op_end_pc + 6) as usize,
                                0,
                                tm,
                                op_end_pc + 15,
                            ))
                        } else if op_end_pc + 20 <= bytes_len
                            && is_push_reg_opcode(unsafe { *bytes_ptr.add(op_end_pc + 5) })
                            && is_push_reg_opcode(unsafe { *bytes_ptr.add(op_end_pc + 10) })
                            && unsafe { *bytes_ptr.add(op_end_pc + 15) } == Opcode::Call as u8
                            && read_u32!(bytes_ptr, op_end_pc + 16) == 3
                        {
                            let tm = u8::from(next_b == Opcode::PushFromRegisterTake as u8)
                                | (u8::from(
                                    unsafe { *bytes_ptr.add(op_end_pc + 5) }
                                        == Opcode::PushFromRegisterTake as u8,
                                ) << 1)
                                | (u8::from(
                                    unsafe { *bytes_ptr.add(op_end_pc + 10) }
                                        == Opcode::PushFromRegisterTake as u8,
                                ) << 2);
                            Some((
                                3,
                                read_u32!(bytes_ptr, op_end_pc + 1) as usize,
                                read_u32!(bytes_ptr, op_end_pc + 6) as usize,
                                read_u32!(bytes_ptr, op_end_pc + 11) as usize,
                                tm,
                                op_end_pc + 20,
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some((argc, a0_r, a1_r, a2_r, take_mask, next_pc)) = fused_info {
                        let shape_addr =
                            unsafe { obj_ref.with_ref_fast(|obj| obj.shape().to_addr_usize()) };
                        let fast_entry = ic.lookup_fast_slot(shape_addr, *ic_epoch);
                        let resolved: Option<(Option<*const CodeBlock>, JsValue)> = {
                            #[cfg(not(feature = "jsvalue-enum"))]
                            let fast_hit = if let Some(entry) = fast_entry
                                && !entry.fast_cb.is_null()
                                && ic.fast_realm_matches(caller_realm_addr)
                            {
                                let cb_ptr = entry.fast_cb;
                                let proto_val_raw = entry.proto_val;
                                drop(obj_ref);
                                if unsafe { (*cb_ptr).leaf_fast_path } != LeafFastPath::None {
                                    let a0_opt = (argc >= 1).then_some(rp + a0_r);
                                    let a1_opt = (argc >= 2).then_some(rp + a1_r);
                                    if let Some(leaf_res) = try_exec_leaf_method(
                                        cb_ptr,
                                        obj_slot,
                                        a0_opt,
                                        a1_opt,
                                        caller_realm_addr,
                                        ic_epoch,
                                        ctx,
                                    ) {
                                        let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                        if rd < RET_DISCARD {
                                            unsafe {
                                                write_reg_cold(
                                                    ctx.vm
                                                        .stack
                                                        .stack
                                                        .as_mut_ptr()
                                                        .add(rp + rd as usize),
                                                    leaf_res,
                                                );
                                            }
                                            return PushMethodResult::Done(next_pc + 5);
                                        } else if rd == RET_DISCARD {
                                            if leaf_res.is_pointer() {
                                                drop_js_value_cold(leaf_res);
                                            } else {
                                                std::mem::forget(leaf_res);
                                            }
                                            return PushMethodResult::Done(next_pc + 1);
                                        }
                                        ctx.vm.stack.stack.push(leaf_res);
                                        return PushMethodResult::Done(next_pc);
                                    }
                                }
                                let result = unsafe {
                                    (*JsValue::from_raw_bits_borrowed(proto_val_raw)).clone()
                                };
                                Some((Some(cb_ptr), result))
                            } else {
                                let val_opt = unsafe {
                                    obj_ref.with_ref_fast(|obj| {
                                        ic.get_value_fast(obj, *ic_epoch, &ctx.vm.megamorphic_cache)
                                    })
                                };
                                drop(obj_ref);
                                if let Some((slot, result)) = val_opt
                                    && (!slot.attributes.has_get() || !result.is_object())
                                {
                                    let cb_opt = extract_fast_ordinary(&result, caller_realm_addr);
                                    Some((cb_opt, result))
                                } else {
                                    None
                                }
                            };
                            #[cfg(feature = "jsvalue-enum")]
                            let fast_hit = {
                                let _ = fast_entry;
                                let val_opt = unsafe {
                                    obj_ref.with_ref_fast(|obj| {
                                        ic.get_value_fast(obj, *ic_epoch, &ctx.vm.megamorphic_cache)
                                    })
                                };
                                drop(obj_ref);
                                if let Some((slot, result)) = val_opt
                                    && (!slot.attributes.has_get() || !result.is_object())
                                {
                                    let cb_opt = extract_fast_ordinary(&result, caller_realm_addr);
                                    Some((cb_opt, result))
                                } else {
                                    None
                                }
                            };
                            fast_hit
                        };

                        if let Some((cb_opt, result)) = resolved {
                            if let Some(cb_ptr) = cb_opt {
                                let cb = unsafe { &*cb_ptr };
                                let stack_len = ctx.vm.stack.stack.len();
                                if can_push_frame
                                    && stack_len + 2 + argc + cb.register_count as usize
                                        <= stack_size_limit
                                {
                                    let allow_tail =
                                        cur_is_fast && !flags.contains(CallFrameFlags::CONSTRUCT);
                                    let callee_ret_dst = peek_ret_dst_tail!(
                                        bytes_ptr, bytes_len, next_pc, allow_tail
                                    );
                                    let is_lexical = cb.this_mode
                                        == crate::builtins::function::ThisMode::Lexical;
                                    let new_flags = if is_lexical {
                                        CallFrameFlags::empty()
                                    } else {
                                        CallFrameFlags::THIS_VALUE_CACHED
                                    };
                                    let obj_is_taken = (argc >= 1
                                        && (take_mask & 1) != 0
                                        && (rp + a0_r) == obj_slot)
                                        || (argc >= 2
                                            && (take_mask & 2) != 0
                                            && (rp + a1_r) == obj_slot)
                                        || (argc >= 3
                                            && (take_mask & 4) != 0
                                            && (rp + a2_r) == obj_slot);
                                    let borrow_this = !is_lexical && !obj_is_taken;
                                    let this_val = if borrow_this {
                                        JsValue::undefined()
                                    } else {
                                        unsafe {
                                            ctx.vm.stack.stack.get_unchecked(obj_slot).clone()
                                        }
                                    };
                                    let (new_fp, new_rp, new_argc, entry_pc) = match argc {
                                        0 => push_call_frame_slots(
                                            &mut ctx.vm.stack.stack,
                                            this_val,
                                            result,
                                            &mut [],
                                            cb_ptr,
                                        ),
                                        1 => {
                                            let mut args = [unsafe {
                                                read_or_take_reg(
                                                    &mut ctx.vm.stack.stack,
                                                    rp + a0_r,
                                                    (take_mask & 1) != 0,
                                                )
                                            }];
                                            let r = push_call_frame_slots(
                                                &mut ctx.vm.stack.stack,
                                                this_val,
                                                result,
                                                &mut args,
                                                cb_ptr,
                                            );
                                            std::mem::forget(args);
                                            r
                                        }
                                        2 => {
                                            let a0 = unsafe {
                                                read_or_take_reg(
                                                    &mut ctx.vm.stack.stack,
                                                    rp + a0_r,
                                                    (take_mask & 1) != 0,
                                                )
                                            };
                                            let a1 = unsafe {
                                                read_or_take_reg(
                                                    &mut ctx.vm.stack.stack,
                                                    rp + a1_r,
                                                    (take_mask & 2) != 0,
                                                )
                                            };
                                            let mut args = [a0, a1];
                                            let r = push_call_frame_slots(
                                                &mut ctx.vm.stack.stack,
                                                this_val,
                                                result,
                                                &mut args,
                                                cb_ptr,
                                            );
                                            std::mem::forget(args);
                                            r
                                        }
                                        _ => {
                                            let a0 = unsafe {
                                                read_or_take_reg(
                                                    &mut ctx.vm.stack.stack,
                                                    rp + a0_r,
                                                    (take_mask & 1) != 0,
                                                )
                                            };
                                            let a1 = unsafe {
                                                read_or_take_reg(
                                                    &mut ctx.vm.stack.stack,
                                                    rp + a1_r,
                                                    (take_mask & 2) != 0,
                                                )
                                            };
                                            let a2 = unsafe {
                                                read_or_take_reg(
                                                    &mut ctx.vm.stack.stack,
                                                    rp + a2_r,
                                                    (take_mask & 4) != 0,
                                                )
                                            };
                                            let mut args = [a0, a1, a2];
                                            let r = push_call_frame_slots(
                                                &mut ctx.vm.stack.stack,
                                                this_val,
                                                result,
                                                &mut args,
                                                cb_ptr,
                                            );
                                            std::mem::forget(args);
                                            r
                                        }
                                    };
                                    let new_this_slot = if borrow_this { obj_slot } else { new_fp };
                                    return PushMethodResult::EnterFrame {
                                        new_fp,
                                        new_this_slot,
                                        new_rp,
                                        new_argc,
                                        entry_pc,
                                        next_pc,
                                        callee_ret_dst,
                                        new_flags,
                                        cb_ptr,
                                        func_bits: crate::value::RawJsValueBits::EMPTY,
                                    };
                                }
                            } else if let Some(fast_native) =
                                extract_fast_native(&result, caller_realm_addr)
                            {
                                let a0 = (argc >= 1).then(|| unsafe {
                                    ctx.vm.stack.stack.get_unchecked(rp + a0_r)
                                });
                                let a1 = (argc >= 2).then(|| unsafe {
                                    ctx.vm.stack.stack.get_unchecked(rp + a1_r)
                                });
                                let a2 = (argc >= 3).then(|| unsafe {
                                    ctx.vm.stack.stack.get_unchecked(rp + a2_r)
                                });
                                if let Some(res) = fast_native.try_call_no_ctx(a0, a1, a2) {
                                    if (take_mask & 1) != 0 {
                                        unsafe {
                                            write_reg_cold(
                                                ctx.vm.stack.stack.as_mut_ptr().add(rp + a0_r),
                                                JsValue::undefined(),
                                            );
                                        }
                                    }
                                    if (take_mask & 2) != 0 {
                                        unsafe {
                                            write_reg_cold(
                                                ctx.vm.stack.stack.as_mut_ptr().add(rp + a1_r),
                                                JsValue::undefined(),
                                            );
                                        }
                                    }
                                    if (take_mask & 4) != 0 {
                                        unsafe {
                                            write_reg_cold(
                                                ctx.vm.stack.stack.as_mut_ptr().add(rp + a2_r),
                                                JsValue::undefined(),
                                            );
                                        }
                                    }
                                    match res {
                                        Ok(res_val) => {
                                            let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                            if rd < RET_DISCARD {
                                                unsafe {
                                                    write_reg_cold(
                                                        ctx.vm
                                                            .stack
                                                            .stack
                                                            .as_mut_ptr()
                                                            .add(rp + rd as usize),
                                                        res_val,
                                                    );
                                                }
                                                return PushMethodResult::Done(next_pc + 5);
                                            } else if rd == RET_DISCARD {
                                                if res_val.is_pointer() {
                                                    drop_js_value_cold(res_val);
                                                } else {
                                                    std::mem::forget(res_val);
                                                }
                                                return PushMethodResult::Done(next_pc + 1);
                                            }
                                            ctx.vm.stack.stack.push(res_val);
                                            return PushMethodResult::Done(next_pc);
                                        }
                                        Err(err) => return PushMethodResult::Throw(next_pc, err),
                                    }
                                }
                            } else if argc == 0 || argc == 1 {
                                let res_opt = (|| -> Option<JsValue> {
                                    let fn_obj = result.as_object_borrowed()?;
                                    let nf = fn_obj
                                        .downcast_ref::<crate::native_function::NativeFunctionObject>(
                                        )?;
                                    if nf.constructor.is_some() {
                                        return None;
                                    }
                                    let fn_ptr = nf.f.as_fn_ptr()?;
                                    if argc == 0 {
                                        let array_pop: crate::native_function::NativeFunctionPointer =
                                            crate::builtins::Array::pop;
                                        if std::ptr::fn_addr_eq(fn_ptr, array_pop)
                                            && crate::builtins::Array::array_proto_chain_has_no_indices(ctx)
                                        {
                                            let default_array_shape = ctx
                                                .vm
                                                .frame()
                                                .realm
                                                .intrinsics()
                                                .templates()
                                                .array()
                                                .shape()
                                                .to_addr_usize();
                                            let this_obj = unsafe {
                                                ctx.vm.stack.stack.get_unchecked(obj_slot)
                                            }
                                            .as_object_borrowed()?;
                                            if !this_obj.is_array() {
                                                return None;
                                            }
                                            let mut b = this_obj.borrow_mut();
                                            if !b.extensible
                                                || b.shape().to_addr_usize() != default_array_shape
                                            {
                                                return None;
                                            }
                                            let props = b.properties_mut();
                                            let cur_len = props.storage[0]
                                                .as_i32()
                                                .and_then(|n| u32::try_from(n).ok())?;
                                            if cur_len == 0 {
                                                return Some(JsValue::undefined());
                                            }
                                            if props.indexed_properties.dense_len()
                                                == Some(cur_len as usize)
                                            {
                                                let v = props.indexed_properties.pop_dense()?;
                                                props.storage[0] = (cur_len - 1).into();
                                                return Some(v);
                                            }
                                        }
                                    } else {
                                        let arg_val =
                                            unsafe { ctx.vm.stack.stack.get_unchecked(rp + a0_r) };
                                        if let Some(n) = arg_val.as_number_cheap() {
                                            let math_sqrt: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::sqrt;
                                            let math_exp: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::exp;
                                            let math_abs: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::abs;
                                            let math_floor: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::floor;
                                            let math_ceil: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::ceil;
                                            let math_trunc: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::trunc;
                                            let math_fround: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::fround;
                                            let math_sin: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::sin;
                                            let math_cos: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::cos;
                                            let math_log: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::Math::log;
                                            if std::ptr::fn_addr_eq(fn_ptr, math_sqrt) {
                                                return Some(JsValue::new(n.sqrt()));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_exp) {
                                                return Some(JsValue::new(n.exp()));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_abs) {
                                                return Some(JsValue::new(n.abs()));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_floor) {
                                                return Some(JsValue::new(n.floor()));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_ceil) {
                                                return Some(JsValue::new(n.ceil()));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_trunc) {
                                                return Some(JsValue::new(n.trunc()));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_fround) {
                                                return Some(JsValue::new(f64::from(n as f32)));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_sin) {
                                                return Some(JsValue::new(n.sin()));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_cos) {
                                                return Some(JsValue::new(n.cos()));
                                            }
                                            if std::ptr::fn_addr_eq(fn_ptr, math_log) {
                                                return Some(JsValue::new(n.ln()));
                                            }
                                        }
                                    }
                                    None
                                })();
                                if let Some(res_val) = res_opt {
                                    *ic_epoch = boa_gc::collection_epoch();
                                    let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                    if rd < RET_DISCARD {
                                        unsafe {
                                            write_reg_cold(
                                                ctx.vm
                                                    .stack
                                                    .stack
                                                    .as_mut_ptr()
                                                    .add(rp + rd as usize),
                                                res_val,
                                            );
                                        }
                                        return PushMethodResult::Done(next_pc + 5);
                                    } else if rd == RET_DISCARD {
                                        if res_val.is_pointer() {
                                            drop_js_value_cold(res_val);
                                        } else {
                                            std::mem::forget(res_val);
                                        }
                                        return PushMethodResult::Done(next_pc + 1);
                                    }
                                    ctx.vm.stack.stack.push(res_val);
                                    return PushMethodResult::Done(next_pc);
                                }
                            }
                            let this_val =
                                unsafe { ctx.vm.stack.stack.get_unchecked(obj_slot).clone() };
                            ctx.vm.stack.stack.push(this_val);
                            ctx.vm.stack.stack.push(result);
                            return PushMethodResult::Done(op_end_pc);
                        }
                        return PushMethodResult::Miss;
                    }

                    let val_opt = unsafe {
                        obj_ref.with_ref_fast(|obj| {
                            ic.get_value_fast(obj, *ic_epoch, &ctx.vm.megamorphic_cache)
                        })
                    };
                    drop(obj_ref);
                    if let Some((slot, result)) = val_opt
                        && (!slot.attributes.has_get() || !result.is_object())
                    {
                        let this_val =
                            unsafe { ctx.vm.stack.stack.get_unchecked(obj_slot).clone() };
                        ctx.vm.stack.stack.push(this_val);
                        ctx.vm.stack.stack.push(result);
                        return PushMethodResult::Done(op_end_pc);
                    }
                    PushMethodResult::Miss
                }

                macro_rules! finish_fast_return {
                    ($cur_ret_dst:expr, $cur_fp:expr, $result:expr) => {{
                        if $cur_ret_dst < RET_DIRECT_REG_BIT {
                            unsafe {
                                write_reg_cold(
                                    self.vm
                                        .stack
                                        .stack
                                        .as_mut_ptr()
                                        .add(rp + $cur_ret_dst as usize),
                                    $result,
                                );
                                fast_truncate_stack(&mut self.vm.stack.stack, $cur_fp);
                            }
                            pc += 5;
                        } else if $cur_ret_dst < RET_DIRECT_DISCARD {
                            let dst_reg = ($cur_ret_dst & !RET_DIRECT_REG_BIT) as usize;
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst_reg),
                                    $result,
                                );
                                fast_truncate_stack(&mut self.vm.stack.stack, $cur_fp);
                            }
                        } else if $cur_ret_dst == RET_DIRECT_DISCARD {
                            if $result.is_pointer() {
                                drop_js_value_cold($result);
                            } else {
                                std::mem::forget($result);
                            }
                            unsafe {
                                fast_truncate_stack(&mut self.vm.stack.stack, $cur_fp);
                            }
                        } else if $cur_ret_dst == RET_DISCARD {
                            if $result.is_pointer() {
                                drop_js_value_cold($result);
                            } else {
                                std::mem::forget($result);
                            }
                            unsafe {
                                fast_truncate_stack(&mut self.vm.stack.stack, $cur_fp);
                            }
                            pc += 1;
                        } else {
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add($cur_fp),
                                    $result,
                                );
                                fast_truncate_stack(&mut self.vm.stack.stack, $cur_fp + 1);
                            }
                        }
                    }};
                }

                'op_loop: loop {
                    macro_rules! safepoint {
                        ($ticks:expr) => {{
                            $ticks = $ticks.wrapping_add(1);
                            if ($ticks & 0xFF) == 0 {
                                let (interrupted, new_epoch) =
                                    run_safepoint_cold(&self.interrupt_hook);
                                ic_epoch = new_epoch;
                                if interrupted {
                                    break 'op_loop;
                                }
                            }
                        }};
                    }

                    macro_rules! finish_direct_call_res {
                        ($dst_raw:expr, $val:expr, $next_pc:expr) => {{
                            let __val = $val;
                            let __next = $next_pc;
                            if $dst_raw != u32::MAX {
                                if let Some(__b) = __val.as_boolean()
                                    && __next + 9 <= bytes_len
                                    && unsafe { *bytes_ptr.add(__next) }
                                        == Opcode::JumpIfFalse as u8
                                    && read_u32!(bytes_ptr, __next + 5) == $dst_raw
                                {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm
                                                .stack
                                                .stack
                                                .as_mut_ptr()
                                                .add(rp + $dst_raw as usize),
                                            __val,
                                        );
                                    }
                                    if !__b {
                                        let target = read_u32!(bytes_ptr, __next + 1) as usize;
                                        if target <= __next {
                                            safepoint!(safepoint_ticks);
                                        }
                                        pc = target;
                                    } else {
                                        pc = __next + 9;
                                    }
                                    continue;
                                }
                                unsafe {
                                    write_reg_cold(
                                        self.vm
                                            .stack
                                            .stack
                                            .as_mut_ptr()
                                            .add(rp + $dst_raw as usize),
                                        __val,
                                    );
                                }
                            } else if __val.is_pointer() {
                                drop_js_value_cold(__val);
                            } else {
                                std::mem::forget(__val);
                            }
                            pc = __next;
                            continue;
                        }};
                    }

                    if pc >= bytes_len {
                        if cur_is_fast {
                            materialize_fast_frames(
                                &mut self.vm,
                                &mut fast_frames,
                                FastFrame {
                                    fp: fp as u32,
                                    this_slot: this_slot as u32,
                                    rp: rp as u32,
                                    arg_count: arg_count as u32,
                                    pc: pc as u32,
                                    ret_dst,
                                    loop_iteration_count: loop_iter,
                                    code_block: code_block_ptr,
                                    func_bits: cur_func_bits,
                                    env_ptr: cur_env_ptr,
                                    flags,
                                },
                                &mut fast_locators,
                                &mut fast_iterators,
                            );
                        } else if !fast_locators.is_empty() {
                            flush_fast_locators(&mut self.vm, &mut fast_locators);
                        }
                        return CompletionRecord::Throw(JsError::from_native(
                            JsNativeError::error(),
                        ));
                    }

                    // SAFETY: `pc < bytes_len` and `code_block.bytecode.bytes` stays alive
                    // behind `Gc<CodeBlock>` (rooted either in `vm.frames` or `stack[fp + 1]`).
                    let byte = unsafe { *bytes_ptr.add(pc) };

                    let mut direct_req_ready = false;
                    let mut direct_req_val = std::mem::MaybeUninit::<DirectCallReq>::uninit();
                    let mut fast_ret_ready = false;
                    let mut fast_ret_val = std::mem::MaybeUninit::<JsValue>::uninit();
                    let mut accessor_req_ready = false;
                    let mut accessor_req_val = std::mem::MaybeUninit::<AccessorReq>::uninit();

                    macro_rules! dispatch_cached_getter {
                        ($obj_stack_idx:expr, $dst_reg:expr, $getter_val:expr, $next_pc:expr) => {{
                            accessor_req_val.write(AccessorReq {
                                is_setter: false,
                                take: false,
                                obj_stack_idx: $obj_stack_idx,
                                dst_or_val_idx: $dst_reg,
                                next_pc: $next_pc,
                                accessor_val: $getter_val,
                            });
                            accessor_req_ready = true;
                        }};
                    }

                    macro_rules! dispatch_cached_setter {
                        ($obj_stack_idx:expr, $val_stack_idx:expr, $take:expr, $setter_val:expr, $next_pc:expr) => {{
                            accessor_req_val.write(AccessorReq {
                                is_setter: true,
                                take: $take,
                                obj_stack_idx: $obj_stack_idx,
                                dst_or_val_idx: $val_stack_idx,
                                next_pc: $next_pc,
                                accessor_val: $setter_val,
                            });
                            accessor_req_ready = true;
                        }};
                    }
                    match Opcode::decode(byte) {
                        Opcode::Move => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let src = read_u32!(bytes_ptr, pc + 5) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let val = unsafe { stack.get_unchecked(rp + src).clone() };
                            unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), val) };
                            pc += 9;
                            continue;
                        }
                        Opcode::MoveTake => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let src = read_u32!(bytes_ptr, pc + 5) as usize;
                            let base = self.vm.stack.stack.as_mut_ptr();
                            unsafe {
                                let val =
                                    std::ptr::replace(base.add(rp + src), JsValue::undefined());
                                write_reg_cold(base.add(rp + dst), val);
                            }
                            pc += 9;
                            continue;
                        }
                        Opcode::StoreZero => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::new(0i32),
                                );
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreOne => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::new(1i32),
                                );
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreInt8 => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val =
                                unsafe { bytes_ptr.add(pc + 5).cast::<i8>().read_unaligned() };
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::new(i32::from(val)),
                                );
                            }
                            pc += 6;
                            continue;
                        }
                        Opcode::StoreInt16 => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val =
                                unsafe { bytes_ptr.add(pc + 5).cast::<i16>().read_unaligned() };
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::new(i32::from(val)),
                                );
                            }
                            pc += 7;
                            continue;
                        }
                        Opcode::StoreInt32 => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val =
                                unsafe { bytes_ptr.add(pc + 5).cast::<i32>().read_unaligned() };
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::new(val),
                                );
                            }
                            pc += 9;
                            continue;
                        }
                        Opcode::StoreDouble => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val =
                                unsafe { bytes_ptr.add(pc + 5).cast::<f64>().read_unaligned() };
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::new(val),
                                );
                            }
                            pc += 13;
                            continue;
                        }
                        Opcode::StoreFloat => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val =
                                unsafe { bytes_ptr.add(pc + 5).cast::<f32>().read_unaligned() };
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::new(val),
                                );
                            }
                            pc += 9;
                            continue;
                        }
                        Opcode::StoreNull => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                            unsafe {
                                write_reg_cold(stack_ptr.add(rp + dst), JsValue::null());
                            }
                            let next_pc = pc + 5;
                            if next_pc + 13 <= bytes_len {
                                let eq_op = unsafe { *bytes_ptr.add(next_pc) };
                                if (eq_op == Opcode::StrictEq as u8
                                    || eq_op == Opcode::StrictNotEq as u8)
                                    && read_u32!(bytes_ptr, next_pc + 9) as usize == dst
                                {
                                    let eq_dst = read_u32!(bytes_ptr, next_pc + 1) as usize;
                                    let lhs_r = read_u32!(bytes_ptr, next_pc + 5) as usize;
                                    let is_null = unsafe { (*stack_ptr.add(rp + lhs_r)).is_null() };
                                    let res = if eq_op == Opcode::StrictEq as u8 {
                                        is_null
                                    } else {
                                        !is_null
                                    };
                                    unsafe {
                                        write_reg_cold(
                                            stack_ptr.add(rp + eq_dst),
                                            JsValue::new(res),
                                        );
                                    }
                                    let j_pc = next_pc + 13;
                                    if j_pc + 9 <= bytes_len {
                                        let j_op = unsafe { *bytes_ptr.add(j_pc) };
                                        if (j_op == Opcode::JumpIfFalse as u8
                                            || j_op == Opcode::JumpIfTrue as u8)
                                            && read_u32!(bytes_ptr, j_pc + 5) as usize == eq_dst
                                        {
                                            let take = if j_op == Opcode::JumpIfFalse as u8 {
                                                !res
                                            } else {
                                                res
                                            };
                                            pc = if take {
                                                read_u32!(bytes_ptr, j_pc + 1) as usize
                                            } else {
                                                j_pc + 9
                                            };
                                            continue;
                                        }
                                    }
                                    pc = j_pc;
                                    continue;
                                }
                            }
                            pc = next_pc;
                            continue;
                        }
                        Opcode::StoreTrue => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::new(true),
                                );
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreFalse => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                            unsafe {
                                write_reg_cold(stack_ptr.add(rp + dst), JsValue::new(false));
                            }
                            let next_pc = pc + 5;
                            if next_pc + 13 <= bytes_len {
                                let eq_op = unsafe { *bytes_ptr.add(next_pc) };
                                if (eq_op == Opcode::StrictEq as u8
                                    || eq_op == Opcode::StrictNotEq as u8)
                                    && read_u32!(bytes_ptr, next_pc + 9) as usize == dst
                                {
                                    let eq_dst = read_u32!(bytes_ptr, next_pc + 1) as usize;
                                    let lhs_r = read_u32!(bytes_ptr, next_pc + 5) as usize;
                                    let is_false = unsafe {
                                        (*stack_ptr.add(rp + lhs_r)).as_boolean() == Some(false)
                                    };
                                    let res = if eq_op == Opcode::StrictEq as u8 {
                                        is_false
                                    } else {
                                        !is_false
                                    };
                                    unsafe {
                                        write_reg_cold(
                                            stack_ptr.add(rp + eq_dst),
                                            JsValue::new(res),
                                        );
                                    }
                                    let j_pc = next_pc + 13;
                                    if j_pc + 9 <= bytes_len {
                                        let j_op = unsafe { *bytes_ptr.add(j_pc) };
                                        if (j_op == Opcode::JumpIfFalse as u8
                                            || j_op == Opcode::JumpIfTrue as u8)
                                            && read_u32!(bytes_ptr, j_pc + 5) as usize == eq_dst
                                        {
                                            let take = if j_op == Opcode::JumpIfFalse as u8 {
                                                !res
                                            } else {
                                                res
                                            };
                                            pc = if take {
                                                read_u32!(bytes_ptr, j_pc + 1) as usize
                                            } else {
                                                j_pc + 9
                                            };
                                            continue;
                                        }
                                    }
                                    pc = j_pc;
                                    continue;
                                }
                            }
                            pc = next_pc;
                            continue;
                        }
                        Opcode::TypeOf => {
                            let reg = read_u32!(bytes_ptr, pc + 1) as usize;
                            let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                            let ty_val: JsValue =
                                unsafe { (*stack_ptr.add(rp + reg)).js_type_of().into() };
                            unsafe {
                                write_reg_cold(stack_ptr.add(rp + reg), ty_val);
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreUndefined => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    JsValue::undefined(),
                                );
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreNewArray => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let arr = self
                                .vm
                                .frame()
                                .realm
                                .intrinsics()
                                .templates()
                                .array()
                                .create(crate::builtins::Array, Vec::from([JsValue::new(0)]));
                            ic_epoch = boa_gc::collection_epoch();
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    arr.into(),
                                );
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreEmptyObject => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let obj = self
                                .vm
                                .frame()
                                .realm
                                .intrinsics()
                                .templates()
                                .ordinary_object()
                                .create(crate::builtins::OrdinaryObject, Vec::default());
                            ic_epoch = boa_gc::collection_epoch();
                            unsafe {
                                write_reg_cold(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                    obj.into(),
                                );
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreLiteral => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let idx = read_u32!(bytes_ptr, pc + 5) as usize;
                            let constant = unsafe { &(&(*code_block_ptr).constants)[idx] };
                            let value: JsValue = match constant {
                                Constant::BigInt(v) => v.clone().into(),
                                Constant::String(v) => v.clone().into(),
                                _ => unreachable!("constant should be a string or bigint"),
                            };
                            unsafe { *self.vm.stack.stack.get_unchecked_mut(rp + dst) = value };
                            pc += 9;
                            continue;
                        }
                        Opcode::SetAccumulator => {
                            let src = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val =
                                unsafe { self.vm.stack.stack.get_unchecked(rp + src).clone() };
                            self.vm.return_value = val;
                            pc += 5;
                            continue;
                        }
                        Opcode::SetAccumulatorTake => {
                            let src = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val = unsafe {
                                std::ptr::replace(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + src),
                                    JsValue::undefined(),
                                )
                            };
                            self.vm.return_value = val;
                            pc += 5;
                            continue;
                        }
                        Opcode::GetArgument => {
                            let idx = read_u32!(bytes_ptr, pc + 1) as usize;
                            let dst = read_u32!(bytes_ptr, pc + 5) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let val = if idx < arg_count {
                                unsafe { stack.get_unchecked(fp + 2 + idx).clone() }
                            } else {
                                JsValue::undefined()
                            };
                            unsafe { *stack.get_unchecked_mut(rp + dst) = val };
                            pc += 9;
                            continue;
                        }
                        Opcode::This => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                let stack = &mut self.vm.stack.stack;
                                let val = unsafe { stack.get_unchecked(this_slot).clone() };
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), val) };
                                pc += 5;
                                continue;
                            } else if cur_is_fast
                                && unsafe {
                                    (*code_block_ptr).this_mode
                                        != crate::builtins::function::ThisMode::Lexical
                                }
                            {
                                let g: JsValue = self.vm.frame().realm.global_this().clone().into();
                                let stack = &mut self.vm.stack.stack;
                                unsafe {
                                    *stack.get_unchecked_mut(fp) = g.clone();
                                    write_reg_cold(stack.as_mut_ptr().add(rp + dst), g);
                                }
                                this_slot = fp;
                                flags |= CallFrameFlags::THIS_VALUE_CACHED;
                                pc += 5;
                                continue;
                            }
                        }
                        Opcode::PushFromRegister => {
                            let src = read_u32!(bytes_ptr, pc + 1) as usize;
                            // Fused zero-stack-traffic 1-arg free call (`f(x)`):
                            // `PushFromRegister 0 (undefined); PushFromRegister[Take] fn; PushFromRegister[Take] a0; Call 1; [PopIntoRegister|Pop]`
                            if src == CallFrame::UNDEFINED_REGISTER_INDEX && pc + 20 <= bytes_len {
                                let b1 = unsafe { *bytes_ptr.add(pc + 5) };
                                let b2 = unsafe { *bytes_ptr.add(pc + 10) };
                                if (b1 == Opcode::PushFromRegister as u8
                                    || b1 == Opcode::PushFromRegisterTake as u8)
                                    && (b2 == Opcode::PushFromRegister as u8
                                        || b2 == Opcode::PushFromRegisterTake as u8)
                                    && unsafe { *bytes_ptr.add(pc + 15) } == Opcode::Call as u8
                                    && read_u32!(bytes_ptr, pc + 16) == 1
                                {
                                    let fn_r = read_u32!(bytes_ptr, pc + 6) as usize;
                                    let a0_r = read_u32!(bytes_ptr, pc + 11) as usize;
                                    if let Some((cb_ptr, callee_env_ptr)) =
                                        extract_fast_ordinary_or_closure(
                                            unsafe { self.vm.stack.stack.get_unchecked(rp + fn_r) },
                                            caller_realm_addr,
                                        )
                                        && unsafe { (*cb_ptr).leaf_fast_path } != LeafFastPath::None
                                        && let Some(leaf_res) = try_exec_leaf_free_or_closure(
                                            cb_ptr,
                                            callee_env_ptr,
                                            Some(rp + a0_r),
                                            None,
                                            caller_realm_addr,
                                            ic_epoch,
                                            self,
                                        )
                                    {
                                        if b1 == Opcode::PushFromRegisterTake as u8 {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(rp + fn_r),
                                                    JsValue::undefined(),
                                                );
                                            }
                                        }
                                        if b2 == Opcode::PushFromRegisterTake as u8 {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(rp + a0_r),
                                                    JsValue::undefined(),
                                                );
                                            }
                                        }
                                        let call_end = pc + 20;
                                        let rd = peek_ret_dst!(bytes_ptr, bytes_len, call_end);
                                        if rd < RET_DISCARD {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm
                                                        .stack
                                                        .stack
                                                        .as_mut_ptr()
                                                        .add(rp + rd as usize),
                                                    leaf_res,
                                                );
                                            }
                                            pc = call_end + 5;
                                        } else if rd == RET_DISCARD {
                                            if leaf_res.is_pointer() {
                                                if boa_gc::finalizer_safe() {
                                                    unsafe {
                                                        leaf_res.drop_pointer_when_finalizer_safe();
                                                    }
                                                } else {
                                                    drop_js_value_cold(leaf_res);
                                                }
                                            } else {
                                                std::mem::forget(leaf_res);
                                            }
                                            pc = call_end + 1;
                                        } else {
                                            self.vm.stack.stack.push(leaf_res);
                                            pc = call_end;
                                        }
                                        continue;
                                    }
                                }
                            }
                            let val =
                                unsafe { self.vm.stack.stack.get_unchecked(rp + src).clone() };
                            self.vm.stack.stack.push(val);
                            pc += 5;
                            continue;
                        }
                        Opcode::PushFromRegisterTake => {
                            let src = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val = unsafe {
                                std::ptr::replace(
                                    self.vm.stack.stack.as_mut_ptr().add(rp + src),
                                    JsValue::undefined(),
                                )
                            };
                            self.vm.stack.stack.push(val);
                            pc += 5;
                            continue;
                        }
                        Opcode::PopIntoRegister => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val = self.vm.stack.pop();
                            unsafe {
                                write_reg_cold(self.vm.stack.stack.as_mut_ptr().add(rp + dst), val);
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::Pop => {
                            self.vm.stack.pop();
                            pc += 1;
                            continue;
                        }
                        Opcode::Add => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.add_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::AddMul => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let acc_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let a_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let b_r = read_u32!(bytes_ptr, pc + 13) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (acc, a, b) = unsafe {
                                (
                                    stack.get_unchecked(rp + acc_r),
                                    stack.get_unchecked(rp + a_r),
                                    stack.get_unchecked(rp + b_r),
                                )
                            };
                            if let Some(res) = opcode::add_mul_fast(acc, a, b) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 17;
                                continue;
                            }
                        }
                        Opcode::MulAdd => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let a_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let b_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let c_r = read_u32!(bytes_ptr, pc + 13) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (a, b, c) = unsafe {
                                (
                                    stack.get_unchecked(rp + a_r),
                                    stack.get_unchecked(rp + b_r),
                                    stack.get_unchecked(rp + c_r),
                                )
                            };
                            if let Some(res) = opcode::add_mul_fast(c, a, b) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 17;
                                continue;
                            }
                        }
                        Opcode::SubMul => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let acc_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let a_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let b_r = read_u32!(bytes_ptr, pc + 13) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (acc, a, b) = unsafe {
                                (
                                    stack.get_unchecked(rp + acc_r),
                                    stack.get_unchecked(rp + a_r),
                                    stack.get_unchecked(rp + b_r),
                                )
                            };
                            if let Some(res) = opcode::sub_mul_fast(acc, a, b) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 17;
                                continue;
                            }
                        }
                        Opcode::AddImm => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs =
                                unsafe { bytes_ptr.add(pc + 9).cast::<i32>().read_unaligned() };
                            let stack = &mut self.vm.stack.stack;
                            let lhs = unsafe { stack.get_unchecked(rp + lhs_r) };
                            if let Some(x) = lhs.as_i32() {
                                let res = x.checked_add(rhs).map_or_else(
                                    || JsValue::new(f64::from(x) + f64::from(rhs)),
                                    JsValue::new,
                                );
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                            if let Some(x) = lhs.as_number_cheap() {
                                unsafe {
                                    write_reg_cold(
                                        stack.as_mut_ptr().add(rp + dst),
                                        JsValue::new(x + f64::from(rhs)),
                                    );
                                }
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::BitAndImm => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs =
                                unsafe { bytes_ptr.add(pc + 9).cast::<i32>().read_unaligned() };
                            let stack = &mut self.vm.stack.stack;
                            if let Some(x) =
                                unsafe { stack.get_unchecked(rp + lhs_r).as_int32_fast() }
                            {
                                unsafe {
                                    write_reg_cold(
                                        stack.as_mut_ptr().add(rp + dst),
                                        JsValue::new(x & rhs),
                                    );
                                }
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::ShiftRightImm => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs = unsafe { *bytes_ptr.add(pc + 9) };
                            let stack = &mut self.vm.stack.stack;
                            if let Some(x) =
                                unsafe { stack.get_unchecked(rp + lhs_r).as_int32_fast() }
                            {
                                unsafe {
                                    write_reg_cold(
                                        stack.as_mut_ptr().add(rp + dst),
                                        JsValue::new(x.wrapping_shr(u32::from(rhs))),
                                    );
                                }
                                pc += 10;
                                continue;
                            }
                        }
                        Opcode::ShiftLeftImm => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs = unsafe { *bytes_ptr.add(pc + 9) };
                            let stack = &mut self.vm.stack.stack;
                            if let Some(x) =
                                unsafe { stack.get_unchecked(rp + lhs_r).as_int32_fast() }
                            {
                                unsafe {
                                    write_reg_cold(
                                        stack.as_mut_ptr().add(rp + dst),
                                        JsValue::new(x.wrapping_shl(u32::from(rhs))),
                                    );
                                }
                                pc += 10;
                                continue;
                            }
                        }
                        Opcode::Sub => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.sub_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::Mul => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.mul_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::Div => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.div_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::Mod => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.rem_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::BitAnd => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.bitand_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::BitOr => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.bitor_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::BitXor => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.bitxor_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::ShiftLeft => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.shl_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::ShiftRight => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.shr_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::UnsignedShiftRight => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.ushr_fast(rhs) {
                                unsafe { write_reg_cold(stack.as_mut_ptr().add(rp + dst), res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::BitNot => {
                            let r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let stack = &mut self.vm.stack.stack;
                            if let Some(i) = unsafe { stack.get_unchecked(rp + r).as_int32_fast() }
                            {
                                unsafe {
                                    write_reg_cold(
                                        stack.as_mut_ptr().add(rp + r),
                                        JsValue::new(!i),
                                    );
                                }
                                pc += 5;
                                continue;
                            }
                        }
                        Opcode::ToInt32 => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let src = read_u32!(bytes_ptr, pc + 5) as usize;
                            let stack = &mut self.vm.stack.stack;
                            if let Some(i) =
                                unsafe { stack.get_unchecked(rp + src).as_int32_fast() }
                            {
                                unsafe {
                                    write_reg_cold(
                                        stack.as_mut_ptr().add(rp + dst),
                                        JsValue::new(i),
                                    );
                                }
                                pc += 9;
                                continue;
                            }
                        }
                        Opcode::Neg => {
                            let r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let val = unsafe { stack.get_unchecked(rp + r) };
                            if let Some(i) = val.as_i32() {
                                let res = if i != 0 && i != i32::MIN {
                                    JsValue::new(-i)
                                } else {
                                    JsValue::new(-f64::from(i))
                                };
                                unsafe { *stack.get_unchecked_mut(rp + r) = res };
                                pc += 5;
                                continue;
                            }
                            if let Some(f) = val.as_number() {
                                unsafe { *stack.get_unchecked_mut(rp + r) = JsValue::new(-f) };
                                pc += 5;
                                continue;
                            }
                        }
                        Opcode::Pos => {
                            let r = read_u32!(bytes_ptr, pc + 1) as usize;
                            if unsafe { self.vm.stack.stack.get_unchecked(rp + r).is_number() } {
                                pc += 5;
                                continue;
                            }
                        }
                        Opcode::LogicalNot => {
                            let r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let bval = unsafe { !stack.get_unchecked(rp + r).to_boolean() };
                            unsafe { *stack.get_unchecked_mut(rp + r) = JsValue::new(bval) };
                            pc += 5;
                            continue;
                        }
                        Opcode::Inc => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let src = read_u32!(bytes_ptr, pc + 5) as usize;
                            let stack = &mut self.vm.stack.stack;
                            if let Some(n) = unsafe { stack.get_unchecked(rp + src).as_i32() }
                                && n < i32::MAX
                            {
                                unsafe {
                                    write_reg_cold(
                                        stack.as_mut_ptr().add(rp + dst),
                                        JsValue::new(n + 1),
                                    );
                                }
                                pc += 9;
                                continue;
                            }
                        }
                        Opcode::Dec => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let src = read_u32!(bytes_ptr, pc + 5) as usize;
                            let stack = &mut self.vm.stack.stack;
                            if let Some(n) = unsafe { stack.get_unchecked(rp + src).as_i32() }
                                && n > i32::MIN
                            {
                                unsafe {
                                    write_reg_cold(
                                        stack.as_mut_ptr().add(rp + dst),
                                        JsValue::new(n - 1),
                                    );
                                }
                                pc += 9;
                                continue;
                            }
                        }
                        Opcode::LessThan => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.lt_fast(rhs) {
                                unsafe { *stack.get_unchecked_mut(rp + dst) = JsValue::new(res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::LessThanOrEq => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.le_fast(rhs) {
                                unsafe { *stack.get_unchecked_mut(rp + dst) = JsValue::new(res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::GreaterThan => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.gt_fast(rhs) {
                                unsafe { *stack.get_unchecked_mut(rp + dst) = JsValue::new(res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::GreaterThanOrEq => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.ge_fast(rhs) {
                                unsafe { *stack.get_unchecked_mut(rp + dst) = JsValue::new(res) };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::Eq => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.equals_fast(rhs) {
                                unsafe { *stack.get_unchecked_mut(rp + dst) = res };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::NotEq => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &mut self.vm.stack.stack;
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let Some(res) = lhs.not_equals_fast(rhs) {
                                unsafe { *stack.get_unchecked_mut(rp + dst) = res };
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::StrictEq => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                            let eq = unsafe {
                                (*stack_ptr.add(rp + lhs_r))
                                    .strict_equals(&*stack_ptr.add(rp + rhs_r))
                            };
                            unsafe { write_reg_cold(stack_ptr.add(rp + dst), JsValue::new(eq)) };
                            let next_pc = pc + 13;
                            if next_pc + 9 <= bytes_len {
                                let next_op = unsafe { *bytes_ptr.add(next_pc) };
                                if (next_op == Opcode::JumpIfFalse as u8
                                    || next_op == Opcode::JumpIfTrue as u8)
                                    && read_u32!(bytes_ptr, next_pc + 5) as usize == dst
                                {
                                    let take = if next_op == Opcode::JumpIfFalse as u8 {
                                        !eq
                                    } else {
                                        eq
                                    };
                                    pc = if take {
                                        read_u32!(bytes_ptr, next_pc + 1) as usize
                                    } else {
                                        next_pc + 9
                                    };
                                    continue;
                                }
                            }
                            pc = next_pc;
                            continue;
                        }
                        Opcode::StrictNotEq => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                            let ne = !unsafe {
                                (*stack_ptr.add(rp + lhs_r))
                                    .strict_equals(&*stack_ptr.add(rp + rhs_r))
                            };
                            unsafe { write_reg_cold(stack_ptr.add(rp + dst), JsValue::new(ne)) };
                            let next_pc = pc + 13;
                            if next_pc + 9 <= bytes_len {
                                let next_op = unsafe { *bytes_ptr.add(next_pc) };
                                if (next_op == Opcode::JumpIfFalse as u8
                                    || next_op == Opcode::JumpIfTrue as u8)
                                    && read_u32!(bytes_ptr, next_pc + 5) as usize == dst
                                {
                                    let take = if next_op == Opcode::JumpIfFalse as u8 {
                                        !ne
                                    } else {
                                        ne
                                    };
                                    pc = if take {
                                        read_u32!(bytes_ptr, next_pc + 1) as usize
                                    } else {
                                        next_pc + 9
                                    };
                                    continue;
                                }
                            }
                            pc = next_pc;
                            continue;
                        }
                        Opcode::LogicalAnd => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe {
                                !self.vm.stack.stack.get_unchecked(rp + val_r).to_boolean()
                            } {
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::Case => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let cond_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &self.vm.stack.stack;
                            let matched = unsafe {
                                stack
                                    .get_unchecked(rp + val_r)
                                    .strict_equals(stack.get_unchecked(rp + cond_r))
                            };
                            pc = if matched { target } else { pc + 13 };
                            continue;
                        }
                        Opcode::InstanceOf => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let rhs_val = unsafe { self.vm.stack.stack.get_unchecked(rp + rhs_r) };
                            if let Some(rhs_obj) = rhs_val.as_object_borrowed() {
                                let ordinary_call: fn(
                                    &JsObject,
                                    usize,
                                    &mut crate::object::internal_methods::InternalMethodCallContext<
                                        '_,
                                    >,
                                )
                                    -> JsResult<
                                    crate::object::internal_methods::CallValue,
                                > = crate::builtins::function::function_call;
                                let native_call: fn(
                                    &JsObject,
                                    usize,
                                    &mut crate::object::internal_methods::InternalMethodCallContext<
                                        '_,
                                    >,
                                ) -> JsResult<
                                    crate::object::internal_methods::CallValue,
                                > = crate::native_function::native_function_call;
                                let proto_addr = if std::ptr::fn_addr_eq(
                                    rhs_obj.vtable().__call__,
                                    ordinary_call,
                                ) && crate::builtins::function::OrdinaryFunction::has_ordinary_ctor_get(
                                    &rhs_obj,
                                ) {
                                    unsafe {
                                        rhs_obj.with_ref_fast(|erased| {
                                            let typed: &crate::object::Object<
                                                crate::builtins::function::OrdinaryFunction,
                                            > = &*std::ptr::from_ref(erased).cast();
                                            typed
                                                .data()
                                                .cached_has_instance_proto(erased, ic_epoch)
                                        })
                                    }
                                    .or_else(|| {
                                        let ctor_addr =
                                            std::ptr::from_ref(&**rhs_obj.inner()) as usize;
                                        let slot = (ctor_addr >> 6) & 63;
                                        let cache = self.vm.native_ctor_proto_cache.get();
                                        let entry = cache[slot];
                                        if entry.0 == ic_epoch && entry.1 == ctor_addr {
                                            return Some(entry.2);
                                        }
                                        let func = rhs_obj.downcast_ref::<
                                            crate::builtins::function::OrdinaryFunction,
                                        >()?;
                                        if let Some(addr) = func.refresh_has_instance_proto(&rhs_obj) {
                                            ic_epoch = boa_gc::collection_epoch();
                                            return Some(addr);
                                        }
                                        // Fallback cache for UniqueShape ordinary constructors:
                                        // mark ctor + prototype chain as prototypes so any
                                        // mutation bumps `collection_epoch()`.
                                        let b = rhs_obj.borrow();
                                        if !b.shape().is_unique() {
                                            return None;
                                        }
                                        b.mark_as_prototype();
                                        let sh = b.shape();
                                        let fn_proto = self
                                            .vm
                                            .frame()
                                            .realm
                                            .intrinsics()
                                            .constructors()
                                            .function()
                                            .prototype_ref();
                                        let hi_key = crate::property::PropertyKey::Symbol(
                                            crate::JsSymbol::has_instance(),
                                        );
                                        let mut default_hi = false;
                                        if sh.lookup(&hi_key).is_none() {
                                            let mut cur_p = sh.prototype();
                                            let mut hops = 0u8;
                                            while let Some(p) = cur_p {
                                                if JsObject::equals(&p, fn_proto) {
                                                    default_hi = true;
                                                    break;
                                                }
                                                hops += 1;
                                                if hops > 8
                                                    || !std::ptr::fn_addr_eq(
                                                        p.vtable().__get__,
                                                        crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                                            .__get__,
                                                    )
                                                {
                                                    break;
                                                }
                                                let pb = p.borrow();
                                                pb.mark_as_prototype();
                                                if pb.shape().lookup(&hi_key).is_some() {
                                                    break;
                                                }
                                                cur_p = pb.shape().prototype();
                                            }
                                        }
                                        if !default_hi {
                                            return None;
                                        }
                                        let po_addr = sh
                                            .lookup(&crate::property::PropertyKey::from(
                                                crate::object::PROTOTYPE,
                                            ))
                                            .filter(|s| !s.attributes.is_accessor_descriptor())
                                            .and_then(|s| {
                                                b.properties()
                                                    .storage
                                                    .get(s.index as usize)
                                                    .and_then(JsValue::as_object_borrowed)
                                                    .map(|po| {
                                                        std::ptr::from_ref(&**po.inner()) as usize
                                                    })
                                            })?;
                                        drop(b);
                                        let mut cache = self.vm.native_ctor_proto_cache.get();
                                        cache[slot] = (ic_epoch, ctor_addr, po_addr);
                                        self.vm.native_ctor_proto_cache.set(cache);
                                        Some(po_addr)
                                    })
                                } else if std::ptr::fn_addr_eq(
                                    rhs_obj.vtable().__call__,
                                    native_call,
                                ) && std::ptr::fn_addr_eq(
                                    rhs_obj.vtable().__get__,
                                    crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                        .__get__,
                                ) {
                                    let ctor_addr = std::ptr::from_ref(&**rhs_obj.inner()) as usize;
                                    let slot = (ctor_addr >> 6) & 63;
                                    let mut cache = self.vm.native_ctor_proto_cache.get();
                                    let entry = cache[slot];
                                    if entry.0 == ic_epoch && entry.1 == ctor_addr {
                                        Some(entry.2)
                                    } else {
                                        let fn_proto = self
                                            .vm
                                            .frame()
                                            .realm
                                            .intrinsics()
                                            .constructors()
                                            .function()
                                            .prototype_ref();
                                        let hi_key = crate::property::PropertyKey::Symbol(
                                            crate::JsSymbol::has_instance(),
                                        );
                                        let proto_opt = {
                                            let b = rhs_obj.borrow();
                                            b.mark_as_prototype();
                                            let sh = b.shape();
                                            let mut default_hi = false;
                                            if sh.lookup(&hi_key).is_none() {
                                                let mut cur_p = sh.prototype();
                                                let mut hops = 0u8;
                                                while let Some(p) = cur_p {
                                                    if JsObject::equals(&p, fn_proto) {
                                                        default_hi = true;
                                                        break;
                                                    }
                                                    hops += 1;
                                                    if hops > 8
                                                        || !std::ptr::fn_addr_eq(
                                                            p.vtable().__get__,
                                                            crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                                                .__get__,
                                                        )
                                                    {
                                                        break;
                                                    }
                                                    let pb = p.borrow();
                                                    pb.mark_as_prototype();
                                                    if pb.shape().lookup(&hi_key).is_some() {
                                                        break;
                                                    }
                                                    cur_p = pb.shape().prototype();
                                                }
                                            }
                                            if default_hi {
                                                sh.lookup(&crate::property::PropertyKey::from(
                                                    crate::object::PROTOTYPE,
                                                ))
                                                .filter(|s| !s.attributes.is_accessor_descriptor())
                                                .and_then(|s| {
                                                    b.properties()
                                                        .storage
                                                        .get(s.index as usize)
                                                        .and_then(JsValue::as_object_borrowed)
                                                        .map(|po| {
                                                            std::ptr::from_ref(&**po.inner())
                                                                as usize
                                                        })
                                                })
                                            } else {
                                                None
                                            }
                                        };
                                        if let Some(paddr) = proto_opt {
                                            cache[slot] = (ic_epoch, ctor_addr, paddr);
                                            self.vm.native_ctor_proto_cache.set(cache);
                                        }
                                        proto_opt
                                    }
                                } else {
                                    None
                                };
                                {
                                    if let Some(proto_obj_addr) = proto_addr {
                                        let lhs_val = unsafe {
                                            self.vm.stack.stack.get_unchecked(rp + lhs_r)
                                        };
                                        let res = if let Some(lhs_obj) =
                                            lhs_val.as_object_borrowed()
                                        {
                                            let ord_get_proto = crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                                .__get_prototype_of__;
                                            if std::ptr::fn_addr_eq(
                                                lhs_obj.vtable().__get_prototype_of__,
                                                ord_get_proto,
                                            ) {
                                                let step1 = unsafe {
                                                    lhs_obj.with_ref_fast(|obj| {
                                                        obj.shape().with_prototype(|p| match p {
                                                            None => Ok(false),
                                                            Some(p)
                                                                if std::ptr::from_ref(&**p.inner())
                                                                    as usize
                                                                    == proto_obj_addr =>
                                                            {
                                                                Ok(true)
                                                            }
                                                            Some(p) => Err(p.clone()),
                                                        })
                                                    })
                                                };
                                                match step1 {
                                                    Ok(b) => Some(b),
                                                    Err(mut cur) => loop {
                                                        if !std::ptr::fn_addr_eq(
                                                            cur.vtable().__get_prototype_of__,
                                                            ord_get_proto,
                                                        ) {
                                                            break None;
                                                        }
                                                        let step = unsafe {
                                                            cur.with_ref_fast(|obj| {
                                                                obj.shape().with_prototype(|p| {
                                                                    match p {
                                                                        None => Ok(false),
                                                                        Some(p)
                                                                            if std::ptr::from_ref(
                                                                                &**p.inner(),
                                                                            ) as usize
                                                                                == proto_obj_addr =>
                                                                        {
                                                                            Ok(true)
                                                                        }
                                                                        Some(p) => Err(p.clone()),
                                                                    }
                                                                })
                                                            })
                                                        };
                                                        match step {
                                                            Ok(b) => break Some(b),
                                                            Err(next) => cur = next,
                                                        }
                                                    },
                                                }
                                            } else {
                                                None
                                            }
                                        } else {
                                            Some(false)
                                        };
                                        if let Some(is_inst) = res {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                    JsValue::new(is_inst),
                                                );
                                            }
                                            pc += 13;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        Opcode::LogicalOr => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe { self.vm.stack.stack.get_unchecked(rp + val_r).to_boolean() }
                            {
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::Coalesce => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe {
                                !self
                                    .vm
                                    .stack
                                    .stack
                                    .get_unchecked(rp + val_r)
                                    .is_null_or_undefined()
                            } {
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::Jump => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            if target <= pc {
                                safepoint!(safepoint_ticks);
                                if let Some(cloop) =
                                    unsafe { (*code_block_ptr).collection_loop.as_deref() }
                                    && cloop.backedge_pc == pc as u32
                                    && let Some((completed, new_loop_iter, new_ic_epoch)) =
                                        collection_loop::try_exec_collection_method_loop(
                                            cloop,
                                            code_block_ptr,
                                            rp,
                                            this_slot,
                                            flags,
                                            caller_realm_addr,
                                            loop_iter,
                                            ic_epoch,
                                            self.interrupt_hook.is_some(),
                                            self,
                                            |cb_ptr, elem_obj, ep, ctx| {
                                                try_exec_leaf_method_on_obj_outline(
                                                    cb_ptr,
                                                    elem_obj,
                                                    None,
                                                    None,
                                                    caller_realm_addr,
                                                    ep,
                                                    ctx,
                                                )
                                                .is_some()
                                            },
                                        )
                                {
                                    loop_iter = new_loop_iter;
                                    ic_epoch = new_ic_epoch;
                                    if completed {
                                        pc = cloop.exit_pc as usize;
                                        continue;
                                    }
                                }
                                if unsafe { (*code_block_ptr).int_loops.is_some() } && target < pc {
                                    let env_tag = if cur_is_fast {
                                        cur_env_ptr as usize
                                    } else {
                                        int_loop::ENV_TAG_SLOW_FRAME
                                    };
                                    if let Some(next_pc) = int_loop::try_exec_int_loop(
                                        self,
                                        code_block_ptr,
                                        pc as u32,
                                        rp,
                                        &mut loop_iter,
                                        env_tag,
                                    ) {
                                        pc = next_pc;
                                        continue;
                                    }
                                }
                            }
                            pc = target;
                            continue;
                        }
                        Opcode::JumpIfTrue => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe { self.vm.stack.stack.get_unchecked(rp + val_r).to_boolean() }
                            {
                                if target <= pc {
                                    safepoint!(safepoint_ticks);
                                }
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::JumpIfFalse => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe {
                                !self.vm.stack.stack.get_unchecked(rp + val_r).to_boolean()
                            } {
                                if target <= pc {
                                    safepoint!(safepoint_ticks);
                                }
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::JumpIfNotUndefined => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe {
                                !self.vm.stack.stack.get_unchecked(rp + val_r).is_undefined()
                            } {
                                if target <= pc {
                                    safepoint!(safepoint_ticks);
                                }
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::JumpIfNullOrUndefined => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe {
                                self.vm
                                    .stack
                                    .stack
                                    .get_unchecked(rp + val_r)
                                    .is_null_or_undefined()
                            } {
                                if target <= pc {
                                    safepoint!(safepoint_ticks);
                                }
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::JumpIfLooseNull => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe {
                                self.vm
                                    .stack
                                    .stack
                                    .get_unchecked(rp + val_r)
                                    .is_loose_null()
                            } {
                                if target <= pc {
                                    safepoint!(safepoint_ticks);
                                }
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::JumpIfNotLooseNull => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            if unsafe {
                                !self
                                    .vm
                                    .stack
                                    .stack
                                    .get_unchecked(rp + val_r)
                                    .is_loose_null()
                            } {
                                if target <= pc {
                                    safepoint!(safepoint_ticks);
                                }
                                pc = target;
                            } else {
                                pc += 9;
                            }
                            continue;
                        }
                        Opcode::JumpIfThisPropLooseNull | Opcode::JumpIfThisPropNotLooseNull => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                let target = read_u32!(bytes_ptr, pc + 1) as usize;
                                let ic_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                                let obj_val =
                                    unsafe { self.vm.stack.stack.get_unchecked(this_slot) };
                                if let Some(obj_ref) = obj_val.as_object_borrowed() {
                                    let ic =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                    let obj = unsafe { obj_ref.as_ref_fast() };
                                    if let Some(slot_idx) = ic
                                        .lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                                    {
                                        let is_null = unsafe {
                                            obj.properties()
                                                .storage
                                                .get_unchecked(slot_idx)
                                                .is_loose_null()
                                        };
                                        let want_null =
                                            byte == Opcode::JumpIfThisPropLooseNull as u8;
                                        if is_null == want_null {
                                            if target <= pc {
                                                safepoint!(safepoint_ticks);
                                            }
                                            pc = target;
                                        } else {
                                            pc += 9;
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                        Opcode::JumpIfThisPropNotLooseEqGlobal => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                let target = read_u32!(bytes_ptr, pc + 1) as usize;
                                let this_ic_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                                let bind_idx = read_u32!(bytes_ptr, pc + 9) as usize;
                                let global_ic_idx = read_u32!(bytes_ptr, pc + 13) as usize;
                                let locator = unsafe { &(*code_block_ptr).bindings[bind_idx] };
                                if locator.is_global()
                                    && let Some(obj_ref) = unsafe {
                                        self.vm
                                            .stack
                                            .stack
                                            .get_unchecked(this_slot)
                                            .as_object_borrowed()
                                    }
                                {
                                    let frame = self.vm.frame();
                                    let global_env = frame.realm.environment();
                                    let clean_env = fast_env_is_clean(
                                        cur_is_fast,
                                        cur_env_ptr,
                                        frame,
                                        global_env,
                                    );
                                    if clean_env {
                                        let t_ic = unsafe {
                                            (&(*code_block_ptr).ic).get_unchecked(this_ic_idx)
                                        };
                                        let g_ic = unsafe {
                                            (&(*code_block_ptr).ic).get_unchecked(global_ic_idx)
                                        };
                                        if g_ic.is_absent_from_global_lexical(&frame.realm) {
                                            let obj = unsafe { obj_ref.as_ref_fast() };
                                            let gobj = unsafe {
                                                frame.realm.global_object().as_ref_fast()
                                            };
                                            if let Some(ts) = t_ic.lookup_own_data_slot(
                                                obj.shape().to_addr_usize(),
                                                ic_epoch,
                                            ) && let Some(gs) = g_ic.lookup_own_data_slot(
                                                gobj.shape().to_addr_usize(),
                                                ic_epoch,
                                            ) && let Some(eq) = unsafe {
                                                obj.properties()
                                                    .storage
                                                    .get_unchecked(ts)
                                                    .equals_fast_bool(
                                                        gobj.properties().storage.get_unchecked(gs),
                                                    )
                                            } {
                                                if !eq {
                                                    if target <= pc {
                                                        safepoint!(safepoint_ticks);
                                                    }
                                                    pc = target;
                                                } else {
                                                    pc += 17;
                                                }
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Opcode::JumpIfNotLooseEq => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &self.vm.stack.stack;
                            if let Some(eq) = unsafe {
                                stack
                                    .get_unchecked(rp + lhs_r)
                                    .equals_fast_bool(stack.get_unchecked(rp + rhs_r))
                            } {
                                if !eq {
                                    if target <= pc {
                                        safepoint!(safepoint_ticks);
                                    }
                                    pc = target;
                                } else {
                                    pc += 13;
                                }
                                continue;
                            }
                        }
                        Opcode::JumpIfLooseEq => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &self.vm.stack.stack;
                            if let Some(eq) = unsafe {
                                stack
                                    .get_unchecked(rp + lhs_r)
                                    .equals_fast_bool(stack.get_unchecked(rp + rhs_r))
                            } {
                                if eq {
                                    if target <= pc {
                                        safepoint!(safepoint_ticks);
                                    }
                                    pc = target;
                                } else {
                                    pc += 13;
                                }
                                continue;
                            }
                        }
                        Opcode::JumpIfNotLessThan => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &self.vm.stack.stack;
                            if let Some(res) = unsafe {
                                stack
                                    .get_unchecked(rp + lhs_r)
                                    .lt_fast(stack.get_unchecked(rp + rhs_r))
                            } {
                                if !res {
                                    if target <= pc {
                                        safepoint!(safepoint_ticks);
                                    }
                                    pc = target;
                                } else {
                                    pc += 13;
                                }
                                continue;
                            }
                        }
                        Opcode::JumpIfNotLessThanOrEqual => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &self.vm.stack.stack;
                            if let Some(res) = unsafe {
                                stack
                                    .get_unchecked(rp + lhs_r)
                                    .le_fast(stack.get_unchecked(rp + rhs_r))
                            } {
                                if !res {
                                    if target <= pc {
                                        safepoint!(safepoint_ticks);
                                    }
                                    pc = target;
                                } else {
                                    pc += 13;
                                }
                                continue;
                            }
                        }
                        Opcode::JumpIfNotGreaterThan => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &self.vm.stack.stack;
                            if let Some(res) = unsafe {
                                stack
                                    .get_unchecked(rp + lhs_r)
                                    .gt_fast(stack.get_unchecked(rp + rhs_r))
                            } {
                                if !res {
                                    if target <= pc {
                                        safepoint!(safepoint_ticks);
                                    }
                                    pc = target;
                                } else {
                                    pc += 13;
                                }
                                continue;
                            }
                        }
                        Opcode::JumpIfNotGreaterThanOrEqual => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &self.vm.stack.stack;
                            if let Some(res) = unsafe {
                                stack
                                    .get_unchecked(rp + lhs_r)
                                    .ge_fast(stack.get_unchecked(rp + rhs_r))
                            } {
                                if !res {
                                    if target <= pc {
                                        safepoint!(safepoint_ticks);
                                    }
                                    pc = target;
                                } else {
                                    pc += 13;
                                }
                                continue;
                            }
                        }
                        Opcode::JumpIfNotEqual => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let lhs_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let rhs_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let stack = &self.vm.stack.stack;
                            if unsafe {
                                stack.get_unchecked(rp + lhs_r) != stack.get_unchecked(rp + rhs_r)
                            } {
                                if target <= pc {
                                    safepoint!(safepoint_ticks);
                                }
                                pc = target;
                            } else {
                                pc += 13;
                            }
                            continue;
                        }
                        Opcode::IncrementLoopIteration => {
                            let max = self.vm.runtime_limits.loop_iteration_limit();
                            if loop_iter <= max {
                                loop_iter = loop_iter.wrapping_add(1);
                                // Fused `for..in` / `for..of` loop header:
                                // `IncrementLoopIteration; IteratorNext; IteratorDone r_d; JumpIfTrue exit, r_d; IteratorValue dst`
                                if pc + 21 <= bytes_len
                                    && unsafe { *bytes_ptr.add(pc + 1) }
                                        == Opcode::IteratorNext as u8
                                    && unsafe { *bytes_ptr.add(pc + 2) }
                                        == Opcode::IteratorDone as u8
                                    && unsafe { *bytes_ptr.add(pc + 7) } == Opcode::JumpIfTrue as u8
                                    && unsafe { *bytes_ptr.add(pc + 16) }
                                        == Opcode::IteratorValue as u8
                                    && read_u32!(bytes_ptr, pc + 3) == read_u32!(bytes_ptr, pc + 12)
                                {
                                    let step_opt = if cur_is_fast {
                                        let fast_depth = (fast_frames.len() + 1) as u16;
                                        if let Some((d, it)) = fast_iterators.last_mut()
                                            && *d == fast_depth
                                        {
                                            if it.is_fast_for_in() {
                                                it.try_step_fast_for_in_inline_value(
                                                    ic_epoch,
                                                    &self.vm.prop_key_cache,
                                                )
                                            } else if it.is_fast_array() {
                                                it.try_step_fast_array_direct_value(self)
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        let mut it_opt = self
                                            .vm
                                            .frames
                                            .last_mut()
                                            .and_then(|f| f.iterators.pop());
                                        if let Some(mut it) = it_opt.take() {
                                            let res = if it.is_fast_for_in() {
                                                it.try_step_fast_for_in_inline_value(
                                                    ic_epoch,
                                                    &self.vm.prop_key_cache,
                                                )
                                            } else if it.is_fast_array() {
                                                it.try_step_fast_array_direct_value(self)
                                            } else {
                                                None
                                            };
                                            unsafe {
                                                self.vm
                                                    .frames
                                                    .last_mut()
                                                    .unwrap_unchecked()
                                                    .iterators
                                                    .push(it);
                                            }
                                            res
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(yielded) = step_opt {
                                        match yielded {
                                            Some(val) => {
                                                let dst = read_u32!(bytes_ptr, pc + 17) as usize;
                                                unsafe {
                                                    write_reg_cold(
                                                        self.vm
                                                            .stack
                                                            .stack
                                                            .as_mut_ptr()
                                                            .add(rp + dst),
                                                        val,
                                                    );
                                                }
                                                pc += 21;
                                            }
                                            None => {
                                                pc = read_u32!(bytes_ptr, pc + 8) as usize;
                                            }
                                        }
                                        continue;
                                    }
                                }
                                pc += 1;
                                continue;
                            }
                        }
                        Opcode::LoopIncJumpIfLessThan => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let c_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let l_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let max = self.vm.runtime_limits.loop_iteration_limit();
                            if loop_iter <= max {
                                let stack = &mut self.vm.stack.stack;
                                let (c_i32, l_i32) = unsafe {
                                    (
                                        stack.get_unchecked(rp + c_r).as_i32(),
                                        stack.get_unchecked(rp + l_r).as_i32(),
                                    )
                                };
                                if let (Some(c), Some(l)) = (c_i32, l_i32)
                                    && c < i32::MAX
                                {
                                    loop_iter = loop_iter.wrapping_add(1);
                                    let next = c + 1;
                                    unsafe {
                                        *stack.get_unchecked_mut(rp + c_r) = JsValue::new(next);
                                    }
                                    if next < l {
                                        safepoint!(safepoint_ticks);
                                        if unsafe { (*code_block_ptr).numeric_loops.is_some() } {
                                            let env_tag = if cur_is_fast {
                                                cur_env_ptr as usize
                                            } else {
                                                numeric_loop::ENV_TAG_SLOW_FRAME
                                            };
                                            if let Some(next_pc) =
                                                numeric_loop::try_exec_numeric_loop(
                                                    self,
                                                    code_block_ptr,
                                                    pc as u32,
                                                    rp,
                                                    &mut loop_iter,
                                                    env_tag,
                                                )
                                            {
                                                pc = next_pc;
                                                continue;
                                            }
                                        }
                                        if unsafe { (*code_block_ptr).int_loops.is_some() } {
                                            let env_tag = if cur_is_fast {
                                                cur_env_ptr as usize
                                            } else {
                                                int_loop::ENV_TAG_SLOW_FRAME
                                            };
                                            if let Some(next_pc) = int_loop::try_exec_int_loop(
                                                self,
                                                code_block_ptr,
                                                pc as u32,
                                                rp,
                                                &mut loop_iter,
                                                env_tag,
                                            ) {
                                                pc = next_pc;
                                                continue;
                                            }
                                        }
                                        pc = target;
                                    } else {
                                        pc += 13;
                                    }
                                    continue;
                                }
                            }
                        }
                        Opcode::LoopIncJumpIfLessThanOrEqual => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let c_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let l_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let max = self.vm.runtime_limits.loop_iteration_limit();
                            if loop_iter <= max {
                                let stack = &mut self.vm.stack.stack;
                                let (c_i32, l_i32) = unsafe {
                                    (
                                        stack.get_unchecked(rp + c_r).as_i32(),
                                        stack.get_unchecked(rp + l_r).as_i32(),
                                    )
                                };
                                if let (Some(c), Some(l)) = (c_i32, l_i32)
                                    && c < i32::MAX
                                {
                                    loop_iter = loop_iter.wrapping_add(1);
                                    let next = c + 1;
                                    unsafe {
                                        *stack.get_unchecked_mut(rp + c_r) = JsValue::new(next);
                                    }
                                    if next <= l {
                                        safepoint!(safepoint_ticks);
                                        if unsafe { (*code_block_ptr).numeric_loops.is_some() } {
                                            let env_tag = if cur_is_fast {
                                                cur_env_ptr as usize
                                            } else {
                                                numeric_loop::ENV_TAG_SLOW_FRAME
                                            };
                                            if let Some(next_pc) =
                                                numeric_loop::try_exec_numeric_loop(
                                                    self,
                                                    code_block_ptr,
                                                    pc as u32,
                                                    rp,
                                                    &mut loop_iter,
                                                    env_tag,
                                                )
                                            {
                                                pc = next_pc;
                                                continue;
                                            }
                                        }
                                        if unsafe { (*code_block_ptr).int_loops.is_some() } {
                                            let env_tag = if cur_is_fast {
                                                cur_env_ptr as usize
                                            } else {
                                                int_loop::ENV_TAG_SLOW_FRAME
                                            };
                                            if let Some(next_pc) = int_loop::try_exec_int_loop(
                                                self,
                                                code_block_ptr,
                                                pc as u32,
                                                rp,
                                                &mut loop_iter,
                                                env_tag,
                                            ) {
                                                pc = next_pc;
                                                continue;
                                            }
                                        }
                                        pc = target;
                                    } else {
                                        pc += 13;
                                    }
                                    continue;
                                }
                            }
                        }
                        Opcode::LoopDecJumpIfGreaterThan => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let c_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let l_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let max = self.vm.runtime_limits.loop_iteration_limit();
                            if loop_iter <= max {
                                let stack = &mut self.vm.stack.stack;
                                let (c_i32, l_i32) = unsafe {
                                    (
                                        stack.get_unchecked(rp + c_r).as_i32(),
                                        stack.get_unchecked(rp + l_r).as_i32(),
                                    )
                                };
                                if let (Some(c), Some(l)) = (c_i32, l_i32)
                                    && c > i32::MIN
                                {
                                    loop_iter = loop_iter.wrapping_add(1);
                                    let next = c - 1;
                                    unsafe {
                                        *stack.get_unchecked_mut(rp + c_r) = JsValue::new(next);
                                    }
                                    if next > l {
                                        safepoint!(safepoint_ticks);
                                        if unsafe { (*code_block_ptr).numeric_loops.is_some() } {
                                            let env_tag = if cur_is_fast {
                                                cur_env_ptr as usize
                                            } else {
                                                numeric_loop::ENV_TAG_SLOW_FRAME
                                            };
                                            if let Some(next_pc) =
                                                numeric_loop::try_exec_numeric_loop(
                                                    self,
                                                    code_block_ptr,
                                                    pc as u32,
                                                    rp,
                                                    &mut loop_iter,
                                                    env_tag,
                                                )
                                            {
                                                pc = next_pc;
                                                continue;
                                            }
                                        }
                                        pc = target;
                                    } else {
                                        pc += 13;
                                    }
                                    continue;
                                }
                            }
                        }
                        Opcode::LoopDecJumpIfGreaterThanOrEqual => {
                            let target = read_u32!(bytes_ptr, pc + 1) as usize;
                            let c_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let l_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let max = self.vm.runtime_limits.loop_iteration_limit();
                            if loop_iter <= max {
                                let stack = &mut self.vm.stack.stack;
                                let (c_i32, l_i32) = unsafe {
                                    (
                                        stack.get_unchecked(rp + c_r).as_i32(),
                                        stack.get_unchecked(rp + l_r).as_i32(),
                                    )
                                };
                                if let (Some(c), Some(l)) = (c_i32, l_i32)
                                    && c > i32::MIN
                                {
                                    loop_iter = loop_iter.wrapping_add(1);
                                    let next = c - 1;
                                    unsafe {
                                        *stack.get_unchecked_mut(rp + c_r) = JsValue::new(next);
                                    }
                                    if next >= l {
                                        safepoint!(safepoint_ticks);
                                        if unsafe { (*code_block_ptr).numeric_loops.is_some() } {
                                            let env_tag = if cur_is_fast {
                                                cur_env_ptr as usize
                                            } else {
                                                numeric_loop::ENV_TAG_SLOW_FRAME
                                            };
                                            if let Some(next_pc) =
                                                numeric_loop::try_exec_numeric_loop(
                                                    self,
                                                    code_block_ptr,
                                                    pc as u32,
                                                    rp,
                                                    &mut loop_iter,
                                                    env_tag,
                                                )
                                            {
                                                pc = next_pc;
                                                continue;
                                            }
                                        }
                                        pc = target;
                                    } else {
                                        pc += 13;
                                    }
                                    continue;
                                }
                            }
                        }
                        Opcode::LoopIncJumpIfLtBinding | Opcode::LoopIncJumpIfLeBinding => {
                            let env_tag = if cur_is_fast {
                                cur_env_ptr as usize
                            } else {
                                numeric_loop::ENV_TAG_SLOW_FRAME
                            };
                            if let Some(next_pc) = numeric_loop::exec_loop_inc_jump_binding(
                                self,
                                code_block_ptr,
                                pc as u32,
                                rp,
                                &mut loop_iter,
                                env_tag,
                            ) {
                                safepoint!(safepoint_ticks);
                                pc = next_pc;
                                continue;
                            }
                        }
                        Opcode::GetPropertyByName => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let obj_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let ic_idx = read_u32!(bytes_ptr, pc + 9) as usize;
                            let obj_val = unsafe { self.vm.stack.stack.get_unchecked(rp + obj_r) };
                            if let Some(obj_ref) = obj_val.as_object_borrowed() {
                                let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                let obj = unsafe { obj_ref.as_ref_fast() };
                                if let Some(slot_idx) =
                                    ic.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                                {
                                    // Chain consecutive `GetPropertyByName(dst, dst, ic2)` (e.g.
                                    // `x.cdr.car`, `x.cdr.cdr.car`, `al.car.car`) without cloning
                                    // or dropping intermediate objects, and fuse trailing
                                    // `StrictEq/StrictNotEq (+ Jump)` or `PushFromRegisterTake`.
                                    let mut cur_ptr: *const JsValue =
                                        unsafe { obj.properties().storage.get_unchecked(slot_idx) };
                                    let mut next_pc = pc + 13;
                                    while next_pc + 13 <= bytes_len
                                        && unsafe { *bytes_ptr.add(next_pc) }
                                            == Opcode::GetPropertyByName as u8
                                        && read_u32!(bytes_ptr, next_pc + 1) as usize == dst
                                        && read_u32!(bytes_ptr, next_pc + 5) as usize == dst
                                    {
                                        let Some(next_obj_ref) =
                                            (unsafe { (&*cur_ptr).as_object_borrowed() })
                                        else {
                                            break;
                                        };
                                        let next_ic_idx =
                                            read_u32!(bytes_ptr, next_pc + 9) as usize;
                                        let next_ic = unsafe {
                                            (&(*code_block_ptr).ic).get_unchecked(next_ic_idx)
                                        };
                                        let next_obj = unsafe { next_obj_ref.as_ref_fast() };
                                        let Some(next_slot) = next_ic.lookup_own_data_slot(
                                            next_obj.shape().to_addr_usize(),
                                            ic_epoch,
                                        ) else {
                                            break;
                                        };
                                        cur_ptr = unsafe {
                                            next_obj.properties().storage.get_unchecked(next_slot)
                                        };
                                        next_pc += 13;
                                    }
                                    if next_pc + 13 <= bytes_len {
                                        let eq_op = unsafe { *bytes_ptr.add(next_pc) };
                                        if (eq_op == Opcode::StrictEq as u8
                                            || eq_op == Opcode::StrictNotEq as u8)
                                            && read_u32!(bytes_ptr, next_pc + 1) as usize == dst
                                        {
                                            let eq_l = read_u32!(bytes_ptr, next_pc + 5) as usize;
                                            let eq_r = read_u32!(bytes_ptr, next_pc + 9) as usize;
                                            let other_opt = if eq_l == dst && eq_r != dst {
                                                Some(eq_r)
                                            } else if eq_r == dst && eq_l != dst {
                                                Some(eq_l)
                                            } else {
                                                None
                                            };
                                            if let Some(other_r) = other_opt {
                                                let eq = unsafe {
                                                    (&*cur_ptr).strict_equals(
                                                        self.vm
                                                            .stack
                                                            .stack
                                                            .get_unchecked(rp + other_r),
                                                    )
                                                };
                                                let res = if eq_op == Opcode::StrictEq as u8 {
                                                    eq
                                                } else {
                                                    !eq
                                                };
                                                drop(obj_ref);
                                                unsafe {
                                                    write_reg_cold(
                                                        self.vm
                                                            .stack
                                                            .stack
                                                            .as_mut_ptr()
                                                            .add(rp + dst),
                                                        JsValue::new(res),
                                                    );
                                                }
                                                let j_pc = next_pc + 13;
                                                if j_pc + 9 <= bytes_len {
                                                    let j_op = unsafe { *bytes_ptr.add(j_pc) };
                                                    if (j_op == Opcode::JumpIfFalse as u8
                                                        || j_op == Opcode::JumpIfTrue as u8)
                                                        && read_u32!(bytes_ptr, j_pc + 5) as usize
                                                            == dst
                                                    {
                                                        let take =
                                                            if j_op == Opcode::JumpIfFalse as u8 {
                                                                !res
                                                            } else {
                                                                res
                                                            };
                                                        pc = if take {
                                                            read_u32!(bytes_ptr, j_pc + 1) as usize
                                                        } else {
                                                            j_pc + 9
                                                        };
                                                        continue;
                                                    }
                                                }
                                                pc = j_pc;
                                                continue;
                                            }
                                        }
                                    }
                                    let result = unsafe { (&*cur_ptr).clone() };
                                    drop(obj_ref);
                                    if next_pc + 5 <= bytes_len
                                        && unsafe { *bytes_ptr.add(next_pc) }
                                            == Opcode::PushFromRegisterTake as u8
                                        && read_u32!(bytes_ptr, next_pc + 1) as usize == dst
                                    {
                                        let dst_ptr = unsafe {
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst)
                                        };
                                        if unsafe { !(*dst_ptr).is_undefined() } {
                                            unsafe {
                                                write_reg_cold(dst_ptr, JsValue::undefined());
                                            }
                                        }
                                        self.vm.stack.stack.push(result);
                                        pc = next_pc + 5;
                                        continue;
                                    }
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                            result,
                                        );
                                    }
                                    pc = next_pc;
                                    continue;
                                }
                                if let Some((slot, result)) =
                                    ic.get_value_fast(obj, ic_epoch, &self.vm.megamorphic_cache)
                                {
                                    drop(obj_ref);
                                    if !slot.attributes.has_get() || !result.is_object() {
                                        unsafe {
                                            write_reg_cold(
                                                self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                result,
                                            );
                                        }
                                        pc += 13;
                                        continue;
                                    }
                                    dispatch_cached_getter!(rp + obj_r, dst, result, pc + 13);
                                }
                            }
                        }
                        Opcode::GetThisPropertyByName => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                                let ic_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                                let obj_val =
                                    unsafe { self.vm.stack.stack.get_unchecked(this_slot) };
                                if let Some(obj_ref) = obj_val.as_object_borrowed() {
                                    let ic =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                    let obj = unsafe { obj_ref.as_ref_fast() };
                                    if let Some(slot_idx) = ic
                                        .lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                                    {
                                        let result = unsafe {
                                            obj.properties().storage.get_unchecked(slot_idx).clone()
                                        };
                                        drop(obj_ref);
                                        unsafe {
                                            write_reg_cold(
                                                self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                result,
                                            );
                                        }
                                        pc += 9;
                                        continue;
                                    }
                                    if let Some((slot, result)) =
                                        ic.get_value_fast(obj, ic_epoch, &self.vm.megamorphic_cache)
                                    {
                                        drop(obj_ref);
                                        if !slot.attributes.has_get() || !result.is_object() {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                    result,
                                                );
                                            }
                                            pc += 9;
                                            continue;
                                        }
                                        dispatch_cached_getter!(this_slot, dst, result, pc + 9);
                                    }
                                }
                            }
                        }
                        Opcode::SetThisPropertyByName => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                                let ic_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                                let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                let is_strict = unsafe { (*code_block_ptr).strict() };
                                let (set_res, new_epoch) = fast_set_prop_by_name::<false>(
                                    &mut self.vm.stack.stack,
                                    this_slot,
                                    rp + val_r,
                                    ic,
                                    ic_epoch,
                                    &self.vm.megamorphic_cache,
                                    is_strict,
                                );
                                ic_epoch = new_epoch;
                                match set_res {
                                    FastSetOutcome::Done => {
                                        pc += 9;
                                        continue;
                                    }
                                    FastSetOutcome::CallSetter(setter) => {
                                        dispatch_cached_setter!(
                                            this_slot,
                                            rp + val_r,
                                            false,
                                            setter,
                                            pc + 9
                                        );
                                    }
                                    FastSetOutcome::Miss => {}
                                }
                            }
                        }
                        Opcode::SetThisPropertyByNameTake => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                                let ic_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                                let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                let is_strict = unsafe { (*code_block_ptr).strict() };
                                let (set_res, new_epoch) = fast_set_prop_by_name::<true>(
                                    &mut self.vm.stack.stack,
                                    this_slot,
                                    rp + val_r,
                                    ic,
                                    ic_epoch,
                                    &self.vm.megamorphic_cache,
                                    is_strict,
                                );
                                ic_epoch = new_epoch;
                                match set_res {
                                    FastSetOutcome::Done => {
                                        pc += 9;
                                        continue;
                                    }
                                    FastSetOutcome::CallSetter(setter) => {
                                        dispatch_cached_setter!(
                                            this_slot,
                                            rp + val_r,
                                            true,
                                            setter,
                                            pc + 9
                                        );
                                    }
                                    FastSetOutcome::Miss => {}
                                }
                            }
                        }
                        Opcode::UpdateThisPropI8 => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED)
                                && let Some(obj_ref) = unsafe {
                                    self.vm
                                        .stack
                                        .stack
                                        .get_unchecked(this_slot)
                                        .as_object_borrowed()
                                }
                            {
                                let ic_idx = read_u32!(bytes_ptr, pc + 1) as usize;
                                let delta = unsafe { *bytes_ptr.add(pc + 5) as i8 };
                                let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                let obj = unsafe { obj_ref.as_mut_fast() };
                                if !obj.is_prototype.get()
                                    && let Some(s) = ic.lookup_own_writable_slot(
                                        obj.shape().to_addr_usize(),
                                        ic_epoch,
                                    )
                                    && let Some(cur) =
                                        unsafe { obj.properties.storage.get_unchecked(s).as_i32() }
                                    && let Some(next) = cur.checked_add(i32::from(delta))
                                {
                                    unsafe {
                                        std::ptr::write(
                                            obj.properties.storage.as_mut_ptr().add(s),
                                            JsValue::new(next),
                                        );
                                    }
                                    pc += 6;
                                    continue;
                                }
                            }
                        }
                        Opcode::PushThisMethodByName | Opcode::PushMethodByName => {
                            let is_this = byte == Opcode::PushThisMethodByName as u8;
                            if !is_this || flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                let (obj_slot, ic_idx, op_end_pc) = if is_this {
                                    (this_slot, read_u32!(bytes_ptr, pc + 1) as usize, pc + 5)
                                } else {
                                    (
                                        rp + read_u32!(bytes_ptr, pc + 1) as usize,
                                        read_u32!(bytes_ptr, pc + 5) as usize,
                                        pc + 9,
                                    )
                                };
                                // Ultra-fast shortcut for `fn.call(...)`: skips `exec_push_method_fast`
                                // and `%Function.prototype%` `UniqueShape::lookup` when `fn` is an
                                // `OrdinaryFunction` inheriting directly from `%Function.prototype%`.
                                if !is_this
                                    && unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) }.name
                                        == crate::js_str!("call")
                                {
                                    let fast_call_opt = {
                                        let obj_val =
                                            unsafe { self.vm.stack.stack.get_unchecked(obj_slot) };
                                        obj_val.as_object_borrowed().and_then(|obj_ref| {
                                            let ordinary_call: fn(
                                                &JsObject,
                                                usize,
                                                &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                            ) -> JsResult<crate::object::internal_methods::CallValue> =
                                                crate::builtins::function::function_call;
                                            if !std::ptr::fn_addr_eq(
                                                obj_ref.vtable().__call__,
                                                ordinary_call,
                                            ) {
                                                return None;
                                            }
                                            let templates =
                                                self.vm.frame().realm.intrinsics().templates();
                                            let sh = unsafe { obj_ref.as_ref_fast().shape() };
                                            let sh_addr = sh.to_addr_usize();
                                            let default_fn = sh_addr
                                                == templates.function().shape().to_addr_usize()
                                                || sh_addr
                                                    == templates
                                                        .function_with_prototype()
                                                        .shape()
                                                        .to_addr_usize()
                                                || {
                                                    let fn_proto = self
                                                        .vm
                                                        .frame()
                                                        .realm
                                                        .intrinsics()
                                                        .constructors()
                                                        .function()
                                                        .prototype_ref();
                                                    sh.with_prototype(|p| {
                                                        p.is_some_and(|p| {
                                                            JsObject::equals(p, fn_proto)
                                                        })
                                                    }) && sh
                                                        .lookup(
                                                            &crate::property::PropertyKey::String(
                                                                crate::js_string!("call"),
                                                            ),
                                                        )
                                                        .is_none()
                                                };
                                            default_fn.then(|| obj_val.clone())
                                        })
                                    };
                                    if let Some(this_fn) = fast_call_opt
                                        && let Some(call_fn) = crate::builtins::OrdinaryObject::fn_proto_call_if_intrinsic(self)
                                    {
                                        self.vm.stack.stack.push(this_fn);
                                        self.vm.stack.stack.push(call_fn);
                                        pc = op_end_pc;
                                        continue;
                                    }
                                }
                                let depth =
                                    base_frame_depth + fast_frames.len() + usize::from(cur_is_fast);
                                let can_push = depth < recursion_limit
                                    && (!cur_is_fast || !fast_frames.is_full());
                                let mut ep = ic_epoch;
                                let pm_res = exec_push_method_fast(
                                    self,
                                    code_block_ptr,
                                    bytes_ptr,
                                    bytes_len,
                                    op_end_pc,
                                    obj_slot,
                                    this_slot,
                                    rp,
                                    ic_idx,
                                    caller_realm_addr,
                                    flags,
                                    cur_is_fast,
                                    cur_env_ptr,
                                    can_push,
                                    stack_size_limit,
                                    &mut ep,
                                );
                                ic_epoch = ep;
                                match pm_res {
                                    PushMethodResult::Done(new_pc) => {
                                        pc = new_pc;
                                        continue;
                                    }
                                    PushMethodResult::EnterFrame {
                                        new_fp,
                                        new_this_slot,
                                        new_rp,
                                        new_argc,
                                        entry_pc,
                                        next_pc,
                                        callee_ret_dst,
                                        new_flags,
                                        cb_ptr,
                                        func_bits,
                                    } => {
                                        safepoint!(safepoint_ticks);
                                        if cur_is_fast {
                                            unsafe {
                                                fast_frames.push_unchecked(FastFrame {
                                                    fp: fp as u32,
                                                    this_slot: this_slot as u32,
                                                    rp: rp as u32,
                                                    arg_count: arg_count as u32,
                                                    pc: next_pc as u32,
                                                    ret_dst,
                                                    loop_iteration_count: loop_iter,
                                                    code_block: code_block_ptr,
                                                    func_bits: cur_func_bits,
                                                    env_ptr: cur_env_ptr,
                                                    flags,
                                                });
                                            }
                                        } else {
                                            let caller = unsafe {
                                                self.vm.frames.last_mut().unwrap_unchecked()
                                            };
                                            caller.pc = next_pc as u32;
                                            caller.loop_iteration_count = loop_iter;
                                            cur_is_fast = true;
                                        }
                                        if !self.vm.return_value.is_undefined() {
                                            unsafe {
                                                write_reg_cold(
                                                    &raw mut self.vm.return_value,
                                                    JsValue::undefined(),
                                                );
                                            }
                                        }
                                        fp = new_fp;
                                        this_slot = new_this_slot;
                                        rp = new_rp;
                                        arg_count = new_argc;
                                        pc = entry_pc;
                                        ret_dst = callee_ret_dst;
                                        loop_iter = 0;
                                        flags = new_flags;
                                        code_block_ptr = cb_ptr;
                                        cur_func_bits = func_bits;
                                        cur_env_ptr = std::ptr::null();
                                        let bytes = unsafe { &(*cb_ptr).bytecode.bytes };
                                        bytes_ptr = bytes.as_ptr();
                                        bytes_len = bytes.len();
                                        continue;
                                    }
                                    PushMethodResult::Throw(next_pc, err) => {
                                        if cur_is_fast {
                                            materialize_fast_frames(
                                                &mut self.vm,
                                                &mut fast_frames,
                                                FastFrame {
                                                    fp: fp as u32,
                                                    this_slot: this_slot as u32,
                                                    rp: rp as u32,
                                                    arg_count: arg_count as u32,
                                                    pc: next_pc as u32,
                                                    ret_dst,
                                                    loop_iteration_count: loop_iter,
                                                    code_block: code_block_ptr,
                                                    func_bits: cur_func_bits,
                                                    env_ptr: cur_env_ptr,
                                                    flags,
                                                },
                                                &mut fast_locators,
                                                &mut fast_iterators,
                                            );
                                        } else {
                                            if !fast_locators.is_empty() {
                                                flush_fast_locators(
                                                    &mut self.vm,
                                                    &mut fast_locators,
                                                );
                                            }
                                            let caller = unsafe {
                                                self.vm.frames.last_mut().unwrap_unchecked()
                                            };
                                            caller.pc = next_pc as u32;
                                            caller.loop_iteration_count = loop_iter;
                                        }
                                        let err = err.inject_realm(self.realm().clone());
                                        if let ControlFlow::Break(val) = self.handle_error(err) {
                                            return val;
                                        }
                                        continue 'reload_frame;
                                    }
                                    PushMethodResult::Miss => {}
                                }
                            }
                        }
                        Opcode::GetLengthProperty => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let obj_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let ic_idx = read_u32!(bytes_ptr, pc + 9) as usize;
                            let obj_val = unsafe { self.vm.stack.stack.get_unchecked(rp + obj_r) };
                            if let Some(obj_ref) = obj_val.as_object_borrowed() {
                                if obj_ref.is_array() {
                                    let val = unsafe {
                                        obj_ref.with_ref_fast(|a| {
                                            a.properties().storage.get_unchecked(0).clone()
                                        })
                                    };
                                    drop(obj_ref);
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                            val,
                                        );
                                    }
                                    pc += 13;
                                    continue;
                                }
                                let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                if let Some((slot, result)) = unsafe {
                                    obj_ref.with_ref_fast(|obj| {
                                        ic.get_value_fast(obj, ic_epoch, &self.vm.megamorphic_cache)
                                    })
                                } {
                                    drop(obj_ref);
                                    if !slot.attributes.has_get() || !result.is_object() {
                                        unsafe {
                                            write_reg_cold(
                                                self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                result,
                                            );
                                        }
                                        pc += 13;
                                        continue;
                                    }
                                    dispatch_cached_getter!(rp + obj_r, dst, result, pc + 13);
                                }
                            } else if let Some(s) = obj_val.as_string() {
                                let len = JsValue::new(s.len() as u32);
                                unsafe {
                                    write_reg_cold(
                                        self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                        len,
                                    );
                                }
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::SetPropertyByName => {
                            let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let obj_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let ic_idx = read_u32!(bytes_ptr, pc + 9) as usize;
                            let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                            let is_strict = unsafe { (*code_block_ptr).strict() };
                            let (set_res, new_epoch) = fast_set_prop_by_name::<false>(
                                &mut self.vm.stack.stack,
                                rp + obj_r,
                                rp + val_r,
                                ic,
                                ic_epoch,
                                &self.vm.megamorphic_cache,
                                is_strict,
                            );
                            ic_epoch = new_epoch;
                            match set_res {
                                FastSetOutcome::Done => {
                                    pc += 13;
                                    continue;
                                }
                                FastSetOutcome::CallSetter(setter) => {
                                    dispatch_cached_setter!(
                                        rp + obj_r,
                                        rp + val_r,
                                        false,
                                        setter,
                                        pc + 13
                                    );
                                }
                                FastSetOutcome::Miss => {}
                            }
                        }
                        Opcode::SetPropertyByNameTake => {
                            let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let obj_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let ic_idx = read_u32!(bytes_ptr, pc + 9) as usize;
                            let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                            let is_strict = unsafe { (*code_block_ptr).strict() };
                            let (set_res, new_epoch) = fast_set_prop_by_name::<true>(
                                &mut self.vm.stack.stack,
                                rp + obj_r,
                                rp + val_r,
                                ic,
                                ic_epoch,
                                &self.vm.megamorphic_cache,
                                is_strict,
                            );
                            ic_epoch = new_epoch;
                            match set_res {
                                FastSetOutcome::Done => {
                                    pc += 13;
                                    continue;
                                }
                                FastSetOutcome::CallSetter(setter) => {
                                    dispatch_cached_setter!(
                                        rp + obj_r,
                                        rp + val_r,
                                        true,
                                        setter,
                                        pc + 13
                                    );
                                }
                                FastSetOutcome::Miss => {}
                            }
                        }
                        Opcode::PushGlobalFunc => {
                            let bind_idx = read_u32!(bytes_ptr, pc + 1) as usize;
                            let ic_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                            // Fast inline zero-clone path for global `IntExpr` fused calls;
                            // all other global calls/constructors dispatch through the
                            // out-of-line `exec_push_global_func_fast` to keep `Context::run`
                            // compact for tight integer/method-dispatch workloads.
                            let mut resolved_global_slot: Option<usize> = None;
                            let mut resolved_global_cb: Option<*const CodeBlock> = None;
                            if unsafe { (&(*code_block_ptr).bindings).get_unchecked(bind_idx) }
                                .is_global()
                            {
                                let frame = self.vm.frame();
                                let global_env = frame.realm.environment();
                                let clean_env = if cur_is_fast {
                                    !global_env.with() && !global_env.poisoned()
                                } else {
                                    frame
                                        .environments
                                        .current_declarative_ref(global_env)
                                        .is_some_and(|env| !env.with() && !env.poisoned())
                                };
                                if clean_env {
                                    let ic =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                    if ic.is_absent_from_global_lexical(&frame.realm) {
                                        let caller_realm_addr = frame.realm.addr() as usize;
                                        let global_obj = frame.realm.global_object();
                                        let g_obj_ref = unsafe { global_obj.as_ref_fast() };
                                        let global_shape_addr = g_obj_ref.shape().to_addr_usize();
                                        let slot_idx_opt: Option<usize> = ic
                                            .lookup_fast_slot(global_shape_addr, ic_epoch)
                                            .and_then(|entry| {
                                                if entry.proto_depth == 0
                                                    && !entry.slot_attrs.is_accessor_descriptor()
                                                {
                                                    Some(entry.slot_index as usize)
                                                } else {
                                                    None
                                                }
                                            });
                                        if let Some(slot_idx) = slot_idx_opt {
                                            resolved_global_slot = Some(slot_idx);
                                            let sv = unsafe {
                                                g_obj_ref
                                                    .properties()
                                                    .storage
                                                    .get_unchecked(slot_idx)
                                            };
                                            let cb_opt = ic
                                                .lookup_global_fast_cb(
                                                    global_shape_addr,
                                                    ic_epoch,
                                                    sv,
                                                )
                                                .or_else(|| {
                                                    let cb = extract_fast_ordinary(
                                                        sv,
                                                        caller_realm_addr,
                                                    )?;
                                                    ic.record_global_fast_cb(
                                                        global_shape_addr,
                                                        ic_epoch,
                                                        sv,
                                                        cb,
                                                    );
                                                    Some(cb)
                                                });
                                            resolved_global_cb = cb_opt;
                                            if let Some(cb_ptr) = cb_opt
                                                && unsafe { (*cb_ptr).int_expr.is_some() }
                                            {
                                                let next_b = if pc + 9 < bytes_len {
                                                    unsafe { *bytes_ptr.add(pc + 9) }
                                                } else {
                                                    0
                                                };
                                                enum FusedIntShape {
                                                    Zero(usize),
                                                    One(usize, usize),
                                                    Two(usize, usize, usize),
                                                    RegAndInt8(usize, usize, i8, usize),
                                                    Three(usize, usize, usize, usize),
                                                    Four(usize, usize, usize, usize, usize),
                                                }
                                                let fused_shape = if next_b == Opcode::Call as u8
                                                    && pc + 14 <= bytes_len
                                                    && read_u32!(bytes_ptr, pc + 10) == 0
                                                {
                                                    Some(FusedIntShape::Zero(pc + 14))
                                                } else if is_push_reg_opcode(next_b) {
                                                    if pc + 19 <= bytes_len
                                                        && unsafe { *bytes_ptr.add(pc + 14) }
                                                            == Opcode::Call as u8
                                                        && read_u32!(bytes_ptr, pc + 15) == 1
                                                    {
                                                        Some(FusedIntShape::One(
                                                            read_u32!(bytes_ptr, pc + 10) as usize,
                                                            pc + 19,
                                                        ))
                                                    } else if pc + 24 <= bytes_len
                                                        && is_push_reg_opcode(unsafe {
                                                            *bytes_ptr.add(pc + 14)
                                                        })
                                                        && unsafe { *bytes_ptr.add(pc + 19) }
                                                            == Opcode::Call as u8
                                                        && read_u32!(bytes_ptr, pc + 20) == 2
                                                    {
                                                        Some(FusedIntShape::Two(
                                                            read_u32!(bytes_ptr, pc + 10) as usize,
                                                            read_u32!(bytes_ptr, pc + 15) as usize,
                                                            pc + 24,
                                                        ))
                                                    } else if pc + 30 <= bytes_len
                                                        && unsafe { *bytes_ptr.add(pc + 14) }
                                                            == Opcode::StoreInt8 as u8
                                                        && is_push_reg_opcode(unsafe {
                                                            *bytes_ptr.add(pc + 20)
                                                        })
                                                        && read_u32!(bytes_ptr, pc + 15)
                                                            == read_u32!(bytes_ptr, pc + 21)
                                                        && unsafe { *bytes_ptr.add(pc + 25) }
                                                            == Opcode::Call as u8
                                                        && read_u32!(bytes_ptr, pc + 26) == 2
                                                    {
                                                        let imm = unsafe {
                                                            bytes_ptr
                                                                .add(pc + 19)
                                                                .cast::<i8>()
                                                                .read_unaligned()
                                                        };
                                                        Some(FusedIntShape::RegAndInt8(
                                                            read_u32!(bytes_ptr, pc + 10) as usize,
                                                            read_u32!(bytes_ptr, pc + 15) as usize,
                                                            imm,
                                                            pc + 30,
                                                        ))
                                                    } else if pc + 29 <= bytes_len
                                                        && is_push_reg_opcode(unsafe {
                                                            *bytes_ptr.add(pc + 14)
                                                        })
                                                        && is_push_reg_opcode(unsafe {
                                                            *bytes_ptr.add(pc + 19)
                                                        })
                                                        && unsafe { *bytes_ptr.add(pc + 24) }
                                                            == Opcode::Call as u8
                                                        && read_u32!(bytes_ptr, pc + 25) == 3
                                                    {
                                                        Some(FusedIntShape::Three(
                                                            read_u32!(bytes_ptr, pc + 10) as usize,
                                                            read_u32!(bytes_ptr, pc + 15) as usize,
                                                            read_u32!(bytes_ptr, pc + 20) as usize,
                                                            pc + 29,
                                                        ))
                                                    } else if pc + 34 <= bytes_len
                                                        && is_push_reg_opcode(unsafe {
                                                            *bytes_ptr.add(pc + 14)
                                                        })
                                                        && is_push_reg_opcode(unsafe {
                                                            *bytes_ptr.add(pc + 19)
                                                        })
                                                        && is_push_reg_opcode(unsafe {
                                                            *bytes_ptr.add(pc + 24)
                                                        })
                                                        && unsafe { *bytes_ptr.add(pc + 29) }
                                                            == Opcode::Call as u8
                                                        && read_u32!(bytes_ptr, pc + 30) == 4
                                                    {
                                                        Some(FusedIntShape::Four(
                                                            read_u32!(bytes_ptr, pc + 10) as usize,
                                                            read_u32!(bytes_ptr, pc + 15) as usize,
                                                            read_u32!(bytes_ptr, pc + 20) as usize,
                                                            read_u32!(bytes_ptr, pc + 25) as usize,
                                                            pc + 34,
                                                        ))
                                                    } else {
                                                        None
                                                    }
                                                } else {
                                                    None
                                                };
                                                if let Some(shape) = fused_shape {
                                                    let mut raw_args = [0i64; 4];
                                                    let mut reg_imm_tmp: Option<(usize, i8)> = None;
                                                    let stack = &self.vm.stack.stack;
                                                    let prepared: Option<(usize, usize)> =
                                                        match shape {
                                                            FusedIntShape::Zero(np) => {
                                                                Some((0, np))
                                                            }
                                                            FusedIntShape::One(a0, np) => unsafe {
                                                                stack
                                                                    .get_unchecked(rp + a0)
                                                                    .as_i32()
                                                            }
                                                            .map(|v0| {
                                                                raw_args[0] = i64::from(v0);
                                                                (1, np)
                                                            }),
                                                            FusedIntShape::Two(a0, a1, np) => {
                                                                if let (Some(v0), Some(v1)) = unsafe {
                                                                    (
                                                                        stack
                                                                            .get_unchecked(rp + a0)
                                                                            .as_i32(),
                                                                        stack
                                                                            .get_unchecked(rp + a1)
                                                                            .as_i32(),
                                                                    )
                                                                } {
                                                                    raw_args[0] = i64::from(v0);
                                                                    raw_args[1] = i64::from(v1);
                                                                    Some((2, np))
                                                                } else {
                                                                    None
                                                                }
                                                            }
                                                            FusedIntShape::RegAndInt8(
                                                                a0,
                                                                tmp_r,
                                                                imm,
                                                                np,
                                                            ) => unsafe {
                                                                stack
                                                                    .get_unchecked(rp + a0)
                                                                    .as_i32()
                                                            }
                                                            .map(|v0| {
                                                                raw_args[0] = i64::from(v0);
                                                                raw_args[1] = i64::from(imm);
                                                                reg_imm_tmp = Some((tmp_r, imm));
                                                                (2, np)
                                                            }),
                                                            FusedIntShape::Three(
                                                                a0,
                                                                a1,
                                                                a2,
                                                                np,
                                                            ) => {
                                                                if let (
                                                                    Some(v0),
                                                                    Some(v1),
                                                                    Some(v2),
                                                                ) = unsafe {
                                                                    (
                                                                        stack
                                                                            .get_unchecked(rp + a0)
                                                                            .as_i32(),
                                                                        stack
                                                                            .get_unchecked(rp + a1)
                                                                            .as_i32(),
                                                                        stack
                                                                            .get_unchecked(rp + a2)
                                                                            .as_i32(),
                                                                    )
                                                                } {
                                                                    raw_args[0] = i64::from(v0);
                                                                    raw_args[1] = i64::from(v1);
                                                                    raw_args[2] = i64::from(v2);
                                                                    Some((3, np))
                                                                } else {
                                                                    None
                                                                }
                                                            }
                                                            FusedIntShape::Four(
                                                                a0,
                                                                a1,
                                                                a2,
                                                                a3,
                                                                np,
                                                            ) => {
                                                                if let (
                                                                    Some(v0),
                                                                    Some(v1),
                                                                    Some(v2),
                                                                    Some(v3),
                                                                ) = unsafe {
                                                                    (
                                                                        stack
                                                                            .get_unchecked(rp + a0)
                                                                            .as_i32(),
                                                                        stack
                                                                            .get_unchecked(rp + a1)
                                                                            .as_i32(),
                                                                        stack
                                                                            .get_unchecked(rp + a2)
                                                                            .as_i32(),
                                                                        stack
                                                                            .get_unchecked(rp + a3)
                                                                            .as_i32(),
                                                                    )
                                                                } {
                                                                    raw_args[0] = i64::from(v0);
                                                                    raw_args[1] = i64::from(v1);
                                                                    raw_args[2] = i64::from(v2);
                                                                    raw_args[3] = i64::from(v3);
                                                                    Some((4, np))
                                                                } else {
                                                                    None
                                                                }
                                                            }
                                                        };
                                                    if let Some((argc, next_pc)) = prepared
                                                        && let Some(res_i64) =
                                                            int_expr::eval_int_expr_i64(
                                                                unsafe { &*cb_ptr },
                                                                &raw_args[..argc],
                                                                self,
                                                                ic_epoch,
                                                            )
                                                    {
                                                        if let Some((tmp_r, imm)) = reg_imm_tmp
                                                            && unsafe { *bytes_ptr.add(pc + 20) }
                                                                != Opcode::PushFromRegisterTake
                                                                    as u8
                                                        {
                                                            unsafe {
                                                                write_reg_cold(
                                                                    self.vm
                                                                        .stack
                                                                        .stack
                                                                        .as_mut_ptr()
                                                                        .add(rp + tmp_r),
                                                                    JsValue::new(i32::from(imm)),
                                                                );
                                                            }
                                                        }
                                                        let res =
                                                            int_expr::i64_to_js_value(res_i64);
                                                        let rd = peek_ret_dst!(
                                                            bytes_ptr, bytes_len, next_pc
                                                        );
                                                        if rd < RET_DISCARD {
                                                            unsafe {
                                                                write_reg_cold(
                                                                    self.vm
                                                                        .stack
                                                                        .stack
                                                                        .as_mut_ptr()
                                                                        .add(rp + rd as usize),
                                                                    res,
                                                                );
                                                            }
                                                            pc = next_pc + 5;
                                                        } else if rd == RET_DISCARD {
                                                            pc = next_pc + 1;
                                                        } else {
                                                            self.vm.stack.stack.push(res);
                                                            pc = next_pc;
                                                        }
                                                        continue;
                                                    }
                                                } else {
                                                    // Non-fused `int_expr` global call (e.g.
                                                    // `safe_add(safe_add(...), ...)`): push
                                                    // `(undefined, func)` inline without entering
                                                    // `exec_push_global_func_fast`.
                                                    let val = sv.clone();
                                                    let stack = &mut self.vm.stack.stack;
                                                    stack.reserve(2);
                                                    let len = stack.len();
                                                    unsafe {
                                                        let p = stack.as_mut_ptr().add(len);
                                                        std::ptr::write(p, JsValue::undefined());
                                                        std::ptr::write(p.add(1), val);
                                                        stack.set_len(len + 2);
                                                    }
                                                    pc += 9;
                                                    continue;
                                                }
                                            } else {
                                                // Non-`int_expr` global call or constructor:
                                                // inline `new GlobalCtor(a0[, a1])` (`LeafCtorFastPath`)
                                                // and fused 1/2-arg global calls (`FusedArg` +
                                                // `LeafFastPath` + direct fast-frame push).
                                                let next_b = if pc + 9 < bytes_len {
                                                    unsafe { *bytes_ptr.add(pc + 9) }
                                                } else {
                                                    0
                                                };
                                                // Fused `new GlobalCtor()` (0 args): intrinsic `new Array()`
                                                // and zero-frame `LeafCtorFastPath` (e.g. `new OrderedCollection()`).
                                                if next_b == Opcode::New as u8
                                                    && pc + 14 <= bytes_len
                                                    && read_u32!(bytes_ptr, pc + 10) == 0
                                                {
                                                    let new_next_pc = pc + 14;
                                                    let zero_new_obj: Option<JsValue> = sv
                                                        .as_object_borrowed()
                                                        .and_then(|ctor_obj| {
                                                            let arr_ctor = self
                                                                .vm
                                                                .frame()
                                                                .realm
                                                                .intrinsics()
                                                                .constructors()
                                                                .array()
                                                                .constructor();
                                                            if JsObject::equals(&ctor_obj, &arr_ctor)
                                                            {
                                                                return Some(
                                                                    self.vm
                                                                        .frame()
                                                                        .realm
                                                                        .intrinsics()
                                                                        .templates()
                                                                        .array()
                                                                        .create(
                                                                            crate::builtins::Array,
                                                                            [JsValue::new(0)],
                                                                        )
                                                                        .into(),
                                                                );
                                                            }
                                                            let ordinary_construct: fn(
                                                                &JsObject,
                                                                usize,
                                                                &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                                            ) -> JsResult<
                                                                crate::object::internal_methods::CallValue,
                                                            > = crate::builtins::function::function_construct;
                                                            if !std::ptr::fn_addr_eq(
                                                                ctor_obj.vtable().__construct__,
                                                                ordinary_construct,
                                                            ) {
                                                                return None;
                                                            }
                                                            let erased =
                                                                unsafe { ctor_obj.as_ref_fast() };
                                                            let typed: &crate::object::Object<
                                                                crate::builtins::function::OrdinaryFunction,
                                                            > = unsafe {
                                                                &*std::ptr::from_ref(erased).cast()
                                                            };
                                                            let function = typed.data();
                                                            if function.code.leaf_ctor.count == 0
                                                                || function.code.is_lazy()
                                                                || function
                                                                    .code
                                                                    .is_derived_constructor()
                                                                || function
                                                                    .code
                                                                    .has_binding_identifier()
                                                                || function
                                                                    .code
                                                                    .has_function_scope()
                                                                || !function.environments.is_empty()
                                                                || function.has_instance_elements()
                                                                || function.realm().addr() as usize
                                                                    != caller_realm_addr
                                                            {
                                                                return None;
                                                            }
                                                            let leaf_ctor = function.code.leaf_ctor;
                                                            let ctor_cb: *const CodeBlock =
                                                                &*function.code;
                                                            let leaf_shape = function
                                                                .cached_leaf_ctor_shape_for_erased(
                                                                    erased, ic_epoch,
                                                                )?;
                                                            if !verify_leaf_ctor_new_arrays(
                                                                ctor_cb, &leaf_ctor, ic_epoch, self,
                                                            ) {
                                                                return None;
                                                            }
                                                            let n = leaf_ctor.count as usize;
                                                            let eval_arg = |i: usize| -> JsValue {
                                                                match leaf_ctor.args[i] {
                                                                    LeafCtorArg::Undefined
                                                                    | LeafCtorArg::Param(_) => {
                                                                        JsValue::undefined()
                                                                    }
                                                                    LeafCtorArg::Null => {
                                                                        JsValue::null()
                                                                    }
                                                                    LeafCtorArg::Bool(b) => {
                                                                        JsValue::new(b)
                                                                    }
                                                                    LeafCtorArg::I8(x) => {
                                                                        JsValue::new(i32::from(x))
                                                                    }
                                                                    LeafCtorArg::NewEmptyArray => self
                                                                        .vm
                                                                        .frame()
                                                                        .realm
                                                                        .intrinsics()
                                                                        .templates()
                                                                        .array()
                                                                        .create(
                                                                            crate::builtins::Array,
                                                                            [JsValue::new(0)],
                                                                        )
                                                                        .into(),
                                                                }
                                                            };
                                                            let storage = if n
                                                                <= crate::object::INLINE_STORAGE_CAPACITY
                                                            {
                                                                let mut slots = [const {
                                                                    JsValue::undefined()
                                                                };
                                                                    crate::object::INLINE_STORAGE_CAPACITY];
                                                                for (i, slot) in slots
                                                                    .iter_mut()
                                                                    .take(n)
                                                                    .enumerate()
                                                                {
                                                                    *slot = eval_arg(i);
                                                                }
                                                                crate::object::ObjectStorage::from_inline(
                                                                    n as u8, slots,
                                                                )
                                                            } else {
                                                                let mut vec = Vec::with_capacity(n);
                                                                for i in 0..n {
                                                                    vec.push(eval_arg(i));
                                                                }
                                                                crate::object::ObjectStorage::Heap(
                                                                    vec,
                                                                )
                                                            };
                                                            Some(
                                                                JsObject::from_shape_storage_and_data(
                                                                    leaf_shape,
                                                                    storage,
                                                                    crate::builtins::OrdinaryObject,
                                                                )
                                                                .upcast()
                                                                .into(),
                                                            )
                                                        });
                                                    if let Some(this_obj) = zero_new_obj {
                                                        ic_epoch = boa_gc::collection_epoch();
                                                        safepoint!(safepoint_ticks);
                                                        let rd = peek_ret_dst!(
                                                            bytes_ptr,
                                                            bytes_len,
                                                            new_next_pc
                                                        );
                                                        if rd < RET_DISCARD {
                                                            unsafe {
                                                                write_reg_cold(
                                                                    self.vm
                                                                        .stack
                                                                        .stack
                                                                        .as_mut_ptr()
                                                                        .add(rp + rd as usize),
                                                                    this_obj,
                                                                );
                                                            }
                                                            pc = new_next_pc + 5;
                                                        } else if rd == RET_DISCARD {
                                                            if this_obj.is_pointer() {
                                                                if boa_gc::finalizer_safe() {
                                                                    unsafe {
                                                                        this_obj.drop_pointer_when_finalizer_safe();
                                                                    }
                                                                } else {
                                                                    drop_js_value_cold(this_obj);
                                                                }
                                                            } else {
                                                                std::mem::forget(this_obj);
                                                            }
                                                            pc = new_next_pc + 1;
                                                        } else {
                                                            self.vm.stack.stack.push(this_obj);
                                                            pc = new_next_pc;
                                                        }
                                                        continue;
                                                    }
                                                }
                                                if is_push_reg_opcode(next_b) {
                                                    let fused_new = if pc + 24 <= bytes_len
                                                        && is_push_reg_opcode(unsafe {
                                                            *bytes_ptr.add(pc + 14)
                                                        })
                                                        && unsafe { *bytes_ptr.add(pc + 19) }
                                                            == Opcode::New as u8
                                                        && read_u32!(bytes_ptr, pc + 20) == 2
                                                    {
                                                        Some((
                                                            2usize,
                                                            read_u32!(bytes_ptr, pc + 10) as usize,
                                                            read_u32!(bytes_ptr, pc + 15) as usize,
                                                            u8::from(
                                                                next_b
                                                                    == Opcode::PushFromRegisterTake
                                                                        as u8,
                                                            ) | (u8::from(
                                                                unsafe { *bytes_ptr.add(pc + 14) }
                                                                    == Opcode::PushFromRegisterTake
                                                                        as u8,
                                                            ) << 1),
                                                            pc + 24,
                                                        ))
                                                    } else if pc + 19 <= bytes_len
                                                        && unsafe { *bytes_ptr.add(pc + 14) }
                                                            == Opcode::New as u8
                                                        && read_u32!(bytes_ptr, pc + 15) == 1
                                                    {
                                                        Some((
                                                            1usize,
                                                            read_u32!(bytes_ptr, pc + 10) as usize,
                                                            0usize,
                                                            u8::from(
                                                                next_b
                                                                    == Opcode::PushFromRegisterTake
                                                                        as u8,
                                                            ),
                                                            pc + 19,
                                                        ))
                                                    } else {
                                                        None
                                                    };
                                                    if let Some((
                                                        new_argc,
                                                        a0_r,
                                                        a1_r,
                                                        take_mask,
                                                        new_next_pc,
                                                    )) = fused_new
                                                    {
                                                        safepoint!(safepoint_ticks);
                                                        let ordinary_construct: fn(
                                                            &JsObject,
                                                            usize,
                                                            &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                                        ) -> JsResult<
                                                            crate::object::internal_methods::CallValue,
                                                        > = crate::builtins::function::function_construct;
                                                        let leaf_info = sv
                                                            .as_object_borrowed()
                                                            .and_then(|ctor_obj| {
                                                                if !std::ptr::fn_addr_eq(
                                                                    ctor_obj.vtable().__construct__,
                                                                    ordinary_construct,
                                                                ) {
                                                                    return None;
                                                                }
                                                                let erased = unsafe {
                                                                    ctor_obj.as_ref_fast()
                                                                };
                                                                let typed: &crate::object::Object<
                                                                    crate::builtins::function::OrdinaryFunction,
                                                                > = unsafe {
                                                                    &*std::ptr::from_ref(erased)
                                                                        .cast()
                                                                };
                                                                let function = typed.data();
                                                                if function.code.leaf_ctor.count
                                                                    == 0
                                                                    || function.code.is_lazy()
                                                                    || function
                                                                        .code
                                                                        .is_derived_constructor()
                                                                    || function
                                                                        .code
                                                                        .has_binding_identifier()
                                                                    || function
                                                                        .code
                                                                        .has_function_scope()
                                                                    || !function
                                                                        .environments
                                                                        .is_empty()
                                                                    || function
                                                                        .has_instance_elements()
                                                                    || function.realm().addr()
                                                                        as usize
                                                                        != caller_realm_addr
                                                                {
                                                                    return None;
                                                                }
                                                                let leaf_shape = function
                                                                    .cached_leaf_ctor_shape_for_erased(
                                                                        erased,
                                                                        ic_epoch,
                                                                    )?;
                                                                let ctor_cb: *const CodeBlock =
                                                                    &*function.code;
                                                                if !verify_leaf_ctor_new_arrays(
                                                                    ctor_cb,
                                                                    &function.code.leaf_ctor,
                                                                    ic_epoch,
                                                                    self,
                                                                ) {
                                                                    return None;
                                                                }
                                                                Some((
                                                                    leaf_shape,
                                                                    function.code.leaf_ctor,
                                                                ))
                                                            });
                                                        if let Some((leaf_shape, leaf_ctor)) =
                                                            leaf_info
                                                        {
                                                            let n = leaf_ctor.count as usize;
                                                            let stack_ptr =
                                                                self.vm.stack.stack.as_mut_ptr();
                                                            let eval_arg = |i: usize| -> JsValue {
                                                                match leaf_ctor.args[i] {
                                                                    LeafCtorArg::Undefined => {
                                                                        JsValue::undefined()
                                                                    }
                                                                    LeafCtorArg::Null => {
                                                                        JsValue::null()
                                                                    }
                                                                    LeafCtorArg::Bool(b) => {
                                                                        JsValue::new(b)
                                                                    }
                                                                    LeafCtorArg::I8(x) => {
                                                                        JsValue::new(i32::from(x))
                                                                    }
                                                                    LeafCtorArg::NewEmptyArray => self
                                                                        .vm
                                                                        .frame()
                                                                        .realm
                                                                        .intrinsics()
                                                                        .templates()
                                                                        .array()
                                                                        .create(
                                                                            crate::builtins::Array,
                                                                            [JsValue::new(0)],
                                                                        )
                                                                        .into(),
                                                                    LeafCtorArg::Param(p) => {
                                                                        let pi = p as usize;
                                                                        if pi < new_argc {
                                                                            let src_r = if pi == 0 {
                                                                                a0_r
                                                                            } else {
                                                                                a1_r
                                                                            };
                                                                            let can_take =
                                                                                (leaf_ctor
                                                                                    .take_mask
                                                                                    & (1 << i))
                                                                                    != 0
                                                                                    && (take_mask
                                                                                        & (1
                                                                                            << pi))
                                                                                        != 0;
                                                                            if can_take {
                                                                                unsafe {
                                                                                    std::ptr::replace(
                                                                                        stack_ptr.add(
                                                                                            rp + src_r,
                                                                                        ),
                                                                                        JsValue::undefined(),
                                                                                    )
                                                                                }
                                                                            } else {
                                                                                unsafe {
                                                                                    (&*stack_ptr
                                                                                        .add(
                                                                                        rp + src_r,
                                                                                    ))
                                                                                        .clone()
                                                                                }
                                                                            }
                                                                        } else {
                                                                            JsValue::undefined()
                                                                        }
                                                                    }
                                                                }
                                                            };
                                                            let storage = if n
                                                                <= crate::object::INLINE_STORAGE_CAPACITY
                                                            {
                                                                let mut slots =
                                                                    [const { JsValue::undefined() };
                                                                        crate::object::INLINE_STORAGE_CAPACITY];
                                                                for (i, slot) in slots
                                                                    .iter_mut()
                                                                    .take(n)
                                                                    .enumerate()
                                                                {
                                                                    *slot = eval_arg(i);
                                                                }
                                                                crate::object::ObjectStorage::from_inline(
                                                                    n as u8, slots,
                                                                )
                                                            } else {
                                                                let mut vec = Vec::with_capacity(n);
                                                                for i in 0..n {
                                                                    vec.push(eval_arg(i));
                                                                }
                                                                crate::object::ObjectStorage::Heap(
                                                                    vec,
                                                                )
                                                            };
                                                            let this_obj: JsValue =
                                                                JsObject::from_shape_storage_and_data(
                                                                    leaf_shape,
                                                                    storage,
                                                                    crate::builtins::OrdinaryObject,
                                                                )
                                                                .upcast()
                                                                .into();
                                                            ic_epoch = boa_gc::collection_epoch();
                                                            let rd = peek_ret_dst!(
                                                                bytes_ptr,
                                                                bytes_len,
                                                                new_next_pc
                                                            );
                                                            if rd < RET_DISCARD {
                                                                unsafe {
                                                                    write_reg_cold(
                                                                        self.vm
                                                                            .stack
                                                                            .stack
                                                                            .as_mut_ptr()
                                                                            .add(rp + rd as usize),
                                                                        this_obj,
                                                                    );
                                                                }
                                                                pc = new_next_pc + 5;
                                                            } else if rd == RET_DISCARD {
                                                                if this_obj.is_pointer() {
                                                                    if boa_gc::finalizer_safe() {
                                                                        unsafe {
                                                                            this_obj.drop_pointer_when_finalizer_safe();
                                                                        }
                                                                    } else {
                                                                        drop_js_value_cold(
                                                                            this_obj,
                                                                        );
                                                                    }
                                                                } else {
                                                                    std::mem::forget(this_obj);
                                                                }
                                                                pc = new_next_pc + 1;
                                                            } else {
                                                                self.vm.stack.stack.push(this_obj);
                                                                pc = new_next_pc;
                                                            }
                                                            continue;
                                                        }
                                                    }
                                                }
                                                if let Some(cb_ptr) = cb_opt {
                                                    #[derive(Clone, Copy)]
                                                    enum FusedArg {
                                                        Reg(usize, bool),
                                                        Prop(usize, usize),
                                                        Prop2(usize, usize, usize),
                                                        Global(usize, usize),
                                                    }
                                                    #[inline(always)]
                                                    unsafe fn parse_fused_arg(
                                                        bytes_ptr: *const u8,
                                                        bytes_len: usize,
                                                        pos: usize,
                                                    ) -> Option<(FusedArg, usize)>
                                                    {
                                                        if pos + 5 <= bytes_len {
                                                            let b = unsafe { *bytes_ptr.add(pos) };
                                                            if is_push_reg_opcode(b) {
                                                                return Some((
                                                                    FusedArg::Reg(
                                                                        read_u32!(
                                                                            bytes_ptr,
                                                                            pos + 1
                                                                        )
                                                                            as usize,
                                                                        b == Opcode::PushFromRegisterTake as u8,
                                                                    ),
                                                                    pos + 5,
                                                                ));
                                                            }
                                                            if pos + 18 <= bytes_len
                                                                && unsafe {
                                                                    *bytes_ptr.add(pos + 13)
                                                                } == Opcode::PushFromRegisterTake
                                                                    as u8
                                                                && read_u32!(bytes_ptr, pos + 1)
                                                                    == read_u32!(
                                                                        bytes_ptr,
                                                                        pos + 14
                                                                    )
                                                            {
                                                                if b == Opcode::GetPropertyByName
                                                                    as u8
                                                                {
                                                                    return Some((
                                                                        FusedArg::Prop(
                                                                            read_u32!(
                                                                                bytes_ptr,
                                                                                pos + 5
                                                                            )
                                                                                as usize,
                                                                            read_u32!(
                                                                                bytes_ptr,
                                                                                pos + 9
                                                                            )
                                                                                as usize,
                                                                        ),
                                                                        pos + 18,
                                                                    ));
                                                                }
                                                                if b == Opcode::GetNameGlobal as u8
                                                                {
                                                                    return Some((
                                                                        FusedArg::Global(
                                                                            read_u32!(
                                                                                bytes_ptr,
                                                                                pos + 5
                                                                            )
                                                                                as usize,
                                                                            read_u32!(
                                                                                bytes_ptr,
                                                                                pos + 9
                                                                            )
                                                                                as usize,
                                                                        ),
                                                                        pos + 18,
                                                                    ));
                                                                }
                                                            }
                                                            if b == Opcode::GetPropertyByName as u8
                                                                && pos + 31 <= bytes_len
                                                                && unsafe {
                                                                    *bytes_ptr.add(pos + 13)
                                                                } == Opcode::GetPropertyByName
                                                                    as u8
                                                                && unsafe {
                                                                    *bytes_ptr.add(pos + 26)
                                                                } == Opcode::PushFromRegisterTake
                                                                    as u8
                                                                && read_u32!(bytes_ptr, pos + 1)
                                                                    == read_u32!(
                                                                        bytes_ptr,
                                                                        pos + 18
                                                                    )
                                                                && read_u32!(bytes_ptr, pos + 14)
                                                                    == read_u32!(
                                                                        bytes_ptr,
                                                                        pos + 27
                                                                    )
                                                            {
                                                                return Some((
                                                                    FusedArg::Prop2(
                                                                        read_u32!(
                                                                            bytes_ptr,
                                                                            pos + 5
                                                                        )
                                                                            as usize,
                                                                        read_u32!(
                                                                            bytes_ptr,
                                                                            pos + 9
                                                                        )
                                                                            as usize,
                                                                        read_u32!(
                                                                            bytes_ptr,
                                                                            pos + 22
                                                                        )
                                                                            as usize,
                                                                    ),
                                                                    pos + 31,
                                                                ));
                                                            }
                                                        }
                                                        None
                                                    }
                                                    let fused_1_2: Option<(
                                                        FusedArg,
                                                        Option<FusedArg>,
                                                        usize,
                                                    )> = if let Some((a0, p1)) = unsafe {
                                                        parse_fused_arg(
                                                            bytes_ptr,
                                                            bytes_len,
                                                            pc + 9,
                                                        )
                                                    } {
                                                        if p1 + 5 <= bytes_len
                                                            && unsafe { *bytes_ptr.add(p1) }
                                                                == Opcode::Call as u8
                                                            && read_u32!(bytes_ptr, p1 + 1) == 1
                                                        {
                                                            Some((a0, None, p1 + 5))
                                                        } else if let Some((a1, p2)) = unsafe {
                                                            parse_fused_arg(
                                                                bytes_ptr, bytes_len, p1,
                                                            )
                                                        } && p2 + 5 <= bytes_len
                                                            && unsafe { *bytes_ptr.add(p2) }
                                                                == Opcode::Call as u8
                                                            && read_u32!(bytes_ptr, p2 + 1) == 2
                                                        {
                                                            Some((a0, Some(a1), p2 + 5))
                                                        } else {
                                                            None
                                                        }
                                                    } else {
                                                        None
                                                    };
                                                    if let Some((
                                                        arg0_spec,
                                                        arg1_spec,
                                                        call_next_pc,
                                                    )) = fused_1_2
                                                    {
                                                        let cb = unsafe { &*cb_ptr };
                                                        #[inline(always)]
                                                        fn resolve_fused_arg_ptr(
                                                            spec: FusedArg,
                                                            ctx: &Context,
                                                            code_block_ptr: *const CodeBlock,
                                                            rp: usize,
                                                            ic_epoch: u64,
                                                        ) -> Option<*const JsValue>
                                                        {
                                                            match spec {
                                                                FusedArg::Reg(r, _) => {
                                                                    Some(unsafe {
                                                                        ctx.vm
                                                                            .stack
                                                                            .stack
                                                                            .as_ptr()
                                                                            .add(rp + r)
                                                                    })
                                                                }
                                                                FusedArg::Prop(obj_r, p_ic_idx) => {
                                                                    let obj_val = unsafe {
                                                                        ctx.vm
                                                                            .stack
                                                                            .stack
                                                                            .get_unchecked(
                                                                                rp + obj_r,
                                                                            )
                                                                    };
                                                                    let obj_ref = obj_val
                                                                        .as_object_borrowed()?;
                                                                    let p_ic = unsafe {
                                                                        (&(*code_block_ptr).ic)
                                                                            .get_unchecked(p_ic_idx)
                                                                    };
                                                                    let obj = unsafe {
                                                                        obj_ref.as_ref_fast()
                                                                    };
                                                                    let s = p_ic
                                                                        .lookup_own_data_slot(
                                                                            obj.shape()
                                                                                .to_addr_usize(),
                                                                            ic_epoch,
                                                                        )?;
                                                                    Some(std::ptr::from_ref(
                                                                        unsafe {
                                                                            obj.properties()
                                                                                .storage
                                                                                .get_unchecked(s)
                                                                        },
                                                                    ))
                                                                }
                                                                FusedArg::Prop2(
                                                                    obj_r,
                                                                    ic1_idx,
                                                                    ic2_idx,
                                                                ) => {
                                                                    let obj_val = unsafe {
                                                                        ctx.vm
                                                                            .stack
                                                                            .stack
                                                                            .get_unchecked(
                                                                                rp + obj_r,
                                                                            )
                                                                    };
                                                                    let obj_ref = obj_val
                                                                        .as_object_borrowed()?;
                                                                    let ic1 = unsafe {
                                                                        (&(*code_block_ptr).ic)
                                                                            .get_unchecked(ic1_idx)
                                                                    };
                                                                    let obj = unsafe {
                                                                        obj_ref.as_ref_fast()
                                                                    };
                                                                    let s1 = ic1
                                                                        .lookup_own_data_slot(
                                                                            obj.shape()
                                                                                .to_addr_usize(),
                                                                            ic_epoch,
                                                                        )?;
                                                                    let mid_val = unsafe {
                                                                        obj.properties()
                                                                            .storage
                                                                            .get_unchecked(s1)
                                                                    };
                                                                    let mid_ref = mid_val
                                                                        .as_object_borrowed()?;
                                                                    let ic2 = unsafe {
                                                                        (&(*code_block_ptr).ic)
                                                                            .get_unchecked(ic2_idx)
                                                                    };
                                                                    let mid_obj = unsafe {
                                                                        mid_ref.as_ref_fast()
                                                                    };
                                                                    let s2 = ic2
                                                                        .lookup_own_data_slot(
                                                                            mid_obj
                                                                                .shape()
                                                                                .to_addr_usize(),
                                                                            ic_epoch,
                                                                        )?;
                                                                    Some(std::ptr::from_ref(
                                                                        unsafe {
                                                                            mid_obj
                                                                                .properties()
                                                                                .storage
                                                                                .get_unchecked(s2)
                                                                        },
                                                                    ))
                                                                }
                                                                FusedArg::Global(
                                                                    g_bind_idx,
                                                                    g_ic_idx,
                                                                ) => {
                                                                    if !unsafe {
                                                                        (&(*code_block_ptr)
                                                                            .bindings)
                                                                            .get_unchecked(
                                                                                g_bind_idx,
                                                                            )
                                                                    }
                                                                    .is_global()
                                                                    {
                                                                        return None;
                                                                    }
                                                                    let g_ic = unsafe {
                                                                        (&(*code_block_ptr).ic)
                                                                            .get_unchecked(g_ic_idx)
                                                                    };
                                                                    let realm =
                                                                        &ctx.vm.frame().realm;
                                                                    if !g_ic
                                                                        .is_absent_from_global_lexical(
                                                                            realm,
                                                                        )
                                                                    {
                                                                        return None;
                                                                    }
                                                                    let g_obj = unsafe {
                                                                        realm
                                                                            .global_object()
                                                                            .as_ref_fast()
                                                                    };
                                                                    let s = g_ic
                                                                        .lookup_own_data_slot(
                                                                            g_obj
                                                                                .shape()
                                                                                .to_addr_usize(),
                                                                            ic_epoch,
                                                                        )?;
                                                                    Some(std::ptr::from_ref(
                                                                        unsafe {
                                                                            g_obj
                                                                                .properties()
                                                                                .storage
                                                                                .get_unchecked(s)
                                                                        },
                                                                    ))
                                                                }
                                                            }
                                                        }
                                                        let ptr0_opt = resolve_fused_arg_ptr(
                                                            arg0_spec,
                                                            self,
                                                            code_block_ptr,
                                                            rp,
                                                            ic_epoch,
                                                        );
                                                        let ptr1_opt = match arg1_spec {
                                                            Some(s1) => resolve_fused_arg_ptr(
                                                                s1,
                                                                self,
                                                                code_block_ptr,
                                                                rp,
                                                                ic_epoch,
                                                            )
                                                            .map(Some),
                                                            None => Some(None),
                                                        };
                                                        if let (Some(ptr0), Some(ptr1)) =
                                                            (ptr0_opt, ptr1_opt)
                                                        {
                                                            if cb.leaf_fast_path
                                                                != LeafFastPath::None
                                                                && let Some(leaf_res) =
                                                                    try_exec_leaf_free_or_closure_vals(
                                                                        cb_ptr,
                                                                        std::ptr::null(),
                                                                        Some(unsafe { &*ptr0 }),
                                                                        ptr1.map(|p| unsafe {
                                                                            &*p
                                                                        }),
                                                                        caller_realm_addr,
                                                                        ic_epoch,
                                                                        self,
                                                                    )
                                                            {
                                                                let rd = peek_ret_dst!(
                                                                    bytes_ptr,
                                                                    bytes_len,
                                                                    call_next_pc
                                                                );
                                                                if rd < RET_DISCARD {
                                                                    unsafe {
                                                                        write_reg_cold(
                                                                            self.vm
                                                                                .stack
                                                                                .stack
                                                                                .as_mut_ptr()
                                                                                .add(
                                                                                    rp + rd
                                                                                        as usize,
                                                                                ),
                                                                            leaf_res,
                                                                        );
                                                                    }
                                                                    pc = call_next_pc + 5;
                                                                } else if rd == RET_DISCARD {
                                                                    if leaf_res.is_pointer() {
                                                                        if boa_gc::finalizer_safe()
                                                                        {
                                                                            unsafe {
                                                                                leaf_res.drop_pointer_when_finalizer_safe();
                                                                            }
                                                                        } else {
                                                                            drop_js_value_cold(
                                                                                leaf_res,
                                                                            );
                                                                        }
                                                                    } else {
                                                                        std::mem::forget(leaf_res);
                                                                    }
                                                                    pc = call_next_pc + 1;
                                                                } else {
                                                                    self.vm
                                                                        .stack
                                                                        .stack
                                                                        .push(leaf_res);
                                                                    pc = call_next_pc;
                                                                }
                                                                continue;
                                                            }
                                                            if cb.simple_param_count > 0 {
                                                                let reg_count =
                                                                    cb.register_count as usize;
                                                                let depth = base_frame_depth
                                                                    + fast_frames.len()
                                                                    + usize::from(cur_is_fast);
                                                                let stack_len =
                                                                    self.vm.stack.stack.len();
                                                                if depth < recursion_limit
                                                                    && stack_len + 2 + reg_count
                                                                        <= stack_size_limit
                                                                    && (!cur_is_fast
                                                                        || !fast_frames.is_full())
                                                                    && !is_es6_tail_call_at(
                                                                        unsafe { &*code_block_ptr },
                                                                        bytes_ptr,
                                                                        bytes_len,
                                                                        call_next_pc - 5,
                                                                        call_next_pc,
                                                                        flags,
                                                                    )
                                                                {
                                                                    let param_count = cb
                                                                        .simple_param_count
                                                                        as usize;
                                                                    let func_val = sv.clone();
                                                                    let a1_val = if param_count >= 2
                                                                        && let Some(p1) = ptr1
                                                                    {
                                                                        if let Some(
                                                                            FusedArg::Reg(r1, true),
                                                                        ) = arg1_spec
                                                                        {
                                                                            Some(unsafe {
                                                                                std::ptr::replace(
                                                                                    self.vm
                                                                                        .stack
                                                                                        .stack
                                                                                        .as_mut_ptr()
                                                                                        .add(
                                                                                            rp + r1,
                                                                                        ),
                                                                                    JsValue::undefined(),
                                                                                )
                                                                            })
                                                                        } else {
                                                                            Some(unsafe {
                                                                                (&*p1).clone()
                                                                            })
                                                                        }
                                                                    } else {
                                                                        None
                                                                    };
                                                                    let a0_val =
                                                                        if let FusedArg::Reg(
                                                                            r0,
                                                                            true,
                                                                        ) = arg0_spec
                                                                        {
                                                                            unsafe {
                                                                                std::ptr::replace(
                                                                                    self.vm
                                                                                        .stack
                                                                                        .stack
                                                                                        .as_mut_ptr()
                                                                                        .add(
                                                                                            rp + r0,
                                                                                        ),
                                                                                    JsValue::undefined(),
                                                                                )
                                                                            }
                                                                        } else {
                                                                            unsafe {
                                                                                (&*ptr0).clone()
                                                                            }
                                                                        };
                                                                    safepoint!(safepoint_ticks);
                                                                    let allow_tail = cur_is_fast
                                                                        && !flags.contains(
                                                                            CallFrameFlags::CONSTRUCT,
                                                                        );
                                                                    let callee_ret_dst = peek_ret_dst_tail!(
                                                                        bytes_ptr,
                                                                        bytes_len,
                                                                        call_next_pc,
                                                                        allow_tail
                                                                    );
                                                                    if cur_is_fast {
                                                                        unsafe {
                                                                            fast_frames
                                                                                .push_unchecked(
                                                                                    FastFrame {
                                                                                        fp: fp
                                                                                            as u32,
                                                                                        this_slot:
                                                                                            this_slot
                                                                                                as u32,
                                                                                        rp: rp
                                                                                            as u32,
                                                                                        arg_count:
                                                                                            arg_count
                                                                                                as u32,
                                                                                        pc: call_next_pc
                                                                                            as u32,
                                                                                        ret_dst,
                                                                                        loop_iteration_count: loop_iter,
                                                                                        code_block:
                                                                                            code_block_ptr,
                                                                                        func_bits:
                                                                                            cur_func_bits,
                                                                                        env_ptr:
                                                                                            cur_env_ptr,
                                                                                        flags,
                                                                                    },
                                                                                );
                                                                        }
                                                                    } else {
                                                                        let caller = unsafe {
                                                                            self.vm
                                                                                .frames
                                                                                .last_mut()
                                                                                .unwrap_unchecked()
                                                                        };
                                                                        caller.pc =
                                                                            call_next_pc as u32;
                                                                        caller
                                                                            .loop_iteration_count =
                                                                            loop_iter;
                                                                        cur_is_fast = true;
                                                                    }
                                                                    if !self
                                                                        .vm
                                                                        .return_value
                                                                        .is_undefined()
                                                                    {
                                                                        unsafe {
                                                                            write_reg_cold(
                                                                                &raw mut self
                                                                                    .vm
                                                                                    .return_value,
                                                                                JsValue::undefined(
                                                                                ),
                                                                            );
                                                                        }
                                                                    }
                                                                    let total = 2 + reg_count;
                                                                    self.vm
                                                                        .stack
                                                                        .stack
                                                                        .reserve(total);
                                                                    let new_fp = stack_len;
                                                                    let new_rp = stack_len + 2;
                                                                    unsafe {
                                                                        let dst_ptr = self
                                                                            .vm
                                                                            .stack
                                                                            .stack
                                                                            .as_mut_ptr()
                                                                            .add(new_fp);
                                                                        std::ptr::write(
                                                                            dst_ptr,
                                                                            JsValue::undefined(),
                                                                        );
                                                                        std::ptr::write(
                                                                            dst_ptr.add(1),
                                                                            func_val,
                                                                        );
                                                                        let reg_ptr =
                                                                            dst_ptr.add(2);
                                                                        for i in 0..reg_count {
                                                                            std::ptr::write(
                                                                                reg_ptr.add(i),
                                                                                JsValue::undefined(
                                                                                ),
                                                                            );
                                                                        }
                                                                        std::ptr::write(
                                                                            reg_ptr.add(
                                                                                cb.simple_param_regs
                                                                                    [0]
                                                                                    as usize,
                                                                            ),
                                                                            a0_val,
                                                                        );
                                                                        if let Some(a1) = a1_val {
                                                                            std::ptr::write(
                                                                                reg_ptr.add(
                                                                                    cb.simple_param_regs
                                                                                        [1]
                                                                                        as usize,
                                                                                ),
                                                                                a1,
                                                                            );
                                                                        }
                                                                        self.vm
                                                                            .stack
                                                                            .stack
                                                                            .set_len(
                                                                                new_fp + total,
                                                                            );
                                                                    }
                                                                    let is_strict =
                                                                        cb.flags.get().contains(
                                                                            CodeBlockFlags::STRICT,
                                                                        );
                                                                    let is_lexical = cb.this_mode
                                                                        == crate::builtins::function::ThisMode::Lexical;
                                                                    fp = new_fp;
                                                                    this_slot = new_fp;
                                                                    rp = new_rp;
                                                                    arg_count = 0;
                                                                    pc = param_count * 9;
                                                                    ret_dst = callee_ret_dst;
                                                                    loop_iter = 0;
                                                                    flags = if is_lexical
                                                                        || !is_strict
                                                                    {
                                                                        CallFrameFlags::empty()
                                                                    } else {
                                                                        CallFrameFlags::THIS_VALUE_CACHED
                                                                    };
                                                                    code_block_ptr = cb_ptr;
                                                                    cur_func_bits =
                                                                        crate::value::RawJsValueBits::EMPTY;
                                                                    cur_env_ptr = std::ptr::null();
                                                                    let bytes = &cb.bytecode.bytes;
                                                                    bytes_ptr = bytes.as_ptr();
                                                                    bytes_len = bytes.len();
                                                                    continue;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                if !is_push_reg_opcode(next_b)
                                                    && next_b != Opcode::Call as u8
                                                {
                                                    let val = sv.clone();
                                                    let stack = &mut self.vm.stack.stack;
                                                    stack.reserve(2);
                                                    let len = stack.len();
                                                    unsafe {
                                                        let p = stack.as_mut_ptr().add(len);
                                                        std::ptr::write(p, JsValue::undefined());
                                                        std::ptr::write(p.add(1), val);
                                                        stack.set_len(len + 2);
                                                    }
                                                    pc += 9;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            #[inline(never)]
                            #[allow(clippy::too_many_arguments)]
                            fn exec_push_global_func_fast(
                                ctx: &mut Context,
                                code_block_ptr: *const CodeBlock,
                                bind_idx: usize,
                                ic_idx: usize,
                                resolved_slot: Option<usize>,
                                resolved_cb: Option<*const CodeBlock>,
                                cur_is_fast: bool,
                                cur_env_ptr: *const EnvironmentStack,
                                fast_frames_len: usize,
                                fast_frames_full: bool,
                                bytes_ptr: *const u8,
                                bytes_len: usize,
                                pc: usize,
                                rp: usize,
                                ic_epoch: u64,
                            ) -> Option<
                                Option<(
                                    usize,
                                    usize,
                                    usize,
                                    usize,
                                    usize,
                                    CallFrameFlags,
                                    *const CodeBlock,
                                )>,
                            > {
                                let caller_realm_addr = ctx.vm.frame().realm.addr() as usize;
                                let result = if let Some(slot_idx) = resolved_slot {
                                    let global_obj = ctx.vm.frame().realm.global_object();
                                    unsafe {
                                        global_obj
                                            .as_ref_fast()
                                            .properties()
                                            .storage
                                            .get_unchecked(slot_idx)
                                            .clone()
                                    }
                                } else {
                                    let locator = unsafe {
                                        (&(*code_block_ptr).bindings).get_unchecked(bind_idx)
                                    };
                                    if !locator.is_global() {
                                        return None;
                                    }
                                    let frame = ctx.vm.frame();
                                    let global_env = frame.realm.environment();
                                    let clean_env = fast_env_is_clean(
                                        cur_is_fast,
                                        cur_env_ptr,
                                        frame,
                                        global_env,
                                    );
                                    if !clean_env {
                                        return None;
                                    }
                                    let ic =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                    if !ic.is_absent_from_global_lexical(&frame.realm) {
                                        return None;
                                    }
                                    let global_obj = frame.realm.global_object();
                                    let (slot, result) = ic.get_value_fast(
                                        unsafe { global_obj.as_ref_fast() },
                                        ic_epoch,
                                        &ctx.vm.megamorphic_cache,
                                    )?;
                                    if slot.attributes.has_get() && result.is_object() {
                                        return None;
                                    }
                                    result
                                };

                                enum FusedGlobalArgs {
                                    Zero(usize),
                                    One(usize, u8, usize),
                                    Two(usize, usize, u8, usize),
                                    RegAndInt8(usize, usize, i8, u8, usize),
                                    Three(usize, usize, usize, u8, usize),
                                    Four(usize, usize, usize, usize, u8, usize),
                                }
                                let fused = if pc + 14 <= bytes_len
                                    && unsafe { *bytes_ptr.add(pc + 9) } == Opcode::Call as u8
                                    && read_u32!(bytes_ptr, pc + 10) == 0
                                {
                                    Some(FusedGlobalArgs::Zero(pc + 14))
                                } else if pc + 19 <= bytes_len
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 9) })
                                    && unsafe { *bytes_ptr.add(pc + 14) } == Opcode::Call as u8
                                    && read_u32!(bytes_ptr, pc + 15) == 1
                                {
                                    let tm = u8::from(
                                        unsafe { *bytes_ptr.add(pc + 9) }
                                            == Opcode::PushFromRegisterTake as u8,
                                    );
                                    Some(FusedGlobalArgs::One(
                                        read_u32!(bytes_ptr, pc + 10) as usize,
                                        tm,
                                        pc + 19,
                                    ))
                                } else if pc + 24 <= bytes_len
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 9) })
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 14) })
                                    && unsafe { *bytes_ptr.add(pc + 19) } == Opcode::Call as u8
                                    && read_u32!(bytes_ptr, pc + 20) == 2
                                {
                                    let tm = u8::from(
                                        unsafe { *bytes_ptr.add(pc + 9) }
                                            == Opcode::PushFromRegisterTake as u8,
                                    ) | (u8::from(
                                        unsafe { *bytes_ptr.add(pc + 14) }
                                            == Opcode::PushFromRegisterTake as u8,
                                    ) << 1);
                                    Some(FusedGlobalArgs::Two(
                                        read_u32!(bytes_ptr, pc + 10) as usize,
                                        read_u32!(bytes_ptr, pc + 15) as usize,
                                        tm,
                                        pc + 24,
                                    ))
                                } else if pc + 30 <= bytes_len
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 9) })
                                    && unsafe { *bytes_ptr.add(pc + 14) } == Opcode::StoreInt8 as u8
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 20) })
                                    && read_u32!(bytes_ptr, pc + 15)
                                        == read_u32!(bytes_ptr, pc + 21)
                                    && unsafe { *bytes_ptr.add(pc + 25) } == Opcode::Call as u8
                                    && read_u32!(bytes_ptr, pc + 26) == 2
                                {
                                    let imm = unsafe {
                                        bytes_ptr.add(pc + 19).cast::<i8>().read_unaligned()
                                    };
                                    let tm = u8::from(
                                        unsafe { *bytes_ptr.add(pc + 9) }
                                            == Opcode::PushFromRegisterTake as u8,
                                    );
                                    Some(FusedGlobalArgs::RegAndInt8(
                                        read_u32!(bytes_ptr, pc + 10) as usize,
                                        read_u32!(bytes_ptr, pc + 15) as usize,
                                        imm,
                                        tm,
                                        pc + 30,
                                    ))
                                } else if pc + 29 <= bytes_len
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 9) })
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 14) })
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 19) })
                                    && unsafe { *bytes_ptr.add(pc + 24) } == Opcode::Call as u8
                                    && read_u32!(bytes_ptr, pc + 25) == 3
                                {
                                    let tm = u8::from(
                                        unsafe { *bytes_ptr.add(pc + 9) }
                                            == Opcode::PushFromRegisterTake as u8,
                                    ) | (u8::from(
                                        unsafe { *bytes_ptr.add(pc + 14) }
                                            == Opcode::PushFromRegisterTake as u8,
                                    ) << 1)
                                        | (u8::from(
                                            unsafe { *bytes_ptr.add(pc + 19) }
                                                == Opcode::PushFromRegisterTake as u8,
                                        ) << 2);
                                    Some(FusedGlobalArgs::Three(
                                        read_u32!(bytes_ptr, pc + 10) as usize,
                                        read_u32!(bytes_ptr, pc + 15) as usize,
                                        read_u32!(bytes_ptr, pc + 20) as usize,
                                        tm,
                                        pc + 29,
                                    ))
                                } else if pc + 34 <= bytes_len
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 9) })
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 14) })
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 19) })
                                    && is_push_reg_opcode(unsafe { *bytes_ptr.add(pc + 24) })
                                    && unsafe { *bytes_ptr.add(pc + 29) } == Opcode::Call as u8
                                    && read_u32!(bytes_ptr, pc + 30) == 4
                                {
                                    let tm = u8::from(
                                        unsafe { *bytes_ptr.add(pc + 9) }
                                            == Opcode::PushFromRegisterTake as u8,
                                    ) | (u8::from(
                                        unsafe { *bytes_ptr.add(pc + 14) }
                                            == Opcode::PushFromRegisterTake as u8,
                                    ) << 1)
                                        | (u8::from(
                                            unsafe { *bytes_ptr.add(pc + 19) }
                                                == Opcode::PushFromRegisterTake as u8,
                                        ) << 2)
                                        | (u8::from(
                                            unsafe { *bytes_ptr.add(pc + 24) }
                                                == Opcode::PushFromRegisterTake as u8,
                                        ) << 3);
                                    Some(FusedGlobalArgs::Four(
                                        read_u32!(bytes_ptr, pc + 10) as usize,
                                        read_u32!(bytes_ptr, pc + 15) as usize,
                                        read_u32!(bytes_ptr, pc + 20) as usize,
                                        read_u32!(bytes_ptr, pc + 25) as usize,
                                        tm,
                                        pc + 34,
                                    ))
                                } else {
                                    None
                                };

                                if let Some(fused_args) = fused {
                                    let (argc, next_pc) = match fused_args {
                                        FusedGlobalArgs::Zero(np) => (0, np),
                                        FusedGlobalArgs::One(_, _, np) => (1, np),
                                        FusedGlobalArgs::Two(_, _, _, np)
                                        | FusedGlobalArgs::RegAndInt8(_, _, _, _, np) => (2, np),
                                        FusedGlobalArgs::Three(_, _, _, _, np) => (3, np),
                                        FusedGlobalArgs::Four(_, _, _, _, _, np) => (4, np),
                                    };
                                    let cb_opt = resolved_cb.or_else(|| {
                                        extract_fast_ordinary(&result, caller_realm_addr)
                                    });
                                    if let Some(cb_ptr) = cb_opt {
                                        let cb = unsafe { &*cb_ptr };
                                        let depth = (ctx.vm.frames.len() - 1)
                                            + fast_frames_len
                                            + usize::from(cur_is_fast)
                                            + ctx.vm.host_call_depth;
                                        let stack_len = ctx.vm.stack.stack.len();
                                        if depth < ctx.vm.runtime_limits.recursion_limit()
                                            && stack_len + 2 + argc + cb.register_count as usize
                                                <= ctx.vm.runtime_limits.stack_size_limit()
                                            && (!cur_is_fast || !fast_frames_full)
                                        {
                                            let is_strict =
                                                cb.flags.get().contains(CodeBlockFlags::STRICT);
                                            let is_lexical = cb.this_mode
                                                == crate::builtins::function::ThisMode::Lexical;
                                            let new_flags = if is_lexical || !is_strict {
                                                CallFrameFlags::empty()
                                            } else {
                                                CallFrameFlags::THIS_VALUE_CACHED
                                            };
                                            let (new_fp, new_rp, new_argc, entry_pc) =
                                                match fused_args {
                                                    FusedGlobalArgs::Zero(_) => {
                                                        push_call_frame_slots(
                                                            &mut ctx.vm.stack.stack,
                                                            JsValue::undefined(),
                                                            result,
                                                            &mut [],
                                                            cb_ptr,
                                                        )
                                                    }
                                                    FusedGlobalArgs::One(a0_r, tm, _) => {
                                                        let mut args = [unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a0_r,
                                                                (tm & 1) != 0,
                                                            )
                                                        }];
                                                        push_call_frame_slots(
                                                            &mut ctx.vm.stack.stack,
                                                            JsValue::undefined(),
                                                            result,
                                                            &mut args,
                                                            cb_ptr,
                                                        )
                                                    }
                                                    FusedGlobalArgs::Two(a0_r, a1_r, tm, _) => {
                                                        let a0 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a0_r,
                                                                (tm & 1) != 0,
                                                            )
                                                        };
                                                        let a1 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a1_r,
                                                                (tm & 2) != 0,
                                                            )
                                                        };
                                                        let mut args = [a0, a1];
                                                        push_call_frame_slots(
                                                            &mut ctx.vm.stack.stack,
                                                            JsValue::undefined(),
                                                            result,
                                                            &mut args,
                                                            cb_ptr,
                                                        )
                                                    }
                                                    FusedGlobalArgs::RegAndInt8(
                                                        a0_r,
                                                        tmp_r,
                                                        imm,
                                                        tm,
                                                        _,
                                                    ) => {
                                                        let a0 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a0_r,
                                                                (tm & 1) != 0,
                                                            )
                                                        };
                                                        let imm_val = JsValue::new(i32::from(imm));
                                                        unsafe {
                                                            write_reg_cold(
                                                                ctx.vm
                                                                    .stack
                                                                    .stack
                                                                    .as_mut_ptr()
                                                                    .add(rp + tmp_r),
                                                                imm_val.clone(),
                                                            );
                                                        }
                                                        let mut args = [a0, imm_val];
                                                        push_call_frame_slots(
                                                            &mut ctx.vm.stack.stack,
                                                            JsValue::undefined(),
                                                            result,
                                                            &mut args,
                                                            cb_ptr,
                                                        )
                                                    }
                                                    FusedGlobalArgs::Three(
                                                        a0_r,
                                                        a1_r,
                                                        a2_r,
                                                        tm,
                                                        _,
                                                    ) => {
                                                        let a0 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a0_r,
                                                                (tm & 1) != 0,
                                                            )
                                                        };
                                                        let a1 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a1_r,
                                                                (tm & 2) != 0,
                                                            )
                                                        };
                                                        let a2 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a2_r,
                                                                (tm & 4) != 0,
                                                            )
                                                        };
                                                        let mut args = [a0, a1, a2];
                                                        push_call_frame_slots(
                                                            &mut ctx.vm.stack.stack,
                                                            JsValue::undefined(),
                                                            result,
                                                            &mut args,
                                                            cb_ptr,
                                                        )
                                                    }
                                                    FusedGlobalArgs::Four(
                                                        a0_r,
                                                        a1_r,
                                                        a2_r,
                                                        a3_r,
                                                        tm,
                                                        _,
                                                    ) => {
                                                        let a0 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a0_r,
                                                                (tm & 1) != 0,
                                                            )
                                                        };
                                                        let a1 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a1_r,
                                                                (tm & 2) != 0,
                                                            )
                                                        };
                                                        let a2 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a2_r,
                                                                (tm & 4) != 0,
                                                            )
                                                        };
                                                        let a3 = unsafe {
                                                            read_or_take_reg(
                                                                &mut ctx.vm.stack.stack,
                                                                rp + a3_r,
                                                                (tm & 8) != 0,
                                                            )
                                                        };
                                                        let mut args = [a0, a1, a2, a3];
                                                        push_call_frame_slots(
                                                            &mut ctx.vm.stack.stack,
                                                            JsValue::undefined(),
                                                            result,
                                                            &mut args,
                                                            cb_ptr,
                                                        )
                                                    }
                                                };
                                            return Some(Some((
                                                new_fp, new_rp, new_argc, entry_pc, next_pc,
                                                new_flags, cb_ptr,
                                            )));
                                        }
                                    }
                                }

                                ctx.vm.stack.stack.push(JsValue::undefined());
                                ctx.vm.stack.stack.push(result);
                                Some(None)
                            }
                            if let Some(entered) = exec_push_global_func_fast(
                                self,
                                code_block_ptr,
                                bind_idx,
                                ic_idx,
                                resolved_global_slot,
                                resolved_global_cb,
                                cur_is_fast,
                                cur_env_ptr,
                                fast_frames.len(),
                                fast_frames.is_full(),
                                bytes_ptr,
                                bytes_len,
                                pc,
                                rp,
                                ic_epoch,
                            ) {
                                if let Some((
                                    new_fp,
                                    new_rp,
                                    argc,
                                    entry_pc,
                                    next_pc,
                                    new_flags,
                                    cb_ptr,
                                )) = entered
                                {
                                    safepoint!(safepoint_ticks);
                                    let allow_tail =
                                        cur_is_fast && !flags.contains(CallFrameFlags::CONSTRUCT);
                                    let callee_ret_dst = peek_ret_dst_tail!(
                                        bytes_ptr, bytes_len, next_pc, allow_tail
                                    );
                                    if cur_is_fast {
                                        unsafe {
                                            fast_frames.push_unchecked(FastFrame {
                                                fp: fp as u32,
                                                this_slot: this_slot as u32,
                                                rp: rp as u32,
                                                arg_count: arg_count as u32,
                                                pc: next_pc as u32,
                                                ret_dst,
                                                loop_iteration_count: loop_iter,
                                                code_block: code_block_ptr,
                                                func_bits: cur_func_bits,
                                                env_ptr: cur_env_ptr,
                                                flags,
                                            });
                                        }
                                    } else {
                                        let caller =
                                            unsafe { self.vm.frames.last_mut().unwrap_unchecked() };
                                        caller.pc = next_pc as u32;
                                        caller.loop_iteration_count = loop_iter;
                                        cur_is_fast = true;
                                    }
                                    if !self.vm.return_value.is_undefined() {
                                        unsafe {
                                            write_reg_cold(
                                                &raw mut self.vm.return_value,
                                                JsValue::undefined(),
                                            );
                                        }
                                    }
                                    fp = new_fp;
                                    this_slot = new_fp;
                                    rp = new_rp;
                                    arg_count = argc;
                                    pc = entry_pc;
                                    ret_dst = callee_ret_dst;
                                    loop_iter = 0;
                                    flags = new_flags;
                                    code_block_ptr = cb_ptr;
                                    cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                                    cur_env_ptr = std::ptr::null();
                                    let bytes = unsafe { &(*cb_ptr).bytecode.bytes };
                                    bytes_ptr = bytes.as_ptr();
                                    bytes_len = bytes.len();
                                } else {
                                    pc += 9;
                                }
                                continue;
                            }
                        }
                        Opcode::PropArith => {
                            let kind = unsafe { *bytes_ptr.add(pc + 1) };
                            let ic1_idx = read_u32!(bytes_ptr, pc + 10) as usize;
                            let stack = &mut self.vm.stack.stack;
                            if kind <= opcode::PropArith::KIND_MUL_PROPS {
                                let dst = read_u32!(bytes_ptr, pc + 2) as usize;
                                let obj1_r = read_u32!(bytes_ptr, pc + 6) as usize;
                                let obj2_r = read_u32!(bytes_ptr, pc + 14) as usize;
                                let ic2_idx = read_u32!(bytes_ptr, pc + 18) as usize;
                                let (o1_val, o2_val) = unsafe {
                                    (
                                        stack.get_unchecked(rp + obj1_r),
                                        stack.get_unchecked(rp + obj2_r),
                                    )
                                };
                                if let (Some(o1_ref), Some(o2_ref)) =
                                    (o1_val.as_object_borrowed(), o2_val.as_object_borrowed())
                                {
                                    let ic1 =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic1_idx) };
                                    let ic2 =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic2_idx) };
                                    let o1 = unsafe { o1_ref.as_ref_fast() };
                                    let o2 = unsafe { o2_ref.as_ref_fast() };
                                    if let Some(s1) = ic1
                                        .lookup_own_data_slot(o1.shape().to_addr_usize(), ic_epoch)
                                        && let Some(s2) = ic2.lookup_own_data_slot(
                                            o2.shape().to_addr_usize(),
                                            ic_epoch,
                                        )
                                    {
                                        let v1 =
                                            unsafe { o1.properties().storage.get_unchecked(s1) };
                                        let v2 =
                                            unsafe { o2.properties().storage.get_unchecked(s2) };
                                        let res_opt = if let (Some(f1), Some(f2)) =
                                            (v1.as_float64_raw(), v2.as_float64_raw())
                                        {
                                            Some(JsValue::new(match kind {
                                                0 => f1 - f2,
                                                1 => f1 + f2,
                                                _ => f1 * f2,
                                            }))
                                        } else {
                                            match kind {
                                                0 => v1.sub_fast(v2),
                                                1 => v1.add_fast(v2),
                                                _ => v1.mul_fast(v2),
                                            }
                                        };
                                        if let Some(res) = res_opt {
                                            drop(o1_ref);
                                            drop(o2_ref);
                                            unsafe {
                                                write_reg_cold(
                                                    stack.as_mut_ptr().add(rp + dst),
                                                    res,
                                                );
                                            }
                                            pc += 30;
                                            continue;
                                        }
                                    }
                                }
                            } else if kind == opcode::PropArith::KIND_STRICT_EQ_PROPS
                                || kind == opcode::PropArith::KIND_STRICT_NE_PROPS
                            {
                                let dst = read_u32!(bytes_ptr, pc + 2) as usize;
                                let obj1_r = read_u32!(bytes_ptr, pc + 6) as usize;
                                let obj2_r = read_u32!(bytes_ptr, pc + 14) as usize;
                                let ic2_idx = read_u32!(bytes_ptr, pc + 18) as usize;
                                let (o1_val, o2_val) = unsafe {
                                    (
                                        stack.get_unchecked(rp + obj1_r),
                                        stack.get_unchecked(rp + obj2_r),
                                    )
                                };
                                if let (Some(o1_ref), Some(o2_ref)) =
                                    (o1_val.as_object_borrowed(), o2_val.as_object_borrowed())
                                {
                                    let ic1 =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic1_idx) };
                                    let ic2 =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic2_idx) };
                                    let o1 = unsafe { o1_ref.as_ref_fast() };
                                    let o2 = unsafe { o2_ref.as_ref_fast() };
                                    if let Some(s1) = ic1
                                        .lookup_own_data_slot(o1.shape().to_addr_usize(), ic_epoch)
                                        && let Some(s2) = ic2.lookup_own_data_slot(
                                            o2.shape().to_addr_usize(),
                                            ic_epoch,
                                        )
                                    {
                                        let v1 =
                                            unsafe { o1.properties().storage.get_unchecked(s1) };
                                        let v2 =
                                            unsafe { o2.properties().storage.get_unchecked(s2) };
                                        let eq = v1.strict_equals(v2);
                                        let res = if kind == opcode::PropArith::KIND_STRICT_EQ_PROPS
                                        {
                                            eq
                                        } else {
                                            !eq
                                        };
                                        drop(o1_ref);
                                        drop(o2_ref);
                                        unsafe {
                                            write_reg_cold(
                                                stack.as_mut_ptr().add(rp + dst),
                                                JsValue::new(res),
                                            );
                                        }
                                        let next_pc = pc + 30;
                                        if next_pc + 9 <= bytes_len {
                                            let next_op = unsafe { *bytes_ptr.add(next_pc) };
                                            if (next_op == Opcode::JumpIfFalse as u8
                                                || next_op == Opcode::JumpIfTrue as u8)
                                                && read_u32!(bytes_ptr, next_pc + 5) as usize == dst
                                            {
                                                let take = if next_op == Opcode::JumpIfFalse as u8 {
                                                    !res
                                                } else {
                                                    res
                                                };
                                                pc = if take {
                                                    read_u32!(bytes_ptr, next_pc + 1) as usize
                                                } else {
                                                    next_pc + 9
                                                };
                                                continue;
                                            }
                                        }
                                        pc = next_pc;
                                        continue;
                                    }
                                }
                            } else if kind <= opcode::PropArith::KIND_SUB_PROP {
                                let obj1_r = read_u32!(bytes_ptr, pc + 6) as usize;
                                let a_r = read_u32!(bytes_ptr, pc + 22) as usize;
                                let stack_ptr = stack.as_ptr();
                                if let Some(af) =
                                    unsafe { (&*stack_ptr.add(rp + a_r)).as_float64_raw() }
                                {
                                    let delta_opt = if kind >= opcode::PropArith::KIND_ADD_PROP {
                                        Some(af)
                                    } else {
                                        let obj2_r = read_u32!(bytes_ptr, pc + 14) as usize;
                                        let ic2_idx = read_u32!(bytes_ptr, pc + 18) as usize;
                                        if let Some(o2_ref) = unsafe {
                                            (&*stack_ptr.add(rp + obj2_r)).as_object_borrowed()
                                        } {
                                            let ic2 = unsafe {
                                                (&(*code_block_ptr).ic).get_unchecked(ic2_idx)
                                            };
                                            let o2 = unsafe { o2_ref.as_ref_fast() };
                                            if let Some(s2) = ic2.lookup_own_data_slot(
                                                o2.shape().to_addr_usize(),
                                                ic_epoch,
                                            ) && let Some(v2f) =
                                                unsafe { o2.properties().storage.get_unchecked(s2) }
                                                    .as_float64_raw()
                                            {
                                                let p1 = af * v2f;
                                                if kind <= opcode::PropArith::KIND_SUB_MUL1_PROP {
                                                    Some(p1)
                                                } else {
                                                    let b_r =
                                                        read_u32!(bytes_ptr, pc + 26) as usize;
                                                    unsafe {
                                                        (&*stack_ptr.add(rp + b_r)).as_float64_raw()
                                                    }
                                                    .map(|bf| p1 * bf)
                                                }
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(delta) = delta_opt
                                        && let Some(o1_ref) = unsafe {
                                            (&*stack_ptr.add(rp + obj1_r)).as_object_borrowed()
                                        }
                                    {
                                        let ic1 = unsafe {
                                            (&(*code_block_ptr).ic).get_unchecked(ic1_idx)
                                        };
                                        let o1_mut = unsafe { o1_ref.as_mut_fast() };
                                        if let Some(s1) = ic1.lookup_own_writable_slot(
                                            o1_mut.shape().to_addr_usize(),
                                            ic_epoch,
                                        ) && !o1_mut.is_prototype.get()
                                        {
                                            let slot_mut = unsafe {
                                                o1_mut.properties.storage.get_unchecked_mut(s1)
                                            };
                                            if let Some(old_f) = slot_mut.as_float64_raw() {
                                                let new_f = if (kind & 1) != 0 {
                                                    old_f + delta
                                                } else {
                                                    old_f - delta
                                                };
                                                let old_val = std::mem::replace(
                                                    slot_mut,
                                                    JsValue::new(new_f),
                                                );
                                                std::mem::forget(old_val);
                                                pc += 30;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            } else if kind == opcode::PropArith::KIND_THIS_PROP_BY_VAL
                                && flags.contains(CallFrameFlags::THIS_VALUE_CACHED)
                            {
                                let dst = read_u32!(bytes_ptr, pc + 2) as usize;
                                let a_r = read_u32!(bytes_ptr, pc + 22) as usize;
                                if let Some(idx_i32) =
                                    unsafe { stack.get_unchecked(rp + a_r).as_integer32_raw() }
                                    && idx_i32 >= 0
                                    && let Some(this_ref) = unsafe {
                                        stack.get_unchecked(this_slot).as_object_borrowed()
                                    }
                                {
                                    let ic1 =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic1_idx) };
                                    let this_obj = unsafe { this_ref.as_ref_fast() };
                                    if let Some(s1) = ic1.lookup_own_data_slot(
                                        this_obj.shape().to_addr_usize(),
                                        ic_epoch,
                                    ) && let Some(arr_ref) = unsafe {
                                        this_obj
                                            .properties()
                                            .storage
                                            .get_unchecked(s1)
                                            .as_object_borrowed()
                                    } && arr_ref.is_array()
                                    {
                                        let arr_obj = unsafe { arr_ref.as_ref_fast() };
                                        let elem_opt = arr_obj
                                            .properties()
                                            .get_fast_indexed_property(idx_i32 as u32, false);
                                        if let Some(elem) = elem_opt {
                                            drop(arr_ref);
                                            drop(this_ref);
                                            unsafe {
                                                write_reg_cold(
                                                    stack.as_mut_ptr().add(rp + dst),
                                                    elem,
                                                );
                                            }
                                            pc += 30;
                                            continue;
                                        }
                                    }
                                }
                            } else if kind >= opcode::PropArith::KIND_GET_ARGUMENTS_LENGTH {
                                let dst = read_u32!(bytes_ptr, pc + 2) as usize;
                                if kind == opcode::PropArith::KIND_GET_ARGUMENTS_LENGTH {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                            JsValue::new(arg_count as i32),
                                        );
                                    }
                                    pc += 30;
                                    continue;
                                } else if kind == opcode::PropArith::KIND_GET_ARGUMENT_BY_VAL {
                                    let a_r = read_u32!(bytes_ptr, pc + 22) as usize;
                                    let idx_val =
                                        unsafe { self.vm.stack.stack.get_unchecked(rp + a_r) };
                                    if let Some(i) = idx_val.as_i32()
                                        && i >= 0
                                        && (i as usize) < arg_count
                                    {
                                        let v = unsafe {
                                            self.vm
                                                .stack
                                                .stack
                                                .get_unchecked(fp + 2 + i as usize)
                                                .clone()
                                        };
                                        unsafe {
                                            write_reg_cold(
                                                self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                v,
                                            );
                                        }
                                        pc += 30;
                                        continue;
                                    }
                                }
                            } else if kind >= opcode::PropArith::KIND_CALL_GLOBAL_SUMSQ3 {
                                #[inline(never)]
                                #[allow(clippy::too_many_arguments)]
                                fn exec_prop_arith_global_f64_1(
                                    ctx: &mut Context,
                                    code_block_ptr: *const CodeBlock,
                                    bytes_ptr: *const u8,
                                    pc: usize,
                                    rp: usize,
                                    kind: u8,
                                    ic1_idx: usize,
                                    ic_epoch: u64,
                                    caller_realm_addr: usize,
                                    cur_is_fast: bool,
                                    cur_env_ptr: *const EnvironmentStack,
                                ) -> bool {
                                    let frame = ctx.vm.frame();
                                    let global_env = frame.realm.environment();
                                    if !fast_env_is_clean(
                                        cur_is_fast,
                                        cur_env_ptr,
                                        frame,
                                        global_env,
                                    ) {
                                        return false;
                                    }
                                    let bind_idx = read_u32!(bytes_ptr, pc + 26) as usize;
                                    if !unsafe {
                                        (&(*code_block_ptr).bindings).get_unchecked(bind_idx)
                                    }
                                    .is_global()
                                    {
                                        return false;
                                    }
                                    let ic1 =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic1_idx) };
                                    if !ic1.is_absent_from_global_lexical(&frame.realm) {
                                        return false;
                                    }
                                    let ic2_idx = read_u32!(bytes_ptr, pc + 18) as usize;
                                    let ic2 =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic2_idx) };
                                    let global_obj = frame.realm.global_object();
                                    let f_opt = {
                                        let g_borrowed = unsafe { global_obj.as_ref_fast() };
                                        ic1.lookup_own_data_slot(
                                            g_borrowed.shape().to_addr_usize(),
                                            ic_epoch,
                                        )
                                        .and_then(|gs| {
                                            let target = unsafe {
                                                g_borrowed.properties().storage.get_unchecked(gs)
                                            };
                                            let t_ref = target.as_object_borrowed()?;
                                            let t_obj = unsafe { t_ref.as_ref_fast() };
                                            let ps = ic2.lookup_own_data_slot(
                                                t_obj.shape().to_addr_usize(),
                                                ic_epoch,
                                            )?;
                                            let fn_val = unsafe {
                                                t_obj.properties().storage.get_unchecked(ps)
                                            };
                                            match extract_fast_native(fn_val, caller_realm_addr)? {
                                                crate::native_function::FastNativeDispatch::F64_1(
                                                    f,
                                                ) => Some(f),
                                                _ => None,
                                            }
                                        })
                                    };
                                    let Some(f) = f_opt else {
                                        return false;
                                    };
                                    let dst = read_u32!(bytes_ptr, pc + 2) as usize;
                                    let a_r = read_u32!(bytes_ptr, pc + 22) as usize;
                                    let stack = &mut ctx.vm.stack.stack;
                                    let arg_f =
                                        if kind == opcode::PropArith::KIND_CALL_GLOBAL_SUMSQ3 {
                                            let x_r = read_u32!(bytes_ptr, pc + 6) as usize;
                                            let y_r = read_u32!(bytes_ptr, pc + 14) as usize;
                                            let Some(xf) = (unsafe {
                                                stack.get_unchecked(rp + x_r).as_float64_raw()
                                            }) else {
                                                return false;
                                            };
                                            let Some(yf) = (unsafe {
                                                stack.get_unchecked(rp + y_r).as_float64_raw()
                                            }) else {
                                                return false;
                                            };
                                            let Some(zf) = (unsafe {
                                                stack.get_unchecked(rp + a_r).as_float64_raw()
                                            }) else {
                                                return false;
                                            };
                                            (xf * xf + yf * yf) + zf * zf
                                        } else {
                                            let Some(af) = (unsafe {
                                                stack.get_unchecked(rp + a_r).as_number_cheap()
                                            }) else {
                                                return false;
                                            };
                                            af
                                        };
                                    unsafe {
                                        write_reg_cold(
                                            stack.as_mut_ptr().add(rp + dst),
                                            JsValue::new(f(arg_f)),
                                        );
                                    }
                                    true
                                }
                                if exec_prop_arith_global_f64_1(
                                    self,
                                    code_block_ptr,
                                    bytes_ptr,
                                    pc,
                                    rp,
                                    kind,
                                    ic1_idx,
                                    ic_epoch,
                                    caller_realm_addr,
                                    cur_is_fast,
                                    cur_env_ptr,
                                ) {
                                    pc += 30;
                                    continue;
                                }
                            }
                        }
                        Opcode::GetThisProperty2 => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED)
                                && let Some(obj_ref) = unsafe {
                                    self.vm
                                        .stack
                                        .stack
                                        .get_unchecked(this_slot)
                                        .as_object_borrowed()
                                }
                            {
                                let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                                let ic1_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                                let ic2_idx = read_u32!(bytes_ptr, pc + 9) as usize;
                                let ic1 = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic1_idx) };
                                let ic2 = unsafe { (&(*code_block_ptr).ic).get_unchecked(ic2_idx) };
                                let res_opt = {
                                    let obj = unsafe { obj_ref.as_ref_fast() };
                                    ic1.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                                        .and_then(|s1| {
                                            unsafe { obj.properties().storage.get_unchecked(s1) }
                                                .as_object_borrowed()
                                        })
                                        .and_then(|mid| {
                                            let m_obj = unsafe { mid.as_ref_fast() };
                                            let s2 = ic2.lookup_own_data_slot(
                                                m_obj.shape().to_addr_usize(),
                                                ic_epoch,
                                            )?;
                                            Some(unsafe {
                                                m_obj.properties().storage.get_unchecked(s2).clone()
                                            })
                                        })
                                };
                                if let Some(result) = res_opt {
                                    if pc + 22 <= bytes_len
                                        && unsafe { *bytes_ptr.add(pc + 13) }
                                            == Opcode::SetThisPropertyByNameTake as u8
                                        && read_u32!(bytes_ptr, pc + 14) as usize == dst
                                    {
                                        let set_ic_idx = read_u32!(bytes_ptr, pc + 18) as usize;
                                        let set_ic = unsafe {
                                            (&(*code_block_ptr).ic).get_unchecked(set_ic_idx)
                                        };
                                        let obj = unsafe { obj_ref.as_mut_fast() };
                                        if !obj.is_prototype.get()
                                            && let Some(s) = set_ic.lookup_own_writable_slot(
                                                obj.shape().to_addr_usize(),
                                                ic_epoch,
                                            )
                                        {
                                            let old = unsafe {
                                                std::mem::replace(
                                                    obj.properties.storage.get_unchecked_mut(s),
                                                    result,
                                                )
                                            };
                                            drop(obj_ref);
                                            if old.is_pointer() {
                                                if boa_gc::finalizer_safe() {
                                                    unsafe {
                                                        old.drop_pointer_when_finalizer_safe()
                                                    };
                                                } else {
                                                    drop_js_value_cold(old);
                                                }
                                            } else {
                                                std::mem::forget(old);
                                            }
                                            pc += 22;
                                            continue;
                                        }
                                        drop(obj_ref);
                                        unsafe {
                                            write_reg_cold(
                                                self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                result,
                                            );
                                        }
                                        pc += 13;
                                        continue;
                                    }
                                    drop(obj_ref);
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                            result,
                                        );
                                    }
                                    pc += 13;
                                    continue;
                                }
                            }
                        }
                        Opcode::CallThisMethod0 => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                {
                                    direct_req_val.write(DirectCallReq {
                                        borrow_slot: this_slot,
                                        mid_bits: crate::value::RawJsValueBits::EMPTY,
                                        ic_idx: read_u32!(bytes_ptr, pc + 5) as usize,
                                        dst_raw: read_u32!(bytes_ptr, pc + 1),
                                        next_pc: pc + 9,
                                        argc: 0,
                                        arg0_idx: 0,
                                        arg1_idx: 0,
                                        is_call_method1: false,
                                        take_arg0: false,
                                    });
                                    direct_req_ready = true;
                                }
                            }
                        }
                        Opcode::CallThisMethod1 | Opcode::CallThisMethod1Take => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                {
                                    direct_req_val.write(DirectCallReq {
                                        borrow_slot: this_slot,
                                        mid_bits: crate::value::RawJsValueBits::EMPTY,
                                        ic_idx: read_u32!(bytes_ptr, pc + 5) as usize,
                                        dst_raw: read_u32!(bytes_ptr, pc + 1),
                                        next_pc: pc + 13,
                                        argc: 1,
                                        arg0_idx: rp + read_u32!(bytes_ptr, pc + 9) as usize,
                                        arg1_idx: 0,
                                        is_call_method1: false,
                                        take_arg0: byte == Opcode::CallThisMethod1Take as u8,
                                    });
                                    direct_req_ready = true;
                                }
                            }
                        }
                        Opcode::CallThisMethod2 => {
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                                {
                                    direct_req_val.write(DirectCallReq {
                                        borrow_slot: this_slot,
                                        mid_bits: crate::value::RawJsValueBits::EMPTY,
                                        ic_idx: read_u32!(bytes_ptr, pc + 5) as usize,
                                        dst_raw: read_u32!(bytes_ptr, pc + 1),
                                        next_pc: pc + 17,
                                        argc: 2,
                                        arg0_idx: rp + read_u32!(bytes_ptr, pc + 9) as usize,
                                        arg1_idx: rp + read_u32!(bytes_ptr, pc + 13) as usize,
                                        is_call_method1: false,
                                        take_arg0: false,
                                    });
                                    direct_req_ready = true;
                                }
                            }
                        }
                        Opcode::CallThisPropMethod0 => {
                            #[cfg(not(feature = "jsvalue-enum"))]
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED)
                                && let Some(obj_ref) = unsafe {
                                    self.vm
                                        .stack
                                        .stack
                                        .get_unchecked(this_slot)
                                        .as_object_borrowed()
                                }
                            {
                                let prop_ic_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                                let p_ic =
                                    unsafe { (&(*code_block_ptr).ic).get_unchecked(prop_ic_idx) };
                                let obj = unsafe { obj_ref.as_ref_fast() };
                                if let Some(s) =
                                    p_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                                {
                                    let v = unsafe { obj.properties().storage.get_unchecked(s) };
                                    if v.is_object() {
                                        direct_req_val.write(DirectCallReq {
                                            borrow_slot: usize::MAX,
                                            mid_bits: v.to_raw_bits(),
                                            ic_idx: read_u32!(bytes_ptr, pc + 9) as usize,
                                            dst_raw: read_u32!(bytes_ptr, pc + 1),
                                            next_pc: pc + 13,
                                            argc: 0,
                                            arg0_idx: 0,
                                            arg1_idx: 0,
                                            is_call_method1: false,
                                            take_arg0: false,
                                        });
                                        direct_req_ready = true;
                                    }
                                }
                            }
                        }
                        Opcode::CallThisPropMethod1 | Opcode::CallThisPropMethod1Take => {
                            #[cfg(not(feature = "jsvalue-enum"))]
                            if flags.contains(CallFrameFlags::THIS_VALUE_CACHED)
                                && let Some(obj_ref) = unsafe {
                                    self.vm
                                        .stack
                                        .stack
                                        .get_unchecked(this_slot)
                                        .as_object_borrowed()
                                }
                            {
                                let prop_ic_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                                let p_ic =
                                    unsafe { (&(*code_block_ptr).ic).get_unchecked(prop_ic_idx) };
                                let obj = unsafe { obj_ref.as_ref_fast() };
                                if let Some(s) =
                                    p_ic.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)
                                {
                                    let v = unsafe { obj.properties().storage.get_unchecked(s) };
                                    if v.is_object() {
                                        direct_req_val.write(DirectCallReq {
                                            borrow_slot: usize::MAX,
                                            mid_bits: v.to_raw_bits(),
                                            ic_idx: read_u32!(bytes_ptr, pc + 9) as usize,
                                            dst_raw: read_u32!(bytes_ptr, pc + 1),
                                            next_pc: pc + 17,
                                            argc: 1,
                                            arg0_idx: rp + read_u32!(bytes_ptr, pc + 13) as usize,
                                            arg1_idx: 0,
                                            is_call_method1: false,
                                            take_arg0: byte
                                                == Opcode::CallThisPropMethod1Take as u8,
                                        });
                                        direct_req_ready = true;
                                    }
                                }
                            }
                        }
                        Opcode::CallMethod0 => {
                            direct_req_val.write(DirectCallReq {
                                borrow_slot: rp + read_u32!(bytes_ptr, pc + 5) as usize,
                                mid_bits: crate::value::RawJsValueBits::EMPTY,
                                ic_idx: read_u32!(bytes_ptr, pc + 9) as usize,
                                dst_raw: read_u32!(bytes_ptr, pc + 1),
                                next_pc: pc + 13,
                                argc: 0,
                                arg0_idx: 0,
                                arg1_idx: 0,
                                is_call_method1: false,
                                take_arg0: false,
                            });
                            direct_req_ready = true;
                        }
                        Opcode::CallMethod2 => {
                            direct_req_val.write(DirectCallReq {
                                borrow_slot: rp + read_u32!(bytes_ptr, pc + 5) as usize,
                                mid_bits: crate::value::RawJsValueBits::EMPTY,
                                ic_idx: read_u32!(bytes_ptr, pc + 9) as usize,
                                dst_raw: read_u32!(bytes_ptr, pc + 1),
                                next_pc: pc + 21,
                                argc: 2,
                                arg0_idx: rp + read_u32!(bytes_ptr, pc + 13) as usize,
                                arg1_idx: rp + read_u32!(bytes_ptr, pc + 17) as usize,
                                is_call_method1: false,
                                take_arg0: false,
                            });
                            direct_req_ready = true;
                        }
                        Opcode::CallMethod1 | Opcode::CallMethod1Take => {
                            direct_req_val.write(DirectCallReq {
                                borrow_slot: rp + read_u32!(bytes_ptr, pc + 5) as usize,
                                mid_bits: crate::value::RawJsValueBits::EMPTY,
                                ic_idx: read_u32!(bytes_ptr, pc + 9) as usize,
                                dst_raw: read_u32!(bytes_ptr, pc + 1),
                                next_pc: pc + 17,
                                argc: 1,
                                arg0_idx: rp + read_u32!(bytes_ptr, pc + 13) as usize,
                                arg1_idx: 0,
                                is_call_method1: true,
                                take_arg0: byte == Opcode::CallMethod1Take as u8,
                            });
                            direct_req_ready = true;
                        }
                        Opcode::GetPropertyByValue | Opcode::GetPropertyByValuePush => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let key_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let obj_r = read_u32!(bytes_ptr, pc + 13) as usize;
                            if let Some(idx_i32) =
                                unsafe { self.vm.stack.stack.get_unchecked(rp + key_r).as_i32() }
                                && idx_i32 >= 0
                            {
                                let idx = idx_i32 as u32;
                                let fast_val = {
                                    let base_ref =
                                        unsafe { self.vm.stack.stack.get_unchecked(rp + obj_r) };
                                    if let Some(obj_ref) = base_ref.as_object_borrowed() {
                                        if obj_ref.is_array() {
                                            let borrowed = unsafe { obj_ref.as_ref_fast() };
                                            match borrowed
                                                .properties()
                                                .get_fast_indexed_property(idx, false)
                                            {
                                                Some(v) => Some(v),
                                                None => {
                                                    let default_array_shape = self
                                                        .vm
                                                        .frame()
                                                        .realm
                                                        .intrinsics()
                                                        .templates()
                                                        .array()
                                                        .shape()
                                                        .to_addr_usize();
                                                    if borrowed.shape().to_addr_usize()
                                                        == default_array_shape
                                                        && crate::builtins::Array::array_proto_chain_has_no_indices(self)
                                                    {
                                                        borrowed
                                                            .properties()
                                                            .get_fast_indexed_property(idx, true)
                                                    } else {
                                                        None
                                                    }
                                                }
                                            }
                                        } else if obj_ref.is_typed_array() {
                                            // SAFETY: `is_typed_array()` checks the exact TypedArray vtable.
                                            let ta_obj = unsafe {
                                                obj_ref.downcast_ref_fast::<
                                                    crate::builtins::typed_array::TypedArray,
                                                >()
                                            };
                                            Some(ta_obj.data().get_element_fast_u32(idx))
                                        } else if std::ptr::fn_addr_eq(
                                            obj_ref.vtable().__get__,
                                            crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                                .__get__,
                                        ) {
                                            let borrowed = unsafe { obj_ref.as_ref_fast() };
                                            let obj_proto = self
                                                .vm
                                                .frame()
                                                .realm
                                                .intrinsics()
                                                .constructors()
                                                .object()
                                                .prototype_ref();
                                            let proto_no_indices = borrowed
                                                .shape()
                                                .with_prototype(|p| match p {
                                                    None => true,
                                                    Some(p) => {
                                                        JsObject::equals(p, obj_proto)
                                                            && crate::builtins::Array::array_proto_chain_has_no_indices(self)
                                                    }
                                                });
                                            borrowed
                                                .properties()
                                                .get_fast_indexed_property(idx, proto_no_indices)
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                };
                                if let Some(element) = fast_val {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                            element,
                                        );
                                    }
                                    pc += 17;
                                    continue;
                                }
                            } else if let Some(s) =
                                unsafe { self.vm.stack.stack.get_unchecked(rp + key_r).as_string() }
                                && let Some(obj_ref) = unsafe {
                                    self.vm
                                        .stack
                                        .stack
                                        .get_unchecked(rp + obj_r)
                                        .as_object_borrowed()
                                }
                                && std::ptr::fn_addr_eq(
                                    obj_ref.vtable().__get__,
                                    crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                        .__get__,
                                )
                            {
                                let fast_val = {
                                    let borrowed = obj_ref.borrow();
                                    let shape = borrowed.shape();
                                    let shape_addr = shape.to_addr_usize();
                                    #[cfg(not(feature = "jsvalue-enum"))]
                                    let cache_hit = {
                                        let key_bits = unsafe {
                                            self.vm
                                                .stack
                                                .stack
                                                .get_unchecked(rp + key_r)
                                                .to_raw_bits()
                                        };
                                        let c = self.vm.prop_key_cache.get();
                                        if c.shape_addr == shape_addr
                                            && c.key_bits == key_bits
                                            && c.epoch == ic_epoch
                                            && c.slot_index != u32::MAX
                                            && !c.attrs.is_accessor_descriptor()
                                        {
                                            Some(unsafe {
                                                borrowed
                                                    .properties()
                                                    .storage
                                                    .get_unchecked(c.slot_index as usize)
                                                    .clone()
                                            })
                                        } else {
                                            None
                                        }
                                    };
                                    #[cfg(feature = "jsvalue-enum")]
                                    let cache_hit: Option<
                                        JsValue,
                                    > = None;
                                    if cache_hit.is_some() {
                                        cache_hit
                                    } else if let Some(idx) =
                                        crate::builtins::OrdinaryObject::parse_array_index_str(&s)
                                    {
                                        borrowed.properties().get_fast_indexed_property(idx, false)
                                    } else {
                                        shape
                                            .lookup(&crate::property::PropertyKey::String(
                                                s.clone(),
                                            ))
                                            .and_then(|slot| {
                                                #[cfg(not(feature = "jsvalue-enum"))]
                                                self.vm.prop_key_cache.set(
                                                    PropKeyCacheEntry {
                                                        epoch: ic_epoch,
                                                        shape_addr,
                                                        key_bits: unsafe {
                                                            self.vm
                                                                .stack
                                                                .stack
                                                                .get_unchecked(rp + key_r)
                                                                .to_raw_bits()
                                                        },
                                                        slot_index: slot.index,
                                                        attrs: slot.attributes,
                                                        clean_for_hop: false,
                                                    },
                                                    s.clone(),
                                                );
                                                (!slot.attributes.is_accessor_descriptor()).then(
                                                    || {
                                                        borrowed.properties().storage
                                                            [slot.index as usize]
                                                            .clone()
                                                    },
                                                )
                                            })
                                    }
                                };
                                if let Some(val) = fast_val {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                            val,
                                        );
                                    }
                                    pc += 17;
                                    continue;
                                }
                            }
                        }
                        Opcode::IncGetByVal => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let key_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let obj_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            if let Some(k) =
                                unsafe { self.vm.stack.stack.get_unchecked(rp + key_r).as_i32() }
                                && k >= -1
                                && k < i32::MAX
                            {
                                let next = k + 1;
                                let idx = next as u32;
                                let fast_val = {
                                    let base_ref =
                                        unsafe { self.vm.stack.stack.get_unchecked(rp + obj_r) };
                                    if let Some(obj_ref) = base_ref.as_object_borrowed() {
                                        if obj_ref.is_array() {
                                            let borrowed = obj_ref.borrow();
                                            borrowed
                                                .properties()
                                                .get_fast_indexed_property(idx, false)
                                        } else if obj_ref.is_typed_array() {
                                            // SAFETY: `is_typed_array()` checks the exact TypedArray vtable.
                                            let ta_obj = unsafe {
                                                obj_ref.downcast_ref_fast::<
                                                    crate::builtins::typed_array::TypedArray,
                                                >()
                                            };
                                            Some(ta_obj.data().get_element_fast_u32(idx))
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                };
                                if let Some(element) = fast_val {
                                    unsafe {
                                        // SAFETY: `key_r` was verified to hold an `i32` (non-pointer).
                                        std::ptr::write(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + key_r),
                                            JsValue::new(next),
                                        );
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                            element,
                                        );
                                    }
                                    pc += 13;
                                    continue;
                                }
                            }
                        }
                        Opcode::GetByValImm => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let key_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let obj_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let offset =
                                unsafe { bytes_ptr.add(pc + 13).cast::<i32>().read_unaligned() };
                            let is_sub = unsafe { *bytes_ptr.add(pc + 17) };
                            if let Some(k) =
                                unsafe { self.vm.stack.stack.get_unchecked(rp + key_r).as_i32() }
                                && let Some(idx_i32) = if is_sub != 0 {
                                    k.checked_sub(offset)
                                } else {
                                    k.checked_add(offset)
                                }
                                && idx_i32 >= 0
                            {
                                let idx = idx_i32 as u32;
                                let fast_val = {
                                    let base_ref =
                                        unsafe { self.vm.stack.stack.get_unchecked(rp + obj_r) };
                                    if let Some(obj_ref) = base_ref.as_object_borrowed() {
                                        if obj_ref.is_array() {
                                            let borrowed = unsafe { obj_ref.as_ref_fast() };
                                            match borrowed
                                                .properties()
                                                .get_fast_indexed_property(idx, false)
                                            {
                                                Some(v) => Some(v),
                                                None => {
                                                    let default_array_shape = self
                                                        .vm
                                                        .frame()
                                                        .realm
                                                        .intrinsics()
                                                        .templates()
                                                        .array()
                                                        .shape()
                                                        .to_addr_usize();
                                                    if borrowed.shape().to_addr_usize()
                                                        == default_array_shape
                                                        && crate::builtins::Array::array_proto_chain_has_no_indices(self)
                                                    {
                                                        borrowed
                                                            .properties()
                                                            .get_fast_indexed_property(idx, true)
                                                    } else {
                                                        None
                                                    }
                                                }
                                            }
                                        } else if obj_ref.is_typed_array() {
                                            // SAFETY: `is_typed_array()` checks the exact TypedArray vtable.
                                            let ta_obj = unsafe {
                                                obj_ref.downcast_ref_fast::<
                                                    crate::builtins::typed_array::TypedArray,
                                                >()
                                            };
                                            Some(ta_obj.data().get_element_fast_u32(idx))
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                };
                                if let Some(element) = fast_val {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                            element,
                                        );
                                    }
                                    pc += 18;
                                    continue;
                                }
                            }
                        }
                        Opcode::SetPropertyByValue => {
                            let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let key_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let recv_r = read_u32!(bytes_ptr, pc + 9) as usize;
                            let obj_r = read_u32!(bytes_ptr, pc + 13) as usize;
                            let stack = &self.vm.stack.stack;
                            if let Some(idx_i32) =
                                unsafe { stack.get_unchecked(rp + key_r).as_i32() }
                                && idx_i32 >= 0
                            {
                                let idx = idx_i32 as u32;
                                let obj_val = unsafe { stack.get_unchecked(rp + obj_r) };
                                if let Some(obj_ref) = obj_val.as_object_borrowed() {
                                    let same_receiver = obj_r == recv_r
                                        || unsafe { stack.get_unchecked(rp + recv_r) }
                                            .as_object_borrowed()
                                            .is_some_and(|r| JsObject::equals(&obj_ref, &r));
                                    if same_receiver {
                                        let val_ref = unsafe { stack.get_unchecked(rp + val_r) };
                                        if obj_ref.is_array() {
                                            let mut borrowed = obj_ref.borrow_mut();
                                            let was_proto = borrowed.is_prototype.get();
                                            if borrowed.extensible
                                                && borrowed
                                                    .properties_mut()
                                                    .set_dense_property(idx, val_ref)
                                            {
                                                if was_proto {
                                                    ic_epoch = boa_gc::collection_epoch();
                                                }
                                                pc += 17;
                                                continue;
                                            }
                                            if !was_proto
                                                && borrowed.extensible
                                                && borrowed
                                                    .properties()
                                                    .indexed_properties
                                                    .dense_len()
                                                    == Some(idx as usize)
                                            {
                                                let default_array_shape = self
                                                    .vm
                                                    .frame()
                                                    .realm
                                                    .intrinsics()
                                                    .templates()
                                                    .array()
                                                    .shape()
                                                    .to_addr_usize();
                                                if borrowed.shape().to_addr_usize()
                                                    == default_array_shape
                                                    && crate::builtins::Array::array_proto_chain_has_no_indices(self)
                                                {
                                                    let props = borrowed.properties_mut();
                                                    if let Some(cur_len) = props.storage[0]
                                                        .as_i32()
                                                        .and_then(|n| u32::try_from(n).ok())
                                                        && props
                                                            .indexed_properties
                                                            .push_dense(val_ref)
                                                    {
                                                        if idx >= cur_len {
                                                            props.storage[0] = (idx + 1).into();
                                                        }
                                                        pc += 17;
                                                        continue;
                                                    }
                                                }
                                            }
                                        } else if obj_ref.is_typed_array() {
                                            // SAFETY: `is_typed_array()` checks the exact TypedArray vtable.
                                            let ta_obj = unsafe {
                                                obj_ref.downcast_ref_fast::<
                                                    crate::builtins::typed_array::TypedArray,
                                                >()
                                            };
                                            if ta_obj.data().set_element_fast_u32(idx, val_ref) {
                                                pc += 17;
                                                continue;
                                            }
                                        } else if std::ptr::fn_addr_eq(
                                            obj_ref.vtable().__set__,
                                            crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                                .__set__,
                                        ) {
                                            let mut borrowed = obj_ref.borrow_mut();
                                            let obj_proto = self
                                                .vm
                                                .frame()
                                                .realm
                                                .intrinsics()
                                                .constructors()
                                                .object()
                                                .prototype_ref();
                                            let proto_no_indices = !borrowed.is_prototype.get()
                                                && borrowed.extensible
                                                && borrowed.shape().with_prototype(|p| match p {
                                                    None => true,
                                                    Some(p) => {
                                                        JsObject::equals(p, obj_proto)
                                                            && p.borrow()
                                                                .properties()
                                                                .indexed_properties
                                                                .is_empty()
                                                    }
                                                });
                                            if proto_no_indices
                                                && borrowed
                                                    .properties_mut()
                                                    .set_ordinary_indexed_value(idx, val_ref)
                                            {
                                                pc += 17;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Opcode::GetName => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let idx = read_u32!(bytes_ptr, pc + 5) as usize;
                            let locator = unsafe { &(*code_block_ptr).bindings[idx] };
                            if !cur_is_fast
                                || matches!(
                                    locator.scope(),
                                    boa_ast::scope::BindingLocatorScope::GlobalDeclarative
                                )
                            {
                                if let Some(res) = self.get_static_binding(locator) {
                                    unsafe {
                                        *self.vm.stack.stack.get_unchecked_mut(rp + dst) = res;
                                    }
                                    pc += 9;
                                    continue;
                                }
                            } else if !cur_env_ptr.is_null() {
                                let global_env = self.vm.frame().realm.environment();
                                if let Some(res) = unsafe { &*cur_env_ptr }
                                    .get_static_binding_direct(global_env, locator)
                                {
                                    unsafe {
                                        *self.vm.stack.stack.get_unchecked_mut(rp + dst) = res;
                                    }
                                    pc += 9;
                                    continue;
                                }
                            }
                        }
                        Opcode::SetName => {
                            let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let idx = read_u32!(bytes_ptr, pc + 5) as usize;
                            let locator = unsafe { &(*code_block_ptr).bindings[idx] };
                            if !cur_is_fast
                                || matches!(
                                    locator.scope(),
                                    boa_ast::scope::BindingLocatorScope::GlobalDeclarative
                                )
                            {
                                let val = unsafe {
                                    self.vm.stack.stack.get_unchecked(rp + val_r).clone()
                                };
                                if self.set_static_binding(locator, val).is_ok() {
                                    pc += 9;
                                    continue;
                                }
                            } else if !cur_env_ptr.is_null() {
                                let val = unsafe {
                                    self.vm.stack.stack.get_unchecked(rp + val_r).clone()
                                };
                                let global_env = self.vm.frame().realm.environment();
                                if unsafe { &*cur_env_ptr }
                                    .set_static_binding_direct(global_env, locator, val)
                                    .is_ok()
                                {
                                    pc += 9;
                                    continue;
                                }
                            }
                        }
                        Opcode::SetNameTake => {
                            let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let idx = read_u32!(bytes_ptr, pc + 5) as usize;
                            let locator = unsafe { &(*code_block_ptr).bindings[idx] };
                            if !cur_is_fast
                                || matches!(
                                    locator.scope(),
                                    boa_ast::scope::BindingLocatorScope::GlobalDeclarative
                                )
                            {
                                let val = unsafe {
                                    std::ptr::replace(
                                        self.vm.stack.stack.as_mut_ptr().add(rp + val_r),
                                        JsValue::undefined(),
                                    )
                                };
                                match self.set_static_binding(locator, val) {
                                    Ok(()) => {
                                        pc += 9;
                                        continue;
                                    }
                                    Err(val) => unsafe {
                                        *self.vm.stack.stack.get_unchecked_mut(rp + val_r) = val;
                                    },
                                }
                            } else if !cur_env_ptr.is_null() {
                                let val = unsafe {
                                    std::ptr::replace(
                                        self.vm.stack.stack.as_mut_ptr().add(rp + val_r),
                                        JsValue::undefined(),
                                    )
                                };
                                let global_env = self.vm.frame().realm.environment();
                                match unsafe { &*cur_env_ptr }
                                    .set_static_binding_direct(global_env, locator, val)
                                {
                                    Ok(()) => {
                                        pc += 9;
                                        continue;
                                    }
                                    Err(val) => unsafe {
                                        *self.vm.stack.stack.get_unchecked_mut(rp + val_r) = val;
                                    },
                                }
                            }
                        }
                        Opcode::GetLocator => {
                            let bind_idx = read_u32!(bytes_ptr, pc + 1) as usize;
                            if !fast_locators.is_full()
                                && let Some((slot_index, shape_addr, realm_addr, global_lex_slots)) =
                                    resolve_global_var_slot(
                                        self,
                                        code_block_ptr,
                                        bind_idx,
                                        cur_is_fast,
                                        cur_env_ptr,
                                        ic_epoch,
                                        &mut global_var_cache,
                                    )
                            {
                                // Fused `GetLocator + StoreNull r + SetNameByLocator r`:
                                // writes `null` directly into the global slot without pushing
                                // onto `fast_locators` or re-checking `collection_epoch()`.
                                if pc + 15 <= bytes_len
                                    && unsafe { *bytes_ptr.add(pc + 5) } == Opcode::StoreNull as u8
                                    && unsafe { *bytes_ptr.add(pc + 10) }
                                        == Opcode::SetNameByLocator as u8
                                    && read_u32!(bytes_ptr, pc + 6) == read_u32!(bytes_ptr, pc + 11)
                                {
                                    let r = read_u32!(bytes_ptr, pc + 6) as usize;
                                    let global_obj = self.vm.frame().realm.global_object();
                                    let old_opt = unsafe {
                                        global_obj.with_mut_fast(|obj| {
                                            if obj.shape().to_addr_usize() != shape_addr
                                                || obj.is_prototype.get()
                                            {
                                                return None;
                                            }
                                            Some(std::mem::replace(
                                                obj.properties_mut()
                                                    .storage
                                                    .get_unchecked_mut(slot_index as usize),
                                                JsValue::null(),
                                            ))
                                        })
                                    };
                                    if let Some(old) = old_opt {
                                        unsafe {
                                            write_reg_cold(
                                                self.vm.stack.stack.as_mut_ptr().add(rp + r),
                                                JsValue::null(),
                                            );
                                        }
                                        if old.is_pointer() {
                                            drop_js_value_cold(old);
                                        } else {
                                            std::mem::forget(old);
                                        }
                                        pc += 15;
                                        continue;
                                    }
                                }
                                let cur_depth = (self.vm.frames.len()
                                    + fast_frames.len()
                                    + usize::from(cur_is_fast))
                                    as u32;
                                unsafe {
                                    fast_locators.push_unchecked(FastGlobalLocator {
                                        frame_depth: cur_depth,
                                        binding_index: bind_idx as u32,
                                        slot_index,
                                        shape_addr,
                                        realm_addr,
                                        global_lex_slots,
                                        epoch: ic_epoch,
                                    });
                                }
                                pc += 5;
                                continue;
                            }
                        }
                        Opcode::GetNameAndLocator => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let bind_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                            if !fast_locators.is_full()
                                && let Some((slot_index, shape_addr, realm_addr, global_lex_slots)) =
                                    resolve_global_var_slot(
                                        self,
                                        code_block_ptr,
                                        bind_idx,
                                        cur_is_fast,
                                        cur_env_ptr,
                                        ic_epoch,
                                        &mut global_var_cache,
                                    )
                            {
                                let global_obj = self.vm.frame().realm.global_object();
                                let val = unsafe {
                                    global_obj.with_ref_fast(|obj| {
                                        obj.properties()
                                            .storage
                                            .get_unchecked(slot_index as usize)
                                            .clone()
                                    })
                                };
                                unsafe {
                                    write_reg_cold(
                                        self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                        val,
                                    );
                                }
                                let cur_depth = (self.vm.frames.len()
                                    + fast_frames.len()
                                    + usize::from(cur_is_fast))
                                    as u32;
                                unsafe {
                                    fast_locators.push_unchecked(FastGlobalLocator {
                                        frame_depth: cur_depth,
                                        binding_index: bind_idx as u32,
                                        slot_index,
                                        shape_addr,
                                        realm_addr,
                                        global_lex_slots,
                                        epoch: ic_epoch,
                                    });
                                }
                                pc += 9;
                                continue;
                            }
                        }
                        Opcode::SetNameByLocator => {
                            let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let cur_depth = (self.vm.frames.len()
                                + fast_frames.len()
                                + usize::from(cur_is_fast))
                                as u32;
                            if let Some(&fl) = fast_locators.last()
                                && fl.frame_depth == cur_depth
                            {
                                let live_epoch = boa_gc::collection_epoch();
                                let resolved = if fl.epoch == live_epoch {
                                    let realm = &self.vm.frame().realm;
                                    if realm.addr() as usize == fl.realm_addr
                                        && realm.global_lexical_slots() == fl.global_lex_slots
                                    {
                                        Some((fl.slot_index, fl.shape_addr))
                                    } else {
                                        None
                                    }
                                } else {
                                    ic_epoch = live_epoch;
                                    resolve_global_var_slot(
                                        self,
                                        code_block_ptr,
                                        fl.binding_index as usize,
                                        cur_is_fast,
                                        cur_env_ptr,
                                        live_epoch,
                                        &mut global_var_cache,
                                    )
                                    .map(|(slot_idx, shape_addr, _, _)| (slot_idx, shape_addr))
                                };
                                if let Some((slot_index, shape_addr)) = resolved {
                                    let global_obj = self.vm.frame().realm.global_object();
                                    let val = unsafe {
                                        self.vm.stack.stack.get_unchecked(rp + val_r).clone()
                                    };
                                    let old_opt = unsafe {
                                        global_obj.with_mut_fast(|obj| {
                                            if obj.shape().to_addr_usize() != shape_addr
                                                || obj.is_prototype.get()
                                            {
                                                return None;
                                            }
                                            Some(std::mem::replace(
                                                obj.properties_mut()
                                                    .storage
                                                    .get_unchecked_mut(slot_index as usize),
                                                val,
                                            ))
                                        })
                                    };
                                    if let Some(old) = old_opt {
                                        fast_locators.pop();
                                        if old.is_pointer() {
                                            drop_js_value_cold(old);
                                        } else {
                                            std::mem::forget(old);
                                        }
                                        pc += 5;
                                        continue;
                                    }
                                }
                            }
                        }
                        Opcode::GetNameGlobal => {
                            let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                            let bind_idx = read_u32!(bytes_ptr, pc + 5) as usize;
                            let ic_idx = read_u32!(bytes_ptr, pc + 9) as usize;
                            let locator = unsafe { &(*code_block_ptr).bindings[bind_idx] };
                            if locator.is_global() {
                                let frame = self.vm.frame();
                                let global_env = frame.realm.environment();
                                let clean_env = if cur_is_fast {
                                    !global_env.with() && !global_env.poisoned()
                                } else {
                                    frame
                                        .environments
                                        .current_declarative_ref(global_env)
                                        .is_some_and(|env| !env.with() && !env.poisoned())
                                };
                                if clean_env {
                                    let ic =
                                        unsafe { (&(*code_block_ptr).ic).get_unchecked(ic_idx) };
                                    if ic.is_absent_from_global_lexical(&frame.realm) {
                                        let obj =
                                            unsafe { frame.realm.global_object().as_ref_fast() };
                                        let global_shape_addr = obj.shape().to_addr_usize();
                                        if let Some(slot_idx) =
                                            ic.lookup_own_data_slot(global_shape_addr, ic_epoch)
                                        {
                                            let inst_pc = pc + 13;
                                            if inst_pc + 13 <= bytes_len
                                                && unsafe { *bytes_ptr.add(inst_pc) }
                                                    == Opcode::InstanceOf as u8
                                                && read_u32!(bytes_ptr, inst_pc + 1) as usize == dst
                                                && read_u32!(bytes_ptr, inst_pc + 9) as usize == dst
                                            {
                                                let rhs_val = unsafe {
                                                    obj.properties().storage.get_unchecked(slot_idx)
                                                };
                                                let lhs_r =
                                                    read_u32!(bytes_ptr, inst_pc + 5) as usize;
                                                let inline_inst: Option<bool> = if let Some((
                                                    _proto_addr,
                                                    cached_lhs_shape,
                                                )) = ic
                                                    .lookup_global_instanceof_proto(
                                                        global_shape_addr,
                                                        ic_epoch,
                                                        rhs_val,
                                                    ) {
                                                    let lhs_val = unsafe {
                                                        self.vm
                                                            .stack
                                                            .stack
                                                            .get_unchecked(rp + lhs_r)
                                                    };
                                                    if let Some(lhs_obj) =
                                                        lhs_val.as_object_borrowed()
                                                    {
                                                        let ord_get_proto = crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                                            .__get_prototype_of__;
                                                        if cached_lhs_shape != 0
                                                            && unsafe {
                                                                lhs_obj
                                                                    .as_ref_fast()
                                                                    .shape()
                                                                    .to_addr_usize()
                                                            } == cached_lhs_shape
                                                            && std::ptr::fn_addr_eq(
                                                                lhs_obj
                                                                    .vtable()
                                                                    .__get_prototype_of__,
                                                                ord_get_proto,
                                                            )
                                                        {
                                                            Some(true)
                                                        } else {
                                                            None
                                                        }
                                                    } else {
                                                        Some(false)
                                                    }
                                                } else {
                                                    None
                                                };
                                                if let Some(is_inst) = inline_inst {
                                                    unsafe {
                                                        write_reg_cold(
                                                            self.vm
                                                                .stack
                                                                .stack
                                                                .as_mut_ptr()
                                                                .add(rp + dst),
                                                            JsValue::new(is_inst),
                                                        );
                                                    }
                                                    let after_inst = inst_pc + 13;
                                                    if after_inst + 9 <= bytes_len {
                                                        let jop =
                                                            unsafe { *bytes_ptr.add(after_inst) };
                                                        if (jop == Opcode::JumpIfFalse as u8
                                                            || jop == Opcode::JumpIfTrue as u8)
                                                            && read_u32!(bytes_ptr, after_inst + 5)
                                                                as usize
                                                                == dst
                                                        {
                                                            let take = if jop
                                                                == Opcode::JumpIfFalse as u8
                                                            {
                                                                !is_inst
                                                            } else {
                                                                is_inst
                                                            };
                                                            pc = if take {
                                                                read_u32!(bytes_ptr, after_inst + 1)
                                                                    as usize
                                                            } else {
                                                                after_inst + 9
                                                            };
                                                            continue;
                                                        }
                                                    }
                                                    pc = after_inst;
                                                    continue;
                                                }
                                                #[inline(never)]
                                                #[allow(clippy::too_many_arguments)]
                                                fn exec_fused_global_instanceof(
                                                    ctx: &mut Context,
                                                    ic: &InlineCache,
                                                    global_shape_addr: usize,
                                                    ic_epoch: u64,
                                                    slot_idx: usize,
                                                    bytes_ptr: *const u8,
                                                    bytes_len: usize,
                                                    inst_pc: usize,
                                                    rp: usize,
                                                    dst: usize,
                                                ) -> Option<usize>
                                                {
                                                    let obj = unsafe {
                                                        ctx.vm
                                                            .frame()
                                                            .realm
                                                            .global_object()
                                                            .as_ref_fast()
                                                    };
                                                    let rhs_val = unsafe {
                                                        obj.properties()
                                                            .storage
                                                            .get_unchecked(slot_idx)
                                                    };
                                                    let (proto_obj_addr, cached_lhs_shape) =
                                                        if let Some(hit) = ic
                                                            .lookup_global_instanceof_proto(
                                                                global_shape_addr,
                                                                ic_epoch,
                                                                rhs_val,
                                                            )
                                                        {
                                                            hit
                                                        } else {
                                                            let rhs_obj =
                                                                rhs_val.as_object_borrowed()?;
                                                            let ordinary_call: fn(
                                                                &JsObject,
                                                                usize,
                                                                &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                                            ) -> JsResult<
                                                                crate::object::internal_methods::CallValue,
                                                            > = crate::builtins::function::function_call;
                                                            if !std::ptr::fn_addr_eq(
                                                                rhs_obj.vtable().__call__,
                                                                ordinary_call,
                                                            ) || !crate::builtins::function::OrdinaryFunction::has_ordinary_ctor_get(
                                                                &rhs_obj,
                                                            ) {
                                                                return None;
                                                            }
                                                            let erased =
                                                                unsafe { rhs_obj.as_ref_fast() };
                                                            let typed: &crate::object::Object<
                                                                crate::builtins::function::OrdinaryFunction,
                                                            > = unsafe {
                                                                &*std::ptr::from_ref(erased).cast()
                                                            };
                                                            let pa = typed
                                                                .data()
                                                                .cached_has_instance_proto(
                                                                    erased, ic_epoch,
                                                                )?;
                                                            // Mark the constructor object so any own
                                                            // property (`Symbol.hasInstance`, `prototype`)
                                                            // or `[[Prototype]]` mutation bumps `ic_epoch`
                                                            // and invalidates the cached global instanceof IC.
                                                            erased.mark_as_prototype();
                                                            ic.record_global_instanceof_proto(
                                                                global_shape_addr,
                                                                ic_epoch,
                                                                rhs_val,
                                                                pa,
                                                            );
                                                            (pa, 0usize)
                                                        };
                                                    let lhs_r =
                                                        read_u32!(bytes_ptr, inst_pc + 5) as usize;
                                                    let lhs_val = unsafe {
                                                        ctx.vm.stack.stack.get_unchecked(rp + lhs_r)
                                                    };
                                                    let is_inst = if let Some(lhs_obj) =
                                                        lhs_val.as_object_borrowed()
                                                    {
                                                        let lo = unsafe { lhs_obj.as_ref_fast() };
                                                        let lhs_shape_addr =
                                                            lo.shape().to_addr_usize();
                                                        let ord_get_proto = crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                                            .__get_prototype_of__;
                                                        if !std::ptr::fn_addr_eq(
                                                            lhs_obj.vtable().__get_prototype_of__,
                                                            ord_get_proto,
                                                        ) {
                                                            return None;
                                                        }
                                                        if cached_lhs_shape != 0
                                                            && lhs_shape_addr == cached_lhs_shape
                                                        {
                                                            true
                                                        } else {
                                                            let step1 =
                                                                lo.shape().with_prototype(|p| {
                                                                    match p {
                                                                    None => Ok(false),
                                                                    Some(p)
                                                                        if std::ptr::from_ref(
                                                                            &**p.inner(),
                                                                        )
                                                                            as usize
                                                                            == proto_obj_addr =>
                                                                    {
                                                                        Ok(true)
                                                                    }
                                                                    Some(p) => Err(p.clone()),
                                                                }
                                                                });
                                                            match step1 {
                                                                Ok(true) => {
                                                                    if lo.shape().is_shared() {
                                                                        ic.record_global_instanceof_lhs_shape(
                                                                            global_shape_addr,
                                                                            ic_epoch,
                                                                            lhs_shape_addr,
                                                                        );
                                                                    }
                                                                    true
                                                                }
                                                                Ok(false) => false,
                                                                Err(mut cur) => loop {
                                                                    if !std::ptr::fn_addr_eq(
                                                                        cur.vtable()
                                                                            .__get_prototype_of__,
                                                                        ord_get_proto,
                                                                    ) {
                                                                        return None;
                                                                    }
                                                                    let step = unsafe {
                                                                        cur.as_ref_fast()
                                                                            .shape()
                                                                            .with_prototype(|p| match p {
                                                                                None => Ok(false),
                                                                                Some(p)
                                                                                    if std::ptr::from_ref(&**p.inner())
                                                                                        as usize
                                                                                        == proto_obj_addr =>
                                                                                {
                                                                                    Ok(true)
                                                                                }
                                                                                Some(p) => Err(p.clone()),
                                                                            })
                                                                    };
                                                                    match step {
                                                                        Ok(b) => break b,
                                                                        Err(next) => cur = next,
                                                                    }
                                                                },
                                                            }
                                                        }
                                                    } else {
                                                        false
                                                    };
                                                    unsafe {
                                                        write_reg_cold(
                                                            ctx.vm
                                                                .stack
                                                                .stack
                                                                .as_mut_ptr()
                                                                .add(rp + dst),
                                                            JsValue::new(is_inst),
                                                        );
                                                    }
                                                    let after_inst = inst_pc + 13;
                                                    if after_inst + 9 <= bytes_len {
                                                        let jop =
                                                            unsafe { *bytes_ptr.add(after_inst) };
                                                        if (jop == Opcode::JumpIfFalse as u8
                                                            || jop == Opcode::JumpIfTrue as u8)
                                                            && read_u32!(bytes_ptr, after_inst + 5)
                                                                as usize
                                                                == dst
                                                        {
                                                            let take = if jop
                                                                == Opcode::JumpIfFalse as u8
                                                            {
                                                                !is_inst
                                                            } else {
                                                                is_inst
                                                            };
                                                            return Some(if take {
                                                                read_u32!(bytes_ptr, after_inst + 1)
                                                                    as usize
                                                            } else {
                                                                after_inst + 9
                                                            });
                                                        }
                                                    }
                                                    Some(after_inst)
                                                }
                                                if let Some(new_pc) = exec_fused_global_instanceof(
                                                    self,
                                                    ic,
                                                    global_shape_addr,
                                                    ic_epoch,
                                                    slot_idx,
                                                    bytes_ptr,
                                                    bytes_len,
                                                    inst_pc,
                                                    rp,
                                                    dst,
                                                ) {
                                                    pc = new_pc;
                                                    continue;
                                                }
                                            }
                                            let result = unsafe {
                                                self.vm
                                                    .frame()
                                                    .realm
                                                    .global_object()
                                                    .as_ref_fast()
                                                    .properties()
                                                    .storage
                                                    .get_unchecked(slot_idx)
                                                    .clone()
                                            };
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                    result,
                                                );
                                            }
                                            pc += 13;
                                            continue;
                                        }
                                        if let Some((slot, result)) = ic.get_value_fast(
                                            obj,
                                            ic_epoch,
                                            &self.vm.megamorphic_cache,
                                        ) && (!slot.attributes.has_get() || !result.is_object())
                                        {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                                    result,
                                                );
                                            }
                                            pc += 13;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        Opcode::Call => {
                            let call_args = read_u32!(bytes_ptr, pc + 1) as usize;
                            safepoint!(safepoint_ticks);
                            let next_pc = pc + 5;
                            let stack_len = self.vm.stack.stack.len();
                            let base = stack_len - call_args - 2;
                            let fast_callee = extract_fast_ordinary_or_closure(
                                unsafe { self.vm.stack.stack.get_unchecked(base + 1) },
                                caller_realm_addr,
                            );

                            if let Some((cb_ptr, callee_env_ptr)) = fast_callee {
                                let cb = unsafe { &*cb_ptr };
                                if cb.leaf_fast_path != LeafFastPath::None {
                                    let a0_opt = (call_args >= 1).then_some(base + 2);
                                    let a1_opt = (call_args >= 2).then_some(base + 3);
                                    let leaf_opt = if let Some(res) = try_exec_leaf_free_or_closure(
                                        cb_ptr,
                                        callee_env_ptr,
                                        a0_opt,
                                        a1_opt,
                                        caller_realm_addr,
                                        ic_epoch,
                                        self,
                                    ) {
                                        Some(res)
                                    } else if callee_env_ptr.is_null() {
                                        let mut ep = ic_epoch;
                                        let r = try_exec_leaf_method(
                                            cb_ptr,
                                            base,
                                            a0_opt,
                                            a1_opt,
                                            caller_realm_addr,
                                            &mut ep,
                                            self,
                                        );
                                        ic_epoch = ep;
                                        r
                                    } else {
                                        None
                                    };
                                    if let Some(leaf_res) = leaf_opt {
                                        let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                        if rd < RET_DISCARD {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm
                                                        .stack
                                                        .stack
                                                        .as_mut_ptr()
                                                        .add(rp + rd as usize),
                                                    leaf_res,
                                                );
                                                fast_truncate_stack(&mut self.vm.stack.stack, base);
                                            }
                                            pc = next_pc + 5;
                                        } else if rd == RET_DISCARD {
                                            if leaf_res.is_pointer() {
                                                if boa_gc::finalizer_safe() {
                                                    unsafe {
                                                        leaf_res.drop_pointer_when_finalizer_safe();
                                                    }
                                                } else {
                                                    drop_js_value_cold(leaf_res);
                                                }
                                            } else {
                                                std::mem::forget(leaf_res);
                                            }
                                            unsafe {
                                                fast_truncate_stack(&mut self.vm.stack.stack, base);
                                            }
                                            pc = next_pc + 1;
                                        } else {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(base),
                                                    leaf_res,
                                                );
                                                fast_truncate_stack(
                                                    &mut self.vm.stack.stack,
                                                    base + 1,
                                                );
                                            }
                                            pc = next_pc;
                                        }
                                        continue;
                                    }
                                }
                                if cb
                                    .graph_walk
                                    .as_deref()
                                    .is_some_and(graph_walk::GraphWalkMeta::is_walk)
                                {
                                    if cur_is_fast {
                                        materialize_fast_frames(
                                            &mut self.vm,
                                            &mut fast_frames,
                                            FastFrame {
                                                fp: fp as u32,
                                                this_slot: this_slot as u32,
                                                rp: rp as u32,
                                                arg_count: arg_count as u32,
                                                pc: pc as u32,
                                                ret_dst,
                                                loop_iteration_count: loop_iter,
                                                flags,
                                                code_block: code_block_ptr,
                                                #[cfg(not(feature = "jsvalue-enum"))]
                                                func_bits: cur_func_bits,
                                                env_ptr: cur_env_ptr,
                                            },
                                            &mut fast_locators,
                                            &mut fast_iterators,
                                        );
                                        cur_is_fast = false;
                                        cur_env_ptr = std::ptr::null();
                                    } else if !fast_locators.is_empty() {
                                        flush_fast_locators(&mut self.vm, &mut fast_locators);
                                    }
                                    let walk_fn_val = unsafe {
                                        self.vm.stack.stack.get_unchecked(base + 1).clone()
                                    };
                                    let call_args_vec: Vec<JsValue> = unsafe {
                                        self.vm
                                            .stack
                                            .stack
                                            .get_unchecked(base + 2..stack_len)
                                            .to_vec()
                                    };
                                    if let Some(res) = graph_walk::try_exec_for_in_graph_walk(
                                        cb_ptr,
                                        callee_env_ptr,
                                        &walk_fn_val,
                                        &call_args_vec,
                                        caller_realm_addr,
                                        ic_epoch,
                                        self,
                                    ) {
                                        ic_epoch = boa_gc::collection_epoch();
                                        match res {
                                            Ok(val) => {
                                                let rd =
                                                    peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                                if rd < RET_DISCARD {
                                                    unsafe {
                                                        write_reg_cold(
                                                            self.vm
                                                                .stack
                                                                .stack
                                                                .as_mut_ptr()
                                                                .add(rp + rd as usize),
                                                            val,
                                                        );
                                                        fast_truncate_stack(
                                                            &mut self.vm.stack.stack,
                                                            base,
                                                        );
                                                    }
                                                    pc = next_pc + 5;
                                                } else if rd == RET_DISCARD {
                                                    unsafe {
                                                        fast_truncate_stack(
                                                            &mut self.vm.stack.stack,
                                                            base,
                                                        );
                                                    }
                                                    pc = next_pc + 1;
                                                } else {
                                                    unsafe {
                                                        write_reg_cold(
                                                            self.vm
                                                                .stack
                                                                .stack
                                                                .as_mut_ptr()
                                                                .add(base),
                                                            val,
                                                        );
                                                        fast_truncate_stack(
                                                            &mut self.vm.stack.stack,
                                                            base + 1,
                                                        );
                                                    }
                                                    pc = next_pc;
                                                }
                                                continue;
                                            }
                                            Err(err) => {
                                                unsafe {
                                                    fast_truncate_stack(
                                                        &mut self.vm.stack.stack,
                                                        base,
                                                    );
                                                }
                                                let caller = unsafe {
                                                    self.vm.frames.last_mut().unwrap_unchecked()
                                                };
                                                caller.pc = next_pc as u32;
                                                caller.loop_iteration_count = loop_iter;
                                                let err = err.inject_realm(self.realm().clone());
                                                if let ControlFlow::Break(val) =
                                                    self.handle_error(err)
                                                {
                                                    return val;
                                                }
                                                continue 'reload_frame;
                                            }
                                        }
                                    }
                                }
                                if callee_env_ptr.is_null()
                                    && cb.int_expr.is_some()
                                    && let Some(res) = int_expr::eval_int_expr_js(
                                        cb,
                                        unsafe {
                                            self.vm.stack.stack.get_unchecked(base + 2..stack_len)
                                        },
                                        self,
                                        ic_epoch,
                                    )
                                {
                                    let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                    if rd < RET_DISCARD {
                                        unsafe {
                                            write_reg_cold(
                                                self.vm
                                                    .stack
                                                    .stack
                                                    .as_mut_ptr()
                                                    .add(rp + rd as usize),
                                                res,
                                            );
                                            fast_truncate_stack(&mut self.vm.stack.stack, base);
                                        }
                                        pc = next_pc + 5;
                                    } else if rd == RET_DISCARD {
                                        unsafe {
                                            fast_truncate_stack(&mut self.vm.stack.stack, base);
                                        }
                                        pc = next_pc + 1;
                                    } else {
                                        unsafe {
                                            write_reg_cold(
                                                self.vm.stack.stack.as_mut_ptr().add(base),
                                                res,
                                            );
                                            fast_truncate_stack(&mut self.vm.stack.stack, base + 1);
                                        }
                                        pc = next_pc;
                                    }
                                    continue;
                                }
                                let is_es6_tail_call = is_es6_tail_call_at(
                                    unsafe { &*code_block_ptr },
                                    bytes_ptr,
                                    bytes_len,
                                    pc,
                                    next_pc,
                                    flags,
                                );
                                let depth =
                                    base_frame_depth + fast_frames.len() + usize::from(cur_is_fast);
                                let can_tail_replace = is_es6_tail_call
                                    && (cur_is_fast
                                        || (self.vm.frames.len() > 1
                                            && self.vm.frames[self.vm.frames.len() - 2].realm.addr()
                                                as usize
                                                == caller_realm_addr
                                            && fast_locators.is_empty()))
                                    && fp + 2 + call_args + cb.register_count as usize
                                        <= stack_size_limit;
                                let can_normal_fast = !can_tail_replace
                                    && depth < recursion_limit
                                    && stack_len + cb.register_count as usize <= stack_size_limit
                                    && (!cur_is_fast || !fast_frames.is_full());
                                if can_tail_replace || can_normal_fast {
                                    let is_lexical = cb.this_mode
                                        == crate::builtins::function::ThisMode::Lexical;
                                    let is_strict = cb.flags.get().contains(CodeBlockFlags::STRICT);
                                    let callee_flags = if is_lexical {
                                        Some(CallFrameFlags::empty())
                                    } else if is_strict {
                                        Some(CallFrameFlags::THIS_VALUE_CACHED)
                                    } else {
                                        let this_val =
                                            unsafe { self.vm.stack.stack.get_unchecked(base) };
                                        if this_val.is_object() {
                                            Some(CallFrameFlags::THIS_VALUE_CACHED)
                                        } else if this_val.is_null_or_undefined() {
                                            // Lazy `this`: leave `stack[base]` untouched and
                                            // materialize `global_this` only if `Opcode::This` runs.
                                            Some(CallFrameFlags::empty())
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(new_flags) = callee_flags {
                                        if can_tail_replace {
                                            if cur_is_fast {
                                                if !fast_iterators.is_empty() {
                                                    let cur_depth = (fast_frames.len() + 1) as u16;
                                                    while fast_iterators
                                                        .last()
                                                        .is_some_and(|(d, _)| *d >= cur_depth)
                                                    {
                                                        if let Some((_, mut it)) =
                                                            fast_iterators.pop()
                                                        {
                                                            it.recycle_fast_for_in(&self.vm);
                                                        }
                                                    }
                                                }
                                            } else {
                                                let popped =
                                                    self.vm.frames.pop().expect("frame must exist");
                                                base_frame_depth -= 1;
                                                ret_dst = if popped.direct_ret_dst
                                                    == CallFrame::DIRECT_RET_STACK
                                                {
                                                    RET_TO_STACK
                                                } else if popped.direct_ret_dst
                                                    == CallFrame::DIRECT_RET_DISCARD
                                                {
                                                    RET_DIRECT_DISCARD
                                                } else {
                                                    RET_DIRECT_REG_BIT | popped.direct_ret_dst
                                                };
                                                cur_is_fast = true;
                                            }
                                            if !self.vm.return_value.is_undefined() {
                                                unsafe {
                                                    write_reg_cold(
                                                        &raw mut self.vm.return_value,
                                                        JsValue::undefined(),
                                                    );
                                                }
                                            }
                                            let total_slots = 2 + call_args;
                                            if base > fp {
                                                let ptr = self.vm.stack.stack.as_mut_ptr();
                                                for i in 0..total_slots {
                                                    unsafe {
                                                        let val = std::mem::replace(
                                                            &mut *ptr.add(base + i),
                                                            JsValue::undefined(),
                                                        );
                                                        write_reg_cold(ptr.add(fp + i), val);
                                                    }
                                                }
                                                unsafe {
                                                    fast_truncate_stack(
                                                        &mut self.vm.stack.stack,
                                                        fp + total_slots,
                                                    );
                                                }
                                            }
                                            let new_rp = fp + total_slots;
                                            fast_push_undefineds(
                                                &mut self.vm.stack.stack,
                                                cb.register_count as usize,
                                            );
                                            let param_count = cb.simple_param_count as usize;
                                            let entry_pc = if param_count > 0 {
                                                let n = call_args.min(param_count);
                                                let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                                                for i in 0..n {
                                                    let r = cb.simple_param_regs[i] as usize;
                                                    unsafe {
                                                        let arg = std::mem::replace(
                                                            &mut *stack_ptr.add(fp + 2 + i),
                                                            JsValue::undefined(),
                                                        );
                                                        std::ptr::write(
                                                            stack_ptr.add(new_rp + r),
                                                            arg,
                                                        );
                                                    }
                                                }
                                                param_count * 9
                                            } else {
                                                0
                                            };
                                            this_slot = fp;
                                            rp = new_rp;
                                            arg_count = call_args;
                                            pc = entry_pc;
                                            loop_iter = 0;
                                            flags = new_flags;
                                            code_block_ptr = cb_ptr;
                                            cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                                            cur_env_ptr = callee_env_ptr;
                                            let bytes = &cb.bytecode.bytes;
                                            bytes_ptr = bytes.as_ptr();
                                            bytes_len = bytes.len();
                                            continue;
                                        }
                                        let allow_tail = cur_is_fast
                                            && !flags.contains(CallFrameFlags::CONSTRUCT);
                                        let callee_ret_dst = peek_ret_dst_tail!(
                                            bytes_ptr, bytes_len, next_pc, allow_tail
                                        );
                                        if cur_is_fast {
                                            // SAFETY: checked `!fast_frames.is_full()` above.
                                            unsafe {
                                                fast_frames.push_unchecked(FastFrame {
                                                    fp: fp as u32,
                                                    this_slot: this_slot as u32,
                                                    rp: rp as u32,
                                                    arg_count: arg_count as u32,
                                                    pc: next_pc as u32,
                                                    ret_dst,
                                                    loop_iteration_count: loop_iter,
                                                    code_block: code_block_ptr,
                                                    func_bits: cur_func_bits,
                                                    env_ptr: cur_env_ptr,
                                                    flags,
                                                });
                                            }
                                        } else {
                                            let caller = unsafe {
                                                self.vm.frames.last_mut().unwrap_unchecked()
                                            };
                                            caller.pc = next_pc as u32;
                                            caller.loop_iteration_count = loop_iter;
                                            cur_is_fast = true;
                                        }
                                        if !self.vm.return_value.is_undefined() {
                                            unsafe {
                                                write_reg_cold(
                                                    &raw mut self.vm.return_value,
                                                    JsValue::undefined(),
                                                );
                                            }
                                        }
                                        let new_rp = stack_len;
                                        fast_push_undefineds(
                                            &mut self.vm.stack.stack,
                                            cb.register_count as usize,
                                        );
                                        let param_count = cb.simple_param_count as usize;
                                        let entry_pc = if param_count > 0 {
                                            let n = call_args.min(param_count);
                                            let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                                            for i in 0..n {
                                                let r = cb.simple_param_regs[i] as usize;
                                                unsafe {
                                                    let arg = std::mem::replace(
                                                        &mut *stack_ptr.add(base + 2 + i),
                                                        JsValue::undefined(),
                                                    );
                                                    std::ptr::write(stack_ptr.add(new_rp + r), arg);
                                                }
                                            }
                                            param_count * 9
                                        } else {
                                            0
                                        };
                                        fp = base;
                                        this_slot = base;
                                        rp = new_rp;
                                        arg_count = call_args;
                                        pc = entry_pc;
                                        ret_dst = callee_ret_dst;
                                        loop_iter = 0;
                                        flags = new_flags;
                                        code_block_ptr = cb_ptr;
                                        cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                                        cur_env_ptr = callee_env_ptr;
                                        let bytes = &cb.bytecode.bytes;
                                        bytes_ptr = bytes.as_ptr();
                                        bytes_len = bytes.len();
                                        continue;
                                    }
                                }
                            } else {
                                // Ultra-fast inline check for `fn.call(...)` targeting a leaf
                                // closure (e.g. `GuardArgStrictEqEnv`, `ObjectToStringSlice`,
                                // `ReturnArgPropIfTruthy`) without calling `try_prepare_fn_proto_call`.
                                let cached_call_addr = if self.vm.fn_proto_call_epoch.get()
                                    == ic_epoch
                                    && self.vm.fn_proto_call_realm.get() == caller_realm_addr
                                {
                                    self.vm.fn_proto_call_addr.get()
                                } else {
                                    0
                                };
                                if cached_call_addr != 0
                                    && unsafe { self.vm.stack.stack.get_unchecked(base + 1) }
                                        .as_object_borrowed()
                                        .is_some_and(|o| {
                                            std::ptr::from_ref(&**o.inner()) as usize
                                                == cached_call_addr
                                        })
                                    && let Some((cb_ptr, callee_env_ptr)) =
                                        extract_fast_ordinary_or_closure(
                                            unsafe { self.vm.stack.stack.get_unchecked(base) },
                                            caller_realm_addr,
                                        )
                                    && unsafe { (*cb_ptr).leaf_fast_path } != LeafFastPath::None
                                {
                                    let fwd_args = call_args.saturating_sub(1);
                                    let a0_opt = (fwd_args >= 1).then_some(base + 3);
                                    let a1_opt = (fwd_args >= 2).then_some(base + 4);
                                    if let Some(leaf_res) = try_exec_leaf_free_or_closure(
                                        cb_ptr,
                                        callee_env_ptr,
                                        a0_opt,
                                        a1_opt,
                                        caller_realm_addr,
                                        ic_epoch,
                                        self,
                                    ) {
                                        let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                        if rd < RET_DISCARD {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm
                                                        .stack
                                                        .stack
                                                        .as_mut_ptr()
                                                        .add(rp + rd as usize),
                                                    leaf_res,
                                                );
                                                fast_truncate_stack(&mut self.vm.stack.stack, base);
                                            }
                                            pc = next_pc + 5;
                                        } else if rd == RET_DISCARD {
                                            if leaf_res.is_pointer() {
                                                if boa_gc::finalizer_safe() {
                                                    unsafe {
                                                        leaf_res.drop_pointer_when_finalizer_safe();
                                                    }
                                                } else {
                                                    drop_js_value_cold(leaf_res);
                                                }
                                            } else {
                                                std::mem::forget(leaf_res);
                                            }
                                            unsafe {
                                                fast_truncate_stack(&mut self.vm.stack.stack, base);
                                            }
                                            pc = next_pc + 1;
                                        } else {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(base),
                                                    leaf_res,
                                                );
                                                fast_truncate_stack(
                                                    &mut self.vm.stack.stack,
                                                    base + 1,
                                                );
                                            }
                                            pc = next_pc;
                                        }
                                        continue;
                                    }
                                }
                                #[allow(variant_size_differences)]
                                enum FnProtoCallPrep {
                                    ShortCircuit(JsValue),
                                    EnterFrame(
                                        usize,
                                        usize,
                                        usize,
                                        CallFrameFlags,
                                        *const CodeBlock,
                                        *const EnvironmentStack,
                                    ),
                                }
                                #[inline(never)]
                                fn try_prepare_fn_proto_call(
                                    ctx: &mut Context,
                                    base: usize,
                                    call_args: usize,
                                    caller_realm_addr: usize,
                                    ic_epoch: u64,
                                    cur_is_fast: bool,
                                    fast_frames_len: usize,
                                    fast_frames_full: bool,
                                ) -> Option<FnProtoCallPrep> {
                                    let is_fn_proto_call = unsafe {
                                        ctx.vm.stack.stack.get_unchecked(base + 1)
                                    }
                                    .as_object_borrowed()
                                    .is_some_and(|fn_obj| {
                                        let native_call: fn(
                                            &JsObject,
                                            usize,
                                            &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                        ) -> JsResult<crate::object::internal_methods::CallValue> =
                                            crate::native_function::native_function_call;
                                        let fn_call_ptr: crate::native_function::NativeFunctionPointer =
                                            crate::builtins::function::BuiltInFunctionObject::call;
                                        std::ptr::fn_addr_eq(fn_obj.vtable().__call__, native_call)
                                            && fn_obj
                                                .downcast_ref::<crate::native_function::NativeFunctionObject>()
                                                .is_some_and(|nf| {
                                                    nf.constructor.is_none()
                                                        && nf
                                                            .f
                                                            .as_fn_ptr()
                                                            .is_some_and(|p| std::ptr::fn_addr_eq(p, fn_call_ptr))
                                                })
                                    });
                                    if !is_fn_proto_call {
                                        return None;
                                    }
                                    let (cb_ptr, callee_env_ptr) =
                                        extract_fast_ordinary_or_closure(
                                            unsafe { ctx.vm.stack.stack.get_unchecked(base) },
                                            caller_realm_addr,
                                        )?;
                                    let cb = unsafe { &*cb_ptr };
                                    let fwd_args = call_args.saturating_sub(1);
                                    if cb.leaf_fast_path != LeafFastPath::None {
                                        let a0_opt = (fwd_args >= 1).then_some(base + 3);
                                        let a1_opt = (fwd_args >= 2).then_some(base + 4);
                                        if let Some(leaf_res) = try_exec_leaf_free_or_closure(
                                            cb_ptr,
                                            callee_env_ptr,
                                            a0_opt,
                                            a1_opt,
                                            caller_realm_addr,
                                            ic_epoch,
                                            ctx,
                                        ) {
                                            return Some(FnProtoCallPrep::ShortCircuit(leaf_res));
                                        }
                                        if callee_env_ptr.is_null() && call_args >= 1 {
                                            let mut ep = ic_epoch;
                                            if let Some(leaf_res) = try_exec_leaf_method(
                                                cb_ptr,
                                                base + 2,
                                                a0_opt,
                                                a1_opt,
                                                caller_realm_addr,
                                                &mut ep,
                                                ctx,
                                            ) {
                                                return Some(FnProtoCallPrep::ShortCircuit(
                                                    leaf_res,
                                                ));
                                            }
                                        }
                                    }
                                    let depth = (ctx.vm.frames.len() - 1)
                                        + fast_frames_len
                                        + usize::from(cur_is_fast)
                                        + ctx.vm.host_call_depth;
                                    if depth >= ctx.vm.runtime_limits.recursion_limit()
                                        || base + 2 + fwd_args + cb.register_count as usize
                                            > ctx.vm.runtime_limits.stack_size_limit()
                                        || (cur_is_fast && fast_frames_full)
                                    {
                                        return None;
                                    }
                                    let is_lexical = cb.this_mode
                                        == crate::builtins::function::ThisMode::Lexical;
                                    let is_strict = cb.flags.get().contains(CodeBlockFlags::STRICT);
                                    let new_flags = if is_lexical {
                                        CallFrameFlags::empty()
                                    } else if is_strict {
                                        CallFrameFlags::THIS_VALUE_CACHED
                                    } else if call_args == 0 {
                                        CallFrameFlags::empty()
                                    } else {
                                        let ta =
                                            unsafe { ctx.vm.stack.stack.get_unchecked(base + 2) };
                                        if ta.is_object() {
                                            CallFrameFlags::THIS_VALUE_CACHED
                                        } else if ta.is_null_or_undefined() {
                                            CallFrameFlags::empty()
                                        } else {
                                            return None;
                                        }
                                    };
                                    let stack = &mut ctx.vm.stack.stack;
                                    unsafe {
                                        let ptr = stack.as_mut_ptr();
                                        let target_val = std::ptr::read(ptr.add(base));
                                        let fn_call_val = std::ptr::read(ptr.add(base + 1));
                                        let new_this = if call_args >= 1 {
                                            std::ptr::read(ptr.add(base + 2))
                                        } else {
                                            JsValue::undefined()
                                        };
                                        std::ptr::write(ptr.add(base), new_this);
                                        std::ptr::write(ptr.add(base + 1), target_val);
                                        for i in 0..fwd_args {
                                            let v = std::ptr::read(ptr.add(base + 3 + i));
                                            std::ptr::write(ptr.add(base + 2 + i), v);
                                        }
                                        stack.set_len(base + 2 + fwd_args);
                                        drop_js_value_cold(fn_call_val);
                                    }
                                    let new_rp = base + 2 + fwd_args;
                                    fast_push_undefineds(
                                        &mut ctx.vm.stack.stack,
                                        cb.register_count as usize,
                                    );
                                    let param_count = cb.simple_param_count as usize;
                                    let entry_pc = if param_count > 0 {
                                        let n = fwd_args.min(param_count);
                                        let stack_ptr = ctx.vm.stack.stack.as_mut_ptr();
                                        for i in 0..n {
                                            let r = cb.simple_param_regs[i] as usize;
                                            unsafe {
                                                let arg = std::mem::replace(
                                                    &mut *stack_ptr.add(base + 2 + i),
                                                    JsValue::undefined(),
                                                );
                                                std::ptr::write(stack_ptr.add(new_rp + r), arg);
                                            }
                                        }
                                        param_count * 9
                                    } else {
                                        0
                                    };
                                    Some(FnProtoCallPrep::EnterFrame(
                                        new_rp,
                                        fwd_args,
                                        entry_pc,
                                        new_flags,
                                        cb_ptr,
                                        callee_env_ptr,
                                    ))
                                }
                                match try_prepare_fn_proto_call(
                                    self,
                                    base,
                                    call_args,
                                    caller_realm_addr,
                                    ic_epoch,
                                    cur_is_fast,
                                    fast_frames.len(),
                                    fast_frames.is_full(),
                                ) {
                                    Some(FnProtoCallPrep::ShortCircuit(leaf_res)) => {
                                        let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                        if rd < RET_DISCARD {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm
                                                        .stack
                                                        .stack
                                                        .as_mut_ptr()
                                                        .add(rp + rd as usize),
                                                    leaf_res,
                                                );
                                                fast_truncate_stack(&mut self.vm.stack.stack, base);
                                            }
                                            pc = next_pc + 5;
                                        } else if rd == RET_DISCARD {
                                            if leaf_res.is_pointer() {
                                                if boa_gc::finalizer_safe() {
                                                    unsafe {
                                                        leaf_res.drop_pointer_when_finalizer_safe();
                                                    }
                                                } else {
                                                    drop_js_value_cold(leaf_res);
                                                }
                                            } else {
                                                std::mem::forget(leaf_res);
                                            }
                                            unsafe {
                                                fast_truncate_stack(&mut self.vm.stack.stack, base);
                                            }
                                            pc = next_pc + 1;
                                        } else {
                                            unsafe {
                                                write_reg_cold(
                                                    self.vm.stack.stack.as_mut_ptr().add(base),
                                                    leaf_res,
                                                );
                                                fast_truncate_stack(
                                                    &mut self.vm.stack.stack,
                                                    base + 1,
                                                );
                                            }
                                            pc = next_pc;
                                        }
                                        continue;
                                    }
                                    Some(FnProtoCallPrep::EnterFrame(
                                        new_rp,
                                        fwd_args,
                                        entry_pc,
                                        new_flags,
                                        cb_ptr,
                                        callee_env_ptr,
                                    )) => {
                                        let allow_tail = cur_is_fast
                                            && !flags.contains(CallFrameFlags::CONSTRUCT);
                                        let callee_ret_dst = peek_ret_dst_tail!(
                                            bytes_ptr, bytes_len, next_pc, allow_tail
                                        );
                                        if cur_is_fast {
                                            unsafe {
                                                fast_frames.push_unchecked(FastFrame {
                                                    fp: fp as u32,
                                                    this_slot: this_slot as u32,
                                                    rp: rp as u32,
                                                    arg_count: arg_count as u32,
                                                    pc: next_pc as u32,
                                                    ret_dst,
                                                    loop_iteration_count: loop_iter,
                                                    code_block: code_block_ptr,
                                                    func_bits: cur_func_bits,
                                                    env_ptr: cur_env_ptr,
                                                    flags,
                                                });
                                            }
                                        } else {
                                            let caller = unsafe {
                                                self.vm.frames.last_mut().unwrap_unchecked()
                                            };
                                            caller.pc = next_pc as u32;
                                            caller.loop_iteration_count = loop_iter;
                                            cur_is_fast = true;
                                        }
                                        if !self.vm.return_value.is_undefined() {
                                            unsafe {
                                                write_reg_cold(
                                                    &raw mut self.vm.return_value,
                                                    JsValue::undefined(),
                                                );
                                            }
                                        }
                                        fp = base;
                                        this_slot = base;
                                        rp = new_rp;
                                        arg_count = fwd_args;
                                        pc = entry_pc;
                                        ret_dst = callee_ret_dst;
                                        loop_iter = 0;
                                        flags = new_flags;
                                        code_block_ptr = cb_ptr;
                                        cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                                        cur_env_ptr = callee_env_ptr;
                                        let bytes = unsafe { &(*cb_ptr).bytecode.bytes };
                                        bytes_ptr = bytes.as_ptr();
                                        bytes_len = bytes.len();
                                        continue;
                                    }
                                    None => {}
                                }
                            }

                            if let Some(fast_native) = extract_fast_native(
                                unsafe { self.vm.stack.stack.get_unchecked(base + 1) },
                                caller_realm_addr,
                            ) {
                                let fast_res = match fast_native {
                                    crate::native_function::FastNativeDispatch::Slice(f)
                                        if !cur_is_fast && call_args <= 4 =>
                                    {
                                        if !fast_locators.is_empty() {
                                            flush_fast_locators(&mut self.vm, &mut fast_locators);
                                        }
                                        let mut arg_buf: [JsValue; 4] = [
                                            JsValue::undefined(),
                                            JsValue::undefined(),
                                            JsValue::undefined(),
                                            JsValue::undefined(),
                                        ];
                                        let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                                        for i in 0..call_args {
                                            arg_buf[i] = unsafe {
                                                std::ptr::replace(
                                                    stack_ptr.add(base + 2 + i),
                                                    JsValue::undefined(),
                                                )
                                            };
                                        }
                                        unsafe {
                                            fast_truncate_stack(&mut self.vm.stack.stack, base);
                                        }
                                        let caller =
                                            unsafe { self.vm.frames.last_mut().unwrap_unchecked() };
                                        caller.pc = next_pc as u32;
                                        caller.loop_iteration_count = loop_iter;
                                        let r = f(&arg_buf[..call_args], self);
                                        ic_epoch = boa_gc::collection_epoch();
                                        Some((true, r))
                                    }
                                    other => {
                                        let a0 = (call_args >= 1).then(|| unsafe {
                                            self.vm.stack.stack.get_unchecked(base + 2)
                                        });
                                        let a1 = (call_args >= 2).then(|| unsafe {
                                            self.vm.stack.stack.get_unchecked(base + 3)
                                        });
                                        let a2 = (call_args >= 3).then(|| unsafe {
                                            self.vm.stack.stack.get_unchecked(base + 4)
                                        });
                                        other.try_call_no_ctx(a0, a1, a2).map(|r| (false, r))
                                    }
                                };
                                if let Some((already_truncated, res)) = fast_res {
                                    if !already_truncated {
                                        unsafe {
                                            fast_truncate_stack(&mut self.vm.stack.stack, base);
                                        }
                                    }
                                    match res {
                                        Ok(val) => {
                                            let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                            if rd < RET_DISCARD {
                                                unsafe {
                                                    write_reg_cold(
                                                        self.vm
                                                            .stack
                                                            .stack
                                                            .as_mut_ptr()
                                                            .add(rp + rd as usize),
                                                        val,
                                                    );
                                                }
                                                pc = next_pc + 5;
                                            } else if rd == RET_DISCARD {
                                                if val.is_pointer() {
                                                    drop_js_value_cold(val);
                                                } else {
                                                    std::mem::forget(val);
                                                }
                                                pc = next_pc + 1;
                                            } else {
                                                self.vm.stack.stack.push(val);
                                                pc = next_pc;
                                            }
                                            continue;
                                        }
                                        Err(err) => {
                                            if cur_is_fast {
                                                materialize_fast_frames(
                                                    &mut self.vm,
                                                    &mut fast_frames,
                                                    FastFrame {
                                                        fp: fp as u32,
                                                        this_slot: this_slot as u32,
                                                        rp: rp as u32,
                                                        arg_count: arg_count as u32,
                                                        pc: next_pc as u32,
                                                        ret_dst,
                                                        loop_iteration_count: loop_iter,
                                                        code_block: code_block_ptr,
                                                        func_bits: cur_func_bits,
                                                        env_ptr: cur_env_ptr,
                                                        flags,
                                                    },
                                                    &mut fast_locators,
                                                    &mut fast_iterators,
                                                );
                                            } else {
                                                if !fast_locators.is_empty() {
                                                    flush_fast_locators(
                                                        &mut self.vm,
                                                        &mut fast_locators,
                                                    );
                                                }
                                                let caller = unsafe {
                                                    self.vm.frames.last_mut().unwrap_unchecked()
                                                };
                                                caller.pc = next_pc as u32;
                                                caller.loop_iteration_count = loop_iter;
                                            }
                                            let err = err.inject_realm(self.realm().clone());
                                            if let ControlFlow::Break(val) = self.handle_error(err)
                                            {
                                                return val;
                                            }
                                            continue 'reload_frame;
                                        }
                                    }
                                }
                            }

                            if let Some(res) = opcode::Call::try_fast_native_call(call_args, self) {
                                ic_epoch = boa_gc::collection_epoch();
                                match res {
                                    Ok(()) => {
                                        let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                        if rd < RET_DISCARD {
                                            let val = self.vm.stack.pop();
                                            unsafe {
                                                *self
                                                    .vm
                                                    .stack
                                                    .stack
                                                    .get_unchecked_mut(rp + rd as usize) = val;
                                            }
                                            pc = next_pc + 5;
                                        } else if rd == RET_DISCARD {
                                            self.vm.stack.pop();
                                            pc = next_pc + 1;
                                        } else {
                                            pc = next_pc;
                                        }
                                        continue;
                                    }
                                    Err(err) => {
                                        if cur_is_fast {
                                            materialize_fast_frames(
                                                &mut self.vm,
                                                &mut fast_frames,
                                                FastFrame {
                                                    fp: fp as u32,
                                                    this_slot: this_slot as u32,
                                                    rp: rp as u32,
                                                    arg_count: arg_count as u32,
                                                    pc: next_pc as u32,
                                                    ret_dst,
                                                    loop_iteration_count: loop_iter,
                                                    code_block: code_block_ptr,
                                                    func_bits: cur_func_bits,
                                                    env_ptr: cur_env_ptr,
                                                    flags,
                                                },
                                                &mut fast_locators,
                                                &mut fast_iterators,
                                            );
                                        } else {
                                            if !fast_locators.is_empty() {
                                                flush_fast_locators(
                                                    &mut self.vm,
                                                    &mut fast_locators,
                                                );
                                            }
                                            let caller = unsafe {
                                                self.vm.frames.last_mut().unwrap_unchecked()
                                            };
                                            caller.pc = next_pc as u32;
                                            caller.loop_iteration_count = loop_iter;
                                        }
                                        if let ControlFlow::Break(val) = self.handle_error(err) {
                                            return val;
                                        }
                                        continue 'reload_frame;
                                    }
                                }
                            }
                        }
                        Opcode::New => {
                            let call_args = read_u32!(bytes_ptr, pc + 1) as usize;
                            safepoint!(safepoint_ticks);
                            let next_pc = pc + 5;
                            let stack_len = self.vm.stack.stack.len();
                            let base = stack_len - call_args - 2;
                            let caller_realm_addr = self.vm.frame().realm.addr() as usize;

                            // Fast path 1: `new Array()` with 0 arguments.
                            if call_args == 0 {
                                let is_array_ctor =
                                    unsafe { self.vm.stack.stack.get_unchecked(base + 1) }
                                        .as_object_borrowed()
                                        .is_some_and(|ctor_obj| {
                                            let arr_ctor = self
                                                .vm
                                                .frame()
                                                .realm
                                                .intrinsics()
                                                .constructors()
                                                .array()
                                                .constructor();
                                            JsObject::equals(&ctor_obj, &arr_ctor)
                                        });
                                if is_array_ctor {
                                    let arr: JsValue = self
                                        .vm
                                        .frame()
                                        .realm
                                        .intrinsics()
                                        .templates()
                                        .array()
                                        .create(crate::builtins::Array, [JsValue::new(0)])
                                        .into();
                                    ic_epoch = boa_gc::collection_epoch();
                                    let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                    if rd < RET_DISCARD {
                                        unsafe {
                                            *self
                                                .vm
                                                .stack
                                                .stack
                                                .get_unchecked_mut(rp + rd as usize) = arr;
                                            fast_truncate_stack(&mut self.vm.stack.stack, base);
                                        }
                                        pc = next_pc + 5;
                                    } else if rd == RET_DISCARD {
                                        unsafe {
                                            fast_truncate_stack(&mut self.vm.stack.stack, base);
                                        }
                                        pc = next_pc + 1;
                                    } else {
                                        unsafe {
                                            *self.vm.stack.stack.get_unchecked_mut(base) = arr;
                                            fast_truncate_stack(&mut self.vm.stack.stack, base + 1);
                                        }
                                        pc = next_pc;
                                    }
                                    continue;
                                }
                            }

                            // Fast path 2: OrdinaryFunction constructor with cached instance shape
                            // (including zero-frame `LeafCtorFastPath` for simple `this.x = a; ...`).
                            enum FastCtorKind {
                                Leaf(crate::object::shape::Shape, LeafCtorFastPath),
                                Framed(*const CodeBlock, u32, crate::object::shape::Shape, u8),
                            }
                            let fast_ctor: Option<FastCtorKind> = {
                                let ctor_val =
                                    unsafe { self.vm.stack.stack.get_unchecked(base + 1) };
                                ctor_val.as_object_borrowed().and_then(|ctor_obj| {
                                    let ordinary_construct: fn(
                                        &JsObject,
                                        usize,
                                        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                    ) -> JsResult<crate::object::internal_methods::CallValue> =
                                        crate::builtins::function::function_construct;
                                    if !std::ptr::fn_addr_eq(
                                        ctor_obj.vtable().__construct__,
                                        ordinary_construct,
                                    ) {
                                        return None;
                                    }
                                    // Fast borrow-free hit path for already-cached OrdinaryFunction constructors.
                                    let cached_hit: Option<FastCtorKind> = unsafe {
                                        ctor_obj.with_ref_fast(|erased| {
                                            let typed: &crate::object::Object<
                                                crate::builtins::function::OrdinaryFunction,
                                            > = &*std::ptr::from_ref(erased).cast();
                                            let function = typed.data();
                                            if function.code.is_lazy()
                                                || function.code.is_derived_constructor()
                                                || function.code.has_binding_identifier()
                                                || function.code.has_function_scope()
                                                || !function.environments.is_empty()
                                                || function.has_instance_elements()
                                                || function.realm().addr() as usize
                                                    != caller_realm_addr
                                            {
                                                return None;
                                            }
                                            if function.code.leaf_ctor.count > 0 {
                                                if let Some(leaf_shape) = function
                                                    .cached_leaf_ctor_shape_for_erased(
                                                        erased, ic_epoch,
                                                    )
                                                    && verify_leaf_ctor_new_arrays(
                                                        &*function.code,
                                                        &function.code.leaf_ctor,
                                                        ic_epoch,
                                                        self,
                                                    )
                                                {
                                                    return Some(FastCtorKind::Leaf(
                                                        leaf_shape,
                                                        function.code.leaf_ctor,
                                                    ));
                                                }
                                            }
                                            if let Some(shape) = function
                                                .cached_instance_shape_for_erased(erased, ic_epoch)
                                            {
                                                let cb_ptr: *const CodeBlock = &*function.code;
                                                return Some(FastCtorKind::Framed(
                                                    cb_ptr,
                                                    function.code.register_count,
                                                    shape,
                                                    function.expected_props.get(),
                                                ));
                                            }
                                            None
                                        })
                                    };
                                    if cached_hit.is_some() {
                                        return cached_hit;
                                    }
                                    let function = ctor_obj.downcast_ref::<
                                        crate::builtins::function::OrdinaryFunction,
                                    >()?;
                                    if function.code.is_lazy()
                                        || function.code.is_derived_constructor()
                                        || function.code.has_binding_identifier()
                                        || function.code.has_function_scope()
                                        || !function.environments.is_empty()
                                        || function.has_instance_elements()
                                        || function.realm().addr() as usize != caller_realm_addr
                                    {
                                        return None;
                                    }
                                    let (initial_shape, leaf_shape, _) = function
                                        .refresh_cached_instance_shape(
                                            &ctor_obj,
                                            self.root_shape(),
                                        )?;
                                    ic_epoch = boa_gc::collection_epoch();
                                    if let Some(ls) = leaf_shape
                                        && verify_leaf_ctor_new_arrays(
                                            &*function.code,
                                            &function.code.leaf_ctor,
                                            ic_epoch,
                                            self,
                                        )
                                    {
                                        return Some(FastCtorKind::Leaf(
                                            ls,
                                            function.code.leaf_ctor,
                                        ));
                                    }
                                    let cb_ptr: *const CodeBlock = &*function.code;
                                    Some(FastCtorKind::Framed(
                                        cb_ptr,
                                        function.code.register_count,
                                        initial_shape,
                                        function.expected_props.get(),
                                    ))
                                })
                            };

                            match fast_ctor {
                                Some(FastCtorKind::Leaf(leaf_shape, leaf_ctor)) => {
                                    let n = leaf_ctor.count as usize;
                                    let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                                    let eval_arg = |i: usize| -> JsValue {
                                        match leaf_ctor.args[i] {
                                            LeafCtorArg::Undefined => JsValue::undefined(),
                                            LeafCtorArg::Null => JsValue::null(),
                                            LeafCtorArg::Bool(b) => JsValue::new(b),
                                            LeafCtorArg::I8(x) => JsValue::new(i32::from(x)),
                                            LeafCtorArg::NewEmptyArray => self
                                                .vm
                                                .frame()
                                                .realm
                                                .intrinsics()
                                                .templates()
                                                .array()
                                                .create(crate::builtins::Array, [JsValue::new(0)])
                                                .into(),
                                            LeafCtorArg::Param(p) => {
                                                let pi = p as usize;
                                                if pi < call_args {
                                                    if (leaf_ctor.take_mask & (1 << i)) != 0 {
                                                        unsafe {
                                                            std::ptr::replace(
                                                                stack_ptr.add(base + 2 + pi),
                                                                JsValue::undefined(),
                                                            )
                                                        }
                                                    } else {
                                                        unsafe {
                                                            (&*stack_ptr.add(base + 2 + pi)).clone()
                                                        }
                                                    }
                                                } else {
                                                    JsValue::undefined()
                                                }
                                            }
                                        }
                                    };
                                    let storage = if n <= crate::object::INLINE_STORAGE_CAPACITY {
                                        let mut slots = [const { JsValue::undefined() };
                                            crate::object::INLINE_STORAGE_CAPACITY];
                                        for (i, slot) in slots.iter_mut().take(n).enumerate() {
                                            *slot = eval_arg(i);
                                        }
                                        crate::object::ObjectStorage::from_inline(n as u8, slots)
                                    } else {
                                        let mut vec = Vec::with_capacity(n);
                                        for i in 0..n {
                                            vec.push(eval_arg(i));
                                        }
                                        crate::object::ObjectStorage::Heap(vec)
                                    };
                                    let this_obj: JsValue = JsObject::from_shape_storage_and_data(
                                        leaf_shape,
                                        storage,
                                        crate::builtins::OrdinaryObject,
                                    )
                                    .upcast()
                                    .into();
                                    ic_epoch = boa_gc::collection_epoch();
                                    let all_args_taken = call_args <= 2
                                        && n == call_args
                                        && leaf_ctor.take_mask == ((1u8 << call_args) - 1)
                                        && (0..call_args).all(|i| {
                                            matches!(leaf_ctor.args[i], LeafCtorArg::Param(p) if p as usize == i)
                                        });
                                    let rd = peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                    if rd < RET_DISCARD {
                                        unsafe {
                                            let sp = self.vm.stack.stack.as_mut_ptr();
                                            write_reg_cold(sp.add(rp + rd as usize), this_obj);
                                            if all_args_taken
                                                && !(*sp.add(base)).is_pointer()
                                                && boa_gc::finalizer_safe()
                                            {
                                                let ctor_v = std::ptr::read(sp.add(base + 1));
                                                self.vm.stack.stack.set_len(base);
                                                ctor_v.drop_pointer_when_finalizer_safe();
                                            } else {
                                                fast_truncate_stack(&mut self.vm.stack.stack, base);
                                            }
                                        }
                                        pc = next_pc + 5;
                                    } else if rd == RET_DISCARD {
                                        if this_obj.is_pointer() {
                                            if boa_gc::finalizer_safe() {
                                                unsafe {
                                                    this_obj.drop_pointer_when_finalizer_safe();
                                                }
                                            } else {
                                                drop_js_value_cold(this_obj);
                                            }
                                        } else {
                                            std::mem::forget(this_obj);
                                        }
                                        unsafe {
                                            fast_truncate_stack(&mut self.vm.stack.stack, base);
                                        }
                                        pc = next_pc + 1;
                                    } else {
                                        unsafe {
                                            let sp = self.vm.stack.stack.as_mut_ptr();
                                            write_reg_cold(sp.add(base), this_obj);
                                            if all_args_taken && boa_gc::finalizer_safe() {
                                                let ctor_v = std::ptr::read(sp.add(base + 1));
                                                self.vm.stack.stack.set_len(base + 1);
                                                ctor_v.drop_pointer_when_finalizer_safe();
                                            } else {
                                                fast_truncate_stack(
                                                    &mut self.vm.stack.stack,
                                                    base + 1,
                                                );
                                            }
                                        }
                                        pc = next_pc;
                                    }
                                    continue;
                                }
                                Some(FastCtorKind::Framed(
                                    callee_cb,
                                    reg_count,
                                    shape,
                                    expected_props,
                                )) => {
                                    let depth = (self.vm.frames.len() - 1)
                                        + fast_frames.len()
                                        + usize::from(cur_is_fast)
                                        + self.vm.host_call_depth;
                                    if depth < self.vm.runtime_limits.recursion_limit()
                                        && stack_len + reg_count as usize
                                            <= self.vm.runtime_limits.stack_size_limit()
                                        && (!cur_is_fast || !fast_frames.is_full())
                                    {
                                        let callee_ret_dst =
                                            peek_ret_dst!(bytes_ptr, bytes_len, next_pc);
                                        let this_obj = if (expected_props as usize)
                                            > crate::object::INLINE_STORAGE_CAPACITY
                                        {
                                            JsObject::from_shape_storage_and_data(
                                                shape,
                                                crate::object::ObjectStorage::Heap(
                                                    Vec::with_capacity(expected_props as usize),
                                                ),
                                                crate::builtins::OrdinaryObject,
                                            )
                                            .upcast()
                                        } else {
                                            JsObject::from_shape_and_data(
                                                shape,
                                                crate::builtins::OrdinaryObject,
                                            )
                                            .upcast()
                                        };
                                        ic_epoch = boa_gc::collection_epoch();
                                        unsafe {
                                            *self.vm.stack.stack.get_unchecked_mut(base) =
                                                this_obj.into();
                                        }
                                        if cur_is_fast {
                                            unsafe {
                                                fast_frames.push_unchecked(FastFrame {
                                                    fp: fp as u32,
                                                    this_slot: this_slot as u32,
                                                    rp: rp as u32,
                                                    arg_count: arg_count as u32,
                                                    pc: next_pc as u32,
                                                    ret_dst,
                                                    loop_iteration_count: loop_iter,
                                                    code_block: code_block_ptr,
                                                    func_bits: cur_func_bits,
                                                    env_ptr: cur_env_ptr,
                                                    flags,
                                                });
                                            }
                                        } else {
                                            let caller = unsafe {
                                                self.vm.frames.last_mut().unwrap_unchecked()
                                            };
                                            caller.pc = next_pc as u32;
                                            caller.loop_iteration_count = loop_iter;
                                            cur_is_fast = true;
                                        }
                                        if !self.vm.return_value.is_undefined() {
                                            unsafe {
                                                write_reg_cold(
                                                    &raw mut self.vm.return_value,
                                                    JsValue::undefined(),
                                                );
                                            }
                                        }
                                        let new_rp = stack_len;
                                        fast_push_undefineds(
                                            &mut self.vm.stack.stack,
                                            reg_count as usize,
                                        );
                                        let cb = unsafe { &*callee_cb };
                                        let param_count = cb.simple_param_count as usize;
                                        let entry_pc = if param_count > 0 {
                                            let n = call_args.min(param_count);
                                            let stack_ptr = self.vm.stack.stack.as_mut_ptr();
                                            for i in 0..n {
                                                let r = cb.simple_param_regs[i] as usize;
                                                unsafe {
                                                    let arg = std::mem::replace(
                                                        &mut *stack_ptr.add(base + 2 + i),
                                                        JsValue::undefined(),
                                                    );
                                                    std::ptr::write(stack_ptr.add(new_rp + r), arg);
                                                }
                                            }
                                            param_count * 9
                                        } else {
                                            0
                                        };
                                        fp = base;
                                        this_slot = base;
                                        rp = new_rp;
                                        arg_count = call_args;
                                        pc = entry_pc;
                                        ret_dst = callee_ret_dst;
                                        loop_iter = 0;
                                        flags = CallFrameFlags::CONSTRUCT
                                            | CallFrameFlags::THIS_VALUE_CACHED;
                                        code_block_ptr = callee_cb;
                                        cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                                        cur_env_ptr = std::ptr::null();
                                        let bytes = &cb.bytecode.bytes;
                                        bytes_ptr = bytes.as_ptr();
                                        bytes_len = bytes.len();
                                        continue;
                                    }
                                }
                                None => {}
                            }
                        }
                        Opcode::CheckReturn => {
                            if !flags.contains(CallFrameFlags::CONSTRUCT) {
                                if cur_is_fast
                                    && pc + 1 < bytes_len
                                    && unsafe { *bytes_ptr.add(pc + 1) } == Opcode::Return as u8
                                {
                                    {
                                        fast_ret_val.write(self.vm.take_return_value());
                                        fast_ret_ready = true;
                                    }
                                } else {
                                    pc += 1;
                                    continue;
                                }
                            } else if cur_is_fast {
                                // FastFrame constructors are always non-derived with `THIS_VALUE_CACHED`.
                                if pc + 1 < bytes_len
                                    && unsafe { *bytes_ptr.add(pc + 1) } == Opcode::Return as u8
                                {
                                    let rv = self.vm.take_return_value();
                                    let result = if rv.is_object() {
                                        rv
                                    } else {
                                        let this_res = std::mem::take(unsafe {
                                            self.vm.stack.stack.get_unchecked_mut(fp)
                                        });
                                        if let Some(res_obj) = this_res.as_object_borrowed()
                                            && let Some(ctor_obj) =
                                                unsafe { self.vm.stack.stack.get_unchecked(fp + 1) }
                                                    .as_object_borrowed()
                                        {
                                            let n = unsafe {
                                                res_obj.as_ref_fast().properties().storage.len()
                                            };
                                            if n > crate::object::INLINE_STORAGE_CAPACITY
                                                && n <= 32
                                                && let Some(func) = ctor_obj
                                                    .downcast_ref::<
                                                        crate::builtins::function::OrdinaryFunction,
                                                    >()
                                                && n > func.expected_props.get() as usize
                                            {
                                                func.expected_props.set(n as u8);
                                            }
                                        }
                                        this_res
                                    };
                                    {
                                        fast_ret_val.write(result);
                                        fast_ret_ready = true;
                                    }
                                } else {
                                    if !self.vm.return_value.is_object() {
                                        self.vm.return_value = unsafe {
                                            self.vm.stack.stack.get_unchecked(fp).clone()
                                        };
                                    }
                                    pc += 1;
                                    continue;
                                }
                            }
                        }
                        Opcode::ReturnValue => {
                            let src = read_u32!(bytes_ptr, pc + 1) as usize;
                            if cur_is_fast {
                                let mut result = std::mem::take(unsafe {
                                    self.vm.stack.stack.get_unchecked_mut(rp + src)
                                });
                                if flags.contains(CallFrameFlags::CONSTRUCT) && !result.is_object()
                                {
                                    result = std::mem::take(unsafe {
                                        self.vm.stack.stack.get_unchecked_mut(fp)
                                    });
                                }
                                {
                                    fast_ret_val.write(result);
                                    fast_ret_ready = true;
                                }
                            } else if !flags.intersects(
                                CallFrameFlags::CONSTRUCT
                                    | CallFrameFlags::EXIT_EARLY
                                    | CallFrameFlags::REUSE_ON_RETURN,
                            ) {
                                let result = std::mem::take(unsafe {
                                    self.vm.stack.stack.get_unchecked_mut(rp + src)
                                });
                                let popped = self.vm.frames.pop().expect("frame must exist");
                                let caller_rp = self.vm.frame().rp as usize;
                                if popped.direct_ret_dst == CallFrame::DIRECT_RET_STACK {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(fp),
                                            result,
                                        );
                                        fast_truncate_stack(&mut self.vm.stack.stack, fp + 1);
                                    }
                                } else if popped.direct_ret_dst == CallFrame::DIRECT_RET_DISCARD {
                                    if result.is_pointer() {
                                        drop_js_value_cold(result);
                                    } else {
                                        std::mem::forget(result);
                                    }
                                    unsafe {
                                        fast_truncate_stack(&mut self.vm.stack.stack, fp);
                                    }
                                } else {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm
                                                .stack
                                                .stack
                                                .as_mut_ptr()
                                                .add(caller_rp + popped.direct_ret_dst as usize),
                                            result,
                                        );
                                        fast_truncate_stack(&mut self.vm.stack.stack, fp);
                                    }
                                }
                                let frame = self.vm.frame();
                                fp = frame.fp as usize;
                                this_slot = fp;
                                rp = caller_rp;
                                arg_count = frame.argument_count as usize;
                                pc = frame.pc as usize;
                                loop_iter = frame.loop_iteration_count;
                                flags = frame.flags;
                                code_block_ptr = &*frame.code_block;
                                let bytes = &frame.code_block.bytecode.bytes;
                                bytes_ptr = bytes.as_ptr();
                                bytes_len = bytes.len();
                                continue;
                            }
                        }
                        Opcode::DefineOwnPropertyByName => {
                            #[inline(never)]
                            fn try_define_own_prop_fast(
                                ctx: &mut Context,
                                obj_slot: usize,
                                val_slot: usize,
                                cb_ptr: *const CodeBlock,
                                name_idx: usize,
                                ic_epoch: &mut u64,
                            ) -> bool {
                                let obj_opt = unsafe {
                                    ctx.vm
                                        .stack
                                        .stack
                                        .get_unchecked(obj_slot)
                                        .as_object_borrowed()
                                };
                                let Some(obj_ref) = obj_opt else {
                                    return false;
                                };
                                if !std::ptr::fn_addr_eq(
                                    obj_ref.vtable().__define_own_property__,
                                    crate::object::internal_methods::ORDINARY_INTERNAL_METHODS
                                        .__define_own_property__,
                                ) || !obj_ref.is::<crate::builtins::OrdinaryObject>()
                                {
                                    return false;
                                }
                                let name_str = unsafe { (*cb_ptr).constant_string(name_idx) };
                                if crate::builtins::OrdinaryObject::parse_array_index_str(&name_str)
                                    .is_some()
                                {
                                    return false;
                                }
                                let val =
                                    unsafe { ctx.vm.stack.stack.get_unchecked(val_slot).clone() };
                                let mut obj_mut = obj_ref.borrow_mut();
                                let key = crate::property::PropertyKey::String(name_str);
                                let attrs = SlotAttributes::WRITABLE
                                    | SlotAttributes::ENUMERABLE
                                    | SlotAttributes::CONFIGURABLE;
                                let props = obj_mut.properties_mut();
                                if let Some(slot) = props.shape.lookup(&key) {
                                    if slot.attributes == attrs {
                                        props.storage[slot.index as usize] = val;
                                        return true;
                                    }
                                    return false;
                                }
                                if !obj_mut.extensible {
                                    return false;
                                }
                                let tkey = crate::object::shape::shared_shape::TransitionKey {
                                    property_key: key,
                                    attributes: attrs,
                                };
                                let is_proto = obj_mut.is_prototype.get();
                                let props = obj_mut.properties_mut();
                                props.shape = props.shape.insert_property_transition(tkey);
                                props.storage.push(val);
                                if is_proto {
                                    boa_gc::bump_collection_epoch();
                                    *ic_epoch = boa_gc::collection_epoch();
                                }
                                true
                            }
                            let obj_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let val_r = read_u32!(bytes_ptr, pc + 5) as usize;
                            let name_idx = read_u32!(bytes_ptr, pc + 9) as usize;
                            if try_define_own_prop_fast(
                                self,
                                rp + obj_r,
                                rp + val_r,
                                code_block_ptr,
                                name_idx,
                                &mut ic_epoch,
                            ) {
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::GetIterator => {
                            let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            let arr_opt = unsafe {
                                self.vm.stack.stack.get_unchecked(rp + val_r).as_object()
                            }
                            .filter(|o| {
                                o.is_array()
                                    && unsafe { o.as_ref_fast().shape().to_addr_usize() }
                                        == self
                                            .vm
                                            .frame()
                                            .realm
                                            .intrinsics()
                                            .templates()
                                            .array()
                                            .shape()
                                            .to_addr_usize()
                            });
                            if let Some(arr_obj) = arr_opt
                                && crate::builtins::OrdinaryObject::array_iter_next_if_intrinsic(
                                    self,
                                    ic_epoch,
                                    caller_realm_addr,
                                )
                                .is_some()
                            {
                                let record =
                                    crate::builtins::iterable::IteratorRecord::new_fast_array(
                                        arr_obj,
                                    );
                                if cur_is_fast {
                                    let fast_depth = (fast_frames.len() + 1) as u16;
                                    fast_iterators.push((fast_depth, record));
                                } else {
                                    unsafe {
                                        self.vm
                                            .frames
                                            .last_mut()
                                            .unwrap_unchecked()
                                            .iterators
                                            .push(record);
                                    }
                                }
                                pc += 5;
                                continue;
                            }
                        }
                        Opcode::CreateForInIterator => {
                            let val_r = read_u32!(bytes_ptr, pc + 1) as usize;
                            if let Some(obj) =
                                unsafe { self.vm.stack.stack.get_unchecked(rp + val_r).as_object() }
                            {
                                if cur_is_fast {
                                    let fast_depth = (fast_frames.len() + 1) as u16;
                                    let record = crate::builtins::object::for_in_iterator::ForInIterator::create_for_in_record(
                                        obj, self,
                                    );
                                    if record.is_fast_for_in() {
                                        fast_iterators.push((fast_depth, record));
                                        pc += 5;
                                        continue;
                                    }
                                } else {
                                    let record = crate::builtins::object::for_in_iterator::ForInIterator::create_for_in_record(
                                        obj, self,
                                    );
                                    unsafe {
                                        self.vm
                                            .frames
                                            .last_mut()
                                            .unwrap_unchecked()
                                            .iterators
                                            .push(record);
                                    }
                                    pc += 5;
                                    continue;
                                }
                            }
                        }
                        Opcode::IteratorNext => {
                            if cur_is_fast {
                                let fast_depth = (fast_frames.len() + 1) as u16;
                                let stepped = if let Some((d, it)) = fast_iterators.last_mut()
                                    && *d == fast_depth
                                {
                                    if it.is_fast_for_in() {
                                        it.try_step_fast_for_in_inline(
                                            ic_epoch,
                                            &self.vm.prop_key_cache,
                                        )
                                    } else if it.is_fast_array() {
                                        it.try_step_fast_array_inline(self)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                if stepped.is_some() {
                                    pc += 1;
                                    continue;
                                }
                            } else {
                                let stepped = if let Some(it) = self
                                    .vm
                                    .frames
                                    .last_mut()
                                    .and_then(|f| f.iterators.last_mut())
                                {
                                    it.try_step_fast_for_in_inline(
                                        ic_epoch,
                                        &self.vm.prop_key_cache,
                                    )
                                } else {
                                    None
                                };
                                if stepped.is_some() {
                                    pc += 1;
                                    continue;
                                }
                                let arr_stepped = {
                                    let mut it_opt =
                                        self.vm.frames.last_mut().and_then(|f| f.iterators.pop());
                                    if let Some(mut it) = it_opt.take() {
                                        let res = it.try_step_fast_array_inline(self);
                                        unsafe {
                                            self.vm
                                                .frames
                                                .last_mut()
                                                .unwrap_unchecked()
                                                .iterators
                                                .push(it);
                                        }
                                        res
                                    } else {
                                        None
                                    }
                                };
                                if arr_stepped.is_some() {
                                    pc += 1;
                                    continue;
                                }
                            }
                        }
                        Opcode::IteratorDone => {
                            let done_opt = if cur_is_fast {
                                let fast_depth = (fast_frames.len() + 1) as u16;
                                fast_iterators
                                    .last()
                                    .filter(|(d, _)| *d == fast_depth)
                                    .map(|(_, it)| it.done())
                            } else {
                                self.vm
                                    .frames
                                    .last()
                                    .and_then(|f| f.iterators.last())
                                    .map(|it| it.done())
                            };
                            if let Some(done) = done_opt {
                                let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                                unsafe {
                                    write_reg_cold(
                                        self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                        JsValue::new(done),
                                    );
                                }
                                pc += 5;
                                continue;
                            }
                        }
                        Opcode::IteratorValue => {
                            let val_opt = if cur_is_fast {
                                let fast_depth = (fast_frames.len() + 1) as u16;
                                fast_iterators
                                    .last()
                                    .filter(|(d, _)| *d == fast_depth)
                                    .and_then(|(_, it)| it.fast_inline_value())
                            } else {
                                self.vm
                                    .frames
                                    .last()
                                    .and_then(|f| f.iterators.last())
                                    .and_then(|it| it.fast_inline_value())
                            };
                            if let Some(val) = val_opt {
                                let dst = read_u32!(bytes_ptr, pc + 1) as usize;
                                unsafe {
                                    write_reg_cold(
                                        self.vm.stack.stack.as_mut_ptr().add(rp + dst),
                                        val,
                                    );
                                }
                                pc += 5;
                                continue;
                            }
                        }
                        Opcode::IteratorReturn => {
                            if cur_is_fast {
                                let fast_depth = (fast_frames.len() + 1) as u16;
                                let can_fast_pop = fast_iterators.last().is_some_and(|(d, it)| {
                                    *d == fast_depth
                                        && (it.is_fast_for_in()
                                            || it.done()
                                            || (it.is_fast_array()
                                                && crate::builtins::OrdinaryObject::array_iter_next_if_intrinsic(
                                                    self,
                                                    ic_epoch,
                                                    caller_realm_addr,
                                                )
                                                .is_some()))
                                });
                                if can_fast_pop {
                                    let called = read_u32!(bytes_ptr, pc + 5) as usize;
                                    if let Some((_, mut it)) = fast_iterators.pop() {
                                        it.recycle_fast_for_in(&self.vm);
                                    }
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + called),
                                            JsValue::new(false),
                                        );
                                    }
                                    pc += 9;
                                    continue;
                                }
                            } else {
                                let can_fast_pop = self
                                    .vm
                                    .frames
                                    .last()
                                    .and_then(|f| f.iterators.last())
                                    .is_none_or(|it| {
                                        it.done()
                                            || it.is_fast_for_in()
                                            || (it.is_fast_array()
                                                && crate::builtins::OrdinaryObject::array_iter_next_if_intrinsic(
                                                    self,
                                                    ic_epoch,
                                                    caller_realm_addr,
                                                )
                                                .is_some())
                                    });
                                if can_fast_pop {
                                    let called = read_u32!(bytes_ptr, pc + 5) as usize;
                                    if let Some(mut it) =
                                        self.vm.frames.last_mut().and_then(|f| f.iterators.pop())
                                    {
                                        it.recycle_fast_for_in(&self.vm);
                                    }
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(rp + called),
                                            JsValue::new(false),
                                        );
                                    }
                                    pc += 9;
                                    continue;
                                }
                            }
                        }
                        Opcode::Return => {
                            if cur_is_fast {
                                {
                                    fast_ret_val.write(self.vm.take_return_value());
                                    fast_ret_ready = true;
                                }
                            } else if !flags.intersects(
                                CallFrameFlags::EXIT_EARLY | CallFrameFlags::REUSE_ON_RETURN,
                            ) {
                                let result = self.vm.take_return_value();
                                let popped = self.vm.frames.pop().expect("frame must exist");
                                let caller_rp = self.vm.frame().rp as usize;
                                if popped.direct_ret_dst == CallFrame::DIRECT_RET_STACK {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm.stack.stack.as_mut_ptr().add(fp),
                                            result,
                                        );
                                        fast_truncate_stack(&mut self.vm.stack.stack, fp + 1);
                                    }
                                } else if popped.direct_ret_dst == CallFrame::DIRECT_RET_DISCARD {
                                    if result.is_pointer() {
                                        drop_js_value_cold(result);
                                    } else {
                                        std::mem::forget(result);
                                    }
                                    unsafe {
                                        fast_truncate_stack(&mut self.vm.stack.stack, fp);
                                    }
                                } else {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm
                                                .stack
                                                .stack
                                                .as_mut_ptr()
                                                .add(caller_rp + popped.direct_ret_dst as usize),
                                            result,
                                        );
                                        fast_truncate_stack(&mut self.vm.stack.stack, fp);
                                    }
                                }
                                let frame = self.vm.frame();
                                fp = frame.fp as usize;
                                this_slot = fp;
                                rp = caller_rp;
                                arg_count = frame.argument_count as usize;
                                pc = frame.pc as usize;
                                loop_iter = frame.loop_iteration_count;
                                flags = frame.flags;
                                code_block_ptr = &*frame.code_block;
                                let bytes = &frame.code_block.bytecode.bytes;
                                bytes_ptr = bytes.as_ptr();
                                bytes_len = bytes.len();
                                continue;
                            }
                        }
                        _ => {}
                    }

                    if fast_ret_ready {
                        let result = unsafe { fast_ret_val.assume_init() };
                        let mut cur_fp = fp;
                        let mut cur_ret_dst = ret_dst;
                        while (cur_ret_dst & RET_TAIL_BIT) != 0 && cur_ret_dst < RET_DIRECT_DISCARD
                        {
                            let prev = unsafe { fast_frames.pop().unwrap_unchecked() };
                            cur_fp = prev.fp as usize;
                            cur_ret_dst = prev.ret_dst;
                        }
                        if !fast_iterators.is_empty() {
                            let remaining_depth = fast_frames.len() as u16;
                            while fast_iterators
                                .last()
                                .is_some_and(|(d, _)| *d > remaining_depth)
                            {
                                if let Some((_, mut it)) = fast_iterators.pop() {
                                    it.recycle_fast_for_in(&self.vm);
                                }
                            }
                        }
                        if let Some(prev) = fast_frames.pop() {
                            fp = prev.fp as usize;
                            this_slot = prev.this_slot as usize;
                            rp = prev.rp as usize;
                            arg_count = prev.arg_count as usize;
                            pc = prev.pc as usize;
                            ret_dst = prev.ret_dst;
                            loop_iter = prev.loop_iteration_count;
                            flags = prev.flags;
                            code_block_ptr = prev.code_block;
                            cur_func_bits = prev.func_bits;
                            cur_env_ptr = prev.env_ptr;
                            let bytes = unsafe { &(*code_block_ptr).bytecode.bytes };
                            bytes_ptr = bytes.as_ptr();
                            bytes_len = bytes.len();
                        } else {
                            cur_is_fast = false;
                            ret_dst = RET_TO_STACK;
                            cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                            cur_env_ptr = std::ptr::null();
                            let frame = self.vm.frame();
                            fp = frame.fp as usize;
                            this_slot = fp;
                            rp = frame.rp as usize;
                            arg_count = frame.argument_count as usize;
                            pc = frame.pc as usize;
                            loop_iter = frame.loop_iteration_count;
                            flags = frame.flags;
                            code_block_ptr = &*frame.code_block;
                            let bytes = &frame.code_block.bytecode.bytes;
                            bytes_ptr = bytes.as_ptr();
                            bytes_len = bytes.len();
                        }
                        finish_fast_return!(cur_ret_dst, cur_fp, result);
                        continue;
                    }

                    if direct_req_ready {
                        let req = unsafe { direct_req_val.assume_init() };
                        #[cfg(not(feature = "jsvalue-enum"))]
                        let obj_ref_opt = if req.borrow_slot != usize::MAX {
                            unsafe {
                                self.vm
                                    .stack
                                    .stack
                                    .get_unchecked(req.borrow_slot)
                                    .as_object_borrowed()
                                    .map(|b| std::mem::ManuallyDrop::new(std::ptr::read(&*b)))
                            }
                        } else {
                            let mv = unsafe { JsValue::from_raw_bits_borrowed(req.mid_bits) };
                            unsafe {
                                mv.as_object_borrowed()
                                    .map(|b| std::mem::ManuallyDrop::new(std::ptr::read(&*b)))
                            }
                        };
                        #[cfg(not(feature = "jsvalue-enum"))]
                        if let Some(obj_ref) = obj_ref_opt {
                            let ic = unsafe { (&(*code_block_ptr).ic).get_unchecked(req.ic_idx) };
                            let shape_addr =
                                unsafe { obj_ref.as_ref_fast().shape().to_addr_usize() };
                            // Ultra-fast shortcut for `t.hasOwnProperty(s)` inside `for (var s in t)`
                            // when `FastForIn` already populated `prop_key_cache` with `clean_for_hop`.
                            if req.is_call_method1 {
                                let c = self.vm.prop_key_cache.get();
                                if c.clean_for_hop
                                    && c.shape_addr == shape_addr
                                    && c.epoch == ic_epoch
                                    && ic.name == crate::js_str!("hasOwnProperty")
                                    && c.key_bits
                                        == unsafe {
                                            self.vm
                                                .stack
                                                .stack
                                                .get_unchecked(req.arg0_idx)
                                                .to_raw_bits()
                                        }
                                    && crate::builtins::OrdinaryObject::obj_proto_has_own_prop_is_intrinsic(self)
                                {
                                    finish_direct_call_res!(
                                        req.dst_raw,
                                        JsValue::new(true),
                                        req.next_pc
                                    );
                                }
                            }
                            if let Some((cb_ptr, proto_val_raw, callee_env_ptr, own_func_slot)) = ic
                                .lookup_fast_method(shape_addr, ic_epoch, caller_realm_addr)
                                .map(|(cb, bits)| (cb, bits, std::ptr::null(), usize::MAX))
                                .or_else(|| {
                                    let slot_idx = ic.lookup_own_data_slot(shape_addr, ic_epoch)?;
                                    let method_val = unsafe {
                                        obj_ref
                                            .as_ref_fast()
                                            .properties()
                                            .storage
                                            .get_unchecked(slot_idx)
                                    };
                                    let (cb_ptr, env_ptr) = extract_fast_ordinary_or_closure(
                                        method_val,
                                        caller_realm_addr,
                                    )?;
                                    if env_ptr.is_null() {
                                        Some((
                                            cb_ptr,
                                            method_val.to_raw_bits(),
                                            std::ptr::null(),
                                            usize::MAX,
                                        ))
                                    } else {
                                        Some((
                                            cb_ptr,
                                            crate::value::RawJsValueBits::EMPTY,
                                            env_ptr,
                                            slot_idx,
                                        ))
                                    }
                                })
                            {
                                if unsafe {
                                    (*cb_ptr)
                                        .graph_walk
                                        .as_deref()
                                        .is_some_and(graph_walk::GraphWalkMeta::is_walk)
                                } {
                                    if cur_is_fast {
                                        materialize_fast_frames(
                                            &mut self.vm,
                                            &mut fast_frames,
                                            FastFrame {
                                                fp: fp as u32,
                                                this_slot: this_slot as u32,
                                                rp: rp as u32,
                                                arg_count: arg_count as u32,
                                                pc: pc as u32,
                                                ret_dst,
                                                loop_iteration_count: loop_iter,
                                                flags,
                                                code_block: code_block_ptr,
                                                #[cfg(not(feature = "jsvalue-enum"))]
                                                func_bits: cur_func_bits,
                                                env_ptr: cur_env_ptr,
                                            },
                                            &mut fast_locators,
                                            &mut fast_iterators,
                                        );
                                        cur_is_fast = false;
                                        cur_env_ptr = std::ptr::null();
                                    } else if !fast_locators.is_empty() {
                                        flush_fast_locators(&mut self.vm, &mut fast_locators);
                                    }
                                    let walk_fn_val = if own_func_slot != usize::MAX {
                                        unsafe {
                                            obj_ref
                                                .as_ref_fast()
                                                .properties()
                                                .storage
                                                .get_unchecked(own_func_slot)
                                                .clone()
                                        }
                                    } else {
                                        unsafe {
                                            (*JsValue::from_raw_bits_borrowed(proto_val_raw))
                                                .clone()
                                        }
                                    };
                                    let mut call_args_vec = Vec::with_capacity(req.argc as usize);
                                    if req.argc >= 1 {
                                        call_args_vec.push(unsafe {
                                            self.vm.stack.stack.get_unchecked(req.arg0_idx).clone()
                                        });
                                    }
                                    if req.argc >= 2 {
                                        call_args_vec.push(unsafe {
                                            self.vm.stack.stack.get_unchecked(req.arg1_idx).clone()
                                        });
                                    }
                                    if let Some(res) = graph_walk::try_exec_for_in_graph_walk(
                                        cb_ptr,
                                        callee_env_ptr,
                                        &walk_fn_val,
                                        &call_args_vec,
                                        caller_realm_addr,
                                        ic_epoch,
                                        self,
                                    ) {
                                        ic_epoch = boa_gc::collection_epoch();
                                        match res {
                                            Ok(val) => {
                                                finish_direct_call_res!(
                                                    req.dst_raw,
                                                    val,
                                                    req.next_pc
                                                );
                                            }
                                            Err(err) => {
                                                let caller = unsafe {
                                                    self.vm.frames.last_mut().unwrap_unchecked()
                                                };
                                                caller.pc = req.next_pc as u32;
                                                caller.loop_iteration_count = loop_iter;
                                                let err = err.inject_realm(self.realm().clone());
                                                if let ControlFlow::Break(val) =
                                                    self.handle_error(err)
                                                {
                                                    return val;
                                                }
                                                continue 'reload_frame;
                                            }
                                        }
                                    }
                                }
                                if unsafe { (*cb_ptr).leaf_fast_path } != LeafFastPath::None {
                                    let a0_opt = (req.argc >= 1).then_some(req.arg0_idx);
                                    let a1_opt = (req.argc >= 2).then_some(req.arg1_idx);
                                    let leaf_opt = if let Some(res) = try_exec_leaf_free_or_closure(
                                        cb_ptr,
                                        callee_env_ptr,
                                        a0_opt,
                                        a1_opt,
                                        caller_realm_addr,
                                        ic_epoch,
                                        self,
                                    ) {
                                        Some(res)
                                    } else if callee_env_ptr.is_null() {
                                        let mut ep = ic_epoch;
                                        let r = try_exec_leaf_method_on_obj(
                                            cb_ptr,
                                            &obj_ref,
                                            a0_opt,
                                            a1_opt,
                                            caller_realm_addr,
                                            &mut ep,
                                            self,
                                        );
                                        ic_epoch = ep;
                                        r
                                    } else {
                                        None
                                    };
                                    if let Some(leaf_res) = leaf_opt {
                                        finish_direct_call_res!(req.dst_raw, leaf_res, req.next_pc);
                                    }
                                }
                                let own_func_val = (own_func_slot != usize::MAX).then(|| unsafe {
                                    obj_ref
                                        .as_ref_fast()
                                        .properties()
                                        .storage
                                        .get_unchecked(own_func_slot)
                                        .clone()
                                });
                                let cb = unsafe { &*cb_ptr };
                                safepoint!(safepoint_ticks);
                                let depth =
                                    base_frame_depth + fast_frames.len() + usize::from(cur_is_fast);
                                let stack_len = self.vm.stack.stack.len();
                                let argc_in = req.argc as usize;
                                if depth < recursion_limit
                                    && stack_len + 2 + argc_in + cb.register_count as usize
                                        <= stack_size_limit
                                    && (!cur_is_fast || !fast_frames.is_full())
                                {
                                    let callee_ret_dst = if req.dst_raw == u32::MAX {
                                        RET_DIRECT_DISCARD
                                    } else if cur_is_fast
                                        && !flags.contains(CallFrameFlags::CONSTRUCT)
                                        && req.next_pc + 5 <= bytes_len
                                        && unsafe { *bytes_ptr.add(req.next_pc) }
                                            == Opcode::ReturnValue as u8
                                        && read_u32!(bytes_ptr, req.next_pc + 1) == req.dst_raw
                                    {
                                        RET_TAIL_BIT | RET_DIRECT_REG_BIT | req.dst_raw
                                    } else {
                                        RET_DIRECT_REG_BIT | req.dst_raw
                                    };
                                    let is_lexical = cb.this_mode
                                        == crate::builtins::function::ThisMode::Lexical;
                                    let new_flags = if is_lexical {
                                        CallFrameFlags::empty()
                                    } else {
                                        CallFrameFlags::THIS_VALUE_CACHED
                                    };
                                    let (this_val, borrow_slot_opt) =
                                        if !is_lexical && req.borrow_slot != usize::MAX {
                                            (JsValue::undefined(), Some(req.borrow_slot))
                                        } else if req.borrow_slot != usize::MAX {
                                            (
                                                unsafe {
                                                    self.vm
                                                        .stack
                                                        .stack
                                                        .get_unchecked(req.borrow_slot)
                                                        .clone()
                                                },
                                                None,
                                            )
                                        } else {
                                            (
                                                unsafe {
                                                    (*JsValue::from_raw_bits_borrowed(req.mid_bits))
                                                        .clone()
                                                },
                                                None,
                                            )
                                        };
                                    let (new_fp, new_rp, new_argc, entry_pc) =
                                        push_call_frame_slots_from_regs(
                                            &mut self.vm.stack.stack,
                                            this_val,
                                            own_func_val.unwrap_or_else(JsValue::undefined),
                                            req.argc,
                                            req.arg0_idx,
                                            req.arg1_idx,
                                            req.take_arg0,
                                            cb_ptr,
                                        );
                                    let new_this_slot = borrow_slot_opt.unwrap_or(new_fp);
                                    if cur_is_fast {
                                        unsafe {
                                            fast_frames.push_unchecked(FastFrame {
                                                fp: fp as u32,
                                                this_slot: this_slot as u32,
                                                rp: rp as u32,
                                                arg_count: arg_count as u32,
                                                pc: req.next_pc as u32,
                                                ret_dst,
                                                loop_iteration_count: loop_iter,
                                                code_block: code_block_ptr,
                                                func_bits: cur_func_bits,
                                                env_ptr: cur_env_ptr,
                                                flags,
                                            });
                                        }
                                    } else {
                                        let caller =
                                            unsafe { self.vm.frames.last_mut().unwrap_unchecked() };
                                        caller.pc = req.next_pc as u32;
                                        caller.loop_iteration_count = loop_iter;
                                        cur_is_fast = true;
                                    }
                                    if !self.vm.return_value.is_undefined() {
                                        unsafe {
                                            write_reg_cold(
                                                &raw mut self.vm.return_value,
                                                JsValue::undefined(),
                                            );
                                        }
                                    }
                                    fp = new_fp;
                                    this_slot = new_this_slot;
                                    rp = new_rp;
                                    arg_count = new_argc;
                                    pc = entry_pc;
                                    ret_dst = callee_ret_dst;
                                    loop_iter = 0;
                                    flags = new_flags;
                                    code_block_ptr = cb_ptr;
                                    cur_func_bits = proto_val_raw;
                                    cur_env_ptr = callee_env_ptr;
                                    let bytes = &cb.bytecode.bytes;
                                    bytes_ptr = bytes.as_ptr();
                                    bytes_len = bytes.len();
                                    continue;
                                }
                            } else if req.argc >= 1 && req.argc <= 2 {
                                // Fast path for `ordinaryFn.call(thisArg[, arg0])` via
                                // `CallMethod1` / `CallMethod2` without frame materialization.
                                let fn_call_addr = if self.vm.fn_proto_call_epoch.get() == ic_epoch
                                    && self.vm.fn_proto_call_realm.get() == caller_realm_addr
                                {
                                    self.vm.fn_proto_call_addr.get()
                                } else {
                                    drop(
                                        crate::builtins::OrdinaryObject::fn_proto_call_if_intrinsic(
                                            self,
                                        ),
                                    );
                                    if self.vm.fn_proto_call_epoch.get() == ic_epoch
                                        && self.vm.fn_proto_call_realm.get() == caller_realm_addr
                                    {
                                        self.vm.fn_proto_call_addr.get()
                                    } else {
                                        0
                                    }
                                };
                                if fn_call_addr != 0
                                    && let Some(entry) = ic.lookup_fast_slot(shape_addr, ic_epoch)
                                    && entry.proto_depth > 0
                                    && !entry.slot_attrs.has_get()
                                    && !entry.proto_val.is_empty()
                                    && {
                                        let mv = unsafe {
                                            JsValue::from_raw_bits_borrowed(entry.proto_val)
                                        };
                                        mv.as_object_borrowed().is_some_and(|o| {
                                            std::ptr::from_ref(&**o.inner()) as usize
                                                == fn_call_addr
                                        })
                                    }
                                {
                                    let target_val_raw = if req.borrow_slot != usize::MAX {
                                        unsafe {
                                            self.vm
                                                .stack
                                                .stack
                                                .get_unchecked(req.borrow_slot)
                                                .to_raw_bits()
                                        }
                                    } else {
                                        req.mid_bits
                                    };
                                    let target_val_ref =
                                        unsafe { JsValue::from_raw_bits_borrowed(target_val_raw) };
                                    if let Some((cb_ptr, callee_env_ptr)) =
                                        extract_fast_ordinary_or_closure(
                                            &target_val_ref,
                                            caller_realm_addr,
                                        )
                                    {
                                        let cb = unsafe { &*cb_ptr };
                                        let fwd_argc = req.argc - 1;
                                        let a0_opt = (fwd_argc >= 1).then_some(req.arg1_idx);
                                        if cb.leaf_fast_path != LeafFastPath::None {
                                            let leaf_opt = if let Some(res) =
                                                try_exec_leaf_free_or_closure(
                                                    cb_ptr,
                                                    callee_env_ptr,
                                                    a0_opt,
                                                    None,
                                                    caller_realm_addr,
                                                    ic_epoch,
                                                    self,
                                                ) {
                                                Some(res)
                                            } else if callee_env_ptr.is_null() {
                                                let mut ep = ic_epoch;
                                                let r = try_exec_leaf_method(
                                                    cb_ptr,
                                                    req.arg0_idx,
                                                    a0_opt,
                                                    None,
                                                    caller_realm_addr,
                                                    &mut ep,
                                                    self,
                                                );
                                                ic_epoch = ep;
                                                r
                                            } else {
                                                None
                                            };
                                            if let Some(leaf_res) = leaf_opt {
                                                finish_direct_call_res!(
                                                    req.dst_raw,
                                                    leaf_res,
                                                    req.next_pc
                                                );
                                            }
                                        }
                                        let is_lexical = cb.this_mode
                                            == crate::builtins::function::ThisMode::Lexical;
                                        let is_strict =
                                            cb.flags.get().contains(CodeBlockFlags::STRICT);
                                        let this_arg_is_obj = unsafe {
                                            self.vm
                                                .stack
                                                .stack
                                                .get_unchecked(req.arg0_idx)
                                                .is_object()
                                        };
                                        let this_arg_ok = is_lexical
                                            || is_strict
                                            || this_arg_is_obj
                                            || unsafe {
                                                self.vm
                                                    .stack
                                                    .stack
                                                    .get_unchecked(req.arg0_idx)
                                                    .is_null_or_undefined()
                                            };
                                        safepoint!(safepoint_ticks);
                                        let depth = base_frame_depth
                                            + fast_frames.len()
                                            + usize::from(cur_is_fast);
                                        let stack_len = self.vm.stack.stack.len();
                                        if this_arg_ok
                                            && depth < recursion_limit
                                            && stack_len
                                                + 2
                                                + fwd_argc as usize
                                                + cb.register_count as usize
                                                <= stack_size_limit
                                            && (!cur_is_fast || !fast_frames.is_full())
                                        {
                                            let callee_ret_dst = if req.dst_raw == u32::MAX {
                                                RET_DIRECT_DISCARD
                                            } else if cur_is_fast
                                                && !flags.contains(CallFrameFlags::CONSTRUCT)
                                                && req.next_pc + 5 <= bytes_len
                                                && unsafe { *bytes_ptr.add(req.next_pc) }
                                                    == Opcode::ReturnValue as u8
                                                && read_u32!(bytes_ptr, req.next_pc + 1)
                                                    == req.dst_raw
                                            {
                                                RET_TAIL_BIT | RET_DIRECT_REG_BIT | req.dst_raw
                                            } else {
                                                RET_DIRECT_REG_BIT | req.dst_raw
                                            };
                                            let new_flags = if is_lexical {
                                                CallFrameFlags::empty()
                                            } else if is_strict || this_arg_is_obj {
                                                CallFrameFlags::THIS_VALUE_CACHED
                                            } else {
                                                CallFrameFlags::empty()
                                            };
                                            let (this_val, borrow_slot_opt) =
                                                if !is_lexical && this_arg_is_obj {
                                                    (JsValue::undefined(), Some(req.arg0_idx))
                                                } else {
                                                    (
                                                        unsafe {
                                                            self.vm
                                                                .stack
                                                                .stack
                                                                .get_unchecked(req.arg0_idx)
                                                                .clone()
                                                        },
                                                        None,
                                                    )
                                                };
                                            let func_val = if callee_env_ptr.is_null() {
                                                JsValue::undefined()
                                            } else {
                                                (*target_val_ref).clone()
                                            };
                                            let (new_fp, new_rp, new_argc, entry_pc) =
                                                push_call_frame_slots_from_regs(
                                                    &mut self.vm.stack.stack,
                                                    this_val,
                                                    func_val,
                                                    fwd_argc,
                                                    req.arg1_idx,
                                                    0,
                                                    false,
                                                    cb_ptr,
                                                );
                                            let new_this_slot = borrow_slot_opt.unwrap_or(new_fp);
                                            if cur_is_fast {
                                                unsafe {
                                                    fast_frames.push_unchecked(FastFrame {
                                                        fp: fp as u32,
                                                        this_slot: this_slot as u32,
                                                        rp: rp as u32,
                                                        arg_count: arg_count as u32,
                                                        pc: req.next_pc as u32,
                                                        ret_dst,
                                                        loop_iteration_count: loop_iter,
                                                        code_block: code_block_ptr,
                                                        func_bits: cur_func_bits,
                                                        env_ptr: cur_env_ptr,
                                                        flags,
                                                    });
                                                }
                                            } else {
                                                let caller = unsafe {
                                                    self.vm.frames.last_mut().unwrap_unchecked()
                                                };
                                                caller.pc = req.next_pc as u32;
                                                caller.loop_iteration_count = loop_iter;
                                                cur_is_fast = true;
                                            }
                                            if !self.vm.return_value.is_undefined() {
                                                unsafe {
                                                    write_reg_cold(
                                                        &raw mut self.vm.return_value,
                                                        JsValue::undefined(),
                                                    );
                                                }
                                            }
                                            fp = new_fp;
                                            this_slot = new_this_slot;
                                            rp = new_rp;
                                            arg_count = new_argc;
                                            pc = entry_pc;
                                            ret_dst = callee_ret_dst;
                                            loop_iter = 0;
                                            flags = new_flags;
                                            code_block_ptr = cb_ptr;
                                            cur_func_bits = if callee_env_ptr.is_null() {
                                                target_val_raw
                                            } else {
                                                crate::value::RawJsValueBits::EMPTY
                                            };
                                            cur_env_ptr = callee_env_ptr;
                                            let bytes = &cb.bytecode.bytes;
                                            bytes_ptr = bytes.as_ptr();
                                            bytes_len = bytes.len();
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        if req.is_call_method1
                            && let Some(res_val) = exec_call_method1_fast(
                                self,
                                code_block_ptr,
                                req.ic_idx,
                                req.borrow_slot,
                                req.arg0_idx,
                                ic_epoch,
                            )
                        {
                            ic_epoch = boa_gc::collection_epoch();
                            finish_direct_call_res!(req.dst_raw, res_val, req.next_pc);
                        } else if req.argc == 2 && req.borrow_slot != usize::MAX {
                            let sliced_opt: Option<JsValue> = {
                                let stack = &self.vm.stack.stack;
                                if let Some(s) =
                                    unsafe { stack.get_unchecked(req.borrow_slot).as_string() }
                                    && let Some(a0) =
                                        unsafe { stack.get_unchecked(req.arg0_idx).as_i32() }
                                    && let Some(a1) =
                                        unsafe { stack.get_unchecked(req.arg1_idx).as_i32() }
                                {
                                    let ic = unsafe { &(*code_block_ptr).ic[req.ic_idx] };
                                    let is_str_slice = if ic.name == crate::js_str!("slice") {
                                        if self.vm.str_proto_slice_epoch.get() == ic_epoch
                                            && self.vm.str_proto_slice_realm.get()
                                                == caller_realm_addr
                                        {
                                            self.vm.str_proto_slice_val.get()
                                        } else {
                                            let str_proto = self
                                                .vm
                                                .frame()
                                                .realm
                                                .intrinsics()
                                                .constructors()
                                                .string()
                                                .prototype_ref();
                                            let native_call: fn(
                                                &JsObject,
                                                usize,
                                                &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                                            ) -> JsResult<crate::object::internal_methods::CallValue> =
                                                crate::native_function::native_function_call;
                                            let string_slice: crate::native_function::NativeFunctionPointer =
                                                crate::builtins::String::slice;
                                            let sp = str_proto.borrow();
                                            sp.mark_as_prototype();
                                            let ok = sp
                                                .properties()
                                                .get(&crate::property::PropertyKey::String(
                                                    ic.name.clone(),
                                                ))
                                                .and_then(|d| d.value().cloned())
                                                .is_some_and(|mv| {
                                                    mv.as_object_borrowed().is_some_and(|fo| {
                                                        std::ptr::fn_addr_eq(
                                                            fo.vtable().__call__,
                                                            native_call,
                                                        ) && fo
                                                            .downcast_ref::<
                                                                crate::native_function::NativeFunctionObject,
                                                            >()
                                                            .is_some_and(|nf| {
                                                                nf.constructor.is_none()
                                                                    && nf.f.as_fn_ptr().is_some_and(|p| {
                                                                        std::ptr::fn_addr_eq(
                                                                            p,
                                                                            string_slice,
                                                                        )
                                                                    })
                                                            })
                                                    })
                                                });
                                            self.vm.str_proto_slice_epoch.set(ic_epoch);
                                            self.vm.str_proto_slice_realm.set(caller_realm_addr);
                                            self.vm.str_proto_slice_val.set(ok);
                                            ok
                                        }
                                    } else {
                                        false
                                    };
                                    if is_str_slice {
                                        let len = s.len() as i64;
                                        let i0 = i64::from(a0);
                                        let i1 = i64::from(a1);
                                        let from = if i0 < 0 {
                                            (len + i0).max(0)
                                        } else {
                                            i0.min(len)
                                        }
                                            as usize;
                                        let to = if i1 < 0 {
                                            (len + i1).max(0)
                                        } else {
                                            i1.min(len)
                                        } as usize;
                                        Some(if from >= to {
                                            crate::js_string!().into()
                                        } else {
                                            unsafe {
                                                JsString::slice_unchecked(&s, from, to).into()
                                            }
                                        })
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            };
                            if let Some(res_val) = sliced_opt {
                                finish_direct_call_res!(req.dst_raw, res_val, req.next_pc);
                            }
                        }
                    }

                    if accessor_req_ready {
                        let req = unsafe { accessor_req_val.assume_init() };
                        if let Some((cb_ptr, has_env)) =
                            extract_fast_ordinary_or_leaf(&req.accessor_val, caller_realm_addr)
                        {
                            let cb = unsafe { &*cb_ptr };
                            if !req.is_setter {
                                if cb.leaf_fast_path != LeafFastPath::None {
                                    let mut ep = ic_epoch;
                                    let leaf_opt = try_exec_leaf_method(
                                        cb_ptr,
                                        req.obj_stack_idx,
                                        None,
                                        None,
                                        caller_realm_addr,
                                        &mut ep,
                                        self,
                                    );
                                    ic_epoch = ep;
                                    if let Some(leaf_res) = leaf_opt {
                                        unsafe {
                                            write_reg_cold(
                                                self.vm
                                                    .stack
                                                    .stack
                                                    .as_mut_ptr()
                                                    .add(rp + req.dst_or_val_idx),
                                                leaf_res,
                                            );
                                        }
                                        pc = req.next_pc;
                                        continue;
                                    }
                                }
                            } else if matches!(
                                cb.leaf_fast_path,
                                LeafFastPath::SetThisPropArg0(_)
                                    | LeafFastPath::SetThisPropBool(_, _)
                                    | LeafFastPath::SetThisPropI32(_, _)
                            ) {
                                let mut ep = ic_epoch;
                                let hit = try_exec_leaf_method(
                                    cb_ptr,
                                    req.obj_stack_idx,
                                    Some(req.dst_or_val_idx),
                                    None,
                                    caller_realm_addr,
                                    &mut ep,
                                    self,
                                )
                                .is_some();
                                ic_epoch = ep;
                                if hit {
                                    if req.take {
                                        unsafe {
                                            write_reg_cold(
                                                self.vm
                                                    .stack
                                                    .stack
                                                    .as_mut_ptr()
                                                    .add(req.dst_or_val_idx),
                                                JsValue::undefined(),
                                            );
                                        }
                                    }
                                    pc = req.next_pc;
                                    continue;
                                }
                            }
                            if !has_env {
                                safepoint!(safepoint_ticks);
                                let depth =
                                    base_frame_depth + fast_frames.len() + usize::from(cur_is_fast);
                                let stack_len = self.vm.stack.stack.len();
                                let extra_args = usize::from(req.is_setter);
                                if depth < recursion_limit
                                    && stack_len + 2 + extra_args + cb.register_count as usize
                                        <= stack_size_limit
                                    && (!cur_is_fast || !fast_frames.is_full())
                                {
                                    let is_lexical = cb.this_mode
                                        == crate::builtins::function::ThisMode::Lexical;
                                    let new_flags = if is_lexical {
                                        CallFrameFlags::empty()
                                    } else {
                                        CallFrameFlags::THIS_VALUE_CACHED
                                    };
                                    let borrow_this = !is_lexical
                                        && (!req.is_setter
                                            || !req.take
                                            || req.dst_or_val_idx != req.obj_stack_idx);
                                    let this_val = if borrow_this {
                                        JsValue::undefined()
                                    } else {
                                        unsafe {
                                            self.vm
                                                .stack
                                                .stack
                                                .get_unchecked(req.obj_stack_idx)
                                                .clone()
                                        }
                                    };
                                    let (new_fp, new_rp, new_argc, entry_pc) = if req.is_setter {
                                        let mut args = [unsafe {
                                            read_or_take_reg(
                                                &mut self.vm.stack.stack,
                                                req.dst_or_val_idx,
                                                req.take,
                                            )
                                        }];
                                        push_call_frame_slots(
                                            &mut self.vm.stack.stack,
                                            this_val,
                                            req.accessor_val,
                                            &mut args,
                                            cb_ptr,
                                        )
                                    } else {
                                        push_call_frame_slots(
                                            &mut self.vm.stack.stack,
                                            this_val,
                                            req.accessor_val,
                                            &mut [],
                                            cb_ptr,
                                        )
                                    };
                                    let new_this_slot = if borrow_this {
                                        req.obj_stack_idx
                                    } else {
                                        new_fp
                                    };
                                    if cur_is_fast {
                                        unsafe {
                                            fast_frames.push_unchecked(FastFrame {
                                                fp: fp as u32,
                                                this_slot: this_slot as u32,
                                                rp: rp as u32,
                                                arg_count: arg_count as u32,
                                                pc: req.next_pc as u32,
                                                ret_dst,
                                                loop_iteration_count: loop_iter,
                                                code_block: code_block_ptr,
                                                func_bits: cur_func_bits,
                                                env_ptr: cur_env_ptr,
                                                flags,
                                            });
                                        }
                                    } else {
                                        let caller =
                                            unsafe { self.vm.frames.last_mut().unwrap_unchecked() };
                                        caller.pc = req.next_pc as u32;
                                        caller.loop_iteration_count = loop_iter;
                                        cur_is_fast = true;
                                    }
                                    if !self.vm.return_value.is_undefined() {
                                        unsafe {
                                            write_reg_cold(
                                                &raw mut self.vm.return_value,
                                                JsValue::undefined(),
                                            );
                                        }
                                    }
                                    fp = new_fp;
                                    this_slot = new_this_slot;
                                    rp = new_rp;
                                    arg_count = new_argc;
                                    pc = entry_pc;
                                    ret_dst = if req.is_setter {
                                        RET_DIRECT_DISCARD
                                    } else {
                                        RET_DIRECT_REG_BIT | (req.dst_or_val_idx as u32)
                                    };
                                    loop_iter = 0;
                                    flags = new_flags;
                                    code_block_ptr = cb_ptr;
                                    cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                                    cur_env_ptr = std::ptr::null();
                                    let bytes = &cb.bytecode.bytes;
                                    bytes_ptr = bytes.as_ptr();
                                    bytes_len = bytes.len();
                                    continue;
                                }
                            }
                        }
                        if req.accessor_val.is_object() {
                            safepoint!(safepoint_ticks);
                            let this_val = unsafe {
                                self.vm.stack.stack.get_unchecked(req.obj_stack_idx).clone()
                            };
                            let arg_opt = if req.is_setter {
                                Some(unsafe {
                                    self.vm
                                        .stack
                                        .stack
                                        .get_unchecked(req.dst_or_val_idx)
                                        .clone()
                                })
                            } else {
                                None
                            };
                            if cur_is_fast {
                                materialize_fast_frames(
                                    &mut self.vm,
                                    &mut fast_frames,
                                    FastFrame {
                                        fp: fp as u32,
                                        this_slot: this_slot as u32,
                                        rp: rp as u32,
                                        arg_count: arg_count as u32,
                                        pc: req.next_pc as u32,
                                        ret_dst,
                                        loop_iteration_count: loop_iter,
                                        code_block: code_block_ptr,
                                        func_bits: cur_func_bits,
                                        env_ptr: cur_env_ptr,
                                        flags,
                                    },
                                    &mut fast_locators,
                                    &mut fast_iterators,
                                );
                            } else {
                                if !fast_locators.is_empty() {
                                    flush_fast_locators(&mut self.vm, &mut fast_locators);
                                }
                                let caller =
                                    unsafe { self.vm.frames.last_mut().unwrap_unchecked() };
                                caller.pc = req.next_pc as u32;
                                caller.loop_iteration_count = loop_iter;
                            }
                            let direct_ret = if req.is_setter {
                                CallFrame::DIRECT_RET_DISCARD
                            } else {
                                req.dst_or_val_idx as u32
                            };
                            if try_push_closure_accessor_frame(
                                self,
                                req.accessor_val,
                                this_val,
                                arg_opt,
                                direct_ret,
                                caller_realm_addr,
                            ) {
                                if req.is_setter && req.take {
                                    unsafe {
                                        write_reg_cold(
                                            self.vm
                                                .stack
                                                .stack
                                                .as_mut_ptr()
                                                .add(req.dst_or_val_idx),
                                            JsValue::undefined(),
                                        );
                                    }
                                }
                                continue 'reload_frame;
                            }
                            let caller = unsafe { self.vm.frames.last_mut().unwrap_unchecked() };
                            caller.pc = pc as u32;
                            if cur_is_fast {
                                cur_is_fast = false;
                                ret_dst = RET_TO_STACK;
                                cur_func_bits = crate::value::RawJsValueBits::EMPTY;
                                cur_env_ptr = std::ptr::null();
                            }
                        }
                    }

                    safepoint!(safepoint_ticks);
                    if cur_is_fast {
                        materialize_fast_frames(
                            &mut self.vm,
                            &mut fast_frames,
                            FastFrame {
                                fp: fp as u32,
                                this_slot: this_slot as u32,
                                rp: rp as u32,
                                arg_count: arg_count as u32,
                                pc: pc as u32,
                                ret_dst,
                                loop_iteration_count: loop_iter,
                                code_block: code_block_ptr,
                                func_bits: cur_func_bits,
                                env_ptr: cur_env_ptr,
                                flags,
                            },
                            &mut fast_locators,
                            &mut fast_iterators,
                        );
                    } else {
                        if !fast_locators.is_empty() {
                            flush_fast_locators(&mut self.vm, &mut fast_locators);
                        }
                        let frame = unsafe { self.vm.frames.last_mut().unwrap_unchecked() };
                        frame.pc = pc as u32;
                        frame.loop_iteration_count = loop_iter;
                    }
                    let flow = OPCODE_HANDLERS[byte as usize](self, pc);
                    if let ControlFlow::Break(value) = flow {
                        return value;
                    }
                    continue 'reload_frame;
                }
                if cur_is_fast {
                    materialize_fast_frames(
                        &mut self.vm,
                        &mut fast_frames,
                        FastFrame {
                            fp: fp as u32,
                            this_slot: this_slot as u32,
                            rp: rp as u32,
                            arg_count: arg_count as u32,
                            pc: pc as u32,
                            ret_dst,
                            loop_iteration_count: loop_iter,
                            code_block: code_block_ptr,
                            func_bits: cur_func_bits,
                            env_ptr: cur_env_ptr,
                            flags,
                        },
                        &mut fast_locators,
                        &mut fast_iterators,
                    );
                } else if !fast_locators.is_empty() {
                    flush_fast_locators(&mut self.vm, &mut fast_locators);
                }
                return CompletionRecord::Throw(
                    crate::error::EngineError::RuntimeLimit(RuntimeLimitError::TimeBudget).into(),
                );
            }
        }
    }

    /// Tight inner dispatch loop taking pre-cached frame metadata from [`OrdinaryCallbackRunner`]
    /// so repeated invocations of leaf callbacks avoid reloading `CallFrame` metadata on every
    /// element. Sets `*dirty = true` if any non-leaf opcode executes via `OPCODE_HANDLERS`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_inline_cached(
        &mut self,
        mut fp: usize,
        mut rp: usize,
        mut arg_count: usize,
        mut keep_len: usize,
        mut fast_return: bool,
        mut bytes_ptr: *const u8,
        mut bytes_len: usize,
        mut pc: usize,
        dirty: &mut bool,
    ) -> CompletionRecord {
        #[cfg(any(feature = "trace", feature = "fuzz"))]
        {
            *dirty = true;
            return self.run();
        }

        #[cfg(not(any(feature = "trace", feature = "fuzz")))]
        {
            if self.interrupt_hook.is_some() {
                *dirty = true;
                return self.run();
            }

            loop {
                loop {
                    if pc >= bytes_len {
                        *dirty = true;
                        return CompletionRecord::Throw(JsError::from_native(
                            JsNativeError::error(),
                        ));
                    }
                    // SAFETY: `pc < bytes_len`, and `code_block.bytecode.bytes` is immutable
                    // behind `Gc<CodeBlock>` until a fallback handler pushes/pops a frame.
                    let byte = unsafe { *bytes_ptr.add(pc) };
                    let stack = &mut self.vm.stack.stack;

                    match Opcode::decode(byte) {
                        Opcode::GetArgument => {
                            // SAFETY: bytecode emitter guarantees valid 8-byte operands and in-bounds register.
                            let (idx, dst) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            let val = if idx < arg_count {
                                // SAFETY: `fp + 2 + idx` is within the frame's argument slice.
                                unsafe { stack.get_unchecked(fp + 2 + idx).clone() }
                            } else {
                                JsValue::undefined()
                            };
                            // SAFETY: `rp + dst` is within the frame's register window.
                            unsafe {
                                *stack.get_unchecked_mut(rp + dst) = val;
                            }
                            pc += 9;
                            continue;
                        }
                        Opcode::Move => {
                            // SAFETY: bytecode emitter guarantees valid 8-byte register operands.
                            let (dst, src) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            // SAFETY: `rp + src` and `rp + dst` are within the frame's register window.
                            let val = unsafe { stack.get_unchecked(rp + src).clone() };
                            unsafe {
                                *stack.get_unchecked_mut(rp + dst) = val;
                            }
                            pc += 9;
                            continue;
                        }
                        Opcode::MoveTake => {
                            // SAFETY: bytecode emitter guarantees valid 8-byte register operands.
                            let (dst, src) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            // SAFETY: `rp + src` and `rp + dst` are within the frame's register window.
                            let val = unsafe {
                                std::ptr::replace(
                                    stack.as_mut_ptr().add(rp + src),
                                    JsValue::undefined(),
                                )
                            };
                            unsafe {
                                *stack.get_unchecked_mut(rp + dst) = val;
                            }
                            pc += 9;
                            continue;
                        }
                        Opcode::StoreZero => {
                            // SAFETY: valid 4-byte register operand emitted by bytecode compiler.
                            let dst = unsafe {
                                bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize
                            };
                            // SAFETY: `rp + dst` is within the frame's register window.
                            unsafe {
                                *stack.get_unchecked_mut(rp + dst) = JsValue::new(0i32);
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreOne => {
                            // SAFETY: valid 4-byte register operand emitted by bytecode compiler.
                            let dst = unsafe {
                                bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize
                            };
                            // SAFETY: `rp + dst` is within the frame's register window.
                            unsafe {
                                *stack.get_unchecked_mut(rp + dst) = JsValue::new(1i32);
                            }
                            pc += 5;
                            continue;
                        }
                        Opcode::StoreInt8 => {
                            // SAFETY: valid 5-byte operands emitted by bytecode compiler.
                            let (dst, val) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<i8>().read_unaligned(),
                                )
                            };
                            // SAFETY: `rp + dst` is within the frame's register window.
                            unsafe {
                                *stack.get_unchecked_mut(rp + dst) = JsValue::new(i32::from(val));
                            }
                            pc += 6;
                            continue;
                        }
                        Opcode::Add => {
                            // SAFETY: valid 12-byte register operands emitted by bytecode compiler.
                            let (dst, lhs_r, rhs_r) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 9).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            // SAFETY: register indices are within the frame's register window.
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let (Some(a), Some(b)) = (lhs.as_i32(), rhs.as_i32()) {
                                let res = a.checked_add(b).map_or_else(
                                    || JsValue::new(f64::from(a) + f64::from(b)),
                                    JsValue::new,
                                );
                                // SAFETY: `rp + dst` is within the frame's register window.
                                unsafe {
                                    *stack.get_unchecked_mut(rp + dst) = res;
                                }
                                pc += 13;
                                continue;
                            }
                            if let (Some(a), Some(b)) =
                                (lhs.as_number_cheap(), rhs.as_number_cheap())
                            {
                                // SAFETY: `rp + dst` is within the frame's register window.
                                unsafe {
                                    *stack.get_unchecked_mut(rp + dst) = JsValue::new(a + b);
                                }
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::Sub => {
                            // SAFETY: valid 12-byte register operands emitted by bytecode compiler.
                            let (dst, lhs_r, rhs_r) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 9).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            // SAFETY: register indices are within the frame's register window.
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let (Some(a), Some(b)) = (lhs.as_i32(), rhs.as_i32()) {
                                let res = a.checked_sub(b).map_or_else(
                                    || JsValue::new(f64::from(a) - f64::from(b)),
                                    JsValue::new,
                                );
                                // SAFETY: `rp + dst` is within the frame's register window.
                                unsafe {
                                    *stack.get_unchecked_mut(rp + dst) = res;
                                }
                                pc += 13;
                                continue;
                            }
                            if let (Some(a), Some(b)) =
                                (lhs.as_number_cheap(), rhs.as_number_cheap())
                            {
                                // SAFETY: `rp + dst` is within the frame's register window.
                                unsafe {
                                    *stack.get_unchecked_mut(rp + dst) = JsValue::new(a - b);
                                }
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::Mul => {
                            // SAFETY: valid 12-byte register operands emitted by bytecode compiler.
                            let (dst, lhs_r, rhs_r) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 9).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            // SAFETY: register indices are within the frame's register window.
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let (Some(a), Some(b)) = (lhs.as_i32(), rhs.as_i32()) {
                                let res = match a.checked_mul(b) {
                                    Some(p) if p != 0 || (a >= 0 && b >= 0) => JsValue::new(p),
                                    _ => JsValue::new(f64::from(a) * f64::from(b)),
                                };
                                // SAFETY: `rp + dst` is within the frame's register window.
                                unsafe {
                                    *stack.get_unchecked_mut(rp + dst) = res;
                                }
                                pc += 13;
                                continue;
                            }
                            if let (Some(a), Some(b)) =
                                (lhs.as_number_cheap(), rhs.as_number_cheap())
                            {
                                // SAFETY: `rp + dst` is within the frame's register window.
                                unsafe {
                                    *stack.get_unchecked_mut(rp + dst) = JsValue::new(a * b);
                                }
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::Mod => {
                            // SAFETY: valid 12-byte register operands emitted by bytecode compiler.
                            let (dst, lhs_r, rhs_r) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 9).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            // SAFETY: register indices are within the frame's register window.
                            let (lhs, rhs) = unsafe {
                                (
                                    stack.get_unchecked(rp + lhs_r),
                                    stack.get_unchecked(rp + rhs_r),
                                )
                            };
                            if let (Some(a), Some(b)) = (lhs.as_i32(), rhs.as_i32()) {
                                let res = if b != 0 && !(a == i32::MIN && b == -1) {
                                    let r = a % b;
                                    if r != 0 || a >= 0 {
                                        JsValue::new(r)
                                    } else {
                                        JsValue::new(f64::from(a) % f64::from(b))
                                    }
                                } else {
                                    JsValue::new(f64::from(a) % f64::from(b))
                                };
                                // SAFETY: `rp + dst` is within the frame's register window.
                                unsafe {
                                    *stack.get_unchecked_mut(rp + dst) = res;
                                }
                                pc += 13;
                                continue;
                            }
                            if let (Some(a), Some(b)) =
                                (lhs.as_number_cheap(), rhs.as_number_cheap())
                            {
                                // SAFETY: `rp + dst` is within the frame's register window.
                                unsafe {
                                    *stack.get_unchecked_mut(rp + dst) = JsValue::new(a % b);
                                }
                                pc += 13;
                                continue;
                            }
                        }
                        Opcode::StrictEq => {
                            // SAFETY: valid 12-byte register operands emitted by bytecode compiler.
                            let (dst, lhs_r, rhs_r) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 9).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            // SAFETY: register indices are within the frame's register window.
                            let eq = unsafe {
                                stack
                                    .get_unchecked(rp + lhs_r)
                                    .strict_equals(stack.get_unchecked(rp + rhs_r))
                            };
                            // SAFETY: `rp + dst` is within the frame's register window.
                            unsafe {
                                *stack.get_unchecked_mut(rp + dst) = JsValue::new(eq);
                            }
                            pc += 13;
                            continue;
                        }
                        Opcode::StrictNotEq => {
                            // SAFETY: valid 12-byte register operands emitted by bytecode compiler.
                            let (dst, lhs_r, rhs_r) = unsafe {
                                (
                                    bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 5).cast::<u32>().read_unaligned() as usize,
                                    bytes_ptr.add(pc + 9).cast::<u32>().read_unaligned() as usize,
                                )
                            };
                            // SAFETY: register indices are within the frame's register window.
                            let ne = !unsafe {
                                stack
                                    .get_unchecked(rp + lhs_r)
                                    .strict_equals(stack.get_unchecked(rp + rhs_r))
                            };
                            // SAFETY: `rp + dst` is within the frame's register window.
                            unsafe {
                                *stack.get_unchecked_mut(rp + dst) = JsValue::new(ne);
                            }
                            pc += 13;
                            continue;
                        }
                        Opcode::ReturnValue if fast_return => {
                            // SAFETY: valid 4-byte register operand emitted by bytecode compiler.
                            let src = unsafe {
                                bytes_ptr.add(pc + 1).cast::<u32>().read_unaligned() as usize
                            };
                            // SAFETY: `rp + src` is within the frame's register window.
                            let result =
                                std::mem::take(unsafe { stack.get_unchecked_mut(rp + src) });
                            if stack.len() > keep_len {
                                stack.truncate(keep_len);
                            }
                            return CompletionRecord::Return(result);
                        }
                        _ => {}
                    }

                    *dirty = true;
                    self.vm.frame_mut().pc = pc as u32;
                    let flow = OPCODE_HANDLERS[byte as usize](self, pc);
                    if let ControlFlow::Break(value) = flow {
                        return value;
                    }
                    break;
                }

                let frame = self.vm.frame();
                let bytes = &frame.code_block.bytecode.bytes;
                fp = frame.fp as usize;
                rp = frame.rp as usize;
                arg_count = frame.argument_count as usize;
                keep_len = rp + frame.code_block.register_count as usize;
                fast_return = frame.flags.contains(CallFrameFlags::REUSE_ON_RETURN)
                    && !frame.flags.contains(CallFrameFlags::CONSTRUCT);
                bytes_ptr = bytes.as_ptr();
                bytes_len = bytes.len();
                pc = frame.pc as usize;
            }
        }
    }

    /// Checks if we haven't exceeded the defined runtime limits.
    pub(crate) fn check_runtime_limits(&self) -> JsResult<()> {
        // Must throw if the number of recursive calls exceeds the defined limit.
        //
        // `host_call_depth` accounts for nested host calls that re-enter the VM by invoking
        // `Context::run()` recursively (for example, accessor calls).
        // Subtract 1 to exclude the dummy frame at index 0.
        let recursion_depth = (self.vm.frames.len() - 1).saturating_add(self.vm.host_call_depth);
        if self.vm.runtime_limits.recursion_limit() <= recursion_depth {
            return Err(RuntimeLimitError::Recursion.into());
        }
        // Must throw if the stack size exceeds the defined maximum length.
        if self.vm.runtime_limits.stack_size_limit() <= self.vm.stack.stack.len() {
            return Err(RuntimeLimitError::StackSize.into());
        }

        Ok(())
    }
}

/// Reusable inline VM frame runner for calling an ordinary JS callback repeatedly
/// (e.g. `Array.prototype.map`, `filter`, `forEach`, `reduce`, `Array.from`) without
/// pushing/popping a `CallFrame`, cloning environments/realms, or resizing the VM stack
/// on every element.
pub(crate) struct OrdinaryCallbackRunner {
    fp: usize,
    rp: usize,
    arg_count: usize,
    keep_len: usize,
    env_fp: usize,
    bytes_ptr: *const u8,
    bytes_len: usize,
    resolved_this: JsValue,
    callback_val: JsValue,
    const_last_arg: Option<JsValue>,
    dirty: std::cell::Cell<bool>,
    finished: bool,
}

impl OrdinaryCallbackRunner {
    /// Sets up a single reusable `CallFrame` on `context.vm` when `callback` is an ordinary
    /// JS function with no per-call function scope or binding identifier (covers arrow functions
    /// and local-only regular functions). Returns `Ok(None)` when the caller should fall back
    /// to standard `callback.call(...)`.
    pub(crate) fn try_new(
        callback: &JsObject,
        this_arg: &JsValue,
        arg_count: usize,
        const_last_arg: Option<JsValue>,
        context: &mut Context,
    ) -> JsResult<Option<Self>> {
        use crate::builtins::function::{OrdinaryFunction, ThisMode, function_call};

        let ordinary_call: fn(
            &JsObject,
            usize,
            &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
        ) -> JsResult<crate::object::internal_methods::CallValue> = function_call;
        if !std::ptr::fn_addr_eq(callback.vtable().__call__, ordinary_call) {
            return Ok(None);
        }

        let (code, environments, script_or_module, realm) = {
            let Some(function) = callback.downcast_ref::<OrdinaryFunction>() else {
                return Ok(None);
            };
            if function.code.is_class_constructor()
                || !function.code.is_ordinary()
                || function.code.has_binding_identifier()
                || function.code.has_function_scope()
            {
                return Ok(None);
            }
            (
                function.code.clone(),
                function.environments.clone(),
                function.script_or_module.clone(),
                function.realm().clone(),
            )
        };

        // Ensure lazy functions are compiled once before entering the element loop.
        let code = if code.is_lazy() {
            let compiled = code.compile_lazy(context.interner_mut());
            if let Some(mut func_mut) = callback.downcast_mut::<OrdinaryFunction>() {
                func_mut.code = compiled.clone();
            }
            if compiled.has_binding_identifier() || compiled.has_function_scope() {
                return Ok(None);
            }
            compiled
        } else {
            code
        };

        let lexical_this = code.this_mode == ThisMode::Lexical;
        let resolved_this = if lexical_this || code.strict() {
            this_arg.clone()
        } else if this_arg.is_null_or_undefined() {
            realm.global_this().clone().into()
        } else if this_arg.is_object() {
            this_arg.clone()
        } else {
            // Sloppy non-arrow callbacks box a primitive `thisArg` into a fresh wrapper
            // object on every invocation per spec; fall back to standard `callback.call`.
            return Ok(None);
        };

        context.check_runtime_limits()?;

        let callback_val = JsValue::new(callback.clone());
        let env_fp = environments.len();
        let register_count = code.register_count as usize;
        let bytes_ptr = code.bytecode.bytes.as_ptr();
        let bytes_len = code.bytecode.bytes.len();
        let fp = context.vm.stack.stack.len();

        context
            .vm
            .stack
            .stack
            .reserve(2 + arg_count + register_count);
        context.vm.stack.stack.push(resolved_this.clone());
        context.vm.stack.stack.push(callback_val.clone());
        context
            .vm
            .stack
            .stack
            .resize(fp + 2 + arg_count + register_count, JsValue::undefined());
        if let Some(ref last) = const_last_arg {
            debug_assert!(arg_count > 0);
            context.vm.stack.stack[fp + 2 + arg_count - 1] = last.clone();
        }

        let rp = fp + 2 + arg_count;
        let keep_len = rp + register_count;
        let mut flags = CallFrameFlags::EXIT_EARLY
            | CallFrameFlags::REGISTERS_ALREADY_PUSHED
            | CallFrameFlags::REUSE_ON_RETURN;
        if !lexical_this {
            flags |= CallFrameFlags::THIS_VALUE_CACHED;
        }

        let mut frame = CallFrame::new(code, script_or_module, environments, realm)
            .with_argument_count(arg_count as u32)
            .with_env_fp(env_fp as u32)
            .with_flags(flags);
        frame.fp = fp as u32;
        frame.rp = rp as u32;

        context.vm.push_frame(frame);
        context.vm.host_call_depth += 1;

        Ok(Some(Self {
            fp,
            rp,
            arg_count,
            keep_len,
            env_fp,
            bytes_ptr,
            bytes_len,
            resolved_this,
            callback_val,
            const_last_arg,
            dirty: std::cell::Cell::new(false),
            finished: false,
        }))
    }

    /// Prepares the reused frame's stack window and registers for the next invocation.
    #[inline]
    fn prepare_invocation(&self, context: &mut Context) {
        let stack = &mut context.vm.stack.stack;
        if self.dirty.get() || stack.len() != self.keep_len {
            self.prepare_invocation_slow(context);
            return;
        }
        // Reset frame registers (skipping persistent r0 = undefined) so uninitialized
        // locals are clean on every element.
        let start = self.rp + 1;
        if start < self.keep_len {
            for slot in &mut stack[start..self.keep_len] {
                *slot = JsValue::undefined();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn prepare_invocation_slow(&self, context: &mut Context) {
        let stack = &mut context.vm.stack.stack;
        if stack.len() != self.keep_len {
            stack.truncate(self.fp);
            stack.push(self.resolved_this.clone());
            stack.push(self.callback_val.clone());
            stack.resize(self.keep_len, JsValue::undefined());
            if let Some(ref last) = self.const_last_arg {
                stack[self.fp + 2 + self.arg_count - 1] = last.clone();
            }
        } else {
            let start = self.rp + 1;
            if start < self.keep_len {
                for slot in &mut stack[start..self.keep_len] {
                    *slot = JsValue::undefined();
                }
            }
        }
        context.vm.return_value = JsValue::undefined();
        let frame = context.vm.frame_mut();
        frame.pc = 0;
        frame.loop_iteration_count = 0;
        if frame.environments.len() != self.env_fp {
            frame.environments.truncate(self.env_fp);
        }
        frame.argument_count = self.arg_count as u32;
        self.dirty.set(false);
    }

    #[inline]
    fn invoke(&self, context: &mut Context) -> JsResult<JsValue> {
        let mut dirty = false;
        let rec = context.run_inline_cached(
            self.fp,
            self.rp,
            self.arg_count,
            self.keep_len,
            true,
            self.bytes_ptr,
            self.bytes_len,
            0,
            &mut dirty,
        );
        if dirty {
            self.dirty.set(true);
        }
        rec.consume()
    }

    /// Returns `true` if the last callback invocation stayed on the pure-leaf inline path
    /// (zero side effects, zero property mutations, zero nested calls).
    #[inline]
    pub(crate) fn is_pure_leaf(&self) -> bool {
        !self.dirty.get()
    }

    /// Invokes the callback with 2 arguments `(arg0, arg1)`.
    #[inline]
    pub(crate) fn call_2(
        &self,
        arg0: JsValue,
        arg1: JsValue,
        context: &mut Context,
    ) -> JsResult<JsValue> {
        debug_assert_eq!(self.arg_count, 2);
        self.prepare_invocation(context);
        context.vm.stack.stack[self.fp + 2] = arg0;
        context.vm.stack.stack[self.fp + 3] = arg1;
        self.invoke(context)
    }

    /// Invokes the callback with 3 arguments `(arg0, arg1, const_last_arg)`.
    #[inline]
    pub(crate) fn call_3_const_last(
        &self,
        arg0: JsValue,
        arg1: JsValue,
        context: &mut Context,
    ) -> JsResult<JsValue> {
        debug_assert_eq!(self.arg_count, 3);
        debug_assert!(self.const_last_arg.is_some());
        self.prepare_invocation(context);
        context.vm.stack.stack[self.fp + 2] = arg0;
        context.vm.stack.stack[self.fp + 3] = arg1;
        self.invoke(context)
    }

    /// Invokes the callback with 4 arguments `(arg0, arg1, arg2, const_last_arg)`.
    #[inline]
    pub(crate) fn call_4_const_last(
        &self,
        arg0: JsValue,
        arg1: JsValue,
        arg2: JsValue,
        context: &mut Context,
    ) -> JsResult<JsValue> {
        debug_assert_eq!(self.arg_count, 4);
        debug_assert!(self.const_last_arg.is_some());
        self.prepare_invocation(context);
        context.vm.stack.stack[self.fp + 2] = arg0;
        context.vm.stack.stack[self.fp + 3] = arg1;
        context.vm.stack.stack[self.fp + 4] = arg2;
        self.invoke(context)
    }

    /// Pops the reused `CallFrame`, truncates the stack window, and restores `host_call_depth`.
    /// Must be called on both normal exit and error propagation.
    #[inline]
    pub(crate) fn finish(mut self, context: &mut Context) {
        self.finished = true;
        context.vm.host_call_depth = context.vm.host_call_depth.saturating_sub(1);
        context.vm.pop_frame();
        if context.vm.stack.stack.len() > self.fp {
            context.vm.stack.stack.truncate(self.fp);
        }
    }
}

impl Drop for OrdinaryCallbackRunner {
    fn drop(&mut self) {
        debug_assert!(
            self.finished,
            "OrdinaryCallbackRunner must be explicitly finished before drop"
        );
    }
}

/// Yields once to the executor.
fn yield_now() -> impl Future<Output = ()> {
    struct YieldNow(bool);

    impl Future for YieldNow {
        type Output = ();

        fn poll(mut self: Pin<&mut Self>, cx: &mut task::Context<'_>) -> task::Poll<Self::Output> {
            if self.0 {
                task::Poll::Ready(())
            } else {
                self.0 = true;
                cx.waker().wake_by_ref();
                task::Poll::Pending
            }
        }
    }

    YieldNow(false)
}
