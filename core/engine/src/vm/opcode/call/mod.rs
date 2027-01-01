use std::{cell::RefCell, mem::MaybeUninit};

use boa_string::JsString;
use dynify::Dynify;

use super::{IndexOperand, RegisterOperand};
use crate::{
    Context, JsError, JsExpect, JsObject, JsResult, JsValue, NativeFunction,
    builtins::{Promise, promise::PromiseCapability},
    error::JsNativeError,
    job::NativeAsyncJob,
    module::{ImportAttribute, ModuleKind, ModuleRequest, Referrer},
    object::FunctionObjectBuilder,
    vm::opcode::Operation,
};

/// `CallEval` implements the Opcode Operation for `Opcode::CallEval`
///
/// Operation:
///  - Call a function named "eval".
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallEval;

impl CallEval {
    #[inline(always)]
    pub(super) fn operation(
        (argument_count, scope_index): (IndexOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let func = context
            .vm
            .stack
            .calling_convention_get_function(argument_count.into());

        let Some(object) = func.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("not a callable function")
                .into());
        };

        // Taken from `13.3.6.1 Runtime Semantics: Evaluation`
        //            `CallExpression : CoverCallExpressionAndAsyncArrowHead`
        //
        // <https://tc39.es/ecma262/#sec-function-calls-runtime-semantics-evaluation>
        //
        // 6. If ref is a Reference Record, IsPropertyReference(ref) is false, and ref.[[ReferencedName]] is "eval", then
        //     a. If SameValue(func, %eval%) is true, then
        let eval = context.intrinsics().objects().eval();
        if JsObject::equals(&object, &eval) {
            let arguments = context
                .vm
                .stack
                .calling_convention_pop_arguments(argument_count.into());
            let _func = context.vm.stack.pop();
            let _this = context.vm.stack.pop();
            if let Some(x) = arguments.first() {
                // i. Let argList be ? ArgumentListEvaluation of arguments.
                // ii. If argList has no elements, return undefined.
                // iii. Let evalArg be the first element of argList.
                // iv. If the source text matched by this CallExpression is strict mode code,
                //     let strictCaller be true. Otherwise let strictCaller be false.
                // v. Return ? PerformEval(evalArg, strictCaller, true).
                let strict = context.vm.frame().code_block.strict();
                let scope = context
                    .vm
                    .frame()
                    .code_block()
                    .constant_scope(scope_index.into());
                let result = crate::builtins::eval::Eval::perform_eval(
                    x,
                    true,
                    Some(scope),
                    strict,
                    context,
                )?;
                context.vm.stack.push(result);
            } else {
                // NOTE: This is a deviation from the spec, to optimize the case when we dont pass anything to `eval`.
                context.vm.stack.push(JsValue::undefined());
            }

            return Ok(());
        }

        object.__call__(argument_count.into()).resolve(context)?;
        Ok(())
    }
}

impl Operation for CallEval {
    const NAME: &'static str = "CallEval";
    const INSTRUCTION: &'static str = "INST - CallEval";
    const COST: u8 = 5;
}

/// `CallEvalSpread` implements the Opcode Operation for `Opcode::CallEvalSpread`
///
/// Operation:
///  - Call a function named "eval" where the arguments contain spreads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallEvalSpread;

impl CallEvalSpread {
    #[inline(always)]
    pub(super) fn operation(index: IndexOperand, context: &mut Context) -> JsResult<()> {
        // Get the arguments that are stored as an array object on the stack.
        let arguments_array = context.vm.stack.pop();
        let arguments_array_object = arguments_array
            .as_object()
            .js_expect("arguments array in call spread function must be an object")?;
        let arguments = arguments_array_object
            .borrow()
            .properties()
            .to_dense_indexed_properties()
            .js_expect("arguments array in call spread function must be dense")?;

        let func = context.vm.stack.calling_convention_get_function(0);

        let Some(object) = func.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("not a callable function")
                .into());
        };
        // Taken from `13.3.6.1 Runtime Semantics: Evaluation`
        //            `CallExpression : CoverCallExpressionAndAsyncArrowHead`
        //
        // <https://tc39.es/ecma262/#sec-function-calls-runtime-semantics-evaluation>
        //
        // 6. If ref is a Reference Record, IsPropertyReference(ref) is false, and ref.[[ReferencedName]] is "eval", then
        //     a. If SameValue(func, %eval%) is true, then
        let eval = context.intrinsics().objects().eval();
        if JsObject::equals(&object, &eval) {
            let _func = context.vm.stack.pop();
            let _this = context.vm.stack.pop();
            if let Some(x) = arguments.first() {
                // i. Let argList be ? ArgumentListEvaluation of arguments.
                // ii. If argList has no elements, return undefined.
                // iii. Let evalArg be the first element of argList.
                // iv. If the source text matched by this CallExpression is strict mode code,
                //     let strictCaller be true. Otherwise let strictCaller be false.
                // v. Return ? PerformEval(evalArg, strictCaller, true).
                let strict = context.vm.frame().code_block.strict();
                let scope = context.vm.frame().code_block().constant_scope(index.into());
                let result = crate::builtins::eval::Eval::perform_eval(
                    x,
                    true,
                    Some(scope),
                    strict,
                    context,
                )?;
                context.vm.stack.push(result);
            } else {
                // NOTE: This is a deviation from the spec, to optimize the case when we dont pass anything to `eval`.
                context.vm.stack.push(JsValue::undefined());
            }

            return Ok(());
        }

        let argument_count = arguments.len();
        context
            .vm
            .stack
            .calling_convention_push_arguments(&arguments);

        object.__call__(argument_count).resolve(context)?;
        Ok(())
    }
}

impl Operation for CallEvalSpread {
    const NAME: &'static str = "CallEvalSpread";
    const INSTRUCTION: &'static str = "INST - CallEvalSpread";
    const COST: u8 = 5;
}

/// `Call` implements the Opcode Operation for `Opcode::Call`
///
/// Operation:
///  - Call a function
#[derive(Debug, Clone, Copy)]
pub(crate) struct Call;

impl Call {
    /// Combined fast path for `Opcode::Call` that inspects `stack[base + 1]` once and
    /// dispatches either a compiled `OrdinaryFunction` directly onto the VM frame stack or
    /// a non-reentrant leaf collection method (`Array.prototype.push`, `Map`/`Set` hot ops)
    /// directly in place on the VM stack.
    #[inline]
    pub(crate) fn try_fast_call(
        argument_count: usize,
        context: &mut Context,
    ) -> Option<JsResult<()>> {
        use crate::{
            builtins::function::{OrdinaryFunction, ThisMode, function_call},
            native_function::{NativeFunctionObject, native_function_call},
            vm::{CallFrame, CallFrameFlags},
        };

        let stack_len = context.vm.stack.stack.len();
        let base = stack_len - argument_count - 2;
        // Stack layout: [..., this (base), func (base+1), arg0 (base+2), ...]
        let ordinary_call: fn(
            &JsObject,
            usize,
            &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
        ) -> JsResult<crate::object::internal_methods::CallValue> = function_call;
        let native_call: fn(
            &JsObject,
            usize,
            &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
        ) -> JsResult<crate::object::internal_methods::CallValue> = native_function_call;

        enum FastTarget {
            Ordinary(
                boa_gc::Gc<crate::vm::CodeBlock>,
                crate::environments::EnvironmentStack,
                Option<crate::vm::ActiveRunnable>,
                crate::realm::Realm,
            ),
            Native(crate::native_function::NativeFunctionPointer),
        }

        let target = {
            let func_obj = context.vm.stack.stack[base + 1].as_object_borrowed()?;
            let vcall = func_obj.vtable().__call__;
            if std::ptr::fn_addr_eq(vcall, ordinary_call) {
                let function = func_obj.downcast_ref::<OrdinaryFunction>()?;
                if function.code.is_lazy()
                    || function.code.is_class_constructor()
                    || function.code.has_binding_identifier()
                    || function.code.has_function_scope()
                    || function.code.graph_walk.is_some()
                {
                    return None;
                }
                FastTarget::Ordinary(
                    function.code.clone(),
                    function.environments.clone(),
                    function.script_or_module.clone(),
                    function.realm().clone(),
                )
            } else if std::ptr::fn_addr_eq(vcall, native_call) {
                let nf = func_obj.downcast_ref::<NativeFunctionObject>()?;
                if nf.constructor.is_some() {
                    return None;
                }
                FastTarget::Native(nf.f.as_fn_ptr()?)
            } else {
                return None;
            }
        };

        match target {
            FastTarget::Ordinary(code, environments, script_or_module, realm) => {
                if let Err(err) = context.check_runtime_limits() {
                    return Some(Err(err));
                }

                let lexical_this = code.this_mode == ThisMode::Lexical;
                let flags = if lexical_this {
                    CallFrameFlags::empty()
                } else if code.strict() {
                    CallFrameFlags::THIS_VALUE_CACHED
                } else {
                    let this_val = context.vm.stack.stack[base].clone();
                    if this_val.is_null_or_undefined() {
                        context.vm.stack.stack[base] = realm.global_this().clone().into();
                        CallFrameFlags::THIS_VALUE_CACHED
                    } else if this_val.is_object() {
                        CallFrameFlags::THIS_VALUE_CACHED
                    } else {
                        let obj = match this_val.to_object(context) {
                            Ok(o) => o,
                            Err(e) => return Some(Err(e)),
                        };
                        context.vm.stack.stack[base] = obj.into();
                        CallFrameFlags::THIS_VALUE_CACHED
                    }
                };

                let env_fp = environments.len() as u32;
                let frame = CallFrame::new(code, script_or_module, environments, realm)
                    .with_argument_count(argument_count as u32)
                    .with_env_fp(env_fp)
                    .with_flags(flags);

                context.vm.push_frame(frame);
                Some(Ok(()))
            }
            FastTarget::Native(fn_ptr) => {
                Self::exec_fast_native(fn_ptr, base, argument_count, context)
            }
        }
    }

    /// Fast path for calling non-reentrant leaf native collection methods (`Array.push/pop`,
    /// `Map.get/set/has`, `Set.add/has`) directly on the VM stack without pushing/popping frames.
    #[inline]
    pub(crate) fn try_fast_native_call(
        argument_count: usize,
        context: &mut Context,
    ) -> Option<JsResult<()>> {
        use crate::native_function::{NativeFunctionObject, native_function_call};

        let stack_len = context.vm.stack.stack.len();
        let base = stack_len - argument_count - 2;
        let native_call: fn(
            &JsObject,
            usize,
            &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
        ) -> JsResult<crate::object::internal_methods::CallValue> = native_function_call;

        let fn_ptr = {
            let func_obj = context.vm.stack.stack[base + 1].as_object_borrowed()?;
            if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, native_call) {
                return None;
            }
            let nf = func_obj.downcast_ref::<NativeFunctionObject>()?;
            if nf.constructor.is_some() {
                return None;
            }
            nf.f.as_fn_ptr()?
        };
        Self::exec_fast_native(fn_ptr, base, argument_count, context)
    }

    #[inline]
    fn exec_fast_native(
        fn_ptr: crate::native_function::NativeFunctionPointer,
        base: usize,
        argument_count: usize,
        context: &mut Context,
    ) -> Option<JsResult<()>> {
        use crate::builtins::{
            Array, Map, Set, canonicalize_keyed_collection_key, map::ordered_map::OrderedMap,
            set::ordered_set::OrderedSet,
        };
        {
            let array_push: crate::native_function::NativeFunctionPointer = Array::push;
            if std::ptr::fn_addr_eq(fn_ptr, array_push) {
                if Array::array_proto_chain_has_no_indices(context) {
                    let default_array_shape = context
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .to_addr_usize();
                    let new_len_opt = {
                        let (head, args) = context.vm.stack.stack.split_at_mut(base + 2);
                        let this_obj = head[base].as_object_borrowed()?;
                        if !this_obj.is_array() {
                            return None;
                        }
                        let mut borrowed = this_obj.borrow_mut();
                        if !borrowed.extensible()
                            || borrowed.shape().to_addr_usize() != default_array_shape
                        {
                            return None;
                        }
                        let props = borrowed.properties_mut();
                        let cur_len = props.storage[0]
                            .as_i32()
                            .and_then(|n| u32::try_from(n).ok())?;
                        if props.indexed_properties.dense_len() != Some(cur_len as usize) {
                            return None;
                        }
                        let new_len = cur_len.checked_add(argument_count as u32)?;
                        let mut all_dense = true;
                        for arg in args.iter().take(argument_count) {
                            if !props.indexed_properties.push_dense(arg) {
                                all_dense = false;
                                break;
                            }
                        }
                        if all_dense {
                            props.storage[0] = new_len.into();
                            Some(new_len)
                        } else {
                            None
                        }
                    };
                    if let Some(new_len) = new_len_opt {
                        context.vm.stack.stack[base] = new_len.into();
                        context.vm.stack.stack.truncate(base + 1);
                        return Some(Ok(()));
                    }
                }
                return None;
            }

            let array_pop: crate::native_function::NativeFunctionPointer = Array::pop;
            if std::ptr::fn_addr_eq(fn_ptr, array_pop) && argument_count == 0 {
                if Array::array_proto_chain_has_no_indices(context) {
                    let default_array_shape = context
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .to_addr_usize();
                    let popped = {
                        let this_obj = context.vm.stack.stack[base].as_object_borrowed()?;
                        if !this_obj.is_array() {
                            return None;
                        }
                        let mut borrowed = this_obj.borrow_mut();
                        if !borrowed.extensible()
                            || borrowed.shape().to_addr_usize() != default_array_shape
                        {
                            return None;
                        }
                        let props = borrowed.properties_mut();
                        let cur_len = props.storage[0]
                            .as_i32()
                            .and_then(|n| u32::try_from(n).ok())?;
                        if cur_len == 0 {
                            Some(JsValue::undefined())
                        } else if props.indexed_properties.dense_len() == Some(cur_len as usize) {
                            let val = props.indexed_properties.pop_dense()?;
                            props.storage[0] = (cur_len - 1).into();
                            Some(val)
                        } else {
                            None
                        }
                    };
                    if let Some(val) = popped {
                        context.vm.stack.stack[base] = val;
                        context.vm.stack.stack.truncate(base + 1);
                        return Some(Ok(()));
                    }
                }
                return None;
            }

            let map_set: crate::native_function::NativeFunctionPointer = Map::set;
            if std::ptr::fn_addr_eq(fn_ptr, map_set) {
                {
                    let (head, args) = context.vm.stack.stack.split_at_mut(base + 2);
                    let this_obj = head[base].as_object_borrowed()?;
                    let mut map = this_obj.downcast_mut::<OrderedMap<JsValue>>()?;
                    let key = if argument_count > 0 {
                        let raw = std::mem::replace(&mut args[0], JsValue::undefined());
                        if raw.as_i32().is_some() {
                            raw
                        } else {
                            canonicalize_keyed_collection_key(raw)
                        }
                    } else {
                        JsValue::undefined()
                    };
                    let val = if argument_count > 1 {
                        std::mem::replace(&mut args[1], JsValue::undefined())
                    } else {
                        JsValue::undefined()
                    };
                    map.insert(key, val);
                }
                context.vm.stack.stack.truncate(base + 1);
                return Some(Ok(()));
            }
            let set_add: crate::native_function::NativeFunctionPointer = Set::add;
            if std::ptr::fn_addr_eq(fn_ptr, set_add) {
                {
                    let (head, args) = context.vm.stack.stack.split_at_mut(base + 2);
                    let this_obj = head[base].as_object_borrowed()?;
                    let mut set = this_obj.downcast_mut::<OrderedSet>()?;
                    let val = if argument_count > 0 {
                        let raw = std::mem::replace(&mut args[0], JsValue::undefined());
                        if raw.as_i32().is_some() {
                            raw
                        } else {
                            canonicalize_keyed_collection_key(raw)
                        }
                    } else {
                        JsValue::undefined()
                    };
                    set.add(val);
                }
                context.vm.stack.stack.truncate(base + 1);
                return Some(Ok(()));
            }
            let map_get: crate::native_function::NativeFunctionPointer = Map::get;
            if std::ptr::fn_addr_eq(fn_ptr, map_get) {
                let this_obj = context.vm.stack.stack[base].as_object_borrowed()?;
                let map = this_obj.downcast_ref::<OrderedMap<JsValue>>()?;
                let result = if argument_count > 0 {
                    map.get(&context.vm.stack.stack[base + 2])
                        .cloned()
                        .unwrap_or_default()
                } else {
                    map.get(&JsValue::undefined()).cloned().unwrap_or_default()
                };
                drop(map);
                drop(this_obj);
                context.vm.stack.stack[base] = result;
                context.vm.stack.stack.truncate(base + 1);
                return Some(Ok(()));
            }
            let set_has: crate::native_function::NativeFunctionPointer = Set::has;
            if std::ptr::fn_addr_eq(fn_ptr, set_has) {
                let this_obj = context.vm.stack.stack[base].as_object_borrowed()?;
                let set = this_obj.downcast_ref::<OrderedSet>()?;
                let hit = if argument_count > 0 {
                    set.contains(&context.vm.stack.stack[base + 2])
                } else {
                    set.contains(&JsValue::undefined())
                };
                drop(set);
                drop(this_obj);
                context.vm.stack.stack[base] = JsValue::from(hit);
                context.vm.stack.stack.truncate(base + 1);
                return Some(Ok(()));
            }
            let map_has: crate::native_function::NativeFunctionPointer = Map::has;
            if std::ptr::fn_addr_eq(fn_ptr, map_has) {
                let this_obj = context.vm.stack.stack[base].as_object_borrowed()?;
                let map = this_obj.downcast_ref::<OrderedMap<JsValue>>()?;
                let hit = if argument_count > 0 {
                    map.contains_key(&context.vm.stack.stack[base + 2])
                } else {
                    map.contains_key(&JsValue::undefined())
                };
                drop(map);
                drop(this_obj);
                context.vm.stack.stack[base] = JsValue::from(hit);
                context.vm.stack.stack.truncate(base + 1);
                return Some(Ok(()));
            }

            let has_own_prop: crate::native_function::NativeFunctionPointer =
                crate::builtins::OrdinaryObject::has_own_property;
            if std::ptr::fn_addr_eq(fn_ptr, has_own_prop) {
                let hit_opt = {
                    let stack = &context.vm.stack.stack;
                    stack[base].as_object_borrowed().and_then(|obj| {
                        let key = if argument_count > 0 {
                            &stack[base + 2]
                        } else {
                            &JsValue::undefined()
                        };
                        crate::builtins::OrdinaryObject::fast_has_own_property(
                            &obj,
                            key,
                            &context.vm,
                        )
                    })
                };
                if let Some(hit) = hit_opt {
                    context.vm.stack.stack[base] = JsValue::from(hit);
                    context.vm.stack.stack.truncate(base + 1);
                    return Some(Ok(()));
                }
            }

            let obj_to_string: crate::native_function::NativeFunctionPointer =
                crate::builtins::OrdinaryObject::to_string;
            if std::ptr::fn_addr_eq(fn_ptr, obj_to_string) {
                let res_opt =
                    crate::builtins::OrdinaryObject::fast_to_string(&context.vm.stack.stack[base], context);
                if let Some(res) = res_opt {
                    context.vm.stack.stack[base] = res;
                    context.vm.stack.stack.truncate(base + 1);
                    return Some(Ok(()));
                }
            }

            let fn_proto_call: crate::native_function::NativeFunctionPointer =
                crate::builtins::function::BuiltInFunctionObject::call;
            if std::ptr::fn_addr_eq(fn_ptr, fn_proto_call) {
                use crate::native_function::{NativeFunctionObject, native_function_call};
                let native_call: fn(
                    &JsObject,
                    usize,
                    &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                ) -> JsResult<crate::object::internal_methods::CallValue> = native_function_call;
                let target_native = {
                    let stack = &context.vm.stack.stack;
                    stack[base].as_object_borrowed().and_then(|obj| {
                        if !std::ptr::fn_addr_eq(obj.vtable().__call__, native_call) {
                            return None;
                        }
                        let nf = obj.downcast_ref::<NativeFunctionObject>()?;
                        if nf.constructor.is_some() {
                            return None;
                        }
                        nf.f.as_fn_ptr()
                    })
                };
                if let Some(t_ptr) = target_native {
                    if std::ptr::fn_addr_eq(t_ptr, obj_to_string) {
                        let this_arg = if argument_count >= 1 {
                            &context.vm.stack.stack[base + 2]
                        } else {
                            &JsValue::undefined()
                        };
                        if let Some(res) =
                            crate::builtins::OrdinaryObject::fast_to_string(this_arg, context)
                        {
                            context.vm.stack.stack[base] = res;
                            context.vm.stack.stack.truncate(base + 1);
                            return Some(Ok(()));
                        }
                    } else if std::ptr::fn_addr_eq(t_ptr, has_own_prop) && argument_count >= 1 {
                        let hit_opt = {
                            let stack = &context.vm.stack.stack;
                            stack[base + 2].as_object_borrowed().and_then(|obj| {
                                let key = if argument_count >= 2 {
                                    &stack[base + 3]
                                } else {
                                    &JsValue::undefined()
                                };
                                crate::builtins::OrdinaryObject::fast_has_own_property(
                                    &obj,
                                    key,
                                    &context.vm,
                                )
                            })
                        };
                        if let Some(hit) = hit_opt {
                            context.vm.stack.stack[base] = JsValue::from(hit);
                            context.vm.stack.stack.truncate(base + 1);
                            return Some(Ok(()));
                        }
                    }
                }
            }

            let string_char_code_at: crate::native_function::NativeFunctionPointer =
                crate::builtins::String::char_code_at;
            if std::ptr::fn_addr_eq(fn_ptr, string_char_code_at) {
                let res_opt = {
                    let stack = &context.vm.stack.stack;
                    stack[base].as_string().and_then(|s| {
                        let pos = if argument_count == 0 {
                            0i64
                        } else if let Some(i) = stack[base + 2].as_i32() {
                            i64::from(i)
                        } else if let Some(n) = stack[base + 2].as_number() {
                            if n.is_nan() {
                                0i64
                            } else if !n.is_finite() {
                                return Some(JsValue::nan());
                            } else {
                                n.trunc() as i64
                            }
                        } else if stack[base + 2].is_undefined() {
                            0i64
                        } else {
                            return None;
                        };
                        if pos >= 0 && (pos as usize) < s.len() {
                            // SAFETY: bounds checked above.
                            Some(JsValue::from(i32::from(unsafe {
                                s.code_unit_at(pos as usize).unwrap_unchecked()
                            })))
                        } else {
                            Some(JsValue::nan())
                        }
                    })
                };
                if let Some(res) = res_opt {
                    context.vm.stack.stack[base] = res;
                    context.vm.stack.stack.truncate(base + 1);
                    return Some(Ok(()));
                }
            }

            let string_slice: crate::native_function::NativeFunctionPointer =
                crate::builtins::String::slice;
            if std::ptr::fn_addr_eq(fn_ptr, string_slice) {
                let res_opt = {
                    let stack = &context.vm.stack.stack;
                    stack[base].as_string().and_then(|s| {
                        let len = s.len() as i64;
                        let from = if argument_count == 0 || stack[base + 2].is_undefined() {
                            0usize
                        } else if let Some(i0) = stack[base + 2].as_i32() {
                            let i0 = i64::from(i0);
                            if i0 < 0 {
                                (len + i0).max(0) as usize
                            } else {
                                i0.min(len) as usize
                            }
                        } else {
                            return None;
                        };
                        let to = if argument_count < 2 || stack[base + 3].is_undefined() {
                            len as usize
                        } else if let Some(i1) = stack[base + 3].as_i32() {
                            let i1 = i64::from(i1);
                            if i1 < 0 {
                                (len + i1).max(0) as usize
                            } else {
                                i1.min(len) as usize
                            }
                        } else {
                            return None;
                        };
                        Some(if from >= to {
                            crate::js_string!().into()
                        } else {
                            // SAFETY: `0 <= from < to <= s.len()`.
                            unsafe { JsString::slice_unchecked(&s, from, to).into() }
                        })
                    })
                };
                if let Some(res) = res_opt {
                    context.vm.stack.stack[base] = res;
                    context.vm.stack.stack.truncate(base + 1);
                    return Some(Ok(()));
                }
            }

            if argument_count == 1
                && let Some(n) = context.vm.stack.stack[base + 2].as_number_cheap()
            {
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
                let math_res = if std::ptr::fn_addr_eq(fn_ptr, math_sqrt) {
                    Some(n.sqrt())
                } else if std::ptr::fn_addr_eq(fn_ptr, math_exp) {
                    Some(n.exp())
                } else if std::ptr::fn_addr_eq(fn_ptr, math_abs) {
                    Some(n.abs())
                } else if std::ptr::fn_addr_eq(fn_ptr, math_floor) {
                    Some(n.floor())
                } else if std::ptr::fn_addr_eq(fn_ptr, math_ceil) {
                    Some(n.ceil())
                } else if std::ptr::fn_addr_eq(fn_ptr, math_trunc) {
                    Some(n.trunc())
                } else if std::ptr::fn_addr_eq(fn_ptr, math_fround) {
                    Some(f64::from(n as f32))
                } else if std::ptr::fn_addr_eq(fn_ptr, math_sin) {
                    Some(n.sin())
                } else if std::ptr::fn_addr_eq(fn_ptr, math_cos) {
                    Some(n.cos())
                } else if std::ptr::fn_addr_eq(fn_ptr, math_log) {
                    Some(n.ln())
                } else {
                    None
                };
                if let Some(val) = math_res {
                    context.vm.stack.stack[base] = JsValue::new(val);
                    context.vm.stack.stack.truncate(base + 1);
                    return Some(Ok(()));
                }
            }

            None
        }
    }

    #[inline(always)]
    pub(super) fn operation(argument_count: IndexOperand, context: &mut Context) -> JsResult<()> {
        let arg_count: usize = argument_count.into();
        if let Some(res) = Self::try_fast_call(arg_count, context) {
            return res;
        }

        let func = context.vm.stack.calling_convention_get_function(arg_count);

        let Some(object) = func.as_object() else {
            return Err(Self::handle_not_callable());
        };

        // Direct in-VM dispatch for `Function.prototype.call` and `Function.prototype.apply`:
        // rewrites `[target, call/apply, new_this, ...args]` into `[new_this, target, ...args]`
        // and calls `target.__call__(fwd_args)` directly on the active VM frame stack, avoiding
        // `BuiltInFunctionObject::call/apply` -> `JsObject::call` -> recursive `Context::run`.
        {
            use crate::native_function::{NativeFunctionObject, native_function_call};
            let native_call: fn(
                &JsObject,
                usize,
                &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
            ) -> JsResult<crate::object::internal_methods::CallValue> = native_function_call;
            let fn_ptr_opt = if std::ptr::fn_addr_eq(object.vtable().__call__, native_call) {
                object
                    .downcast_ref::<NativeFunctionObject>()
                    .filter(|nf| nf.constructor.is_none())
                    .and_then(|nf| nf.f.as_fn_ptr())
            } else {
                None
            };
            if let Some(fn_ptr) = fn_ptr_opt {
                let fn_proto_call: crate::native_function::NativeFunctionPointer =
                    crate::builtins::function::BuiltInFunctionObject::call;
                let fn_proto_apply: crate::native_function::NativeFunctionPointer =
                    crate::builtins::function::BuiltInFunctionObject::apply;
                if std::ptr::fn_addr_eq(fn_ptr, fn_proto_call) {
                    let stack_len = context.vm.stack.stack.len();
                    let base = stack_len - arg_count - 2;
                    let target_obj = context.vm.stack.stack[base].as_object();
                    if let Some(target) = target_obj
                        && target.is_callable()
                    {
                        let fwd_args = arg_count.saturating_sub(1);
                        let stack = &mut context.vm.stack.stack;
                        let target_val = std::mem::replace(&mut stack[base], JsValue::undefined());
                        let new_this = if arg_count >= 1 {
                            std::mem::replace(&mut stack[base + 2], JsValue::undefined())
                        } else {
                            JsValue::undefined()
                        };
                        stack[base] = new_this;
                        stack[base + 1] = target_val;
                        for i in 0..fwd_args {
                            let v = std::mem::replace(&mut stack[base + 3 + i], JsValue::undefined());
                            stack[base + 2 + i] = v;
                        }
                        stack.truncate(base + 2 + fwd_args);
                        if let Some(res) = Self::try_fast_call(fwd_args, context) {
                            return res;
                        }
                        target.__call__(fwd_args).resolve(context)?;
                        return Ok(());
                    }
                } else if std::ptr::fn_addr_eq(fn_ptr, fn_proto_apply) {
                    let stack_len = context.vm.stack.stack.len();
                    let base = stack_len - arg_count - 2;
                    let target_obj = context.vm.stack.stack[base].as_object();
                    if let Some(target) = target_obj
                        && target.is_callable()
                    {
                        let dense_args: Option<Vec<JsValue>> = if arg_count < 2
                            || context.vm.stack.stack[base + 3].is_null_or_undefined()
                        {
                            Some(Vec::new())
                        } else if let Some(arr_obj) =
                            context.vm.stack.stack[base + 3].as_object_borrowed()
                            && arr_obj.is_array()
                            && crate::builtins::Array::array_proto_chain_has_no_indices(context)
                        {
                            let default_array_shape = context
                                .intrinsics()
                                .templates()
                                .array()
                                .shape()
                                .to_addr_usize();
                            let borrowed = arr_obj.borrow();
                            if borrowed.shape().to_addr_usize() == default_array_shape
                                && let Some(len) = borrowed.properties().storage[0]
                                    .as_i32()
                                    .and_then(|n| usize::try_from(n).ok())
                                && len <= 64
                                && borrowed.properties().indexed_properties.dense_len() == Some(len)
                            {
                                borrowed
                                    .properties()
                                    .to_dense_indexed_properties()
                                    .map(|tv| tv.into_iter().collect())
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(args_vec) = dense_args {
                            let fwd_args = args_vec.len();
                            let stack = &mut context.vm.stack.stack;
                            let target_val =
                                std::mem::replace(&mut stack[base], JsValue::undefined());
                            let new_this = if arg_count >= 1 {
                                std::mem::replace(&mut stack[base + 2], JsValue::undefined())
                            } else {
                                JsValue::undefined()
                            };
                            stack.truncate(base);
                            stack.push(new_this);
                            stack.push(target_val);
                            stack.extend(args_vec);
                            if let Some(res) = Self::try_fast_call(fwd_args, context) {
                                return res;
                            }
                            target.__call__(fwd_args).resolve(context)?;
                            return Ok(());
                        }
                    }
                }
            }
        }

        object.__call__(arg_count).resolve(context)?;

        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn handle_not_callable() -> JsError {
        JsNativeError::typ()
            .with_message("not a callable function")
            .into()
    }
}

impl Operation for Call {
    const NAME: &'static str = "Call";
    const INSTRUCTION: &'static str = "INST - Call";
    const COST: u8 = 3;
}

/// `CallMethod1` implements a register-based 1-argument method call `dst = object.<ic>(arg)`
/// for hot collection methods (`push`, `add`, `get`, `has`) without cloning `this`/`func`
/// or pushing/popping the VM stack on the monomorphic native fast path.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallMethod1;

impl CallMethod1 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, object, ic_index, arg): (
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        use crate::{
            builtins::{
                Array, Map, Set, canonicalize_keyed_collection_key, map::ordered_map::OrderedMap,
                set::ordered_set::OrderedSet,
            },
            native_function::{NativeFunctionObject, native_function_call},
        };

        let rp = context.vm.frame().rp as usize;
        let obj_idx = rp + usize::from(object);
        let arg_idx = rp + usize::from(arg);
        let dst_raw = u32::from(dst);
        let dst_idx = if dst_raw != u32::MAX {
            Some(rp + dst_raw as usize)
        } else {
            None
        };

        let default_array_shape = context
            .intrinsics()
            .templates()
            .array()
            .shape()
            .to_addr_usize();

        enum FastOutcome {
            ArrayPushDone(u32),
            OtherNative(crate::native_function::NativeFunctionPointer),
            Slow,
        }

        let outcome = {
            let stack = &context.vm.stack.stack;
            if let Some(obj_ref) = stack[obj_idx].as_object_borrowed() {
                let ic = &context.vm.frame().code_block().ic[usize::from(ic_index)];
                let epoch = boa_gc::collection_epoch();
                let mega = &context.vm.megamorphic_cache;
                let native_call: fn(
                    &JsObject,
                    usize,
                    &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                )
                    -> JsResult<crate::object::internal_methods::CallValue> = native_function_call;
                let array_push: crate::native_function::NativeFunctionPointer = Array::push;

                if obj_ref.is_array() {
                    let mut borrowed = obj_ref.borrow_mut();
                    let fn_ptr = ic
                        .with_value_ref_with_mega(&borrowed, epoch, mega, |slot, method_val| {
                            if slot.attributes.has_get() {
                                return None;
                            }
                            let fn_obj = method_val.as_object_borrowed()?;
                            if !std::ptr::fn_addr_eq(fn_obj.vtable().__call__, native_call) {
                                return None;
                            }
                            let nf = fn_obj.downcast_ref::<NativeFunctionObject>()?;
                            if nf.constructor.is_some() {
                                return None;
                            }
                            nf.f.as_fn_ptr()
                        })
                        .flatten();
                    if let Some(fn_ptr) = fn_ptr {
                        if std::ptr::fn_addr_eq(fn_ptr, array_push)
                            && borrowed.extensible()
                            && borrowed.shape().to_addr_usize() == default_array_shape
                            && Array::array_proto_chain_has_no_indices(context)
                        {
                            let props = borrowed.properties_mut();
                            if let Some(cur_len) = props.storage[0]
                                .as_i32()
                                .and_then(|n| u32::try_from(n).ok())
                                && props.indexed_properties.dense_len() == Some(cur_len as usize)
                                && let Some(new_len) = cur_len.checked_add(1)
                                && props.indexed_properties.push_dense(&stack[arg_idx])
                            {
                                props.storage[0] = new_len.into();
                                FastOutcome::ArrayPushDone(new_len)
                            } else {
                                FastOutcome::Slow
                            }
                        } else {
                            FastOutcome::OtherNative(fn_ptr)
                        }
                    } else {
                        FastOutcome::Slow
                    }
                } else {
                    let borrowed = obj_ref.borrow();
                    match ic
                        .with_value_ref_with_mega(&borrowed, epoch, mega, |slot, method_val| {
                            if slot.attributes.has_get() {
                                return None;
                            }
                            let fn_obj = method_val.as_object_borrowed()?;
                            if !std::ptr::fn_addr_eq(fn_obj.vtable().__call__, native_call) {
                                return None;
                            }
                            let nf = fn_obj.downcast_ref::<NativeFunctionObject>()?;
                            if nf.constructor.is_some() {
                                return None;
                            }
                            nf.f.as_fn_ptr()
                        })
                        .flatten()
                    {
                        Some(fn_ptr) => FastOutcome::OtherNative(fn_ptr),
                        None => FastOutcome::Slow,
                    }
                }
            } else {
                FastOutcome::Slow
            }
        };

        match outcome {
            FastOutcome::ArrayPushDone(new_len) => {
                if let Some(di) = dst_idx {
                    context.vm.stack.stack[di] = new_len.into();
                }
                return Ok(());
            }
            FastOutcome::OtherNative(fn_ptr) => {
                let has_own_prop: crate::native_function::NativeFunctionPointer =
                    crate::builtins::OrdinaryObject::has_own_property;
                if std::ptr::fn_addr_eq(fn_ptr, has_own_prop) {
                    let hit_opt = {
                        let stack = &context.vm.stack.stack;
                        stack[obj_idx].as_object_borrowed().and_then(|this_obj| {
                            crate::builtins::OrdinaryObject::fast_has_own_property(
                                &this_obj,
                                &stack[arg_idx],
                                &context.vm,
                            )
                        })
                    };
                    if let Some(hit) = hit_opt {
                        if let Some(di) = dst_idx {
                            context.vm.stack.stack[di] = JsValue::from(hit);
                        }
                        return Ok(());
                    }
                }
                let set_add: crate::native_function::NativeFunctionPointer = Set::add;
                if std::ptr::fn_addr_eq(fn_ptr, set_add) {
                    let done = {
                        let stack = &context.vm.stack.stack;
                        if let Some(this_obj) = stack[obj_idx].as_object_borrowed()
                            && let Some(mut set) = this_obj.downcast_mut::<OrderedSet>()
                        {
                            let raw = stack[arg_idx].clone();
                            let val = if raw.as_i32().is_some() {
                                raw
                            } else {
                                canonicalize_keyed_collection_key(raw)
                            };
                            set.add(val);
                            true
                        } else {
                            false
                        }
                    };
                    if done {
                        if let Some(di) = dst_idx {
                            let this_val = context.vm.stack.stack[obj_idx].clone();
                            context.vm.stack.stack[di] = this_val;
                        }
                        return Ok(());
                    }
                } else {
                    let map_get: crate::native_function::NativeFunctionPointer = Map::get;
                    if std::ptr::fn_addr_eq(fn_ptr, map_get) {
                        let res_opt = {
                            let stack = &context.vm.stack.stack;
                            stack[obj_idx].as_object_borrowed().and_then(|this_obj| {
                                let map = this_obj.downcast_ref::<OrderedMap<JsValue>>()?;
                                Some(map.get(&stack[arg_idx]).cloned().unwrap_or_default())
                            })
                        };
                        if let Some(result) = res_opt {
                            if let Some(di) = dst_idx {
                                context.vm.stack.stack[di] = result;
                            }
                            return Ok(());
                        }
                    } else {
                        let set_has: crate::native_function::NativeFunctionPointer = Set::has;
                        if std::ptr::fn_addr_eq(fn_ptr, set_has) {
                            let hit_opt = {
                                let stack = &context.vm.stack.stack;
                                stack[obj_idx].as_object_borrowed().and_then(|this_obj| {
                                    let set = this_obj.downcast_ref::<OrderedSet>()?;
                                    Some(set.contains(&stack[arg_idx]))
                                })
                            };
                            if let Some(hit) = hit_opt {
                                if let Some(di) = dst_idx {
                                    context.vm.stack.stack[di] = JsValue::from(hit);
                                }
                                return Ok(());
                            }
                        } else {
                            let map_has: crate::native_function::NativeFunctionPointer = Map::has;
                            if std::ptr::fn_addr_eq(fn_ptr, map_has) {
                                let hit_opt = {
                                    let stack = &context.vm.stack.stack;
                                    stack[obj_idx].as_object_borrowed().and_then(|this_obj| {
                                        let map = this_obj.downcast_ref::<OrderedMap<JsValue>>()?;
                                        Some(map.contains_key(&stack[arg_idx]))
                                    })
                                };
                                if let Some(hit) = hit_opt {
                                    if let Some(di) = dst_idx {
                                        context.vm.stack.stack[di] = JsValue::from(hit);
                                    }
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
            }
            FastOutcome::Slow => {}
        }

        Self::operation_slow((dst, object, ic_index, arg), context)
    }

    #[cold]
    #[inline(never)]
    fn operation_slow(
        (dst, object, ic_index, arg): (
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let this_val = context.vm.get_register(object.into()).clone();
        let method_val =
            crate::vm::opcode::get_by_name_value::<false>(&this_val, &this_val, ic_index, context)?;
        let Some(func_obj) = method_val.as_object() else {
            return Err(Call::handle_not_callable());
        };
        let arg_val = context.vm.get_register(arg.into()).clone();
        if try_dispatch_ordinary_method_in_vm(
            &this_val,
            &method_val,
            &func_obj,
            &[arg_val.clone()],
            dst,
            ic_index,
            context,
        )? {
            return Ok(());
        }
        let result = func_obj.call(&this_val, &[arg_val], context)?;
        context.vm.frame().code_block().ic[usize::from(ic_index)]
            .refresh_fast_cb(&this_val, &method_val);
        if u32::from(dst) != u32::MAX {
            context.vm.set_register(dst.into(), result);
        }
        Ok(())
    }
}

/// Pushes an ordinary non-async, non-generator JS method call (or `Function.prototype.call` /
/// `Function.prototype.apply` targeting one) directly onto the active VM frame stack with
/// `direct_ret_dst`, avoiding a recursive `Context::run()` call.
#[inline]
fn try_dispatch_ordinary_method_in_vm(
    this_val: &JsValue,
    method_val: &JsValue,
    func_obj: &JsObject,
    args: &[JsValue],
    dst: RegisterOperand,
    ic_index: IndexOperand,
    context: &mut Context,
) -> JsResult<bool> {
    use crate::{
        builtins::function::{BuiltInFunctionObject, OrdinaryFunction, function_call},
        native_function::{NativeFunctionObject, native_function_call},
    };
    let ordinary_call: fn(
        &JsObject,
        usize,
        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
    ) -> JsResult<crate::object::internal_methods::CallValue> = function_call;
    if std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
        let eligible = func_obj.downcast_ref::<OrdinaryFunction>().is_some_and(|f| {
            !f.code.is_async() && !f.code.is_generator() && !f.code.is_class_constructor()
        });
        if !eligible {
            return Ok(false);
        }
        let argc = args.len();
        context.vm.stack.push(this_val.clone());
        context.vm.stack.push(method_val.clone());
        for a in args {
            context.vm.stack.push(a.clone());
        }
        let direct_ret = if u32::from(dst) == u32::MAX {
            crate::vm::CallFrame::DIRECT_RET_DISCARD
        } else {
            u32::from(dst)
        };
        let completed = if let Some(res) = Call::try_fast_call(argc, context) {
            res?;
            false
        } else {
            func_obj.__call__(argc).resolve(context)?
        };
        if completed {
            let result = context.vm.stack.pop();
            if u32::from(dst) != u32::MAX {
                context.vm.set_register(dst.into(), result);
            }
            context.vm.frame().code_block().ic[usize::from(ic_index)]
                .refresh_fast_cb(this_val, method_val);
            return Ok(true);
        }
        context.vm.frame_mut().direct_ret_dst = direct_ret;
        let caller_idx = context.vm.frames.len() - 2;
        context.vm.frames[caller_idx].code_block().ic[usize::from(ic_index)]
            .refresh_fast_cb(this_val, method_val);
        return Ok(true);
    }

    // In-VM dispatch for `fn.call(...)` and `fn.apply(...)` via `CallMethod0/1/2`.
    let native_call: fn(
        &JsObject,
        usize,
        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
    ) -> JsResult<crate::object::internal_methods::CallValue> = native_function_call;
    if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, native_call) {
        return Ok(false);
    }
    let Some(fn_ptr) = func_obj
        .downcast_ref::<NativeFunctionObject>()
        .filter(|nf| nf.constructor.is_none())
        .and_then(|nf| nf.f.as_fn_ptr())
    else {
        return Ok(false);
    };
    let fn_proto_call: crate::native_function::NativeFunctionPointer = BuiltInFunctionObject::call;
    let fn_proto_apply: crate::native_function::NativeFunctionPointer =
        BuiltInFunctionObject::apply;
    if std::ptr::fn_addr_eq(fn_ptr, fn_proto_call) {
        let Some(target) = this_val.as_object() else {
            return Ok(false);
        };
        // Fast native `toString.call(x)` / `hasOwnProperty.call(o, k)`.
        if std::ptr::fn_addr_eq(target.vtable().__call__, native_call)
            && let Some(t_ptr) = target
                .downcast_ref::<NativeFunctionObject>()
                .filter(|nf| nf.constructor.is_none())
                .and_then(|nf| nf.f.as_fn_ptr())
        {
            let has_own_prop: crate::native_function::NativeFunctionPointer =
                crate::builtins::OrdinaryObject::has_own_property;
            let obj_to_string: crate::native_function::NativeFunctionPointer =
                crate::builtins::OrdinaryObject::to_string;
            if std::ptr::fn_addr_eq(t_ptr, has_own_prop)
                && let Some(o) = args.first().and_then(JsValue::as_object_borrowed)
            {
                let undef = JsValue::undefined();
                let key = args.get(1).unwrap_or(&undef);
                if let Some(hit) =
                    crate::builtins::OrdinaryObject::fast_has_own_property(&o, key, &context.vm)
                {
                    if u32::from(dst) != u32::MAX {
                        context.vm.set_register(dst.into(), JsValue::from(hit));
                    }
                    return Ok(true);
                }
            } else if std::ptr::fn_addr_eq(t_ptr, obj_to_string) {
                let undef = JsValue::undefined();
                let target_this = args.first().unwrap_or(&undef);
                if let Some(res) =
                    crate::builtins::OrdinaryObject::fast_to_string(target_this, context)
                {
                    if u32::from(dst) != u32::MAX {
                        context.vm.set_register(dst.into(), res);
                    }
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if std::ptr::fn_addr_eq(target.vtable().__call__, ordinary_call)
            && target.downcast_ref::<OrdinaryFunction>().is_some_and(|f| {
                !f.code.is_async() && !f.code.is_generator() && !f.code.is_class_constructor()
            })
        {
            let new_this = args.first().cloned().unwrap_or_default();
            let fwd_args = if args.len() > 1 { &args[1..] } else { &[] };
            context.vm.stack.push(new_this);
            context.vm.stack.push(this_val.clone());
            for a in fwd_args {
                context.vm.stack.push(a.clone());
            }
            let direct_ret = if u32::from(dst) == u32::MAX {
                crate::vm::CallFrame::DIRECT_RET_DISCARD
            } else {
                u32::from(dst)
            };
            let completed = if let Some(res) = Call::try_fast_call(fwd_args.len(), context) {
                res?;
                false
            } else {
                target.__call__(fwd_args.len()).resolve(context)?
            };
            if completed {
                let result = context.vm.stack.pop();
                if u32::from(dst) != u32::MAX {
                    context.vm.set_register(dst.into(), result);
                }
                return Ok(true);
            }
            context.vm.frame_mut().direct_ret_dst = direct_ret;
            return Ok(true);
        }
    } else if std::ptr::fn_addr_eq(fn_ptr, fn_proto_apply) {
        let Some(target) = this_val.as_object() else {
            return Ok(false);
        };
        if std::ptr::fn_addr_eq(target.vtable().__call__, ordinary_call)
            && target.downcast_ref::<OrdinaryFunction>().is_some_and(|f| {
                !f.code.is_async() && !f.code.is_generator() && !f.code.is_class_constructor()
            })
        {
            let dense_args: Option<Vec<JsValue>> = if args.len() < 2
                || args[1].is_null_or_undefined()
            {
                Some(Vec::new())
            } else if let Some(arr_obj) = args[1].as_object_borrowed()
                && arr_obj.is_array()
                && crate::builtins::Array::array_proto_chain_has_no_indices(context)
            {
                let default_array_shape = context
                    .intrinsics()
                    .templates()
                    .array()
                    .shape()
                    .to_addr_usize();
                let borrowed = arr_obj.borrow();
                if borrowed.shape().to_addr_usize() == default_array_shape
                    && let Some(len) = borrowed.properties().storage[0]
                        .as_i32()
                        .and_then(|n| usize::try_from(n).ok())
                    && len <= 64
                    && borrowed.properties().indexed_properties.dense_len() == Some(len)
                {
                    borrowed
                        .properties()
                        .to_dense_indexed_properties()
                        .map(|tv| tv.into_iter().collect())
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(args_vec) = dense_args {
                let fwd_len = args_vec.len();
                let new_this = args.first().cloned().unwrap_or_default();
                context.vm.stack.push(new_this);
                context.vm.stack.push(this_val.clone());
                context.vm.stack.stack.extend(args_vec);
                let direct_ret = if u32::from(dst) == u32::MAX {
                    crate::vm::CallFrame::DIRECT_RET_DISCARD
                } else {
                    u32::from(dst)
                };
                let completed = if let Some(res) = Call::try_fast_call(fwd_len, context) {
                    res?;
                    false
                } else {
                    target.__call__(fwd_len).resolve(context)?
                };
                if completed {
                    let result = context.vm.stack.pop();
                    if u32::from(dst) != u32::MAX {
                        context.vm.set_register(dst.into(), result);
                    }
                    return Ok(true);
                }
                context.vm.frame_mut().direct_ret_dst = direct_ret;
                return Ok(true);
            }
        }
    }
    Ok(false)
}

impl Operation for CallMethod1 {
    const NAME: &'static str = "CallMethod1";
    const INSTRUCTION: &'static str = "INST - CallMethod1";
    const COST: u8 = 5;
}

/// `CallMethod0` implements `dst = object.<ic>()`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallMethod0;

impl CallMethod0 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, object, ic_index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let this_val = context.vm.get_register(object.into()).clone();
        let method_val =
            crate::vm::opcode::get_by_name_value::<false>(&this_val, &this_val, ic_index, context)?;
        let Some(func_obj) = method_val.as_object() else {
            return Err(Call::handle_not_callable());
        };
        if try_dispatch_ordinary_method_in_vm(
            &this_val,
            &method_val,
            &func_obj,
            &[],
            dst,
            ic_index,
            context,
        )? {
            return Ok(());
        }
        let result = func_obj.call(&this_val, &[], context)?;
        context.vm.frame().code_block().ic[usize::from(ic_index)]
            .refresh_fast_cb(&this_val, &method_val);
        if u32::from(dst) != u32::MAX {
            context.vm.set_register(dst.into(), result);
        }
        Ok(())
    }
}

impl Operation for CallMethod0 {
    const NAME: &'static str = "CallMethod0";
    const INSTRUCTION: &'static str = "INST - CallMethod0";
    const COST: u8 = 5;
}

/// `CallMethod2` implements `dst = object.<ic>(arg0, arg1)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallMethod2;

impl CallMethod2 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, object, ic_index, arg0, arg1): (
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let this_val = context.vm.get_register(object.into()).clone();
        let method_val =
            crate::vm::opcode::get_by_name_value::<false>(&this_val, &this_val, ic_index, context)?;
        let Some(func_obj) = method_val.as_object() else {
            return Err(Call::handle_not_callable());
        };
        let a0 = context.vm.get_register(arg0.into()).clone();
        let a1 = context.vm.get_register(arg1.into()).clone();
        if try_dispatch_ordinary_method_in_vm(
            &this_val,
            &method_val,
            &func_obj,
            &[a0.clone(), a1.clone()],
            dst,
            ic_index,
            context,
        )? {
            return Ok(());
        }
        let result = func_obj.call(&this_val, &[a0, a1], context)?;
        context.vm.frame().code_block().ic[usize::from(ic_index)]
            .refresh_fast_cb(&this_val, &method_val);
        if u32::from(dst) != u32::MAX {
            context.vm.set_register(dst.into(), result);
        }
        Ok(())
    }
}

impl Operation for CallMethod2 {
    const NAME: &'static str = "CallMethod2";
    const INSTRUCTION: &'static str = "INST - CallMethod2";
    const COST: u8 = 5;
}

/// `CallThisMethod0` implements `dst = this.<ic>()`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallThisMethod0;

impl CallThisMethod0 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, ic_index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let this_val = crate::vm::opcode::This::resolve_value(context)?;
        let method_val =
            crate::vm::opcode::get_by_name_value::<false>(&this_val, &this_val, ic_index, context)?;
        let Some(func_obj) = method_val.as_object() else {
            return Err(Call::handle_not_callable());
        };
        if try_dispatch_ordinary_method_in_vm(
            &this_val,
            &method_val,
            &func_obj,
            &[],
            dst,
            ic_index,
            context,
        )? {
            return Ok(());
        }
        let result = func_obj.call(&this_val, &[], context)?;
        context.vm.frame().code_block().ic[usize::from(ic_index)]
            .refresh_fast_cb(&this_val, &method_val);
        if u32::from(dst) != u32::MAX {
            context.vm.set_register(dst.into(), result);
        }
        Ok(())
    }
}

impl Operation for CallThisMethod0 {
    const NAME: &'static str = "CallThisMethod0";
    const INSTRUCTION: &'static str = "INST - CallThisMethod0";
    const COST: u8 = 5;
}

/// `CallThisMethod1` implements `dst = this.<ic>(arg0)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallThisMethod1;

impl CallThisMethod1 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, ic_index, arg0): (RegisterOperand, IndexOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let this_val = crate::vm::opcode::This::resolve_value(context)?;
        let method_val =
            crate::vm::opcode::get_by_name_value::<false>(&this_val, &this_val, ic_index, context)?;
        let Some(func_obj) = method_val.as_object() else {
            return Err(Call::handle_not_callable());
        };
        let a0 = context.vm.get_register(arg0.into()).clone();
        let result = func_obj.call(&this_val, &[a0], context)?;
        context.vm.frame().code_block().ic[usize::from(ic_index)]
            .refresh_fast_cb(&this_val, &method_val);
        if u32::from(dst) != u32::MAX {
            context.vm.set_register(dst.into(), result);
        }
        Ok(())
    }
}

impl Operation for CallThisMethod1 {
    const NAME: &'static str = "CallThisMethod1";
    const INSTRUCTION: &'static str = "INST - CallThisMethod1";
    const COST: u8 = 5;
}

/// `CallThisMethod2` implements `dst = this.<ic>(arg0, arg1)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallThisMethod2;

impl CallThisMethod2 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, ic_index, arg0, arg1): (
            RegisterOperand,
            IndexOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let this_val = crate::vm::opcode::This::resolve_value(context)?;
        let method_val =
            crate::vm::opcode::get_by_name_value::<false>(&this_val, &this_val, ic_index, context)?;
        let Some(func_obj) = method_val.as_object() else {
            return Err(Call::handle_not_callable());
        };
        let a0 = context.vm.get_register(arg0.into()).clone();
        let a1 = context.vm.get_register(arg1.into()).clone();
        if try_dispatch_ordinary_method_in_vm(
            &this_val,
            &method_val,
            &func_obj,
            &[a0.clone(), a1.clone()],
            dst,
            ic_index,
            context,
        )? {
            return Ok(());
        }
        let result = func_obj.call(&this_val, &[a0, a1], context)?;
        context.vm.frame().code_block().ic[usize::from(ic_index)]
            .refresh_fast_cb(&this_val, &method_val);
        if u32::from(dst) != u32::MAX {
            context.vm.set_register(dst.into(), result);
        }
        Ok(())
    }
}

impl Operation for CallThisMethod2 {
    const NAME: &'static str = "CallThisMethod2";
    const INSTRUCTION: &'static str = "INST - CallThisMethod2";
    const COST: u8 = 5;
}

/// `CallThisPropMethod0` implements `dst = this.<prop_ic>.<method_ic>()`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallThisPropMethod0;

impl CallThisPropMethod0 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, prop_ic, method_ic): (RegisterOperand, IndexOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let this_val = crate::vm::opcode::This::resolve_value(context)?;
        let target_val =
            crate::vm::opcode::get_by_name_value::<false>(&this_val, &this_val, prop_ic, context)?;
        let method_val = crate::vm::opcode::get_by_name_value::<false>(
            &target_val,
            &target_val,
            method_ic,
            context,
        )?;
        let Some(func_obj) = method_val.as_object() else {
            return Err(Call::handle_not_callable());
        };
        let result = func_obj.call(&target_val, &[], context)?;
        context.vm.frame().code_block().ic[usize::from(method_ic)]
            .refresh_fast_cb(&target_val, &method_val);
        if u32::from(dst) != u32::MAX {
            context.vm.set_register(dst.into(), result);
        }
        Ok(())
    }
}

impl Operation for CallThisPropMethod0 {
    const NAME: &'static str = "CallThisPropMethod0";
    const INSTRUCTION: &'static str = "INST - CallThisPropMethod0";
    const COST: u8 = 5;
}

/// `CallThisPropMethod1` implements `dst = this.<prop_ic>.<method_ic>(arg0)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallThisPropMethod1;

impl CallThisPropMethod1 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, prop_ic, method_ic, arg0): (
            RegisterOperand,
            IndexOperand,
            IndexOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let this_val = crate::vm::opcode::This::resolve_value(context)?;
        let target_val =
            crate::vm::opcode::get_by_name_value::<false>(&this_val, &this_val, prop_ic, context)?;
        let method_val = crate::vm::opcode::get_by_name_value::<false>(
            &target_val,
            &target_val,
            method_ic,
            context,
        )?;
        let Some(func_obj) = method_val.as_object() else {
            return Err(Call::handle_not_callable());
        };
        let a0 = context.vm.get_register(arg0.into()).clone();
        let result = func_obj.call(&target_val, &[a0], context)?;
        context.vm.frame().code_block().ic[usize::from(method_ic)]
            .refresh_fast_cb(&target_val, &method_val);
        if u32::from(dst) != u32::MAX {
            context.vm.set_register(dst.into(), result);
        }
        Ok(())
    }
}

impl Operation for CallThisPropMethod1 {
    const NAME: &'static str = "CallThisPropMethod1";
    const INSTRUCTION: &'static str = "INST - CallThisPropMethod1";
    const COST: u8 = 5;
}

/// `CallThisPropMethod1Take` implements `dst = this.<prop_ic>.<method_ic>(take arg0)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallThisPropMethod1Take;

impl CallThisPropMethod1Take {
    #[inline(always)]
    pub(crate) fn operation(
        args: (RegisterOperand, IndexOperand, IndexOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        CallThisPropMethod1::operation(args, context)
    }
}

impl Operation for CallThisPropMethod1Take {
    const NAME: &'static str = "CallThisPropMethod1Take";
    const INSTRUCTION: &'static str = "INST - CallThisPropMethod1Take";
    const COST: u8 = 5;
}

/// `CallMethod1Take` implements `dst = object.<ic>(take arg)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallMethod1Take;

impl CallMethod1Take {
    #[inline(always)]
    pub(crate) fn operation(
        args: (
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        CallMethod1::operation(args, context)
    }
}

impl Operation for CallMethod1Take {
    const NAME: &'static str = "CallMethod1Take";
    const INSTRUCTION: &'static str = "INST - CallMethod1Take";
    const COST: u8 = 5;
}

/// `CallThisMethod1Take` implements `dst = this.<ic>(take arg0)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallThisMethod1Take;

impl CallThisMethod1Take {
    #[inline(always)]
    pub(crate) fn operation(
        args: (RegisterOperand, IndexOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        CallThisMethod1::operation(args, context)
    }
}

impl Operation for CallThisMethod1Take {
    const NAME: &'static str = "CallThisMethod1Take";
    const INSTRUCTION: &'static str = "INST - CallThisMethod1Take";
    const COST: u8 = 5;
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CallSpread;

impl CallSpread {
    #[inline(always)]
    pub(super) fn operation((): (), context: &mut Context) -> JsResult<()> {
        // Get the arguments that are stored as an array object on the stack.
        let arguments_array = context.vm.stack.pop();
        let arguments_array_object = arguments_array
            .as_object()
            .js_expect("arguments array in call spread function must be an object")?;
        let arguments = arguments_array_object
            .borrow()
            .properties()
            .to_dense_indexed_properties()
            .js_expect("arguments array in call spread function must be dense")?;

        let argument_count = arguments.len();
        context
            .vm
            .stack
            .calling_convention_push_arguments(&arguments);

        let func = context
            .vm
            .stack
            .calling_convention_get_function(argument_count);

        let Some(object) = func.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("not a callable function")
                .into());
        };

        object.__call__(argument_count).resolve(context)?;
        Ok(())
    }
}

impl Operation for CallSpread {
    const NAME: &'static str = "CallSpread";
    const INSTRUCTION: &'static str = "INST - CallSpread";
    const COST: u8 = 3;
}

/// Parses the import attributes from the options object.
fn parse_import_attributes(
    specifier: JsString,
    options: &JsValue,
    context: &mut Context,
) -> JsResult<ModuleRequest> {
    // Taken from `EvaluateImportCall`
    //
    // <https://tc39.es/ecma262/#sec-evaluate-import-call>

    // 1. Let attributes be a new empty List.
    let mut attributes = Vec::new();

    // 2. If options is not undefined, then
    if !options.is_undefined() {
        // a. If Type(options) is not Object, throw a TypeError exception.
        let Some(options_obj) = options.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("import options must be an object or undefined")
                .into());
        };

        // b. Let attributesObj be ? Get(options, "with").
        let attributes_obj = options_obj.get(crate::js_str!("with"), context)?;

        // c. If attributesObj is not undefined, then
        if !attributes_obj.is_undefined() {
            // i. If Type(attributesObj) is not Object, throw a TypeError exception.
            let Some(attributes_obj) = attributes_obj.as_object() else {
                return Err(JsNativeError::typ()
                    .with_message("the 'with' option must be an object")
                    .into());
            };

            // ii. Let entries be ? EnumerableOwnProperties(attributesObj, "key+value").
            let entries = attributes_obj.enumerable_own_property_names(
                crate::property::PropertyNameKind::KeyAndValue,
                context,
            )?;

            // iii. For each entry in entries, do
            attributes.reserve(entries.len());
            for entry in entries {
                let entry = entry
                    .as_object()
                    .js_expect("entry from EnumerableOwnProperties must be an object")?;

                // 1. Let key be entry.[[Key]].
                let key = entry.get(0, context)?;
                let key_str = key
                    .as_string()
                    .js_expect("key from EnumerableOwnProperties must be a string")?
                    .clone();

                // 2. Let value be entry.[[Value]].
                let value = entry.get(1, context)?;

                // 3. If Type(value) is not String, throw a TypeError exception.
                let Some(value_str) = value.as_string() else {
                    return Err(JsNativeError::typ()
                        .with_message("import attribute value must be a string")
                        .into());
                };
                let value_str = value_str.clone();

                // 4. Append the Record { [[Key]]: key, [[Value]]: value } to attributes.
                attributes.push(ImportAttribute::new(key_str, value_str));
            }
        }
    }

    // 3. Return the Record { [[Specifier]]: specifier, [[Attributes]]: attributes }.
    Ok(ModuleRequest::new(specifier, attributes.into_boxed_slice()))
}

/// Loads the module of a dynamic import. This combines the operations:
/// - [`HostLoadImportedModule(referrer, specifierString, empty, promiseCapability).`][load]
/// - [`FinishLoadingImportedModule ( referrer, specifier, payload, result )`][finish]
/// - [`ContinueDynamicImport ( promiseCapability, moduleCompletion )`][continue]
///
/// [load]: https://tc39.es/ecma262/#sec-HostLoadImportedModule
/// [finish]: https://tc39.es/ecma262/#sec-FinishLoadingImportedModule
/// [continue]: https://tc39.es/ecma262/#sec-ContinueDynamicImport
async fn load_dyn_import(
    referrer: Referrer,
    request: ModuleRequest,
    cap: PromiseCapability,
    phase: u32,
    context: &RefCell<&mut Context>,
) -> JsResult<()> {
    let loader = context.borrow().module_loader();
    let fut = loader.load_imported_module(referrer.clone(), request.clone(), context);
    let mut stack = [MaybeUninit::<u8>::uninit(); 16];
    let mut heap = Vec::<MaybeUninit<u8>>::new();
    let completion = fut.init2(&mut stack, &mut heap).await;

    // `ContinueDynamicImport ( promiseCapability, moduleCompletion )`
    // https://tc39.es/ecma262/#sec-ContinueDynamicImport

    // `FinishLoadingImportedModule ( referrer, specifier, payload, result )`
    // https://tc39.es/ecma262/#sec-FinishLoadingImportedModule

    let module = match completion {
        // 1. If moduleCompletion is an abrupt completion, then
        Err(err) => {
            // a. Perform ! Call(promiseCapability.[[Reject]], undefined, « moduleCompletion.[[Value]] »).
            let err = err.into_opaque(&mut context.borrow_mut())?;
            cap.reject()
                .call(&JsValue::undefined(), &[err], &mut context.borrow_mut())
                .expect("default `reject` function cannot throw");

            // b. Return unused.
            return Ok(());
        }
        Ok(m) => m,
    };

    // 1. If result is a normal completion, then
    match referrer {
        Referrer::Module(mod_ref) => {
            let ModuleKind::SourceText(src) = mod_ref.kind() else {
                panic!("referrer cannot be a synthetic module");
            };

            let mut loaded_modules = src.loaded_modules().borrow_mut();

            //     a. If referrer.[[LoadedModules]] contains a Record whose [[Specifier]] is specifier, then
            //     b. Else,
            //         i. Append the Record { [[Specifier]]: specifier, [[Module]]: result.[[Value]] } to referrer.[[LoadedModules]].
            let entry = loaded_modules
                .entry(request)
                .or_insert_with(|| module.clone());

            //         i. Assert: That Record's [[Module]] is result.[[Value]].
            debug_assert_eq!(&module, entry);

            // Same steps apply to referrers below
        }
        Referrer::Realm(realm) => {
            let mut loaded_modules = realm.loaded_modules().borrow_mut();
            let entry = loaded_modules
                .entry(request.specifier().clone())
                .or_insert_with(|| module.clone());
            debug_assert_eq!(&module, entry);
        }
        Referrer::Script(script) => {
            let mut loaded_modules = script.loaded_modules().borrow_mut();
            let entry = loaded_modules
                .entry(request.specifier().clone())
                .or_insert_with(|| module.clone());
            debug_assert_eq!(&module, entry);
        }
    }

    // When the `experimental` feature is disabled, reject any non-evaluation phase.
    #[cfg(not(feature = "experimental"))]
    if phase != 0 {
        let err = JsNativeError::syntax()
            .with_message("import.defer() and import.source() require the 'experimental' feature")
            .into();
        let err = JsError::into_opaque(err, &mut context.borrow_mut())?;
        cap.reject()
            .call(&JsValue::undefined(), &[err], &mut context.borrow_mut())
            .expect("default `reject` function cannot throw");
        return Ok(());
    }

    // TODO: For source phase (phase == 2), implement GetModuleSource()
    // 16.2.1.7.2 GetModuleSource ( )
    // Source Text Module Record provides a GetModuleSource implementation
    // that always returns an abrupt completion indicating that a source phase import is not available.
    // 1. Throw a SyntaxError exception.
    #[cfg(feature = "experimental")]
    if phase == 2 {
        let err = JsNativeError::syntax()
            .with_message("source phase import is not available for this module")
            .into();
        let err = JsError::into_opaque(err, &mut context.borrow_mut())?;
        cap.reject()
            .call(&JsValue::undefined(), &[err], &mut context.borrow_mut())
            .expect("default `reject` function cannot throw");
        return Ok(());
    }

    // 2. Let module be moduleCompletion.[[Value]].
    // 3. Let loadPromise be module.LoadRequestedModules().
    let load = module.load(&mut context.borrow_mut());

    // 4. Let rejectedClosure be a new Abstract Closure with parameters (reason) that captures promiseCapability and performs the following steps when called:
    // 5. Let onRejected be CreateBuiltinFunction(rejectedClosure, 1, "", « »).
    let on_rejected = FunctionObjectBuilder::new(
        context.borrow().realm(),
        NativeFunction::from_copy_closure_with_captures(
            |_, args, cap, context| {
                //     a. Perform ! Call(promiseCapability.[[Reject]], undefined, « reason »).
                cap.reject()
                    .call(&JsValue::undefined(), args, context)
                    .expect("default `reject` function cannot throw");

                //     b. Return unused.
                Ok(JsValue::undefined())
            },
            cap.clone(),
        ),
    )
    .build();

    // 6. Let linkAndEvaluateClosure be a new Abstract Closure with no parameters that captures module, promiseCapability, and onRejected and performs the following steps when called:
    // 7. Let linkAndEvaluate be CreateBuiltinFunction(linkAndEvaluateClosure, 0, "", « »).
    let link_evaluate = FunctionObjectBuilder::new(
        context.borrow().realm(),
        NativeFunction::from_copy_closure_with_captures(
            |_, _, (module, cap, on_rejected), context| {
                // a. Let link be Completion(module.Link()).
                // b. If link is an abrupt completion, then
                if let Err(e) = module.link(context) {
                    // i. Perform ! Call(promiseCapability.[[Reject]], undefined, « link.[[Value]] »).
                    let e = e.into_opaque(context)?;
                    cap.reject()
                        .call(&JsValue::undefined(), &[e], context)
                        .expect("default `reject` function cannot throw");
                    // ii. Return unused.
                    return Ok(JsValue::undefined());
                }

                // c. Let evaluatePromise be module.Evaluate().
                let evaluate = module.evaluate(context)?;

                // d. Let fulfilledClosure be a new Abstract Closure with no parameters that captures module and promiseCapability and performs the following steps when called:
                // e. Let onFulfilled be CreateBuiltinFunction(fulfilledClosure, 0, "", « »).
                let fulfill = FunctionObjectBuilder::new(
                    context.realm(),
                    NativeFunction::from_copy_closure_with_captures(
                        |_, _, (module, cap), context| {
                            // i. Let namespace be GetModuleNamespace(module).
                            let namespace = module.namespace(context);

                            // ii. Perform ! Call(promiseCapability.[[Resolve]], undefined, « namespace »).
                            cap.resolve()
                                .call(&JsValue::undefined(), &[namespace.into()], context)
                                .expect("default `resolve` function cannot throw");

                            // iii. Return unused.
                            Ok(JsValue::undefined())
                        },
                        (module.clone(), cap.clone()),
                    ),
                )
                .build();

                // f. Perform PerformPromiseThen(evaluatePromise, onFulfilled, onRejected).
                Promise::perform_promise_then(
                    &evaluate,
                    Some(fulfill),
                    Some(on_rejected.clone()),
                    None,
                    context,
                );

                // g. Return unused.
                Ok(JsValue::undefined())
            },
            (module.clone(), cap.clone(), on_rejected.clone()),
        ),
    )
    .build();

    // 8. Perform PerformPromiseThen(loadPromise, linkAndEvaluate, onRejected).
    Promise::perform_promise_then(
        &load,
        Some(link_evaluate),
        Some(on_rejected),
        None,
        &mut context.borrow_mut(),
    );

    // 9. Return unused.
    Ok(())
}

/// `ImportCall` implements the Opcode Operation for `Opcode::ImportCall`
///
/// Operation:
///  - Dynamically imports a module
#[derive(Debug, Clone, Copy)]
pub(crate) struct ImportCall;

impl ImportCall {
    #[inline(always)]
    pub(super) fn operation(
        (specifier_op, options_op, phase_op): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        // Import Calls
        // Runtime Semantics: Evaluation
        // https://tc39.es/ecma262/#sec-import-call-runtime-semantics-evaluation

        let phase: u32 = phase_op.into();

        // 1. Let referrer be GetActiveScriptOrModule().
        // 2. If referrer is null, set referrer to the current Realm Record.
        let referrer = context
            .get_active_script_or_module()
            .map_or_else(|| Referrer::Realm(context.realm().clone()), Into::into);

        // 3. Let argRef be ? Evaluation of AssignmentExpression.
        // 4. Let specifier be ? GetValue(argRef).
        let specifier = context.vm.get_register(specifier_op.into()).clone();

        // Get options if provided
        let options = context.vm.get_register(options_op.into()).clone();

        // 5. Let promiseCapability be ! NewPromiseCapability(%Promise%).
        let cap = PromiseCapability::new(
            &context.intrinsics().constructors().promise().constructor(),
            context,
        )
        .expect("operation cannot fail for the %Promise% intrinsic");
        let promise = cap.promise().clone();

        // 6. Let specifierString be Completion(ToString(specifier)).
        let specifier_str = match specifier.to_string(context) {
            Ok(s) => s,
            // 7. IfAbruptRejectPromise(specifierString, promiseCapability).
            Err(err) => {
                let err = err.into_opaque(context)?;
                cap.reject().call(&JsValue::undefined(), &[err], context)?;
                context.vm.set_register(specifier_op.into(), promise.into());
                return Ok(());
            }
        };

        let request = match parse_import_attributes(specifier_str, &options, context) {
            Ok(req) => req,
            Err(err) => {
                let err = err.into_opaque(context)?;
                cap.reject().call(&JsValue::undefined(), &[err], context)?;
                context.vm.set_register(specifier_op.into(), promise.into());
                return Ok(());
            }
        };

        // 8. Perform HostLoadImportedModule(referrer, specifierString, empty, promiseCapability).
        let job = NativeAsyncJob::with_realm(
            async move |context| {
                load_dyn_import(referrer, request, cap, phase, context).await?;
                Ok(JsValue::undefined())
            },
            context.realm().clone(),
        );
        context.enqueue_job(job.into());

        // 9. Return promiseCapability.[[Promise]].
        context.vm.set_register(specifier_op.into(), promise.into());

        Ok(())
    }
}

impl Operation for ImportCall {
    const NAME: &'static str = "ImportCall";
    const INSTRUCTION: &'static str = "INST - ImportCall";
    const COST: u8 = 15;
}
