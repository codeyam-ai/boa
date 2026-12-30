use boa_string::StaticJsStrings;

use crate::{
    Context, JsResult, JsValue, js_string,
    object::{internal_methods::InternalMethodPropertyContext, shape::slot::SlotAttributes},
    property::PropertyKey,
    vm::opcode::{IndexOperand, Operation, RegisterOperand},
};

pub(crate) fn get_by_name_value<const LENGTH: bool>(
    object: &JsValue,
    receiver: &JsValue,
    index: IndexOperand,
    context: &mut Context,
) -> JsResult<JsValue> {
    if LENGTH {
        if let Some(object) = object.as_object_borrowed()
            && object.is_array()
        {
            return Ok(object.borrow().properties().storage[0].clone());
        } else if let Some(string) = object.as_string() {
            // NOTE: Since we’re using the prototype returned directly by `base_class()`,
            //       we need to handle string primitives separately due to the
            //       string exotic internal methods.
            return Ok((string.len() as u32).into());
        }
    }

    // Fast path for object receivers: borrow without cloning/dropping the `JsObject` Gc handle.
    if let Some(obj_ref) = object.as_object_borrowed() {
        let ic = &context.vm.frame().code_block().ic[usize::from(index)];
        let object_borrowed = obj_ref.borrow();
        if let Some((slot, mut result)) =
            ic.get_value_with_table(&object_borrowed, &context.vm.megamorphic_cache)
        {
            drop(object_borrowed);
            if slot.attributes.has_get() && result.is_object() {
                result = result.as_object().expect("should contain getter").call(
                    receiver,
                    &[],
                    context,
                )?;
            }
            return Ok(result);
        }
    }

    // OPTIMIZATION:
    //    Instead of calling `to_object()`, which creates a temporary wrapper object for primitive
    //    values (e.g., numbers, strings, booleans) just to query their prototype chain.
    //
    //    To prevent the creation of a temporary JsObject, we directly retrieve the prototype that
    //    `to_object()` would produce, such as `Number.prototype`, `String.prototype`, etc.
    let object = object.base_class(context)?;

    let ic = &context.vm.frame().code_block().ic[usize::from(index)];
    let object_borrowed = object.borrow();
    if let Some((slot, mut result)) =
        ic.get_value_with_table(&object_borrowed, &context.vm.megamorphic_cache)
    {
        drop(object_borrowed);
        if slot.attributes.has_get() && result.is_object() {
            result =
                result
                    .as_object()
                    .expect("should contain getter")
                    .call(receiver, &[], context)?;
        }
        return Ok(result);
    }

    let before_shape_addr = object_borrowed.shape().to_addr_usize();
    let before_proto_shape_addr =
        crate::vm::inline_cache::prototype_shape_addr_of(object_borrowed.shape());
    let before_epoch = boa_gc::collection_epoch();
    drop(object_borrowed);

    let key: PropertyKey = ic.name.clone().into();

    let context = &mut InternalMethodPropertyContext::new(context);
    let result = object.__get__(&key, receiver.clone(), context)?;

    // Cache the property (own, direct prototype, or multi-hop ordinary prototype up to depth 6).
    let slot = *context.slot();
    if slot.is_cacheable() {
        let vm = &mut context.vm;
        let ic = &vm.frames.last().expect("frame").code_block.ic[usize::from(index)];
        let object_borrowed = object.borrow();
        let shape = object_borrowed.shape();
        let shape_unchanged = !slot.attributes.is_accessor_descriptor()
            || (boa_gc::collection_epoch() == before_epoch
                && shape.to_addr_usize() == before_shape_addr
                && (!slot.attributes.contains(SlotAttributes::PROTOTYPE)
                    || crate::vm::inline_cache::prototype_shape_addr_of(shape)
                        == before_proto_shape_addr));
        if shape_unchanged {
            ic.set_with_table::<false>(shape, slot, &mut vm.megamorphic_cache);
        }
    } else if slot
        .attributes
        .contains(SlotAttributes::PROTOTYPE | SlotAttributes::FOUND)
        && let Some((proto_shapes, holder_slot)) =
            crate::vm::inline_cache::collect_holder_proto_chain(&object, &key)
    {
        let vm = &mut context.vm;
        let ic = &vm.frames.last().expect("frame").code_block.ic[usize::from(index)];
        let object_borrowed = object.borrow();
        let shape = object_borrowed.shape();
        ic.set_proto_chain_with_table::<false>(
            shape,
            &proto_shapes,
            holder_slot,
            &mut vm.megamorphic_cache,
        );
    } else if !slot.attributes.contains(SlotAttributes::FOUND)
        && result.is_undefined()
        && !matches!(key, PropertyKey::Index(_))
        && crate::vm::inline_cache::is_ordinary_not_found_cacheable(&object)
    {
        let vm = &mut context.vm;
        let ic = &vm.frames.last().expect("frame").code_block.ic[usize::from(index)];
        let object_borrowed = object.borrow();
        let shape = object_borrowed.shape();
        ic.set_not_found_with_table(shape, &mut vm.megamorphic_cache);
    }

    Ok(result)
}

fn get_by_name<const LENGTH: bool>(
    (dst, object, receiver, index): (RegisterOperand, &JsValue, &JsValue, IndexOperand),
    context: &mut Context,
) -> JsResult<()> {
    let result = get_by_name_value::<LENGTH>(object, receiver, index, context)?;
    context.vm.set_register(dst.into(), result);
    Ok(())
}

fn get_by_value<const PUSH_KEY: bool>(
    (dst, key, receiver, object): (
        RegisterOperand,
        RegisterOperand,
        RegisterOperand,
        RegisterOperand,
    ),
    context: &mut Context,
) -> JsResult<()> {
    // Fast path for non-negative Integer32 indices: avoids cloning base/key/receiver,
    // calling `base_class()`, and allocating a `PropertyKey` on dense Arrays, TypedArrays,
    // and Strings.
    let key_ref = context.vm.get_register(key.into());
    if let Some(idx_i32) = key_ref.as_i32()
        && idx_i32 >= 0
    {
        let idx = idx_i32 as u32;
        let fast_val = {
            let base_ref = context.vm.get_register(object.into());
            if let Some(obj_ref) = base_ref.as_object_borrowed() {
                if obj_ref.is_array() {
                    obj_ref.borrow().properties().get_dense_property(idx)
                } else {
                    obj_ref
                        .downcast_ref::<crate::builtins::typed_array::TypedArray>()
                        .map(|ta| ta.get_element_fast_u32(idx))
                }
            } else {
                base_ref.as_string().map(|string| {
                    string
                        .code_unit_at(idx as usize)
                        .map_or_else(JsValue::undefined, |char| {
                            js_string!([char].as_slice()).into()
                        })
                })
            }
        };
        if let Some(element) = fast_val {
            context.vm.set_register(dst.into(), element);
            return Ok(());
        }
    }

    let key_value = context.vm.get_register(key.into()).clone();
    let base = context.vm.get_register(object.into()).clone();
    let object = base.base_class(context)?;
    let key_value = key_value.to_property_key(context)?;

    // Fast Path
    //
    // NOTE: Since we’re using the prototype returned directly by `base_class()`,
    //       we need to handle string primitives separately due to the
    //       string exotic internal methods.
    match &key_value {
        PropertyKey::Index(index) => {
            if object.is_array() {
                let object_borrowed = object.borrow();
                if let Some(element) = object_borrowed.properties().get_dense_property(index.get())
                {
                    if PUSH_KEY {
                        context.vm.set_register(key.into(), key_value.into());
                    }

                    context.vm.set_register(dst.into(), element);
                    return Ok(());
                }
            } else if let Some(string) = base.as_string() {
                let value = string
                    .code_unit_at(index.get() as usize)
                    .map_or_else(JsValue::undefined, |char| {
                        js_string!([char].as_slice()).into()
                    });

                if PUSH_KEY {
                    context.vm.set_register(key.into(), key_value.into());
                }
                context.vm.set_register(dst.into(), value);
                return Ok(());
            }
        }
        PropertyKey::String(string) if *string == StaticJsStrings::LENGTH => {
            if let Some(string) = base.as_string() {
                let value = string.len().into();

                if PUSH_KEY {
                    context.vm.set_register(key.into(), key_value.into());
                }
                context.vm.set_register(dst.into(), value);
                return Ok(());
            }
        }
        _ => {}
    }

    let receiver = context.vm.get_register(receiver.into());

    // Slow path:
    let result = object.__get__(
        &key_value,
        receiver.clone(),
        &mut InternalMethodPropertyContext::new(context),
    )?;

    if PUSH_KEY {
        context.vm.set_register(key.into(), key_value.into());
    }
    context.vm.set_register(dst.into(), result);
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GetLengthProperty;

impl GetLengthProperty {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let obj_val = context.vm.get_register(object.into());
        if let Some(obj_ref) = obj_val.as_object_borrowed() {
            if obj_ref.is_array() {
                let value = obj_ref.borrow().properties().storage[0].clone();
                drop(obj_ref);
                context.vm.set_register(dst.into(), value);
                return Ok(());
            }
            let ic = &context.vm.frame().code_block().ic[usize::from(index)];
            let object_borrowed = obj_ref.borrow();
            if let Some((slot, result)) =
                ic.get_value_with_table(&object_borrowed, &context.vm.megamorphic_cache)
            {
                drop(object_borrowed);
                if !slot.attributes.has_get() || !result.is_object() {
                    drop(obj_ref);
                    context.vm.set_register(dst.into(), result);
                    return Ok(());
                }
            }
        } else if let Some(string) = obj_val.as_string() {
            let len = (string.len() as u32).into();
            context.vm.set_register(dst.into(), len);
            return Ok(());
        }
        let object = context.vm.get_register(object.into()).clone();
        get_by_name::<true>((dst, &object, &object, index), context)
    }
}

impl Operation for GetLengthProperty {
    const NAME: &'static str = "GetLengthProperty";
    const INSTRUCTION: &'static str = "INST - GetLengthProperty";
    const COST: u8 = 4;
}

/// `GetPropertyByName` implements the Opcode Operation for `Opcode::GetPropertyByName`
///
/// Operation:
///  - Get a property by name from an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPropertyByName;

impl GetPropertyByName {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let obj_val = context.vm.get_register(object.into());
        if let Some(obj_ref) = obj_val.as_object_borrowed() {
            let ic = &context.vm.frame().code_block().ic[usize::from(index)];
            let object_borrowed = obj_ref.borrow();
            if let Some((slot, result)) =
                ic.get_value_with_table(&object_borrowed, &context.vm.megamorphic_cache)
            {
                drop(object_borrowed);
                if !slot.attributes.has_get() || !result.is_object() {
                    drop(obj_ref);
                    context.vm.set_register(dst.into(), result);
                    return Ok(());
                }
            }
        }
        let object = context.vm.get_register(object.into()).clone();
        get_by_name::<false>((dst, &object, &object, index), context)
    }
}

impl Operation for GetPropertyByName {
    const NAME: &'static str = "GetPropertyByName";
    const INSTRUCTION: &'static str = "INST - GetPropertyByName";
    const COST: u8 = 4;
}

/// `PushMethodByName` implements the Opcode Operation for `Opcode::PushMethodByName`.
///
/// Operation:
///  - Look up a property by name on an object register and push `this` followed by
///    the property value directly onto the VM stack for a method call.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PushMethodByName;

impl PushMethodByName {
    #[inline(always)]
    pub(crate) fn operation(
        (object, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let obj_val = context.vm.get_register(object.into());
        if let Some(obj_ref) = obj_val.as_object_borrowed() {
            let ic = &context.vm.frame().code_block().ic[usize::from(index)];
            let object_borrowed = obj_ref.borrow();
            if let Some((slot, result)) =
                ic.get_value_with_table(&object_borrowed, &context.vm.megamorphic_cache)
            {
                drop(object_borrowed);
                if !slot.attributes.has_get() || !result.is_object() {
                    let this_val = obj_val.clone();
                    drop(obj_ref);
                    context.vm.stack.push(this_val);
                    context.vm.stack.push(result);
                    return Ok(());
                }
            }
        }
        Self::operation_slow((object, index), context)
    }

    #[cold]
    #[inline(never)]
    fn operation_slow(
        (object, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.vm.get_register(object.into()).clone();
        let result = get_by_name_value::<false>(&object, &object, index, context)?;
        context.vm.stack.push(object);
        context.vm.stack.push(result);
        Ok(())
    }
}

impl Operation for PushMethodByName {
    const NAME: &'static str = "PushMethodByName";
    const INSTRUCTION: &'static str = "INST - PushMethodByName";
    const COST: u8 = 4;
}

/// `GetThisPropertyByName` implements the Opcode Operation for `Opcode::GetThisPropertyByName`.
///
/// Operation:
///  - Read a property by name directly from the current frame's `this` binding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetThisPropertyByName;

impl GetThisPropertyByName {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        if context.vm.frame().has_this_value_cached() {
            let fp = context.vm.frame().fp as usize;
            let obj_val = &context.vm.stack.stack[fp];
            if let Some(obj_ref) = obj_val.as_object_borrowed() {
                let ic = &context.vm.frame().code_block().ic[usize::from(index)];
                let object_borrowed = obj_ref.borrow();
                if let Some((slot, result)) =
                    ic.get_value_with_table(&object_borrowed, &context.vm.megamorphic_cache)
                {
                    drop(object_borrowed);
                    if !slot.attributes.has_get() || !result.is_object() {
                        drop(obj_ref);
                        context.vm.set_register(dst.into(), result);
                        return Ok(());
                    }
                }
            }
        }
        let this = crate::vm::opcode::This::resolve_value(context)?;
        get_by_name::<false>((dst, &this, &this, index), context)
    }
}

/// `GetThisProperty2` implements `dst = this.<prop_ic1>.<prop_ic2>`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetThisProperty2;

impl GetThisProperty2 {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, prop_ic1, prop_ic2): (RegisterOperand, IndexOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let this = crate::vm::opcode::This::resolve_value(context)?;
        let mid = get_by_name_value::<false>(&this, &this, prop_ic1, context)?;
        get_by_name::<false>((dst, &mid, &mid, prop_ic2), context)
    }
}

impl Operation for GetThisProperty2 {
    const NAME: &'static str = "GetThisProperty2";
    const INSTRUCTION: &'static str = "INST - GetThisProperty2";
    const COST: u8 = 4;
}

impl Operation for GetThisPropertyByName {
    const NAME: &'static str = "GetThisPropertyByName";
    const INSTRUCTION: &'static str = "INST - GetThisPropertyByName";
    const COST: u8 = 4;
}

/// `PushThisMethodByName` implements the Opcode Operation for `Opcode::PushThisMethodByName`.
///
/// Operation:
///  - Look up a property by name on the current frame's `this` binding and push `this`
///    followed by the property value onto the stack for a method call.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PushThisMethodByName;

impl PushThisMethodByName {
    #[inline(always)]
    pub(crate) fn operation(index: IndexOperand, context: &mut Context) -> JsResult<()> {
        if context.vm.frame().has_this_value_cached() {
            let fp = context.vm.frame().fp as usize;
            let obj_val = &context.vm.stack.stack[fp];
            if let Some(obj_ref) = obj_val.as_object_borrowed() {
                let ic = &context.vm.frame().code_block().ic[usize::from(index)];
                let object_borrowed = obj_ref.borrow();
                if let Some((slot, result)) =
                    ic.get_value_with_table(&object_borrowed, &context.vm.megamorphic_cache)
                {
                    drop(object_borrowed);
                    if !slot.attributes.has_get() || !result.is_object() {
                        let this_val = obj_val.clone();
                        drop(obj_ref);
                        context.vm.stack.push(this_val);
                        context.vm.stack.push(result);
                        return Ok(());
                    }
                }
            }
        }
        let this = crate::vm::opcode::This::resolve_value(context)?;
        let result = get_by_name_value::<false>(&this, &this, index, context)?;
        context.vm.stack.push(this);
        context.vm.stack.push(result);
        Ok(())
    }
}

impl Operation for PushThisMethodByName {
    const NAME: &'static str = "PushThisMethodByName";
    const INSTRUCTION: &'static str = "INST - PushThisMethodByName";
    const COST: u8 = 4;
}

/// `GetPropertyByNameWithThis` implements the Opcode Operation for `Opcode::GetPropertyByNameWithThis`
///
/// Operation:
///  - Get a property by name from an object with this.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPropertyByNameWithThis;

impl GetPropertyByNameWithThis {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, receiver, value, index): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let receiver = context.vm.get_register(receiver.into()).clone();
        let object = context.vm.get_register(value.into()).clone();
        get_by_name::<false>((dst, &object, &receiver, index), context)
    }
}

impl Operation for GetPropertyByNameWithThis {
    const NAME: &'static str = "GetPropertyByNameWithThis";
    const INSTRUCTION: &'static str = "INST - GetPropertyByNameWithThis";
    const COST: u8 = 4;
}

/// `GetPropertyByValue` implements the Opcode Operation for `Opcode::GetPropertyByValue`
///
/// Operation:
///  - Get a property by value from an object and store it in dst.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPropertyByValue;

impl GetPropertyByValue {
    #[inline(always)]
    pub(crate) fn operation(
        args: (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        get_by_value::<false>(args, context)
    }
}

impl Operation for GetPropertyByValue {
    const NAME: &'static str = "GetPropertyByValue";
    const INSTRUCTION: &'static str = "INST - GetPropertyByValue";
    const COST: u8 = 4;
}

/// `GetPropertyByValuePush` implements the Opcode Operation for `Opcode::GetPropertyByValuePush`
///
/// Operation:
///  - Get a property by value from an object and store the key and value in registers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPropertyByValuePush;

impl GetPropertyByValuePush {
    #[inline(always)]
    pub(crate) fn operation(
        args: (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        get_by_value::<true>(args, context)
    }
}

impl Operation for GetPropertyByValuePush {
    const NAME: &'static str = "GetPropertyByValuePush";
    const INSTRUCTION: &'static str = "INST - GetPropertyByValuePush";
    const COST: u8 = 4;
}

/// `IncGetByVal` implements the Opcode Operation for `Opcode::IncGetByVal`.
///
/// Operation:
///  - Pre-increment `key` (`++key`) and get `object[key]` into `dst`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IncGetByVal;

impl IncGetByVal {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, key, object): (RegisterOperand, RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        crate::vm::opcode::Inc::operation((key, key), context)?;
        get_by_value::<false>((dst, key, object, object), context)
    }
}

impl Operation for IncGetByVal {
    const NAME: &'static str = "IncGetByVal";
    const INSTRUCTION: &'static str = "INST - IncGetByVal";
    const COST: u8 = 5;
}

/// `GetByValImm` implements the Opcode Operation for `Opcode::GetByValImm`.
///
/// Operation:
///  - Compute `key + offset` (`is_sub == 0`) or `key - offset` (`is_sub != 0`) and read
///    `object[computed_key]` into `dst`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetByValImm;

impl GetByValImm {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, key, object, offset, is_sub): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            i32,
            u8,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let key_val = context.vm.get_register(key.into()).clone();
        let off_val = JsValue::new(offset);
        let computed_key = if is_sub != 0 {
            key_val.sub(&off_val, context)?
        } else {
            key_val.add(&off_val, context)?
        };
        let obj_val = context.vm.get_register(object.into()).clone();
        let obj = obj_val.to_object(context)?;
        let prop_key = computed_key.to_property_key(context)?;
        let result = obj.__get__(
            &prop_key,
            obj_val,
            &mut InternalMethodPropertyContext::new(context),
        )?;
        context.vm.set_register(dst.into(), result);
        Ok(())
    }
}

impl Operation for GetByValImm {
    const NAME: &'static str = "GetByValImm";
    const INSTRUCTION: &'static str = "INST - GetByValImm";
    const COST: u8 = 5;
}
