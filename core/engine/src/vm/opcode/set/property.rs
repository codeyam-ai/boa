use crate::JsExpect;
use crate::JsValue;
use crate::value::JsVariant;
use crate::vm::opcode::{IndexOperand, RegisterOperand};
use crate::{
    Context, JsNativeError, JsResult,
    builtins::function::set_function_name,
    object::{internal_methods::InternalMethodPropertyContext, shape::slot::SlotAttributes},
    property::{PropertyDescriptor, PropertyKey},
    vm::opcode::Operation,
};
use boa_macros::js_str;

pub(crate) fn set_by_name_value(
    value: JsValue,
    value_object: &JsValue,
    receiver: &JsValue,
    index: IndexOperand,
    context: &mut Context,
) -> JsResult<()> {
    // Fast path for object receivers: avoid cloning/dropping `JsObject` on IC or transition hit.
    if let Some(obj_ref) = value_object.as_object_borrowed() {
        let same_receiver = std::ptr::eq(value_object, receiver)
            || receiver
                .as_object_borrowed()
                .is_some_and(|r| crate::JsObject::equals(&obj_ref, &r));
        let ic = &context.vm.frame().code_block().ic[usize::from(index)];
        let object_borrowed = obj_ref.borrow();
        if let Some((slot, setter_opt)) =
            ic.get_setter_with_table(&object_borrowed, &context.vm.megamorphic_cache)
        {
            let slot_index = slot.index as usize;
            if slot.attributes.is_accessor_descriptor() {
                drop(object_borrowed);
                if slot.attributes.has_set()
                    && let Some(setter) = setter_opt
                    && setter.is_object()
                {
                    setter.as_object().expect("should contain setter").call(
                        receiver,
                        std::slice::from_ref(&value),
                        context,
                    )?;
                } else if context.vm.frame().code_block.strict() {
                    let name = context.vm.frame().code_block().ic[usize::from(index)]
                        .name
                        .clone();
                    return Err(JsNativeError::typ()
                        .with_message(format!(
                            "cannot set non-writable property: {}",
                            name.to_std_string_escaped()
                        ))
                        .into());
                }
            } else if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                object_borrowed.shape().with_prototype(|prototype| {
                    let mut prototype =
                        prototype.expect("prototype should have value").borrow_mut();
                    prototype.properties_mut().storage[slot_index] = value;
                });
            } else {
                drop(object_borrowed);
                let mut object_borrowed = obj_ref.borrow_mut();
                object_borrowed.properties_mut().storage[slot_index] = value;
            }
            return Ok(());
        }

        // Fast path for adding a new own data property via a cached SharedShape transition.
        if same_receiver
            && object_borrowed.extensible()
            && crate::vm::inline_cache::has_ordinary_set(&obj_ref)
            && let Some((to_shape, expected_len)) = ic.get_transition(object_borrowed.shape())
            && object_borrowed.properties().storage.len() == expected_len
        {
            drop(object_borrowed);
            let mut object_borrowed = obj_ref.borrow_mut();
            let props = object_borrowed.properties_mut();
            props.shape = to_shape;
            props.storage.push(value);
            return Ok(());
        }
    }

    let object = value_object.to_object(context)?;
    let same_receiver = std::ptr::eq(value_object, receiver)
        || receiver
            .as_object_borrowed()
            .is_some_and(|r| crate::JsObject::equals(&object, &r));

    let ic = &context.vm.frame().code_block().ic[usize::from(index)];

    let object_borrowed = object.borrow();
    let before_shape_addr = object_borrowed.shape().to_addr_usize();
    let before_proto_shape_addr =
        crate::vm::inline_cache::prototype_shape_addr_of(object_borrowed.shape());
    let before_epoch = boa_gc::collection_epoch();
    let before_transition = if same_receiver
        && object_borrowed.extensible()
        && object_borrowed.shape().is_shared()
        && crate::vm::inline_cache::has_ordinary_set(&object)
    {
        crate::vm::inline_cache::collect_ordinary_proto_shapes(object_borrowed.shape()).map(
            |proto_shapes| {
                (
                    object_borrowed.shape().clone(),
                    object_borrowed.properties().storage.len(),
                    proto_shapes,
                )
            },
        )
    } else {
        None
    };
    drop(object_borrowed);

    let name: PropertyKey = ic.name.clone().into();

    let context = &mut InternalMethodPropertyContext::new(context);
    let succeeded = object.__set__(name.clone(), value.clone(), receiver.clone(), context)?;
    if !succeeded && context.vm.frame().code_block.strict() {
        return Err(JsNativeError::typ()
            .with_message(format!("cannot set non-writable property: {name}"))
            .into());
    }

    // Cache the property (or add-property shape transition).
    let slot = *context.slot();
    if succeeded {
        let vm = &mut context.vm;
        let ic = &vm.frames.last().expect("frame").code_block.ic[usize::from(index)];
        let object_borrowed = object.borrow();
        let shape = object_borrowed.shape();
        if let Some((before_shape, before_len, proto_shapes)) = before_transition
            && shape.is_shared()
            && shape.to_addr_usize() != before_shape.to_addr_usize()
            && object_borrowed.properties().storage.len() == before_len + 1
            && let Some(added_slot) = shape.lookup(&name)
            && !added_slot.attributes.is_accessor_descriptor()
            && added_slot.attributes.contains(SlotAttributes::WRITABLE)
            && added_slot.index as usize == before_len
        {
            ic.set_transition(&before_shape, shape, before_len, proto_shapes);
        } else if slot.is_cacheable() {
            // An accessor setter (such as `Object.prototype.__proto__`) can mutate
            // `object`'s own shape or prototype during `__set__`, leaving `slot`
            // stale for the post-call shape. Only cache accessor slots when the
            // receiver's shape and direct prototype shape are unchanged.
            let shape_unchanged = !slot.attributes.is_accessor_descriptor()
                || (boa_gc::collection_epoch() == before_epoch
                    && shape.to_addr_usize() == before_shape_addr
                    && (!slot.attributes.contains(SlotAttributes::PROTOTYPE)
                        || crate::vm::inline_cache::prototype_shape_addr_of(shape)
                            == before_proto_shape_addr));
            if shape_unchanged {
                ic.set_with_table::<true>(shape, slot, &mut vm.megamorphic_cache);
            }
        } else if slot
            .attributes
            .contains(SlotAttributes::PROTOTYPE | SlotAttributes::FOUND)
        {
            drop(object_borrowed);
            if let Some((proto_shapes, holder_slot)) =
                crate::vm::inline_cache::collect_holder_proto_chain(&object, &name)
                && holder_slot.attributes.is_accessor_descriptor()
                && holder_slot.attributes.has_set()
            {
                let vm = &mut context.vm;
                let ic = &vm.frames.last().expect("frame").code_block.ic[usize::from(index)];
                let object_borrowed = object.borrow();
                let shape = object_borrowed.shape();
                ic.set_proto_chain_with_table::<true>(
                    shape,
                    &proto_shapes,
                    holder_slot,
                    &mut vm.megamorphic_cache,
                );
            }
        }
    }

    Ok(())
}

/// `SetPropertyByName` implements the Opcode Operation for `Opcode::SetPropertyByName`
///
/// Operation:
///  - Sets a property by name of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyByName;

impl SetPropertyByName {
    #[inline(always)]
    pub(crate) fn operation(
        (value, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let obj_val = context.vm.get_register(object.into());
        if let Some(obj_ref) = obj_val.as_object_borrowed() {
            let ic = &context.vm.frame().code_block().ic[usize::from(index)];
            let object_borrowed = obj_ref.borrow();
            if let Some(slot) =
                ic.get_with_table::<true>(object_borrowed.shape(), &context.vm.megamorphic_cache)
            {
                if !slot.attributes.is_accessor_descriptor() {
                    let val = context.vm.get_register(value.into()).clone();
                    let slot_index = slot.index as usize;
                    if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                        object_borrowed.shape().with_prototype(|prototype| {
                            let mut prototype =
                                prototype.expect("prototype should have value").borrow_mut();
                            prototype.properties_mut().storage[slot_index] = val;
                        });
                    } else {
                        drop(object_borrowed);
                        obj_ref.borrow_mut().properties_mut().storage[slot_index] = val;
                    }
                    return Ok(());
                }
            } else if object_borrowed.extensible()
                && crate::vm::inline_cache::has_ordinary_set(&obj_ref)
                && let Some((to_shape, expected_len)) = ic.get_transition(object_borrowed.shape())
                && object_borrowed.properties().storage.len() == expected_len
            {
                let val = context.vm.get_register(value.into()).clone();
                drop(object_borrowed);
                let mut object_borrowed = obj_ref.borrow_mut();
                let props = object_borrowed.properties_mut();
                props.shape = to_shape;
                props.storage.push(val);
                return Ok(());
            }
        }
        let object = context.vm.get_register(object.into()).clone();
        let value = context.vm.get_register(value.into()).clone();
        set_by_name_value(value, &object, &object, index, context)
    }
}

/// `SetPropertyByNameTake` implements `Opcode::SetPropertyByNameTake`, moving a dead
/// value register into the property without ref-count churn.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyByNameTake;

impl SetPropertyByNameTake {
    #[inline(always)]
    pub(crate) fn operation(
        (value, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let obj_val = context.vm.get_register(object.into());
        if let Some(obj_ref) = obj_val.as_object_borrowed() {
            let ic = &context.vm.frame().code_block().ic[usize::from(index)];
            let object_borrowed = obj_ref.borrow();
            if let Some(slot) =
                ic.get_with_table::<true>(object_borrowed.shape(), &context.vm.megamorphic_cache)
            {
                if !slot.attributes.is_accessor_descriptor() {
                    let slot_index = slot.index as usize;
                    if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                        let proto = object_borrowed
                            .shape()
                            .with_prototype(|p| p.expect("prototype should have value").clone());
                        drop(object_borrowed);
                        let val = context.vm.take_register(value.into());
                        proto.borrow_mut().properties_mut().storage[slot_index] = val;
                    } else {
                        drop(object_borrowed);
                        let obj = (*obj_ref).clone();
                        let val = context.vm.take_register(value.into());
                        obj.borrow_mut().properties_mut().storage[slot_index] = val;
                    }
                    return Ok(());
                }
            } else if object_borrowed.extensible()
                && crate::vm::inline_cache::has_ordinary_set(&obj_ref)
                && let Some((to_shape, expected_len)) = ic.get_transition(object_borrowed.shape())
                && object_borrowed.properties().storage.len() == expected_len
            {
                drop(object_borrowed);
                let obj = (*obj_ref).clone();
                let val = context.vm.take_register(value.into());
                let mut object_borrowed = obj.borrow_mut();
                let props = object_borrowed.properties_mut();
                props.shape = to_shape;
                props.storage.push(val);
                return Ok(());
            }
        }
        let object = context.vm.get_register(object.into()).clone();
        let val = context.vm.take_register(value.into());
        set_by_name_value(val, &object, &object, index, context)
    }
}

impl Operation for SetPropertyByNameTake {
    const NAME: &'static str = "SetPropertyByNameTake";
    const INSTRUCTION: &'static str = "INST - SetPropertyByNameTake";
    const COST: u8 = 4;
}

impl Operation for SetPropertyByNameWithThis {
    const NAME: &'static str = "SetPropertyByNameWithThis";
    const INSTRUCTION: &'static str = "INST - SetPropertyByNameWithThis";
    const COST: u8 = 4;
}

/// `SetPropertyByNameWithThis` implements the Opcode Operation for `Opcode::SetPropertyByNameWithThis`
///
/// Operation:
///  - Sets a property by name of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyByNameWithThis;

impl SetPropertyByNameWithThis {
    #[inline(always)]
    pub(crate) fn operation(
        (value, receiver, object, index): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let value_object = context.vm.get_register(object.into()).clone();
        let receiver = context.vm.get_register(receiver.into()).clone();
        let value = context.vm.get_register(value.into()).clone();
        set_by_name_value(value, &value_object, &receiver, index, context)
    }
}

impl Operation for SetPropertyByName {
    const NAME: &'static str = "SetPropertyByName";
    const INSTRUCTION: &'static str = "INST - SetPropertyByName";
    const COST: u8 = 4;
}

/// `SetThisPropertyByName` implements the Opcode Operation for `Opcode::SetThisPropertyByName`.
///
/// Operation:
///  - Sets a property by name directly on the current frame's `this` binding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetThisPropertyByName;

impl SetThisPropertyByName {
    #[inline(always)]
    pub(crate) fn operation(
        (value, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        if context.vm.frame().has_this_value_cached() {
            let fp = context.vm.frame().fp as usize;
            let obj_val = &context.vm.stack.stack[fp];
            if let Some(obj_ref) = obj_val.as_object_borrowed() {
                let ic = &context.vm.frame().code_block().ic[usize::from(index)];
                let object_borrowed = obj_ref.borrow();
                if let Some(slot) = ic
                    .get_with_table::<true>(object_borrowed.shape(), &context.vm.megamorphic_cache)
                    && !slot.attributes.is_accessor_descriptor()
                {
                    let val = context.vm.get_register(value.into()).clone();
                    let slot_idx = slot.index as usize;
                    if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                        object_borrowed.shape().with_prototype(|prototype| {
                            let mut prototype =
                                prototype.expect("prototype should have value").borrow_mut();
                            prototype.properties_mut().storage[slot_idx] = val;
                        });
                    } else {
                        drop(object_borrowed);
                        obj_ref.borrow_mut().properties_mut().storage[slot_idx] = val;
                    }
                    return Ok(());
                } else if object_borrowed.extensible()
                    && crate::vm::inline_cache::has_ordinary_set(&obj_ref)
                    && let Some((to_shape, expected_len)) =
                        ic.get_transition(object_borrowed.shape())
                    && object_borrowed.properties().storage.len() == expected_len
                {
                    let val = context.vm.get_register(value.into()).clone();
                    drop(object_borrowed);
                    let mut obj_mut = obj_ref.borrow_mut();
                    let props = obj_mut.properties_mut();
                    props.shape = to_shape;
                    props.storage.push(val);
                    return Ok(());
                }
            }
        }
        let this = crate::vm::opcode::This::resolve_value(context)?;
        let value = context.vm.get_register(value.into()).clone();
        set_by_name_value(value, &this, &this, index, context)
    }
}

impl Operation for SetThisPropertyByName {
    const NAME: &'static str = "SetThisPropertyByName";
    const INSTRUCTION: &'static str = "INST - SetThisPropertyByName";
    const COST: u8 = 4;
}

/// `SetThisPropertyByNameTake` implements `Opcode::SetThisPropertyByNameTake`, moving a dead
/// value register into `this.<name>` without ref-count churn.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetThisPropertyByNameTake;

impl SetThisPropertyByNameTake {
    #[inline(always)]
    pub(crate) fn operation(
        (value, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        if context.vm.frame().has_this_value_cached() {
            let fp = context.vm.frame().fp as usize;
            let obj_val = &context.vm.stack.stack[fp];
            if let Some(obj_ref) = obj_val.as_object_borrowed() {
                let ic = &context.vm.frame().code_block().ic[usize::from(index)];
                let object_borrowed = obj_ref.borrow();
                if let Some(slot) = ic
                    .get_with_table::<true>(object_borrowed.shape(), &context.vm.megamorphic_cache)
                    && !slot.attributes.is_accessor_descriptor()
                {
                    let slot_idx = slot.index as usize;
                    if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                        let proto = object_borrowed
                            .shape()
                            .with_prototype(|p| p.expect("prototype should have value").clone());
                        drop(object_borrowed);
                        let val = context.vm.take_register(value.into());
                        proto.borrow_mut().properties_mut().storage[slot_idx] = val;
                    } else {
                        drop(object_borrowed);
                        let obj = (*obj_ref).clone();
                        let val = context.vm.take_register(value.into());
                        obj.borrow_mut().properties_mut().storage[slot_idx] = val;
                    }
                    return Ok(());
                } else if object_borrowed.extensible()
                    && crate::vm::inline_cache::has_ordinary_set(&obj_ref)
                    && let Some((to_shape, expected_len)) =
                        ic.get_transition(object_borrowed.shape())
                    && object_borrowed.properties().storage.len() == expected_len
                {
                    drop(object_borrowed);
                    let obj = (*obj_ref).clone();
                    let val = context.vm.take_register(value.into());
                    let mut obj_mut = obj.borrow_mut();
                    let props = obj_mut.properties_mut();
                    props.shape = to_shape;
                    props.storage.push(val);
                    return Ok(());
                }
            }
        }
        let this = crate::vm::opcode::This::resolve_value(context)?;
        let val = context.vm.take_register(value.into());
        set_by_name_value(val, &this, &this, index, context)
    }
}

impl Operation for SetThisPropertyByNameTake {
    const NAME: &'static str = "SetThisPropertyByNameTake";
    const INSTRUCTION: &'static str = "INST - SetThisPropertyByNameTake";
    const COST: u8 = 4;
}

/// `UpdateThisPropI8` implements `this.<prop>++` / `this.<prop>--` in statement (discard) position.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UpdateThisPropI8;

impl UpdateThisPropI8 {
    #[inline(always)]
    pub(crate) fn operation(
        (ic_index, delta): (IndexOperand, i8),
        context: &mut Context,
    ) -> JsResult<()> {
        use crate::{JsBigInt, value::Numeric};
        let this = crate::vm::opcode::This::resolve_value(context)?;
        let old = crate::vm::opcode::get_by_name_value::<false>(&this, &this, ic_index, context)?;
        let new_val = match old.to_numeric(context)? {
            Numeric::Number(n) => JsValue::from(n + f64::from(delta)),
            Numeric::BigInt(b) => {
                if delta >= 0 {
                    JsValue::from(JsBigInt::add(&b, &JsBigInt::from(delta)))
                } else {
                    JsValue::from(JsBigInt::sub(&b, &JsBigInt::from(-i32::from(delta))))
                }
            }
        };
        set_by_name_value(new_val, &this, &this, ic_index, context)
    }
}

impl Operation for UpdateThisPropI8 {
    const NAME: &'static str = "UpdateThisPropI8";
    const INSTRUCTION: &'static str = "INST - UpdateThisPropI8";
    const COST: u8 = 4;
}

/// `SetPropertyByValue` implements the Opcode Operation for `Opcode::SetPropertyByValue`
///
/// Operation:
///  - Sets a property by value of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyByValue;

impl SetPropertyByValue {
    #[inline(always)]
    pub(crate) fn operation(
        (value, key, receiver, object): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        // Fast path 1: non-negative Integer32 indices on dense Arrays (overwrite or append)
        // and TypedArrays, avoiding value/key/receiver/object cloning and PropertyKey conversion.
        let key_ref = context.vm.get_register(key.into());
        if let Some(idx_i32) = key_ref.as_i32()
            && idx_i32 >= 0
        {
            let idx = idx_i32 as u32;
            let obj_val = context.vm.get_register(object.into());
            if let Some(obj_ref) = obj_val.as_object_borrowed() {
                let recv_val = context.vm.get_register(receiver.into());
                let same_receiver = std::ptr::eq(obj_val, recv_val)
                    || recv_val
                        .as_object_borrowed()
                        .is_some_and(|r| crate::JsObject::equals(&obj_ref, &r));
                if same_receiver {
                    let val_ref = context.vm.get_register(value.into());
                    if obj_ref.is_array() {
                        let default_array_shape = context
                            .intrinsics()
                            .templates()
                            .array()
                            .shape()
                            .to_addr_usize();
                        let mut object_borrowed = obj_ref.borrow_mut();
                        if object_borrowed.extensible() {
                            if object_borrowed
                                .properties_mut()
                                .set_dense_property(idx, val_ref)
                            {
                                return Ok(());
                            }
                            // Fast dense append (`a[a.length] = v`) on standard-shape arrays when
                            // `Array.prototype` chain has no indexed properties/setters.
                            if object_borrowed.shape().to_addr_usize() == default_array_shape
                                && object_borrowed.properties().indexed_properties.dense_len()
                                    == Some(idx as usize)
                                && object_borrowed.properties().storage[0].as_i32() == Some(idx_i32)
                                && let Some(new_len) = idx.checked_add(1)
                                && crate::builtins::Array::array_proto_chain_has_no_indices(context)
                                && object_borrowed
                                    .properties_mut()
                                    .indexed_properties
                                    .push_dense(val_ref)
                            {
                                object_borrowed.properties_mut().storage[0] = new_len.into();
                                return Ok(());
                            }
                        }
                    } else if let Some(ta) =
                        obj_ref.downcast_ref::<crate::builtins::typed_array::TypedArray>()
                        && ta.set_element_fast_u32(idx, val_ref)
                    {
                        return Ok(());
                    }
                }
            }
        } else if let Some(key_str) = key_ref.as_string()
            && !key_str
                .as_str()
                .get(0)
                .is_some_and(|c| (u16::from(b'0')..=u16::from(b'9')).contains(&c))
        {
            // Fast path 2: non-index string key on an extensible ordinary object with
            // `same_receiver` (covers `for (var k in src) dst[k] = ...` cloning loops).
            let obj_val = context.vm.get_register(object.into());
            if let Some(obj_ref) = obj_val.as_object_borrowed()
                && crate::vm::inline_cache::has_ordinary_set(&obj_ref)
            {
                let recv_val = context.vm.get_register(receiver.into());
                let same_receiver = std::ptr::eq(obj_val, recv_val)
                    || recv_val
                        .as_object_borrowed()
                        .is_some_and(|r| crate::JsObject::equals(&obj_ref, &r));
                if same_receiver {
                    let pk = PropertyKey::String(key_str);
                    let mut object_borrowed = obj_ref.borrow_mut();
                    if let Some(slot) = object_borrowed.shape().lookup(&pk) {
                        if !slot.attributes.is_accessor_descriptor()
                            && slot.attributes.contains(SlotAttributes::WRITABLE)
                        {
                            let val = context.vm.get_register(value.into()).clone();
                            object_borrowed.properties_mut().storage[slot.index as usize] = val;
                            return Ok(());
                        }
                    } else if object_borrowed.extensible() {
                        let obj_proto =
                            context.intrinsics().constructors().object().prototype_ref();
                        let proto_clean = object_borrowed.shape().with_prototype(|p| match p {
                            None => true,
                            Some(p) if crate::JsObject::equals(p, obj_proto) => {
                                let pb = p.borrow();
                                pb.shape().lookup(&pk).is_none()
                            }
                            _ => false,
                        });
                        if proto_clean {
                            let val = context.vm.get_register(value.into()).clone();
                            let props = object_borrowed.properties_mut();
                            let next_shape = props.shape.insert_property_transition(
                                crate::object::shape::shared_shape::TransitionKey {
                                    property_key: pk,
                                    attributes: SlotAttributes::WRITABLE
                                        | SlotAttributes::ENUMERABLE
                                        | SlotAttributes::CONFIGURABLE,
                                },
                            );
                            props.shape = next_shape;
                            props.storage.push(val);
                            return Ok(());
                        }
                    }
                }
            }
        }

        let value = context.vm.get_register(value.into()).clone();
        let key = context.vm.get_register(key.into()).clone();
        let receiver = context.vm.get_register(receiver.into()).clone();
        let object = context.vm.get_register(object.into()).clone();
        let object = object.to_object(context)?;

        let key = key.to_property_key(context)?;

        // Fast Path:
        'fast_path: {
            if object.is_array()
                && let PropertyKey::Index(index) = &key
            {
                let mut object_borrowed = object.borrow_mut();

                // Cannot modify if not extensible.
                if !object_borrowed.extensible() {
                    break 'fast_path;
                }

                if object_borrowed
                    .properties_mut()
                    .set_dense_property(index.get(), &value)
                {
                    return Ok(());
                }
            }
        }

        // Slow path:
        let succeeded = object.__set__(
            key.clone(),
            value.clone(),
            receiver.clone(),
            &mut context.into(),
        )?;
        if !succeeded && context.vm.frame().code_block.strict() {
            return Err(JsNativeError::typ()
                .with_message(format!("cannot set non-writable property: {key}"))
                .into());
        }

        Ok(())
    }
}

impl Operation for SetPropertyByValue {
    const NAME: &'static str = "SetPropertyByValue";
    const INSTRUCTION: &'static str = "INST - SetPropertyByValue";
    const COST: u8 = 4;
}

/// `SetPropertyGetterByName` implements the Opcode Operation for `Opcode::SetPropertyGetterByName`
///
/// Operation:
///  - Sets a getter property by name of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyGetterByName;

impl SetPropertyGetterByName {
    #[inline(always)]
    pub(crate) fn operation(
        (object, value, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.vm.get_register(object.into()).clone();
        let value = context.vm.get_register(value.into()).clone();
        let name = context
            .vm
            .frame()
            .code_block()
            .constant_string(index.into())
            .into();

        let object = object.to_object(context)?;
        let set = object
            .__get_own_property__(&name, &mut InternalMethodPropertyContext::new(context))?
            .as_ref()
            .and_then(PropertyDescriptor::set)
            .cloned();
        object.__define_own_property__(
            &name,
            PropertyDescriptor::builder()
                .maybe_get(Some(value.clone()))
                .maybe_set(set)
                .enumerable(true)
                .configurable(true)
                .build(),
            &mut InternalMethodPropertyContext::new(context),
        )?;
        Ok(())
    }
}

impl Operation for SetPropertyGetterByName {
    const NAME: &'static str = "SetPropertyGetterByName";
    const INSTRUCTION: &'static str = "INST - SetPropertyGetterByName";
    const COST: u8 = 4;
}

/// `SetPropertyGetterByValue` implements the Opcode Operation for `Opcode::SetPropertyGetterByValue`
///
/// Operation:
///  - Sets a getter property by value of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyGetterByValue;

impl SetPropertyGetterByValue {
    #[inline(always)]
    pub(crate) fn operation(
        (value, key, object): (RegisterOperand, RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(value.into()).clone();
        let key = context.vm.get_register(key.into()).clone();
        let object = context.vm.get_register(object.into()).clone();
        let object = object.to_object(context)?;
        let name = key.to_property_key(context)?;

        let set = object
            .__get_own_property__(&name, &mut InternalMethodPropertyContext::new(context))?
            .as_ref()
            .and_then(PropertyDescriptor::set)
            .cloned();
        object.__define_own_property__(
            &name,
            PropertyDescriptor::builder()
                .maybe_get(Some(value.clone()))
                .maybe_set(set)
                .enumerable(true)
                .configurable(true)
                .build(),
            &mut InternalMethodPropertyContext::new(context),
        )?;
        Ok(())
    }
}

impl Operation for SetPropertyGetterByValue {
    const NAME: &'static str = "SetPropertyGetterByValue";
    const INSTRUCTION: &'static str = "INST - SetPropertyGetterByValue";
    const COST: u8 = 4;
}

/// `SetPropertySetterByName` implements the Opcode Operation for `Opcode::SetPropertySetterByName`
///
/// Operation:
///  - Sets a setter property by name of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertySetterByName;

impl SetPropertySetterByName {
    #[inline(always)]
    pub(crate) fn operation(
        (object, value, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.vm.get_register(object.into()).clone();
        let value = context.vm.get_register(value.into()).clone();
        let name = context
            .vm
            .frame()
            .code_block()
            .constant_string(index.into())
            .into();

        let object = object.to_object(context)?;

        let get = object
            .__get_own_property__(&name, &mut InternalMethodPropertyContext::new(context))?
            .as_ref()
            .and_then(PropertyDescriptor::get)
            .cloned();
        object.__define_own_property__(
            &name,
            PropertyDescriptor::builder()
                .maybe_set(Some(value.clone()))
                .maybe_get(get)
                .enumerable(true)
                .configurable(true)
                .build(),
            &mut InternalMethodPropertyContext::new(context),
        )?;
        Ok(())
    }
}

impl Operation for SetPropertySetterByName {
    const NAME: &'static str = "SetPropertySetterByName";
    const INSTRUCTION: &'static str = "INST - SetPropertySetterByName";
    const COST: u8 = 4;
}

/// `SetPropertySetterByValue` implements the Opcode Operation for `Opcode::SetPropertySetterByValue`
///
/// Operation:
///  - Sets a setter property by value of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertySetterByValue;

impl SetPropertySetterByValue {
    #[inline(always)]
    pub(crate) fn operation(
        (value, key, object): (RegisterOperand, RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(value.into()).clone();
        let key = context.vm.get_register(key.into()).clone();
        let object = context.vm.get_register(object.into()).clone();

        let object = object.to_object(context)?;
        let name = key.to_property_key(context)?;

        let get = object
            .__get_own_property__(&name, &mut InternalMethodPropertyContext::new(context))?
            .as_ref()
            .and_then(PropertyDescriptor::get)
            .cloned();
        object.__define_own_property__(
            &name,
            PropertyDescriptor::builder()
                .maybe_set(Some(value.clone()))
                .maybe_get(get)
                .enumerable(true)
                .configurable(true)
                .build(),
            &mut InternalMethodPropertyContext::new(context),
        )?;
        Ok(())
    }
}

impl Operation for SetPropertySetterByValue {
    const NAME: &'static str = "SetPropertySetterByValue";
    const INSTRUCTION: &'static str = "INST - SetPropertySetterByValue";
    const COST: u8 = 4;
}

/// `SetFunctionName` implements the Opcode Operation for `Opcode::SetFunctionName`
///
/// Operation:
///  - Sets the name of a function object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetFunctionName;

impl SetFunctionName {
    #[inline(always)]
    pub(crate) fn operation(
        (function, name, prefix): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let function = context.vm.get_register(function.into()).clone();
        let name = context.vm.get_register(name.into()).clone();
        let name = match name.variant() {
            JsVariant::String(name) => PropertyKey::from(name.clone()),
            JsVariant::Symbol(name) => PropertyKey::from(name.clone()),
            _ => unreachable!(),
        };

        let prefix = match u32::from(prefix) {
            1 => Some(js_str!("get")),
            2 => Some(js_str!("set")),
            _ => None,
        };

        set_function_name(
            &function
                .as_object()
                .js_expect("function is not an object")?,
            &name,
            prefix,
            context,
        )?;
        Ok(())
    }
}

impl Operation for SetFunctionName {
    const NAME: &'static str = "SetFunctionName";
    const INSTRUCTION: &'static str = "INST - SetFunctionName";
    const COST: u8 = 4;
}

/// `PropArith` implements fused property arithmetic and `this.prop[idx]` reads
/// dispatched by `kind`:
/// - `0`: `dst = obj1.<ic1> - obj2.<ic2>`
/// - `1`: `dst = obj1.<ic1> + obj2.<ic2>`
/// - `2`: `dst = obj1.<ic1> * obj2.<ic2>`
/// - `3`: `obj1.<ic1> += a * obj2.<ic2>`
/// - `4`: `obj1.<ic1> -= a * obj2.<ic2>`
/// - `5`: `obj1.<ic1> += (a * obj2.<ic2>) * b`
/// - `6`: `obj1.<ic1> -= (a * obj2.<ic2>) * b`
/// - `7`: `obj1.<ic1> += a`
/// - `8`: `obj1.<ic1> -= a`
/// - `9`: `dst = this.<ic1>[a]`
#[derive(Debug, Clone, Copy)]
pub(crate) struct PropArith;

impl PropArith {
    pub(crate) const KIND_SUB_PROPS: u8 = 0;
    pub(crate) const KIND_ADD_PROPS: u8 = 1;
    pub(crate) const KIND_MUL_PROPS: u8 = 2;
    pub(crate) const KIND_ADD_MUL1_PROP: u8 = 3;
    pub(crate) const KIND_SUB_MUL1_PROP: u8 = 4;
    pub(crate) const KIND_ADD_MUL2_PROP: u8 = 5;
    pub(crate) const KIND_SUB_MUL2_PROP: u8 = 6;
    pub(crate) const KIND_ADD_PROP: u8 = 7;
    pub(crate) const KIND_SUB_PROP: u8 = 8;
    pub(crate) const KIND_THIS_PROP_BY_VAL: u8 = 9;
    pub(crate) const KIND_CALL_GLOBAL_SUMSQ3: u8 = 10;
    pub(crate) const KIND_CALL_GLOBAL_1: u8 = 11;
    /// Virtual arguments length read: `dst = arguments.length` (for 0-param non-escaping functions).
    pub(crate) const KIND_GET_ARGUMENTS_LENGTH: u8 = 12;
    /// Virtual arguments indexed read: `dst = arguments[a]` (cold fallback materializes arguments object).
    pub(crate) const KIND_GET_ARGUMENT_BY_VAL: u8 = 13;
    /// Fused strict equality on two properties: `dst = obj1.<ic1> === obj2.<ic2>`.
    pub(crate) const KIND_STRICT_EQ_PROPS: u8 = 14;
    /// Fused strict inequality on two properties: `dst = obj1.<ic1> !== obj2.<ic2>`.
    pub(crate) const KIND_STRICT_NE_PROPS: u8 = 15;

    /// Reads `value_object.<ic.name>` without populating `ic`, so compound
    /// read-modify-write sites (`PropArith`) never pollute their write IC with
    /// non-writable, getter-only, or prototype data entries.
    fn get_by_name_uncached(
        value_object: &JsValue,
        index: IndexOperand,
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let object = value_object.to_object(context)?;
        let name: PropertyKey = context.vm.frame().code_block().ic[usize::from(index)]
            .name
            .clone()
            .into();
        object.__get__(
            &name,
            value_object.clone(),
            &mut InternalMethodPropertyContext::new(context),
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn operation(
        (kind, dst, obj1, ic1, obj2, ic2, a, b): (
            u8,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
            RegisterOperand,
            IndexOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        match kind {
            Self::KIND_SUB_PROPS | Self::KIND_ADD_PROPS | Self::KIND_MUL_PROPS => {
                let o1 = context.vm.get_register(obj1.into()).clone();
                let v1 = crate::vm::opcode::get_by_name_value::<false>(&o1, &o1, ic1, context)?;
                let o2 = context.vm.get_register(obj2.into()).clone();
                let v2 = crate::vm::opcode::get_by_name_value::<false>(&o2, &o2, ic2, context)?;
                let res = match kind {
                    Self::KIND_SUB_PROPS => v1.sub(&v2, context)?,
                    Self::KIND_ADD_PROPS => v1.add(&v2, context)?,
                    _ => v1.mul(&v2, context)?,
                };
                context.vm.set_register(dst.into(), res);
                Ok(())
            }
            Self::KIND_STRICT_EQ_PROPS | Self::KIND_STRICT_NE_PROPS => {
                let o1 = context.vm.get_register(obj1.into()).clone();
                let v1 = crate::vm::opcode::get_by_name_value::<false>(&o1, &o1, ic1, context)?;
                let o2 = context.vm.get_register(obj2.into()).clone();
                let v2 = crate::vm::opcode::get_by_name_value::<false>(&o2, &o2, ic2, context)?;
                let eq = v1.strict_equals(&v2);
                let res = if kind == Self::KIND_STRICT_EQ_PROPS {
                    eq
                } else {
                    !eq
                };
                context.vm.set_register(dst.into(), JsValue::new(res));
                Ok(())
            }
            Self::KIND_ADD_MUL1_PROP | Self::KIND_SUB_MUL1_PROP => {
                let o1 = context.vm.get_register(obj1.into()).clone();
                let old = Self::get_by_name_uncached(&o1, ic1, context)?;
                let av = context.vm.get_register(a.into()).clone();
                let o2 = context.vm.get_register(obj2.into()).clone();
                let v2 = crate::vm::opcode::get_by_name_value::<false>(&o2, &o2, ic2, context)?;
                let prod = av.mul(&v2, context)?;
                let res = if kind == Self::KIND_ADD_MUL1_PROP {
                    old.add(&prod, context)?
                } else {
                    old.sub(&prod, context)?
                };
                set_by_name_value(res, &o1, &o1, ic1, context)
            }
            Self::KIND_ADD_MUL2_PROP | Self::KIND_SUB_MUL2_PROP => {
                let o1 = context.vm.get_register(obj1.into()).clone();
                let old = Self::get_by_name_uncached(&o1, ic1, context)?;
                let av = context.vm.get_register(a.into()).clone();
                let o2 = context.vm.get_register(obj2.into()).clone();
                let v2 = crate::vm::opcode::get_by_name_value::<false>(&o2, &o2, ic2, context)?;
                let p1 = av.mul(&v2, context)?;
                let bv = context.vm.get_register(b.into()).clone();
                let p2 = p1.mul(&bv, context)?;
                let res = if kind == Self::KIND_ADD_MUL2_PROP {
                    old.add(&p2, context)?
                } else {
                    old.sub(&p2, context)?
                };
                set_by_name_value(res, &o1, &o1, ic1, context)
            }
            Self::KIND_ADD_PROP | Self::KIND_SUB_PROP => {
                let o1 = context.vm.get_register(obj1.into()).clone();
                let old = Self::get_by_name_uncached(&o1, ic1, context)?;
                let av = context.vm.get_register(a.into()).clone();
                let res = if kind == Self::KIND_ADD_PROP {
                    old.add(&av, context)?
                } else {
                    old.sub(&av, context)?
                };
                set_by_name_value(res, &o1, &o1, ic1, context)
            }
            Self::KIND_THIS_PROP_BY_VAL => {
                let this = crate::vm::opcode::This::resolve_value(context)?;
                let container =
                    crate::vm::opcode::get_by_name_value::<false>(&this, &this, ic1, context)?;
                let key = context.vm.get_register(a.into()).clone();
                let object = container.base_class(context)?;
                let pk = key.to_property_key(context)?;
                if let PropertyKey::Index(index) = &pk
                    && let Some(string) = container.as_string()
                {
                    let value = string
                        .code_unit_at(index.get() as usize)
                        .map_or_else(JsValue::undefined, |ch| {
                            crate::js_string!([ch].as_slice()).into()
                        });
                    context.vm.set_register(dst.into(), value);
                    return Ok(());
                }
                if let PropertyKey::String(s) = &pk
                    && *s == boa_string::StaticJsStrings::LENGTH
                    && let Some(string) = container.as_string()
                {
                    context.vm.set_register(dst.into(), string.len().into());
                    return Ok(());
                }
                let result = object.__get__(
                    &pk,
                    container,
                    &mut InternalMethodPropertyContext::new(context),
                )?;
                context.vm.set_register(dst.into(), result);
                Ok(())
            }
            Self::KIND_CALL_GLOBAL_SUMSQ3 | Self::KIND_CALL_GLOBAL_1 => {
                let bind_idx = IndexOperand::from(u32::from(b));
                let global_val = crate::vm::opcode::get_name_global_value(bind_idx, ic1, context)?;
                let func = crate::vm::opcode::get_by_name_value::<false>(
                    &global_val,
                    &global_val,
                    ic2,
                    context,
                )?;
                let arg = if kind == Self::KIND_CALL_GLOBAL_SUMSQ3 {
                    let vx = context.vm.get_register(obj1.into()).clone();
                    let xx = vx.mul(&vx, context)?;
                    let vy = context.vm.get_register(obj2.into()).clone();
                    let yy = vy.mul(&vy, context)?;
                    let sum2 = xx.add(&yy, context)?;
                    let vz = context.vm.get_register(a.into()).clone();
                    let zz = vz.mul(&vz, context)?;
                    sum2.add(&zz, context)?
                } else {
                    context.vm.get_register(a.into()).clone()
                };
                let Some(callable) = func.as_callable() else {
                    return Err(JsNativeError::typ()
                        .with_message("not a callable function")
                        .into());
                };
                let res = callable.call(&global_val, &[arg], context)?;
                context.vm.set_register(dst.into(), res);
                Ok(())
            }
            Self::KIND_GET_ARGUMENTS_LENGTH => {
                let len = context.vm.stack.get_arguments(context.vm.frame()).len();
                context
                    .vm
                    .set_register(dst.into(), JsValue::new(len as i32));
                Ok(())
            }
            Self::KIND_GET_ARGUMENT_BY_VAL => {
                let key_val = context.vm.get_register(a.into()).clone();
                let args = context.vm.stack.get_arguments(context.vm.frame());
                if let Some(i) = key_val.as_i32()
                    && i >= 0
                    && (i as usize) < args.len()
                {
                    let val = args[i as usize].clone();
                    context.vm.set_register(dst.into(), val);
                    return Ok(());
                }
                let args_vec = args.to_vec();
                let frame = context.vm.frame();
                let strict = frame.code_block().strict();
                let args_obj = if strict {
                    crate::builtins::function::arguments::UnmappedArguments::new(&args_vec, context)
                } else {
                    let function_object = context
                        .vm
                        .stack
                        .get_function(context.vm.frame())
                        .expect("there should be a function object");
                    let env = {
                        let frame = context.vm.frame();
                        frame
                            .environments
                            .current_declarative_ref(frame.realm.environment())
                            .expect("must be declarative")
                            .clone()
                    };
                    crate::builtins::function::arguments::MappedArguments::new(
                        &function_object,
                        &[],
                        &args_vec,
                        &env,
                        context,
                    )
                };
                let key = key_val.to_property_key(context)?;
                let val = args_obj.get(key, context)?;
                context.vm.set_register(dst.into(), val);
                Ok(())
            }
            _ => unreachable!("invalid PropArith kind {kind}"),
        }
    }
}

impl Operation for PropArith {
    const NAME: &'static str = "PropArith";
    const INSTRUCTION: &'static str = "INST - PropArith";
    const COST: u8 = 4;
}
