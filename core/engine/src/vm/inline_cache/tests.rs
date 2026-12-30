use boa_gc::Gc;
use boa_parser::Source;

use crate::{
    Context, JsObject, JsResult, JsValue,
    builtins::{OrdinaryObject, function::OrdinaryFunction},
    js_string,
    object::{
        ObjectInitializer, internal_methods::InternalMethodPropertyContext,
        shape::slot::SlotAttributes,
    },
    property::{Attribute, PropertyDescriptor, PropertyKey},
    vm::CodeBlock,
};

#[test]
fn get_own_property_internal_method() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__get_own_property__(&property, context)
        .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn get_internal_method() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__get__(&property, o.clone().into(), context)
        .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn get_internal_method_in_prototype() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    let prototype = context.intrinsics().constructors().object().prototype();

    prototype
        .set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__get__(&property, o.clone().into(), context)
        .expect("should not fail");

    assert!(
        context.slot().in_prototype(),
        "Since it's an prototype property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an prototype property, this should be cacheable"
    );

    let shape = prototype.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn define_own_property_internal_method_non_existent_property() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__define_own_property__(
        &property,
        PropertyDescriptor::builder()
            .value(value)
            .writable(true)
            .configurable(true)
            .enumerable(true)
            .build(),
        context,
    )
    .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn define_own_property_internal_method_existing_property_property() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    o.__define_own_property__(
        &property,
        PropertyDescriptor::builder()
            .value(value)
            .writable(true)
            .configurable(true)
            .enumerable(true)
            .build(),
        &mut context.into(),
    )
    .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__define_own_property__(
        &property,
        PropertyDescriptor::builder()
            .value(value + 100)
            .writable(true)
            .configurable(true)
            .enumerable(true)
            .build(),
        context,
    )
    .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn set_internal_method() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__set__(property.clone(), value.into(), o.clone().into(), context)
        .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

fn get_codeblock(value: &JsValue) -> Option<(JsObject, Gc<CodeBlock>)> {
    let object = value.as_object()?.clone();
    let code = object.downcast_ref::<OrdinaryFunction>()?.code.clone();

    Some((object, code))
}

#[test]
fn set_property_by_name_set_inline_cache_on_property_load() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (o) { return o.test; })"))?;
    let (function, code) = get_codeblock(&function).unwrap();

    assert_eq!(code.ic.len(), 1);
    assert_eq!(code.ic[0].entry_count(), 0);

    let o = ObjectInitializer::new(context)
        .property(js_string!("test"), 0, Attribute::all())
        .build();
    let o_shape = o.borrow().shape().clone();

    function.call(&JsValue::undefined(), &[o.clone().into()], context)?;

    assert_eq!(code.ic[0].entry_count(), 1);
    assert_eq!(
        code.ic[0].slow.borrow().as_ref().unwrap().entries[0]
            .shape
            .upgrade()
            .unwrap()
            .to_addr_usize(),
        o_shape.to_addr_usize()
    );

    Ok(())
}

#[test]
fn get_property_by_name_set_inline_cache_on_property_load() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (o) { o.test = 30; })"))?;
    let (function, code) = get_codeblock(&function).unwrap();

    assert_eq!(code.ic.len(), 1);
    assert_eq!(code.ic[0].entry_count(), 0);

    let o = ObjectInitializer::new(context)
        .property(js_string!("test"), 0, Attribute::all())
        .build();
    let o_shape = o.borrow().shape().clone();

    function.call(&JsValue::undefined(), &[o.clone().into()], context)?;

    assert_eq!(code.ic[0].entry_count(), 1);
    assert_eq!(
        code.ic[0].slow.borrow().as_ref().unwrap().entries[0]
            .shape
            .upgrade()
            .unwrap()
            .to_addr_usize(),
        o_shape.to_addr_usize()
    );

    Ok(())
}

#[test]
fn test_polymorphic_inline_cache() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (o) { return o.test; })"))?;
    let (function, code) = get_codeblock(&function).unwrap();

    assert_eq!(code.ic.len(), 1);
    assert_eq!(code.ic[0].entry_count(), 0);
    assert!(!code.ic[0].megamorphic.get());

    let shapes = vec![
        ObjectInitializer::new(context)
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("a"), 2, Attribute::all())
            .property(js_string!("test"), 3, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("b"), 4, Attribute::all())
            .property(js_string!("test"), 5, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("c"), 6, Attribute::all())
            .property(js_string!("test"), 7, Attribute::all())
            .build(),
    ];

    for o in &shapes {
        function.call(&JsValue::undefined(), &[o.clone().into()], context)?;
    }

    assert_eq!(code.ic[0].entry_count(), 4);
    assert!(!code.ic[0].megamorphic.get());

    Ok(())
}

#[test]
fn test_megamorphic_inline_cache() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (o) { return o.test; })"))?;
    let (function, code) = get_codeblock(&function).unwrap();

    let shapes = vec![
        ObjectInitializer::new(context)
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("a"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("b"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("c"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("d"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("e"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("f"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("g"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("h"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
    ];

    for o in &shapes {
        function.call(&JsValue::undefined(), &[o.clone().into()], context)?;
    }

    assert_eq!(code.ic[0].entry_count(), 0);
    assert!(code.ic[0].megamorphic.get());

    // Regression check: repeated miss should remain empty
    let o10 = ObjectInitializer::new(context)
        .property(js_string!("i"), 1, Attribute::all())
        .property(js_string!("test"), 1, Attribute::all())
        .build();
    function.call(&JsValue::undefined(), &[o10.clone().into()], context)?;
    assert_eq!(code.ic[0].entry_count(), 0);
    assert!(code.ic[0].megamorphic.get());

    Ok(())
}

/// Deleting properties from a prototype gives it a new shape and shifts its storage, while the
/// receiver keeps its shape. A cached prototype slot must not be served after that: it would
/// index past the end of the prototype's storage (a panic) or read another property.
#[test]
fn prototype_slot_is_revalidated_after_prototype_delete() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function read(o) { return o.last; }
        const o = {};
        const names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"];
        for (const n of names) {
            Object.defineProperty(Object.prototype, n, { value: 1, configurable: true, writable: true });
        }
        Object.prototype.last = 7;
        const before = [read(o), read(o), read(o)];
        for (const n of names) delete Object.prototype[n];
        const after = read(o);
        delete Object.prototype.last;
        before.join(",") + "|" + after + "|" + read(o);
        "#,
    ))?;

    assert_eq!(
        result.to_string(context)?.to_std_string_escaped(),
        "7,7,7|7|undefined"
    );
    Ok(())
}

/// The same revalidation applies to stores that hit a cached prototype setter.
#[test]
fn prototype_setter_slot_is_revalidated_after_prototype_delete() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        let seen = [];
        function write(o, v) { o.last = v; }
        const proto = {};
        const names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"];
        for (const n of names) {
            Object.defineProperty(proto, n, { value: 1, configurable: true, writable: true });
        }
        Object.defineProperty(proto, "last", { set(v) { seen.push(v); }, configurable: true });
        const o = Object.create(proto);
        write(o, 1); write(o, 2); write(o, 3);
        for (const n of names) delete proto[n];
        write(o, 4);
        seen.join(",");
        "#,
    ))?;

    assert_eq!(
        result.to_string(context)?.to_std_string_escaped(),
        "1,2,3,4"
    );
    Ok(())
}

/// A cached slot for an own property, recorded through [`InlineCache::set`].
fn own_slot(index: u32) -> crate::object::shape::slot::Slot {
    crate::object::shape::slot::Slot {
        index,
        attributes: SlotAttributes::WRITABLE,
    }
}

/// An entry remembers its shape's address (and 0 for "no prototype shape"),
/// which is what a hit compares instead of upgrading the weak shape.
#[test]
fn cache_entry_records_shape_address() {
    let context = &mut Context::default();
    let o = ObjectInitializer::new(context)
        .property(js_string!("x"), 1, Attribute::all())
        .build();
    let shape = o.borrow().shape().clone();
    let ic = super::InlineCache::new(js_string!("x"));
    ic.set(&shape, own_slot(0));

    let slow = ic.slow.borrow();
    let entries = &slow.as_ref().unwrap().entries;
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].shape_addr, shape.to_addr_usize());
    assert_eq!(entries[0].prototype_shape_addr, 0);
}

/// A lookup with the recorded shape hits and returns its slot; a lookup
/// with any other live shape misses without disturbing the entry.
#[test]
fn get_hits_recorded_shape_and_misses_others() {
    let context = &mut Context::default();
    let a = ObjectInitializer::new(context)
        .property(js_string!("x"), 1, Attribute::all())
        .build();
    let b = ObjectInitializer::new(context)
        .property(js_string!("y"), 1, Attribute::all())
        .property(js_string!("x"), 2, Attribute::all())
        .build();
    let (a_shape, b_shape) = (a.borrow().shape().clone(), b.borrow().shape().clone());
    let ic = super::InlineCache::new(js_string!("x"));
    ic.set(&a_shape, own_slot(0));

    assert_eq!(ic.get(&a_shape), Some(own_slot(0)));
    assert_eq!(ic.get(&b_shape), None);
    assert_eq!(ic.entry_count(), 1);
}

/// Two shapes cached at one site each get their own slot back.
#[test]
fn get_serves_each_polymorphic_entry() {
    let context = &mut Context::default();
    let a = ObjectInitializer::new(context)
        .property(js_string!("x"), 1, Attribute::all())
        .build();
    let b = ObjectInitializer::new(context)
        .property(js_string!("y"), 1, Attribute::all())
        .property(js_string!("x"), 2, Attribute::all())
        .build();
    let (a_shape, b_shape) = (a.borrow().shape().clone(), b.borrow().shape().clone());
    let ic = super::InlineCache::new(js_string!("x"));
    ic.set(&a_shape, own_slot(0));
    ic.set(&b_shape, own_slot(1));

    assert_eq!(ic.get(&b_shape), Some(own_slot(1)));
    assert_eq!(ic.get(&a_shape), Some(own_slot(0)));
}

/// An entry whose shape has died never hits, even when a live shape now
/// sits at the recorded address: the address compare alone is not enough,
/// so `is_for` also requires the weak shape to be alive.
#[test]
fn entry_for_dead_shape_never_hits_reused_address() {
    let context = &mut Context::default();
    let live = ObjectInitializer::new(context)
        .property(js_string!("x"), 1, Attribute::all())
        .build();
    let live_shape = live.borrow().shape().clone();
    let ic = super::InlineCache::new(js_string!("x"));
    {
        let dying = ObjectInitializer::new(context)
            .property(js_string!("dead"), 1, Attribute::all())
            .build();
        let dying_shape = dying.borrow().shape().clone();
        ic.set(&dying_shape, own_slot(0));
    }
    boa_gc::force_collect();
    // Simulate the dead shape's allocation being reused by `live_shape`.
    ic.slow.borrow_mut().as_mut().unwrap().entries[0].shape_addr = live_shape.to_addr_usize();
    assert!(
        !ic.slow.borrow().as_ref().unwrap().entries[0]
            .shape
            .is_alive()
    );

    assert_eq!(ic.get(&live_shape), None);
    assert_eq!(ic.entry_count(), 0, "the dead entry is cleaned up");
}

#[test]
fn accessor_mutating_receiver_prototype_does_not_corrupt_or_panic_ic() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        // Exact Test262 built-ins/Object/prototype/__proto__/set-cycle-shadowed.js pattern:
        // writing `__proto__` mutates the receiver's prototype to an empty object during `__set__`.
        var root = {};
        var intermediary = new Proxy(Object.create(root), {});
        var leaf = Object.create(intermediary);
        root.__proto__ = leaf;
        const protoOk = Object.getPrototypeOf(root) === leaf;

        // Getter that replaces receiver's prototype with an empty object during `__get__`.
        const p = {
            get flip() {
                Object.setPrototypeOf(this, Object.create(null));
                return 42;
            }
        };
        const o = Object.create(p);
        function readFlip(x) { return x.flip; }
        const g1 = readFlip(o);
        const g2 = readFlip(o);
        protoOk && g1 === 42 && g2 === undefined;
        "#,
    ))?;
    assert_eq!(result, JsValue::from(true));
    Ok(())
}
