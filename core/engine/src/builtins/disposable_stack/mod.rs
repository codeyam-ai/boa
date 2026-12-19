//! Explicit Resource Management: the `DisposableStack` builtin and the stack operations
//! it shares with `AsyncDisposableStack` (`async_stack`). The `DisposeCapability`
//! machinery the `using` / `await using` declarations run on lives in `resource`.
//!
//! More information:
//!  - [Explicit Resource Management proposal][spec]
//!
//! [spec]: https://tc39.es/proposal-explicit-resource-management/

mod async_stack;
mod resource;
#[cfg(test)]
mod tests;

pub(crate) use async_stack::AsyncDisposableStack;
use resource::{DisposableResource, data_of, take_resources};
pub(crate) use resource::{
    DisposableStackData, add_disposable_resource, async_dispose_resources_or_sync,
    create_dispose_scope, dispose_resources,
};

use crate::{
    Context, JsArgs, JsNativeError, JsResult, JsString, JsValue,
    builtins::{BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject},
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    js_string,
    object::{JsObject, internal_methods::get_prototype_from_constructor},
    property::Attribute,
    realm::Realm,
    string::StaticJsStrings,
    symbol::JsSymbol,
};

/// Reads `this` as a `DisposableStack` (`is_async == false`) or `AsyncDisposableStack`.
fn this_stack(this: &JsValue, is_async: bool, method: &str) -> JsResult<JsObject> {
    let object = this.as_object().filter(|o| {
        o.downcast_ref::<DisposableStackData>()
            .is_some_and(|data| data.is_async == is_async)
    });
    object.ok_or_else(|| {
        let name = if is_async {
            "AsyncDisposableStack"
        } else {
            "DisposableStack"
        };
        JsNativeError::typ()
            .with_message(format!(
                "{name}.prototype.{method} called on an incompatible receiver"
            ))
            .into()
    })
}

fn ensure_pending(stack: &JsObject, is_async: bool) -> JsResult<()> {
    if data_of(stack)?.disposed {
        let name = if is_async {
            "AsyncDisposableStack"
        } else {
            "DisposableStack"
        };
        return Err(JsNativeError::reference()
            .with_message(format!("this {name} has already been disposed"))
            .into());
    }
    Ok(())
}

fn construct_stack(
    new_target: &JsValue,
    is_async: bool,
    context: &mut Context,
) -> JsResult<JsValue> {
    if new_target.is_undefined() {
        return Err(JsNativeError::typ()
            .with_message(if is_async {
                "AsyncDisposableStack constructor requires 'new'"
            } else {
                "DisposableStack constructor requires 'new'"
            })
            .into());
    }
    let prototype = get_prototype_from_constructor(
        new_target,
        if is_async {
            StandardConstructors::async_disposable_stack
        } else {
            StandardConstructors::disposable_stack
        },
        context,
    )?;
    Ok(JsObject::from_proto_and_data_with_shared_shape(
        context.root_shape(),
        prototype,
        DisposableStackData::new(is_async),
    )
    .upcast()
    .into())
}

fn stack_use(
    this: &JsValue,
    args: &[JsValue],
    is_async: bool,
    context: &mut Context,
) -> JsResult<JsValue> {
    let stack = this_stack(this, is_async, "use")?;
    ensure_pending(&stack, is_async)?;
    let value = args.get_or_undefined(0);
    add_disposable_resource(&stack, value, is_async, context)?;
    Ok(value.clone())
}

fn stack_adopt(
    this: &JsValue,
    args: &[JsValue],
    is_async: bool,
    _context: &mut Context,
) -> JsResult<JsValue> {
    let stack = this_stack(this, is_async, "adopt")?;
    ensure_pending(&stack, is_async)?;
    let value = args.get_or_undefined(0);
    let on_dispose = args
        .get_or_undefined(1)
        .as_callable()
        .ok_or_else(|| JsNativeError::typ().with_message("adopt: onDispose is not callable"))?;
    data_of(&stack)?.resources.push(DisposableResource {
        this: JsValue::undefined(),
        method: Some(on_dispose),
        argument: Some(value.clone()),
        ignore_result: false,
        is_async,
    });
    Ok(value.clone())
}

fn stack_defer(
    this: &JsValue,
    args: &[JsValue],
    is_async: bool,
    _context: &mut Context,
) -> JsResult<JsValue> {
    let stack = this_stack(this, is_async, "defer")?;
    ensure_pending(&stack, is_async)?;
    let on_dispose = args
        .get_or_undefined(0)
        .as_callable()
        .ok_or_else(|| JsNativeError::typ().with_message("defer: onDispose is not callable"))?;
    data_of(&stack)?.resources.push(DisposableResource {
        this: JsValue::undefined(),
        method: Some(on_dispose),
        argument: None,
        ignore_result: false,
        is_async,
    });
    Ok(JsValue::undefined())
}

fn stack_move(this: &JsValue, is_async: bool, context: &mut Context) -> JsResult<JsValue> {
    let stack = this_stack(this, is_async, "move")?;
    ensure_pending(&stack, is_async)?;
    let resources = take_resources(&stack)?;
    let constructors = context.intrinsics().constructors();
    let prototype = if is_async {
        constructors.async_disposable_stack().prototype()
    } else {
        constructors.disposable_stack().prototype()
    };
    let mut data = DisposableStackData::new(is_async);
    data.resources = resources;
    Ok(
        JsObject::from_proto_and_data_with_shared_shape(context.root_shape(), prototype, data)
            .upcast()
            .into(),
    )
}

fn stack_disposed(this: &JsValue, is_async: bool) -> JsResult<JsValue> {
    let stack = this_stack(this, is_async, "disposed")?;
    Ok(data_of(&stack)?.disposed.into())
}

/// The `DisposableStack` builtin.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DisposableStack;

impl IntrinsicObject for DisposableStack {
    fn init(realm: &Realm) {
        let attribute = Attribute::WRITABLE | Attribute::NON_ENUMERABLE | Attribute::CONFIGURABLE;
        let dispose = BuiltInBuilder::callable(realm, Self::dispose)
            .name(js_string!("dispose"))
            .build();
        let get_disposed = BuiltInBuilder::callable(realm, Self::get_disposed)
            .name(js_string!("get disposed"))
            .build();
        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .method(Self::adopt, js_string!("adopt"), 2)
            .method(Self::defer, js_string!("defer"), 1)
            .method(Self::r#move, js_string!("move"), 0)
            .method(Self::r#use, js_string!("use"), 1)
            .property(js_string!("dispose"), dispose.clone(), attribute)
            .property(JsSymbol::dispose(), dispose, attribute)
            .accessor(
                js_string!("disposed"),
                Some(get_disposed),
                None,
                Attribute::CONFIGURABLE | Attribute::NON_ENUMERABLE,
            )
            .property(
                JsSymbol::to_string_tag(),
                Self::NAME,
                Attribute::READONLY | Attribute::NON_ENUMERABLE | Attribute::CONFIGURABLE,
            )
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for DisposableStack {
    const NAME: JsString = StaticJsStrings::DISPOSABLE_STACK;
}

impl BuiltInConstructor for DisposableStack {
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 10;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 0;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::disposable_stack;

    fn constructor(
        new_target: &JsValue,
        _args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        construct_stack(new_target, false, context)
    }
}

impl DisposableStack {
    fn adopt(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        stack_adopt(this, args, false, context)
    }

    fn defer(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        stack_defer(this, args, false, context)
    }

    fn r#move(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        stack_move(this, false, context)
    }

    fn r#use(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        stack_use(this, args, false, context)
    }

    fn get_disposed(this: &JsValue, _: &[JsValue], _: &mut Context) -> JsResult<JsValue> {
        stack_disposed(this, false)
    }

    /// `DisposableStack.prototype.dispose ( )` (also `[@@dispose]`).
    fn dispose(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let stack = this_stack(this, false, "dispose")?;
        if data_of(&stack)?.disposed {
            return Ok(JsValue::undefined());
        }
        dispose_resources(&stack, None, context)?;
        Ok(JsValue::undefined())
    }
}
