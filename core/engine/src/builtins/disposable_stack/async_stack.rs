//! The `AsyncDisposableStack` builtin.
//!
//! [spec]: https://tc39.es/proposal-explicit-resource-management/#sec-asyncdisposablestack-objects

use crate::{
    Context, JsResult, JsString, JsValue,
    builtins::{BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject},
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    js_string,
    object::{JsObject, builtins::JsPromise},
    property::Attribute,
    realm::Realm,
    string::StaticJsStrings,
    symbol::JsSymbol,
};

use super::{
    construct_stack,
    resource::{async_dispose_resources, data_of},
    stack_adopt, stack_defer, stack_disposed, stack_move, stack_use, this_stack,
};

/// The `AsyncDisposableStack` builtin.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AsyncDisposableStack;

impl IntrinsicObject for AsyncDisposableStack {
    fn init(realm: &Realm) {
        let attribute = Attribute::WRITABLE | Attribute::NON_ENUMERABLE | Attribute::CONFIGURABLE;
        let dispose_async = BuiltInBuilder::callable(realm, Self::dispose_async)
            .name(js_string!("disposeAsync"))
            .build();
        let get_disposed = BuiltInBuilder::callable(realm, Self::get_disposed)
            .name(js_string!("get disposed"))
            .build();
        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .method(Self::adopt, js_string!("adopt"), 2)
            .method(Self::defer, js_string!("defer"), 1)
            .method(Self::r#move, js_string!("move"), 0)
            .method(Self::r#use, js_string!("use"), 1)
            .property(js_string!("disposeAsync"), dispose_async.clone(), attribute)
            .property(JsSymbol::async_dispose(), dispose_async, attribute)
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

impl BuiltInObject for AsyncDisposableStack {
    const NAME: JsString = StaticJsStrings::ASYNC_DISPOSABLE_STACK;
}

impl BuiltInConstructor for AsyncDisposableStack {
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 10;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 0;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::async_disposable_stack;

    fn constructor(
        new_target: &JsValue,
        _args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        construct_stack(new_target, true, context)
    }
}

impl AsyncDisposableStack {
    fn adopt(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        stack_adopt(this, args, true, context)
    }

    fn defer(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        stack_defer(this, args, true, context)
    }

    fn r#move(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        stack_move(this, true, context)
    }

    fn r#use(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        stack_use(this, args, true, context)
    }

    fn get_disposed(this: &JsValue, _: &[JsValue], _: &mut Context) -> JsResult<JsValue> {
        stack_disposed(this, true)
    }

    /// `AsyncDisposableStack.prototype.disposeAsync ( )` (also `[@@asyncDispose]`): always
    /// returns a promise, rejected for an incompatible receiver.
    fn dispose_async(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let stack = match this_stack(this, true, "disposeAsync") {
            Ok(stack) => stack,
            Err(error) => return Ok(JsPromise::reject(error, context)?.into()),
        };
        if data_of(&stack)?.disposed {
            return Ok(JsPromise::resolve(JsValue::undefined(), context)?.into());
        }
        Ok(async_dispose_resources(&stack, None, context)?.into())
    }
}
