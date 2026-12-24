//! Boa's implementation of ECMAScript's `WeakRef` object and `CanBeHeldWeakly` helper.

mod weak_ref;

pub(crate) use weak_ref::WeakRef;

use crate::{JsObject, JsSymbol, JsValue, JsVariant, builtins::Symbol};

/// A value that satisfies [`CanBeHeldWeakly ( v )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-canbeheldweakly
pub(crate) enum WeakKey {
    /// An ECMAScript Object.
    Object(JsObject),
    /// A non-registered Symbol (`KeyForSymbol(v)` is `undefined`).
    Symbol(JsSymbol),
}

/// Abstract operation [`CanBeHeldWeakly ( v )`][spec].
///
/// 1. If `v` is an Object, return `true`.
/// 2. If `v` is a Symbol and `KeyForSymbol(v)` is `undefined`, return `true`.
/// 3. Return `false`.
///
/// [spec]: https://tc39.es/ecma262/#sec-canbeheldweakly
pub(crate) fn can_be_held_weakly(value: &JsValue) -> Option<WeakKey> {
    match value.variant() {
        JsVariant::Object(obj) => Some(WeakKey::Object(obj.clone())),
        JsVariant::Symbol(sym) if !Symbol::is_registered(&sym) => Some(WeakKey::Symbol(sym)),
        _ => None,
    }
}
