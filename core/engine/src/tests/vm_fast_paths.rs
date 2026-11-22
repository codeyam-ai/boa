//! Behaviour pinned for the VM hot-path fast paths: static binding reads and
//! writes, the global-object `var` write that skips `[[Set]]`, and strict
//! equality answered from the values' bits. Each fast path must give exactly
//! the result the full (spec) path gives, including where it has to bail.

use boa_macros::js_str;
use indoc::indoc;

use crate::{JsNativeErrorKind, JsValue, TestAction, run_test_actions};

/// A `let` read before its declaration still throws: the static read must
/// bail on an uninitialized binding and let the full path raise the error.
#[test]
fn static_binding_read_in_tdz_throws() {
    run_test_actions([TestAction::assert_native_error(
        "{ x; let x = 1; }",
        JsNativeErrorKind::Reference,
        "access of uninitialized binding",
    )]);
}

/// A closure writing a captured `let` before its declaration throws: the
/// static write must bail on an uninitialized binding and let the full path
/// raise the error. (A same-scope `{ x = 2; let x; }` does not reach `SetName`
/// and does not throw in upstream Boa either; that is not this fast path.)
#[test]
fn static_binding_write_in_tdz_throws() {
    run_test_actions([TestAction::assert_native_error(
        "{ const f = () => { y = 2; }; f(); let y = 1; }",
        JsNativeErrorKind::Reference,
        "cannot assign to uninitialized binding `y`",
    )]);
}

/// A closure's writes to a captured `let` land in the shared environment.
#[test]
fn static_binding_write_through_closure() {
    run_test_actions([TestAction::assert_eq(
        "{ let z = 0; const g = () => { z = z + 5; }; g(); g(); z }",
        10,
    )]);
}

/// Initialized declarative bindings read and write through the fast path.
#[test]
fn static_binding_read_and_write_in_loop() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let s = 0;
            for (let i = 0; i < 10; i++) { s = s + i; }
            s
        "#},
        45,
    )]);
}

/// Assigning a `const` still throws a TypeError after the fast path.
#[test]
fn static_binding_write_to_const_throws() {
    run_test_actions([TestAction::assert_native_error(
        "const c = 1; c = 2;",
        JsNativeErrorKind::Type,
        "cannot mutate an immutable binding 'c'",
    )]);
}

/// `with` shadowing must defeat the static binding read: the name resolves
/// to the object's property, not the outer `let`.
#[test]
fn static_binding_read_respects_with_shadowing() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let v = "outer";
            let r;
            with ({ v: "with" }) { r = v; }
            r
        "#},
        js_str!("with"),
    )]);
}

/// A top-level `var` write updates the global object's property.
#[test]
fn global_var_write_updates_global_object() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            var g = 0;
            for (var i = 0; i < 5; i++) { g = g + i; }
            [g, globalThis.g, i].join()
        "#},
        js_str!("10,10,5"),
    )]);
}

/// A non-writable global is left alone (sloppy) — the fast path must not
/// write storage the full `[[Set]]` would refuse.
#[test]
fn global_write_to_non_writable_property_is_ignored() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            Object.defineProperty(globalThis, "ro", { value: 1, writable: false, configurable: true });
            ro = 2;
            ro
        "#},
        1,
    )]);
}

/// In strict code a write to a non-writable global still throws.
#[test]
fn global_write_to_non_writable_property_throws_in_strict() {
    run_test_actions([
        TestAction::run(
            r#"Object.defineProperty(globalThis, "ro2", { value: 1, writable: false, configurable: true });"#,
        ),
        TestAction::assert_native_error(
            "'use strict'; ro2 = 2;",
            JsNativeErrorKind::Type,
            "cannot set non-writable property: ro2",
        ),
    ]);
}

/// A global accessor property runs its setter instead of being overwritten.
#[test]
fn global_write_to_accessor_calls_setter() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            var seen = 0;
            Object.defineProperty(globalThis, "acc", {
                get() { return "getter"; },
                set(v) { seen = v; },
                configurable: true,
            });
            acc = 7;
            [seen, acc].join()
        "#},
        js_str!("7,getter"),
    )]);
}

/// A frozen global `var` keeps its value: freezing makes it non-writable.
#[test]
fn global_write_after_freeze_is_ignored() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            var fz = 1;
            Object.freeze(globalThis);
            fz = 2;
            fz
        "#},
        1,
    )]);
}

/// A setter inherited from the global's prototype chain runs: the property
/// is not own, so the fast path must defer to `[[Set]]`.
#[test]
fn global_write_to_inherited_setter_calls_it() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            var hit = 0;
            Object.defineProperty(Object.prototype, "inh", {
                set(v) { hit = v; },
                configurable: true,
            });
            inh = 3;
            delete Object.prototype.inh;
            hit
        "#},
        3,
    )]);
}

/// `NaN === NaN` is false even though the two values have identical bits.
#[test]
fn strict_equals_nan_is_not_equal_to_itself() {
    let nan = JsValue::nan();
    assert!(!nan.strict_equals(&nan));
    run_test_actions([TestAction::assert_eq("let n = NaN; n === n", false)]);
}

/// `0 === -0` is true although the bits differ: the bits fast path must
/// not answer "false" for a float pair.
#[test]
fn strict_equals_zero_and_negative_zero_are_equal() {
    assert!(JsValue::from(0.0).strict_equals(&JsValue::from(-0.0)));
    assert!(JsValue::from(0).strict_equals(&JsValue::from(-0.0)));
    run_test_actions([TestAction::assert_eq("0 === -0", true)]);
}

/// Int32 pairs compare by value; an int32 and an equal float are equal.
#[test]
fn strict_equals_int32_pairs_and_mixed_numbers() {
    assert!(JsValue::from(5).strict_equals(&JsValue::from(5)));
    assert!(!JsValue::from(5).strict_equals(&JsValue::from(6)));
    assert!(JsValue::from(5).strict_equals(&JsValue::from(5.0)));
    assert!(!JsValue::from(5).strict_equals(&JsValue::from(js_str!("5"))));
}

/// Identical objects are equal; distinct but alike objects are not; equal
/// strings in different allocations are equal.
#[test]
fn strict_equals_objects_and_strings() {
    run_test_actions([
        TestAction::assert_eq("let o = {}; o === o", true),
        TestAction::assert_eq("({}) === ({})", false),
        TestAction::assert_eq("'ab' === ['a', 'b'].join('')", true),
        TestAction::assert_eq("undefined === null", false),
    ]);
}
