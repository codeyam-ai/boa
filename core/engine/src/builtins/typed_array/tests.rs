use crate::{JsNativeErrorKind, TestAction, run_test_actions};

#[test]
fn uint8array_constructor_length() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(4);"),
        TestAction::assert_eq("a.length", 4),
        TestAction::assert_eq("a.byteLength", 4),
    ]);
}

#[test]
fn uint8array_constructor_from_array() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array([1, 2, 3]);"),
        TestAction::assert_eq("a.length", 3),
        TestAction::assert_eq("a[1]", 2),
    ]);
}

#[test]
fn uint8array_constructor_from_array_buffer() {
    run_test_actions([
        TestAction::run("let buffer = new ArrayBuffer(4); let a = new Uint8Array(buffer);"),
        TestAction::assert_eq("a.length", 4),
    ]);
}

#[test]
fn uint8array_read_write_semantics() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(2); a[0] = 42;"),
        TestAction::assert_eq("a[0]", 42),
    ]);
}

#[test]
fn uint8array_out_of_bounds_behavior() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(2);"),
        TestAction::assert("a[10] === undefined"),
        TestAction::run("a[10] = 5;"),
        TestAction::assert_eq("a.length", 2),
    ]);
}

#[test]
fn uint8array_numeric_coercion() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(1); a[0] = 256;"),
        TestAction::assert_eq("a[0]", 0),
        TestAction::run("a[0] = -1;"),
        TestAction::assert_eq("a[0]", 255),
    ]);
}

#[test]
fn float32array_storage() {
    run_test_actions([
        TestAction::run("let f = new Float32Array(1); f[0] = 1.5;"),
        TestAction::assert_eq("f[0]", 1.5),
    ]);
}

#[test]
fn float32array_nan_behavior() {
    run_test_actions([
        TestAction::run("let f = new Float32Array(1); f[0] = 'hello';"),
        TestAction::assert("Number.isNaN(f[0])"),
    ]);
}

#[test]
fn float32_precision_behavior() {
    run_test_actions([
        TestAction::run("let f = new Float32Array(1); f[0] = 1.337;"),
        TestAction::assert("Math.fround(1.337) === f[0]"),
    ]);
}

#[test]
fn typedarray_prototype_set() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(4); a.set([1, 2], 1);"),
        TestAction::assert_eq("a[1]", 1),
        TestAction::assert_eq("a[2]", 2),
    ]);
}

#[test]
fn typedarray_prototype_fill() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(3); a.fill(7);"),
        TestAction::assert_eq("a[2]", 7),
    ]);
}

#[test]
fn typedarray_prototype_subarray_shared_memory() {
    run_test_actions([
        TestAction::run(
            "
        let a = new Uint8Array([1, 2, 3, 4]);
        let b = a.subarray(1, 3);
        b[0] = 99;
        ",
        ),
        TestAction::assert_eq("a[1]", 99),
        TestAction::assert_eq("b[0]", 99),
    ]);
}

#[test]
fn typedarray_conversion_number() {
    run_test_actions([
        TestAction::run("let a = new Int8Array([1, -1, 127]);"),
        TestAction::run("let b = new Float64Array(a);"),
        TestAction::assert_eq("b.length", 3),
        TestAction::assert_eq("b[0]", 1),
        TestAction::assert_eq("b[1]", -1),
        TestAction::assert_eq("b[2]", 127),
    ]);
}

#[test]
fn typedarray_conversion_bigint() {
    run_test_actions([
        TestAction::run("let a = new BigInt64Array([1n, -1n]);"),
        TestAction::run("let b = new BigUint64Array(a);"),
        TestAction::assert_eq("b.length", 2),
        TestAction::assert("b[0] === 1n"),
        TestAction::assert("b[1] === 0xffffffffffffffffn"),
    ]);
}

#[test]
fn typedarray_conversion_clamped() {
    run_test_actions([
        TestAction::run("let a = new Float64Array([255.5, 256.1, -0.5]);"),
        TestAction::run("let b = new Uint8ClampedArray(a);"),
        TestAction::assert_eq("b[0]", 255),
        TestAction::assert_eq("b[1]", 255),
        TestAction::assert_eq("b[2]", 0),
    ]);
}

#[test]
fn typedarray_conversion_mismatch_throws() {
    run_test_actions([
        TestAction::run("let a = new Int8Array([1]);"),
        TestAction::assert_native_error(
            "new BigInt64Array(a)",
            JsNativeErrorKind::Type,
            "Cannot initialize typed array from different content type",
        ),
        TestAction::run("let b = new BigInt64Array([1n]);"),
        TestAction::assert_native_error(
            "new Int8Array(b)",
            JsNativeErrorKind::Type,
            "Cannot initialize typed array from different content type",
        ),
    ]);
}

#[test]
fn typedarray_exotic_prevent_extensions() {
    // ref: https://github.com/tc39/test262/blob/main/test/staging/built-ins/Object/preventExtensions/preventExtensions-variable-length-typed-arrays.js
    run_test_actions([
        TestAction::run("const gsab = new SharedArrayBuffer(4, { maxByteLength: 8 });"),
        TestAction::run("const fixedLength = new Uint8Array(gsab, 0, 4);"),
        TestAction::run("const fixedLengthWithOffset = new Uint8Array(gsab, 2, 2);"),
        TestAction::run("Object.preventExtensions(fixedLength);"),
        TestAction::run("Object.preventExtensions(fixedLengthWithOffset);"),
        TestAction::assert("!Object.isExtensible(fixedLength)"),
        TestAction::assert("!Object.isExtensible(fixedLengthWithOffset)"),
        TestAction::run("const rab = new ArrayBuffer(4);"),
        TestAction::run("const fixedLength1 = new Uint8Array(rab, 0, 4);"),
        TestAction::run("const fixedLengthWithOffset1 = new Uint8Array(rab, 2, 2);"),
        TestAction::run("Object.preventExtensions(fixedLength1);"),
        TestAction::run("Object.preventExtensions(fixedLengthWithOffset1);"),
        TestAction::assert("!Object.isExtensible(fixedLength1)"),
        TestAction::assert("!Object.isExtensible(fixedLengthWithOffset1)"),
    ]);
}

#[test]
fn uint8array_from_base64_rejects_concatenated_padded_input() {
    run_test_actions([TestAction::assert_native_error(
        "Uint8Array.fromBase64('AQ==AQ==')",
        JsNativeErrorKind::Syntax,
        "Invalid base64 string",
    )]);
}

#[test]
fn uint8array_from_base64_allows_trailing_whitespace_after_padding() {
    run_test_actions([TestAction::assert_eq(
        "Uint8Array.fromBase64('AQ== ')[0]",
        1,
    )]);
}

#[test]
fn uint8array_from_base64_rejects_trailing_non_whitespace_after_padding() {
    run_test_actions([TestAction::assert_native_error(
        "Uint8Array.fromBase64('AQ== AQ==')",
        JsNativeErrorKind::Syntax,
        "Invalid base64 string",
    )]);
}

#[cfg(any(feature = "experimental", feature = "shipped-es2026"))]
#[test]
fn typedarray_immutable_buffer_exotic_methods() {
    run_test_actions([
        TestAction::run(
            "
            const iab = new Uint32Array([10, 20]).buffer.transferToImmutable();
            const ta = new Uint32Array(iab);
            const desc = Object.getOwnPropertyDescriptor(ta, '0');
            ",
        ),
        TestAction::assert_eq("desc.value", 10),
        TestAction::assert("!desc.writable"),
        TestAction::assert("desc.enumerable"),
        TestAction::assert("!desc.configurable"),
        TestAction::assert(
            "Reflect.defineProperty(ta, '0', { value: 10, writable: false, enumerable: true, configurable: false })",
        ),
        TestAction::assert("!Reflect.defineProperty(ta, '0', { value: '10' })"),
        TestAction::assert("!Reflect.defineProperty(ta, '0', { writable: true })"),
        TestAction::assert("!Reflect.defineProperty(ta, '0', { configurable: true })"),
        TestAction::assert("!Reflect.set(ta, 0, 99)"),
        TestAction::assert("!Reflect.set(ta, 10, 99)"),
        TestAction::assert_eq("ta[0]", 10),
        TestAction::assert_native_error(
            "'use strict'; ta[0] = 99;",
            JsNativeErrorKind::Type,
            "cannot set non-writable property: 0",
        ),
        TestAction::assert_native_error(
            "'use strict'; ta[10] = 99;",
            JsNativeErrorKind::Type,
            "cannot set non-writable property: 10",
        ),
        TestAction::run("const child = Object.create(ta);"),
        TestAction::assert("!Reflect.set(ta, 0, 99, child)"),
        TestAction::assert("!Object.prototype.hasOwnProperty.call(child, '0')"),
        TestAction::assert_eq("ta.subarray(1)[0]", 20),
    ]);
}

#[cfg(any(feature = "experimental", feature = "shipped-es2026"))]
#[test]
fn typedarray_immutable_buffer_mutating_methods_throw() {
    run_test_actions([
        TestAction::run(
            "
            const iab = new Uint8Array([1, 2, 3, 4]).buffer.transferToImmutable();
            const ta = new Uint8Array(iab);
            let coerced = 0;
            const spy = { valueOf() { coerced++; return 1; } };
            ",
        ),
        TestAction::assert_native_error(
            "ta.fill(spy, spy, spy)",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_native_error(
            "ta.copyWithin(spy, spy, spy)",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_native_error(
            "ta.reverse()",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_native_error(
            "ta.set([9], spy)",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_native_error(
            "ta.sort(() => { coerced++; return 0; })",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_eq("coerced", 0),
        TestAction::run(
            "
            function ctor() { return ta; }
            const src = new Uint8Array([1, 2]);
            src.constructor = { [Symbol.species]: ctor };
            ",
        ),
        TestAction::assert_native_error(
            "Uint8Array.from.call(ctor, [1, 2], () => { coerced++; return 1; })",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_native_error(
            "Uint8Array.of.call(ctor, spy, spy)",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_native_error(
            "src.map(() => { coerced++; return 1; })",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_native_error(
            "src.filter(() => true)",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_native_error(
            "src.slice(0, 2)",
            JsNativeErrorKind::Type,
            "TypedArray is backed by an immutable ArrayBuffer",
        ),
        TestAction::assert_eq("coerced", 0),
    ]);
}

#[test]
fn typedarray_bigint_filter_shrink_kept_undefined_throws_type_error() {
    run_test_actions([
        TestAction::run(
            "
            const buf = new ArrayBuffer(24, { maxByteLength: 24 });
            const ta = new BigInt64Array(buf);
            ta[0] = 1n;
            ta[1] = 2n;
            ta[2] = 3n;
            let calls = 0;
            ",
        ),
        TestAction::assert_native_error(
            "ta.filter((v, i) => { if (i === 0) buf.resize(8); calls++; return true; })",
            JsNativeErrorKind::Type,
            "cannot convert undefined to a BigInt",
        ),
        TestAction::assert_eq("calls", 3),
    ]);
}
