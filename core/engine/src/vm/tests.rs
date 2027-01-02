use crate::error::RuntimeLimitError;
use crate::vm::CallFrame;
use crate::vm::call_frame::CallFrameLocation;
use crate::vm::source_info::SourcePath;
use crate::{
    Context, JsNativeErrorKind, JsValue, NativeFunction, TestAction, js_string,
    property::Attribute, run_test_actions, run_test_actions_with,
};
use boa_ast::Position;
use boa_macros::js_str;
use boa_parser::Source;
use indoc::indoc;

#[test]
fn typeof_string() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            const a = "hello";
            typeof a;
        "#},
        js_str!("string"),
    )]);
}

#[test]
fn typeof_number() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let a = 1234;
            typeof a;
        "#},
        js_str!("number"),
    )]);
}

#[test]
fn basic_op() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            const a = 1;
            const b = 2;
            a + b
        "#},
        3,
    )]);
}

#[test]
fn position() {
    let context = &mut Context::default();
    context
        .register_global_callable(
            js_string!("check_stack"),
            2,
            NativeFunction::from_copy_closure(|_, _, context| {
                let frame = context.stack_trace().collect::<Vec<&CallFrame>>();

                assert_eq!(frame.len(), 4);
                assert_eq!(
                    frame[0].position(),
                    CallFrameLocation {
                        function_name: js_string!("myOtherFunction"),
                        path: SourcePath::None,
                        position: Some(Position::new(2, 16))
                    }
                );
                assert_eq!(
                    frame[1].position(),
                    CallFrameLocation {
                        function_name: js_string!("<eval>"),
                        path: SourcePath::Eval,
                        position: Some(Position::new(1, 16))
                    }
                );
                assert_eq!(
                    frame[2].position(),
                    CallFrameLocation {
                        function_name: js_string!("myFunction"),
                        path: SourcePath::None,
                        position: Some(Position::new(5, 9))
                    }
                );
                assert_eq!(
                    frame[3].position(),
                    CallFrameLocation {
                        function_name: js_string!("<main>"),
                        path: SourcePath::None,
                        position: Some(Position::new(8, 11))
                    }
                );
                Ok(JsValue::undefined())
            }),
        )
        .expect("Could not register function");
    run_test_actions_with(
        [TestAction::run(indoc! {r#"
            const myOtherFunction = () => {
                check_stack();
            };
            function myFunction() {
                eval("myOtherFunction()");
            }

            myFunction();
        "#})],
        context,
    );
}

#[test]
fn try_catch_finally_from_init() {
    // the initialisation of the array here emits a PopOnReturnAdd op
    //
    // here we test that the stack is not popped more than intended due to multiple catches in the
    // same function, which could lead to VM stack corruption
    run_test_actions([TestAction::assert_opaque_error(
        indoc! {r#"
            try {
                [(() => {throw "h";})()];
            } catch (x) {
                throw "h";
            } finally {
            }
        "#},
        js_str!("h"),
    )]);
}

#[test]
fn multiple_catches() {
    // see explanation on `try_catch_finally_from_init`
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            try {
                try {
                    [(() => {throw "h";})()];
                } catch (x) {
                    throw "h";
                }
            } catch (y) {
            }
        "#},
        JsValue::undefined(),
    )]);
}

#[test]
fn use_last_expr_try_block() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            try {
                19;
                7.5;
                "Hello!";
            } catch (y) {
                14;
                "Bye!"
            }
        "#},
        js_str!("Hello!"),
    )]);
}

#[test]
fn use_last_expr_catch_block() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            try {
                throw Error("generic error");
                19;
                7.5;
            } catch (y) {
                14;
                "Hello!";
            }
        "#},
        js_str!("Hello!"),
    )]);
}

#[test]
fn no_use_last_expr_finally_block() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            try {
            } catch (y) {
            } finally {
                "Unused";
            }
        "#},
        JsValue::undefined(),
    )]);
}

#[test]
fn finally_block_binding_env() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let buf = "Hey hey";
            try {
            } catch (y) {
            } finally {
                let x = " people";
                buf += x;
            }
            buf
        "#},
        js_str!("Hey hey people"),
    )]);
}

#[test]
fn run_super_method_in_object() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let proto = {
                m() { return "super"; }
            };
            let obj = {
                v() { return super.m(); }
            };
            Object.setPrototypeOf(obj, proto);
            obj.v();
        "#},
        js_str!("super"),
    )]);
}

#[test]
fn get_reference_by_super() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            var fromA, fromB;
            var A = { fromA: 'a', fromB: 'a' };
            var B = { fromB: 'b' };
            Object.setPrototypeOf(B, A);
            var obj = {
                fromA: 'c',
                fromB: 'c',
                method() {
                    fromA = (() => { return super.fromA; })();
                    fromB = (() => { return super.fromB; })();
                }
            };
            Object.setPrototypeOf(obj, B);
            obj.method();
            fromA + fromB
        "#},
        js_str!("ab"),
    )]);
}

#[test]
fn super_call_constructor_null() {
    run_test_actions([TestAction::assert_native_error(
        indoc! {r#"
            class A extends Object {
                constructor() {
                    Object.setPrototypeOf(A, null);
                    super(A);
                }
            }
            new A();
        "#},
        JsNativeErrorKind::Type,
        "super constructor object must be constructor",
    )]);
}

#[test]
fn super_call_get_constructor_before_arguments_execution() {
    run_test_actions([TestAction::assert(indoc! {r#"
        class A extends Object {
            constructor() {
                super(Object.setPrototypeOf(A, null));
            }
        }
        new A() instanceof A;
    "#})]);
}

#[test]
fn order_of_execution_in_assignment() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let i = 0;
                let array = [[]];

                array[i++][i++] = i++;
            "#}),
        TestAction::assert_eq("i", 3),
        TestAction::assert_eq("array.length", 1),
        TestAction::assert_eq("array[0].length", 2),
    ]);
}

#[test]
fn order_of_execution_in_assignment_with_comma_expressions() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let result = "";
            function f(i) {
                result += i;
            }
            let a = [[]];
            (f(1), a)[(f(2), 0)][(f(3), 0)] = (f(4), 123);
            result
        "#},
        js_str!("1234"),
    )]);
}

#[test]
fn loop_runtime_limit() {
    run_test_actions([
        TestAction::assert_eq(
            indoc! {r#"
                for (let i = 0; i < 20; ++i) { }
            "#},
            JsValue::undefined(),
        ),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(10);
        }),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                for (let i = 0; i < 20; ++i) { }
            "#},
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq(
            indoc! {r#"
                for (let i = 0; i < 10; ++i) { }
            "#},
            JsValue::undefined(),
        ),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                while (1) { }
            "#},
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

#[test]
fn recursion_runtime_limit() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function factorial(n) {
                if (n == 0) {
                    return 1;
                }

                return n * factorial(n - 1);
            }
        "#}),
        TestAction::assert_eq("factorial(8)", JsValue::new(40_320)),
        TestAction::assert_eq("factorial(11)", JsValue::new(39_916_800)),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_recursion_limit(10);
        }),
        TestAction::assert_runtime_limit_error("factorial(11)", RuntimeLimitError::Recursion),
        TestAction::assert_eq("factorial(8)", JsValue::new(40_320)),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                function x() {
                    x()
                }

                x()
            "#},
            RuntimeLimitError::Recursion,
        ),
    ]);
}

#[test]
fn arguments_object_constructor_valid_index() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let args;
            function F(a = 1) {
                args = arguments;
            }
            new F();
            typeof args
        "#},
        js_str!("object"),
    )]);
}

#[test]
fn empty_return_values() {
    run_test_actions([
        TestAction::run(indoc! {r#"do {{}} while (false);"#}),
        TestAction::run(indoc! {r#"do try {{}} catch {} while (false);"#}),
        TestAction::run(indoc! {r#"do {} while (false);"#}),
        TestAction::run(indoc! {r#"do try {{}{}} catch {} while (false);"#}),
        TestAction::run(indoc! {r#"do {{}{}} while (false);"#}),
        TestAction::run(indoc! {r#"do {;{}} while (false);"#}),
        TestAction::run(indoc! {r#"do {e: {}} while (false);"#}),
        TestAction::run(indoc! {r#"do {e: ;} while (false);"#}),
        TestAction::run(indoc! {r#"do { break } while (false);"#}),
        TestAction::run(indoc! {r#"while (true) a: break"#}),
        TestAction::run(indoc! {r#"while (true) a: {"a"; break};"#}),
        TestAction::run(indoc! {r#"do {"a";{}} while (false);"#}),
        TestAction::run(indoc! {r#"
            switch (false) {
                default: {}
            }
        "#}),
        TestAction::run(indoc! {r#"
            switch (false) {
                default: {}{}
            }
        "#}),
        TestAction::run(indoc! {r#"
            switch (false) {
                default: ;{}{}
            }
        "#}),
    ]);
}

#[test]
fn truncate_environments_on_non_caught_native_error() {
    let source = "with (new Proxy({}, {has: p => false})) {a}";
    run_test_actions([
        TestAction::assert_native_error(source, JsNativeErrorKind::Reference, "a is not defined"),
        TestAction::assert_native_error(source, JsNativeErrorKind::Reference, "a is not defined"),
    ]);
}

#[test]
fn super_construction_with_parameter_expression() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class Person {
                constructor(name) {
                    this.name = name;
                }
            }

            class Student extends Person {
                constructor(name = 'unknown') {
                    super(name);
                }
            }
        "#}),
        TestAction::assert_eq("new Student().name", js_str!("unknown")),
        TestAction::assert_eq("new Student('Jack').name", js_str!("Jack")),
    ]);
}

#[test]
fn cross_context_function_call() {
    let context1 = &mut Context::default();
    let result = context1.eval(Source::from_bytes(indoc! {r"
        var global = 100;

        (function x() {
            return global;
        })
    "}));

    assert!(result.is_ok());
    let result = result.unwrap();
    assert!(result.is_callable());

    let context2 = &mut Context::default();

    context2
        .register_global_property(js_string!("func"), result, Attribute::all())
        .unwrap();

    let result = context2.eval(Source::from_bytes("func()"));

    assert_eq!(result, Ok(JsValue::new(100)));
}

// See: https://github.com/boa-dev/boa/issues/1848
#[test]
fn long_object_chain_gc_trace_stack_overflow() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            let old = {};
            for (let i = 0; i < 100000; i++) {
                old = { old };
            }
        "#}),
        TestAction::inspect_context(|_| boa_gc::force_collect()),
    ]);
}

// See: https://github.com/boa-dev/boa/issues/4515
#[test]
fn recursion_in_async_gen_throws_uncatchable_error() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_recursion_limit(128);
        }),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                async function* f() {}
                f().return({
                  get then() {
                    this.then;
                  },
                });
            "#},
            RuntimeLimitError::Recursion,
        ),
    ]);
}

#[test]
fn recursion_in_setter_throws_uncatchable_error() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_recursion_limit(128);
        }),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                const obj = {
                  set x(value) {
                    this.x = value;
                  },
                };
                obj.x = 1;
            "#},
            RuntimeLimitError::Recursion,
        ),
    ]);
}

#[test]
fn int_expr_edge_cases_neg_zero_overflow_ushr_and_reassignment() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function safe_add(x, y) {
                return ((x & 0xffffffff) + (y & 0xffffffff)) & 0xffffffff;
            }
            function raw_add(x, y) {
                return x + y;
            }
            function rol(num, cnt) {
                return (num << cnt) | (num >>> (32 - cnt));
            }
            function ushr0(x) {
                return x >>> 0;
            }
            function nested(q, a, b, x, s, t) {
                return safe_add(rol(safe_add(safe_add(a, q), safe_add(x, t)), s), b);
            }
            function step7(a, b, c, d, x, s, t) {
                return nested((b & c) | ((~b) & d), a, b, x, s, t);
            }
            function branch_kt(t) {
                return (t < 20) ? 1518500249 : (t < 40) ? 1859775393 : (t < 60) ? -1894007588 : -899497514;
            }
            // Warm up all ICs first.
            for (let i = 0; i < 4; i++) {
                safe_add(1, 2);
                raw_add(1, 2);
                rol(1, 5);
                ushr0(-1);
                step7(1, 2, 3, 4, 5, 7, -680876936);
                branch_kt(i * 20);
            }
        "#}),
        // 2^31 overflow into f64 vs wrapping 32-bit add
        TestAction::assert_eq("raw_add(2147483647, 1)", JsValue::new(2_147_483_648.0)),
        TestAction::assert_eq(
            "raw_add(2147483647, 2147483647)",
            JsValue::new(4_294_967_294.0),
        ),
        TestAction::assert_eq("safe_add(2147483647, 1)", JsValue::new(-2_147_483_648)),
        // -0 preservation on raw_add vs +0 on safe_add
        TestAction::assert_eq("Object.is(raw_add(-0, -0), -0)", true),
        TestAction::assert_eq("Object.is(safe_add(-0, -0), 0)", true),
        // >>> 0 of negatives produces exact uint32 as f64
        TestAction::assert_eq("ushr0(-1)", JsValue::new(4_294_967_295.0)),
        TestAction::assert_eq("ushr0(-2147483648)", JsValue::new(2_147_483_648.0)),
        // rol edge cases including cnt = 0, negative cnt, and sign bit rotation
        TestAction::assert_eq("rol(-1, 0)", JsValue::new(-1)),
        TestAction::assert_eq("rol(-2147483648, 1)", JsValue::new(1)),
        TestAction::assert_eq("rol(0x12345678, 4)", JsValue::new(0x2345_6781)),
        // Missing / undefined / object arguments fall back cleanly
        TestAction::assert_eq("safe_add(42, undefined)", JsValue::new(42)),
        TestAction::assert_eq("safe_add(undefined, undefined)", JsValue::new(0)),
        TestAction::assert_eq(
            "(() => { let c = 0; const r = safe_add({ valueOf() { c++; return 10; } }, 5); return r * 10 + c; })()",
            JsValue::new(151),
        ),
        // Branching IntExpr
        TestAction::assert_eq("branch_kt(5)", JsValue::new(1_518_500_249)),
        TestAction::assert_eq("branch_kt(25)", JsValue::new(1_859_775_393)),
        TestAction::assert_eq("branch_kt(45)", JsValue::new(-1_894_007_588)),
        TestAction::assert_eq("branch_kt(65)", JsValue::new(-899_497_514)),
        // 7-arg nested CallGlobal chain
        TestAction::assert_eq(
            "step7(1732584193, -271733879, -1732584194, 271733878, 0x61626380, 7, -680876936)",
            JsValue::new(
                1_732_584_193_i32
                    .wrapping_add(
                        (-271_733_879_i32 & -1_732_584_194_i32)
                            | (!(-271_733_879_i32) & 271_733_878_i32),
                    )
                    .wrapping_add((0x6162_6380_u32 as i32).wrapping_add(-680_876_936_i32))
                    .rotate_left(7)
                    .wrapping_add(-271_733_879_i32),
            ),
        ),
        // Global reassignment invalidates callee seamlessly
        TestAction::run("safe_add = function(x, y) { return (x - y) | 0; };"),
        TestAction::assert_eq("safe_add(10, 3)", JsValue::new(7)),
        TestAction::assert_eq(
            "nested(1, 10, 2, 5, 0, 3)",
            JsValue::new(((10_i32 - 1) - (5 - 3)) - 2),
        ),
    ]);
}

#[test]
fn holey_dense_i32_and_get_by_val_imm_edge_cases() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const arr = [];
            for (let i = 0; i < 10; i++) {
                arr[i] = i * 3;
            }
            // Small tail gap triggers HoleyDenseI32 (indices 10..14 are holes, 15 is present).
            arr[15] = 99;

            function readOffset(a, idx) {
                return (a[idx - 2] | 0) + (a[idx + 1] | 0);
            }
            function readStrKey(a, k) {
                return [a[k + 2], a[k - 2]];
            }
        "#}),
        // Holes are distinct from undefined for `in` and `Object.keys`, and read as undefined.
        TestAction::assert_eq("10 in arr", false),
        TestAction::assert_eq("14 in arr", false),
        TestAction::assert_eq("15 in arr", true),
        TestAction::assert_eq("arr[12] === undefined", true),
        TestAction::assert_eq("arr[15]", JsValue::new(99)),
        TestAction::assert_eq("Object.keys(arr).length", JsValue::new(11)),
        // GetByValImm on both present and hole elements
        TestAction::assert_eq("readOffset(arr, 4)", JsValue::new(6 + 15)),
        TestAction::assert_eq("readOffset(arr, 14)", JsValue::new(0 + 99)),
        // Delete inside HoleyDenseI32 preserves exact key count
        TestAction::assert_eq("delete arr[3]", true),
        TestAction::assert_eq("3 in arr", false),
        TestAction::assert_eq("Object.keys(arr).length", JsValue::new(10)),
        // String coercion semantics differ between `+` and `-` in GetByValImm slow path
        TestAction::run("const o = { '12': 'plus', '3': 'minus' };"),
        TestAction::assert_eq("readStrKey(o, '1')[0]", js_str!("plus")),
        TestAction::assert_eq("readStrKey(o, '5')[1]", js_str!("minus")),
        // Bitwise ops with undefined/null fast path + BigInt TypeError preservation
        TestAction::assert_eq("(undefined | 5) + (null | 7)", JsValue::new(12)),
        TestAction::assert_eq("~undefined", JsValue::new(-1)),
        TestAction::assert_native_error(
            "undefined | 1n",
            JsNativeErrorKind::Type,
            "cannot mix BigInt and other types, use explicit conversions",
        ),
        // Prototype mutation invalidates cached array_proto_chain_has_no_indices
        TestAction::run("Array.prototype[12] = 777;"),
        TestAction::assert_eq("arr[12]", JsValue::new(777)),
        TestAction::assert_eq("readOffset(arr, 11)", JsValue::new(27 + 777)),
        TestAction::run("delete Array.prototype[12];"),
        TestAction::assert_eq("arr[12] === undefined", true),
    ]);
}

#[test]
fn cheaper_js_calls_edge_cases() {
    run_test_actions([
        // 1. Sloppy vs strict `arguments` aliasing across direct method calls (0/1/2 args).
        TestAction::run(indoc! {r#"
            function ArgBox() {}
            ArgBox.prototype.sloppyMutArg = function (a, b) {
                arguments[0] = 99;
                b = 77;
                return a + arguments[1];
            };
            ArgBox.prototype.strictMutArg = function (a, b) {
                "use strict";
                arguments[0] = 99;
                b = 77;
                return a + arguments[1];
            };
            ArgBox.prototype.callSelf = function (x, y) {
                return this.sloppyMutArg(x, y) * 1000 + this.strictMutArg(x, y);
            };
            var ab = new ArgBox();
        "#}),
        TestAction::assert_eq("ab.sloppyMutArg(1, 2)", JsValue::new(99 + 77)),
        TestAction::assert_eq("ab.strictMutArg(1, 2)", JsValue::new(1 + 2)),
        TestAction::assert_eq(
            "ab.callSelf(1, 2)",
            JsValue::new((99 + 77) * 1000 + (1 + 2)),
        ),
        // 2. `this` binding: sloppy global boxing, strict primitive `this`, lexical arrow on prototype,
        // `obj.m(obj)` with *Take safety, recursion, prototype mutation invalidating `fast_cb`/`func_bits`,
        // and `GetFunctionObject` (named function expression) materialization.
        TestAction::run(indoc! {r#"
            var globalThisTag = 12345;
            function sloppyFree() { return this.globalThisTag; }
            function strictFree() { "use strict"; return typeof this; }
            Number.prototype.strictSelf = function () { "use strict"; return typeof this; };
            Number.prototype.sloppySelf = function () { return typeof this; };

            var lexicalOwner = { tag: "outer" };
            var makeProtoArrow = function () { return () => this.tag; };
            function ArrowHost() { this.tag = "inner"; }
            ArrowHost.prototype.getTag = makeProtoArrow.call(lexicalOwner);
            var ah = new ArrowHost();

            function SelfTake(v) { this.v = v; }
            SelfTake.prototype.takeSelf = function (other) { return this.v + other.v; };
            SelfTake.prototype.fact = function (n) { return n <= 1 ? 1 : n * this.fact(n - 1); };
            SelfTake.prototype.named = function mySelf(x) {
                return x === 0 ? typeof mySelf : mySelf.call(this, 0);
            };
            function callTakeSelf() {
                var s = new SelfTake(21);
                return s.takeSelf(s);
            }
            var st = new SelfTake(7);
        "#}),
        TestAction::assert_eq("sloppyFree()", JsValue::new(12345)),
        TestAction::assert_eq("strictFree()", js_str!("undefined")),
        TestAction::assert_eq("(42).strictSelf()", js_str!("number")),
        TestAction::assert_eq("(42).sloppySelf()", js_str!("object")),
        TestAction::assert_eq("ah.getTag()", js_str!("outer")),
        TestAction::assert_eq("callTakeSelf()", JsValue::new(42)),
        TestAction::assert_eq("st.fact(6)", JsValue::new(720)),
        TestAction::assert_eq("st.named(1)", js_str!("function")),
        // Prototype mutation invalidates cached fast_cb / func_bits
        TestAction::run(indoc! {r#"
            function callNamed(o) { return o.named(1); }
            callNamed(st);
            callNamed(st);
            SelfTake.prototype.named = function () { return "mutated"; };
        "#}),
        TestAction::assert_eq("callNamed(st)", js_str!("mutated")),
        // 3. Default and rest parameters across 0/1/2-arg direct method calls.
        TestAction::run(indoc! {r#"
            function ParamBox(base) { this.base = base; }
            ParamBox.prototype.def0 = function (a = 10, b = a + 5) { return this.base + a + b; };
            ParamBox.prototype.rest = function (first, ...more) {
                var s = this.base + (first || 0);
                for (var i = 0; i < more.length; i++) s += more[i];
                return s;
            };
            var pb = new ParamBox(100);
        "#}),
        TestAction::assert_eq("pb.def0()", JsValue::new(125)),
        TestAction::assert_eq("pb.def0(3)", JsValue::new(111)),
        TestAction::assert_eq("pb.def0(3, 4)", JsValue::new(107)),
        TestAction::assert_eq("pb.rest(1, 2)", JsValue::new(103)),
        TestAction::assert_eq("pb.rest(5)", JsValue::new(105)),
        // 4. Direct `eval` inside callee and `eval` introducing lexical/var bindings.
        TestAction::run(indoc! {r#"
            var EVAL_CONST = 5;
            function EvalBox(v) { this.v = v; }
            EvalBox.prototype.withEval = function (x) {
                var local = x + 1;
                return eval("local + this.v");
            };
            EvalBox.prototype.checkConst = function () {
                if (this.v == EVAL_CONST) return "hit";
                return "miss";
            };
            var eb = new EvalBox(5);
        "#}),
        TestAction::assert_eq("eb.withEval(10)", JsValue::new(16)),
        TestAction::assert_eq("eb.checkConst()", js_str!("hit")),
        TestAction::assert_eq("eb.checkConst()", js_str!("hit")),
        TestAction::run("EVAL_CONST = 99;"),
        TestAction::assert_eq("eb.checkConst()", js_str!("miss")),
        // 5. Stack traces & Error.stack preserve ALL frames across tail-return chains + try/finally.
        TestAction::run(indoc! {r#"
            function ChainNode(next) { this.next = next; }
            ChainNode.prototype.step5 = function step5() { throw new Error("boom"); };
            ChainNode.prototype.step4 = function step4() { return this.next.step5(); };
            ChainNode.prototype.step3 = function step3() { return this.next.step4(); };
            ChainNode.prototype.step2 = function step2() { return this.next.step3(); };
            ChainNode.prototype.step1 = function step1() { return this.next.step2(); };
            var n5 = new ChainNode(null);
            var n4 = new ChainNode(n5);
            var n3 = new ChainNode(n4);
            var n2 = new ChainNode(n3);
            var n1 = new ChainNode(n2);
            var stackStr = "";
            try {
                n1.step1();
            } catch (e) {
                stackStr = String(e.stack);
            }
            var finallyRan = 0;
            ChainNode.prototype.okLeaf = function (v) { return v + 1; };
            ChainNode.prototype.withFinally = function (v) {
                try {
                    return this.next.okLeaf(v);
                } finally {
                    finallyRan++;
                }
            };
            function PrimCtor(x) { this.x = x; return 42; }
            function ObjCtor(x) { this.x = x; return { y: x * 2 }; }
        "#}),
        TestAction::assert_eq("stackStr.includes('step5')", true),
        TestAction::assert_eq("stackStr.includes('step4')", true),
        TestAction::assert_eq("stackStr.includes('step3')", true),
        TestAction::assert_eq("stackStr.includes('step2')", true),
        TestAction::assert_eq("stackStr.includes('step1')", true),
        TestAction::assert_eq("n4.withFinally(41)", JsValue::new(42)),
        TestAction::assert_eq("finallyRan", JsValue::new(1)),
        TestAction::assert_eq("(new PrimCtor(9)).x", JsValue::new(9)),
        TestAction::assert_eq("(new ObjCtor(9)).y", JsValue::new(18)),
        // 6. New opcodes & leaf fast paths edge cases:
        //    GetThisProperty2, JumpIfThisProp{Not,}LooseNull, JumpIfThisPropNotLooseEqGlobal,
        //    UpdateThisPropI8, Call*Take + exception handler, CopyThisMethodPropToThisMethodProp,
        //    SetThisMethodPropArg0, SelectArgByThisMethod2, CallThisProp0ReturnThisProp,
        //    IncThisPropCallThisProp0ReturnThisProp2, PushMethodByName eval order.
        TestAction::run(indoc! {r#"
            var CMP_G = 1;
            var MASK_A = 4;
            var MASK_B = 2;
            var Dir = { FWD: 1, REV: -1 };
            function EdgeHost() {
                this.n = 0;
                this.flag = 0;
                this.cur = null;
                this.v1 = { val: 10, link: { val: 20 } };
                this.v2 = { val: 30, link: null };
                this.dir = Dir.FWD;
            }
            EdgeHost.prototype.get2 = function () { return this.v1.val; };
            EdgeHost.prototype.isNullCur = function () { return this.cur == null ? 1 : 0; };
            EdgeHost.prototype.isNotNullCur = function () { return this.cur != null ? 1 : 0; };
            EdgeHost.prototype.eqGlobal = function () { return this.n == CMP_G ? "eq" : "ne"; };
            EdgeHost.prototype.incN = function () { this.n++; };
            EdgeHost.prototype.decN = function () { this.n--; };
            EdgeHost.prototype.mark = function () { this.flag = this.flag | MASK_A; };
            EdgeHost.prototype.suspend = function () { this.cur.mark(); return this.cur; };
            EdgeHost.prototype.hold = function () { this.n++; this.cur.mark(); return this.cur.v1; };
            EdgeHost.prototype.input = function () { return (this.dir == Dir.FWD) ? this.v1 : this.v2; };
            EdgeHost.prototype.output = function () { return (this.dir == Dir.FWD) ? this.v2 : this.v1; };
            EdgeHost.prototype.copyVal = function () { this.output().val = this.input().val; };
            EdgeHost.prototype.setIn = function (x) { this.input().val = x; };

            var eh = new EdgeHost();
            var ehChild = new EdgeHost();
            eh.cur = ehChild;
            // Warm up all fast paths
            for (var i = 0; i < 3; i++) {
                eh.get2();
                eh.isNullCur();
                eh.isNotNullCur();
                eh.eqGlobal();
                eh.incN();
                eh.decN();
                eh.copyVal();
                eh.setIn(10);
                eh.suspend();
                eh.hold();
            }
            // Test i32::MAX overflow on UpdateThisPropI8 and IncThisPropCallThisProp0ReturnThisProp2
            eh.n = 2147483647;
            eh.incN();
            var afterMaxInc = eh.n;
            eh.n = 2147483647;
            var holdRet = eh.hold();
            var afterHoldMax = eh.n;
            // Test BigInt on UpdateThisPropI8
            eh.n = 1n;
            eh.incN();
            var afterBigInc = eh.n === 2n;
            // Test loose equality coercion (`1 == "1"`, `0 == false`, `null == undefined`)
            eh.n = "1";
            var looseStr = eh.eqGlobal();
            eh.cur = 0;
            var zeroNotNull = eh.isNotNullCur();
            eh.cur = undefined;
            var undefIsNull = eh.isNullCur();
            // Test GetThisProperty2 with getter + null throw
            var getterCalls = 0;
            var ehGetter = new EdgeHost();
            Object.defineProperty(ehGetter, "v1", {
                get: function () { getterCalls++; return { val: 555 }; }
            });
            var getterVal = ehGetter.get2();
            // Test SelectArgByThisMethod2
            var S = {};
            S.weaker = function (a, b) { return a.w > b.w; };
            S.pick = function (a, b) { return this.weaker(a, b) ? a : b; };
            var sa = { w: 2 }, sb = { w: 5 };
            for (var j = 0; j < 3; j++) S.pick(sa, sb);
            var picked = S.pick(sa, sb) === sb;
            S.weaker = function (a, b) { return a.w < b.w; };
            var pickedMut = S.pick(sa, sb) === sa;
            // Test Call*Take + exception handler reading arg0 in catch
            function takeThrowTest() {
                var arg = { k: 88 };
                var bad = { m: function () { throw new Error("fail"); } };
                try {
                    bad.m(arg);
                } catch (e) {
                    return arg.k;
                }
                return -1;
            }
            // Test PushMethodByName eval order: null receiver throws before arg getter runs
            var evalOrderSideEffect = 0;
            var evalHost = {};
            Object.defineProperty(evalHost, "prop", {
                get: function () { evalOrderSideEffect++; return 1; }
            });
            evalHost.run = function (t) {
                return t.foo(this.prop);
            };
            var evalOrderThrew = false;
            try {
                evalHost.run(null);
            } catch (e) {
                evalOrderThrew = e instanceof TypeError;
            }
        "#}),
        TestAction::assert_eq("afterMaxInc", JsValue::new(2_147_483_648.0_f64)),
        TestAction::assert_eq("afterHoldMax", JsValue::new(2_147_483_648.0_f64)),
        TestAction::assert_eq("holdRet.val", JsValue::new(10)),
        TestAction::assert_eq("afterBigInc", true),
        TestAction::assert_eq("looseStr", js_str!("eq")),
        TestAction::assert_eq("zeroNotNull", JsValue::new(1)),
        TestAction::assert_eq("undefIsNull", JsValue::new(1)),
        TestAction::assert_eq("getterVal", JsValue::new(555)),
        TestAction::assert_eq("getterCalls", JsValue::new(1)),
        TestAction::assert_eq("picked", true),
        TestAction::assert_eq("pickedMut", true),
        TestAction::assert_eq("takeThrowTest()", JsValue::new(88)),
        TestAction::assert_eq("evalOrderThrew", true),
        TestAction::assert_eq("evalOrderSideEffect", JsValue::new(0)),
    ]);
}

#[test]
fn prop_key_cache_no_aba_on_temporary_strings_and_holey_array_iter() {
    run_test_actions([
        // 1. Freshly allocated temporary string keys must never ABA-collide in `prop_key_cache`.
        TestAction::run(indoc! {r#"
            const colors = { __r: 102, __g: 51, __b: 153 };
            const rules = {
                style: "Style",
                media: "Media",
                supports: "Supports",
                "counter-style": "CounterStyle",
                keyframes: "Keyframes",
            };
            let abaOk = true;
            for (let iter = 0; iter < 50; iter++) {
                const rgb = ["r", "g", "b"].map((ch) => colors["__" + ch]).join(",");
                if (rgb !== "102,51,153") abaOk = false;
                const got = ["style", "media", "supports", "counter-style", "keyframes"]
                    .map((k) => rules[(k + "_x").slice(0, -2)])
                    .join("|");
                if (got !== "Style|Media|Supports|CounterStyle|Keyframes") abaOk = false;
            }
        "#}),
        TestAction::assert_eq("abaOk", true),
        // 2. Holey arrays preserve non-hole values in `Array.from` and `for..of`.
        TestAction::run(indoc! {r#"
            const holey = [0, "foo", , Infinity];
            const fromRes = Array.from(holey);
            const forOfRes = [];
            for (const v of holey) forOfRes.push(v);
        "#}),
        TestAction::assert_eq("fromRes.length", JsValue::new(4)),
        TestAction::assert_eq("fromRes[0]", JsValue::new(0)),
        TestAction::assert_eq("fromRes[1]", js_str!("foo")),
        TestAction::assert_eq("fromRes[2] === undefined", true),
        TestAction::assert_eq("fromRes[3] === Infinity", true),
        TestAction::assert_eq("forOfRes.length", JsValue::new(4)),
        TestAction::assert_eq("forOfRes[0]", JsValue::new(0)),
        TestAction::assert_eq("forOfRes[1]", js_str!("foo")),
        TestAction::assert_eq("forOfRes[2] === undefined", true),
        TestAction::assert_eq("forOfRes[3] === Infinity", true),
    ]);
}

#[test]
fn fast_method_ic_generator_and_async_direct_ret() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            // Own-property generator called repeatedly inside a `yield*` loop (ARES-6 Basic pattern).
            const Ops = {};
            Ops.Emit = function* (state) {
                yield state.prefix + this.val;
            };
            Ops.Bump = function* (state) {
                state.count += this.delta;
            };
            function* runProgram(stmts, state) {
                for (let i = 0; i < stmts.length; i++) {
                    const s = stmts[i];
                    if (s == null || s.process == null) continue;
                    yield* s.process(state);
                }
            }
            const stmts = [
                { process: Ops.Bump, delta: 1 },
                { process: Ops.Emit, val: 10 },
                { process: Ops.Bump, delta: 2 },
                { process: Ops.Emit, val: 20 },
                { process: Ops.Bump, delta: 3 },
                { process: Ops.Emit, val: 30 },
            ];
            const state = { prefix: "v:", count: 0 };
            const out = [...runProgram(stmts, state)].join(",");

            // Prototype generator method called repeatedly via CallMethod0/CallMethod1.
            class ProtoGen {
                *gen0() { yield 1; yield 2; }
                *gen1(x) { yield x; yield x + 1; }
            }
            const pg = new ProtoGen();
            let protoSum = 0;
            for (let i = 0; i < 6; i++) {
                pg.gen0(); // discarded return
                for (const v of pg.gen0()) protoSum += v;
                for (const v of pg.gen1(i)) protoSum += v;
            }

            // Own-property and prototype async methods called repeatedly via CallMethod1.
            const asyncObj = {
                async f(x) { return await Promise.resolve(x * 2); }
            };
            class ProtoAsync {
                async g(x) { return await Promise.resolve(x + 10); }
            }
            const pa = new ProtoAsync();
            let asyncSum = 0;
            for (let i = 0; i < 6; i++) {
                asyncObj.f(i).then((v) => { asyncSum += v; });
                pa.g(i).then((v) => { asyncSum += v; });
            }
        "#}),
        TestAction::inspect_context(|ctx| {
            ctx.run_jobs().unwrap();
        }),
        TestAction::assert_eq("out", js_str!("v:10,v:20,v:30")),
        TestAction::assert_eq("state.count", JsValue::new(6)),
        TestAction::assert_eq("protoSum", JsValue::new(54)),
        TestAction::assert_eq("asyncSum", JsValue::new(105)),
    ]);
}

#[test]
fn prop_arith_and_fast_math_f64_deopts_preserve_semantics() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function Body(x, y, z, vx, vy, vz, mass) {
                this.x = x; this.y = y; this.z = z;
                this.vx = vx; this.vy = vy; this.vz = vz;
                this.mass = mass;
            }
            function stepPair(a, b, dt) {
                var dx = a.x - b.x;
                var dy = a.y - b.y;
                var dz = a.z - b.z;
                var dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
                var mag = dt / (dist * dist * dist);
                a.vx -= dx * b.mass * mag;
                a.vy -= dy * b.mass * mag;
                a.vz -= dz * b.mass * mag;
                b.vx += dx * a.mass * mag;
                b.vy += dy * a.mass * mag;
                b.vz += dz * a.mass * mag;
                a.x += dt * a.vx;
                return dist;
            }
            var b1 = new Body(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0);
            var b2 = new Body(3.0, 4.0, 0.0, 1.0, -1.0, 0.5, 4.0);
            var d0 = stepPair(b1, b2, 0.1);
            var d1 = stepPair(b1, b2, 0.1);
            var warmOk = d0 === 5 && d1 > 0 && Number.isFinite(b1.x) && Number.isFinite(b2.vx);

            // Aliasing `obj1 === obj2` (`body.x += dt * body.vx`) and self-referencing diff
            var selfBody = new Body(1.5, 2.5, 3.5, 0.5, 1.5, -0.5, 1.0);
            function advanceSelf(body, dt) {
                body.x += dt * body.vx;
                body.y += dt * body.vy;
                body.z += dt * body.vz;
            }
            for (var i = 0; i < 4; i++) advanceSelf(selfBody, 2.0);
            var aliasOk = selfBody.x === 5.5 && selfBody.y === 14.5 && selfBody.z === -0.5;

            // Getter/setter deopts & evaluation order on PropArith compound assign
            var order = [];
            function runCompound(o1, o2, scale, factor) {
                o1.v -= scale * o2.m * factor;
            }
            var plain1 = { v: 10.5 }, plain2 = { m: 2.0 };
            runCompound(plain1, plain2, 1.5, 2.0); // 10.5 - 6 = 4.5
            runCompound(plain1, plain2, 1.5, 2.0); // 4.5 - 6 = -1.5
            var accObj1 = {
                _v: 20,
                get v() { order.push("get1"); return this._v; },
                set v(x) { order.push("set1:" + x); this._v = x; }
            };
            var accObj2 = {
                get m() { order.push("get2"); return 3; }
            };
            runCompound(accObj1, accObj2, { valueOf() { order.push("valA"); return 2; } }, { valueOf() { order.push("valB"); return 4; } });
            var orderOk = plain1.v === -1.5 && accObj1._v === -4
                && order.join(",") === "get1,get2,valA,valB,set1:-4";

            // Non-writable strict-mode throw and sloppy-mode ignore on PropArith compound write
            function strictCompound(o, a) {
                "use strict";
                o.x += a;
            }
            function sloppyCompound(o, a) {
                o.x += a;
            }
            var mutObj = { x: 1.5 };
            strictCompound(mutObj, 2.5);
            strictCompound(mutObj, 1.0);
            var roObj = {};
            Object.defineProperty(roObj, "x", { value: 5.0, writable: false });
            var strictThrew = false;
            try { strictCompound(roObj, 1.0); } catch (e) { strictThrew = e instanceof TypeError; }
            sloppyCompound(roObj, 1.0);

            // Inherited prototype data property compound write must shadow on child, not mutate prototype
            var shadowProto = { p: 10.0 };
            var shadowChild = Object.create(shadowProto);
            sloppyCompound(shadowChild, 0.0);
            function incP(o, d) { o.p += d; }
            incP(shadowChild, 3.0);
            var shadowOk = shadowProto.p === 10.0 && shadowChild.p === 13.0
                && Object.prototype.hasOwnProperty.call(shadowChild, "p");

            // Array.length += 1 must keep exotic Array length semantics (excluded from PropArith)
            var arrLen = [1, 2, 3];
            function bumpLen(a, d) { a.length += d; }
            bumpLen(arrLen, 2);
            bumpLen(arrLen, -4);
            var arrLenOk = arrLen.length === 1 && arrLen[0] === 1 && !(1 in arrLen);

            // Prototype object mutation invalidates child IC
            var protoBase = { k: 10.0 };
            var child = Object.create(protoBase);
            function readChild(c) { return c.k; }
            function addProto(p, d) { p.k += d; }
            var beforeProto = readChild(child) + readChild(child);
            addProto(protoBase, 5.5);
            addProto(protoBase, 4.5);
            var afterProto = readChild(child);
            var protoInvalidOk = beforeProto === 20 && afterProto === 20;

            // `this.prop[idx]` with dense array, holey array + proto fallthrough, string, ReturnThisPropAt
            function Holder(items) { this.items = items; }
            Holder.prototype.at = function (i) { return this.items[i]; };
            Holder.prototype.getAt = function (i) { var r = this.items[i]; return r; };
            var hDense = new Holder([10, 20, 30]);
            var hHoley = new Holder([1, , 3]);
            var hStr = new Holder("abc");
            Object.defineProperty(Array.prototype, "1", { value: 99, configurable: true });
            var holeVal = hHoley.getAt(1);
            delete Array.prototype[1];
            var thisPropByValOk = hDense.at(2) === 30 && hDense.at(2) === 30
                && hDense.getAt(1) === 20 && holeVal === 99 && hHoley.getAt(1) === undefined
                && hStr.getAt(1) === "b";

            // Math.sqrt(x*x + y*y + z*z) and unary Math.* fast path + deopts (overwrite, valueOf, shadow)
            function norm3(dx, dy, dz) { return Math.sqrt(dx * dx + dy * dy + dz * dz); }
            function unaryAbs(x) { return Math.abs(x); }
            var n1 = norm3(3.0, 4.0, 0.0);
            var n2 = norm3(1.0, 2.0, 2.0);
            var aNeg0 = Object.is(unaryAbs(-0.0), 0.0) && Object.is(Math.sqrt(-0.0), -0.0);
            // valueOf mutating Math.sqrt must still call the ORIGINAL Math.sqrt captured before args!
            var origSqrt = Math.sqrt;
            var customCalled = 0;
            var evilX = { valueOf() { Math.sqrt = function () { customCalled++; return -999; }; return 3; } };
            var evilRes = norm3(evilX, 4, 0);
            var afterMutRes = norm3(3.0, 4.0, 0.0);
            Math.sqrt = origSqrt;
            var mathDeoptOk = n1 === 5 && n2 === 3 && aNeg0 && evilRes === 5 && afterMutRes === -999 && customCalled === 1;

            // AddMul / SubMul with i32 overflow, f64, and -0.0
            function fmaAdd(acc, a, b) { return acc + a * b; }
            function fmaSub(acc, a, b) { return acc - a * b; }
            var fmaOk = fmaAdd(1.5, 2.0, 3.0) === 7.5
                && fmaSub(10.5, 2.0, 3.0) === 4.5
                && fmaAdd(2147483647, 1, 1) === 2147483648
                && fmaSub(-2147483648, 1, 1) === -2147483649
                && Object.is(fmaAdd(-0.0, 0.0, -0.0), -0.0);
        "#}),
        TestAction::assert_eq("warmOk", true),
        TestAction::assert_eq("aliasOk", true),
        TestAction::assert_eq("orderOk", true),
        TestAction::assert_eq("strictThrew", true),
        TestAction::assert_eq("shadowOk", true),
        TestAction::assert_eq("mutObj.x", JsValue::new(5.0)),
        TestAction::assert_eq("roObj.x", JsValue::new(5.0)),
        TestAction::assert_eq("arrLenOk", true),
        TestAction::assert_eq("protoInvalidOk", true),
        TestAction::assert_eq("thisPropByValOk", true),
        TestAction::assert_eq("mathDeoptOk", true),
        TestAction::assert_eq("fmaOk", true),
    ]);
}

#[test]
fn typed_array_fast_path_and_numeric_loop_preserve_semantics() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            // 1. All 9 standard numeric TypedArray element types (direct VM fast path + NumericLoop)
            var types = [
                [Int8Array, [-128, -1, 0, 127, 200], [-128, -1, 0, 127, -56]],
                [Uint8Array, [0, 1, 255, 256, -1], [0, 1, 255, 0, 255]],
                [Uint8ClampedArray, [-5, 0, 0.5, 1.5, 2.5, 3.5, 254.6, 300, NaN], [0, 0, 0, 2, 2, 4, 255, 255, 0]],
                [Int16Array, [-32768, -1, 0, 32767, 40000], [-32768, -1, 0, 32767, -25536]],
                [Uint16Array, [0, 1, 65535, 65536, -1], [0, 1, 65535, 0, 65535]],
                [Int32Array, [-2147483648, -1, 0, 2147483647, 0x100000001], [-2147483648, -1, 0, 2147483647, 1]],
                [Uint32Array, [0, 1, 0x7fffffff, 0x80000000, 0xffffffff, -1], [0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0xffffffff]],
                [Float32Array, [0, -0, 1.5, -3.25, 0.1, Infinity, -Infinity], [0, -0, 1.5, -3.25, Math.fround(0.1), Infinity, -Infinity]],
                [Float64Array, [0, -0, 1.5, -3.25, 0.1, Infinity, -Infinity], [0, -0, 1.5, -3.25, 0.1, Infinity, -Infinity]],
            ];
            var allTypesOk = true;
            function copyLoop(s, d, n) {
                for (var i = 0; i < n; i++) d[i] = s[i];
            }
            for (var t = 0; t < types.length; t++) {
                var Ctor = types[t][0], inputs = types[t][1], expected = types[t][2];
                var ta = new Ctor(inputs.length);
                for (var i = 0; i < inputs.length; i++) ta[i] = inputs[i];
                for (var i = 0; i < expected.length; i++) {
                    if (!Object.is(ta[i], expected[i])) allTypesOk = false;
                }
                var dst = new Ctor(inputs.length);
                copyLoop(ta, dst, inputs.length);
                for (var i = 0; i < expected.length; i++) {
                    if (!Object.is(dst[i], expected[i])) allTypesOk = false;
                }
                if (ta[inputs.length] !== undefined || ta[-1] !== undefined) allTypesOk = false;
                ta[inputs.length] = 42;
                ta[-1] = 42;
                (function () { "use strict"; ta[inputs.length] = 99; ta[-1] = 99; })();
                if (ta[inputs.length] !== undefined || ta[-1] !== undefined) allTypesOk = false;
            }

            // 2. Detached buffer & length-tracking resizable ArrayBuffer views
            var dab = new ArrayBuffer(16);
            var df32 = new Float32Array(dab);
            df32[0] = 1.5;
            dab.transfer();
            var detachedOk = df32[0] === undefined;
            df32[0] = 9.0;
            detachedOk = detachedOk && df32[0] === undefined;

            var rab = new ArrayBuffer(16, { maxByteLength: 64 });
            var rview = new Float32Array(rab);
            for (var i = 0; i < 4; i++) rview[i] = i + 1;
            rab.resize(32);
            for (var i = 0; i < 8; i++) rview[i] = i * 2 + 1;
            var rabGrown = rview.length === 8 && rview[7] === 15;
            rab.resize(8);
            rview[2] = 99;
            var rabOk = rabGrown && rview.length === 2 && rview[1] === 3 && rview[2] === undefined;

            // 3. Immutable ArrayBuffer: reads succeed, strict writes throw TypeError
            var immOk = true;
            if (typeof ArrayBuffer.prototype.transferToImmutable === "function") {
                var iab = new ArrayBuffer(16);
                new Float32Array(iab).set([3.5, 4.5, 5.5, 6.5]);
                var if32 = new Float32Array(iab.transferToImmutable());
                var immSum = 0;
                for (var i = 0; i < 4; i++) immSum += if32[i];
                var threw = false;
                try {
                    (function () {
                        "use strict";
                        for (var i = 0; i < 4; i++) if32[i] = 99;
                    })();
                } catch (e) { threw = e instanceof TypeError; }
                immOk = immSum === 20 && threw && if32[0] === 3.5 && if32[3] === 6.5;
            }

            // 4. Aliasing views, high-bit Uint32 unpack, Dot4 + StoreTa4 + AddShlImm + OOB bailout
            var sharedAb = new ArrayBuffer(40);
            var viewA = new Float32Array(sharedAb, 0, 8);
            var viewB = new Float32Array(sharedAb, 4, 8);
            for (var i = 0; i < 8; i++) viewA[i] = i + 1;
            for (var i = 0; i < 7; i++) viewB[i] = viewA[i] * 2;
            var aliasOk = viewA[1] === 2 && viewA[2] === 4 && viewA[7] === 128;

            var u32 = new Uint32Array([0x80000001, 0xffffffff, 0xfedcba98, 0x12345678]);
            var rA = new Float32Array(16), outU32 = new Uint32Array(4);
            var c0 = 0.5, c1 = 0.25, c2 = 0.125, c3 = 0.125;
            var pr = 1.0, pg = 2.0, pb = 3.0, pa = 4.0;
            var or1 = 0.5, og1 = 0.5, ob1 = 0.5, oa1 = 0.5;
            var or2 = 0.25, og2 = 0.25, ob2 = 0.25, oa2 = 0.25;
            var li = 0;
            for (var i = 0; i < 4; i++) {
                var px = u32[i];
                var sr = px & 0xff, sg = (px >> 8) & 0xff, sb = (px >> 16) & 0xff, sa = (px >> 24) & 0xff;
                var nr = sr * c0 + pr * c1 + or1 * c2 + or2 * c3;
                var ng = sg * c0 + pg * c1 + og1 * c2 + og2 * c3;
                var nb = sb * c0 + pb * c1 + ob1 * c2 + ob2 * c3;
                var na = sa * c0 + pa * c1 + oa1 * c2 + oa2 * c3;
                or2 = or1; og2 = og1; ob2 = ob1; oa2 = oa1;
                or1 = nr; og1 = ng; ob1 = nb; oa1 = na;
                pr = sr; pg = sg; pb = sb; pa = sa;
                rA[li] = or1; rA[li + 1] = og1; rA[li + 2] = ob1; rA[li + 3] = oa1;
                outU32[i] = ((rA[li] + 0) << 0) + ((rA[li + 1] + 0) << 8) + ((rA[li + 2] + 0) << 16) + ((rA[li + 3] + 0) << 24);
                li += 4;
            }
            var kernelOk = li === 16 && rA[3] === 65.09375 && outU32[0] !== 0;

            // OOB bailout in branchless NumericLoop returns NaN (undefined + number)
            function sumTA(a, n) {
                var s = 0;
                for (var i = 0; i < n; i++) s = s + a[i];
                return s;
            }
            var small = new Float32Array([10, 20, 30]);
            var bailOk = sumTA(small, 3) === 60 && Number.isNaN(sumTA(small, 4)) && sumTA([1, 2, 3], 3) === 6;

            // Mixed i32/f64 AddMul / SubMul
            function mAdd(acc, a, b) { return acc + a * b; }
            function mSub(acc, a, b) { return acc - a * b; }
            var mixOk = mAdd(1.5, 3, 2.5) === 9.0
                && mAdd(1, 3, 2.5) === 8.5
                && mSub(10.5, 3, 2.5) === 3.0
                && Object.is(mAdd(-0.0, 0, -1), -0.0);
        "#}),
        TestAction::assert_eq("allTypesOk", true),
        TestAction::assert_eq("detachedOk", true),
        TestAction::assert_eq("rabOk", true),
        TestAction::assert_eq("immOk", true),
        TestAction::assert_eq("aliasOk", true),
        TestAction::assert_eq("kernelOk", true),
        TestAction::assert_eq("bailOk", true),
        TestAction::assert_eq("mixOk", true),
    ]);
}

#[test]
fn collection_loop_branch_affine_filter_push_and_fused_method_leaf_semantics() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            globalThis.__DbDir = { NONE: 0, FORWARD: 1, BACKWARD: -1 };
            function OC() { this.elms = new Array(); }
            OC.prototype.size = function () { return this.elms.length; };
            OC.prototype.at = function (i) { return this.elms[i]; };
            OC.prototype.add = function (x) { this.elms.push(x); };
            OC.prototype.pop = function () { return this.elms.pop(); };

            function Plan() { this.v = new OC(); }
            Plan.prototype.size = function () { return this.v.size(); };
            Plan.prototype.constraintAt = function (i) { return this.v.at(i); };
            Plan.prototype.execute = function () {
                for (var i = 0; i < this.size(); i++) {
                    var c = this.constraintAt(i);
                    c.execute();
                }
                return i;
            };

            function Eq(v1, v2, d) { this.v1 = v1; this.v2 = v2; this.direction = d; }
            Eq.prototype.input = function () { return (this.direction == __DbDir.FORWARD) ? this.v1 : this.v2; };
            Eq.prototype.output = function () { return (this.direction == __DbDir.FORWARD) ? this.v2 : this.v1; };
            Eq.prototype.execute = function () { this.output().value = this.input().value; };
            Eq.prototype.isSatisfied = function () { return this.direction != __DbDir.NONE; };

            function Sc(v1, sc, off, v2, d) {
                this.v1 = v1; this.scale = sc; this.offset = off; this.v2 = v2; this.direction = d;
            }
            Sc.prototype.execute = function () {
                if (this.direction == __DbDir.FORWARD) {
                    this.v2.value = this.v1.value * this.scale.value + this.offset.value;
                } else {
                    this.v1.value = (this.v2.value - this.offset.value) / this.scale.value;
                }
            };
            Sc.prototype.isSatisfied = function () { return this.direction != __DbDir.NONE; };

            function Noop() {}
            Noop.prototype.execute = function () {};

            // 1. CollectionMethodLoop + BranchThisPropAffine + CopyThisMethodPropToThisMethodProp
            var vars = [];
            for (var k = 0; k < 12; k++) vars.push({ value: k === 0 ? 3 : 0 });
            var scale = { value: 2 }, offset = { value: 5 };
            var plan = new Plan();
            plan.v.add(new Noop());
            plan.v.add(new Sc(vars[0], scale, offset, vars[1], 1));
            for (var k = 1; k < 10; k++) plan.v.add(new Eq(vars[k], vars[k + 1], 1));
            var lastI = 0;
            for (var r = 0; r < 6; r++) lastI = plan.execute();
            var loopOk = vars[10].value === 11 && lastI === 11;

            // Backward BranchThisPropAffine + IEEE-754 non-FMA + -0.0 + valueOf deopt
            var scB = new Sc({ value: 0 }, { value: 10 }, { value: 5 }, { value: 45 }, -1);
            for (var r2 = 0; r2 < 4; r2++) scB.execute();
            var eps = Math.pow(2, -52);
            var nfOut = { value: 99 };
            new Sc({ value: 1 + eps }, { value: 1 + eps }, { value: -(1 + 2 * eps) }, nfOut, 1).execute();
            var negOut = { value: 1 };
            new Sc({ value: -0 }, { value: 1 }, { value: -0 }, negOut, 1).execute();
            var voHits = 0, voOut = { value: 0 };
            new Sc({ value: { valueOf: function () { voHits++; return 7; } } }, { value: 3 }, { value: 2 }, voOut, 1).execute();
            var affineOk = scB.v1.value === 4 && nfOut.value === 0 && Object.is(negOut.value, -0) && voHits === 1 && voOut.value === 23;

            // 2. FilterObjCollectionPush (normal, empty+null dst, >16 elems, frozen dst)
            function Planner() {}
            Planner.prototype.addCons = function (v, coll) {
                var det = v.determinedBy;
                var cc = v.constraints;
                for (var i = 0; i < cc.size(); i++) {
                    var c = cc.at(i);
                    if (c != det && c.isSatisfied()) coll.add(c);
                }
            };
            var pl = new Planner();
            var e1 = new Eq(vars[0], vars[1], 1), e2 = new Eq(vars[1], vars[2], 0), e3 = new Eq(vars[2], vars[3], 1);
            var vNode = { determinedBy: e1, constraints: new OC() };
            vNode.constraints.add(e1); vNode.constraints.add(e2); vNode.constraints.add(e3);
            var fOut = new OC();
            for (var f = 0; f < 6; f++) { fOut = new OC(); pl.addCons(vNode, fOut); }
            pl.addCons({ determinedBy: null, constraints: new OC() }, null);
            var frozenOut = new OC();
            Object.freeze(frozenOut.elms);
            var frozenErr = false;
            try { pl.addCons(vNode, frozenOut); } catch (e) { frozenErr = e instanceof TypeError; }
            var filterOk = fOut.size() === 1 && fOut.at(0) === e3 && frozenErr;

            // 3. Fused PushMethodByName 2-arg property-read leaf dispatch + override + getter order
            function Str(v) { this.strengthValue = v; }
            Str.stronger = function (a, b) { return a.strengthValue < b.strengthValue; };
            Str.weaker = function (a, b) { return a.strengthValue > b.strengthValue; };
            Str.weakestOf = function (a, b) { return this.weaker(a, b) ? a : b; };
            var s0 = new Str(0), s3 = new Str(3), s6 = new Str(6);
            function Cmp(st, v1, v2) { this.strength = st; this.v1 = v1; this.v2 = v2; }
            Cmp.prototype.run = function (ihn) {
                return [
                    Str.stronger(this.strength, this.v2.walkStrength),
                    Str.weaker(this.v1.walkStrength, this.v2.walkStrength),
                    Str.weakestOf(this.strength, ihn.walkStrength),
                ];
            };
            var cmp = new Cmp(s3, { walkStrength: s6 }, { walkStrength: s0 });
            var cr;
            for (var ci = 0; ci < 6; ci++) cr = cmp.run({ walkStrength: s6 });
            Str.stronger = function () { return "patched"; };
            var cr2 = cmp.run({ walkStrength: s6 });
            var fusedOk = cr[0] === false && cr[1] === true && cr[2] === s6 && cr2[0] === "patched";

            // 4. LeafCtorArg::NewEmptyArray, has_transitions proto setter, Function.prototype.call, Array.prototype.push override
            var oc1 = new OC(), oc2 = new OC();
            var OrigArr = globalThis.Array;
            globalThis.Array = function () { return { custom: 1 }; };
            var oc3 = new OC();
            globalThis.Array = OrigArr;
            var setterHit = 0;
            var pObj = {};
            Object.defineProperty(pObj, "k", { set: function (v) { setterHit = v; } });
            function setK(o, v) { o.k = v; }
            for (var si = 0; si < 6; si++) setK({}, si);
            var sub = Object.create(pObj);
            setK(sub, 77);
            function addBase(x) { return this.b + x; }
            var callSum = 0;
            for (var ki = 0; ki < 6; ki++) callSum += addBase.call({ b: 10 }, ki);
            var guardsOk = oc1.elms !== oc2.elms && oc3.elms.custom === 1 && setterHit === 77 && callSum === 75;
        "#}),
        TestAction::assert_eq("loopOk", true),
        TestAction::assert_eq("affineOk", true),
        TestAction::assert_eq("filterOk", true),
        TestAction::assert_eq("fusedOk", true),
        TestAction::assert_eq("guardsOk", true),
    ]);
}

#[test]
fn int_loop_and_string_char_code_at_fast_paths() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            var chrsz = 8;
            function safe_add(x, y) {
                return ((x & 0xffffffff) + (y & 0xffffffff)) & 0xffffffff;
            }
            function rol(num, cnt) {
                return (num << cnt) | (num >>> (32 - cnt));
            }
            function pick_k(t) {
                return (t < 20) ? 1518500249 : (t < 40) ? 1859775393 : -1894007588;
            }
            function pack_str(str) {
                var bin = Array();
                var mask = (1 << chrsz) - 1;
                for (var i = 0; i < str.length * chrsz; i += chrsz) {
                    bin[i >> 5] |= (str.charCodeAt(i / chrsz) & mask) << (32 - chrsz - i % 32);
                }
                return bin;
            }

            // 1. Flat ASCII, rope-concatenated ASCII, and UTF-16 string packing stay dense & exact
            var rope = "Two households, both alike in dignity.\n";
            for (var r = 0; r < 4; r++) rope += rope;
            var packed = pack_str(rope);
            var packedAgain = pack_str(rope);
            var ropeOk = packed.length === Math.ceil(rope.length / 4)
                && packed[0] === packedAgain[0]
                && packed[packed.length - 1] === packedAgain[packedAgain.length - 1]
                && ((packed[0] >>> 24) & 0xff) === 84; // 'T'

            // UTF-16 string with chrsz=16
            chrsz = 16;
            var u16 = "\u0102\u0304\u0506\u0708";
            var u16Packed = pack_str(u16);
            var u16Ok = u16Packed.length === 2
                && u16Packed[0] === 0x01020304
                && u16Packed[1] === 0x05060708;
            chrsz = 8;

            // 2. Branchy counted loop with nested IntExpr calls, GetByValImm, dense append, and hole bailout
            function mix_block(x) {
                var w = Array(80);
                var a = 1732584193, b = -271733879, c = -1732584194, d = 271733878;
                for (var j = 0; j < 80; j++) {
                    if (j < 16) w[j] = x[j];
                    else w[j] = rol(w[j - 3] ^ w[j - 8] ^ w[j - 14] ^ w[j - 16], 1);
                    var t = safe_add(safe_add(rol(a, 5), pick_k(j)), safe_add(d, w[j]));
                    d = c; c = rol(b, 30); b = a; a = t;
                }
                return [a, b, c, d, w[79]];
            }
            var blk = [];
            for (var k = 0; k < 16; k++) blk[k] = (k + 1) * 0x01020304;
            var m1 = mix_block(blk);
            var m2 = mix_block(blk);
            // Hole in HoleyDenseI32 bails cleanly to interpreter
            var holey = [1, 2, 3];
            holey[15] = 42;
            var mh = mix_block(holey);
            var mixOk = m1[0] === m2[0] && m1[4] === m2[4] && typeof mh[0] === "number" && !Number.isNaN(mh[0]);

            // 3. Aliased arrays (x === w) preserve exact read-after-write semantics
            function alias_shift(a, b) {
                for (var i = 1; i < 16; i++) {
                    b[i] = safe_add(a[i - 1], 1);
                }
                return b[15];
            }
            var aliased = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            var aliasOk = alias_shift(aliased, aliased) === 16;

            // 4. Direct CallMethod1 charCodeAt/charAt + String.prototype monkey-patch invalidation
            function read_chars(s) {
                var sum = 0;
                var out = "";
                for (var i = 0; i < s.length; i++) {
                    sum += s.charCodeAt(i);
                    out += s.charAt(i);
                }
                return out === s && sum > 0 && Number.isNaN(s.charCodeAt(-1)) && Number.isNaN(s.charCodeAt(s.length)) && s.charAt(s.length) === "";
            }
            var charFastOk = read_chars("abcdef") && read_chars("\u03b1\u03b2\u03b3");
            var origCharCodeAt = String.prototype.charCodeAt;
            String.prototype.charCodeAt = function () { return 42; };
            var patchOk = "abc".charCodeAt(0) === 42 && pack_str("abcd")[0] === 0x2a2a2a2a;
            String.prototype.charCodeAt = origCharCodeAt;
            var restoreOk = "A".charCodeAt(0) === 65;

            // 5. Global IntExpr callee reassignment invalidates IntLoop entry cache
            var origSafeAdd = safe_add;
            safe_add = function (x, y) { return (x - y) | 0; };
            var mSub = mix_block(blk);
            safe_add = origSafeAdd;
            var reassignOk = mSub[0] !== m1[0];
        "#}),
        TestAction::assert_eq("ropeOk", true),
        TestAction::assert_eq("u16Ok", true),
        TestAction::assert_eq("mixOk", true),
        TestAction::assert_eq("aliasOk", true),
        TestAction::assert_eq("charFastOk", true),
        TestAction::assert_eq("patchOk", true),
        TestAction::assert_eq("restoreOk", true),
        TestAction::assert_eq("reassignOk", true),
    ]);
}

#[test]
fn dense_array_closure_binding_clamp_and_branch_numeric_loops_preserve_semantics() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            // 1. Closure-captured LoopIncJumpIfLeBinding / LoopIncJumpIfLtBinding + GetName + DenseF64
            function makeGrid(w, h) {
                var width = w;
                var height = h;
                var rowSize = w + 2;
                var size = (w + 2) * (h + 2);
                function linSolve(x, x0, a, c) {
                    var invC = 1 / c;
                    for (var j = 1; j <= height; j++) {
                        var lastRow = (j - 1) * rowSize;
                        var currentRow = j * rowSize;
                        var nextRow = (j + 1) * rowSize;
                        var lastX = x[currentRow];
                        ++currentRow;
                        for (var i = 1; i <= width; i++)
                            lastX = x[currentRow] = (x0[currentRow] + a * (lastX + x[++currentRow] + x[++lastRow] + x[++nextRow])) * invC;
                    }
                }
                function advectClamp(d, d0, u, v, dt) {
                    var Wdt0 = dt * width;
                    var Hdt0 = dt * height;
                    var Wp5 = width + 0.5;
                    var Hp5 = height + 0.5;
                    for (var j = 1; j <= height; j++) {
                        var pos = j * rowSize;
                        for (var i = 1; i <= width; i++) {
                            var x = i - Wdt0 * u[++pos];
                            var y = j - Hdt0 * v[pos];
                            if (x < 0.5) x = 0.5;
                            else if (x > Wp5) x = Wp5;
                            var i0 = x | 0;
                            var i1 = i0 + 1;
                            if (y < 0.5) y = 0.5;
                            else if (y > Hp5) y = Hp5;
                            var j0 = y | 0;
                            var j1 = j0 + 1;
                            var s1 = x - i0;
                            var s0 = 1 - s1;
                            var t1 = y - j0;
                            var t0 = 1 - t1;
                            var row1 = j0 * rowSize;
                            var row2 = j1 * rowSize;
                            d[pos] = s0 * (t0 * d0[i0 + row1] + t1 * d0[i0 + row2])
                                + s1 * (t0 * d0[i1 + row1] + t1 * d0[i1 + row2]);
                        }
                    }
                }
                function addFields(x, s, dt) {
                    for (var i = 0; i < size; i++) x[i] += dt * s[i];
                }
                function resize(nw, nh) {
                    width = nw;
                    height = nh;
                    rowSize = nw + 2;
                    size = (nw + 2) * (nh + 2);
                }
                return { linSolve: linSolve, advectClamp: advectClamp, addFields: addFields, resize: resize, size: function () { return size; } };
            }

            var g = makeGrid(6, 6);
            var n = g.size();
            var xA = new Array(n), x0A = new Array(n), uA = new Array(n), vA = new Array(n), dA = new Array(n);
            for (var k = 0; k < n; k++) { xA[k] = 0; x0A[k] = 0; uA[k] = 0; vA[k] = 0; dA[k] = 0; }
            for (var k = 0; k < n; k++) {
                xA[k] = (k % 7) * 0.25;
                x0A[k] = (k % 5) * 0.5;
                uA[k] = ((k % 3) - 1) * 1.5;
                vA[k] = ((k % 4) - 2) * 0.75;
            }
            // Promote DenseI32 -> DenseF64 mid-loop in addFields and verify exact values
            var ints = new Array(n);
            for (var k = 0; k < n; k++) ints[k] = k;
            g.addFields(ints, x0A, 0.25);
            g.linSolve(xA, x0A, 1, 4);
            g.advectClamp(dA, xA, uA, vA, 0.1);
            var kernelOk = Number.isFinite(xA[10]) && Number.isFinite(dA[10]) && ints[1] === 1.125;

            // 2. Closure binding reassignment observed by subsequent calls
            g.resize(3, 3);
            var small = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            var ones = small.slice().fill(1.5);
            g.addFields(small, ones, 2.0);
            var resizeOk = small[0] === 3.0 && small[24] === 3.0;

            // 3. Aliased arrays (x === x0) preserve exact sequential read-after-write
            function aliasAdd(a, b, len) {
                for (var i = 1; i < len; i++) {
                    a[i] = b[i - 1] + 0.5;
                }
            }
            var al = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            aliasAdd(al, al, al.length);
            var aliasOk = al[0] === 1.0 && al[1] === 1.5 && al[5] === 3.5;

            // 4. Holey array + Array.prototype indexed property consultation
            function sumDenseOrHoley(arr, len) {
                var s = 0;
                for (var i = 0; i < len; i++) {
                    var v = arr[i];
                    s += v === undefined ? 0 : v;
                }
                return s;
            }
            // Warm with dense array, then call with holey array when Array.prototype[2] exists
            function sumDirect(arr, len) {
                var s = 0;
                for (var i = 0; i < len; i++) s += arr[i];
                return s;
            }
            var denseArr = [1.5, 2.5, 3.5, 4.5];
            var warmSum = sumDirect(denseArr, 4);
            var holeyArr = new Array(4);
            holeyArr[0] = 1.5;
            holeyArr[1] = 2.5;
            holeyArr[3] = 4.5;
            Object.defineProperty(Array.prototype, "2", { value: 100.5, configurable: true });
            var holeyProtoSum = sumDirect(holeyArr, 4);
            delete Array.prototype[2];
            var holeyNoProtoSum = sumDirect(holeyArr, 4);
            var holeyOk = warmSum === 12.0 && holeyProtoSum === 109.0 && Number.isNaN(holeyNoProtoSum);

            // 5. Frozen / non-writable array bails out and throws in strict mode
            function writeStrict(arr, len) {
                "use strict";
                for (var i = 0; i < len; i++) arr[i] = i + 0.5;
            }
            var mut = [0.0, 0.0, 0.0, 0.0];
            writeStrict(mut, 4);
            var frozen = Object.freeze([1.0, 2.0, 3.0, 4.0]);
            var frozenThrew = false;
            try { writeStrict(frozen, 4); } catch (e) { frozenThrew = e instanceof TypeError; }
            var frozenOk = mut[3] === 3.5 && frozenThrew && frozen[0] === 1.0;

            // 6. Clamp edge cases: NaN, -0.0, +0.0, Infinity, -Infinity
            function clampArr(arr, hi, len) {
                for (var i = 0; i < len; i++) {
                    var v = arr[i];
                    if (v < 0.5) v = 0.5;
                    else if (v > hi) v = hi;
                    arr[i] = v;
                }
            }
            var cArr = [-Infinity, -0.0, 0.25, 0.5, 2.5, 10.0, Infinity, NaN];
            clampArr(cArr, 5.5, cArr.length);
            var clampOk = cArr[0] === 0.5 && cArr[1] === 0.5 && cArr[2] === 0.5
                && cArr[3] === 0.5 && cArr[4] === 2.5 && cArr[5] === 5.5
                && cArr[6] === 5.5 && Number.isNaN(cArr[7]);

            // 7. General forward if/else branch (non-clamp) in NumericLoop
            function piecewise(arr, len) {
                var sum = 0.0;
                for (var i = 0; i < len; i++) {
                    var v = arr[i];
                    if (v < 0.0) {
                        v = -v * 2.0;
                    } else if (v <= 5.0) {
                        v = v + 1.0;
                    } else {
                        v = v * 0.5;
                    }
                    arr[i] = v;
                    sum += v;
                }
                return sum;
            }
            var pw = [-3.0, 0.0, 2.5, 10.0];
            var pwSum = piecewise(pw, 4);
            var branchOk = pw[0] === 6.0 && pw[1] === 1.0 && pw[2] === 3.5 && pw[3] === 5.0 && pwSum === 15.5;

            // 8. DenseI32 storing -0.0 bails out and preserves -0.0
            function storeNegZero(arr, val, len) {
                for (var i = 0; i < len; i++) arr[i] = val;
            }
            var nz = [1, 2, 3, 4];
            storeNegZero(nz, -0.0, 4);
            var negZeroOk = Object.is(nz[0], -0.0) && Object.is(nz[3], -0.0);
        "#}),
        TestAction::assert_eq("kernelOk", true),
        TestAction::assert_eq("resizeOk", true),
        TestAction::assert_eq("aliasOk", true),
        TestAction::assert_eq("holeyOk", true),
        TestAction::assert_eq("frozenOk", true),
        TestAction::assert_eq("clampOk", true),
        TestAction::assert_eq("branchOk", true),
        TestAction::assert_eq("negZeroOk", true),
    ]);
}

#[test]
fn flat_int_expr_and_large_int_loop_preserve_semantics() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            var chrsz = 8;
            function safe_add(x, y) {
                return ((x & 0xffffffff) + (y & 0xffffffff)) & 0xffffffff;
            }
            function bit_rol(num, cnt) {
                return (num << cnt) | (num >>> (32 - cnt));
            }
            function md5_cmn(q, a, b, x, s, t) {
                return safe_add(bit_rol(safe_add(safe_add(a, q), safe_add(x, t)), s), b);
            }
            function md5_ff(a, b, c, d, x, s, t) {
                return md5_cmn((b & c) | ((~b) & d), a, b, x, s, t);
            }
            function md5_gg(a, b, c, d, x, s, t) {
                return md5_cmn((b & d) | (c & (~d)), a, b, x, s, t);
            }
            function md5_hh(a, b, c, d, x, s, t) {
                return md5_cmn(b ^ c ^ d, a, b, x, s, t);
            }
            function md5_ii(a, b, c, d, x, s, t) {
                return md5_cmn(c ^ (b | (~d)), a, b, x, s, t);
            }

            // 1. Large unrolled IntLoop (>16 call sites, ArrLen, transitive FlatIntExpr, HoleyDenseI32 bailout)
            function unrolled_mix(x) {
                var a = 1732584193, b = -271733879, c = -1732584194, d = 271733878;
                for (var i = 0; i < x.length; i += 16) {
                    var olda = a, oldb = b, oldc = c, oldd = d;
                    a = md5_ff(a, b, c, d, x[i + 0], 7, -680876936);
                    d = md5_ff(d, a, b, c, x[i + 1], 12, -389564586);
                    c = md5_ff(c, d, a, b, x[i + 2], 17, 606105819);
                    b = md5_ff(b, c, d, a, x[i + 3], 22, -1044525330);
                    a = md5_gg(a, b, c, d, x[i + 4], 5, -165796510);
                    d = md5_gg(d, a, b, c, x[i + 5], 9, -1069501632);
                    c = md5_gg(c, d, a, b, x[i + 6], 14, 643717713);
                    b = md5_gg(b, c, d, a, x[i + 7], 20, -373897302);
                    a = md5_hh(a, b, c, d, x[i + 8], 4, -378558);
                    d = md5_hh(d, a, b, c, x[i + 9], 11, -2022574463);
                    c = md5_hh(c, d, a, b, x[i + 10], 16, 1839030562);
                    b = md5_hh(b, c, d, a, x[i + 11], 23, -35309556);
                    a = md5_ii(a, b, c, d, x[i + 12], 6, -198630844);
                    d = md5_ii(d, a, b, c, x[i + 13], 10, 1126891415);
                    c = md5_ii(c, d, a, b, x[i + 14], 15, -1416354905);
                    b = md5_ii(b, c, d, a, x[i + 15], 21, -57434055);
                    a = safe_add(a, olda);
                    b = safe_add(b, oldb);
                    c = safe_add(c, oldc);
                    d = safe_add(d, oldd);
                }
                return [a, b, c, d];
            }
            var data = [];
            for (var k = 0; k < 64; k++) data[k] = (k + 1) * 17;
            // Add a holey tail block like core_md5 padding
            data[64] = 128;
            data[78] = 2048;
            var r1 = unrolled_mix(data);
            var r2 = unrolled_mix(data);
            var loopParityOk = r1[0] === r2[0] && r1[1] === r2[1] && r1[2] === r2[2] && r1[3] === r2[3];

            // 2. Transitive callee reassignment invalidates CachedFlatIntExpr & IntLoop
            var origSafeAdd = safe_add;
            var origRol = bit_rol;
            safe_add = function (x, y) { return (x - y) | 0; };
            var rSub = unrolled_mix(data);
            var directSub = md5_ff(1, 2, 3, 4, 5, 7, 9);
            safe_add = origSafeAdd;
            bit_rol = function (n, c) { return (n ^ c) | 0; };
            var rXor = unrolled_mix(data);
            bit_rol = origRol;
            var rRestored = unrolled_mix(data);
            var reassignOk = rSub[0] !== r1[0]
                && rXor[0] !== r1[0]
                && rRestored[0] === r1[0]
                && directSub === ((((1 - ((2 & 3) | ((~2) & 4))) - (5 - 9)) << 7 | (((1 - ((2 & 3) | ((~2) & 4))) - (5 - 9)) >>> 25)) - 2);

            // 3. Arity edge cases, arguments object, and safe_add i32 boundary
            var tooFew = md5_ff(1, 2, 3);
            var tooMany = md5_ff(1, 2, 3, 4, 5, 7, -680876936, 999, 1000);
            var exact7 = md5_ff(1, 2, 3, 4, 5, 7, -680876936);
            function usesArgs(x, y) { return arguments.length + x + y; }
            var arityOk = typeof tooFew === "number"
                && tooMany === exact7
                && usesArgs(10, 20, 30) === 33
                && safe_add(0x7fffffff, 1) === -2147483648;

            // 4. Buffered ArrView append + exact sync on mid-loop bailout & ArrLen tracking
            function pack_and_bail(str, step) {
                var bin = Array();
                var mask = (1 << step) - 1;
                for (var i = 0; i < str.length * step; i += step) {
                    bin[i >> 5] |= (str.charCodeAt(i / step) & mask) << (i % 32);
                }
                return bin;
            }
            var longStr = "abcdefghijklmnopqrstuvwxyz012345".repeat(20);
            var p8 = pack_and_bail(longStr, 8);
            var p8Again = pack_and_bail(longStr, 8);
            // Force bailout mid-append via i32 overflow
            function grow_then_overflow(n) {
                var a = [];
                var v = 2147483640;
                for (var i = 0; i < n; i++) {
                    a[i] = v;
                    v = v + 2;
                }
                return a;
            }
            var ov = grow_then_overflow(16);
            var appendBailOk = p8.length === longStr.length / 4
                && p8[0] === p8Again[0]
                && p8[p8.length - 1] === p8Again[p8Again.length - 1]
                && ov.length === 16
                && ov[0] === 2147483640
                && ov[4] === 2147483648
                && ov[15] === 2147483670;

            // 5. DivExact & ModPos power-of-2 vs non-power-of-2 & non-exact bailout
            function divModMix(n, d, m) {
                var arr = [];
                for (var i = 0; i < n; i++) {
                    arr[i] = ((i * d) / d) + (i % m);
                }
                return arr;
            }
            var pow2 = divModMix(20, 8, 16);
            var nonPow2 = divModMix(20, 3, 5);
            var divModOk = pow2.length === 20 && pow2[19] === 19 + 3
                && nonPow2.length === 20 && nonPow2[19] === 19 + 4;
        "#}),
        TestAction::assert_eq("loopParityOk", true),
        TestAction::assert_eq("reassignOk", true),
        TestAction::assert_eq("arityOk", true),
        TestAction::assert_eq("appendBailOk", true),
        TestAction::assert_eq("divModOk", true),
        // 6. Global lexical declaration in a later script invalidates CachedFlatIntExpr
        TestAction::run("let safe_add_shadow_check = 1;"),
        TestAction::assert_eq("md5_ff(1, 2, 3, 4, 5, 7, -680876936) === exact7", true),
    ]);
}

#[test]
fn numeric_loop_dot4x4_pack4_proven_bounds_and_typed_array_edge_cases() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function convolve(src, out, line, coeff, width, height, hook) {
                var rgba;
                var prev_src_r, prev_src_g, prev_src_b, prev_src_a;
                var curr_src_r, curr_src_g, curr_src_b, curr_src_a;
                var curr_out_r, curr_out_g, curr_out_b, curr_out_a;
                var prev_out_r, prev_out_g, prev_out_b, prev_out_a;
                var prev_prev_out_r, prev_prev_out_g, prev_prev_out_b, prev_prev_out_a;
                var src_index, out_index, line_index, i, j;
                var coeff_a0, coeff_a1, coeff_b1, coeff_b2;

                for (i = 0; i < height; i++) {
                    if (hook) hook(i);
                    src_index = i * width;
                    out_index = i;
                    line_index = 0;

                    rgba = src[src_index];
                    prev_src_r = rgba & 0xff;
                    prev_src_g = (rgba >> 8) & 0xff;
                    prev_src_b = (rgba >> 16) & 0xff;
                    prev_src_a = (rgba >> 24) & 0xff;

                    prev_prev_out_r = prev_src_r * coeff[6];
                    prev_prev_out_g = prev_src_g * coeff[6];
                    prev_prev_out_b = prev_src_b * coeff[6];
                    prev_prev_out_a = prev_src_a * coeff[6];

                    prev_out_r = prev_prev_out_r;
                    prev_out_g = prev_prev_out_g;
                    prev_out_b = prev_prev_out_b;
                    prev_out_a = prev_prev_out_a;

                    coeff_a0 = coeff[0];
                    coeff_a1 = coeff[1];
                    coeff_b1 = coeff[4];
                    coeff_b2 = coeff[5];

                    for (j = 0; j < width; j++) {
                        rgba = src[src_index];
                        curr_src_r = rgba & 0xff;
                        curr_src_g = (rgba >> 8) & 0xff;
                        curr_src_b = (rgba >> 16) & 0xff;
                        curr_src_a = (rgba >> 24) & 0xff;

                        curr_out_r = curr_src_r * coeff_a0 + prev_src_r * coeff_a1 + prev_out_r * coeff_b1 + prev_prev_out_r * coeff_b2;
                        curr_out_g = curr_src_g * coeff_a0 + prev_src_g * coeff_a1 + prev_out_g * coeff_b1 + prev_prev_out_g * coeff_b2;
                        curr_out_b = curr_src_b * coeff_a0 + prev_src_b * coeff_a1 + prev_out_b * coeff_b1 + prev_prev_out_b * coeff_b2;
                        curr_out_a = curr_src_a * coeff_a0 + prev_src_a * coeff_a1 + prev_out_a * coeff_b1 + prev_prev_out_a * coeff_b2;

                        prev_prev_out_r = prev_out_r;
                        prev_prev_out_g = prev_out_g;
                        prev_prev_out_b = prev_out_b;
                        prev_prev_out_a = prev_out_a;

                        prev_out_r = curr_out_r;
                        prev_out_g = curr_out_g;
                        prev_out_b = curr_out_b;
                        prev_out_a = curr_out_a;

                        prev_src_r = curr_src_r;
                        prev_src_g = curr_src_g;
                        prev_src_b = curr_src_b;
                        prev_src_a = curr_src_a;

                        line[line_index] = prev_out_r;
                        line[line_index + 1] = prev_out_g;
                        line[line_index + 2] = prev_out_b;
                        line[line_index + 3] = prev_out_a;
                        line_index += 4;
                        src_index++;
                    }

                    src_index--;
                    line_index -= 4;
                    out_index += height * (width - 1);

                    rgba = src[src_index];
                    prev_src_r = rgba & 0xff;
                    prev_src_g = (rgba >> 8) & 0xff;
                    prev_src_b = (rgba >> 16) & 0xff;
                    prev_src_a = (rgba >> 24) & 0xff;

                    prev_prev_out_r = prev_src_r * coeff[7];
                    prev_prev_out_g = prev_src_g * coeff[7];
                    prev_prev_out_b = prev_src_b * coeff[7];
                    prev_prev_out_a = prev_src_a * coeff[7];

                    prev_out_r = prev_prev_out_r;
                    prev_out_g = prev_prev_out_g;
                    prev_out_b = prev_prev_out_b;
                    prev_out_a = prev_prev_out_a;

                    curr_src_r = prev_src_r;
                    curr_src_g = prev_src_g;
                    curr_src_b = prev_src_b;
                    curr_src_a = prev_src_a;

                    coeff_a0 = coeff[2];
                    coeff_a1 = coeff[3];

                    for (j = width - 1; j >= 0; j--) {
                        curr_out_r = curr_src_r * coeff_a0 + prev_src_r * coeff_a1 + prev_out_r * coeff_b1 + prev_prev_out_r * coeff_b2;
                        curr_out_g = curr_src_g * coeff_a0 + prev_src_g * coeff_a1 + prev_out_g * coeff_b1 + prev_prev_out_g * coeff_b2;
                        curr_out_b = curr_src_b * coeff_a0 + prev_src_b * coeff_a1 + prev_out_b * coeff_b1 + prev_prev_out_b * coeff_b2;
                        curr_out_a = curr_src_a * coeff_a0 + prev_src_a * coeff_a1 + prev_out_a * coeff_b1 + prev_prev_out_a * coeff_b2;

                        prev_prev_out_r = prev_out_r;
                        prev_prev_out_g = prev_out_g;
                        prev_prev_out_b = prev_out_b;
                        prev_prev_out_a = prev_out_a;

                        prev_out_r = curr_out_r;
                        prev_out_g = curr_out_g;
                        prev_out_b = curr_out_b;
                        prev_out_a = curr_out_a;

                        prev_src_r = curr_src_r;
                        prev_src_g = curr_src_g;
                        prev_src_b = curr_src_b;
                        prev_src_a = curr_src_a;

                        rgba = src[src_index];
                        curr_src_r = rgba & 0xff;
                        curr_src_g = (rgba >> 8) & 0xff;
                        curr_src_b = (rgba >> 16) & 0xff;
                        curr_src_a = (rgba >> 24) & 0xff;

                        rgba = ((line[line_index] + prev_out_r) << 0) +
                            ((line[line_index + 1] + prev_out_g) << 8) +
                            ((line[line_index + 2] + prev_out_b) << 16) +
                            ((line[line_index + 3] + prev_out_a) << 24);

                        out[out_index] = rgba;
                        src_index--;
                        line_index -= 4;
                        out_index -= height;
                    }
                }
            }

            var refBody = convolve
                .toString()
                .replace(/^function[^{]*\{/, "var noop = function () {};")
                .replace(/\}$/, "")
                .replace(/(for \(j =[^)]+\) \{)/g, "$1 noop();");
            var convolveRef = new Function("src", "out", "line", "coeff", "width", "height", "hook", refBody);

            // 1. Uint32Array 0xffffffff + high-bit pixels, exact parity with interpreter
            var W = 10, H = 6;
            var src1 = new Uint32Array(W * H);
            for (var k = 0; k < src1.length; k++) {
                src1[k] = k % 3 === 0 ? 0xffffffff : (k % 3 === 1 ? 0x80000001 : ((k * 0x01020304) >>> 0));
            }
            var coeff = new Float32Array([0.125, -0.0625, 0.25, -0.03125, 0.75, -0.1875, 0.142857, 0.5]);
            var outF = new Uint32Array(W * H), outR = new Uint32Array(W * H);
            var lineF = new Float32Array(W * 4), lineR = new Float32Array(W * 4);
            convolve(src1, outF, lineF, coeff, W, H, null);
            convolveRef(src1, outR, lineR, coeff, W, H, null);
            var parityOk = outF.every(function (v, idx) { return v === outR[idx]; });

            // 2. Float32Array store of NaN, -0, Infinity, and f32-distinct rounding (1.337)
            var specCoeff = new Float32Array([1, 0, 1, 0, 0, 0, 0, 0]);
            var specSrc = new Uint32Array([0xffffffff, 0x01020304, 0x00000000, 0x807f0100]);
            var specLine = new Float32Array(16);
            var specOut = new Uint32Array(4);
            // Drive special values through StoreTa4 / LoadTa4AddPackStore
            function storeSpecial(f32, vals, n) {
                var li = 0;
                for (var i = 0; i < n; i++) {
                    f32[li] = vals[0];
                    f32[li + 1] = vals[1];
                    f32[li + 2] = vals[2];
                    f32[li + 3] = vals[3];
                    li += 4;
                }
            }
            var f32Spec = new Float32Array(16);
            storeSpecial(f32Spec, [NaN, -0.0, Infinity, 1.337], 4);
            var f32SpecialOk = Number.isNaN(f32Spec[0])
                && Object.is(f32Spec[1], -0.0)
                && f32Spec[2] === Infinity
                && f32Spec[3] === Math.fround(1.337)
                && f32Spec[15] === Math.fround(1.337);

            // Also push NaN / Infinity / >2^31 through LoadTa4AddPackStore slow fallback
            var bigCoeff = new Float32Array([1e12, 0, 1e12, 0, 0, 0, 0, 0]);
            var outBigF = new Uint32Array(4), outBigR = new Uint32Array(4);
            var lineBigF = new Float32Array(16), lineBigR = new Float32Array(16);
            convolve(specSrc, outBigF, lineBigF, bigCoeff, 4, 1, null);
            convolveRef(specSrc, outBigR, lineBigR, bigCoeff, 4, 1, null);
            var bigFallbackOk = outBigF.every(function (v, idx) { return v === outBigR[idx]; });

            // 3. Receiver swapped from Uint32Array to plain Array between calls on the same hot function
            var plainSrc = Array.from(src1.subarray(0, 16));
            var plainOutF = new Array(16).fill(0);
            var plainOutR = new Array(16).fill(0);
            var plainLineF = new Array(16).fill(0);
            var plainLineR = new Array(16).fill(0);
            convolve(plainSrc, plainOutF, plainLineF, coeff, 4, 4, null);
            convolveRef(plainSrc, plainOutR, plainLineR, coeff, 4, 4, null);
            var swapToArrayOk = plainOutF.every(function (v, idx) { return v === plainOutR[idx]; });

            // 4. Mid-outer-loop ArrayBuffer.prototype.transfer() detaches TypedArray between iterations
            var detachOk = true;
            if (typeof ArrayBuffer.prototype.transfer === "function") {
                var detachBuf = new ArrayBuffer(W * H * 4);
                var detachSrc = new Uint32Array(detachBuf);
                detachSrc.set(src1);
                var detachOut = new Uint32Array(W * H);
                var detachLine = new Float32Array(W * 4);
                convolve(detachSrc, detachOut, detachLine, coeff, W, H, function (row) {
                    if (row === 1) detachBuf.transfer();
                });
                detachOk = detachSrc.length === 0 && detachOut[0] === outR[0];
            }

            // 5. Mid-loop OOB on last iteration forces proven-bounds rejection & exact bailout
            var oobSrc = new Uint32Array([0x04030201, 0x08070605, 0x0c0b0a09]);
            var oobOutF = new Uint32Array(4), oobOutR = new Uint32Array(4);
            var oobLineF = new Float32Array(16), oobLineR = new Float32Array(16);
            convolve(oobSrc, oobOutF, oobLineF, coeff, 4, 1, null);
            convolveRef(oobSrc, oobOutR, oobLineR, coeff, 4, 1, null);
            var oobOk = oobOutF.every(function (v, idx) { return v === oobOutR[idx]; });

            // 6. Overlapping ArrayBuffer views aliasing src, line, and out in streaming filter
            var aliasAb = new ArrayBuffer(256);
            var aliasRefAb = new ArrayBuffer(256);
            var aSrc = new Uint32Array(aliasAb, 0, 16);
            var aOut = new Uint32Array(aliasAb, 16, 16);
            var aLine = new Float32Array(aliasAb, 32, 16);
            var rSrc = new Uint32Array(aliasRefAb, 0, 16);
            var rOut = new Uint32Array(aliasRefAb, 16, 16);
            var rLine = new Float32Array(aliasRefAb, 32, 16);
            for (var ai = 0; ai < 16; ai++) { aSrc[ai] = rSrc[ai] = (ai + 1) * 0x01020304; }
            convolve(aSrc, aOut, aLine, coeff, 4, 4, null);
            convolveRef(rSrc, rOut, rLine, coeff, 4, 4, null);
            var aliasBytesF = new Uint8Array(aliasAb), aliasBytesR = new Uint8Array(aliasRefAb);
            var aliasOk = aliasBytesF.every(function (b, idx) { return b === aliasBytesR[idx]; });

            // 7. Counter-indexed loops (IncLt / DecGe) must include the loop counter's
            //    step (+1 / -1) in proven-bounds analysis and bail out on OOB.
            function counterCopyInc(srcArr, dstArr, n) {
                var total = 0;
                for (var i = 0; i < n; i++) {
                    var b = srcArr[i] & 0xff;
                    total += b;
                    dstArr[i] = b + 1;
                }
                return total;
            }
            function counterCopyDec(srcArr, dstArr, start) {
                var total = 0;
                for (var i = start; i >= 0; i--) {
                    var b = srcArr[i] & 0xff;
                    total += b;
                    dstArr[i] = b + 1;
                }
                return total;
            }
            var cSrc = new Uint32Array([10, 20, 30, 40]);
            var cGuardBuf = new ArrayBuffer(24);
            var cGuardAll = new Uint32Array(cGuardBuf);
            cGuardAll[4] = 0x77777777;
            cGuardAll[5] = 0x88888888;
            var cDst = new Uint32Array(cGuardBuf, 0, 4);
            var incSum = counterCopyInc(cSrc, cDst, 6);
            var incOobOk = incSum === 100 && cDst[3] === 41
                && cGuardAll[4] === 0x77777777 && cGuardAll[5] === 0x88888888;
            var cGuardBuf2 = new ArrayBuffer(24);
            var cGuardAll2 = new Uint32Array(cGuardBuf2);
            cGuardAll2[4] = 0x55555555;
            cGuardAll2[5] = 0x66666666;
            var cDst2 = new Uint32Array(cGuardBuf2, 0, 4);
            var decSum = counterCopyDec(cSrc, cDst2, 5);
            var decOobOk = decSum === 100 && cDst2[0] === 11
                && cGuardAll2[4] === 0x55555555 && cGuardAll2[5] === 0x66666666;
        "#}),
        TestAction::assert_eq("parityOk", true),
        TestAction::assert_eq("f32SpecialOk", true),
        TestAction::assert_eq("bigFallbackOk", true),
        TestAction::assert_eq("swapToArrayOk", true),
        TestAction::assert_eq("detachOk", true),
        TestAction::assert_eq("oobOk", true),
        TestAction::assert_eq("aliasOk", true),
        TestAction::assert_eq("incOobOk", true),
        TestAction::assert_eq("decOobOk", true),
    ]);
}

#[test]
fn oo_ir_micro_vm_semantics_and_bailouts() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            var MASK_HELD = 4;
            var MASK_SUSP = 2;
            var MASK_RUN = 0;
            var MASK_NOT_HELD = ~MASK_HELD;

            function Node(id, state, task, link) {
                this.id = id;
                this.state = state;
                this.task = task;
                this.link = link;
                this.queue = null;
                this.label = "node-" + id;
            }
            Node.prototype.isHeldOrSuspended = function () {
                return (this.state & MASK_HELD) != 0 || this.state == MASK_SUSP;
            };
            Node.prototype.markAsHeld = function () {
                this.state = this.state | MASK_HELD;
            };
            Node.prototype.markAsNotHeld = function () {
                this.state = this.state & MASK_NOT_HELD;
            };
            Node.prototype.markAsSuspended = function () {
                this.state = this.state | MASK_SUSP;
            };
            Node.prototype.run = function () {
                return this.task.step(this);
            };

            function T1(s) { this.s = s; this.n = 0; }
            T1.prototype.step = function (node) {
                this.n = this.n + 1;
                if (this.n >= 4) return this.s.holdCurrent();
                return this.s.suspendCurrent();
            };
            function T2(s) { this.s = s; this.n = 0; this.arr = [10, 20, 30, 40]; }
            T2.prototype.step = function (node) {
                var idx = this.n & 3;
                this.arr[idx] = this.arr[idx] + 1;
                this.n = this.n + 1;
                return node.link;
            };
            function T3(s) { this.s = s; this.v = 0; }
            T3.prototype.step = function (node) {
                this.v = this.v + 2;
                return this.s.releaseNext(node);
            };
            function T4(s) { this.s = s; this.last = ""; }
            T4.prototype.step = function (node) {
                var prev = node.label;
                // Overwrite non-object string property while aliased in local register (`prev`).
                node.label = "step-" + this.last.length;
                this.last = prev;
                return node.link;
            };
            function T5(s) { this.s = s; this.k = 0; }
            T5.prototype.step = function (node) {
                this.k = this.k + 1;
                return node.link;
            };

            function Sched() {
                this.list = null;
                this.currentTcb = null;
                this.currentId = 0;
                this.holdCount = 0;
                this.visited = 0;
            }
            Sched.prototype.holdCurrent = function () {
                this.holdCount++;
                this.currentTcb.markAsHeld();
                return this.currentTcb.link;
            };
            Sched.prototype.suspendCurrent = function () {
                this.currentTcb.markAsSuspended();
                return this.currentTcb;
            };
            Sched.prototype.releaseNext = function (node) {
                if (node.link != null) node.link.markAsNotHeld();
                return node.link;
            };
            Sched.prototype.schedule = function () {
                this.currentTcb = this.list;
                while (this.currentTcb != null) {
                    if (this.currentTcb.isHeldOrSuspended()) {
                        this.currentTcb = this.currentTcb.link;
                    } else {
                        this.currentId = this.currentTcb.id;
                        this.visited++;
                        this.currentTcb = this.currentTcb.run();
                    }
                }
            };

            // 1. Polymorphic 5-shape dispatch (>4 PIC entries) + tail calls + OoLeaf + deferred string drops.
            var sched = new Sched();
            var t1 = new T1(sched), t2 = new T2(sched), t3 = new T3(sched), t4 = new T4(sched), t5 = new T5(sched);
            var n5 = new Node(5, MASK_RUN, t5, null);
            var n4 = new Node(4, MASK_RUN, t4, n5);
            var n3 = new Node(3, MASK_RUN, t3, n4);
            var n2 = new Node(2, MASK_RUN, t2, n3);
            var n1 = new Node(1, MASK_RUN, t1, n2);
            sched.list = n1;
            for (var r = 0; r < 6; r++) {
                n1.state = MASK_RUN; n2.state = MASK_RUN; n3.state = MASK_RUN; n4.state = MASK_RUN; n5.state = MASK_RUN;
                sched.schedule();
            }
            var polyOk = sched.holdCount === 3 && t2.n === 6 && t2.arr[0] === 12 && t3.v === 12 && t4.last.length > 0 && t5.k === 6;

            // 2. Reassigned global var observed immediately inside warmed OoProgram/OoLeaf.
            n1.state = 8;
            MASK_HELD = 8;
            var vBefore = sched.visited;
            n2.state = MASK_SUSP; n3.state = MASK_SUSP; n4.state = MASK_SUSP; n5.state = MASK_SUSP;
            sched.schedule();
            var globalReassignOk = sched.visited === vBefore;
            MASK_HELD = 4;

            // 3. Prototype mutation invalidates CallQuickCache immediately.
            var patchedCalls = 0;
            var origStep = T5.prototype.step;
            T5.prototype.step = function (node) { patchedCalls++; return node.link; };
            n5.state = MASK_RUN;
            sched.schedule();
            T5.prototype.step = origStep;
            var protoMutOk = patchedCalls === 1;

            // 4. Getter/setter & prototype write bailout preserve exact semantics.
            var getterHits = 0;
            var getterNode = new Node(9, MASK_RUN, t5, null);
            Object.defineProperty(getterNode, "state", {
                get: function () { getterHits++; return MASK_HELD; },
                configurable: true,
            });
            sched.list = getterNode;
            sched.schedule();
            var getterOk = getterHits >= 1;

            // 5. Dense array hole/OOB & i32 overflow bailout cleanly.
            var ovfTask = {
                x: 2147483647,
                arr: [1, , 3],
                step: function (node) {
                    this.x = this.x + 1;
                    this.oob = this.arr[1];
                    return node.link;
                }
            };
            var ovfNode = new Node(10, MASK_RUN, ovfTask, null);
            sched.list = ovfNode;
            sched.schedule();
            var ovfOk = ovfTask.x === 2147483648 && ovfTask.oob === undefined;

            // 6. Error.stack preserves caller frames across tail calls on deep bailout/throw.
            function ThrowTask() {}
            ThrowTask.prototype.step = function innerThrowStep(node) {
                throw new Error("oo_ir_boom");
            };
            var errStack = "";
            var throwNode = new Node(11, MASK_RUN, new ThrowTask(), null);
            sched.list = throwNode;
            try {
                sched.schedule();
            } catch (e) {
                errStack = String(e.stack);
            }
            var stackOk = errStack.indexOf("innerThrowStep") !== -1;
        "#}),
        TestAction::assert_eq("polyOk", true),
        TestAction::assert_eq("globalReassignOk", true),
        TestAction::assert_eq("protoMutOk", true),
        TestAction::assert_eq("getterOk", true),
        TestAction::assert_eq("ovfOk", true),
        TestAction::assert_eq("stackOk", true),
    ]);
}

#[test]
fn oo_ir_runtime_limits_and_interrupt_hook() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    // 1. loop_iteration_limit enforced inside OoProgram loop.
    {
        let mut ctx = Context::default();
        ctx.runtime_limits_mut().set_loop_iteration_limit(200);
        let res = ctx.eval(Source::from_bytes(indoc! {r#"
            function Box() { this.c = 0; }
            Box.prototype.bump = function () { this.c = this.c + 1; return this.c; };
            Box.prototype.spin = function () {
                while (this.c >= 0) { this.bump(); }
            };
            new Box().spin();
        "#}));
        assert!(res.is_err(), "expected loop_iteration_limit error");
    }

    // 2. recursion_limit enforced across nested OoProgram method calls.
    {
        let mut ctx = Context::default();
        ctx.runtime_limits_mut().set_recursion_limit(20);
        let res = ctx.eval(Source::from_bytes(indoc! {r#"
            function Rec() { this.n = 0; }
            Rec.prototype.down = function (k) {
                if (k <= 0) return 0;
                return this.down(k - 1);
            };
            Rec.prototype.go = function () {
                var s = 0;
                while (this.n < 3) {
                    this.n++;
                    s += this.down(50);
                }
                return s;
            };
            new Rec().go();
        "#}));
        assert!(res.is_err(), "expected recursion_limit error");
    }

    // 3. interrupt_hook stops an infinite OoProgram loop.
    {
        let mut ctx = Context::default();
        let ticks = Arc::new(AtomicUsize::new(0));
        let ticks_c = Arc::clone(&ticks);
        ctx.set_interrupt_hook(Some(std::rc::Rc::new(move || {
            ticks_c.fetch_add(1, Ordering::Relaxed) >= 2
        })));
        let res = ctx.eval(Source::from_bytes(indoc! {r#"
            function Spin() { this.x = 0; }
            Spin.prototype.inc = function () { this.x = (this.x + 1) & 1023; };
            Spin.prototype.loop = function () {
                while (this.x >= 0) { this.inc(); }
            };
            new Spin().loop();
        "#}));
        assert!(res.is_err(), "expected interrupt_hook termination");
        assert!(ticks.load(Ordering::Relaxed) >= 2);
    }

    // 4. Global lexical shadowing (`let`) in a subsequent script overrides global var.
    {
        let mut ctx = Context::default();
        ctx.eval(Source::from_bytes(indoc! {r#"
            globalThis.G_FLAG = 1;
            function Holder() { this.v = 0; }
            Holder.prototype.readG = function () { return (this.v & G_FLAG) != 0 || this.v == G_FLAG; };
            Holder.prototype.run = function () {
                var n = 0;
                var i = 0;
                while (i < 5) {
                    if (this.readG()) n++;
                    i++;
                }
                return n;
            };
            var h = new Holder();
            h.v = 1;
        "#}))
            .unwrap();
        let before = ctx.eval(Source::from_bytes("h.run()")).unwrap();
        assert_eq!(before.as_i32(), Some(5));
        ctx.eval(Source::from_bytes("let G_FLAG = 4;")).unwrap();
        let after = ctx.eval(Source::from_bytes("h.run()")).unwrap();
        assert_eq!(after.as_i32(), Some(0));
    }
}

#[test]
fn prop_float_ir_semantics_and_deopts() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function Body(x, y, z, vx, vy, vz, mass) {
                this.x = x; this.y = y; this.z = z;
                this.vx = vx; this.vy = vy; this.vz = vz;
                this.mass = mass;
            }
            function Sys(bodies) { this.bodies = bodies; }
            Sys.prototype.advance = function (dt) {
                var dx, dy, dz, distance, mag;
                var size = this.bodies.length;
                for (var i = 0; i < size; i++) {
                    var bodyi = this.bodies[i];
                    for (var j = i + 1; j < size; j++) {
                        var bodyj = this.bodies[j];
                        dx = bodyi.x - bodyj.x;
                        dy = bodyi.y - bodyj.y;
                        dz = bodyi.z - bodyj.z;
                        distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
                        mag = dt / (distance * distance * distance);
                        bodyi.vx -= dx * bodyj.mass * mag;
                        bodyi.vy -= dy * bodyj.mass * mag;
                        bodyi.vz -= dz * bodyj.mass * mag;
                        bodyj.vx += dx * bodyi.mass * mag;
                        bodyj.vy += dy * bodyi.mass * mag;
                        bodyj.vz += dz * bodyi.mass * mag;
                    }
                }
                for (var i = 0; i < size; i++) {
                    var body = this.bodies[i];
                    body.x += dt * body.vx;
                    body.y += dt * body.vy;
                    body.z += dt * body.vz;
                }
            };
            Sys.prototype.energy = function () {
                var dx, dy, dz, distance;
                var e = 0.0;
                var size = this.bodies.length;
                for (var i = 0; i < size; i++) {
                    var bodyi = this.bodies[i];
                    e += 0.5 * bodyi.mass * (bodyi.vx * bodyi.vx + bodyi.vy * bodyi.vy + bodyi.vz * bodyi.vz);
                    for (var j = i + 1; j < size; j++) {
                        var bodyj = this.bodies[j];
                        dx = bodyi.x - bodyj.x;
                        dy = bodyi.y - bodyj.y;
                        dz = bodyi.z - bodyj.z;
                        distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
                        e -= (bodyi.mass * bodyj.mass) / distance;
                    }
                }
                return e;
            };

            // 1. Warm float path + energy conservation sanity
            var s = new Sys([
                new Body(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0),
                new Body(3.0, 4.0, 0.0, 0.0, 1.0, 0.0, 2.0),
            ]);
            var e0 = s.energy();
            for (var k = 0; k < 5; k++) s.advance(0.01);
            var e1 = s.energy();
            var warmOk = Number.isFinite(e0) && Number.isFinite(e1) && Math.abs(e1 - e0) < 0.01;

            // 2. Aliasing: duplicate object reference in array `[b, b]`
            var dup = new Body(1.0, 2.0, 3.0, 0.5, -0.5, 1.0, 4.0);
            var dupSys = new Sys([dup, dup]);
            // Note: pair (0,1) has dx=dy=dz=0 -> distance=0 -> mag=Infinity -> 0*Infinity=NaN
            // Use a clean Euler-only system for exact aliasing verification:
            function EulerSys(items) { this.items = items; }
            EulerSys.prototype.step = function (dt) {
                var n = this.items.length;
                for (var i = 0; i < n; i++) {
                    var b = this.items[i];
                    b.x += dt * b.vx;
                    b.y += dt * b.vy;
                    b.z += dt * b.vz;
                }
            };
            var eb = new Body(1.0, 2.0, 3.0, 0.5, -0.5, 2.0, 1.0);
            var es = new EulerSys([eb, eb]);
            es.step(2.0);
            var aliasOk = eb.x === 3.0 && eb.y === 0.0 && eb.z === 11.0;

            // 3. Special IEEE-754 values: -0.0, NaN, Infinity, integer-valued doubles
            var sb = new Body(-0.0, 5, 1.5, 0.0, 0.0, 0.0, 1.0);
            var sSys = new EulerSys([sb]);
            sSys.step(-0.0);
            var negZeroOk = Object.is(sb.x, -0.0) && sb.y === 5;
            sb.vx = NaN;
            sSys.step(1.0);
            var nanOk = Number.isNaN(sb.x);

            // 4. Non-number slot values (string, object with valueOf, undefined) deopt cleanly
            var strBody = new Body("10", 0.0, 0.0, 2.0, 0.0, 0.0, 1.0);
            new EulerSys([strBody]).step(3.0);
            var strOk = strBody.x === "106";

            var valCalls = 0;
            var objBody = new Body(1.0, 0.0, 0.0, { valueOf() { valCalls++; return 4.0; } }, 0.0, 0.0, 1.0);
            new EulerSys([objBody]).step(2.0);
            var objValOk = objBody.x === 9.0 && valCalls === 1;

            var undefBody = new Body(undefined, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0);
            new EulerSys([undefBody]).step(1.0);
            var undefOk = Number.isNaN(undefBody.x);

            // 5. Non-writable property: strict throws TypeError, sloppy leaves value intact
            function StrictSys(items) { this.items = items; }
            StrictSys.prototype.step = function (dt) {
                "use strict";
                var n = this.items.length;
                for (var i = 0; i < n; i++) {
                    var b = this.items[i];
                    b.x += dt * b.vx;
                    b.y += dt * b.vy;
                    b.z += dt * b.vz;
                }
            };
            var roBody = new Body(5.0, 1.0, 2.0, 3.0, 0.0, 0.0, 1.0);
            Object.defineProperty(roBody, "x", { value: 5.0, writable: false });
            var strictThrew = false;
            try { new StrictSys([roBody]).step(2.0); } catch (e) { strictThrew = e instanceof TypeError; }
            new EulerSys([roBody]).step(2.0);
            var nonWritableOk = strictThrew && roBody.x === 5.0;

            // 6. Accessor getter/setter on element and on prototype deopt cleanly
            var getLog = [];
            var accBody = {
                _x: 10.0, y: 0.0, z: 0.0, vx: 2.0, vy: 0.0, vz: 0.0, mass: 1.0,
                get x() { getLog.push("g"); return this._x; },
                set x(v) { getLog.push("s:" + v); this._x = v; }
            };
            new EulerSys([accBody]).step(3.0);
            var accOk = accBody._x === 16.0 && getLog.join(",") === "g,s:16";

            // 7. Prototype object mutation invalidates child ICs
            var protoBody = new Body(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0);
            var childBody = Object.create(protoBody);
            function readX(o) { return o.x; }
            var c0 = readX(childBody) + readX(childBody);
            new EulerSys([protoBody]).step(2.0);
            var c1 = readX(childBody);
            var protoMutOk = c0 === 2.0 && c1 === 9.0;

            // 8. Reassigning Math.sqrt invalidates live Math cache immediately
            var origSqrt = Math.sqrt;
            var sqrtCalls = 0;
            Math.sqrt = function (v) { sqrtCalls++; return origSqrt(v); };
            var eCustom = s.energy();
            Math.sqrt = origSqrt;
            var mathReassignOk = Number.isFinite(eCustom) && sqrtCalls > 0;
        "#}),
        TestAction::assert_eq("warmOk", true),
        TestAction::assert_eq("aliasOk", true),
        TestAction::assert_eq("negZeroOk", true),
        TestAction::assert_eq("nanOk", true),
        TestAction::assert_eq("strOk", true),
        TestAction::assert_eq("objValOk", true),
        TestAction::assert_eq("undefOk", true),
        TestAction::assert_eq("nonWritableOk", true),
        TestAction::assert_eq("accOk", true),
        TestAction::assert_eq("protoMutOk", true),
        TestAction::assert_eq("mathReassignOk", true),
    ]);

    // 9. Global lexical `let Math = ...` in a later script invalidates Math cache.
    {
        let mut ctx = Context::default();
        ctx.eval(Source::from_bytes(indoc! {r#"
            function B(x, y, z) { this.x = x; this.y = y; this.z = z; }
            function S(a) { this.a = a; }
            S.prototype.normSum = function () {
                var sum = 0.0;
                var n = this.a.length;
                for (var i = 0; i < n; i++) {
                    var b = this.a[i];
                    var dx = b.x - 0.0;
                    var dy = b.y - 0.0;
                    var dz = b.z - 0.0;
                    sum += Math.sqrt(dx * dx + dy * dy + dz * dz);
                }
                return sum;
            };
            var s = new S([new B(3.0, 4.0, 0.0)]);
        "#}))
            .unwrap();
        let v1 = ctx.eval(Source::from_bytes("s.normSum()")).unwrap();
        assert_eq!(v1.as_number(), Some(5.0));
        ctx.eval(Source::from_bytes(
            "let Math = { sqrt(x) { return x + 100; } };",
        ))
        .unwrap();
        let v2 = ctx.eval(Source::from_bytes("s.normSum()")).unwrap();
        assert_eq!(v2.as_number(), Some(125.0));
    }

    // 10. loop_iteration_limit and interrupt_hook bail out without mutating heap objects.
    {
        let mut ctx = Context::default();
        ctx.runtime_limits_mut().set_loop_iteration_limit(2);
        let res = ctx.eval(Source::from_bytes(indoc! {r#"
            function B(x, vx) { this.x = x; this.vx = vx; }
            function S(a) { this.a = a; }
            S.prototype.step = function (dt) {
                var n = this.a.length;
                for (var i = 0; i < n; i++) {
                    var b = this.a[i];
                    b.x += dt * b.vx;
                }
            };
            new S([new B(1, 1), new B(2, 1), new B(3, 1), new B(4, 1)]).step(1);
        "#}));
        assert!(res.is_err(), "expected loop_iteration_limit error");
    }
}
