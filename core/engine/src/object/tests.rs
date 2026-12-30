use crate::{JsNativeErrorKind, TestAction, run_test_actions};
use indoc::indoc;

#[test]
fn ordinary_has_instance_nonobject_prototype() {
    run_test_actions([TestAction::assert_native_error(
        indoc! {r#"
            function C() {}
            C.prototype = 1
            String instanceof C
        "#},
        JsNativeErrorKind::Type,
        "function has non-object prototype in instanceof check",
    )]);
}

#[test]
fn object_properties_return_order() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                var o = {
                    p1: 'v1',
                    p2: 'v2',
                    p3: 'v3',
                };
                o.p4 = 'v4';
                o[2] = 'iv2';
                o[0] = 'iv0';
                o[1] = 'iv1';
                delete o.p1;
                delete o.p3;
                o.p1 = 'v1';
            "#}),
        TestAction::assert(r#"arrayEquals(Object.keys(o), [ "0", "1", "2", "p2", "p4", "p1" ])"#),
        TestAction::assert(
            r#"arrayEquals(Object.values(o), [ "iv0", "iv1", "iv2", "v2", "v4", "v1" ])"#,
        ),
    ]);
}

#[test]
fn object_storage_inline_and_spill_semantics() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            // 0..3 inline slots + spill to heap at 4th property + delete/re-add + accessors
            const o = {};
            o.a = { v: 1 };
            o.b = { v: 2 };
            o.c = { v: 3 };
            const inlineOk = o.a.v === 1 && o.b.v === 2 && o.c.v === 3;
            o.d = { v: 4 };
            const spillOk = o.a.v === 1 && o.b.v === 2 && o.c.v === 3 && o.d.v === 4;

            // Convert inline data property to accessor (2 slots, triggers insert + spill)
            const aObj = { x: 10, y: 20 };
            let backing = 30;
            Object.defineProperty(aObj, "x", {
                get() { return backing; },
                set(v) { backing = v; },
                configurable: true,
                enumerable: true,
            });
            aObj.x = 99;
            const accInlineOk = aObj.x === 99 && aObj.y === 20;

            // Convert 3-slot inline object property to accessor (spills from 3 -> 4 slots)
            const bObj = { p: 1, q: 2, r: 3 };
            Object.defineProperty(bObj, "q", {
                get() { return 42; },
                set(_) {},
                configurable: true,
                enumerable: true,
            });
            const accSpillOk = bObj.p === 1 && bObj.q === 42 && bObj.r === 3;

            // Delete from inline and convert accessor back to data property
            delete aObj.x;
            const delInlineOk = !("x" in aObj) && aObj.y === 20;
            Object.defineProperty(bObj, "q", { value: 77, writable: true, configurable: true });
            const backToDataOk = bObj.p === 1 && bObj.q === 77 && bObj.r === 3;
        "#}),
        TestAction::assert(
            "inlineOk && spillOk && accInlineOk && accSpillOk && delInlineOk && backToDataOk",
        ),
    ]);
}

#[test]
fn instanceof_inline_fast_path_and_deopts() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function Pair(a, b) { this.car = a; this.cdr = b; }
            function Sub() {}
            Sub.prototype = Object.create(Pair.prototype);
            const p = new Pair(1, 2);
            const s = new Sub();
            const nullProto = Object.create(null);

            let basicOk = true;
            for (let i = 0; i < 20; i++) {
                basicOk = basicOk
                    && (p instanceof Pair) === true
                    && (s instanceof Pair) === true
                    && (nullProto instanceof Pair) === false
                    && (null instanceof Pair) === false
                    && (undefined instanceof Pair) === false
                    && ("sym" instanceof Pair) === false
                    && (42 instanceof Pair) === false
                    && (true instanceof Pair) === false;
            }

            // Reassigning Pair.prototype invalidates the cached prototype address
            const oldProto = Pair.prototype;
            Pair.prototype = {};
            const reprotoOk = (p instanceof Pair) === false && (new Pair(3, 4) instanceof Pair) === true;
            Pair.prototype = oldProto;

            // Custom Symbol.hasInstance on constructor overrides fast path
            let customCalls = 0;
            Object.defineProperty(Pair, Symbol.hasInstance, {
                value(v) { customCalls++; return v === 123; },
                configurable: true,
            });
            const customOk = (123 instanceof Pair) === true
                && (p instanceof Pair) === false
                && customCalls === 2;
            delete Pair[Symbol.hasInstance];
            const restoredOk = (p instanceof Pair) === true;

            // Proxy LHS invokes getPrototypeOf trap
            let proxyTraps = 0;
            const prox = new Proxy(p, {
                getPrototypeOf(t) { proxyTraps++; return Object.getPrototypeOf(t); }
            });
            const proxyOk = (prox instanceof Pair) === true && proxyTraps === 1;

            // Non-object .prototype throws TypeError for object LHS, returns false for primitive LHS
            function Bad() {}
            Bad.prototype = 123;
            let badThrew = false;
            try { void ({} instanceof Bad); } catch (e) { badThrew = e instanceof TypeError; }
            const badPrimOk = (null instanceof Bad) === false && ("x" instanceof Bad) === false && badThrew;
        "#}),
        TestAction::assert(
            "basicOk && reprotoOk && customOk && restoredOk && proxyOk && badPrimOk",
        ),
    ]);
}

#[test]
fn leaf_ctor_fast_path_and_deopts() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function Pair(a, b) {
                this.car = a;
                this.cdr = b;
            }
            function Dup(x) {
                this.a = x;
                this.b = x;
                this.flag = false;
                this.tag = 7;
            }

            let warmOk = true;
            for (let i = 0; i < 30; i++) {
                const p = new Pair(i, i + 1);
                const partial = new Pair(i);
                const extra = new Pair(i, i + 2, 999);
                const d = new Dup({ n: i });
                warmOk = warmOk
                    && p.car === i && p.cdr === i + 1 && p instanceof Pair
                    && partial.car === i && partial.cdr === undefined
                    && extra.car === i && extra.cdr === i + 2
                    && d.a === d.b && d.a.n === i && d.flag === false && d.tag === 7;
            }

            // Calling without `new` still runs normal function call
            const nonNewTarget = {};
            Pair.call(nonNewTarget, 10, 20);
            const callOk = nonNewTarget.car === 10 && nonNewTarget.cdr === 20;

            // Reflect.construct with distinct newTarget uses newTarget.prototype
            function Other() {}
            const refl = Reflect.construct(Pair, [5, 6], Other);
            const reflOk = refl.car === 5 && refl.cdr === 6
                && Object.getPrototypeOf(refl) === Other.prototype;

            // Installing a setter on Pair.prototype after warmup invalidates leaf ctor fast path
            let setterHits = 0;
            Object.defineProperty(Pair.prototype, "car", {
                set(v) { setterHits += v; },
                configurable: true,
            });
            const pWithSetter = new Pair(11, 22);
            const setterOk = setterHits === 11 && !Object.hasOwn(pWithSetter, "car") && pWithSetter.cdr === 22;
            delete Pair.prototype.car;

            // Installing a non-writable property on Object.prototype invalidates leaf ctor fast path
            function StrictPair(a, b) {
                "use strict";
                this.x = a;
                this.y = b;
            }
            const sp0 = new StrictPair(1, 2);
            Object.defineProperty(Object.prototype, "x", {
                value: 99,
                writable: false,
                configurable: true,
            });
            let strictThrew = false;
            try { new StrictPair(3, 4); } catch (e) { strictThrew = e instanceof TypeError; }
            delete Object.prototype.x;
            const strictDeoptOk = sp0.x === 1 && sp0.y === 2 && strictThrew;
        "#}),
        TestAction::assert("warmOk && callOk && reflOk && setterOk && strictDeoptOk"),
    ]);
}

#[test]
fn global_var_locator_fast_path_and_deopts() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            var gCount = 0;
            var gVal = null;
            function helper(n) {
                ++gCount;
                return n * 2;
            }
            function step(n) {
                ++gCount;
                gVal = helper(n);
            }
            for (let i = 0; i < 30; i++) {
                step(i);
            }
            const fastOk = gCount === 60 && gVal === 58;

            // Deleting a global property mid-RHS falls back safely
            gDel = 1;
            function mutateMidRhs() {
                gDel = (delete globalThis.gDel, 42);
            }
            mutateMidRhs();
            const delOk = globalThis.gDel === 42;

            // Converting configurable global property to an accessor mid-RHS invokes the setter
            gAcc = 0;
            let accSeen = 0;
            function installSetter() {
                Object.defineProperty(globalThis, "gAcc", {
                    set(v) { accSeen = v; },
                    get() { return accSeen; },
                    configurable: true,
                });
                return 77;
            }
            function assignAcc() {
                gAcc = installSetter();
            }
            assignAcc();
            const accOk = accSeen === 77 && gAcc === 77;
        "#}),
        TestAction::assert("fastOk && delOk && accOk"),
    ]);
}
