use crate::{
    JsNativeErrorKind, JsValue, TestAction, js_string, native_function::NativeFunctionObject,
    run_test_actions,
};
use boa_macros::js_str;
use indoc::indoc;

#[test]
fn constructors() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var constructed = new RegExp("[0-9]+(\\.[0-9]+)?");
                var literal = /[0-9]+(\.[0-9]+)?/;
                var ctor_literal = new RegExp(/[0-9]+(\.[0-9]+)?/);
            "#}),
        TestAction::assert("constructed.test('1.0')"),
        TestAction::assert("literal.test('1.0')"),
        TestAction::assert("ctor_literal.test('1.0')"),
    ]);
}

#[test]
fn species() {
    run_test_actions([
        TestAction::run(indoc! {r#"
        var descriptor = Object.getOwnPropertyDescriptor(RegExp, Symbol.species);
        var accessor = descriptor.get;
        var name = Object.getOwnPropertyDescriptor(accessor, "name");
        var length = Object.getOwnPropertyDescriptor(accessor, "length");
        var thisVal = {};
        "#}),
        // length
        TestAction::assert_eq("length.value", 0),
        TestAction::assert("!length.enumerable"),
        TestAction::assert("!length.writable"),
        TestAction::assert("length.configurable"),
        // return-value
        TestAction::assert("Object.is(accessor.call(thisVal), thisVal)"),
        // symbol-species-name
        TestAction::assert_eq("name.value", js_str!("get [Symbol.species]")),
        TestAction::assert("!name.enumerable"),
        TestAction::assert("!name.writable"),
        TestAction::assert("name.configurable"),
        // symbol-species
        TestAction::assert_eq("descriptor.set", JsValue::undefined()),
        TestAction::assert_with_op("accessor", |v, _| {
            v.as_object()
                .is_some_and(|o| o.is::<NativeFunctionObject>())
        }),
        TestAction::assert("!descriptor.enumerable"),
        TestAction::assert("descriptor.configurable"),
    ]);
}

#[test]
fn flags() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var re_gi = /test/gi;
                var re_sm = /test/sm;
                var re_u = /test/u;
            "#}),
        TestAction::assert("re_gi.global"),
        TestAction::assert("re_gi.ignoreCase"),
        TestAction::assert("!re_gi.multiline"),
        TestAction::assert("!re_gi.dotAll"),
        TestAction::assert("!re_gi.unicode"),
        TestAction::assert("!re_gi.sticky"),
        TestAction::assert_eq("re_gi.flags", js_str!("gi")),
        //
        TestAction::assert("!re_sm.global"),
        TestAction::assert("!re_sm.ignoreCase"),
        TestAction::assert("re_sm.multiline"),
        TestAction::assert("re_sm.dotAll"),
        TestAction::assert("!re_sm.unicode"),
        TestAction::assert("!re_sm.sticky"),
        TestAction::assert_eq("re_sm.flags", js_str!("ms")),
        //
        TestAction::assert("!re_u.global"),
        TestAction::assert("!re_u.ignoreCase"),
        TestAction::assert("!re_u.multiline"),
        TestAction::assert("!re_u.dotAll"),
        TestAction::assert("re_u.unicode"),
        TestAction::assert("!re_u.sticky"),
        TestAction::assert_eq("re_u.flags", js_str!("u")),
    ]);
}

#[test]
fn escape() {
    run_test_actions([
        TestAction::assert_eq(
            r"RegExp.escape('The Quick Brown Fox')",
            js_str!("\\x54he\\x20Quick\\x20Brown\\x20Fox"),
        ),
        TestAction::assert_eq(
            r"RegExp.escape('Buy it. use it. break it. fix it.')",
            js_str!("\\x42uy\\x20it\\.\\x20use\\x20it\\.\\x20break\\x20it\\.\\x20fix\\x20it\\."),
        ),
        TestAction::assert_eq(r"RegExp.escape('(*.*)')", js_str!("\\(\\*\\.\\*\\)")),
        TestAction::assert_eq(r"RegExp.escape('｡^･ｪ･^｡')", js_str!("｡\\^･ｪ･\\^｡")),
        TestAction::assert_eq(
            r"RegExp.escape('😊 *_* +_+ ... 👍')",
            js_str!("😊\\x20\\*_\\*\\x20\\+_\\+\\x20\\.\\.\\.\\x20👍"),
        ),
        TestAction::assert_eq(
            r"RegExp.escape('\\d \\D (?:)')",
            js_str!("\\\\d\\x20\\\\D\\x20\\(\\?\\x3a\\)"),
        ),
        TestAction::assert_native_error(
            "RegExp.escape(1)",
            JsNativeErrorKind::Type,
            "RegExp.escape requires a string argument",
        ),
    ]);
}

#[test]
fn last_index() {
    run_test_actions([
        TestAction::run(r"var regex = /[0-9]+(\.[0-9]+)?/g;"),
        TestAction::assert_eq("regex.lastIndex", 0),
        TestAction::assert("regex.test('1.0foo')"),
        TestAction::assert_eq("regex.lastIndex", 3),
        TestAction::assert("!regex.test('1.0foo')"),
        TestAction::assert_eq("regex.lastIndex", 0),
    ]);
}

#[test]
fn exec() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r"
                var re = /quick\s(brown).+?(jumps)/ig;
                var result = re.exec('The Quick Brown Fox Jumps Over The Lazy Dog');
            "}),
        TestAction::assert(indoc! {r#"
            arrayEquals(
                result,
                ["Quick Brown Fox Jumps", "Brown", "Jumps"]
            )
        "#}),
        TestAction::assert_eq("result.index", 4),
        TestAction::assert_eq(
            "result.input",
            js_str!("The Quick Brown Fox Jumps Over The Lazy Dog"),
        ),
    ]);
}

#[test]
fn no_panic_on_parse_fail() {
    run_test_actions([
        TestAction::assert_native_error(
            r"var re = /]/u;",
            JsNativeErrorKind::Syntax,
            "Invalid regular expression literal: Invalid atom character at line 1, col 10",
        ),
        TestAction::assert_native_error(
            r"var re = /a{/u;",
            JsNativeErrorKind::Syntax,
            "Invalid regular expression literal: Invalid quantifier at line 1, col 10",
        ),
    ]);
}

#[test]
fn to_string() {
    run_test_actions([
        TestAction::assert_eq("(new RegExp('a+b+c')).toString()", js_str!("/a+b+c/")),
        TestAction::assert_eq("(new RegExp('bar', 'g')).toString()", js_str!("/bar/g")),
        TestAction::assert_eq(r"(new RegExp('\\n', 'g')).toString()", js_string!(r"/\n/g")),
        TestAction::assert_eq(r"/\n/g.toString()", js_string!(r"/\n/g")),
        TestAction::assert_eq(r"/,\;/.toString()", js_string!(r"/,\;/")),
    ]);
}
#[test]
fn search() {
    const ERROR: &str = "RegExp.prototype[Symbol.search] method called on incompatible value";
    run_test_actions([
        TestAction::run(indoc! {r#"
                var search = Object.getOwnPropertyDescriptor(RegExp.prototype, Symbol.search);
                var length = Object.getOwnPropertyDescriptor(search.value, 'length');
                var name = Object.getOwnPropertyDescriptor(search.value, 'name');
            "#}),
        // prop-desc
        TestAction::assert("!search.enumerable"),
        TestAction::assert("search.writable"),
        TestAction::assert("search.configurable"),
        // length
        TestAction::assert_eq("length.value", 1),
        TestAction::assert("!length.enumerable"),
        TestAction::assert("!length.writable"),
        TestAction::assert("length.configurable"),
        // name
        TestAction::assert_eq("name.value", js_str!("[Symbol.search]")),
        TestAction::assert("!name.enumerable"),
        TestAction::assert("!name.writable"),
        TestAction::assert("name.configurable"),
        // success-return-val
        TestAction::assert_eq("/a/[Symbol.search]('abc')", 0),
        TestAction::assert_eq("/b/[Symbol.search]('abc')", 1),
        TestAction::assert_eq("/c/[Symbol.search]('abc')", 2),
        // failure-return-val
        TestAction::assert_eq("/z/[Symbol.search]('a')", -1),
        // coerce-string
        TestAction::assert_eq(
            indoc! {r#"
                /ring/[Symbol.search]({
                    toString: function() {
                        return 'toString value';
                    }
                });
            "#},
            4,
        ),
        // this-val-non-obj
        TestAction::assert_native_error("search.value.call()", JsNativeErrorKind::Type, ERROR),
        TestAction::assert_native_error(
            "search.value.call(undefined)",
            JsNativeErrorKind::Type,
            ERROR,
        ),
        TestAction::assert_native_error("search.value.call(null)", JsNativeErrorKind::Type, ERROR),
        TestAction::assert_native_error("search.value.call(true)", JsNativeErrorKind::Type, ERROR),
        TestAction::assert_native_error(
            "search.value.call('string')",
            JsNativeErrorKind::Type,
            ERROR,
        ),
        TestAction::assert_native_error(
            "search.value.call(Symbol.search)",
            JsNativeErrorKind::Type,
            ERROR,
        ),
        TestAction::assert_native_error("search.value.call(86)", JsNativeErrorKind::Type, ERROR),
        // u-lastindex-advance
        TestAction::assert_eq(r"/\udf06/u[Symbol.search]('\ud834\udf06')", -1),
        TestAction::assert_eq("/a/[Symbol.search](\"a\")", 0),
        TestAction::assert_eq("/a/[Symbol.search](\"ba\")", 1),
        TestAction::assert_eq("/a/[Symbol.search](\"bb\")", -1),
        TestAction::assert_eq("/u/[Symbol.search](null)", 1),
        TestAction::assert_eq("/d/[Symbol.search](undefined)", 2),
    ]);
}

#[test]
fn regular_expression_construction_independent_of_global_reg_exp() {
    let regex = "/abc/";
    run_test_actions([
        TestAction::run(regex),
        TestAction::run("RegExp = null"),
        TestAction::run(regex),
    ]);
}

#[test]
fn regexp_no_panic_on_empty_class_quantifier() {
    // Regression test for https://github.com/boa-dev/boa/issues/2718
    // `/[]*1/u.exec()` previously caused a panic in the regress crate.
    // It should return null without panicking.
    run_test_actions([TestAction::assert_eq("/[]*1/u.exec()", JsValue::null())]);
}

#[test]
fn regexp_unicode_sets_ignorecase_property_and_string_disjunction() {
    run_test_actions([
        // class-string-disjunction-ignorecase.js
        TestAction::assert_eq(r#"/[\q{a}]/iv.test("A")"#, true),
        TestAction::assert_eq(r#"/[^\q{a}]/iv.test("A")"#, false),
        TestAction::assert_eq(r#"/[\p{Any}--\q{K}]/iv.test("k")"#, false),
        TestAction::assert_eq(r#"/[\p{ASCII}&&\q{K}]/iv.test("k")"#, true),
        TestAction::assert_eq(r#"/^[\q{sk}--\q{ſK}]$/iv.test("sk")"#, false),
        TestAction::assert_eq(r#"/^[\q{SK}&&\q{ſK}]$/iv.test("sk")"#, true),
        TestAction::assert_eq(r#"/^[\q{SK}&&\q{ſK}]$/iv.test("ſK")"#, true),
        TestAction::assert_eq(r#"/^[\q{sk}--\q{ſK}]$/v.test("sk")"#, true),
        // property-escape-ignorecase-simple-case-folding.js
        TestAction::assert_eq(r#"/\p{ASCII}/iv.test("ſ")"#, true),
        TestAction::assert_eq(r#"/\p{ASCII}/iv.test("K")"#, true),
        TestAction::assert_eq(r#"/[\p{ASCII}]/iv.test("ſ")"#, true),
        TestAction::assert_eq(r#"/[\p{ASCII}]/iv.test("K")"#, true),
        TestAction::assert_eq(r#"/[\p{Any}--\p{ASCII}]/iv.test("ſ")"#, false),
        TestAction::assert_eq(r#"/[\p{gc=Lu}&&a]/iv.test("a")"#, true),
        TestAction::assert_eq(r#"/\p{ASCII}/v.test("ſ")"#, false),
        TestAction::assert_eq(r#"/\p{ASCII}/v.test("K")"#, false),
    ]);
}

#[test]
fn regexp_mid_surrogate_last_index_full_unicode() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                const str = '\uD83D\uDE00';
                const reG = /./gu;
                reG.lastIndex = 1;
                const mG = reG.exec(str);

                const reY = /./uy;
                reY.lastIndex = 1;
                const mY = reY.exec(str);

                const reD = /(.)/gvd;
                reD.lastIndex = 1;
                const mD = reD.exec(str);

                const reTest = /./uy;
                reTest.lastIndex = 1;
                const testOk = reTest.test(str);
            "#}),
        TestAction::assert_eq("mG[0] === str", true),
        TestAction::assert_eq("mG.index", 0),
        TestAction::assert_eq("reG.lastIndex", 2),
        TestAction::assert_eq("mY[0] === str", true),
        TestAction::assert_eq("mY.index", 0),
        TestAction::assert_eq("reY.lastIndex", 2),
        TestAction::assert_eq("mD.index", 0),
        TestAction::assert_eq("mD.indices[0][0] === 0 && mD.indices[0][1] === 2", true),
        TestAction::assert_eq("mD.indices[1][0] === 0 && mD.indices[1][1] === 2", true),
        TestAction::assert_eq("testOk", true),
        TestAction::assert_eq("reTest.lastIndex", 2),
    ]);
}

#[test]
fn regexp_duplicate_named_groups_and_non_unicode_astral_group_names() {
    run_test_actions([
        // Duplicate named capturing group backreferences
        TestAction::assert_eq(r#"/(?:(?<x>a)|(?<x>b))\k<x>/.exec("bb")[0]"#, js_str!("bb")),
        TestAction::assert_eq(r#"/(?:(?<x>a)|(?<x>b))\k<x>/.exec("aa")[0]"#, js_str!("aa")),
        TestAction::assert_eq(r#"/(?:(?:(?<x>a)|(?<x>b))\k<x>){2}/.test("aabb")"#, true),
        TestAction::assert_eq(r#"/(?:(?:(?<x>a)|(?<x>b))\k<x>){2}/.test("abab")"#, false),
        TestAction::assert_eq(
            r#"/^(?:(?<a>x)|(?<a>y)|z){2}\k<a>$/.exec("xz")[0]"#,
            js_str!("xz"),
        ),
        TestAction::assert_eq(
            r#"/^(?:(?<a>x)|(?<a>y)|z){2}\k<a>$/.exec("xzx")"#,
            JsValue::null(),
        ),
        // Non-Unicode astral named group identifiers and backreferences
        TestAction::assert_eq(
            r#""fox and dog".match(/(?<𝑓𝑜𝑥>fox).*(?<𝓓𝓸𝓰>dog)/).groups.𝑓𝑜𝑥"#,
            js_str!("fox"),
        ),
        TestAction::assert_eq(
            r#""fox and dog".match(/(?<𝑓𝑜𝑥>fox).*(?<𝓓𝓸𝓰>dog)/).groups.𝓓𝓸𝓰"#,
            js_str!("dog"),
        ),
        TestAction::assert_eq(
            r#""dog eat dog".match(/(?<𝓓𝓸𝓰>dog)(.*?)(\k<𝓓𝓸𝓰>)/)[3]"#,
            js_str!("dog"),
        ),
    ]);
}
