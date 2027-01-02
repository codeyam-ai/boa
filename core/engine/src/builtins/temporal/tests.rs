use boa_macros::js_str;

use crate::{JsValue, TestAction, run_test_actions};

// Temporal Object tests.

#[test]
fn temporal_object() {
    // Temporal Builtin tests.
    run_test_actions([
        TestAction::assert_eq(
            "Object.prototype.toString.call(Temporal)",
            js_str!("[object Temporal]"),
        ),
        TestAction::assert_eq("String(Temporal)", js_str!("[object Temporal]")),
        TestAction::assert_eq("Object.keys(Temporal).length === 0", true),
    ]);
}

#[test]
fn now_object() {
    // Now Builtin tests.
    run_test_actions([
        TestAction::assert_eq("Object.isExtensible(Temporal.Now)", true),
        TestAction::assert_eq(
            "Object.prototype.toString.call(Temporal.Now)",
            js_str!("[object Temporal.Now]"),
        ),
        TestAction::assert_eq(
            "Object.getPrototypeOf(Temporal.Now) === Object.prototype",
            true,
        ),
        TestAction::assert_eq("Temporal.Now.prototype", JsValue::undefined()),
    ]);
}

// Date Equations

#[test]
fn temporal_plain_types_reject_invalid_iana_timezone_annotations() {
    run_test_actions([
        TestAction::assert_native_error(
            "Temporal.PlainDateTime.from('2025-01-01[Bad/IANA/00]')",
            crate::JsNativeErrorKind::Range,
            "Time zone IANA name component must start with TZLeadingChar",
        ),
        TestAction::assert_native_error(
            "Temporal.PlainYearMonth.from('1976-11[Bad/IANA/00]')",
            crate::JsNativeErrorKind::Range,
            "Time zone IANA name component must start with TZLeadingChar",
        ),
        TestAction::assert_native_error(
            "Temporal.PlainMonthDay.from('11-18[Bad/IANA/00]')",
            crate::JsNativeErrorKind::Range,
            "Time zone IANA name component must start with TZLeadingChar",
        ),
    ]);
}

#[test]
fn temporal_plain_types_calendar_resolve_fields_error_ordering() {
    run_test_actions([
        TestAction::assert_native_error(
            "Temporal.PlainDateTime.from({ year: 1000000000, day: 1 })",
            crate::JsNativeErrorKind::Type,
            "Invalid PlainDateTime fields provided.",
        ),
        TestAction::assert_native_error(
            "Temporal.PlainYearMonth.from({ year: 1000000000 })",
            crate::JsNativeErrorKind::Type,
            "Invalid PlainYearMonth fields provided.",
        ),
    ]);
}

#[test]
fn temporal_plain_year_month_add_subtract_reads_duration_before_options() {
    run_test_actions([TestAction::assert_eq(
        r#"
            const log = [];
            const ym = new Temporal.PlainYearMonth(2000, 5);
            const dur = { get years() { log.push('years'); return 1; } };
            let addThrew = false;
            try { ym.add(dur, null); } catch (e) { addThrew = e instanceof TypeError; }
            let subThrew = false;
            try { ym.subtract(dur, null); } catch (e) { subThrew = e instanceof TypeError; }
            addThrew && subThrew && log.join(',') === 'years,years'
            "#,
        true,
    )]);
}

#[test]
fn temporal_plain_month_day_iso_year_overflow_preserves_leap_year_above_i32() {
    run_test_actions([
        TestAction::assert_eq(
            "Temporal.PlainMonthDay.from({ year: 1000000000000004, monthCode: 'M02', day: 29 }).day",
            29,
        ),
        TestAction::assert_eq(
            "Temporal.PlainMonthDay.from({ year: 1000000000000005, monthCode: 'M02', day: 29 }).day",
            28,
        ),
        TestAction::assert_eq(
            "Temporal.PlainMonthDay.from({ year: -1000000000000004, monthCode: 'M02', day: 29 }).day",
            29,
        ),
        TestAction::assert_eq(
            "Temporal.PlainMonthDay.from({ year: 1000000000000100, monthCode: 'M02', day: 29 }).day",
            28,
        ),
        TestAction::assert_eq(
            "Temporal.PlainMonthDay.from({ year: 1000000000000400, monthCode: 'M02', day: 29 }).day",
            29,
        ),
    ]);
}
