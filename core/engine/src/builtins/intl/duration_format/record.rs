//! [`ToDurationRecord`][spec]: reading a duration-like object for `Intl.DurationFormat`.
//!
//! [spec]: https://tc39.es/ecma402/#sec-todurationrecord

use crate::{Context, JsNativeError, JsResult, JsValue, js_string, object::JsObject};

use super::options::range_error;

/// A duration record: the ten fields in `UNITS` order (integral, one shared sign).
#[derive(Debug, Clone, Copy)]
pub(super) struct DurationRecord {
    pub(super) values: [f64; 10],
    pub(super) negative: bool,
}

/// Properties are read in alphabetical order, as `ToTemporalPartialDurationRecord` does:
/// (name, index in `UNITS` order).
const READ_ORDER: [(&str, usize); 10] = [
    ("days", 3),
    ("hours", 4),
    ("microseconds", 8),
    ("milliseconds", 7),
    ("minutes", 5),
    ("months", 1),
    ("nanoseconds", 9),
    ("seconds", 6),
    ("weeks", 2),
    ("years", 0),
];

/// [`ToDurationRecord ( input )`][spec].
///
/// [spec]: https://tc39.es/ecma402/#sec-todurationrecord
pub(super) fn to_duration_record(
    input: &JsValue,
    context: &mut Context,
) -> JsResult<DurationRecord> {
    // 1. If input is not an Object: a String is a RangeError, anything else a TypeError.
    let Some(object) = input.as_object() else {
        if input.is_string() {
            return Err(range_error(
                "Intl.DurationFormat: duration strings are not supported",
            ));
        }
        return Err(JsNativeError::typ()
            .with_message("Intl.DurationFormat: the duration must be an object")
            .into());
    };
    let values = read_duration_fields(&object, context)?;
    let negative = validate_duration(&values)?;
    Ok(DurationRecord { values, negative })
}

/// Read the ten duration fields (`READ_ORDER`), each integral; at least one must be present.
#[allow(
    clippy::float_cmp,
    reason = "integrality is an exact comparison by definition"
)]
fn read_duration_fields(object: &JsObject, context: &mut Context) -> JsResult<[f64; 10]> {
    let mut values = [0f64; 10];
    let mut any = false;
    for (name, index) in READ_ORDER {
        let value = object.get(js_string!(name), context)?;
        if value.is_undefined() {
            continue;
        }
        any = true;
        // ToIntegerIfIntegral: a non-integral (or non-finite) number is a RangeError.
        let number = value.to_number(context)?;
        if !number.is_finite() || number.trunc() != number {
            return Err(range_error(format!(
                "Intl.DurationFormat: `{name}` must be an integer"
            )));
        }
        values[index] = number;
    }
    if !any {
        return Err(JsNativeError::typ()
            .with_message("Intl.DurationFormat: the duration has no duration fields")
            .into());
    }
    Ok(values)
}

/// `IsValidDuration`: all fields share one sign and stay within range. Returns whether
/// the duration is negative.
fn validate_duration(values: &[f64; 10]) -> JsResult<bool> {
    let negative = values.iter().any(|v| *v < 0.0);
    let positive = values.iter().any(|v| *v > 0.0);
    if negative && positive {
        return Err(range_error(
            "Intl.DurationFormat: duration fields must not have mixed signs",
        ));
    }
    if values[..3].iter().any(|v| v.abs() >= 4_294_967_296.0) {
        return Err(range_error(
            "Intl.DurationFormat: duration field out of range",
        ));
    }
    let normalized_seconds = values[3] * 86_400.0
        + values[4] * 3_600.0
        + values[5] * 60.0
        + values[6]
        + values[7] / 1e3
        + values[8] / 1e6
        + values[9] / 1e9;
    if normalized_seconds.abs() >= 9_007_199_254_740_992.0 {
        return Err(range_error("Intl.DurationFormat: duration out of range"));
    }
    Ok(negative)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record with `value` at `index` and zero elsewhere.
    fn with(index: usize, value: f64) -> [f64; 10] {
        let mut values = [0.0; 10];
        values[index] = value;
        values
    }

    /// One-signed durations are valid and report their sign.
    #[test]
    fn validate_duration_reports_sign() {
        assert_eq!(validate_duration(&with(4, 2.0)).ok(), Some(false));
        assert_eq!(validate_duration(&with(4, -2.0)).ok(), Some(true));
        assert_eq!(validate_duration(&[0.0; 10]).ok(), Some(false));
    }

    /// Mixed signs are a `RangeError`.
    #[test]
    fn validate_duration_rejects_mixed_signs() {
        let mut values = with(4, 1.0);
        values[5] = -1.0;
        assert!(validate_duration(&values).is_err());
    }

    /// Calendar fields at 2^32 and time totals at 2^53 seconds are out of range.
    #[test]
    fn validate_duration_rejects_out_of_range() {
        assert!(validate_duration(&with(0, 4_294_967_296.0)).is_err());
        assert!(validate_duration(&with(0, 4_294_967_295.0)).is_ok());
        assert!(validate_duration(&with(6, 9_007_199_254_740_992.0)).is_err());
    }

    /// Fields land at their `UNITS` index; non-integers and empty objects are rejected.
    #[test]
    fn to_duration_record_reads_fields() {
        let context = &mut Context::default();
        let object = JsObject::with_null_proto();
        object
            .create_data_property_or_throw(js_string!("minutes"), 3, context)
            .expect("plain object accepts data properties");
        let record = to_duration_record(&object.clone().into(), context).expect("valid duration");
        assert_eq!(record.values, with(5, 3.0));
        assert!(!record.negative);

        object
            .create_data_property_or_throw(js_string!("hours"), 1.5, context)
            .expect("plain object accepts data properties");
        assert!(to_duration_record(&object.into(), context).is_err());
        assert!(to_duration_record(&JsObject::with_null_proto().into(), context).is_err());
    }

    /// Non-objects are rejected: strings as `RangeError`, others as `TypeError`.
    #[test]
    fn to_duration_record_rejects_non_objects() {
        let context = &mut Context::default();
        assert!(to_duration_record(&js_string!("PT1H").into(), context).is_err());
        assert!(to_duration_record(&JsValue::from(1), context).is_err());
    }
}
