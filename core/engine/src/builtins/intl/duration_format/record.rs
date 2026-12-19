//! [`ToDurationRecord`][spec]: reading a duration-like object, `Temporal.Duration`, or
//! ISO-8601 duration string for `Intl.DurationFormat`.
//!
//! [spec]: https://tc39.es/ecma402/#sec-todurationrecord

use crate::{Context, JsNativeError, JsResult, JsValue, js_string, object::JsObject};

use super::options::range_error;

/// A duration record: the ten fields in `UNITS` order (exact integers, one shared sign).
#[derive(Debug, Clone, Copy)]
pub(super) struct DurationRecord {
    pub(super) values: [i128; 10],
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

#[cfg(feature = "temporal")]
fn from_temporal_duration(d: &temporal_rs::Duration) -> JsResult<DurationRecord> {
    let values: [i128; 10] = [
        i128::from(d.years()),
        i128::from(d.months()),
        i128::from(d.weeks()),
        i128::from(d.days()),
        i128::from(d.hours()),
        i128::from(d.minutes()),
        i128::from(d.seconds()),
        i128::from(d.milliseconds()),
        d.microseconds(),
        d.nanoseconds(),
    ];
    let negative = validate_duration(&values)?;
    Ok(DurationRecord { values, negative })
}

/// [`ToDurationRecord ( input )`][spec].
///
/// [spec]: https://tc39.es/ecma402/#sec-todurationrecord
pub(super) fn to_duration_record(
    input: &JsValue,
    context: &mut Context,
) -> JsResult<DurationRecord> {
    // 1. If input is not an Object:
    let Some(object) = input.as_object() else {
        if let Some(s) = input.as_string() {
            #[cfg(feature = "temporal")]
            {
                let text = s.to_std_string_escaped();
                let dur = temporal_rs::Duration::from_utf8(text.as_bytes()).map_err(|e| {
                    range_error(format!("Intl.DurationFormat: invalid duration string: {e}"))
                })?;
                return from_temporal_duration(&dur);
            }
            #[cfg(not(feature = "temporal"))]
            {
                let _ = s;
                return Err(range_error(
                    "Intl.DurationFormat: duration strings are not supported",
                ));
            }
        }
        return Err(JsNativeError::typ()
            .with_message("Intl.DurationFormat: the duration must be an object")
            .into());
    };

    // Fast path for Temporal.Duration: read internal slots directly without invoking
    // user-overridden prototype getters.
    #[cfg(feature = "temporal")]
    if let Some(dur) = object.downcast_ref::<crate::builtins::temporal::Duration>() {
        return from_temporal_duration(&dur.inner);
    }

    let values = read_duration_fields(&object, context)?;
    let negative = validate_duration(&values)?;
    Ok(DurationRecord { values, negative })
}

/// Read the ten duration fields (`READ_ORDER`), each integral; at least one must be present.
#[allow(
    clippy::float_cmp,
    reason = "integrality is an exact comparison by definition"
)]
fn read_duration_fields(object: &JsObject, context: &mut Context) -> JsResult<[i128; 10]> {
    let mut values = [0i128; 10];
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
        if number.abs() >= 1e30 {
            return Err(range_error("Intl.DurationFormat: duration out of range"));
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            values[index] = number as i128;
        }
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
fn validate_duration(values: &[i128; 10]) -> JsResult<bool> {
    let negative = values.iter().any(|v| *v < 0);
    let positive = values.iter().any(|v| *v > 0);
    if negative && positive {
        return Err(range_error(
            "Intl.DurationFormat: duration fields must not have mixed signs",
        ));
    }
    if values[..3]
        .iter()
        .any(|v| v.unsigned_abs() >= (1u128 << 32))
    {
        return Err(range_error(
            "Intl.DurationFormat: duration field out of range",
        ));
    }
    // Exact nanosecond sum: must be strictly less than 2^53 seconds = 2^53 * 10^9 ns.
    const NS_PER_DAY: i128 = 86_400_000_000_000;
    const NS_PER_HOUR: i128 = 3_600_000_000_000;
    const NS_PER_MIN: i128 = 60_000_000_000;
    const NS_PER_SEC: i128 = 1_000_000_000;
    const NS_PER_MS: i128 = 1_000_000;
    const NS_PER_US: i128 = 1_000;
    const MAX_NS: u128 = (1u128 << 53) * 1_000_000_000;

    let total_ns = values[3]
        .checked_mul(NS_PER_DAY)
        .and_then(|acc| acc.checked_add(values[4].checked_mul(NS_PER_HOUR)?))
        .and_then(|acc| acc.checked_add(values[5].checked_mul(NS_PER_MIN)?))
        .and_then(|acc| acc.checked_add(values[6].checked_mul(NS_PER_SEC)?))
        .and_then(|acc| acc.checked_add(values[7].checked_mul(NS_PER_MS)?))
        .and_then(|acc| acc.checked_add(values[8].checked_mul(NS_PER_US)?))
        .and_then(|acc| acc.checked_add(values[9]));

    let Some(total_ns) = total_ns else {
        return Err(range_error("Intl.DurationFormat: duration out of range"));
    };
    if total_ns.unsigned_abs() >= MAX_NS {
        return Err(range_error("Intl.DurationFormat: duration out of range"));
    }
    Ok(negative)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record with `value` at `index` and zero elsewhere.
    fn with(index: usize, value: i128) -> [i128; 10] {
        let mut values = [0; 10];
        values[index] = value;
        values
    }

    /// One-signed durations are valid and report their sign.
    #[test]
    fn validate_duration_reports_sign() {
        assert_eq!(validate_duration(&with(4, 2)).ok(), Some(false));
        assert_eq!(validate_duration(&with(4, -2)).ok(), Some(true));
        assert_eq!(validate_duration(&[0; 10]).ok(), Some(false));
    }

    /// Mixed signs are a `RangeError`.
    #[test]
    fn validate_duration_rejects_mixed_signs() {
        let mut values = with(4, 1);
        values[5] = -1;
        assert!(validate_duration(&values).is_err());
    }

    /// Calendar fields at 2^32 and time totals at 2^53 seconds are out of range.
    #[test]
    fn validate_duration_rejects_out_of_range() {
        assert!(validate_duration(&with(0, 4_294_967_296)).is_err());
        assert!(validate_duration(&with(0, 4_294_967_295)).is_ok());
        assert!(validate_duration(&with(6, 9_007_199_254_740_992)).is_err());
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
        assert_eq!(record.values, with(5, 3));
        assert!(!record.negative);

        object
            .create_data_property_or_throw(js_string!("hours"), 1.5, context)
            .expect("plain object accepts data properties");
        assert!(to_duration_record(&object.into(), context).is_err());
        assert!(to_duration_record(&JsObject::with_null_proto().into(), context).is_err());
    }

    /// Non-objects: invalid strings are `RangeError`, non-strings are `TypeError`.
    #[test]
    fn to_duration_record_rejects_non_objects() {
        let context = &mut Context::default();
        assert!(to_duration_record(&js_string!("invalid").into(), context).is_err());
        assert!(to_duration_record(&JsValue::from(1), context).is_err());
    }
}
