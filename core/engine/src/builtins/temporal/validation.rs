//! Spec-exact ISO-8601 grammar & range validation helpers layered over `temporal_rs` / `ixdtf`.

use std::borrow::Cow;

use crate::{JsNativeError, JsResult};

/// `2^53 * 10^9` nanoseconds — exclusive upper bound for valid Temporal Duration time fields.
const MAX_SAFE_NS: u128 = 9_007_199_254_740_992_000_000_000;
const NS_PER_SECOND: u128 = 1_000_000_000;
const NS_PER_MINUTE: u128 = 60 * NS_PER_SECOND;
const NS_PER_HOUR: u128 = 60 * NS_PER_MINUTE;
const NS_PER_DAY: u128 = 24 * NS_PER_HOUR;

/// Validates a `TemporalDurationString` against the exact ES2026 grammar and range bounds
/// before delegating to `temporal_rs::Duration::from_utf8`.
///
/// Specifically closes two `temporal_rs`/`ixdtf` gaps:
/// 1. Duplicate duration designators (e.g. `"P1M2M"`, `"PT1H2H"`) and empty `"P"`.
/// 2. `u64 -> i64` wraparound on values >= `2^63` (e.g. `"P18446744073709551615D"`).
pub(crate) fn validate_duration_string(s: &str) -> JsResult<()> {
    let bytes = s.as_bytes();
    let mut i = 0;

    // Optional sign: '+', '-', or Unicode minus U+2212 (E2 88 92).
    if i < bytes.len() {
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
        } else if bytes[i..].starts_with("\u{2212}".as_bytes()) {
            i += 3;
        }
    }

    // Required 'P' or 'p'.
    if i >= bytes.len() || !matches!(bytes[i], b'P' | b'p') {
        return Err(JsNativeError::range()
            .with_message("Invalid Temporal.Duration string")
            .into());
    }
    i += 1;

    let mut has_any = false;
    let mut days: u128 = 0;

    // Optional date duration part (before 'T'/'t').
    let mut prev_date_unit: u8 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        let mut val: u128 = 0;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add(u128::from(bytes[i] - b'0')))
                .ok_or_else(|| {
                    JsNativeError::range().with_message("Duration field exceeds valid range")
                })?;
            i += 1;
        }

        if i >= bytes.len() {
            return Err(JsNativeError::range()
                .with_message("Invalid Temporal.Duration string")
                .into());
        }

        let unit = match bytes[i] {
            b'Y' | b'y' => 1,
            b'M' | b'm' => 2,
            b'W' | b'w' => 3,
            b'D' | b'd' => 4,
            _ => {
                return Err(JsNativeError::range()
                    .with_message("Invalid Temporal.Duration date designator")
                    .into());
            }
        };
        i += 1;

        if unit <= prev_date_unit {
            return Err(JsNativeError::range()
                .with_message("Duplicate or out-of-order Temporal.Duration date unit")
                .into());
        }
        prev_date_unit = unit;
        has_any = true;

        if unit < 4 {
            if val > u128::from(u32::MAX) {
                return Err(JsNativeError::range()
                    .with_message("Duration date component exceeds 2^32 - 1")
                    .into());
            }
        } else {
            days = val;
        }
    }

    let mut hours: u128 = 0;
    let mut minutes: u128 = 0;
    let mut seconds: u128 = 0;
    let mut frac_ns: u128 = 0;

    // Optional time duration part starting with 'T'/'t'.
    if i < bytes.len() && matches!(bytes[i], b'T' | b't') {
        i += 1;
        if i >= bytes.len() || !bytes[i].is_ascii_digit() {
            return Err(JsNativeError::range()
                .with_message(
                    "Temporal.Duration time designator must be followed by a time component",
                )
                .into());
        }

        let mut prev_time_unit: u8 = 0;
        let mut saw_fraction = false;

        while i < bytes.len() && bytes[i].is_ascii_digit() {
            if saw_fraction {
                return Err(JsNativeError::range()
                    .with_message("No time units allowed after a fractional Temporal.Duration unit")
                    .into());
            }

            let mut val: u128 = 0;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(u128::from(bytes[i] - b'0')))
                    .ok_or_else(|| {
                        JsNativeError::range().with_message("Duration field exceeds valid range")
                    })?;
                i += 1;
            }

            let mut frac_9: u128 = 0;
            if i < bytes.len() && matches!(bytes[i], b'.' | b',') {
                i += 1;
                let mut frac_digits: u32 = 0;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    if frac_digits >= 9 {
                        return Err(JsNativeError::range()
                            .with_message("Temporal.Duration fractional part exceeds 9 digits")
                            .into());
                    }
                    frac_9 = frac_9 * 10 + u128::from(bytes[i] - b'0');
                    frac_digits += 1;
                    i += 1;
                }
                if frac_digits == 0 {
                    return Err(JsNativeError::range()
                        .with_message(
                            "Temporal.Duration decimal separator must be followed by digits",
                        )
                        .into());
                }
                frac_9 *= 10_u128.pow(9 - frac_digits);
                saw_fraction = true;
            }

            if i >= bytes.len() {
                return Err(JsNativeError::range()
                    .with_message("Invalid Temporal.Duration time designator")
                    .into());
            }

            let unit = match bytes[i] {
                b'H' | b'h' => 1,
                b'M' | b'm' => 2,
                b'S' | b's' => 3,
                _ => {
                    return Err(JsNativeError::range()
                        .with_message("Invalid Temporal.Duration time designator")
                        .into());
                }
            };
            i += 1;

            if unit <= prev_time_unit {
                return Err(JsNativeError::range()
                    .with_message("Duplicate or out-of-order Temporal.Duration time unit")
                    .into());
            }
            prev_time_unit = unit;
            has_any = true;

            match unit {
                1 => {
                    hours = val;
                    frac_ns = frac_9 * 3_600;
                }
                2 => {
                    minutes = val;
                    frac_ns = frac_9 * 60;
                }
                3 => {
                    seconds = val;
                    frac_ns = frac_9;
                }
                _ => unreachable!(),
            }
        }
    }

    if !has_any || i != bytes.len() {
        return Err(JsNativeError::range()
            .with_message("Invalid Temporal.Duration string")
            .into());
    }

    // Exact ES2026 normalizedSeconds < 2^53 check in integer nanoseconds.
    let total_ns = days
        .saturating_mul(NS_PER_DAY)
        .saturating_add(hours.saturating_mul(NS_PER_HOUR))
        .saturating_add(minutes.saturating_mul(NS_PER_MINUTE))
        .saturating_add(seconds.saturating_mul(NS_PER_SECOND))
        .saturating_add(frac_ns);

    if total_ns >= MAX_SAFE_NS {
        return Err(JsNativeError::range()
            .with_message("Temporal.Duration exceeds maximum representable range")
            .into());
    }

    Ok(())
}

/// Validates RFC 9557 / Temporal bracketed time zone annotations in an ISO-8601 string.
///
/// Specifically enforces that every `/`‑separated `TimeZoneIANANameComponent` starts with
/// `TZLeadingChar` (`A-Za-z_.`) rather than a digit (rejecting e.g. `[Bad/IANA/00]`).
pub(crate) fn validate_iso_annotations(s: &str) -> JsResult<()> {
    let Some(open) = s.find('[') else {
        return Ok(());
    };
    let rest = &s[open + 1..];
    let Some(close) = rest.find(']') else {
        return Err(JsNativeError::range()
            .with_message("Unterminated bracket annotation in Temporal ISO string")
            .into());
    };
    let mut content = &rest[..close];
    if let Some(stripped) = content.strip_prefix('!') {
        content = stripped;
    }

    // If the first annotation contains '=', it is a key=value annotation (e.g. [u-ca=...]),
    // not a time zone annotation.
    if content.contains('=') {
        return Ok(());
    }

    // Offset time zone annotation (e.g. [+01:00], [-05:00], [\u{2212}05:00]) is validated by ixdtf.
    if content.starts_with('+') || content.starts_with('-') || content.starts_with('\u{2212}') {
        return Ok(());
    }

    // Otherwise it must be a syntactically valid TimeZoneIANAName.
    if content.is_empty() {
        return Err(JsNativeError::range()
            .with_message("Empty time zone annotation in Temporal ISO string")
            .into());
    }

    for component in content.split('/') {
        let bytes = component.as_bytes();
        if bytes.is_empty() || component == "." || component == ".." {
            return Err(JsNativeError::range()
                .with_message("Invalid time zone IANA name component")
                .into());
        }
        let first = bytes[0];
        if !(first.is_ascii_alphabetic() || first == b'_' || first == b'.') {
            return Err(JsNativeError::range()
                .with_message("Time zone IANA name component must start with TZLeadingChar")
                .into());
        }
        if !bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'))
        {
            return Err(JsNativeError::range()
                .with_message("Invalid character in time zone IANA name")
                .into());
        }
    }

    Ok(())
}

/// Validates and disambiguates a `TemporalTimeString` per ES2026 `ParseTemporalTimeString`.
///
/// Rejects strings ambiguous with `DateSpecYearMonth` or `DateSpecMonthDay` unless prefixed
/// with `T`/`t`, and prepends `T` to unambiguous bare time strings (such as `"2020-0101"` or
/// `"0230"`) so `ixdtf`'s overly broad prefix check does not falsely reject them.
pub(crate) fn normalize_plain_time_string(s: &str) -> JsResult<Cow<'_, str>> {
    validate_iso_annotations(s)?;

    let bytes = s.as_bytes();
    if bytes.is_empty() || matches!(bytes[0], b'T' | b't') {
        return Ok(Cow::Borrowed(s));
    }

    // Non-digit start (e.g. leading space, '+', '-') cannot be a bare time string.
    if !bytes[0].is_ascii_digit() {
        return Ok(Cow::Borrowed(s));
    }

    let core = s.split('[').next().unwrap_or(s);
    // Date-time strings contain a T/t/space separator before any bracket annotation.
    if core.bytes().any(|b| matches!(b, b'T' | b't' | b' ')) {
        return Ok(Cow::Borrowed(s));
    }

    if is_ambiguous_plain_time_core(core) {
        return Err(JsNativeError::range()
            .with_message("Ambiguous PlainTime string requires a leading T designator")
            .into());
    }

    Ok(Cow::Owned(format!("T{s}")))
}

fn is_ambiguous_plain_time_core(core: &str) -> bool {
    let b = core.as_bytes();
    match b.len() {
        // DateSpecMonthDay: MMDD
        4 if b.iter().all(u8::is_ascii_digit) => {
            let month = (b[0] - b'0') * 10 + (b[1] - b'0');
            let day = (b[2] - b'0') * 10 + (b[3] - b'0');
            is_valid_month_day(month, day)
        }
        // DateSpecMonthDay: MM-DD
        5 if b[2] == b'-'
            && b[0].is_ascii_digit()
            && b[1].is_ascii_digit()
            && b[3].is_ascii_digit()
            && b[4].is_ascii_digit() =>
        {
            let month = (b[0] - b'0') * 10 + (b[1] - b'0');
            let day = (b[3] - b'0') * 10 + (b[4] - b'0');
            is_valid_month_day(month, day)
        }
        // DateSpecYearMonth: YYYYMM
        6 if b.iter().all(u8::is_ascii_digit) => {
            let month = (b[4] - b'0') * 10 + (b[5] - b'0');
            (1..=12).contains(&month)
        }
        // DateSpecYearMonth: YYYY-MM
        7 if b[4] == b'-'
            && b[0..4].iter().all(u8::is_ascii_digit)
            && b[5].is_ascii_digit()
            && b[6].is_ascii_digit() =>
        {
            let month = (b[5] - b'0') * 10 + (b[6] - b'0');
            (1..=12).contains(&month)
        }
        _ => false,
    }
}

fn is_valid_month_day(month: u8, day: u8) -> bool {
    const MAX_DAYS: [u8; 12] = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    (1..=12).contains(&month) && day >= 1 && day <= MAX_DAYS[(month - 1) as usize]
}

/// Converts a finite JS number to an `i32` year for ISO-8601 `PlainMonthDay`
/// overflow resolution, preserving leap-year status when `|year| > i32::MAX`
/// instead of saturating to `i32::MAX` (an odd, non-leap year).
pub(crate) fn iso_month_day_year_from_finite(finite: temporal_rs::primitive::FiniteF64) -> i32 {
    let truncated = finite.as_inner().trunc();
    if truncated >= f64::from(i32::MIN) && truncated <= f64::from(i32::MAX) {
        truncated as i32
    } else {
        let rem = truncated.rem_euclid(400.0) as i32;
        let is_leap = rem == 0 || (rem % 4 == 0 && rem % 100 != 0);
        if is_leap { 1972 } else { 1973 }
    }
}
