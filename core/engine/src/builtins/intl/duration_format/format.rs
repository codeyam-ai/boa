//! Formatting for `Intl.DurationFormat`: [`PartitionDurationFormatPattern`][spec] on
//! `%Intl.NumberFormat%` and `%Intl.ListFormat%`.
//!
//! [spec]: https://tc39.es/ecma402/#sec-partitiondurationformatpattern

use fixed_decimal::Decimal;

use crate::{
    Context, JsNativeError, JsResult, JsValue,
    builtins::{Array, intl::NumberFormat},
    js_string,
    object::JsObject,
};

use super::{
    DurationFormat,
    options::{BaseStyleOption, UnitStyle},
    record::DurationRecord,
};

/// A `formatToParts` entry: `(type, value, unit)`.
pub(super) type Part = (String, String, Option<&'static str>);

/// The singular `Intl.NumberFormat` unit of a duration field.
const fn singular(index: usize) -> &'static str {
    match index {
        0 => "year",
        1 => "month",
        2 => "week",
        3 => "day",
        4 => "hour",
        5 => "minute",
        6 => "second",
        7 => "millisecond",
        8 => "microsecond",
        _ => "nanosecond",
    }
}

/// Computes `value` plus the smaller units down to nanoseconds as an exact mathematical
/// decimal string (with no trailing fractional zeros), plus whether the combined value is zero.
fn with_fraction(record: &DurationRecord, index: usize) -> (String, bool) {
    let exponent = (9 - index as u32) * 3; // digits below the unit: 9, 6 or 3
    let mut total: i128 = 0;
    for (i, value) in record.values.iter().enumerate().skip(index) {
        total += value.abs() * 10i128.pow(3 * (9 - i as u32));
    }
    if total == 0 {
        return ("0".to_owned(), true);
    }
    let unit = 10i128.pow(exponent);
    let whole = total / unit;
    let fraction = total % unit;
    let frac_str = format!("{fraction:0width$}", width = exponent as usize);
    let frac_trimmed = frac_str.trim_end_matches('0');
    let text = if frac_trimmed.is_empty() {
        whole.to_string()
    } else {
        format!("{whole}.{frac_trimmed}")
    };
    (text, false)
}

/// Formats `decimal` using `%Intl.NumberFormat%(locale, options)` directly and returns
/// `(type, value, Some(unit))` parts.
fn format_number_parts(
    locale: &str,
    options: &[(&str, JsValue)],
    mut decimal: Decimal,
    unit: &'static str,
    context: &mut Context,
) -> JsResult<Vec<Part>> {
    let opts = JsObject::with_null_proto();
    for (key, val) in options {
        opts.create_data_property_or_throw(js_string!(*key), val.clone(), context)?;
    }
    let nf = NumberFormat::new(&js_string!(locale).into(), &opts.into(), context)?;
    let raw_parts = nf.format_parts(&mut decimal);
    Ok(raw_parts
        .into_iter()
        .map(|(kind, val)| (kind.to_owned(), val, Some(unit)))
        .collect())
}

impl DurationFormat {
    /// [`PartitionDurationFormatPattern ( durationFormat, duration )`][spec]: the list
    /// elements, each as its parts.
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-partitiondurationformatpattern
    pub(super) fn partition(
        &self,
        record: &DurationRecord,
        context: &mut Context,
    ) -> JsResult<Vec<Vec<Part>>> {
        let locale = self.locale.to_string();
        let numbering_system = self.numbering_system.as_str();
        let time_separator = ":";

        let mut elements: Vec<Vec<Part>> = Vec::new();
        let mut need_separator = false;
        let mut display_negative_sign = true;

        for index in 0..10 {
            let (style, always) = self.units[index];
            if style == UnitStyle::Fractional {
                continue;
            }

            let mut options: Vec<(&'static str, JsValue)> = Vec::new();
            let mut done = false;

            let fractional_next = (6..=8).contains(&index)
                && self
                    .units
                    .get(index + 1)
                    .is_some_and(|u| u.0 == UnitStyle::Fractional);

            let (abs_str, is_zero) = if fractional_next {
                let digits = self.fractional_digits;
                options.push(("maximumFractionDigits", digits.map_or(9, i32::from).into()));
                options.push(("minimumFractionDigits", digits.map_or(0, i32::from).into()));
                options.push(("roundingMode", js_string!("trunc").into()));
                done = true;
                with_fraction(record, index)
            } else {
                let v = record.values[index];
                (v.abs().to_string(), v == 0)
            };

            // Display zero numeric minutes when hours were displayed and seconds (or
            // sub-seconds) will be displayed.
            let display_required = index == 5
                && need_separator
                && (self.units[6].1
                    || record.values[6] != 0
                    || record.values[7] != 0
                    || record.values[8] != 0
                    || record.values[9] != 0);

            if !is_zero || always || display_required {
                let signed_str = if display_negative_sign {
                    display_negative_sign = false;
                    if record.negative {
                        format!("-{abs_str}")
                    } else {
                        abs_str
                    }
                } else {
                    options.push(("signDisplay", js_string!("never").into()));
                    abs_str
                };

                let decimal = Decimal::try_from_str(&signed_str).map_err(|e| {
                    JsNativeError::range().with_message(format!("invalid decimal value: {e}"))
                })?;

                options.push(("numberingSystem", js_string!(numbering_system).into()));

                if style == UnitStyle::TwoDigit {
                    options.push(("minimumIntegerDigits", 2.into()));
                }

                if matches!(style, UnitStyle::Numeric | UnitStyle::TwoDigit) {
                    options.push(("useGrouping", false.into()));
                } else {
                    options.push(("style", js_string!("unit").into()));
                    options.push(("unit", js_string!(singular(index)).into()));
                    options.push(("unitDisplay", js_string!(style.as_str()).into()));
                }

                let parts =
                    format_number_parts(&locale, &options, decimal, singular(index), context)?;

                if !need_separator {
                    if matches!(style, UnitStyle::Numeric | UnitStyle::TwoDigit) {
                        need_separator = true;
                    }
                    elements.push(parts);
                } else if let Some(last) = elements.last_mut() {
                    last.push(("literal".to_owned(), time_separator.to_owned(), None));
                    last.extend(parts);
                }
            }

            if done {
                break;
            }
        }
        Ok(elements)
    }

    /// Joins the list elements with `%Intl.ListFormat%(locale, { type: "unit", style })`,
    /// returning the parts of the whole.
    pub(super) fn list_parts(
        &self,
        elements: Vec<Vec<Part>>,
        context: &mut Context,
    ) -> JsResult<Vec<Part>> {
        if elements.is_empty() {
            return Ok(Vec::new());
        }
        let strings = elements
            .iter()
            .map(|parts| js_string!(parts.iter().map(|p| p.1.as_str()).collect::<String>()).into())
            .collect::<Vec<JsValue>>();
        let opts = JsObject::with_null_proto();
        opts.create_data_property_or_throw(js_string!("type"), js_string!("unit"), context)?;
        let style = match self.style {
            BaseStyleOption::Digital => "short",
            other => other.as_str(),
        };
        opts.create_data_property_or_throw(js_string!("style"), js_string!(style), context)?;
        let constructor = context
            .intrinsics()
            .constructors()
            .list_format()
            .constructor();
        let lf = constructor.construct(
            &[js_string!(self.locale.to_string()).into(), opts.into()],
            None,
            context,
        )?;
        let list = Array::create_array_from_list(strings, context);
        let format_to_parts = lf.get(js_string!("formatToParts"), context)?;
        let format_to_parts = format_to_parts.as_callable().ok_or_else(|| {
            JsNativeError::typ().with_message("ListFormat.formatToParts is not callable")
        })?;
        let list_parts = format_to_parts.call(&lf.into(), &[list.into()], context)?;
        let list_parts = list_parts.as_object().ok_or_else(|| {
            JsNativeError::typ().with_message("formatToParts must return an array")
        })?;
        let length = list_parts.length_of_array_like(context)?;
        let mut elements = elements.into_iter();
        let mut result = Vec::new();
        for i in 0..length {
            let part = list_parts.get(i, context)?;
            let Some(part) = part.as_object() else {
                continue;
            };
            let kind = part.get(js_string!("type"), context)?.to_string(context)?;
            if kind.to_std_string_escaped() == "element" {
                if let Some(element) = elements.next() {
                    result.extend(element);
                }
            } else {
                let value = part.get(js_string!("value"), context)?.to_string(context)?;
                result.push(("literal".to_owned(), value.to_std_string_escaped(), None));
            }
        }
        Ok(result)
    }
}
