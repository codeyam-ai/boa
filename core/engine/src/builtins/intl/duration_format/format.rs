//! Formatting for `Intl.DurationFormat`: [`PartitionDurationFormatPattern`][spec] on
//! `%Intl.NumberFormat%` and `%Intl.ListFormat%`.
//!
//! [spec]: https://tc39.es/ecma402/#sec-partitiondurationformatpattern

use crate::{
    Context, JsNativeError, JsResult, JsValue, builtins::Array, js_string, object::JsObject,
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

/// `value` plus the smaller units down to nanoseconds as an exact decimal string
/// (`seconds.fraction`), for a unit followed by fractional sub-second units.
fn with_fraction(record: &DurationRecord, index: usize) -> String {
    // Scale everything to nanoseconds relative to `index` (6 = s, 7 = ms, 8 = µs).
    let exponent = (9 - index as u32) * 3; // digits below the unit: 9, 6 or 3
    let mut total: i128 = 0;
    for (i, value) in record.values.iter().enumerate().skip(index) {
        #[allow(clippy::cast_possible_truncation)]
        let v = value.abs() as i128;
        total += v * 10i128.pow(3 * (9 - i as u32));
    }
    let unit = 10i128.pow(exponent);
    let whole = total / unit;
    let fraction = total % unit;
    format!("{whole}.{fraction:0width$}", width = exponent as usize)
}

/// Splits a formatted number (with its unit text) into `formatToParts` entries.
fn split_number_parts(formatted: &str, unit: &'static str, parts: &mut Vec<Part>) {
    let push = |kind: &str, text: &str, parts: &mut Vec<Part>| {
        if text.is_empty() {
            return;
        }
        if let Some(last) = parts.last_mut()
            && last.0 == kind
            && last.2 == Some(unit)
        {
            last.1.push_str(text);
            return;
        }
        parts.push((kind.to_owned(), text.to_owned(), Some(unit)));
    };
    let mut seen_decimal = false;
    let mut buffer = String::new();
    let mut buffer_kind = "";
    let mut chars = formatted.chars().peekable();
    while let Some(c) = chars.next() {
        let next_is_digit = chars.peek().is_some_and(|n| n.is_numeric());
        let kind = if c.is_numeric() {
            if seen_decimal { "fraction" } else { "integer" }
        } else if (c == '-' || c == '\u{2212}') && next_is_digit {
            "minusSign"
        } else if (c == '.' || c == ',') && next_is_digit && buffer_kind == "integer" {
            // A separator between digits: the decimal point when the value has a
            // fraction (the caller only asks for fractions on the last unit), else a group.
            if chars.clone().take_while(|n| n.is_numeric()).count() == 3 && !formatted.contains('.')
            {
                "group"
            } else {
                seen_decimal = true;
                "decimal"
            }
        } else {
            "literal"
        };
        if kind != buffer_kind && !buffer.is_empty() {
            push(buffer_kind, &buffer, parts);
            buffer.clear();
        }
        buffer_kind = kind;
        buffer.push(c);
    }
    push(buffer_kind, &buffer, parts);
}

/// Formats `value` with `%Intl.NumberFormat%(locale, options)`.
fn number_format(
    locale: &str,
    options: &[(&str, JsValue)],
    value: JsValue,
    context: &mut Context,
) -> JsResult<String> {
    let opts = JsObject::with_null_proto();
    for (key, val) in options {
        opts.create_data_property_or_throw(js_string!(*key), val.clone(), context)?;
    }
    let constructor = context
        .intrinsics()
        .constructors()
        .number_format()
        .constructor();
    let nf = constructor.construct(&[js_string!(locale).into(), opts.into()], None, context)?;
    let format = nf.get(js_string!("format"), context)?;
    let format = format
        .as_callable()
        .ok_or_else(|| JsNativeError::typ().with_message("NumberFormat.format is not callable"))?;
    let result = format.call(&nf.into(), &[value], context)?;
    Ok(result.to_string(context)?.to_std_string_escaped())
}

impl DurationFormat {
    fn number_options(sign_displayed: &mut bool) -> Vec<(&'static str, JsValue)> {
        let mut options = vec![("numberingSystem", js_string!("latn").into())];
        if *sign_displayed {
            *sign_displayed = false;
        } else {
            options.push(("signDisplay", js_string!("never").into()));
        }
        options
    }

    /// [`FormatNumericUnits`][spec]: the `h:mm:ss` group starting at `first` (4, 5 or 6).
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-formatnumericunits
    fn format_numeric_units(
        &self,
        record: &DurationRecord,
        first: usize,
        sign_displayed: &mut bool,
        context: &mut Context,
    ) -> JsResult<Vec<Part>> {
        let locale = self.locale.to_string();
        let (hours, minutes, seconds) = (record.values[4], record.values[5], record.values[6]);
        let need_fraction = self.units[7].0 == UnitStyle::Fractional;
        let sub_seconds_nonzero = record.values[7..].iter().any(|v| *v != 0.0);

        let mut show_hours = first == 4 && (hours != 0.0 || self.units[4].1);
        let mut show_seconds =
            seconds != 0.0 || self.units[6].1 || (need_fraction && sub_seconds_nonzero);
        let mut show_minutes = first <= 5 && (minutes != 0.0 || self.units[5].1);
        if first == 6 {
            show_seconds = true;
        }
        if first == 5 && !show_seconds {
            show_minutes = true;
        }
        if first == 4 && !show_minutes && !show_seconds {
            show_hours = true;
        }
        if show_hours && show_seconds {
            show_minutes = true;
        }

        let mut parts: Vec<Part> = Vec::new();
        let separator = ":";
        let negative_zero = |v: f64| if record.negative && v == 0.0 { -0.0 } else { v };

        let emit = |index: usize,
                    value: JsValue,
                    two_digit: bool,
                    fraction: bool,
                    sign_displayed: &mut bool,
                    parts: &mut Vec<Part>,
                    context: &mut Context|
         -> JsResult<()> {
            let mut options = Self::number_options(sign_displayed);
            options.push(("useGrouping", false.into()));
            if two_digit {
                options.push(("minimumIntegerDigits", 2.into()));
            }
            if fraction {
                let digits = self.fractional_digits;
                options.push(("maximumFractionDigits", digits.map_or(9, i32::from).into()));
                options.push(("minimumFractionDigits", digits.map_or(0, i32::from).into()));
                options.push(("roundingMode", js_string!("trunc").into()));
            }
            if !parts.is_empty() {
                parts.push(("literal".to_owned(), separator.to_owned(), None));
            }
            let formatted = number_format(&locale, &options, value, context)?;
            split_number_parts(&formatted, singular(index), parts);
            Ok(())
        };

        if show_hours {
            let value = JsValue::from(
                negative_zero(hours.abs()) * if record.negative { -1.0 } else { 1.0 },
            );
            let two = self.units[4].0 == UnitStyle::TwoDigit;
            emit(4, value, two, false, sign_displayed, &mut parts, context)?;
        }
        if show_minutes {
            let value = JsValue::from(
                negative_zero(minutes.abs()) * if record.negative { -1.0 } else { 1.0 },
            );
            let two = self.units[5].0 == UnitStyle::TwoDigit;
            emit(5, value, two, false, sign_displayed, &mut parts, context)?;
        }
        if show_seconds {
            let two = self.units[6].0 == UnitStyle::TwoDigit;
            let value: JsValue = if need_fraction {
                let mut s = with_fraction(record, 6);
                if record.negative {
                    s.insert(0, '-');
                }
                js_string!(s).into()
            } else {
                JsValue::from(
                    negative_zero(seconds.abs()) * if record.negative { -1.0 } else { 1.0 },
                )
            };
            emit(
                6,
                value,
                two,
                need_fraction,
                sign_displayed,
                &mut parts,
                context,
            )?;
        }
        Ok(parts)
    }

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
        let mut elements = Vec::new();
        let mut sign_displayed = true;
        let mut index = 0;
        while index < 10 {
            let (style, always) = self.units[index];
            let value = record.values[index];
            if matches!(style, UnitStyle::Numeric | UnitStyle::TwoDigit) {
                // hours, minutes or seconds start the numeric group.
                let parts =
                    self.format_numeric_units(record, index, &mut sign_displayed, context)?;
                if !parts.is_empty() {
                    elements.push(parts);
                }
                break;
            }
            if style == UnitStyle::Fractional {
                // Consumed by the preceding unit.
                index += 1;
                continue;
            }

            let mut options = Vec::new();
            let mut number: JsValue = value.into();
            let mut done = false;
            let fractional_next = (6..=8).contains(&index)
                && self
                    .units
                    .get(index + 1)
                    .is_some_and(|u| u.0 == UnitStyle::Fractional);
            let mut nonzero = value != 0.0;
            if fractional_next {
                let mut s = with_fraction(record, index);
                nonzero = s.trim_start_matches(['0', '.']).chars().any(|c| c != '0');
                if record.negative {
                    s.insert(0, '-');
                }
                number = js_string!(s).into();
                let digits = self.fractional_digits;
                options.push(("maximumFractionDigits", digits.map_or(9, i32::from).into()));
                options.push(("minimumFractionDigits", digits.map_or(0, i32::from).into()));
                options.push(("roundingMode", js_string!("trunc").into()));
                done = true;
            }
            if always || nonzero {
                options.extend(Self::number_options(&mut sign_displayed));
                if value == 0.0
                    && record.negative
                    && !options.iter().any(|o| o.0 == "signDisplay")
                    && !fractional_next
                {
                    number = (-0.0).into();
                }
                options.push(("style", js_string!("unit").into()));
                options.push(("unit", js_string!(singular(index)).into()));
                options.push(("unitDisplay", js_string!(style.as_str()).into()));
                let formatted = number_format(&locale, &options, number, context)?;
                let mut parts = Vec::new();
                split_number_parts(&formatted, singular(index), &mut parts);
                elements.push(parts);
            }
            if done {
                break;
            }
            index += 1;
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
