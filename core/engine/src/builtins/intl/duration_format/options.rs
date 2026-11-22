//! Option resolution for `Intl.DurationFormat`: the per-unit styles and
//! [`GetDurationUnitOptions`][spec].
//!
//! [spec]: https://tc39.es/ecma402/#sec-getdurationunitoptions

use crate::{
    Context, JsError, JsNativeError, JsResult, JsString, builtins::options::get_option, js_string,
    object::JsObject,
};

/// A resolved per-unit style (`[[<Unit>Style]]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UnitStyle {
    Long,
    Short,
    Narrow,
    Numeric,
    TwoDigit,
    Fractional,
}

impl UnitStyle {
    pub(super) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "long" => Self::Long,
            "short" => Self::Short,
            "narrow" => Self::Narrow,
            "numeric" => Self::Numeric,
            "2-digit" => Self::TwoDigit,
            _ => return None,
        })
    }

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Long => "long",
            Self::Short => "short",
            Self::Narrow => "narrow",
            Self::Numeric => "numeric",
            Self::TwoDigit => "2-digit",
            Self::Fractional => "fractional",
        }
    }

    /// Whether this is one of the numeric styles (`fractional`, `numeric`, `2-digit`).
    const fn is_numeric(self) -> bool {
        matches!(self, Self::Fractional | Self::Numeric | Self::TwoDigit)
    }
}

/// The `style` option (`[[Style]]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BaseStyleOption {
    Long,
    Short,
    Narrow,
    Digital,
}

impl BaseStyleOption {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Long => "long",
            Self::Short => "short",
            Self::Narrow => "narrow",
            Self::Digital => "digital",
        }
    }
}

/// The ten duration units in table order: (name, allowed styles, digital default).
pub(super) const UNITS: [(&str, &[&str], UnitStyle); 10] = [
    ("years", &["long", "short", "narrow"], UnitStyle::Short),
    ("months", &["long", "short", "narrow"], UnitStyle::Short),
    ("weeks", &["long", "short", "narrow"], UnitStyle::Short),
    ("days", &["long", "short", "narrow"], UnitStyle::Short),
    (
        "hours",
        &["long", "short", "narrow", "numeric", "2-digit"],
        UnitStyle::Numeric,
    ),
    (
        "minutes",
        &["long", "short", "narrow", "numeric", "2-digit"],
        UnitStyle::Numeric,
    ),
    (
        "seconds",
        &["long", "short", "narrow", "numeric", "2-digit"],
        UnitStyle::Numeric,
    ),
    (
        "milliseconds",
        &["long", "short", "narrow", "numeric"],
        UnitStyle::Numeric,
    ),
    (
        "microseconds",
        &["long", "short", "narrow", "numeric"],
        UnitStyle::Numeric,
    ),
    (
        "nanoseconds",
        &["long", "short", "narrow", "numeric"],
        UnitStyle::Numeric,
    ),
];

/// A `RangeError` carrying `message`.
pub(super) fn range_error(message: impl Into<String>) -> JsError {
    JsNativeError::range().with_message(message.into()).into()
}

/// `GetOption(options, property, string, values, undefined)` over a fixed string list.
pub(super) fn get_string_option(
    options: &JsObject,
    property: &str,
    values: &[&str],
    context: &mut Context,
) -> JsResult<Option<String>> {
    let Some(value) = get_option::<JsString>(options, js_string!(property), context)? else {
        return Ok(None);
    };
    let value = value.to_std_string_escaped();
    if !values.contains(&value.as_str()) {
        return Err(range_error(format!(
            "invalid value `{value}` for option `{property}`"
        )));
    }
    Ok(Some(value))
}

/// Step 3 of `GetDurationUnitOptions`: the style of a unit whose option is undefined,
/// and whether its display then defaults to "always".
fn default_unit_style(
    unit: &str,
    digital_base: UnitStyle,
    base_style: BaseStyleOption,
    prev_style: Option<UnitStyle>,
) -> (UnitStyle, bool) {
    if base_style == BaseStyleOption::Digital {
        // a. If baseStyle is "digital": if unit is not hours/minutes/seconds, displayDefault = "auto".
        (
            digital_base,
            matches!(unit, "hours" | "minutes" | "seconds"),
        )
    } else if prev_style.is_some_and(UnitStyle::is_numeric) {
        // b.i. If prevStyle is "fractional", "numeric" or "2-digit":
        //      if unit is not minutes/seconds, displayDefault = "auto"; style = "numeric".
        (UnitStyle::Numeric, matches!(unit, "minutes" | "seconds"))
    } else {
        // b.ii. Else, displayDefault = "auto"; style = baseStyle.
        let style = match base_style {
            BaseStyleOption::Long => UnitStyle::Long,
            BaseStyleOption::Narrow => UnitStyle::Narrow,
            _ => UnitStyle::Short,
        };
        (style, false)
    }
}

/// [`GetDurationUnitOptions ( unit, options, baseStyle, stylesList, digitalBase, prevStyle, twoDigitHours )`][spec].
///
/// Returns the unit's style and whether its display is "always".
///
/// [spec]: https://tc39.es/ecma402/#sec-getdurationunitoptions
pub(super) fn get_duration_unit_options(
    options: &JsObject,
    unit: &str,
    styles: &[&str],
    digital_base: UnitStyle,
    base_style: BaseStyleOption,
    prev_style: Option<UnitStyle>,
    context: &mut Context,
) -> JsResult<(UnitStyle, bool)> {
    // 1. Let style be ? GetOption(options, unit, string, stylesList, undefined).
    // 2-3. displayDefault is "always" unless the style had to be defaulted.
    let (mut style, mut display_always_default) =
        match get_string_option(options, unit, styles, context)?
            .as_deref()
            .and_then(UnitStyle::parse)
        {
            Some(style) => (style, true),
            None => default_unit_style(unit, digital_base, base_style, prev_style),
        };

    // 4. If style is "numeric" and unit is a sub-second unit: style = "fractional", displayDefault = "auto".
    if style == UnitStyle::Numeric
        && matches!(unit, "milliseconds" | "microseconds" | "nanoseconds")
    {
        style = UnitStyle::Fractional;
        display_always_default = false;
    }

    // 5-6. Let display be ? GetOption(options, unit + "Display", string, « "auto", "always" », displayDefault).
    let display_key = format!("{unit}Display");
    let display_always =
        match get_string_option(options, &display_key, &["auto", "always"], context)?.as_deref() {
            Some("always") => true,
            Some(_) => false,
            None => display_always_default,
        };

    // 7. If display is "always" and style is "fractional", throw a RangeError exception.
    if display_always && style == UnitStyle::Fractional {
        return Err(range_error(format!(
            "`{display_key}` cannot be \"always\" for a fractional unit"
        )));
    }

    // 8. If prevStyle is "fractional" and style is not "fractional", throw a RangeError exception.
    if prev_style == Some(UnitStyle::Fractional) && style != UnitStyle::Fractional {
        return Err(range_error(format!(
            "`{unit}` must be fractional after a fractional unit"
        )));
    }

    // 9. If prevStyle is "numeric" or "2-digit", then
    if matches!(prev_style, Some(UnitStyle::Numeric | UnitStyle::TwoDigit)) {
        // a. If style is not "fractional", "numeric" or "2-digit", throw a RangeError exception.
        if !style.is_numeric() {
            return Err(range_error(format!(
                "`{unit}` must be numeric after a numeric unit"
            )));
        }
        // b. If unit is "minutes" or "seconds", set style to "2-digit".
        if matches!(unit, "minutes" | "seconds") {
            style = UnitStyle::TwoDigit;
        }
    }

    Ok((style, display_always))
}

/// Resolved `(style, display is "always")` for each unit, in `UNITS` order.
pub(super) type UnitOptions = [(UnitStyle, bool); 10];

/// Steps 16-17 of the constructor: `GetDurationUnitOptions` for every unit in table
/// order, each seeing the previous unit's style.
pub(super) fn resolve_unit_options(
    options: &JsObject,
    base_style: BaseStyleOption,
    context: &mut Context,
) -> JsResult<UnitOptions> {
    let mut prev_style: Option<UnitStyle> = None;
    let mut units = [(UnitStyle::Short, false); 10];
    for (slot, (unit, styles, digital_base)) in units.iter_mut().zip(UNITS) {
        *slot = get_duration_unit_options(
            options,
            unit,
            styles,
            digital_base,
            base_style,
            prev_style,
            context,
        )?;
        prev_style = Some(slot.0);
    }
    Ok(units)
}

/// Step 14 of the constructor: the `style` option, defaulting to "short".
pub(super) fn get_base_style(
    options: &JsObject,
    context: &mut Context,
) -> JsResult<BaseStyleOption> {
    let style = get_string_option(
        options,
        "style",
        &["long", "short", "narrow", "digital"],
        context,
    )?;
    Ok(match style.as_deref() {
        Some("long") => BaseStyleOption::Long,
        Some("narrow") => BaseStyleOption::Narrow,
        Some("digital") => BaseStyleOption::Digital,
        _ => BaseStyleOption::Short,
    })
}

/// Whether `value` matches the Unicode `type` nonterminal: `-`-separated
/// alphanumeric subtags of 3 to 8 characters.
pub(super) fn is_unicode_type_sequence(value: &str) -> bool {
    value.split('-').all(|part| {
        (3..=8).contains(&part.len()) && part.bytes().all(|b| b.is_ascii_alphanumeric())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::JsValue;

    /// An options object holding `pairs`.
    fn options_with(pairs: &[(&str, &str)], context: &mut Context) -> JsObject {
        let options = JsObject::with_null_proto();
        for (key, value) in pairs {
            options
                .create_data_property_or_throw(
                    js_string!(*key),
                    JsValue::from(js_string!(*value)),
                    context,
                )
                .expect("plain object accepts data properties");
        }
        options
    }

    /// Numbering systems must be 3-8 character alphanumeric subtags.
    #[test]
    fn unicode_type_sequence_validation() {
        assert!(is_unicode_type_sequence("latn"));
        assert!(is_unicode_type_sequence("abc-defghijk"));
        assert!(!is_unicode_type_sequence("ab"));
        assert!(!is_unicode_type_sequence("latn_"));
        assert!(!is_unicode_type_sequence("toolongvalue"));
        assert!(!is_unicode_type_sequence(""));
    }

    /// `style` defaults to short and rejects values outside its list.
    #[test]
    fn base_style_option_resolution() {
        let context = &mut Context::default();
        let empty = options_with(&[], context);
        assert_eq!(
            get_base_style(&empty, context).ok(),
            Some(BaseStyleOption::Short)
        );
        let digital = options_with(&[("style", "digital")], context);
        assert_eq!(
            get_base_style(&digital, context).ok(),
            Some(BaseStyleOption::Digital)
        );
        let bad = options_with(&[("style", "numeric")], context);
        assert!(get_base_style(&bad, context).is_err());
    }

    /// The digital style resolves the clock units to numeric/2-digit and the
    /// sub-second units to fractional.
    #[test]
    fn resolve_unit_options_digital_style() {
        let context = &mut Context::default();
        let empty = options_with(&[], context);
        let units = resolve_unit_options(&empty, BaseStyleOption::Digital, context)
            .expect("digital defaults are valid");
        assert_eq!(units[3], (UnitStyle::Short, false));
        assert_eq!(units[4], (UnitStyle::Numeric, true));
        assert_eq!(units[5], (UnitStyle::TwoDigit, true));
        assert_eq!(units[6], (UnitStyle::TwoDigit, true));
        assert_eq!(units[7], (UnitStyle::Fractional, false));
    }

    /// A word style after a numeric unit fails the whole resolution.
    #[test]
    fn resolve_unit_options_propagates_errors() {
        let context = &mut Context::default();
        let options = options_with(&[("hours", "numeric"), ("minutes", "long")], context);
        assert!(resolve_unit_options(&options, BaseStyleOption::Short, context).is_err());
    }

    const CLOCK: &[&str] = &["long", "short", "narrow", "numeric", "2-digit"];

    /// Resolve `unit` against an options object holding `pairs`.
    fn resolve(
        pairs: &[(&str, &str)],
        unit: &str,
        base_style: BaseStyleOption,
        prev_style: Option<UnitStyle>,
    ) -> JsResult<(UnitStyle, bool)> {
        let context = &mut Context::default();
        let options = JsObject::with_null_proto();
        for (key, value) in pairs {
            options
                .create_data_property_or_throw(
                    js_string!(*key),
                    JsValue::from(js_string!(*value)),
                    context,
                )
                .expect("plain object accepts data properties");
        }
        get_duration_unit_options(
            &options,
            unit,
            CLOCK,
            UnitStyle::Numeric,
            base_style,
            prev_style,
            context,
        )
    }

    /// The digital base style defaults clock units to always-displayed numeric.
    #[test]
    fn default_style_digital_uses_digital_base() {
        assert_eq!(
            default_unit_style("hours", UnitStyle::Numeric, BaseStyleOption::Digital, None),
            (UnitStyle::Numeric, true)
        );
        assert_eq!(
            default_unit_style("days", UnitStyle::Short, BaseStyleOption::Digital, None),
            (UnitStyle::Short, false)
        );
    }

    /// After a numeric unit, an unset unit becomes numeric; minutes/seconds always show.
    #[test]
    fn default_style_after_numeric_is_numeric() {
        let prev = Some(UnitStyle::Numeric);
        assert_eq!(
            default_unit_style("minutes", UnitStyle::Numeric, BaseStyleOption::Long, prev),
            (UnitStyle::Numeric, true)
        );
        assert_eq!(
            default_unit_style(
                "milliseconds",
                UnitStyle::Numeric,
                BaseStyleOption::Long,
                prev
            ),
            (UnitStyle::Numeric, false)
        );
    }

    /// Otherwise an unset unit takes the base style and an "auto" display.
    #[test]
    fn default_style_otherwise_follows_base_style() {
        for (base, expected) in [
            (BaseStyleOption::Long, UnitStyle::Long),
            (BaseStyleOption::Narrow, UnitStyle::Narrow),
            (BaseStyleOption::Short, UnitStyle::Short),
        ] {
            assert_eq!(
                default_unit_style("years", UnitStyle::Short, base, None),
                (expected, false)
            );
        }
    }

    /// An explicit style is kept and displays "always" by default.
    #[test]
    fn explicit_style_defaults_display_to_always() {
        let resolved = resolve(&[("hours", "long")], "hours", BaseStyleOption::Short, None);
        assert_eq!(resolved.ok(), Some((UnitStyle::Long, true)));
    }

    /// A numeric sub-second unit becomes fractional, and fractional cannot display "always".
    #[test]
    fn numeric_sub_second_becomes_fractional() {
        let resolved = resolve(
            &[("milliseconds", "numeric")],
            "milliseconds",
            BaseStyleOption::Short,
            None,
        );
        assert_eq!(resolved.ok(), Some((UnitStyle::Fractional, false)));
        let always = resolve(
            &[
                ("milliseconds", "numeric"),
                ("millisecondsDisplay", "always"),
            ],
            "milliseconds",
            BaseStyleOption::Short,
            None,
        );
        assert!(always.is_err());
    }

    /// After a numeric unit, minutes are forced to 2-digit and a word style is a `RangeError`.
    #[test]
    fn numeric_previous_unit_constrains_style() {
        let prev = Some(UnitStyle::Numeric);
        let minutes = resolve(&[], "minutes", BaseStyleOption::Short, prev);
        assert_eq!(minutes.ok(), Some((UnitStyle::TwoDigit, true)));
        let long = resolve(
            &[("minutes", "long")],
            "minutes",
            BaseStyleOption::Short,
            prev,
        );
        assert!(long.is_err());
    }

    /// A value outside the unit's style list is a `RangeError`.
    #[test]
    fn invalid_style_value_is_range_error() {
        let resolved = resolve(
            &[("hours", "fractional")],
            "hours",
            BaseStyleOption::Short,
            None,
        );
        assert!(resolved.is_err());
    }
}
