//! This module implements the global `Intl.DurationFormat` object.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!  - [MDN documentation][mdn]
//!
//! [spec]: https://tc39.es/ecma402/#durationformat-objects
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/DurationFormat

use std::cell::Cell;

use boa_gc::{Finalize, Trace};
// Formatting follows the spec literally (on `%Intl.NumberFormat%` and `%Intl.ListFormat%`)
// rather than ICU4X's `DurationFormatter`, whose buffer-provider constructor panics on
// unit ids and whose option validation mis-defaults the digital style's hours.
use icu_decimal::{
    DecimalFormatter, DecimalFormatterPreferences, options::DecimalFormatterOptions,
    preferences::NumberingSystem, provider::DecimalDigitsV1,
};
use icu_experimental::duration::provider::DigitalDurationDataV1;
use icu_locale::{Locale, extensions::unicode::Value};
use icu_provider::{DataMarker, DataMarkerAttributes, DynamicDataProvider, buf::BufferMarker};

use crate::{
    Context, JsArgs, JsData, JsExpect, JsNativeError, JsResult, JsString, JsValue,
    builtins::{
        Array, BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject, OrdinaryObject,
        options::{get_option, get_options_object},
    },
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    js_string,
    object::{JsObject, internal_methods::get_prototype_from_constructor},
    property::Attribute,
    realm::Realm,
    string::StaticJsStrings,
    symbol::JsSymbol,
};

use super::{
    Service,
    locale::{canonicalize_locale_list, filter_locales, resolve_locale},
    options::{IntlOptions, get_number_option},
};

mod format;
mod options;
mod record;

use format::Part;
use options::{
    BaseStyleOption, UNITS, UnitOptions, UnitStyle, get_base_style, is_unicode_type_sequence,
    range_error, resolve_unit_options,
};
use record::to_duration_record;

#[derive(Debug, Trace, Finalize, JsData)]
// Safety: `DurationFormat` only contains non-traceable types.
#[boa_gc(unsafe_empty_trace)]
pub(crate) struct DurationFormat {
    locale: Locale,
    numbering_system: NumberingSystem,
    style: BaseStyleOption,
    /// `[[<Unit>Style]]` / `[[<Unit>Display]]` (true = "always"), in `UNITS` order.
    units: UnitOptions,
    fractional_digits: Option<u8>,
}

impl Service for DurationFormat {
    type LangMarker = DigitalDurationDataV1;

    type Preferences = DecimalFormatterPreferences;
}

impl IntrinsicObject for DurationFormat {
    fn init(realm: &Realm) {
        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .static_method(
                Self::supported_locales_of,
                js_string!("supportedLocalesOf"),
                1,
            )
            .property(
                JsSymbol::to_string_tag(),
                js_string!("Intl.DurationFormat"),
                Attribute::CONFIGURABLE,
            )
            .method(Self::format, js_string!("format"), 1)
            .method(Self::format_to_parts, js_string!("formatToParts"), 1)
            .method(Self::resolved_options, js_string!("resolvedOptions"), 0)
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for DurationFormat {
    const NAME: JsString = StaticJsStrings::DURATION_FORMAT;
}

impl BuiltInConstructor for DurationFormat {
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 4;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 1;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::duration_format;

    /// [`Intl.DurationFormat ( [ locales [ , options ] ] )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DurationFormat
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. If NewTarget is undefined, throw a TypeError exception.
        if new_target.is_undefined() {
            return Err(JsNativeError::typ()
                .with_message("cannot call `Intl.DurationFormat` constructor without `new`")
                .into());
        }

        // 3. Let requestedLocales be ? CanonicalizeLocaleList(locales).
        let requested_locales = canonicalize_locale_list(args.get_or_undefined(0), context)?;
        // 4. Let options be ? GetOptionsObject(options).
        let options = get_options_object(args.get_or_undefined(1))?;

        // 5. Let matcher be ? GetOption(options, "localeMatcher", string, « "lookup", "best fit" », "best fit").
        let matcher =
            get_option(&options, js_string!("localeMatcher"), context)?.unwrap_or_default();

        // 6. Let numberingSystem be ? GetOption(options, "numberingSystem", string, empty, undefined).
        // 7. If numberingSystem is not undefined and does not match the type sequence, throw a RangeError.
        let requested_nu = if let Some(nu) =
            get_option::<JsString>(&options, js_string!("numberingSystem"), context)?
        {
            let s = nu.to_std_string_escaped();
            if !is_unicode_type_sequence(&s) {
                return Err(range_error("invalid numberingSystem"));
            }
            Value::try_from_str(&s)
                .ok()
                .and_then(|v| NumberingSystem::try_from(v).ok())
        } else {
            None
        };

        let mut intl_options = IntlOptions {
            matcher,
            preferences: {
                let mut prefs = DecimalFormatterPreferences::default();
                prefs.numbering_system = requested_nu;
                prefs
            },
        };

        // 10. Let r be ResolveLocale(...).
        let locale = resolve_locale::<Self>(
            requested_locales,
            &mut intl_options,
            context.intl_provider(),
        )?;

        let numbering_system = if let Some(nu) = intl_options.preferences.numbering_system {
            nu
        } else {
            resolve_default_numbering_system(&locale, context)
        };

        // 14. Let style be ? GetOption(options, "style", string, « "long", "short", "narrow", "digital" », "short").
        let style = get_base_style(&options, context)?;

        // 16-17. GetDurationUnitOptions for each row of Table 20, in table order.
        let units = resolve_unit_options(&options, style, context)?;

        // 18. Set durationFormat.[[FractionalDigits]] to ? GetNumberOption(options, "fractionalDigits", 0, 9, undefined).
        let fractional_digits =
            get_number_option(&options, js_string!("fractionalDigits"), 0u8, 9u8, context)?;

        // 2. Let durationFormat be ? OrdinaryCreateFromConstructor(NewTarget, "%Intl.DurationFormatPrototype%", ...).
        let prototype = get_prototype_from_constructor(
            new_target,
            StandardConstructors::duration_format,
            context,
        )?;
        let duration_format = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            prototype,
            Self {
                locale,
                numbering_system,
                style,
                units,
                fractional_digits,
            },
        );

        // 19. Return durationFormat.
        Ok(duration_format.into())
    }
}

fn this_duration_format<'a>(
    object: Option<&'a JsObject>,
    method: &str,
) -> JsResult<crate::object::Ref<'a, DurationFormat>> {
    object
        .and_then(JsObject::downcast_ref::<DurationFormat>)
        .ok_or_else(|| {
            JsNativeError::typ()
                .with_message(format!(
                    "`{method}` can only be called on an `Intl.DurationFormat` object"
                ))
                .into()
        })
}

impl DurationFormat {
    /// [`Intl.DurationFormat.supportedLocalesOf ( locales [ , options ] )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DurationFormat.supportedLocalesOf
    fn supported_locales_of(
        _: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let requested_locales = canonicalize_locale_list(args.get_or_undefined(0), context)?;
        filter_locales::<Self>(requested_locales, args.get_or_undefined(1), context)
            .map(JsValue::from)
    }

    fn formatted_parts(
        this: &JsValue,
        args: &[JsValue],
        method: &str,
        context: &mut Context,
    ) -> JsResult<Vec<Part>> {
        let object = this.as_object();
        let df = this_duration_format(object.as_ref(), method)?;
        let snapshot = Self {
            locale: df.locale.clone(),
            numbering_system: df.numbering_system,
            style: df.style,
            units: df.units,
            fractional_digits: df.fractional_digits,
        };
        drop(df);
        let record = to_duration_record(args.get_or_undefined(0), context)?;
        let elements = snapshot.partition(&record, context)?;
        snapshot.list_parts(elements, context)
    }

    /// [`Intl.DurationFormat.prototype.format ( duration )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DurationFormat.prototype.format
    fn format(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let parts = Self::formatted_parts(this, args, "format", context)?;
        let formatted = parts.iter().map(|p| p.1.as_str()).collect::<String>();
        Ok(js_string!(formatted).into())
    }

    /// [`Intl.DurationFormat.prototype.formatToParts ( duration )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DurationFormat.prototype.formatToParts
    fn format_to_parts(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let parts = Self::formatted_parts(this, args, "formatToParts", context)?;
        let mut result = Vec::with_capacity(parts.len());
        for (kind, value, unit) in parts {
            let part = context
                .intrinsics()
                .templates()
                .ordinary_object()
                .create(OrdinaryObject, vec![]);
            part.create_data_property_or_throw(js_string!("type"), js_string!(kind), context)
                .js_expect("operation must not fail per the spec")?;
            part.create_data_property_or_throw(js_string!("value"), js_string!(value), context)
                .js_expect("operation must not fail per the spec")?;
            if let Some(unit) = unit {
                part.create_data_property_or_throw(js_string!("unit"), js_string!(unit), context)
                    .js_expect("operation must not fail per the spec")?;
            }
            result.push(JsValue::from(part));
        }
        Ok(Array::create_array_from_list(result, context).into())
    }

    /// [`Intl.DurationFormat.prototype.resolvedOptions ( )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DurationFormat.prototype.resolvedOptions
    fn resolved_options(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let object = this.as_object();
        let df = this_duration_format(object.as_ref(), "resolvedOptions")?;
        let locale = df.locale.to_string();
        let numbering_system = df.numbering_system.as_str().to_owned();
        let style = df.style;
        let units = df.units;
        let fractional_digits = df.fractional_digits;
        drop(df);

        let options = context
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, vec![]);
        let set = |key: &str, value: JsValue, context: &mut Context| {
            options
                .create_data_property_or_throw(js_string!(key), value, context)
                .js_expect("operation must not fail per the spec")
                .map(|_| ())
        };
        set("locale", js_string!(locale).into(), context)?;
        set(
            "numberingSystem",
            js_string!(numbering_system).into(),
            context,
        )?;
        set("style", js_string!(style.as_str()).into(), context)?;
        for (index, (unit, _, _)) in UNITS.iter().enumerate() {
            let (unit_style, always) = units[index];
            // A fractional sub-second unit reports as "numeric".
            let reported = if unit_style == UnitStyle::Fractional {
                UnitStyle::Numeric
            } else {
                unit_style
            };
            set(unit, js_string!(reported.as_str()).into(), context)?;
            set(
                &format!("{unit}Display"),
                js_string!(if always { "always" } else { "auto" }).into(),
                context,
            )?;
        }
        if let Some(digits) = fractional_digits {
            set("fractionalDigits", JsValue::from(digits), context)?;
        }
        Ok(options.into())
    }
}

fn resolve_default_numbering_system(locale: &Locale, context: &Context) -> NumberingSystem {
    struct RequestInspector<'a> {
        inner: &'a dyn DynamicDataProvider<BufferMarker>,
        nu: Cell<Option<Box<DataMarkerAttributes>>>,
    }
    impl DynamicDataProvider<BufferMarker> for RequestInspector<'_> {
        fn load_data(
            &self,
            marker: icu_provider::DataMarkerInfo,
            req: icu_provider::DataRequest<'_>,
        ) -> Result<icu_provider::DataResponse<BufferMarker>, icu_provider::DataError> {
            if marker.id == DecimalDigitsV1::INFO.id {
                self.nu.set(Some(req.id.marker_attributes.to_owned()));
            }
            self.inner.load_data(marker, req)
        }
    }

    let inspector = RequestInspector {
        inner: context.intl_provider().erased_provider(),
        nu: Cell::new(None),
    };
    drop(DecimalFormatter::try_new_with_buffer_provider(
        &inspector,
        locale.into(),
        DecimalFormatterOptions::default(),
    ));
    inspector
        .nu
        .into_inner()
        .and_then(|nu| Value::try_from_str(&nu).ok())
        .and_then(|v| NumberingSystem::try_from(v).ok())
        .unwrap_or_else(|| {
            NumberingSystem::try_from(icu_locale::extensions_unicode_value!("latn"))
                .expect("latn is a valid numbering system")
        })
}
