//! The Intl Locale Info API: `Intl.Locale.prototype.getCalendars`, `getCollations`,
//! `getHourCycles`, `getNumberingSystems`, `getTimeZones`, `getTextInfo` and `getWeekInfo`.
//!
//! More information:
//!  - [ECMAScript proposal][spec]
//!
//! [spec]: https://tc39.es/proposal-intl-locale-info/

use cow_utils::CowUtils;
use icu_calendar::{types::Weekday, week::WeekInformation};
use icu_locale::extensions_unicode_key as key;
use icu_time::zone::iana::IanaParserExtended;

use crate::{
    Context, JsExpect, JsNativeError, JsResult, JsValue,
    builtins::{Array, OrdinaryObject},
    js_string,
    object::JsObject,
};

use super::LocaleData;

/// Reads `this` as an `Intl.Locale`, returning a clone of its `LocaleData`.
fn this_locale_data(this: &JsValue, method: &str) -> JsResult<LocaleData> {
    this.as_object()
        .as_ref()
        .and_then(|o| o.downcast_ref::<LocaleData>().map(|l| l.clone()))
        .ok_or_else(|| {
            JsNativeError::typ()
                .with_message(format!(
                    "`Intl.Locale.prototype.{method}` can only be called on a `Locale` object"
                ))
                .into()
        })
}

/// Reads `this` as an `Intl.Locale`, returning a clone of its locale.
fn this_locale(this: &JsValue, method: &str) -> JsResult<icu_locale::Locale> {
    Ok(this_locale_data(this, method)?.inner)
}

/// The locale with likely subtags added (`en` → `en-Latn-US`).
fn maximized(locale: &icu_locale::Locale, context: &Context) -> icu_locale::LanguageIdentifier {
    let mut id = locale.id.clone();
    if let Ok(expander) = context.intl_provider().locale_expander() {
        expander.maximize(&mut id);
    }
    id
}

fn region_of(locale: &icu_locale::Locale, context: &Context) -> Option<String> {
    locale
        .id
        .region
        .or_else(|| maximized(locale, context).region)
        .map(|r| r.as_str().to_owned())
}

fn string_array(values: &[&str], context: &mut Context) -> JsValue {
    let values = values
        .iter()
        .map(|v| js_string!(*v).into())
        .collect::<Vec<JsValue>>();
    Array::create_array_from_list(values, context).into()
}

/// The `-u-<key>` keyword of the locale, if present.
fn keyword(locale: &icu_locale::Locale, k: icu_locale::extensions::unicode::Key) -> Option<String> {
    locale
        .extensions
        .unicode
        .keywords
        .get(&k)
        .map(ToString::to_string)
}

/// [`Intl.Locale.prototype.getCalendars ( )`][spec]: the `ca` keyword, or the region's
/// preferred calendars (CLDR `calendarPreferenceData`).
///
/// [spec]: https://tc39.es/proposal-intl-locale-info/#sec-Intl.Locale.prototype.getCalendars
#[allow(
    clippy::match_same_arms,
    reason = "one arm per CLDR locale group, mirroring the data table"
)]
pub(super) fn get_calendars(
    this: &JsValue,
    _: &[JsValue],
    context: &mut Context,
) -> JsResult<JsValue> {
    let locale = this_locale(this, "getCalendars")?;
    if let Some(ca) = keyword(&locale, key!("ca")) {
        return Ok(string_array(&[ca.as_str()], context));
    }
    let calendars: &[&str] = match region_of(&locale, context).as_deref() {
        Some("TH") => &["buddhist", "gregory"],
        Some("JP") => &["gregory", "japanese"],
        Some("TW") => &["gregory", "roc", "chinese"],
        Some("CN" | "CX" | "HK" | "MO" | "SG") => &["gregory", "chinese"],
        Some("KR") => &["gregory", "dangi"],
        Some("VN") => &["gregory", "chinese"],
        Some("IL") => &[
            "gregory",
            "hebrew",
            "islamic",
            "islamic-civil",
            "islamic-tbla",
        ],
        Some("IN") => &["gregory", "indian"],
        Some("IR") => &[
            "persian",
            "gregory",
            "islamic",
            "islamic-civil",
            "islamic-tbla",
        ],
        Some("AF") => &[
            "persian",
            "gregory",
            "islamic",
            "islamic-civil",
            "islamic-tbla",
        ],
        Some("SA") => &["gregory", "islamic-umalqura", "islamic", "islamic-rgsa"],
        Some(
            "AE" | "BH" | "DJ" | "DZ" | "EG" | "EH" | "ER" | "IQ" | "JO" | "KM" | "KW" | "LB"
            | "LY" | "MA" | "OM" | "PS" | "QA" | "SD" | "SY" | "TD" | "TN" | "YE",
        ) => &[
            "gregory",
            "islamic-umalqura",
            "islamic",
            "islamic-civil",
            "islamic-tbla",
        ],
        _ => &["gregory"],
    };
    Ok(string_array(calendars, context))
}

/// [`Intl.Locale.prototype.getCollations ( )`][spec]: the `co` keyword, or the collations
/// every locale supports beyond the default.
///
/// [spec]: https://tc39.es/proposal-intl-locale-info/#sec-Intl.Locale.prototype.getCollations
#[allow(
    clippy::match_same_arms,
    reason = "one arm per CLDR locale group, mirroring the data table"
)]
pub(super) fn get_collations(
    this: &JsValue,
    _: &[JsValue],
    context: &mut Context,
) -> JsResult<JsValue> {
    let locale = this_locale(this, "getCollations")?;
    if let Some(co) = keyword(&locale, key!("co")) {
        return Ok(string_array(&[co.as_str()], context));
    }
    let collations: &[&str] = match locale.id.language.as_str() {
        "zh" => &["emoji", "eor", "pinyin", "stroke", "zhuyin"],
        "de" => &["emoji", "eor", "phonebk"],
        "es" => &["emoji", "eor", "trad"],
        "ja" => &["emoji", "eor", "unihan"],
        "ko" => &["emoji", "eor", "searchjl", "unihan"],
        "sv" => &["emoji", "eor", "trad"],
        _ => &["emoji", "eor"],
    };
    Ok(string_array(collations, context))
}

/// [`Intl.Locale.prototype.getHourCycles ( )`][spec]: the `hc` keyword, or the region's
/// preferred hour cycle (CLDR `timeData`).
///
/// [spec]: https://tc39.es/proposal-intl-locale-info/#sec-Intl.Locale.prototype.getHourCycles
pub(super) fn get_hour_cycles(
    this: &JsValue,
    _: &[JsValue],
    context: &mut Context,
) -> JsResult<JsValue> {
    let locale = this_locale(this, "getHourCycles")?;
    if let Some(hc) = keyword(&locale, key!("hc")) {
        return Ok(string_array(&[hc.as_str()], context));
    }
    let cycle = hour_cycle_for_region(region_of(&locale, context).as_deref());
    Ok(string_array(&[cycle], context))
}

/// Regions whose CLDR `timeData` prefers the 12-hour clock.
const H12_REGIONS: &[&str] = &[
    "US", "CA", "AU", "NZ", "IN", "PK", "BD", "PH", "MY", "KR", "TW", "HK", "MO", "EG", "SA", "AE",
    "JO", "KW", "QA", "OM", "BH", "LB", "SY", "IQ", "LY", "SD", "YE", "DZ", "TN", "CO", "VE", "SV",
    "HN", "NI", "PR", "DO", "GU", "AS", "MP", "VI", "UM", "JM", "BS", "BB", "TT", "KE", "UG", "TZ",
    "GH", "NG", "ET", "SO", "ZM", "MW", "LR", "SL", "NP", "AF", "AL", "WS", "TO", "FJ", "PG", "SB",
    "VU", "KI", "FM", "MH", "PW", "NR", "TV",
];

/// The preferred hour cycle of `region` (`h23` when the region is unknown).
fn hour_cycle_for_region(region: Option<&str>) -> &'static str {
    if region.is_some_and(|r| H12_REGIONS.contains(&r)) {
        "h12"
    } else {
        "h23"
    }
}

/// [`Intl.Locale.prototype.getNumberingSystems ( )`][spec]: the `nu` keyword, or the
/// locale's default numbering system.
///
/// [spec]: https://tc39.es/proposal-intl-locale-info/#sec-Intl.Locale.prototype.getNumberingSystems
pub(super) fn get_numbering_systems(
    this: &JsValue,
    _: &[JsValue],
    context: &mut Context,
) -> JsResult<JsValue> {
    let locale = this_locale(this, "getNumberingSystems")?;
    if let Some(nu) = keyword(&locale, key!("nu")) {
        return Ok(string_array(&[nu.as_str()], context));
    }
    let region = region_of(&locale, context);
    let nu = match (locale.id.language.as_str(), region.as_deref()) {
        (
            "ar",
            Some(
                "EG" | "SA" | "IQ" | "JO" | "KW" | "LB" | "OM" | "QA" | "SD" | "SY" | "YE" | "BH"
                | "DJ" | "ER" | "KM" | "PS" | "SO" | "SS" | "TD",
            ),
        ) => "arab",
        ("fa" | "ps" | "ks" | "sd", _) | ("ur", Some("IN")) => "arabext",
        ("bn", _) => "beng",
        ("my", _) => "mymr",
        ("mr" | "ne", _) => "deva",
        ("dz", _) => "tibt",
        ("sat", _) => "olck",
        _ => "latn",
    };
    Ok(string_array(&[nu], context))
}

/// [`Intl.Locale.prototype.getTimeZones ( )`][spec]: the IANA zones of the locale's
/// region (`undefined` without a region), canonical and sorted.
///
/// [spec]: https://tc39.es/proposal-intl-locale-info/#sec-Intl.Locale.prototype.getTimeZones
pub(super) fn get_time_zones(
    this: &JsValue,
    _: &[JsValue],
    context: &mut Context,
) -> JsResult<JsValue> {
    let locale = this_locale(this, "getTimeZones")?;
    let Some(region) = locale
        .id
        .region
        .map(|r| r.as_str().cow_to_ascii_lowercase().into_owned())
    else {
        return Ok(JsValue::undefined());
    };
    let parser =
        IanaParserExtended::try_new_with_buffer_provider(context.intl_provider().erased_provider())
            .map_err(|e| JsNativeError::typ().with_message(e.to_string()))?;
    // BCP-47 time zone identifiers start with their ISO 3166 region code (`usnyc`).
    let mut zones = parser
        .as_borrowed()
        .iter()
        .filter(|zone| {
            let id = zone.time_zone.as_str();
            id.len() > 2 && id.starts_with(region.as_str())
        })
        .map(|zone| zone.canonical.to_owned())
        .collect::<Vec<_>>();
    zones.sort();
    zones.dedup();
    if zones.is_empty() {
        return Ok(JsValue::undefined());
    }
    let zones = zones.iter().map(String::as_str).collect::<Vec<_>>();
    Ok(string_array(&zones, context))
}

fn new_object(context: &Context) -> JsObject {
    context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, vec![])
}

/// Default text direction of an ISO 15924 script from CLDR `scriptMetadata.txt`.
/// Returns `None` for scripts with `RTL=UNKNOWN` (`Zyyy`, `Zinh`, `Zzzz`, `Brai`),
/// non-written (`Zxxx`), private-use (`Qaaa..Qabx`), or unregistered scripts.
fn script_direction(script: &str) -> Option<&'static str> {
    match script {
        // CLDR scriptMetadata.txt RTL=YES scripts
        "Adlm" | "Arab" | "Aran" | "Armi" | "Avst" | "Chrs" | "Cprt" | "Elym" | "Gara" | "Hatr"
        | "Hebr" | "Hung" | "Khar" | "Lydi" | "Mand" | "Mani" | "Mend" | "Merc" | "Mero"
        | "Narb" | "Nbat" | "Nkoo" | "Orkh" | "Palm" | "Phli" | "Phlp" | "Phlv" | "Phnx"
        | "Prti" | "Rohg" | "Samr" | "Sarb" | "Sidt" | "Sogd" | "Sogo" | "Syrc" | "Syre"
        | "Syrj" | "Syrn" | "Thaa" | "Yezi" => Some("rtl"),
        // CLDR scriptMetadata.txt RTL=NO scripts
        "Aghb" | "Ahom" | "Armn" | "Bali" | "Bamu" | "Bass" | "Batk" | "Beng" | "Bera" | "Bhks"
        | "Bopo" | "Brah" | "Bugi" | "Buhd" | "Cakm" | "Cans" | "Cari" | "Cham" | "Cher"
        | "Copt" | "Cpmn" | "Cyrl" | "Deva" | "Diak" | "Dogr" | "Dsrt" | "Dupl" | "Egyp"
        | "Elba" | "Ethi" | "Geor" | "Glag" | "Gong" | "Gonm" | "Goth" | "Gran" | "Grek"
        | "Gujr" | "Gukh" | "Guru" | "Hang" | "Hani" | "Hano" | "Hans" | "Hant" | "Hira"
        | "Hluw" | "Hmng" | "Hmnp" | "Hrkt" | "Ital" | "Java" | "Jpan" | "Kali" | "Kana"
        | "Kawi" | "Khmr" | "Khoj" | "Kits" | "Knda" | "Kore" | "Krai" | "Kthi" | "Lana"
        | "Laoo" | "Latn" | "Lepc" | "Limb" | "Lina" | "Linb" | "Lisu" | "Lyci" | "Mahj"
        | "Maka" | "Marc" | "Medf" | "Mlym" | "Modi" | "Mong" | "Mroo" | "Mtei" | "Mult"
        | "Mymr" | "Nagm" | "Nand" | "Newa" | "Nshu" | "Ogam" | "Olck" | "Onao" | "Orya"
        | "Osge" | "Osma" | "Ougr" | "Pauc" | "Perm" | "Phag" | "Piqd" | "Plrd" | "Rjng"
        | "Runr" | "Saur" | "Sgnw" | "Shaw" | "Shrd" | "Sidd" | "Sind" | "Sinh" | "Sora"
        | "Soyo" | "Sund" | "Sunu" | "Sylo" | "Tagb" | "Takr" | "Tale" | "Talu" | "Taml"
        | "Tang" | "Tavt" | "Telu" | "Tfng" | "Tglg" | "Thai" | "Tibt" | "Tirh" | "Tnsa"
        | "Todr" | "Toto" | "Tutg" | "Ugar" | "Vaii" | "Vith" | "Wara" | "Wcho" | "Xpeo"
        | "Xsux" | "Yiii" | "Zanb" => Some("ltr"),
        _ => None,
    }
}

/// [`Intl.Locale.prototype.getTextInfo ( )`][spec]: `{ direction }` from the locale's
/// (likely) script.
///
/// [spec]: https://tc39.es/proposal-intl-locale-info/#sec-Intl.Locale.prototype.getTextInfo
pub(super) fn get_text_info(
    this: &JsValue,
    _: &[JsValue],
    context: &mut Context,
) -> JsResult<JsValue> {
    let data = this_locale_data(this, "getTextInfo")?;
    let script = data.inner.id.script.or_else(|| {
        if data.long_language.is_some() {
            None
        } else {
            maximized(&data.inner, context).script
        }
    });
    let direction: JsValue = script
        .and_then(|s| script_direction(s.as_str()))
        .map_or(JsValue::undefined(), |d| js_string!(d).into());
    let info = new_object(context);
    info.create_data_property_or_throw(js_string!("direction"), direction, context)
        .js_expect("operation must not fail per the spec")?;
    Ok(info.into())
}

/// `RegionPreference ( locale )`: `rg` override > region subtag > `sd` subdivision region
/// > Add Likely Subtags region > `"001"`.
fn preferred_region(locale: &icu_locale::Locale, context: &Context) -> icu_locale::subtags::Region {
    // 1. `-u-rg-<region>zzzz`
    if let Some(rg) = keyword(locale, key!("rg"))
        && let Some(prefix) = rg.strip_suffix("zzzz").or_else(|| rg.strip_suffix("ZZZZ"))
        && let Ok(region) = icu_locale::subtags::Region::try_from_str(prefix)
    {
        return region;
    }
    // 2. Explicit region subtag
    if let Some(region) = locale.id.region {
        return region;
    }
    // 3. `-u-sd-<subdivision>` (region prefix: 2 ASCII letters or 3 ASCII digits)
    if let Some(sd) = keyword(locale, key!("sd")) {
        let prefix_len = if sd.len() >= 3 && sd.as_bytes()[..3].iter().all(u8::is_ascii_digit) {
            3
        } else if sd.len() >= 2 && sd.as_bytes()[..2].iter().all(u8::is_ascii_alphabetic) {
            2
        } else {
            0
        };
        if prefix_len > 0
            && let Ok(region) = icu_locale::subtags::Region::try_from_str(&sd[..prefix_len])
        {
            return region;
        }
    }
    // 4. Add Likely Subtags region
    if let Some(region) = maximized(locale, context).region {
        return region;
    }
    // 5. Fallback "001"
    icu_locale::subtags::region!("001")
}

const fn weekday_number(day: Weekday) -> u8 {
    match day {
        Weekday::Monday => 1,
        Weekday::Tuesday => 2,
        Weekday::Wednesday => 3,
        Weekday::Thursday => 4,
        Weekday::Friday => 5,
        Weekday::Saturday => 6,
        Weekday::Sunday => 7,
    }
}

/// [`Intl.Locale.prototype.getWeekInfo ( )`][spec]: `{ firstDay, weekend }` from the
/// region's week data (1 = Monday … 7 = Sunday).
///
/// [spec]: https://tc39.es/proposal-intl-locale-info/#sec-Intl.Locale.prototype.getWeekInfo
pub(super) fn get_week_info(
    this: &JsValue,
    _: &[JsValue],
    context: &mut Context,
) -> JsResult<JsValue> {
    let locale = this_locale(this, "getWeekInfo")?;
    let mut prefs_locale = icu_locale::Locale::UNKNOWN;
    prefs_locale.id.region = Some(preferred_region(&locale, context));
    let week = WeekInformation::try_new_with_buffer_provider(
        context.intl_provider().erased_provider(),
        (&prefs_locale).into(),
    )
    .map_err(|e| JsNativeError::typ().with_message(e.to_string()))?;

    let first_day = if let Some(fw) = keyword(&locale, key!("fw")) {
        match fw.as_str() {
            "mon" => 1,
            "tue" => 2,
            "wed" => 3,
            "thu" => 4,
            "fri" => 5,
            "sat" => 6,
            "sun" => 7,
            _ => weekday_number(week.first_weekday),
        }
    } else {
        weekday_number(week.first_weekday)
    };
    let mut weekend = week.weekend().map(weekday_number).collect::<Vec<_>>();
    weekend.sort_unstable();
    let weekend = weekend.into_iter().map(JsValue::from).collect::<Vec<_>>();

    let info = new_object(context);
    info.create_data_property_or_throw(js_string!("firstDay"), first_day, context)
        .js_expect("operation must not fail per the spec")?;
    let weekend = Array::create_array_from_list(weekend, context);
    info.create_data_property_or_throw(js_string!("weekend"), weekend, context)
        .js_expect("operation must not fail per the spec")?;
    Ok(info.into())
}

#[cfg(test)]
mod tests {
    use super::hour_cycle_for_region;
    use crate::{TestAction, run_test_actions};
    use boa_macros::js_str;

    /// 12-hour regions report h12; every other or unknown region reports h23.
    #[test]
    fn hour_cycle_follows_region_table() {
        assert_eq!(hour_cycle_for_region(Some("US")), "h12");
        assert_eq!(hour_cycle_for_region(Some("IN")), "h12");
        assert_eq!(hour_cycle_for_region(Some("DE")), "h23");
        assert_eq!(hour_cycle_for_region(Some("us")), "h23");
        assert_eq!(hour_cycle_for_region(None), "h23");
    }

    /// `getHourCycles` prefers the `hc` keyword over the region default.
    #[test]
    fn get_hour_cycles_prefers_keyword() {
        run_test_actions([
            TestAction::assert_eq(
                "new Intl.Locale('en-US').getHourCycles().join()",
                js_str!("h12"),
            ),
            TestAction::assert_eq(
                "new Intl.Locale('en-GB').getHourCycles().join()",
                js_str!("h23"),
            ),
            TestAction::assert_eq(
                "new Intl.Locale('en-US-u-hc-h23').getHourCycles().join()",
                js_str!("h23"),
            ),
        ]);
    }
}
