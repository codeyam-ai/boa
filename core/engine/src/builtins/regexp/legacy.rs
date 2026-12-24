//! Legacy `RegExp` static accessor properties (`tc39/proposal-regexp-legacy-features`).
//!
//! Stores the most recent eligible match's subject string and UTF-16 code-unit
//! ranges on the owning [`Realm`](crate::realm::Realm) and slices substrings
//! lazily when any static accessor is read.

use std::ops::Range;

use crate::{
    Context, JsArgs, JsResult, JsString,
    builtins::{BuiltInBuilder, builder::BuiltInConstructorWithPrototype},
    error::JsNativeError,
    js_string,
    property::Attribute,
    realm::Realm,
    value::JsValue,
};

/// Per-realm storage for the legacy `RegExp` constructor internal slots:
/// `[[RegExpInput]]`, `[[RegExpLastMatch]]`, `[[RegExpLastParen]]`,
/// `[[RegExpLeftContext]]`, `[[RegExpRightContext]]`, and `[[RegExpParen1]]`..`[[RegExpParen9]]`.
#[derive(Debug, Clone, Default)]
pub(crate) struct LegacyRegExpState {
    /// `[[RegExpInput]]`: updated on eligible matches and by `RegExp.input = v` / `RegExp.$_ = v`.
    input: JsString,
    /// Subject string of the last eligible match, sliced lazily on read.
    match_input: JsString,
    /// `[start, end)` UTF-16 code-unit range of the last match in `match_input`.
    match_range: Range<usize>,
    /// Range of the last capturing group (`lastParen` / `$+`), if present and matched.
    last_paren: Option<Range<usize>>,
    /// Ranges of capturing groups 1..=9 (`$1`..`$9`).
    parens: [Option<Range<usize>>; 9],
}

impl LegacyRegExpState {
    /// Updates all legacy slots from a successful match in the same realm.
    pub(crate) fn update(
        &mut self,
        input: &JsString,
        match_range: Range<usize>,
        regress_match: Option<&regress::Match>,
    ) {
        self.input = input.clone();
        self.match_input = input.clone();
        self.match_range = match_range;
        if let Some(m) = regress_match {
            let n = m.captures.len();
            self.last_paren = if n > 0 { m.group(n) } else { None };
            for (idx, slot) in self.parens.iter_mut().enumerate() {
                *slot = m.group(idx + 1);
            }
        } else {
            self.last_paren = None;
            self.parens = [const { None }; 9];
        }
    }

    pub(crate) fn set_input(&mut self, value: JsString) {
        self.input = value;
    }

    pub(crate) fn input(&self) -> JsString {
        self.input.clone()
    }

    pub(crate) fn last_match(&self) -> JsString {
        self.match_input.get_expect(self.match_range.clone())
    }

    pub(crate) fn left_context(&self) -> JsString {
        self.match_input.get_expect(0..self.match_range.start)
    }

    pub(crate) fn right_context(&self) -> JsString {
        self.match_input.get_expect(self.match_range.end..)
    }

    pub(crate) fn last_paren(&self) -> JsString {
        self.last_paren
            .as_ref()
            .map_or_else(JsString::default, |r| {
                self.match_input.get_expect(r.clone())
            })
    }

    pub(crate) fn paren(&self, index: usize) -> JsString {
        self.parens[index]
            .as_ref()
            .map_or_else(JsString::default, |r| {
                self.match_input.get_expect(r.clone())
            })
    }
}

/// Validates that `this` is `SameValue` with the active realm's `%RegExp%` constructor.
fn require_regexp_constructor(this: &JsValue, context: &mut Context) -> JsResult<()> {
    let ctor = context.intrinsics().constructors().regexp().constructor();
    if JsValue::same_value(this, &JsValue::new(ctor)) {
        Ok(())
    } else {
        Err(JsNativeError::typ()
            .with_message("RegExp legacy static property called on incompatible receiver")
            .into())
    }
}

fn get_input(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    require_regexp_constructor(this, context)?;
    Ok(context.realm().legacy_regexp().input().into())
}

fn set_input(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    require_regexp_constructor(this, context)?;
    let val = args.get_or_undefined(0).to_string(context)?;
    context.realm().legacy_regexp_mut().set_input(val);
    Ok(JsValue::undefined())
}

fn get_last_match(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    require_regexp_constructor(this, context)?;
    Ok(context.realm().legacy_regexp().last_match().into())
}

fn get_last_paren(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    require_regexp_constructor(this, context)?;
    Ok(context.realm().legacy_regexp().last_paren().into())
}

fn get_left_context(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    require_regexp_constructor(this, context)?;
    Ok(context.realm().legacy_regexp().left_context().into())
}

fn get_right_context(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    require_regexp_constructor(this, context)?;
    Ok(context.realm().legacy_regexp().right_context().into())
}

fn get_paren<const N: usize>(
    this: &JsValue,
    _: &[JsValue],
    context: &mut Context,
) -> JsResult<JsValue> {
    require_regexp_constructor(this, context)?;
    Ok(context.realm().legacy_regexp().paren(N).into())
}

/// Registers all 19 legacy static accessor properties on `%RegExp%`.
pub(super) fn register_legacy_accessors<'realm>(
    realm: &'realm Realm,
    builder: BuiltInConstructorWithPrototype<'realm>,
) -> BuiltInConstructorWithPrototype<'realm> {
    let attrs = Attribute::CONFIGURABLE | Attribute::NON_ENUMERABLE;

    let get_input_fn = BuiltInBuilder::callable(realm, get_input)
        .name(js_string!("get input"))
        .build();
    let set_input_fn = BuiltInBuilder::callable(realm, set_input)
        .name(js_string!("set input"))
        .length(1)
        .build();
    let get_input_alias_fn = BuiltInBuilder::callable(realm, get_input)
        .name(js_string!("get $_"))
        .build();
    let set_input_alias_fn = BuiltInBuilder::callable(realm, set_input)
        .name(js_string!("set $_"))
        .length(1)
        .build();

    let get_last_match_fn = BuiltInBuilder::callable(realm, get_last_match)
        .name(js_string!("get lastMatch"))
        .build();
    let get_last_match_alias_fn = BuiltInBuilder::callable(realm, get_last_match)
        .name(js_string!("get $&"))
        .build();

    let get_last_paren_fn = BuiltInBuilder::callable(realm, get_last_paren)
        .name(js_string!("get lastParen"))
        .build();
    let get_last_paren_alias_fn = BuiltInBuilder::callable(realm, get_last_paren)
        .name(js_string!("get $+"))
        .build();

    let get_left_context_fn = BuiltInBuilder::callable(realm, get_left_context)
        .name(js_string!("get leftContext"))
        .build();
    let get_left_context_alias_fn = BuiltInBuilder::callable(realm, get_left_context)
        .name(js_string!("get $`"))
        .build();

    let get_right_context_fn = BuiltInBuilder::callable(realm, get_right_context)
        .name(js_string!("get rightContext"))
        .build();
    let get_right_context_alias_fn = BuiltInBuilder::callable(realm, get_right_context)
        .name(js_string!("get $'"))
        .build();

    let get_p1 = BuiltInBuilder::callable(realm, get_paren::<0>)
        .name(js_string!("get $1"))
        .build();
    let get_p2 = BuiltInBuilder::callable(realm, get_paren::<1>)
        .name(js_string!("get $2"))
        .build();
    let get_p3 = BuiltInBuilder::callable(realm, get_paren::<2>)
        .name(js_string!("get $3"))
        .build();
    let get_p4 = BuiltInBuilder::callable(realm, get_paren::<3>)
        .name(js_string!("get $4"))
        .build();
    let get_p5 = BuiltInBuilder::callable(realm, get_paren::<4>)
        .name(js_string!("get $5"))
        .build();
    let get_p6 = BuiltInBuilder::callable(realm, get_paren::<5>)
        .name(js_string!("get $6"))
        .build();
    let get_p7 = BuiltInBuilder::callable(realm, get_paren::<6>)
        .name(js_string!("get $7"))
        .build();
    let get_p8 = BuiltInBuilder::callable(realm, get_paren::<7>)
        .name(js_string!("get $8"))
        .build();
    let get_p9 = BuiltInBuilder::callable(realm, get_paren::<8>)
        .name(js_string!("get $9"))
        .build();

    builder
        .static_accessor(
            js_string!("input"),
            Some(get_input_fn),
            Some(set_input_fn),
            attrs,
        )
        .static_accessor(
            js_string!("$_"),
            Some(get_input_alias_fn),
            Some(set_input_alias_fn),
            attrs,
        )
        .static_accessor(
            js_string!("lastMatch"),
            Some(get_last_match_fn),
            None,
            attrs,
        )
        .static_accessor(js_string!("$&"), Some(get_last_match_alias_fn), None, attrs)
        .static_accessor(
            js_string!("lastParen"),
            Some(get_last_paren_fn),
            None,
            attrs,
        )
        .static_accessor(js_string!("$+"), Some(get_last_paren_alias_fn), None, attrs)
        .static_accessor(
            js_string!("leftContext"),
            Some(get_left_context_fn),
            None,
            attrs,
        )
        .static_accessor(
            js_string!("$`"),
            Some(get_left_context_alias_fn),
            None,
            attrs,
        )
        .static_accessor(
            js_string!("rightContext"),
            Some(get_right_context_fn),
            None,
            attrs,
        )
        .static_accessor(
            js_string!("$'"),
            Some(get_right_context_alias_fn),
            None,
            attrs,
        )
        .static_accessor(js_string!("$1"), Some(get_p1), None, attrs)
        .static_accessor(js_string!("$2"), Some(get_p2), None, attrs)
        .static_accessor(js_string!("$3"), Some(get_p3), None, attrs)
        .static_accessor(js_string!("$4"), Some(get_p4), None, attrs)
        .static_accessor(js_string!("$5"), Some(get_p5), None, attrs)
        .static_accessor(js_string!("$6"), Some(get_p6), None, attrs)
        .static_accessor(js_string!("$7"), Some(get_p7), None, attrs)
        .static_accessor(js_string!("$8"), Some(get_p8), None, attrs)
        .static_accessor(js_string!("$9"), Some(get_p9), None, attrs)
}
