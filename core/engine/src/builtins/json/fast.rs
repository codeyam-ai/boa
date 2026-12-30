//! Direct single-pass fast paths for `JSON.parse` and `JSON.stringify`.

use boa_string::{JsStr, JsStrVariant, JsString};
use thin_vec::ThinVec;

use crate::{
    Context, JsNativeError, JsObject, JsResult, JsValue,
    builtins::{Array, OrdinaryObject},
    js_string,
    object::{IndexedProperties, shape::slot::SlotAttributes},
    property::{PropertyDescriptor, PropertyKey},
    value::JsVariant,
};

const MAX_JSON_DEPTH: usize = 512;

/// Converts a nibble (0..=15) to its lowercase ASCII hex digit.
#[inline]
const fn hex_byte(n: u16) -> u8 {
    match n & 0xF {
        v @ 0..=9 => b'0' + (v as u8),
        v => b'a' + ((v as u8) - 10),
    }
}

/// Parses a single ASCII hex digit into 0..=15.
#[inline]
const fn from_hex(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

// ============================================================================
// Fast single-pass JSON.parse (when no reviver is provided)
// ============================================================================

struct FastJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
    context: &'a Context,
}

impl<'a> FastJsonParser<'a> {
    fn new(bytes: &'a [u8], context: &'a Context) -> Self {
        Self {
            bytes,
            pos: 0,
            depth: 0,
            context,
        }
    }

    #[inline]
    fn syntax_err(&self, msg: &str) -> crate::JsError {
        JsNativeError::syntax()
            .with_message(format!("JSON.parse: {msg} at position {}", self.pos))
            .into()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(&mut self) -> JsResult<JsValue> {
        self.skip_ws();
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(self.syntax_err("unexpected trailing characters"));
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> JsResult<JsValue> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(self.syntax_err("unexpected end of JSON input"));
        };
        match b {
            b'"' => Ok(self.parse_string()?.into()),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b't' => self.parse_literal(b"true", JsValue::new(true)),
            b'f' => self.parse_literal(b"false", JsValue::new(false)),
            b'n' => self.parse_literal(b"null", JsValue::null()),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.syntax_err("unexpected token")),
        }
    }

    #[inline]
    fn parse_literal(&mut self, expected: &[u8], val: JsValue) -> JsResult<JsValue> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(self.syntax_err("invalid literal"))
        }
    }

    fn parse_hex4(&mut self) -> JsResult<u16> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err(self.syntax_err("incomplete unicode escape"));
        };
        let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
            from_hex(slice[0]),
            from_hex(slice[1]),
            from_hex(slice[2]),
            from_hex(slice[3]),
        ) else {
            return Err(self.syntax_err("invalid unicode escape"));
        };
        self.pos += 4;
        Ok((d0 << 12) | (d1 << 8) | (d2 << 4) | d3)
    }

    fn parse_string(&mut self) -> JsResult<JsString> {
        debug_assert_eq!(self.bytes[self.pos], b'"');
        self.pos += 1;
        let start = self.pos;

        // Fast path: pure ASCII string with no escapes or control characters.
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let slice = &self.bytes[start..self.pos];
                self.pos += 1;
                return Ok(JsString::from(JsStr::latin1(slice)));
            }
            if b == b'\\' || !(0x20..0x80).contains(&b) {
                break;
            }
            self.pos += 1;
        }

        // Slow path: escapes or non-ASCII UTF-8 bytes.
        let mut out_u16: Vec<u16> = self.bytes[start..self.pos]
            .iter()
            .map(|&b| u16::from(b))
            .collect();

        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(js_string!(&out_u16[..]));
                }
                0x00..=0x1F => {
                    return Err(self.syntax_err("unescaped control character in string"));
                }
                b'\\' => {
                    self.pos += 1;
                    let Some(&esc) = self.bytes.get(self.pos) else {
                        return Err(self.syntax_err("unterminated escape sequence"));
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out_u16.push(u16::from(b'"')),
                        b'\\' => out_u16.push(u16::from(b'\\')),
                        b'/' => out_u16.push(u16::from(b'/')),
                        b'b' => out_u16.push(0x0008),
                        b'f' => out_u16.push(0x000C),
                        b'n' => out_u16.push(0x000A),
                        b'r' => out_u16.push(0x000D),
                        b't' => out_u16.push(0x0009),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            out_u16.push(code);
                        }
                        _ => return Err(self.syntax_err("invalid escape sequence")),
                    }
                }
                0x20..=0x7F => {
                    out_u16.push(u16::from(b));
                    self.pos += 1;
                }
                _ => {
                    // Valid UTF-8 multi-byte sequence (input came from valid UTF-8 &str).
                    let rest = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| self.syntax_err("invalid UTF-8 in string"))?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| self.syntax_err("unexpected end of string"))?;
                    let mut buf = [0u16; 2];
                    out_u16.extend_from_slice(ch.encode_utf16(&mut buf));
                    self.pos += ch.len_utf8();
                }
            }
        }

        Err(self.syntax_err("unterminated string"))
    }

    fn parse_number(&mut self) -> JsResult<JsValue> {
        let start = self.pos;
        let neg = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };

        let digits_start = self.pos;
        let mut int_acc: i64 = 0;
        let mut int_digits: usize;

        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                int_digits = 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.syntax_err("leading zero in number"));
                }
            }
            Some(b @ b'1'..=b'9') => {
                int_acc = i64::from(b - b'0');
                int_digits = 1;
                self.pos += 1;
                while let Some(d @ b'0'..=b'9') = self.peek() {
                    if int_digits < 10 {
                        int_acc = int_acc * 10 + i64::from(d - b'0');
                    }
                    int_digits += 1;
                    self.pos += 1;
                }
            }
            _ => return Err(self.syntax_err("invalid number")),
        }

        let mut is_float = false;

        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(self.syntax_err("missing fractional digits"));
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(self.syntax_err("missing exponent digits"));
            }
        }

        if !is_float && int_digits <= 9 {
            if neg {
                if int_acc == 0 {
                    return Ok(JsValue::new(-0.0));
                }
                return Ok(JsValue::new(-(int_acc as i32)));
            }
            return Ok(JsValue::new(int_acc as i32));
        }

        debug_assert!(self.pos > digits_start);
        let num_slice = &self.bytes[start..self.pos];
        let val: f64 =
            fast_float2::parse(num_slice).map_err(|_| self.syntax_err("failed to parse number"))?;
        Ok(JsValue::new(val))
    }

    fn parse_array(&mut self) -> JsResult<JsValue> {
        debug_assert_eq!(self.bytes[self.pos], b'[');
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(JsNativeError::range()
                .with_message("JSON.parse: maximum nesting depth exceeded")
                .into());
        }
        self.pos += 1;
        self.skip_ws();

        let mut elements = IndexedProperties::DenseI32(ThinVec::new());
        let mut count: usize = 0;

        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(self
                .context
                .intrinsics()
                .templates()
                .array()
                .create_with_indexed_properties(Array, vec![JsValue::new(0)], elements)
                .into());
        }

        loop {
            let val = self.parse_value()?;
            let pushed = elements.push_dense(&val);
            debug_assert!(pushed);
            count += 1;

            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.syntax_err("expected ',' or ']' in array")),
            }
        }

        self.depth -= 1;
        Ok(self
            .context
            .intrinsics()
            .templates()
            .array()
            .create_with_indexed_properties(Array, vec![JsValue::new(count)], elements)
            .into())
    }

    fn parse_object(&mut self) -> JsResult<JsValue> {
        debug_assert_eq!(self.bytes[self.pos], b'{');
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(JsNativeError::range()
                .with_message("JSON.parse: maximum nesting depth exceeded")
                .into());
        }
        self.pos += 1;
        self.skip_ws();

        let obj = self
            .context
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, Vec::new());

        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(obj.into());
        }

        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.syntax_err("expected string key in object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.syntax_err("expected ':' after object key"));
            }
            self.pos += 1;
            let value = self.parse_value()?;

            let prop_key = PropertyKey::from(key);
            obj.borrow_mut().properties_mut().insert(
                &prop_key,
                PropertyDescriptor::builder()
                    .value(value)
                    .writable(true)
                    .enumerable(true)
                    .configurable(true)
                    .build(),
            );

            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.syntax_err("expected ',' or '}' in object")),
            }
        }

        self.depth -= 1;
        Ok(obj.into())
    }
}

/// Directly parses `input` into a [`JsValue`] without invoking `serde_json` or the JS compiler.
/// Returns `None` only if `input` cannot be handled directly (e.g. raw unpaired surrogates).
pub(crate) fn parse_fast(input: &JsString, context: &Context) -> Option<JsResult<JsValue>> {
    match input.as_str().variant() {
        JsStrVariant::Latin1(bytes) if bytes.is_ascii() => {
            let mut parser = FastJsonParser::new(bytes, context);
            Some(parser.parse_root())
        }
        _ => {
            let owned = input.to_std_string().ok()?;
            let mut parser = FastJsonParser::new(owned.as_bytes(), context);
            Some(parser.parse_root())
        }
    }
}

// ============================================================================
// Fast single-buffer JSON.stringify (when no replacer is provided)
// ============================================================================

enum JsonBuf {
    Latin1(Vec<u8>),
    Utf16(Vec<u16>),
}

impl JsonBuf {
    fn new() -> Self {
        Self::Latin1(Vec::with_capacity(256))
    }

    #[inline]
    fn promote_to_utf16(&mut self) {
        if let Self::Latin1(bytes) = self {
            let mut u16s = Vec::with_capacity(bytes.len() + 64);
            u16s.extend(bytes.iter().map(|&b| u16::from(b)));
            *self = Self::Utf16(u16s);
        }
    }

    #[inline]
    fn push_byte(&mut self, b: u8) {
        match self {
            Self::Latin1(v) => v.push(b),
            Self::Utf16(v) => v.push(u16::from(b)),
        }
    }

    #[inline]
    fn push_ascii(&mut self, s: &[u8]) {
        match self {
            Self::Latin1(v) => v.extend_from_slice(s),
            Self::Utf16(v) => v.extend(s.iter().map(|&b| u16::from(b))),
        }
    }

    #[inline]
    fn push_js_str(&mut self, s: &JsString) {
        match s.as_str().variant() {
            JsStrVariant::Latin1(bytes) => self.push_ascii(bytes),
            JsStrVariant::Utf16(units) => {
                self.promote_to_utf16();
                if let Self::Utf16(v) = self {
                    v.extend_from_slice(units);
                }
            }
        }
    }

    fn push_quoted_string(&mut self, s: &JsString) {
        self.push_byte(b'"');
        match s.as_str().variant() {
            JsStrVariant::Latin1(bytes) => {
                let mut start = 0;
                for (i, &b) in bytes.iter().enumerate() {
                    if b < 0x20 || b == b'"' || b == b'\\' {
                        if start < i {
                            self.push_ascii(&bytes[start..i]);
                        }
                        match b {
                            0x08 => self.push_ascii(br"\b"),
                            0x09 => self.push_ascii(br"\t"),
                            0x0A => self.push_ascii(br"\n"),
                            0x0C => self.push_ascii(br"\f"),
                            0x0D => self.push_ascii(br"\r"),
                            b'"' => self.push_ascii(br#"\""#),
                            b'\\' => self.push_ascii(br"\\"),
                            _ => {
                                let esc = [
                                    b'\\',
                                    b'u',
                                    b'0',
                                    b'0',
                                    hex_byte(u16::from(b) >> 4),
                                    hex_byte(u16::from(b)),
                                ];
                                self.push_ascii(&esc);
                            }
                        }
                        start = i + 1;
                    }
                }
                if start < bytes.len() {
                    self.push_ascii(&bytes[start..]);
                }
            }
            JsStrVariant::Utf16(units) => {
                self.promote_to_utf16();
                let Self::Utf16(out) = self else {
                    unreachable!()
                };
                let mut i = 0;
                while i < units.len() {
                    let u = units[i];
                    match u {
                        0x0008 => out.extend_from_slice(&[u16::from(b'\\'), u16::from(b'b')]),
                        0x0009 => out.extend_from_slice(&[u16::from(b'\\'), u16::from(b't')]),
                        0x000A => out.extend_from_slice(&[u16::from(b'\\'), u16::from(b'n')]),
                        0x000C => out.extend_from_slice(&[u16::from(b'\\'), u16::from(b'f')]),
                        0x000D => out.extend_from_slice(&[u16::from(b'\\'), u16::from(b'r')]),
                        0x0022 => out.extend_from_slice(&[u16::from(b'\\'), u16::from(b'"')]),
                        0x005C => out.extend_from_slice(&[u16::from(b'\\'), u16::from(b'\\')]),
                        0x0000..=0x001F => {
                            out.extend_from_slice(&[
                                u16::from(b'\\'),
                                u16::from(b'u'),
                                u16::from(b'0'),
                                u16::from(b'0'),
                                u16::from(hex_byte(u >> 4)),
                                u16::from(hex_byte(u)),
                            ]);
                        }
                        0xD800..=0xDBFF => {
                            if let Some(&next) = units.get(i + 1)
                                && (0xDC00..=0xDFFF).contains(&next)
                            {
                                out.push(u);
                                out.push(next);
                                i += 2;
                                continue;
                            }
                            out.extend_from_slice(&[
                                u16::from(b'\\'),
                                u16::from(b'u'),
                                u16::from(hex_byte(u >> 12)),
                                u16::from(hex_byte(u >> 8)),
                                u16::from(hex_byte(u >> 4)),
                                u16::from(hex_byte(u)),
                            ]);
                        }
                        0xDC00..=0xDFFF => {
                            out.extend_from_slice(&[
                                u16::from(b'\\'),
                                u16::from(b'u'),
                                u16::from(hex_byte(u >> 12)),
                                u16::from(hex_byte(u >> 8)),
                                u16::from(hex_byte(u >> 4)),
                                u16::from(hex_byte(u)),
                            ]);
                        }
                        _ => out.push(u),
                    }
                    i += 1;
                }
            }
        }
        self.push_byte(b'"');
    }

    fn finish(self) -> JsString {
        match self {
            Self::Latin1(bytes) => JsString::from(JsStr::latin1(&bytes)),
            Self::Utf16(units) => js_string!(&units[..]),
        }
    }
}

enum FastStrError {
    /// Encountered a `toJSON`, accessor, exotic/Proxy object, or boxed primitive;
    /// abort the fast path cleanly and let the spec slow path run from scratch.
    Bailout,
    /// Definite ECMAScript error (cyclic object or un-JSON-ifiable `BigInt`).
    Js(crate::JsError),
}

struct FastStringifier<'a> {
    buf: JsonBuf,
    stack: Vec<usize>,
    gap: &'a JsString,
    depth: usize,
    to_json_key: PropertyKey,
    obj_proto: JsObject,
    default_array_shape: usize,
    itoa_buf: itoa::Buffer,
    ryu_buf: ryu_js::Buffer,
}

impl<'a> FastStringifier<'a> {
    fn new(gap: &'a JsString, context: &Context) -> Option<Self> {
        let to_json_key: PropertyKey = js_string!("toJSON").into();
        let obj_proto = context.intrinsics().constructors().object().prototype();
        let arr_proto = context.intrinsics().constructors().array().prototype();
        let fn_proto = context.intrinsics().constructors().function().prototype();
        let bigint_proto = context.intrinsics().constructors().bigint().prototype();

        // Bail out if any standard prototype has been monkey-patched with `toJSON` or a custom proto.
        {
            let op = obj_proto.borrow();
            if op.prototype().is_some() || op.properties().shape.lookup(&to_json_key).is_some() {
                return None;
            }
        }
        {
            let ap = arr_proto.borrow();
            if !ap
                .prototype()
                .is_some_and(|p| JsObject::equals(&p, &obj_proto))
                || ap.properties().shape.lookup(&to_json_key).is_some()
            {
                return None;
            }
        }
        {
            let fp = fn_proto.borrow();
            if !fp
                .prototype()
                .is_some_and(|p| JsObject::equals(&p, &obj_proto))
                || fp.properties().shape.lookup(&to_json_key).is_some()
            {
                return None;
            }
        }
        {
            let bp = bigint_proto.borrow();
            if bp.properties().shape.lookup(&to_json_key).is_some() {
                return None;
            }
        }

        let default_array_shape = context
            .intrinsics()
            .templates()
            .array()
            .shape()
            .to_addr_usize();

        Some(Self {
            buf: JsonBuf::new(),
            stack: Vec::with_capacity(16),
            gap,
            depth: 0,
            to_json_key,
            obj_proto,
            default_array_shape,
            itoa_buf: itoa::Buffer::new(),
            ryu_buf: ryu_js::Buffer::new(),
        })
    }

    #[inline]
    fn push_indent(&mut self) {
        for _ in 0..self.depth {
            self.buf.push_js_str(self.gap);
        }
    }

    #[inline]
    fn is_omitted_value(&self, val: &JsValue) -> Result<bool, FastStrError> {
        match val.variant() {
            JsVariant::Undefined | JsVariant::Symbol(_) => Ok(true),
            JsVariant::Object(obj) if obj.is_callable() => {
                // A callable object with an own `toJSON` property (or non-standard prototype/Proxy)
                // must go through the full spec path so `toJSON` is invoked.
                if !obj.is::<crate::builtins::function::OrdinaryFunction>()
                    && !obj.is::<crate::native_function::NativeFunctionObject>()
                {
                    return Err(FastStrError::Bailout);
                }
                let borrowed = obj.borrow();
                if borrowed
                    .properties()
                    .shape
                    .lookup(&self.to_json_key)
                    .is_some()
                {
                    return Err(FastStrError::Bailout);
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Returns `Ok(true)` if a JSON token was written, `Ok(false)` if omitted (`undefined`/fn/symbol).
    fn write_value(&mut self, value: &JsValue) -> Result<bool, FastStrError> {
        match value.variant() {
            JsVariant::Null => {
                self.buf.push_ascii(b"null");
                Ok(true)
            }
            JsVariant::Boolean(b) => {
                self.buf.push_ascii(if b { b"true" } else { b"false" });
                Ok(true)
            }
            JsVariant::Integer32(n) => {
                let s = self.itoa_buf.format(n);
                self.buf.push_ascii(s.as_bytes());
                Ok(true)
            }
            JsVariant::Float64(f) => {
                if f.is_finite() {
                    let s = self.ryu_buf.format(f);
                    self.buf.push_ascii(s.as_bytes());
                } else {
                    self.buf.push_ascii(b"null");
                }
                Ok(true)
            }
            JsVariant::String(s) => {
                self.buf.push_quoted_string(&s);
                Ok(true)
            }
            JsVariant::Undefined | JsVariant::Symbol(_) => Ok(false),
            JsVariant::BigInt(_) => Err(FastStrError::Js(
                JsNativeError::typ()
                    .with_message("cannot serialize bigint to JSON")
                    .into(),
            )),
            JsVariant::Object(obj) => {
                if obj.is_callable() {
                    let _ = self.is_omitted_value(value)?;
                    return Ok(false);
                }
                if obj.is_array() {
                    self.write_array(&obj)?;
                    return Ok(true);
                }
                if obj.is_ordinary() {
                    self.write_object(&obj)?;
                    return Ok(true);
                }
                // Boxed primitives, Date (toJSON), RawJson, Proxy, TypedArray, etc. -> spec slow path.
                Err(FastStrError::Bailout)
            }
        }
    }

    fn write_array(&mut self, obj: &JsObject) -> Result<(), FastStrError> {
        let addr = std::ptr::from_ref(obj.as_ref()) as usize;
        if self.stack.contains(&addr) {
            return Err(FastStrError::Js(
                JsNativeError::typ()
                    .with_message("cyclic object value")
                    .into(),
            ));
        }

        let borrowed = obj.borrow();
        if borrowed.shape().to_addr_usize() != self.default_array_shape {
            return Err(FastStrError::Bailout);
        }
        let props = borrowed.properties();
        let Some(dense_len) = props.indexed_properties.dense_len() else {
            return Err(FastStrError::Bailout);
        };
        let Some(arr_len) = props.storage.first().and_then(JsValue::as_number) else {
            return Err(FastStrError::Bailout);
        };
        #[allow(clippy::float_cmp)]
        if arr_len != dense_len as f64 {
            return Err(FastStrError::Bailout);
        }

        if dense_len == 0 {
            self.buf.push_ascii(b"[]");
            return Ok(());
        }

        self.stack.push(addr);
        self.buf.push_byte(b'[');
        let has_gap = !self.gap.is_empty();
        if has_gap {
            self.depth += 1;
        }

        match &props.indexed_properties {
            IndexedProperties::DenseI32(vec) => {
                for (i, &n) in vec.iter().enumerate() {
                    if i > 0 {
                        self.buf.push_byte(b',');
                    }
                    if has_gap {
                        self.buf.push_byte(b'\n');
                        self.push_indent();
                    }
                    let s = self.itoa_buf.format(n);
                    self.buf.push_ascii(s.as_bytes());
                }
            }
            IndexedProperties::DenseF64(vec) => {
                for (i, &f) in vec.iter().enumerate() {
                    if i > 0 {
                        self.buf.push_byte(b',');
                    }
                    if has_gap {
                        self.buf.push_byte(b'\n');
                        self.push_indent();
                    }
                    if f.is_finite() {
                        let s = self.ryu_buf.format(f);
                        self.buf.push_ascii(s.as_bytes());
                    } else {
                        self.buf.push_ascii(b"null");
                    }
                }
            }
            IndexedProperties::DenseElement(vec) => {
                // Clone slice only if nested objects might borrow `obj` (impossible due to cycle check),
                // but `write_value` only takes immutable borrows — safe to keep `borrowed`!
                for (i, elem) in vec.iter().enumerate() {
                    if i > 0 {
                        self.buf.push_byte(b',');
                    }
                    if has_gap {
                        self.buf.push_byte(b'\n');
                        self.push_indent();
                    }
                    let wrote = self.write_value(elem)?;
                    if !wrote {
                        self.buf.push_ascii(b"null");
                    }
                }
            }
            IndexedProperties::HoleyDenseI32(_)
            | IndexedProperties::HoleyDenseElement(_)
            | IndexedProperties::SparseElement(_)
            | IndexedProperties::SparseProperty(_) => {
                unreachable!()
            }
        }

        if has_gap {
            self.depth -= 1;
            self.buf.push_byte(b'\n');
            self.push_indent();
        }
        self.buf.push_byte(b']');
        self.stack.pop();
        Ok(())
    }

    fn write_object(&mut self, obj: &JsObject) -> Result<(), FastStrError> {
        let addr = std::ptr::from_ref(obj.as_ref()) as usize;
        if self.stack.contains(&addr) {
            return Err(FastStrError::Js(
                JsNativeError::typ()
                    .with_message("cyclic object value")
                    .into(),
            ));
        }

        let borrowed = obj.borrow();
        let proto_ok = match borrowed.prototype() {
            None => true,
            Some(ref p) => JsObject::equals(p, &self.obj_proto),
        };
        if !proto_ok {
            return Err(FastStrError::Bailout);
        }

        let props = borrowed.properties();
        if props.shape.lookup(&self.to_json_key).is_some() {
            return Err(FastStrError::Bailout);
        }
        if props.indexed_properties.dense_len().is_none() {
            return Err(FastStrError::Bailout);
        }

        // Gather (key, value) candidates from indexed properties + shape properties,
        // bailing immediately if any enumerable own property is an accessor.
        let mut hit_accessor = false;
        let mut named: Vec<(JsString, JsValue)> = Vec::new();
        props.shape.for_each_property(|key, slot| {
            if !slot.attributes.contains(SlotAttributes::ENUMERABLE) {
                return true;
            }
            let PropertyKey::String(s) = key else {
                return true;
            };
            if slot.attributes.is_accessor_descriptor() {
                hit_accessor = true;
                return false;
            }
            named.push((s.clone(), props.storage[slot.index as usize].clone()));
            true
        });
        if hit_accessor {
            return Err(FastStrError::Bailout);
        }

        self.stack.push(addr);
        let has_gap = !self.gap.is_empty();
        let mut wrote_any = false;
        self.buf.push_byte(b'{');
        if has_gap {
            self.depth += 1;
        }

        // First: dense indexed properties in ascending numeric order.
        let dense_len = props.indexed_properties.dense_len().unwrap_or(0);
        for idx in 0..dense_len {
            let val = props
                .get_dense_property(idx as u32)
                .unwrap_or_else(JsValue::undefined);
            if self.is_omitted_value(&val)? {
                continue;
            }
            if wrote_any {
                self.buf.push_byte(b',');
            }
            if has_gap {
                self.buf.push_byte(b'\n');
                self.push_indent();
            }
            self.buf.push_byte(b'"');
            let idx_str = self.itoa_buf.format(idx);
            self.buf.push_ascii(idx_str.as_bytes());
            self.buf.push_byte(b'"');
            self.buf.push_byte(b':');
            if has_gap {
                self.buf.push_byte(b' ');
            }
            let wrote = self.write_value(&val)?;
            debug_assert!(wrote);
            wrote_any = true;
        }

        // Second: own enumerable string data properties in insertion order.
        for (key, val) in &named {
            if self.is_omitted_value(val)? {
                continue;
            }
            if wrote_any {
                self.buf.push_byte(b',');
            }
            if has_gap {
                self.buf.push_byte(b'\n');
                self.push_indent();
            }
            self.buf.push_quoted_string(key);
            self.buf.push_byte(b':');
            if has_gap {
                self.buf.push_byte(b' ');
            }
            let wrote = self.write_value(val)?;
            debug_assert!(wrote);
            wrote_any = true;
        }

        if has_gap {
            self.depth -= 1;
            if wrote_any {
                self.buf.push_byte(b'\n');
                self.push_indent();
            }
        }
        self.buf.push_byte(b'}');
        self.stack.pop();
        Ok(())
    }
}

/// Fast single-buffer `JSON.stringify` for ordinary values without a replacer.
/// Returns `None` if any object requires the full spec slow path (e.g. `toJSON`,
/// getters, `Proxy`, boxed primitives, or `RawJSON`).
pub(crate) fn stringify_fast(
    value: &JsValue,
    gap: &JsString,
    context: &Context,
) -> Option<JsResult<Option<JsString>>> {
    let mut stringifier = FastStringifier::new(gap, context)?;
    match stringifier.write_value(value) {
        Ok(true) => Some(Ok(Some(stringifier.buf.finish()))),
        Ok(false) => Some(Ok(None)),
        Err(FastStrError::Js(err)) => Some(Err(err)),
        Err(FastStrError::Bailout) => None,
    }
}
