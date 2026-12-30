//! Boa's lexing for ECMAScript regex literals.

use crate::lexer::{Cursor, Error, Token, TokenKind, Tokenizer};
use crate::source::ReadChar;
use bitflags::bitflags;
use boa_ast::PositionGroup;
use boa_interner::Interner;
use regress::Flags;
use std::fmt::{Display, Write};
use std::str::{self, FromStr};

const MAXIMUM_REGEX_FLAGS: usize = 8;

/// Regex literal lexing.
///
/// Lexes Division, Assigndiv or Regex literal.
///
/// Expects: Initial '/' to already be consumed by cursor.
///
/// More information:
///  - [ECMAScript reference][spec]
///  - [MDN documentation][mdn]
///
/// [spec]: https://tc39.es/ecma262/#sec-literals-regular-expression-literals
/// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Regular_Expressions
#[derive(Debug, Clone, Copy)]
pub(super) struct RegexLiteral {
    // If there is more cases than only `/=`
    // then use `Option<u8>` or (more correct) `Option<enum>`
    init_with_eq: bool,
}

impl RegexLiteral {
    /// `init_with_eq` is '=' after `/` already consumed?
    pub(super) fn new(init_with_eq: bool) -> Self {
        Self { init_with_eq }
    }
}

impl<R> Tokenizer<R> for RegexLiteral {
    fn lex(
        &mut self,
        cursor: &mut Cursor<R>,
        start_pos: PositionGroup,
        interner: &mut Interner,
    ) -> Result<Token, Error>
    where
        R: ReadChar,
    {
        let mut body = Vec::new();
        if self.init_with_eq {
            body.push(u32::from(b'='));
        }

        let mut is_class_char = false;

        // Lex RegularExpressionBody.
        loop {
            match cursor.next_char()? {
                None => {
                    // Abrupt end.
                    return Err(Error::syntax(
                        "abrupt end on regular expression",
                        cursor.pos(),
                    ));
                }
                Some(b) => {
                    match b {
                        // /
                        0x2F if !is_class_char => break, // RegularExpressionBody finished.
                        // [
                        0x5B => {
                            is_class_char = true;
                            body.push(b);
                        }
                        // ]
                        0x5D if is_class_char => {
                            is_class_char = false;
                            body.push(b);
                        }
                        // \n | \r | \u{2028} | \u{2029}
                        0xA | 0xD | 0x2028 | 0x2029 => {
                            // Not allowed in Regex literal.
                            return Err(Error::syntax(
                                "new lines are not allowed in regular expressions",
                                cursor.pos(),
                            ));
                        }
                        // \
                        0x5C => {
                            // Escape sequence
                            body.push(b);
                            if let Some(sc) = cursor.next_char()? {
                                match sc {
                                    // \n | \r | \u{2028} | \u{2029}
                                    0xA | 0xD | 0x2028 | 0x2029 => {
                                        // Not allowed in Regex literal.
                                        return Err(Error::syntax(
                                            "new lines are not allowed in regular expressions",
                                            cursor.pos(),
                                        ));
                                    }
                                    b => body.push(b),
                                }
                            } else {
                                // Abrupt end of regex.
                                return Err(Error::syntax(
                                    "abrupt end on regular expression",
                                    cursor.pos(),
                                ));
                            }
                        }
                        _ => body.push(b),
                    }
                }
            }
        }

        let mut flags: [u32; MAXIMUM_REGEX_FLAGS] = [0; MAXIMUM_REGEX_FLAGS];
        let n = cursor.take_array_alphabetic(&mut flags)?;
        if n > MAXIMUM_REGEX_FLAGS {
            // There can only be a maximum of 8 flags.
            return Err(Error::syntax(
                "Invalid regular expression: too many flags",
                start_pos,
            ));
        }
        let flags: RegExpFlags =
            RegExpFlags::try_from(&flags[..n]).map_err(|e| Error::syntax(e, start_pos))?;

        // We have a vague hint of the size of this vector in the best case scenario.
        let mut body_utf16 = Vec::with_capacity(body.len());

        // We convert the body to UTF-16 since it may contain code points that are not valid UTF-8.
        // We already know that the body is valid UTF-16. Casting is fine.
        #[allow(clippy::cast_possible_truncation)]
        for cp in &body {
            let cp = *cp;
            if cp <= 0xFFFF {
                body_utf16.push(cp as u16);
            } else {
                let cp = cp - 0x1_0000;
                let high = 0xD800 | ((cp >> 10) as u16);
                let low = 0xDC00 | ((cp as u16) & 0x3FF);
                body_utf16.push(high);
                body_utf16.push(low);
            }
        }

        // Fast conservative syntax check for common non-Unicode ASCII regular expressions:
        // proves syntactic validity without allocating `regress`'s parser IR or hash maps.
        // Any complex construct (Unicode mode, backreferences, named groups, lookbehind,
        // non-ASCII, or unusual escapes) returns `false` and falls through to `regress`.
        if !is_definitely_valid_simple_regex(&body, flags) {
            // Only try to parse and validate, do not optimize/compile.
            // For non-Unicode patterns (neither /u nor /v), syntax validity is independent of /i;
            // skipping `icase` avoids expensive Unicode case-folding tables during lexing.
            let mut parse_flags: Flags = flags.into();
            if !flags.contains(RegExpFlags::UNICODE) && !flags.contains(RegExpFlags::UNICODE_SETS) {
                parse_flags.icase = false;
            }
            drop(
                regress::backends::try_parse(body.into_iter(), parse_flags).map_err(|error| {
                    Error::syntax(
                        format!("Invalid regular expression literal: {error}"),
                        start_pos,
                    )
                })?,
            );
        }

        let mut flags_buf = [0u8; MAXIMUM_REGEX_FLAGS];
        let flags_str = flags.write_to_buf(&mut flags_buf);

        Ok(Token::new_by_position_group(
            TokenKind::regular_expression_literal(
                interner.get_or_intern(body_utf16.as_slice()),
                interner.get_or_intern(flags_str),
            ),
            start_pos,
            cursor.pos_group(),
        ))
    }
}

bitflags! {
    /// Flags of a regular expression.
    #[derive(Debug, Default, Copy, Clone)]
    pub struct RegExpFlags: u8 {
        /// Whether to test the regular expression against all possible matches in a string,
        /// or only against the first.
        const GLOBAL = 0b0000_0001;

        /// Whether to ignore case while attempting a match in a string.
        const IGNORE_CASE = 0b0000_0010;

        /// Whether or not to search in strings across multiple lines.
        const MULTILINE = 0b0000_0100;

        /// Whether `.` matches newlines or not.
        const DOT_ALL = 0b0000_1000;

        /// Whether or not Unicode features are enabled.
        const UNICODE = 0b0001_0000;

        /// Whether or not the search is sticky.
        const STICKY = 0b0010_0000;

        /// Whether the regular expression result exposes the start and end indices of
        /// captured substrings.
        const HAS_INDICES = 0b0100_0000;

        /// Whether or not UnicodeSets features are enabled.
        const UNICODE_SETS = 0b1000_0000;
    }
}

impl TryFrom<&[u32]> for RegExpFlags {
    type Error = String;

    fn try_from(value: &[u32]) -> Result<Self, Self::Error> {
        let mut flags = Self::default();
        for c in value {
            let c = char::from_u32(*c)
                .ok_or_else(|| format!("Invalid regular expression flag: {c}"))?;

            let new_flag = match c {
                'g' => Self::GLOBAL,
                'i' => Self::IGNORE_CASE,
                'm' => Self::MULTILINE,
                's' => Self::DOT_ALL,
                'u' => Self::UNICODE,
                'y' => Self::STICKY,
                'd' => Self::HAS_INDICES,
                'v' => Self::UNICODE_SETS,
                _ => return Err(format!("invalid regular expression flag {c}")),
            };

            if flags.contains(new_flag) {
                return Err(format!("repeated regular expression flag {c}"));
            }
            flags.insert(new_flag);
        }

        if flags.contains(Self::UNICODE) && flags.contains(Self::UNICODE_SETS) {
            return Err("cannot use both 'u' and 'v' flags".into());
        }

        Ok(flags)
    }
}

impl FromStr for RegExpFlags {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut flags = Self::default();
        for c in s.bytes() {
            let new_flag = match c {
                b'g' => Self::GLOBAL,
                b'i' => Self::IGNORE_CASE,
                b'm' => Self::MULTILINE,
                b's' => Self::DOT_ALL,
                b'u' => Self::UNICODE,
                b'y' => Self::STICKY,
                b'd' => Self::HAS_INDICES,
                b'v' => Self::UNICODE_SETS,
                _ => return Err(format!("invalid regular expression flag {}", char::from(c))),
            };

            if flags.contains(new_flag) {
                return Err(format!(
                    "repeated regular expression flag {}",
                    char::from(c)
                ));
            }
            flags.insert(new_flag);
        }

        if flags.contains(Self::UNICODE) && flags.contains(Self::UNICODE_SETS) {
            return Err("cannot use both 'u' and 'v' flags".into());
        }

        Ok(flags)
    }
}

impl RegExpFlags {
    /// Writes the flags string to a buffer and returns it as `&str`.
    /// Avoids heap allocation when interning regex flags during lexing.
    /// The buffer must be at least 8 bytes (maximum number of flags).
    #[inline]
    pub fn write_to_buf<'a>(&self, buf: &'a mut [u8; MAXIMUM_REGEX_FLAGS]) -> &'a str {
        let mut len = 0;
        if self.contains(Self::HAS_INDICES) {
            buf[len] = b'd';
            len += 1;
        }
        if self.contains(Self::GLOBAL) {
            buf[len] = b'g';
            len += 1;
        }
        if self.contains(Self::IGNORE_CASE) {
            buf[len] = b'i';
            len += 1;
        }
        if self.contains(Self::MULTILINE) {
            buf[len] = b'm';
            len += 1;
        }
        if self.contains(Self::DOT_ALL) {
            buf[len] = b's';
            len += 1;
        }
        if self.contains(Self::UNICODE) {
            buf[len] = b'u';
            len += 1;
        }
        if self.contains(Self::STICKY) {
            buf[len] = b'y';
            len += 1;
        }
        if self.contains(Self::UNICODE_SETS) {
            buf[len] = b'v';
            len += 1;
        }
        // SAFETY: We only wrote ASCII bytes (d, g, i, m, s, u, y, v).
        unsafe { str::from_utf8_unchecked(&buf[..len]) }
    }
}

impl Display for RegExpFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.contains(Self::HAS_INDICES) {
            f.write_char('d')?;
        }
        if self.contains(Self::GLOBAL) {
            f.write_char('g')?;
        }
        if self.contains(Self::IGNORE_CASE) {
            f.write_char('i')?;
        }
        if self.contains(Self::MULTILINE) {
            f.write_char('m')?;
        }
        if self.contains(Self::DOT_ALL) {
            f.write_char('s')?;
        }
        if self.contains(Self::UNICODE) {
            f.write_char('u')?;
        }
        if self.contains(Self::STICKY) {
            f.write_char('y')?;
        }
        if self.contains(Self::UNICODE_SETS) {
            f.write_char('v')?;
        }
        Ok(())
    }
}

impl From<RegExpFlags> for Flags {
    fn from(value: RegExpFlags) -> Self {
        Self {
            icase: value.contains(RegExpFlags::IGNORE_CASE),
            multiline: value.contains(RegExpFlags::MULTILINE),
            dot_all: value.contains(RegExpFlags::DOT_ALL),
            unicode: value.contains(RegExpFlags::UNICODE)
                || value.contains(RegExpFlags::UNICODE_SETS),
            unicode_sets: value.contains(RegExpFlags::UNICODE_SETS),
            ..Self::default()
        }
    }
}

/// Conservative zero-allocation syntax proof for common non-Unicode ASCII regular expressions.
///
/// Returns `true` ONLY when `body` is guaranteed valid ECMAScript RegExp syntax under `flags`.
/// Any Unicode flag (`/u`, `/v`), non-ASCII code point, backreference, named group, lookbehind,
/// Annex B bare `}`/`]`/`{`, or unrecognized escape returns `false` so `regress::backends::try_parse`
/// validates it authoritatively.
fn is_definitely_valid_simple_regex(body: &[u32], flags: RegExpFlags) -> bool {
    if flags.contains(RegExpFlags::UNICODE) || flags.contains(RegExpFlags::UNICODE_SETS) {
        return false;
    }

    #[inline]
    fn simple_escaped_char(b: u8) -> Option<u8> {
        match b {
            b'n' => Some(b'\n'),
            b'r' => Some(b'\r'),
            b't' => Some(b'\t'),
            b'f' => Some(0x0C),
            b'v' => Some(0x0B),
            b'\\' | b'/' | b'.' | b'*' | b'+' | b'?' | b'^' | b'$' | b'|' | b'(' | b')'
            | b'[' | b']' | b'{' | b'}' | b'-' | b':' | b'=' | b'!' | b',' | b'<' | b'>'
            | b'\'' | b'"' | b' ' | b'`' | b'~' | b'#' | b'@' | b'%' | b'&' | b';' | b'_' => {
                Some(b)
            }
            _ => None,
        }
    }

    let len = body.len();
    let mut i = 0usize;
    let mut paren_depth = 0u32;
    let mut lookahead_mask = 0u64;
    let mut can_quantify = false;

    while i < len {
        let cp = body[i];
        if cp >= 0x80 {
            return false;
        }
        #[allow(clippy::cast_possible_truncation)]
        let b = cp as u8;
        match b {
            b'\\' => {
                i += 1;
                if i >= len || body[i] >= 0x80 {
                    return false;
                }
                #[allow(clippy::cast_possible_truncation)]
                let esc = body[i] as u8;
                i += 1;
                match esc {
                    b'b' | b'B' => {
                        can_quantify = false;
                    }
                    b'd' | b'D' | b'w' | b'W' | b's' | b'S' => {
                        can_quantify = true;
                    }
                    b'0' => {
                        if i < len && body[i] >= u32::from(b'0') && body[i] <= u32::from(b'9') {
                            return false;
                        }
                        can_quantify = true;
                    }
                    c if simple_escaped_char(c).is_some() => {
                        can_quantify = true;
                    }
                    _ => return false,
                }
            }
            b'[' => {
                i += 1;
                if i < len && body[i] == u32::from(b'^') {
                    i += 1;
                }
                let mut closed = false;
                let mut prev_single: Option<u8> = None;
                let mut in_range = false;
                while i < len {
                    let c = body[i];
                    if c >= 0x80 {
                        return false;
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let cb = c as u8;
                    if cb == b']' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    if cb == b'-' && !in_range && prev_single.is_some() {
                        // Look ahead: if next is `]`, `-` is a literal char.
                        if i + 1 < len && body[i + 1] == u32::from(b']') {
                            i += 1;
                            prev_single = Some(b'-');
                            continue;
                        }
                        i += 1;
                        in_range = true;
                        continue;
                    }
                    let atom: Option<u8> = if cb == b'\\' {
                        i += 1;
                        if i >= len || body[i] >= 0x80 {
                            return false;
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let esc = body[i] as u8;
                        i += 1;
                        match esc {
                            b'd' | b'D' | b'w' | b'W' | b's' | b'S' => {
                                if in_range {
                                    return false;
                                }
                                None
                            }
                            b'b' => Some(0x08),
                            b'0' => {
                                if i < len
                                    && body[i] >= u32::from(b'0')
                                    && body[i] <= u32::from(b'9')
                                {
                                    return false;
                                }
                                Some(0)
                            }
                            c => {
                                let Some(v) = simple_escaped_char(c) else {
                                    return false;
                                };
                                Some(v)
                            }
                        }
                    } else {
                        i += 1;
                        Some(cb)
                    };
                    if in_range {
                        let (Some(lo), Some(hi)) = (prev_single, atom) else {
                            return false;
                        };
                        if lo > hi {
                            return false;
                        }
                        prev_single = None;
                        in_range = false;
                    } else {
                        prev_single = atom;
                    }
                }
                if !closed {
                    return false;
                }
                can_quantify = true;
            }
            b'(' => {
                if paren_depth >= 64 {
                    return false;
                }
                i += 1;
                let mut is_lookahead = false;
                if i < len && body[i] == u32::from(b'?') {
                    i += 1;
                    if i >= len {
                        return false;
                    }
                    match body[i] {
                        0x3A => {
                            // `(?:` non-capturing group
                            i += 1;
                        }
                        0x3D | 0x21 => {
                            // `(?=` or `(?!` lookahead
                            i += 1;
                            is_lookahead = true;
                        }
                        _ => return false,
                    }
                }
                if is_lookahead {
                    lookahead_mask |= 1u64 << paren_depth;
                } else {
                    lookahead_mask &= !(1u64 << paren_depth);
                }
                paren_depth += 1;
                can_quantify = false;
            }
            b')' => {
                if paren_depth == 0 {
                    return false;
                }
                paren_depth -= 1;
                let is_lookahead = (lookahead_mask & (1u64 << paren_depth)) != 0;
                i += 1;
                can_quantify = !is_lookahead;
            }
            b'|' | b'^' | b'$' => {
                i += 1;
                can_quantify = false;
            }
            b'*' | b'+' | b'?' => {
                if !can_quantify {
                    return false;
                }
                i += 1;
                if i < len && body[i] == u32::from(b'?') {
                    i += 1;
                }
                can_quantify = false;
            }
            b'{' => {
                if !can_quantify {
                    return false;
                }
                i += 1;
                let mut min: u64 = 0;
                let mut digits = 0usize;
                while i < len && body[i] >= u32::from(b'0') && body[i] <= u32::from(b'9') {
                    min = min.saturating_mul(10).saturating_add(u64::from(body[i] - u32::from(b'0')));
                    digits += 1;
                    i += 1;
                }
                if digits == 0 || digits > 7 || i >= len {
                    return false;
                }
                if body[i] == u32::from(b',') {
                    i += 1;
                    if i < len && body[i] != u32::from(b'}') {
                        let mut max: u64 = 0;
                        let mut max_digits = 0usize;
                        while i < len && body[i] >= u32::from(b'0') && body[i] <= u32::from(b'9') {
                            max = max
                                .saturating_mul(10)
                                .saturating_add(u64::from(body[i] - u32::from(b'0')));
                            max_digits += 1;
                            i += 1;
                        }
                        if max_digits == 0 || max_digits > 7 || max < min {
                            return false;
                        }
                    }
                }
                if i >= len || body[i] != u32::from(b'}') {
                    return false;
                }
                i += 1;
                if i < len && body[i] == u32::from(b'?') {
                    i += 1;
                }
                can_quantify = false;
            }
            b'}' | b']' => return false,
            _ => {
                i += 1;
                can_quantify = true;
            }
        }
    }

    paren_depth == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_u32s(s: &str) -> Vec<u32> {
        s.chars().map(u32::from).collect()
    }

    #[test]
    fn simple_regex_validator_accepts_valid_and_rejects_ambiguous_or_invalid() {
        assert!(is_definitely_valid_simple_regex(
            &to_u32s("^[a-zA-Z0-9_]+(?:\\.[a-z]{1,4})?$"),
            RegExpFlags::GLOBAL | RegExpFlags::IGNORE_CASE
        ));
        // /u and /v always defer to the full validator.
        assert!(!is_definitely_valid_simple_regex(
            &to_u32s("abc"),
            RegExpFlags::UNICODE
        ));
        assert!(!is_definitely_valid_simple_regex(
            &to_u32s("abc"),
            RegExpFlags::UNICODE_SETS
        ));
        // Invalid quantifiers and unbalanced groups defer to the full validator.
        assert!(!is_definitely_valid_simple_regex(
            &to_u32s("a{5,2}"),
            RegExpFlags::empty()
        ));
        assert!(!is_definitely_valid_simple_regex(
            &to_u32s("(abc"),
            RegExpFlags::empty()
        ));
        assert!(!is_definitely_valid_simple_regex(
            &to_u32s("*abc"),
            RegExpFlags::empty()
        ));
        assert!(!is_definitely_valid_simple_regex(
            &to_u32s("[z-a]"),
            RegExpFlags::empty()
        ));
    }
}
