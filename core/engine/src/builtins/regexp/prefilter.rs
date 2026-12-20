//! SIMD literal-prefix and anchor prefiltering for ECMAScript `RegExp` execution.

use boa_parser::lexer::regex::RegExpFlags;
use boa_string::{JsStrVariant, JsString};
use memchr::memmem;
use regress::Regex;

/// Result of a single regex search: either a pure literal match (no captures)
/// or a full `regress::Match`.
pub(crate) enum MatchResult {
    /// Pure literal match `[start, end)` with zero capture groups.
    Exact { start: usize, end: usize },
    /// Full match produced by the `regress` backtracking engine.
    Regress(regress::Match),
}

/// Precomputed SIMD prefilter extracted from a regex source pattern at compile time.
#[derive(Debug)]
pub(crate) enum Prefilter {
    /// No prefilter; invoke `regress` directly.
    None,
    /// Non-multiline start-of-input anchor `^` with an optional ASCII literal prefix.
    /// Can only ever match at offset 0.
    StartAnchored { prefix: Vec<u8> },
    /// The entire pattern is a fixed case-sensitive ASCII literal with no metacharacters
    /// or captures. Handled directly by `memchr::memmem` without entering `regress`.
    ExactLiteral {
        bytes: Vec<u8>,
        finder: memmem::Finder<'static>,
    },
    /// Every match must begin with `bytes` (ASCII, case-sensitive or case-invariant
    /// non-alphabetic bytes). Uses `memchr`/`memmem` to jump to the first candidate offset.
    LiteralPrefix {
        bytes: Vec<u8>,
        finder: memmem::Finder<'static>,
        start_anchored: bool,
    },
    /// Non-unicode case-insensitive pattern whose first character is an ASCII letter.
    /// Uses SIMD `memchr2(lower, upper)` to jump to candidate offsets.
    AsciiCaseInsensitiveByte {
        lower: u8,
        upper: u8,
        start_anchored: bool,
    },
}

/// Returns `true` if `bytes` contains any top-level alternation `|` outside
/// `(...)` and `[...]`.
fn has_top_level_alternation(bytes: &[u8]) -> bool {
    let mut paren_depth: usize = 0;
    let mut in_class = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 2;
            continue;
        }
        if in_class {
            if b == b']' {
                in_class = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'[' => in_class = true,
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'|' if paren_depth == 0 => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

/// Quantifier classification immediately following a single atom.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Quantifier {
    /// No quantifier follows: atom is required exactly once.
    None,
    /// Atom may match 0 times (`?`, `*`, `{0...}`): cannot be part of required prefix.
    Optional,
    /// Atom must match at least once (`+`, `{n...}` with `n >= 1`): include once then stop.
    AtLeastOnce,
}

fn classify_quantifier(bytes: &[u8], pos: usize) -> Quantifier {
    match bytes.get(pos).copied() {
        Some(b'?' | b'*') => Quantifier::Optional,
        Some(b'+') => Quantifier::AtLeastOnce,
        Some(b'{') => {
            // Check `{digits...}`: only treat as AtLeastOnce if the first digit is `1..=9`
            // and the brace quantifier is well-formed (`{n}` or `{n,}` or `{n,m}`).
            let mut j = pos + 1;
            let mut has_nonzero = false;
            let mut has_digit = false;
            while let Some(&d) = bytes.get(j) {
                if d.is_ascii_digit() {
                    has_digit = true;
                    if d != b'0' {
                        has_nonzero = true;
                    }
                    j += 1;
                } else {
                    break;
                }
            }
            if !has_digit {
                // Not a valid numeric quantifier (literal `{` in non-unicode mode).
                return Quantifier::None;
            }
            if bytes.get(j) == Some(&b',') {
                j += 1;
                while let Some(&d) = bytes.get(j) {
                    if d.is_ascii_digit() {
                        j += 1;
                    } else {
                        break;
                    }
                }
            }
            if bytes.get(j) != Some(&b'}') {
                return Quantifier::None;
            }
            if has_nonzero {
                Quantifier::AtLeastOnce
            } else {
                Quantifier::Optional
            }
        }
        _ => Quantifier::None,
    }
}

/// Maps an escaped ASCII byte (the byte after `\`) to a literal byte if it is
/// unconditionally a single ASCII literal character.
const fn decode_simple_escape(esc: u8) -> Option<u8> {
    match esc {
        b'n' => Some(b'\n'),
        b'r' => Some(b'\r'),
        b't' => Some(b'\t'),
        b'f' => Some(0x0C),
        b'v' => Some(0x0B),
        b'^' | b'$' | b'\\' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'[' | b']' | b'{'
        | b'}' | b'|' | b'/' | b'-' | b'_' | b':' | b';' | b',' | b'=' | b'!' | b'@' | b'#'
        | b'%' | b'&' | b'~' | b'`' | b'\'' | b'"' | b'<' | b'>' | b' ' => Some(esc),
        _ => None,
    }
}

/// Extracts a sound SIMD prefilter from `source` and `flags`.
///
/// Guarantees zero false negatives: whenever `Prefilter` rejects an offset or
/// the entire haystack, `regress` is guaranteed not to match there.
pub(crate) fn extract_prefilter(source: &JsString, flags: RegExpFlags) -> Prefilter {
    let JsStrVariant::Latin1(bytes) = source.as_str().variant() else {
        return Prefilter::None;
    };
    if bytes.is_empty() || !bytes.is_ascii() {
        return Prefilter::None;
    }
    if has_top_level_alternation(bytes) {
        return Prefilter::None;
    }

    let multiline = flags.contains(RegExpFlags::MULTILINE);
    let ignore_case = flags.contains(RegExpFlags::IGNORE_CASE);
    let full_unicode =
        flags.contains(RegExpFlags::UNICODE) || flags.contains(RegExpFlags::UNICODE_SETS);

    let mut prefix = Vec::new();
    let mut start_anchored = false;
    let mut saw_assertion = false;
    let mut has_tail = false;
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'^' => {
                if prefix.is_empty() {
                    if !multiline {
                        start_anchored = true;
                    }
                    saw_assertion = true;
                    i += 1;
                } else {
                    has_tail = true;
                    break;
                }
            }
            b'\\' => {
                let Some(&esc) = bytes.get(i + 1) else {
                    has_tail = true;
                    break;
                };
                if matches!(esc, b'b' | b'B') {
                    if prefix.is_empty() {
                        saw_assertion = true;
                        i += 2;
                        continue;
                    }
                    has_tail = true;
                    break;
                }
                let Some(lit) = decode_simple_escape(esc) else {
                    has_tail = true;
                    break;
                };
                match classify_quantifier(bytes, i + 2) {
                    Quantifier::Optional => {
                        has_tail = true;
                        break;
                    }
                    Quantifier::AtLeastOnce => {
                        prefix.push(lit);
                        has_tail = true;
                        break;
                    }
                    Quantifier::None => {
                        prefix.push(lit);
                        i += 2;
                    }
                }
            }
            b'$' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'|' => {
                has_tail = true;
                break;
            }
            _ => match classify_quantifier(bytes, i + 1) {
                Quantifier::Optional => {
                    has_tail = true;
                    break;
                }
                Quantifier::AtLeastOnce => {
                    prefix.push(b);
                    has_tail = true;
                    break;
                }
                Quantifier::None => {
                    prefix.push(b);
                    i += 1;
                }
            },
        }
    }

    if ignore_case {
        // Non-alphabetic ASCII bytes never participate in ASCII or Unicode case folding.
        let case_invariant_len = prefix
            .iter()
            .take_while(|b| !b.is_ascii_alphabetic())
            .count();
        if case_invariant_len > 0 {
            let invariant = prefix[..case_invariant_len].to_vec();
            if start_anchored {
                return Prefilter::StartAnchored { prefix: invariant };
            }
            let finder = memmem::Finder::new(&invariant).into_owned();
            return Prefilter::LiteralPrefix {
                bytes: invariant,
                finder,
                start_anchored: false,
            };
        }
        if !full_unicode
            && let Some(&first) = prefix.first()
            && first.is_ascii_alphabetic()
        {
            return Prefilter::AsciiCaseInsensitiveByte {
                lower: first.to_ascii_lowercase(),
                upper: first.to_ascii_uppercase(),
                start_anchored,
            };
        }
        if start_anchored {
            return Prefilter::StartAnchored { prefix: Vec::new() };
        }
        return Prefilter::None;
    }

    if !has_tail && !saw_assertion && !start_anchored && !prefix.is_empty() {
        let finder = memmem::Finder::new(&prefix).into_owned();
        return Prefilter::ExactLiteral {
            bytes: prefix,
            finder,
        };
    }

    if start_anchored {
        return Prefilter::StartAnchored { prefix };
    }

    if !prefix.is_empty() {
        let finder = memmem::Finder::new(&prefix).into_owned();
        return Prefilter::LiteralPrefix {
            bytes: prefix,
            finder,
            start_anchored: false,
        };
    }

    Prefilter::None
}

#[inline]
fn starts_with_ascii(input: &JsString, start: usize, needle: &[u8]) -> bool {
    match input.as_str().variant() {
        JsStrVariant::Latin1(haystack) => haystack
            .get(start..)
            .is_some_and(|tail| tail.starts_with(needle)),
        JsStrVariant::Utf16(haystack) => haystack.get(start..).is_some_and(|tail| {
            tail.len() >= needle.len()
                && tail
                    .iter()
                    .zip(needle.iter())
                    .all(|(&cu, &b)| cu == u16::from(b))
        }),
    }
}

#[inline]
fn find_ascii_in_utf16(haystack: &[u16], needle: &[u8]) -> Option<usize> {
    let first = u16::from(*needle.first()?);
    let nlen = needle.len();
    if haystack.len() < nlen {
        return None;
    }
    let last = haystack.len() - nlen;
    let mut i = 0;
    while i <= last {
        if haystack[i] == first {
            let mut matched = true;
            for k in 1..nlen {
                if haystack[i + k] != u16::from(needle[k]) {
                    matched = false;
                    break;
                }
            }
            if matched {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

#[inline]
fn find_ascii_in_latin1(
    haystack: &[u8],
    needle: &[u8],
    finder: &memmem::Finder<'_>,
) -> Option<usize> {
    if needle.len() == 1 {
        memchr::memchr(needle[0], haystack)
    } else {
        finder.find(haystack)
    }
}

#[inline]
fn run_regress(
    matcher: &Regex,
    input: &JsString,
    full_unicode: bool,
    start: usize,
) -> Option<regress::Match> {
    match (full_unicode, input.as_str().variant()) {
        (true | false, JsStrVariant::Latin1(bytes)) => {
            if bytes.is_ascii() {
                // SAFETY: Pure ASCII bytes are valid UTF-8, and every byte index equals
                // the UTF-16 code unit and Unicode code point index.
                let ascii = unsafe { std::str::from_utf8_unchecked(bytes) };
                matcher.find_from(ascii, start).next()
            } else {
                let ucs2 = input.to_vec();
                matcher.find_from_ucs2(&ucs2, start).next()
            }
        }
        (true, JsStrVariant::Utf16(units)) => matcher.find_from_utf16(units, start).next(),
        (false, JsStrVariant::Utf16(units)) => matcher.find_from_ucs2(units, start).next(),
    }
}

/// Finds the first match of `matcher` in `input` at or after `last_index`,
/// accelerating the scan with `prefilter` and zero-copy ASCII dispatch.
pub(crate) fn find_match(
    matcher: &Regex,
    prefilter: &Prefilter,
    full_unicode: bool,
    sticky: bool,
    input: &JsString,
    last_index: usize,
) -> Option<MatchResult> {
    let search_start = match prefilter {
        Prefilter::None => last_index,
        Prefilter::StartAnchored { prefix } => {
            if last_index > 0 {
                return None;
            }
            if !prefix.is_empty() && !starts_with_ascii(input, 0, prefix) {
                return None;
            }
            0
        }
        Prefilter::ExactLiteral { bytes, finder } => {
            if sticky {
                return starts_with_ascii(input, last_index, bytes).then_some(MatchResult::Exact {
                    start: last_index,
                    end: last_index + bytes.len(),
                });
            }
            let rel = match input.as_str().variant() {
                JsStrVariant::Latin1(haystack) => {
                    find_ascii_in_latin1(haystack.get(last_index..)?, bytes, finder)?
                }
                JsStrVariant::Utf16(haystack) => {
                    find_ascii_in_utf16(haystack.get(last_index..)?, bytes)?
                }
            };
            let start = last_index + rel;
            return Some(MatchResult::Exact {
                start,
                end: start + bytes.len(),
            });
        }
        Prefilter::LiteralPrefix {
            bytes,
            finder,
            start_anchored,
        } => {
            if *start_anchored {
                if last_index > 0 || !starts_with_ascii(input, 0, bytes) {
                    return None;
                }
                0
            } else if sticky {
                if !starts_with_ascii(input, last_index, bytes) {
                    return None;
                }
                last_index
            } else {
                let rel = match input.as_str().variant() {
                    JsStrVariant::Latin1(haystack) => {
                        find_ascii_in_latin1(haystack.get(last_index..)?, bytes, finder)?
                    }
                    JsStrVariant::Utf16(haystack) => {
                        find_ascii_in_utf16(haystack.get(last_index..)?, bytes)?
                    }
                };
                last_index + rel
            }
        }
        Prefilter::AsciiCaseInsensitiveByte {
            lower,
            upper,
            start_anchored,
        } => {
            if *start_anchored {
                if last_index > 0 {
                    return None;
                }
                let ok = match input.as_str().variant() {
                    JsStrVariant::Latin1(haystack) => haystack
                        .first()
                        .is_some_and(|&b| b == *lower || b == *upper),
                    JsStrVariant::Utf16(haystack) => haystack
                        .first()
                        .is_some_and(|&u| u == u16::from(*lower) || u == u16::from(*upper)),
                };
                if !ok {
                    return None;
                }
                0
            } else if sticky {
                let ok = match input.as_str().variant() {
                    JsStrVariant::Latin1(haystack) => haystack
                        .get(last_index)
                        .is_some_and(|&b| b == *lower || b == *upper),
                    JsStrVariant::Utf16(haystack) => haystack
                        .get(last_index)
                        .is_some_and(|&u| u == u16::from(*lower) || u == u16::from(*upper)),
                };
                if !ok {
                    return None;
                }
                last_index
            } else {
                let rel = match input.as_str().variant() {
                    JsStrVariant::Latin1(haystack) => {
                        memchr::memchr2(*lower, *upper, haystack.get(last_index..)?)?
                    }
                    JsStrVariant::Utf16(haystack) => haystack
                        .get(last_index..)?
                        .iter()
                        .position(|&u| u == u16::from(*lower) || u == u16::from(*upper))?,
                };
                last_index + rel
            }
        }
    };

    run_regress(matcher, input, full_unicode, search_start).map(MatchResult::Regress)
}
