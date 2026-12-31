//! Helpers for ECMAScript named capturing groups on top of `regress` 0.12.
//!
//! Two ECMAScript semantics require preprocessing before handing a pattern to
//! `regress::Regex::from_unicode`:
//!
//! 1. **Non-Unicode `RegExpIdentifierName` encoding**: in non-Unicode mode,
//!    pattern characters are lowered to UTF-16 code units so surrogate pairs
//!    match UTF-16 units via `find_from_ucs2`. However, ECMAScript always parses
//!    `GroupName` (`(?<Name>...)` and `\k<Name>`) as full Unicode code points
//!    even without `u`/`v` flags. Preserving astral code points inside `<...>`
//!    lets `regress` validate and record the identifier name cleanly.
//!
//! 2. **Duplicate named backreferences**: `regress` 0.12 lowers `\k<name>` when
//!    multiple capturing groups share `name` into an alternation
//!    `BackRef(i_1) | BackRef(i_2) | ...`. Because an unmatched capture group
//!    matches the empty string, the first `undefined` group short-circuits the
//!    alternation instead of matching the participating group. By ECMAScript's
//!    static semantics for duplicate named capturing groups, at most one group
//!    with a given name can be defined at any point during matching, so the
//!    concatenation `(?:\i_1\i_2...\i_k)` is semantically exact: every undefined
//!    group matches `""` and the sole defined group (if any) matches its
//!    captured substring.

use boa_string::{CodePoint, JsStrVariant, JsString};
use rustc_hash::FxHashMap;
use std::fmt::Write as _;

/// Encodes a non-Unicode `RegExp` pattern as UTF-16 code units for `regress`,
/// while keeping astral Unicode code points intact inside `(?<Name>...)` and
/// `\k<Name>` group specifiers.
pub(crate) fn encode_non_unicode_pattern(pattern: &JsString) -> Vec<u32> {
    if let JsStrVariant::Latin1(bytes) = pattern.as_str().variant() {
        return bytes.iter().map(|&b| u32::from(b)).collect();
    }

    let cps: Vec<CodePoint> = pattern.code_points().collect();
    let mut out = Vec::with_capacity(cps.len());
    let mut in_class = false;
    let mut i = 0;

    while i < cps.len() {
        let cp = cps[i];
        match cp.as_u32() {
            0x5C /* \ */ => {
                if !in_class
                    && cps.get(i + 1).copied().map(CodePoint::as_u32) == Some(0x6B /* k */)
                    && cps.get(i + 2).copied().map(CodePoint::as_u32) == Some(0x3C /* < */)
                    && let Some(close) = find_group_name_close(&cps, i + 3)
                {
                    out.push(0x5C);
                    out.push(0x6B);
                    out.push(0x3C);
                    for &name_cp in &cps[i + 3..=close] {
                        out.push(name_cp.as_u32());
                    }
                    i = close + 1;
                    continue;
                }
                push_utf16_units(&mut out, cp);
                i += 1;
                if let Some(&escaped) = cps.get(i) {
                    push_utf16_units(&mut out, escaped);
                    i += 1;
                }
            }
            0x5B /* [ */ if !in_class => {
                in_class = true;
                out.push(0x5B);
                i += 1;
            }
            0x5D /* ] */ if in_class => {
                in_class = false;
                out.push(0x5D);
                i += 1;
            }
            0x28 /* ( */ if !in_class => {
                if cps.get(i + 1).copied().map(CodePoint::as_u32) == Some(0x3F /* ? */)
                    && cps.get(i + 2).copied().map(CodePoint::as_u32) == Some(0x3C /* < */)
                    && !matches!(
                        cps.get(i + 3).copied().map(CodePoint::as_u32),
                        Some(0x3D /* = */ | 0x21 /* ! */)
                    )
                    && let Some(close) = find_group_name_close(&cps, i + 3)
                {
                    out.push(0x28);
                    out.push(0x3F);
                    out.push(0x3C);
                    for &name_cp in &cps[i + 3..=close] {
                        out.push(name_cp.as_u32());
                    }
                    i = close + 1;
                    continue;
                }
                out.push(0x28);
                i += 1;
            }
            _ => {
                push_utf16_units(&mut out, cp);
                i += 1;
            }
        }
    }

    out
}

#[inline]
fn push_utf16_units(out: &mut Vec<u32>, cp: CodePoint) {
    match cp {
        CodePoint::Unicode(c) => {
            let mut buf = [0u16; 2];
            for &unit in c.encode_utf16(&mut buf).iter() {
                out.push(u32::from(unit));
            }
        }
        CodePoint::UnpairedSurrogate(s) => out.push(u32::from(s)),
    }
}

/// Finds the index of the closing `>` of a candidate group name starting at `start`,
/// stopping if a syntax delimiter that cannot appear in a `RegExpIdentifierName` is seen.
fn find_group_name_close(cps: &[CodePoint], start: usize) -> Option<usize> {
    let mut i = start;
    while i < cps.len() {
        match cps[i].as_u32() {
            0x3E /* > */ => return (i > start).then_some(i),
            0x28 /* ( */ | 0x29 /* ) */ | 0x5B /* [ */ | 0x5D /* ] */ | 0x7C /* | */ => {
                return None;
            }
            _ => i += 1,
        }
    }
    None
}

/// Rewrites `\k<name>` backreferences for duplicate named capturing groups into
/// `(?:\i_1\i_2...\i_k)` concatenations. Returns `pattern` unchanged when no
/// capturing group name appears more than once.
pub(crate) fn rewrite_duplicate_named_backrefs(pattern: Vec<u32>, unicode_sets: bool) -> Vec<u32> {
    if !pattern.windows(3).any(|w| w == [0x5C, 0x6B, 0x3C]) {
        return pattern;
    }
    let named_groups = collect_named_group_indices(&pattern, unicode_sets);
    if !named_groups.values().any(|indices| indices.len() > 1) {
        return pattern;
    }

    let mut out = Vec::with_capacity(pattern.len() + 16);
    let mut class_depth: usize = 0;
    let mut i = 0;

    while i < pattern.len() {
        let cp = pattern[i];
        if cp == 0x5C
        /* \ */
        {
            if class_depth == 0
                && pattern.get(i + 1) == Some(&0x6B /* k */)
                && pattern.get(i + 2) == Some(&0x3C /* < */)
                && let Some((name, after_close)) = parse_group_name(&pattern, i + 3)
                && let Some(indices) = named_groups.get(&name)
                && indices.len() > 1
            {
                let mut replacement = String::from("(?:");
                for &idx in indices {
                    let _ = write!(replacement, "\\{idx}");
                }
                replacement.push(')');
                out.extend(replacement.bytes().map(u32::from));
                i = after_close;
                continue;
            }
            out.push(cp);
            i += 1;
            if let Some(&escaped) = pattern.get(i) {
                out.push(escaped);
                i += 1;
            }
            continue;
        }

        if cp == 0x5B
        /* [ */
        {
            if unicode_sets || class_depth == 0 {
                class_depth += 1;
            }
        } else if cp == 0x5D
        /* ] */
        {
            class_depth = class_depth.saturating_sub(1);
        }

        out.push(cp);
        i += 1;
    }

    out
}

/// Scans `pattern` to map each decoded capturing group name to its 1-based capture indices.
fn collect_named_group_indices(pattern: &[u32], unicode_sets: bool) -> FxHashMap<String, Vec<u32>> {
    let mut map: FxHashMap<String, Vec<u32>> = FxHashMap::default();
    let mut capture_index: u32 = 0;
    let mut class_depth: usize = 0;
    let mut i = 0;

    while i < pattern.len() {
        let cp = pattern[i];
        if cp == 0x5C
        /* \ */
        {
            i += 2;
            continue;
        }
        if cp == 0x5B
        /* [ */
        {
            if unicode_sets || class_depth == 0 {
                class_depth += 1;
            }
            i += 1;
            continue;
        }
        if cp == 0x5D
        /* ] */
        {
            class_depth = class_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if class_depth == 0 && cp == 0x28
        /* ( */
        {
            if pattern.get(i + 1) == Some(&0x3F /* ? */) {
                if pattern.get(i + 2) == Some(&0x3C /* < */)
                    && !matches!(pattern.get(i + 3), Some(0x3D /* = */ | 0x21 /* ! */))
                {
                    capture_index = capture_index.saturating_add(1);
                    if let Some((name, after_close)) = parse_group_name(pattern, i + 3) {
                        map.entry(name).or_default().push(capture_index);
                        i = after_close;
                        continue;
                    }
                }
            } else {
                capture_index = capture_index.saturating_add(1);
            }
        }
        i += 1;
    }

    map
}

/// Decodes a `RegExpIdentifierName` ending at `>`, resolving `\u{...}` and
/// `\uXXXX` / surrogate-pair `\uXXXX\uYYYY` escapes to match `regress`.
fn parse_group_name(pattern: &[u32], start: usize) -> Option<(String, usize)> {
    let mut name = String::new();
    let mut i = start;

    while i < pattern.len() {
        let cp = pattern[i];
        if cp == 0x3E
        /* > */
        {
            return (!name.is_empty()).then_some((name, i + 1));
        }
        if cp == 0x5C
        /* \ */
        {
            if pattern.get(i + 1) != Some(&0x75 /* u */) {
                return None;
            }
            let (decoded, next_i) = decode_unicode_escape(pattern, i + 2)?;
            name.push(decoded);
            i = next_i;
            continue;
        }
        let ch = char::from_u32(cp)?;
        name.push(ch);
        i += 1;
    }

    None
}

/// Decodes `{H...}` or `HHHH` (with optional trailing `\uLLLL` low surrogate)
/// starting immediately after `\u`.
fn decode_unicode_escape(pattern: &[u32], pos: usize) -> Option<(char, usize)> {
    if pattern.get(pos) == Some(&0x7B /* { */) {
        let mut val: u32 = 0;
        let mut i = pos + 1;
        let mut digits = 0usize;
        while let Some(&cp) = pattern.get(i) {
            if cp == 0x7D
            /* } */
            {
                if digits == 0 {
                    return None;
                }
                return char::from_u32(val).map(|ch| (ch, i + 1));
            }
            let d = hex_digit(cp)?;
            val = val.checked_shl(4)?.checked_add(d)?;
            if val > 0x10_FFFF {
                return None;
            }
            digits += 1;
            i += 1;
        }
        return None;
    }

    let hi = parse_hex4(pattern, pos)?;
    let next = pos + 4;
    if (0xD800..=0xDBFF).contains(&hi)
        && pattern.get(next) == Some(&0x5C /* \ */)
        && pattern.get(next + 1) == Some(&0x75 /* u */)
        && let Some(lo) = parse_hex4(pattern, next + 2)
        && (0xDC00..=0xDFFF).contains(&lo)
    {
        let combined = 0x1_0000 + ((u32::from(hi) - 0xD800) << 10) + (u32::from(lo) - 0xDC00);
        return char::from_u32(combined).map(|ch| (ch, next + 6));
    }

    char::from_u32(u32::from(hi)).map(|ch| (ch, next))
}

fn parse_hex4(pattern: &[u32], pos: usize) -> Option<u16> {
    let mut val: u16 = 0;
    for offset in 0..4 {
        let d = hex_digit(*pattern.get(pos + offset)?)?;
        #[allow(clippy::cast_possible_truncation)]
        {
            val = (val << 4) | (d as u16);
        }
    }
    Some(val)
}

const fn hex_digit(cp: u32) -> Option<u32> {
    match cp {
        0x30..=0x39 => Some(cp - 0x30),
        0x41..=0x46 => Some(cp - 0x41 + 10),
        0x61..=0x66 => Some(cp - 0x61 + 10),
        _ => None,
    }
}
