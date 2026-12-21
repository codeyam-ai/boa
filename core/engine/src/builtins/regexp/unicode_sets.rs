//! ES2024 `unicodeSets` (`/v`) + `ignoreCase` (`/i`) SimpleCaseFolding normalization.
//!
//! `regress` 0.12 applies case-folding only at the outer `ClassSet::node` boundary rather than
//! to each operand prior to set intersection (`&&`), subtraction (`--`), and complement (`[^...]`
//! and `\P{...}`), and does not case-fold `\q{...}` string disjunctions or treat single-character
//! `\q{c}` items as code points.
//!
//! Because Unicode SimpleCaseFolding defines an equivalence relation on code points, closing
//! every leaf operand under SimpleCaseFolding before `&&`, `--`, and complement preserves exact
//! ES2024 `MaybeSimpleCaseFolding` / `CharacterComplement` semantics while delegating matching
//! to `regress`.

use std::sync::{Mutex, OnceLock};

use regress::{Flags, Regex};
use rustc_hash::{FxHashMap, FxHashSet};

/// Unicode SimpleCaseFolding ranges (`start`, `length`, `delta`, `modulo`), matching
/// `regress` 0.12's `unicodetables::FOLDS`.
const FOLDS: [(u32, u32, i32, u32); 208] = [
    (0x41, 26, 32, 1),
    (0xB5, 1, 775, 1),
    (0xC0, 23, 32, 1),
    (0xD8, 7, 32, 1),
    (0x100, 47, 1, 2),
    (0x132, 5, 1, 2),
    (0x139, 15, 1, 2),
    (0x14A, 45, 1, 2),
    (0x178, 1, -121, 1),
    (0x179, 5, 1, 2),
    (0x17F, 1, -268, 1),
    (0x181, 1, 210, 1),
    (0x182, 3, 1, 2),
    (0x186, 1, 206, 1),
    (0x187, 1, 1, 1),
    (0x189, 2, 205, 1),
    (0x18B, 1, 1, 1),
    (0x18E, 1, 79, 1),
    (0x18F, 1, 202, 1),
    (0x190, 1, 203, 1),
    (0x191, 1, 1, 1),
    (0x193, 1, 205, 1),
    (0x194, 1, 207, 1),
    (0x196, 1, 211, 1),
    (0x197, 1, 209, 1),
    (0x198, 1, 1, 1),
    (0x19C, 1, 211, 1),
    (0x19D, 1, 213, 1),
    (0x19F, 1, 214, 1),
    (0x1A0, 5, 1, 2),
    (0x1A6, 1, 218, 1),
    (0x1A7, 1, 1, 1),
    (0x1A9, 1, 218, 1),
    (0x1AC, 1, 1, 1),
    (0x1AE, 1, 218, 1),
    (0x1AF, 1, 1, 1),
    (0x1B1, 2, 217, 1),
    (0x1B3, 3, 1, 2),
    (0x1B7, 1, 219, 1),
    (0x1B8, 5, 1, 4),
    (0x1C4, 1, 2, 1),
    (0x1C5, 1, 1, 1),
    (0x1C7, 1, 2, 1),
    (0x1C8, 1, 1, 1),
    (0x1CA, 1, 2, 1),
    (0x1CB, 17, 1, 2),
    (0x1DE, 17, 1, 2),
    (0x1F1, 1, 2, 1),
    (0x1F2, 3, 1, 2),
    (0x1F6, 1, -97, 1),
    (0x1F7, 1, -56, 1),
    (0x1F8, 39, 1, 2),
    (0x220, 1, -130, 1),
    (0x222, 17, 1, 2),
    (0x23A, 1, 10795, 1),
    (0x23B, 1, 1, 1),
    (0x23D, 1, -163, 1),
    (0x23E, 1, 10792, 1),
    (0x241, 1, 1, 1),
    (0x243, 1, -195, 1),
    (0x244, 1, 69, 1),
    (0x245, 1, 71, 1),
    (0x246, 9, 1, 2),
    (0x345, 1, 116, 1),
    (0x370, 3, 1, 2),
    (0x376, 1, 1, 1),
    (0x37F, 1, 116, 1),
    (0x386, 1, 38, 1),
    (0x388, 3, 37, 1),
    (0x38C, 1, 64, 1),
    (0x38E, 2, 63, 1),
    (0x391, 17, 32, 1),
    (0x3A3, 9, 32, 1),
    (0x3C2, 1, 1, 1),
    (0x3CF, 1, 8, 1),
    (0x3D0, 1, -30, 1),
    (0x3D1, 1, -25, 1),
    (0x3D5, 1, -15, 1),
    (0x3D6, 1, -22, 1),
    (0x3D8, 23, 1, 2),
    (0x3F0, 1, -54, 1),
    (0x3F1, 1, -48, 1),
    (0x3F4, 1, -60, 1),
    (0x3F5, 1, -64, 1),
    (0x3F7, 1, 1, 1),
    (0x3F9, 1, -7, 1),
    (0x3FA, 1, 1, 1),
    (0x3FD, 3, -130, 1),
    (0x400, 16, 80, 1),
    (0x410, 32, 32, 1),
    (0x460, 33, 1, 2),
    (0x48A, 53, 1, 2),
    (0x4C0, 1, 15, 1),
    (0x4C1, 13, 1, 2),
    (0x4D0, 95, 1, 2),
    (0x531, 38, 48, 1),
    (0x10A0, 38, 7264, 1),
    (0x10C7, 1, 7264, 1),
    (0x10CD, 1, 7264, 1),
    (0x13F8, 6, -8, 1),
    (0x1C80, 1, -6222, 1),
    (0x1C81, 1, -6221, 1),
    (0x1C82, 1, -6212, 1),
    (0x1C83, 2, -6210, 1),
    (0x1C85, 1, -6211, 1),
    (0x1C86, 1, -6204, 1),
    (0x1C87, 1, -6180, 1),
    (0x1C88, 1, 35267, 1),
    (0x1C89, 1, 1, 1),
    (0x1C90, 43, -3008, 1),
    (0x1CBD, 3, -3008, 1),
    (0x1E00, 149, 1, 2),
    (0x1E9B, 1, -58, 1),
    (0x1E9E, 1, -7615, 1),
    (0x1EA0, 95, 1, 2),
    (0x1F08, 8, -8, 1),
    (0x1F18, 6, -8, 1),
    (0x1F28, 8, -8, 1),
    (0x1F38, 8, -8, 1),
    (0x1F48, 6, -8, 1),
    (0x1F59, 7, -8, 2),
    (0x1F68, 8, -8, 1),
    (0x1F88, 8, -8, 1),
    (0x1F98, 8, -8, 1),
    (0x1FA8, 8, -8, 1),
    (0x1FB8, 2, -8, 1),
    (0x1FBA, 2, -74, 1),
    (0x1FBC, 1, -9, 1),
    (0x1FBE, 1, -7173, 1),
    (0x1FC8, 4, -86, 1),
    (0x1FCC, 1, -9, 1),
    (0x1FD3, 1, -7235, 1),
    (0x1FD8, 2, -8, 1),
    (0x1FDA, 2, -100, 1),
    (0x1FE3, 1, -7219, 1),
    (0x1FE8, 2, -8, 1),
    (0x1FEA, 2, -112, 1),
    (0x1FEC, 1, -7, 1),
    (0x1FF8, 2, -128, 1),
    (0x1FFA, 2, -126, 1),
    (0x1FFC, 1, -9, 1),
    (0x2126, 1, -7517, 1),
    (0x212A, 1, -8383, 1),
    (0x212B, 1, -8262, 1),
    (0x2132, 1, 28, 1),
    (0x2160, 16, 16, 1),
    (0x2183, 1, 1, 1),
    (0x24B6, 26, 26, 1),
    (0x2C00, 48, 48, 1),
    (0x2C60, 1, 1, 1),
    (0x2C62, 1, -10743, 1),
    (0x2C63, 1, -3814, 1),
    (0x2C64, 1, -10727, 1),
    (0x2C67, 5, 1, 2),
    (0x2C6D, 1, -10780, 1),
    (0x2C6E, 1, -10749, 1),
    (0x2C6F, 1, -10783, 1),
    (0x2C70, 1, -10782, 1),
    (0x2C72, 1, 1, 1),
    (0x2C75, 1, 1, 1),
    (0x2C7E, 2, -10815, 1),
    (0x2C80, 99, 1, 2),
    (0x2CEB, 3, 1, 2),
    (0x2CF2, 1, 1, 1),
    (0xA640, 45, 1, 2),
    (0xA680, 27, 1, 2),
    (0xA722, 13, 1, 2),
    (0xA732, 61, 1, 2),
    (0xA779, 3, 1, 2),
    (0xA77D, 1, -35332, 1),
    (0xA77E, 9, 1, 2),
    (0xA78B, 1, 1, 1),
    (0xA78D, 1, -42280, 1),
    (0xA790, 3, 1, 2),
    (0xA796, 19, 1, 2),
    (0xA7AA, 1, -42308, 1),
    (0xA7AB, 1, -42319, 1),
    (0xA7AC, 1, -42315, 1),
    (0xA7AD, 1, -42305, 1),
    (0xA7AE, 1, -42308, 1),
    (0xA7B0, 1, -42258, 1),
    (0xA7B1, 1, -42282, 1),
    (0xA7B2, 1, -42261, 1),
    (0xA7B3, 1, 928, 1),
    (0xA7B4, 15, 1, 2),
    (0xA7C4, 1, -48, 1),
    (0xA7C5, 1, -42307, 1),
    (0xA7C6, 1, -35384, 1),
    (0xA7C7, 3, 1, 2),
    (0xA7CB, 1, -42343, 1),
    (0xA7CC, 15, 1, 2),
    (0xA7DC, 1, -42561, 1),
    (0xA7F5, 1, 1, 1),
    (0xAB70, 80, -38864, 1),
    (0xFB05, 1, 1, 1),
    (0xFF21, 26, 32, 1),
    (0x10400, 40, 40, 1),
    (0x104B0, 36, 40, 1),
    (0x10570, 11, 39, 1),
    (0x1057C, 15, 39, 1),
    (0x1058C, 7, 39, 1),
    (0x10594, 2, 39, 1),
    (0x10C80, 51, 64, 1),
    (0x10D50, 22, 32, 1),
    (0x118A0, 32, 32, 1),
    (0x16E40, 32, 32, 1),
    (0x16EA0, 25, 27, 1),
    (0x1E900, 34, 34, 1),
];

struct CaseFoldData {
    fold_map: FxHashMap<u32, u32>,
    equiv_classes: FxHashMap<u32, Vec<u32>>,
    case_folded_chars: Vec<u32>,
}

impl CaseFoldData {
    fn get() -> &'static Self {
        static DATA: OnceLock<CaseFoldData> = OnceLock::new();
        DATA.get_or_init(|| {
            let mut raw = FxHashMap::default();
            for &(start, len, delta, modulo) in &FOLDS {
                let mut offset = 0;
                while offset < len {
                    let cp = start + offset;
                    let folded = (cp as i32 + delta) as u32;
                    raw.insert(cp, folded);
                    offset += modulo;
                }
            }

            // Compute fixed-point canonical fold target for every mapped code point.
            let mut fold_map = FxHashMap::default();
            let mut classes: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
            for (&cp, _) in &raw {
                let mut cur = cp;
                while let Some(&next) = raw.get(&cur) {
                    if next == cur {
                        break;
                    }
                    cur = next;
                }
                fold_map.insert(cp, cur);
                let entry = classes.entry(cur).or_insert_with(|| vec![cur]);
                if !entry.contains(&cp) {
                    entry.push(cp);
                }
            }

            let mut case_folded_chars = Vec::new();
            for members in classes.values_mut() {
                members.sort_unstable();
                members.dedup();
                case_folded_chars.extend_from_slice(members);
            }
            case_folded_chars.sort_unstable();
            case_folded_chars.dedup();

            CaseFoldData {
                fold_map,
                equiv_classes: classes,
                case_folded_chars,
            }
        })
    }

    #[inline]
    fn fold(&self, cp: u32) -> u32 {
        self.fold_map.get(&cp).copied().unwrap_or(cp)
    }

    #[inline]
    fn equiv_class(&self, cp: u32) -> Option<&[u32]> {
        let canon = self.fold(cp);
        self.equiv_classes.get(&canon).map(Vec::as_slice)
    }
}

/// Computes and caches the finite set of code points `Δ(prop) = add_icase(prop) \ prop`
/// for a Unicode character property escape `\p{prop}`.
///
/// Returns `None` if `prop` is invalid or is a property of strings (which cannot be complemented).
fn property_icase_delta(prop_expr: &str) -> Option<Vec<u32>> {
    static CACHE: OnceLock<Mutex<FxHashMap<String, Option<Vec<u32>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(FxHashMap::default()));
    if let Ok(guard) = cache.lock()
        && let Some(cached) = guard.get(prop_expr)
    {
        return cached.clone();
    }

    let v_flags = Flags {
        unicode_sets: true,
        ..Flags::default()
    };

    // Negated class rejects both invalid properties and string-only properties (e.g. Basic_Emoji).
    let neg_pat = format!(r"[^\p{{{prop_expr}}}]");
    if Regex::with_flags(&neg_pat, v_flags).is_err() {
        if let Ok(mut guard) = cache.lock() {
            guard.insert(prop_expr.to_owned(), None);
        }
        return None;
    }

    let pos_pat = format!(r"^\p{{{prop_expr}}}$");
    let Ok(re) = Regex::with_flags(&pos_pat, v_flags) else {
        if let Ok(mut guard) = cache.lock() {
            guard.insert(prop_expr.to_owned(), None);
        }
        return None;
    };

    let data = CaseFoldData::get();
    let mut matched = FxHashSet::default();
    let mut buf = [0u8; 4];
    for &cp in &data.case_folded_chars {
        if let Some(ch) = char::from_u32(cp) {
            let s = ch.encode_utf8(&mut buf);
            if re.find(s).is_some() {
                matched.insert(cp);
            }
        }
    }

    let mut delta = Vec::new();
    for &cp in &matched {
        if let Some(cls) = data.equiv_class(cp) {
            for &other in cls {
                if !matched.contains(&other) {
                    delta.push(other);
                }
            }
        }
    }
    delta.sort_unstable();
    delta.dedup();

    if let Ok(mut guard) = cache.lock() {
        guard.insert(prop_expr.to_owned(), Some(delta.clone()));
    }
    Some(delta)
}

/// Rewrites a `/v` (`unicodeSets`) pattern so that SimpleCaseFolding is applied to leaf
/// operands before complement (`\P{...}`, `[^...]`), intersection (`&&`), and subtraction (`--`),
/// and so `\q{...}` string disjunctions are case-folded per ES2024 `MaybeSimpleCaseFolding`.
pub(crate) fn rewrite_unicode_sets_icase(pattern: &[u32], initial_icase: bool) -> Vec<u32> {
    if !initial_icase && !contains_modifier_group(pattern) {
        return pattern.to_vec();
    }

    let mut rewriter = Rewriter {
        src: pattern,
        pos: 0,
        out: Vec::with_capacity(pattern.len() + 32),
        icase_stack: vec![initial_icase],
    };
    rewriter.rewrite_pattern();
    rewriter.out
}

fn contains_modifier_group(pattern: &[u32]) -> bool {
    pattern
        .windows(2)
        .any(|w| w[0] == u32::from(b'(') && w[1] == u32::from(b'?'))
}

struct Rewriter<'a> {
    src: &'a [u32],
    pos: usize,
    out: Vec<u32>,
    icase_stack: Vec<bool>,
}

impl Rewriter<'_> {
    #[inline]
    fn icase(&self) -> bool {
        self.icase_stack.last().copied().unwrap_or(false)
    }

    #[inline]
    fn peek(&self) -> Option<u32> {
        self.src.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u32> {
        self.src.get(self.pos + offset).copied()
    }

    #[inline]
    fn next(&mut self) -> Option<u32> {
        let cp = self.src.get(self.pos).copied()?;
        self.pos += 1;
        Some(cp)
    }

    #[inline]
    fn push_next(&mut self) {
        if let Some(cp) = self.next() {
            self.out.push(cp);
        }
    }

    fn push_ascii(&mut self, s: &str) {
        for b in s.bytes() {
            self.out.push(u32::from(b));
        }
    }

    fn push_escaped_cp(&mut self, cp: u32) {
        let s = format!(r"\u{{{cp:x}}}");
        self.push_ascii(&s);
    }

    fn rewrite_pattern(&mut self) {
        while let Some(cp) = self.peek() {
            match cp {
                0x5C /* \ */ => {
                    if self.icase()
                        && matches!(self.peek_at(1), Some(0x70 /* p */ | 0x50 /* P */))
                        && self.peek_at(2) == Some(0x7B /* { */)
                    {
                        let negate = self.peek_at(1) == Some(0x50);
                        let saved = self.pos;
                        self.pos += 3;
                        if let Some(prop) = self.read_braced_ascii() {
                            if let Some(delta) = property_icase_delta(&prop) {
                                if negate {
                                    self.push_ascii(r"[^\p{");
                                    self.push_ascii(&prop);
                                    self.out.push(0x7D);
                                    for d in delta {
                                        self.push_escaped_cp(d);
                                    }
                                    self.out.push(0x5D);
                                    continue;
                                } else if !delta.is_empty() {
                                    self.push_ascii(r"[\p{");
                                    self.push_ascii(&prop);
                                    self.out.push(0x7D);
                                    for d in delta {
                                        self.push_escaped_cp(d);
                                    }
                                    self.out.push(0x5D);
                                    continue;
                                }
                            }
                        }
                        self.pos = saved;
                    }
                    // Copy backslash + following code point verbatim.
                    self.push_next();
                    self.push_next();
                }
                0x5B /* [ */ => {
                    if self.icase() {
                        self.rewrite_class_set();
                    } else {
                        self.copy_class_set_verbatim();
                    }
                }
                0x28 /* ( */ => {
                    self.push_next();
                    let next_icase = self.parse_group_icase_override();
                    self.icase_stack.push(next_icase);
                }
                0x29 /* ) */ => {
                    self.push_next();
                    if self.icase_stack.len() > 1 {
                        self.icase_stack.pop();
                    }
                }
                _ => {
                    self.push_next();
                }
            }
        }
    }

    /// Inspects `(?:...)` / `(?i:...)` / `(?-i:...)` modifiers after `(` has been consumed,
    /// without advancing `self.pos`.
    fn parse_group_icase_override(&self) -> bool {
        let mut icase = self.icase();
        if self.peek() != Some(0x3F /* ? */) {
            return icase;
        }
        let mut i = self.pos + 1;
        let mut neg = false;
        while let Some(&cp) = self.src.get(i) {
            match cp {
                0x69 /* i */ => icase = !neg,
                0x6D /* m */ | 0x73 /* s */ => {}
                0x2D /* - */ if !neg => neg = true,
                0x3A /* : */ => return icase,
                _ => return self.icase(),
            }
            i += 1;
        }
        self.icase()
    }

    fn copy_class_set_verbatim(&mut self) {
        let mut depth = 0usize;
        while let Some(cp) = self.next() {
            self.out.push(cp);
            match cp {
                0x5C /* \ */ => {
                    if let Some(esc) = self.next() {
                        self.out.push(esc);
                    }
                }
                0x5B /* [ */ => depth += 1,
                0x5D /* ] */ => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return;
                    }
                }
                _ => {}
            }
        }
    }

    fn read_braced_ascii(&mut self) -> Option<String> {
        let mut buf = String::new();
        while let Some(cp) = self.next() {
            if cp == 0x7D
            /* } */
            {
                return Some(buf);
            }
            let ch = char::from_u32(cp)?;
            if !ch.is_ascii() {
                return None;
            }
            buf.push(ch);
        }
        None
    }

    fn rewrite_class_set(&mut self) {
        debug_assert_eq!(self.peek(), Some(0x5B));
        self.push_next(); // '['
        if self.peek() == Some(0x5E /* ^ */) {
            self.push_next();
        }

        while let Some(cp) = self.peek() {
            match cp {
                0x5D /* ] */ => {
                    self.push_next();
                    return;
                }
                0x5B /* [ */ => {
                    self.rewrite_class_set();
                }
                0x26 /* & */ if self.peek_at(1) == Some(0x26) => {
                    self.push_next();
                    self.push_next();
                }
                0x2D /* - */ if self.peek_at(1) == Some(0x2D) => {
                    self.push_next();
                    self.push_next();
                }
                0x5C /* \ */ => {
                    match self.peek_at(1) {
                        Some(0x70 /* p */ | 0x50 /* P */) if self.peek_at(2) == Some(0x7B) => {
                            let negate = self.peek_at(1) == Some(0x50);
                            let saved = self.pos;
                            self.pos += 3;
                            if let Some(prop) = self.read_braced_ascii() {
                                if let Some(delta) = property_icase_delta(&prop) {
                                    if negate {
                                        self.push_ascii(r"[^\p{");
                                        self.push_ascii(&prop);
                                        self.out.push(0x7D);
                                        for d in delta {
                                            self.push_escaped_cp(d);
                                        }
                                        self.out.push(0x5D);
                                        continue;
                                    } else if !delta.is_empty() {
                                        self.push_ascii(r"[\p{");
                                        self.push_ascii(&prop);
                                        self.out.push(0x7D);
                                        for d in delta {
                                            self.push_escaped_cp(d);
                                        }
                                        self.out.push(0x5D);
                                        continue;
                                    }
                                }
                            }
                            self.pos = saved;
                            self.push_next();
                            self.push_next();
                        }
                        Some(0x71 /* q */) if self.peek_at(2) == Some(0x7B) => {
                            let saved = self.pos;
                            if !self.rewrite_string_disjunction() {
                                self.pos = saved;
                                self.push_next();
                                self.push_next();
                            }
                        }
                        Some(0x77 /* w */) => {
                            self.pos += 2;
                            self.push_ascii(r"[\w\u{17f}\u{212a}]");
                        }
                        Some(0x57 /* W */) => {
                            self.pos += 2;
                            self.push_ascii(r"[^\w\u{17f}\u{212a}]");
                        }
                        Some(0x64 /* d */ | 0x44 /* D */ | 0x73 /* s */ | 0x53 /* S */) => {
                            self.push_next();
                            self.push_next();
                        }
                        _ => {
                            self.rewrite_class_set_char_or_range();
                        }
                    }
                }
                _ => {
                    self.rewrite_class_set_char_or_range();
                }
            }
        }
    }

    fn rewrite_class_set_char_or_range(&mut self) {
        let start = self.pos;
        let Some(first) = self.parse_class_set_char() else {
            if let Some(cp) = self.next() {
                self.out.push(cp);
            }
            return;
        };
        let after_first = self.pos;

        // Check for a range `first - last` (single '-', not '--', and not before ']').
        if self.peek() == Some(0x2D /* - */)
            && self.peek_at(1) != Some(0x2D)
            && self.peek_at(1) != Some(0x5D)
        {
            self.pos += 1; // consume '-'
            let before_last = self.pos;
            if let Some(last) = self.parse_class_set_char()
                && first <= last
            {
                let after_last = self.pos;
                self.out.extend_from_slice(&self.src[start..after_last]);
                let data = CaseFoldData::get();
                let mut extras = Vec::new();
                for &cp in &data.case_folded_chars {
                    if cp >= first
                        && cp <= last
                        && let Some(cls) = data.equiv_class(cp)
                    {
                        for &other in cls {
                            if other < first || other > last {
                                extras.push(other);
                            }
                        }
                    }
                }
                extras.sort_unstable();
                extras.dedup();
                for cp in extras {
                    self.push_escaped_cp(cp);
                }
                return;
            }
            // Not a valid range; backtrack to after `first` (before `-`).
            self.pos = before_last - 1;
        }

        let data = CaseFoldData::get();
        if let Some(cls) = data.equiv_class(first)
            && cls.len() > 1
        {
            self.out.push(0x5B); // '['
            for &cp in cls {
                self.push_escaped_cp(cp);
            }
            self.out.push(0x5D); // ']'
        } else {
            self.out.extend_from_slice(&self.src[start..after_first]);
        }
    }

    fn rewrite_string_disjunction(&mut self) -> bool {
        debug_assert_eq!(self.peek(), Some(0x5C));
        debug_assert_eq!(self.peek_at(1), Some(0x71));
        debug_assert_eq!(self.peek_at(2), Some(0x7B));
        self.pos += 3;

        let mut alts: Vec<Vec<u32>> = Vec::new();
        let mut cur: Vec<u32> = Vec::new();
        loop {
            match self.peek() {
                Some(0x7D /* } */) => {
                    self.pos += 1;
                    alts.push(cur);
                    break;
                }
                Some(0x7C /* | */) => {
                    self.pos += 1;
                    alts.push(std::mem::take(&mut cur));
                }
                Some(_) => {
                    let Some(cp) = self.parse_class_set_char() else {
                        return false;
                    };
                    cur.push(cp);
                }
                None => return false,
            }
        }

        let data = CaseFoldData::get();
        let mut single_cps: Vec<u32> = Vec::new();
        let mut multi_alts: Vec<Vec<u32>> = Vec::new();

        for alt in alts {
            if alt.len() == 1 {
                let cp = alt[0];
                if let Some(cls) = data.equiv_class(cp) {
                    single_cps.extend_from_slice(cls);
                } else {
                    single_cps.push(cp);
                }
            } else {
                let folded: Vec<u32> = alt.into_iter().map(|cp| data.fold(cp)).collect();
                if !multi_alts.contains(&folded) {
                    multi_alts.push(folded);
                }
            }
        }
        single_cps.sort_unstable();
        single_cps.dedup();

        if multi_alts.is_empty() && !single_cps.is_empty() {
            self.out.push(0x5B);
            for cp in single_cps {
                self.push_escaped_cp(cp);
            }
            self.out.push(0x5D);
        } else if single_cps.is_empty() {
            self.push_ascii(r"\q{");
            for (idx, alt) in multi_alts.iter().enumerate() {
                if idx > 0 {
                    self.out.push(0x7C);
                }
                for &cp in alt {
                    self.push_escaped_cp(cp);
                }
            }
            self.out.push(0x7D);
        } else {
            self.out.push(0x5B);
            self.out.push(0x5B);
            for cp in single_cps {
                self.push_escaped_cp(cp);
            }
            self.out.push(0x5D);
            self.push_ascii(r"\q{");
            for (idx, alt) in multi_alts.iter().enumerate() {
                if idx > 0 {
                    self.out.push(0x7C);
                }
                for &cp in alt {
                    self.push_escaped_cp(cp);
                }
            }
            self.out.push(0x7D);
            self.out.push(0x5D);
        }
        true
    }

    fn parse_class_set_char(&mut self) -> Option<u32> {
        let cp = self.next()?;
        if cp != 0x5C
        /* \ */
        {
            return Some(cp);
        }
        let esc = self.next()?;
        match esc {
            0x62 /* b */ => Some(0x08),
            0x66 /* f */ => Some(0x0C),
            0x6E /* n */ => Some(0x0A),
            0x72 /* r */ => Some(0x0D),
            0x74 /* t */ => Some(0x09),
            0x76 /* v */ => Some(0x0B),
            0x30 /* 0 */ => Some(0x00),
            0x63 /* c */ => {
                let c = self.next()?;
                if c <= 0x7F && (c as u8).is_ascii_alphabetic() {
                    Some(c % 32)
                } else {
                    None
                }
            }
            0x78 /* x */ => self.parse_hex_fixed(2),
            0x75 /* u */ => {
                if self.peek() == Some(0x7B /* { */) {
                    self.pos += 1;
                    let mut val = 0u32;
                    let mut digits = 0usize;
                    while let Some(c) = self.next() {
                        if c == 0x7D /* } */ {
                            return (digits > 0 && val <= 0x10_FFFF).then_some(val);
                        }
                        let d = hex_digit(c)?;
                        val = val.checked_mul(16)?.checked_add(d)?;
                        if val > 0x10_FFFF {
                            return None;
                        }
                        digits += 1;
                    }
                    None
                } else {
                    let hi = self.parse_hex_fixed(4)?;
                    if (0xD800..=0xDBFF).contains(&hi)
                        && self.peek() == Some(0x5C)
                        && self.peek_at(1) == Some(0x75)
                        && self.peek_at(2) != Some(0x7B)
                    {
                        let saved = self.pos;
                        self.pos += 2;
                        if let Some(lo) = self.parse_hex_fixed(4)
                            && (0xDC00..=0xDFFF).contains(&lo)
                        {
                            return Some(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00));
                        }
                        self.pos = saved;
                    }
                    Some(hi)
                }
            }
            _ => Some(esc),
        }
    }

    fn parse_hex_fixed(&mut self, count: usize) -> Option<u32> {
        let mut val = 0u32;
        for _ in 0..count {
            let d = hex_digit(self.next()?)?;
            val = (val << 4) | d;
        }
        Some(val)
    }
}

#[inline]
fn hex_digit(cp: u32) -> Option<u32> {
    match cp {
        0x30..=0x39 => Some(cp - 0x30),
        0x41..=0x46 => Some(cp - 0x41 + 10),
        0x61..=0x66 => Some(cp - 0x61 + 10),
        _ => None,
    }
}
