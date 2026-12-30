//! Conservative, zero-allocation ASCII ECMAScript function body pre-scanner.
//!
//! Validates a strict, early-error-free subset of ECMAScript statements and
//! expressions directly on the buffered UTF-8 slice so uncalled function bodies
//! can defer AST construction and scope analysis until first invocation.
//! Any unrecognized construct, non-ASCII byte, potential early error, or
//! buffer boundary returns `None` without mutating lexer state so the full
//! recursive-descent parser handles it.

const MAX_DEPTH: u8 = 48;

struct PreScanner<'a> {
    s: &'a [u8],
    i: usize,
    line: u32,
    col: u32,
    strict: bool,
    loop_depth: u16,
    switch_depth: u16,
}

/// Validates a function body starting immediately after `{` and returns the
/// byte index of the matching `}`, updating `line` and `col` to the position
/// right after `}`. Returns `None` to fall back to the full parser.
pub(super) fn prescan_body(
    slice: &[u8],
    start: usize,
    line: &mut u32,
    col: &mut u32,
    strict: bool,
) -> Option<usize> {
    let mut ps = PreScanner {
        s: slice,
        i: start,
        line: *line,
        col: *col,
        strict,
        loop_depth: 0,
        switch_depth: 0,
    };
    let close_idx = ps.body_inner(0)?;
    *line = ps.line;
    *col = ps.col;
    Some(close_idx)
}

#[inline]
const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

#[inline]
const fn is_ident_part(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

#[inline]
fn is_forbidden_value_ident(ident: &[u8]) -> bool {
    if ident.len() < 2 || ident.len() > 10 || !ident.iter().all(u8::is_ascii_lowercase) {
        return false;
    }
    matches!(
        ident,
        b"if"
            | b"in"
            | b"do"
            | b"var"
            | b"let"
            | b"for"
            | b"new"
            | b"try"
            | b"else"
            | b"case"
            | b"void"
            | b"with"
            | b"eval"
            | b"enum"
            | b"const"
            | b"class"
            | b"while"
            | b"break"
            | b"catch"
            | b"throw"
            | b"super"
            | b"yield"
            | b"await"
            | b"async"
            | b"return"
            | b"switch"
            | b"typeof"
            | b"delete"
            | b"export"
            | b"import"
            | b"static"
            | b"public"
            | b"default"
            | b"finally"
            | b"extends"
            | b"package"
            | b"private"
            | b"function"
            | b"continue"
            | b"debugger"
            | b"arguments"
            | b"protected"
            | b"interface"
            | b"instanceof"
            | b"implements"
    )
}

#[inline]
fn is_forbidden_binding_ident(ident: &[u8]) -> bool {
    is_forbidden_value_ident(ident) || matches!(ident, b"this" | b"true" | b"false" | b"null")
}

impl<'a> PreScanner<'a> {
    /// Skips ASCII spaces, tabs, newlines, and `//` / `/* */` comments.
    /// Returns `Some(saw_newline)` or `None` on `\r`, non-ASCII in comment, or unclosed `/*`.
    #[inline]
    fn skip_ws(&mut self) -> Option<bool> {
        let mut saw_nl = false;
        let len = self.s.len();
        while self.i < len {
            match self.s[self.i] {
                b' ' | b'\t' => {
                    self.i += 1;
                    self.col += 1;
                }
                b'\n' => {
                    self.i += 1;
                    self.line += 1;
                    self.col = 1;
                    saw_nl = true;
                }
                b'\r' => return None,
                b'/' if self.i + 1 < len && self.s[self.i + 1] == b'/' => {
                    self.i += 2;
                    self.col += 2;
                    while self.i < len {
                        let b = self.s[self.i];
                        if b == b'\n' {
                            self.i += 1;
                            self.line += 1;
                            self.col = 1;
                            saw_nl = true;
                            break;
                        }
                        if b >= 0x80 || b == b'\r' {
                            return None;
                        }
                        self.i += 1;
                        self.col += 1;
                    }
                }
                b'/' if self.i + 1 < len && self.s[self.i + 1] == b'*' => {
                    self.i += 2;
                    self.col += 2;
                    let mut closed = false;
                    while self.i + 1 < len {
                        let b = self.s[self.i];
                        if b == b'*' && self.s[self.i + 1] == b'/' {
                            self.i += 2;
                            self.col += 2;
                            closed = true;
                            break;
                        }
                        if b == b'\n' {
                            self.i += 1;
                            self.line += 1;
                            self.col = 1;
                            saw_nl = true;
                        } else if b >= 0x80 || b == b'\r' {
                            return None;
                        } else {
                            self.i += 1;
                            self.col += 1;
                        }
                    }
                    if !closed {
                        return None;
                    }
                }
                _ => break,
            }
        }
        Some(saw_nl)
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn bump(&mut self, n: usize) {
        self.i += n;
        self.col += n as u32;
    }

    #[inline]
    fn expect_byte(&mut self, b: u8) -> Option<()> {
        self.skip_ws()?;
        if self.peek() == Some(b) {
            self.bump(1);
            Some(())
        } else {
            None
        }
    }

    #[inline]
    fn eat_keyword(&mut self, kw: &[u8]) -> bool {
        let end = self.i + kw.len();
        if end <= self.s.len()
            && &self.s[self.i..end] == kw
            && !self
                .s
                .get(end)
                .copied()
                .is_some_and(|b| is_ident_part(b) || b >= 0x80 || b == b'\\')
        {
            self.bump(kw.len());
            true
        } else {
            false
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn scan_ident(&mut self) -> Option<&'a [u8]> {
        let start = self.i;
        let b = *self.s.get(start)?;
        if !is_ident_start(b) {
            return None;
        }
        let mut idx = start + 1;
        while idx < self.s.len() && is_ident_part(self.s[idx]) {
            idx += 1;
        }
        if idx < self.s.len() && (self.s[idx] >= 0x80 || self.s[idx] == b'\\') {
            return None;
        }
        self.col += (idx - start) as u32;
        self.i = idx;
        Some(&self.s[start..idx])
    }

    #[inline]
    fn scan_binding_ident(&mut self) -> Option<&'a [u8]> {
        let ident = self.scan_ident()?;
        if is_forbidden_binding_ident(ident) {
            return None;
        }
        Some(ident)
    }

    /// Scans a single/double-quoted ASCII string with safe escapes only.
    fn scan_string(&mut self) -> Option<()> {
        let quote = self.peek()?;
        if quote != b'"' && quote != b'\'' {
            return None;
        }
        self.bump(1);
        let len = self.s.len();
        while self.i < len {
            let b = self.s[self.i];
            if b == quote {
                self.bump(1);
                return Some(());
            }
            if b == b'\\' {
                if self.i + 1 >= len {
                    return None;
                }
                let esc = self.s[self.i + 1];
                match esc {
                    b'\\' | b'"' | b'\'' | b'n' | b'r' | b't' | b'b' | b'f' | b'v' | b'/' => {
                        self.bump(2);
                    }
                    b'0' => {
                        // `\0` is valid in strict mode only when not followed by a decimal digit.
                        if self.s.get(self.i + 2).is_some_and(u8::is_ascii_digit) {
                            return None;
                        }
                        self.bump(2);
                    }
                    b'x' => {
                        if self.i + 3 >= len
                            || !self.s[self.i + 2].is_ascii_hexdigit()
                            || !self.s[self.i + 3].is_ascii_hexdigit()
                        {
                            return None;
                        }
                        self.bump(4);
                    }
                    b'u' => {
                        if self.i + 5 >= len
                            || !self.s[self.i + 2].is_ascii_hexdigit()
                            || !self.s[self.i + 3].is_ascii_hexdigit()
                            || !self.s[self.i + 4].is_ascii_hexdigit()
                            || !self.s[self.i + 5].is_ascii_hexdigit()
                        {
                            return None;
                        }
                        self.bump(6);
                    }
                    _ => return None,
                }
            } else if b >= 0x80 || b == b'\n' || b == b'\r' {
                return None;
            } else {
                self.bump(1);
            }
        }
        None
    }

    /// Scans an ASCII decimal or hex numeric literal (no legacy octals, `BigInts`, or separators).
    fn scan_number(&mut self) -> Option<()> {
        let len = self.s.len();
        let b = self.peek()?;
        if b == b'.' {
            if !self.s.get(self.i + 1).is_some_and(u8::is_ascii_digit) {
                return None;
            }
            self.bump(1);
            while self.i < len && self.s[self.i].is_ascii_digit() {
                self.bump(1);
            }
        } else if b == b'0' {
            self.bump(1);
            match self.peek() {
                Some(b'x' | b'X') => {
                    self.bump(1);
                    if !self.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
                        return None;
                    }
                    while self.i < len && self.s[self.i].is_ascii_hexdigit() {
                        self.bump(1);
                    }
                    // Hex cannot have `.` or exponent, check trailing boundary below.
                    if self
                        .peek()
                        .is_some_and(|c| is_ident_part(c) || c >= 0x80 || c == b'\\' || c == b'.')
                    {
                        return None;
                    }
                    return Some(());
                }
                Some(b'0'..=b'9') => return None, // Reject legacy/non-octal leading zero.
                Some(b'.') => {
                    self.bump(1);
                    while self.i < len && self.s[self.i].is_ascii_digit() {
                        self.bump(1);
                    }
                }
                _ => {}
            }
        } else if b.is_ascii_digit() {
            while self.i < len && self.s[self.i].is_ascii_digit() {
                self.bump(1);
            }
            if self.peek() == Some(b'.') {
                self.bump(1);
                while self.i < len && self.s[self.i].is_ascii_digit() {
                    self.bump(1);
                }
            }
        } else {
            return None;
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.bump(1);
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump(1);
            }
            if !self.peek().is_some_and(|c| c.is_ascii_digit()) {
                return None;
            }
            while self.i < len && self.s[self.i].is_ascii_digit() {
                self.bump(1);
            }
        }

        if self
            .peek()
            .is_some_and(|c| is_ident_part(c) || c >= 0x80 || c == b'\\')
        {
            return None;
        }
        Some(())
    }

    /// Consumes a statement terminator: `;`, a newline (ASI), or lookahead `}`.
    fn stmt_end(&mut self) -> Option<()> {
        let saw_nl = self.skip_ws()?;
        match self.peek() {
            Some(b';') => {
                self.bump(1);
                Some(())
            }
            Some(b'}') => Some(()),
            Some(_) if saw_nl => Some(()),
            _ => None,
        }
    }

    /// Validates a `{ ... }` function body starting just after `{`, returning the index of `}`.
    fn body_inner(&mut self, depth: u8) -> Option<usize> {
        if depth > MAX_DEPTH {
            return None;
        }
        // In non-strict mode, reject a leading string literal so `"use strict"` directives
        // cannot change strictness without running full parser early-error checks.
        if !self.strict {
            self.skip_ws()?;
            if matches!(self.peek(), Some(b'"' | b'\'')) {
                return None;
            }
        }
        loop {
            self.skip_ws()?;
            if self.peek()? == b'}' {
                let close_idx = self.i;
                self.bump(1);
                return Some(close_idx);
            }
            self.stmt(true, depth + 1)?;
        }
    }

    fn stmt(&mut self, allow_fn_decl: bool, depth: u8) -> Option<()> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_ws()?;
        let b = self.peek()?;
        match b {
            b';' => {
                self.bump(1);
                Some(())
            }
            b'{' => {
                self.bump(1);
                loop {
                    self.skip_ws()?;
                    if self.peek()? == b'}' {
                        self.bump(1);
                        return Some(());
                    }
                    self.stmt(false, depth + 1)?;
                }
            }
            _ => {
                if self.eat_keyword(b"var") {
                    self.var_decl_list(true, depth + 1)?;
                    return self.stmt_end();
                }
                if self.eat_keyword(b"return") {
                    let saw_nl = self.skip_ws()?;
                    if saw_nl || matches!(self.peek(), Some(b';' | b'}')) {
                        if self.peek() == Some(b';') {
                            self.bump(1);
                        }
                        return Some(());
                    }
                    self.expr(true, depth + 1)?;
                    return self.stmt_end();
                }
                if self.eat_keyword(b"throw") {
                    let saw_nl = self.skip_ws()?;
                    if saw_nl {
                        return None;
                    }
                    self.expr(true, depth + 1)?;
                    return self.stmt_end();
                }
                if self.eat_keyword(b"if") {
                    self.expect_byte(b'(')?;
                    self.expr(true, depth + 1)?;
                    self.expect_byte(b')')?;
                    self.stmt(false, depth + 1)?;
                    self.skip_ws()?;
                    if self.eat_keyword(b"else") {
                        self.stmt(false, depth + 1)?;
                    }
                    return Some(());
                }
                if self.eat_keyword(b"while") {
                    self.expect_byte(b'(')?;
                    self.expr(true, depth + 1)?;
                    self.expect_byte(b')')?;
                    self.loop_depth += 1;
                    let res = self.stmt(false, depth + 1);
                    self.loop_depth -= 1;
                    return res;
                }
                if self.eat_keyword(b"do") {
                    self.loop_depth += 1;
                    let res = self.stmt(false, depth + 1);
                    self.loop_depth -= 1;
                    res?;
                    self.skip_ws()?;
                    if !self.eat_keyword(b"while") {
                        return None;
                    }
                    self.expect_byte(b'(')?;
                    self.expr(true, depth + 1)?;
                    self.expect_byte(b')')?;
                    return self.stmt_end();
                }
                if self.eat_keyword(b"for") {
                    return self.for_stmt(depth + 1);
                }
                if self.eat_keyword(b"switch") {
                    return self.switch_stmt(depth + 1);
                }
                if self.eat_keyword(b"try") {
                    return self.try_stmt(depth + 1);
                }
                if self.eat_keyword(b"break") {
                    if self.loop_depth == 0 && self.switch_depth == 0 {
                        return None;
                    }
                    return self.stmt_end();
                }
                if self.eat_keyword(b"continue") {
                    if self.loop_depth == 0 {
                        return None;
                    }
                    return self.stmt_end();
                }
                if self.eat_keyword(b"function") {
                    if !allow_fn_decl {
                        return None;
                    }
                    return self.nested_function(true, depth + 1);
                }
                // Expression statement: reject `:` immediately following (labelled statement).
                self.expr(true, depth + 1)?;
                let saw_nl = self.skip_ws()?;
                if self.peek() == Some(b':') {
                    return None;
                }
                match self.peek() {
                    Some(b';') => {
                        self.bump(1);
                        Some(())
                    }
                    Some(b'}') => Some(()),
                    Some(_) if saw_nl => Some(()),
                    _ => None,
                }
            }
        }
    }

    fn var_decl_list(&mut self, allow_in: bool, depth: u8) -> Option<()> {
        loop {
            self.skip_ws()?;
            self.scan_binding_ident()?;
            self.skip_ws()?;
            if self.peek() == Some(b'=') && self.s.get(self.i + 1) != Some(&b'=') {
                self.bump(1);
                self.assign_expr(allow_in, depth + 1)?;
                self.skip_ws()?;
            }
            if self.peek() == Some(b',') {
                self.bump(1);
                continue;
            }
            return Some(());
        }
    }

    fn for_stmt(&mut self, depth: u8) -> Option<()> {
        self.expect_byte(b'(')?;
        self.skip_ws()?;
        if self.peek() == Some(b';') {
            self.bump(1);
            self.for_rest(depth)?;
        } else if self.eat_keyword(b"var") {
            self.skip_ws()?;
            self.scan_binding_ident()?;
            self.skip_ws()?;
            if self.eat_keyword(b"in") {
                self.expr(true, depth + 1)?;
                self.expect_byte(b')')?;
            } else {
                if self.peek() == Some(b'=') && self.s.get(self.i + 1) != Some(&b'=') {
                    self.bump(1);
                    self.assign_expr(false, depth + 1)?;
                    self.skip_ws()?;
                }
                while self.peek() == Some(b',') {
                    self.bump(1);
                    self.skip_ws()?;
                    self.scan_binding_ident()?;
                    self.skip_ws()?;
                    if self.peek() == Some(b'=') && self.s.get(self.i + 1) != Some(&b'=') {
                        self.bump(1);
                        self.assign_expr(false, depth + 1)?;
                        self.skip_ws()?;
                    }
                }
                self.expect_byte(b';')?;
                self.for_rest(depth)?;
            }
        } else {
            let assignable = self.expr_assignable(false, depth + 1)?;
            self.skip_ws()?;
            if self.eat_keyword(b"in") {
                if !assignable {
                    return None;
                }
                self.expr(true, depth + 1)?;
                self.expect_byte(b')')?;
            } else {
                self.expect_byte(b';')?;
                self.for_rest(depth)?;
            }
        }
        self.loop_depth += 1;
        let res = self.stmt(false, depth + 1);
        self.loop_depth -= 1;
        res
    }

    fn for_rest(&mut self, depth: u8) -> Option<()> {
        self.skip_ws()?;
        if self.peek() != Some(b';') {
            self.expr(true, depth + 1)?;
        }
        self.expect_byte(b';')?;
        self.skip_ws()?;
        if self.peek() != Some(b')') {
            self.expr(true, depth + 1)?;
        }
        self.expect_byte(b')')
    }

    fn switch_stmt(&mut self, depth: u8) -> Option<()> {
        self.expect_byte(b'(')?;
        self.expr(true, depth + 1)?;
        self.expect_byte(b')')?;
        self.expect_byte(b'{')?;
        self.switch_depth += 1;
        let mut seen_default = false;
        let res = (|| {
            loop {
                self.skip_ws()?;
                if self.peek()? == b'}' {
                    self.bump(1);
                    return Some(());
                }
                if self.eat_keyword(b"case") {
                    self.expr(true, depth + 1)?;
                    self.expect_byte(b':')?;
                } else if self.eat_keyword(b"default") {
                    if seen_default {
                        return None;
                    }
                    seen_default = true;
                    self.expect_byte(b':')?;
                } else {
                    return None;
                }
                loop {
                    self.skip_ws()?;
                    if self.peek()? == b'}' {
                        break;
                    }
                    // Peek for next `case` or `default` clause.
                    let saved = (self.i, self.line, self.col);
                    if self.eat_keyword(b"case") || self.eat_keyword(b"default") {
                        self.i = saved.0;
                        self.line = saved.1;
                        self.col = saved.2;
                        break;
                    }
                    self.stmt(false, depth + 1)?;
                }
            }
        })();
        self.switch_depth -= 1;
        res
    }

    fn try_stmt(&mut self, depth: u8) -> Option<()> {
        self.block_only(depth + 1)?;
        let mut has_handler = false;
        self.skip_ws()?;
        if self.eat_keyword(b"catch") {
            has_handler = true;
            self.skip_ws()?;
            if self.peek() == Some(b'(') {
                self.bump(1);
                self.skip_ws()?;
                self.scan_binding_ident()?;
                self.expect_byte(b')')?;
            }
            self.block_only(depth + 1)?;
            self.skip_ws()?;
        }
        if self.eat_keyword(b"finally") {
            has_handler = true;
            self.block_only(depth + 1)?;
        }
        has_handler.then_some(())
    }

    fn block_only(&mut self, depth: u8) -> Option<()> {
        self.expect_byte(b'{')?;
        loop {
            self.skip_ws()?;
            if self.peek()? == b'}' {
                self.bump(1);
                return Some(());
            }
            self.stmt(false, depth + 1)?;
        }
    }

    /// Validates a nested plain `function [name](p1, p2, ...) { ... }`.
    fn nested_function(&mut self, require_name: bool, depth: u8) -> Option<()> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_ws()?;
        if self.peek() == Some(b'*') {
            return None; // generator
        }
        if self.peek().is_some_and(is_ident_start) {
            self.scan_binding_ident()?;
            self.skip_ws()?;
        } else if require_name {
            return None;
        }
        self.expect_byte(b'(')?;
        let mut params: [&'a [u8]; 16] = [&[]; 16];
        let mut nparams = 0usize;
        self.skip_ws()?;
        if self.peek() != Some(b')') {
            loop {
                self.skip_ws()?;
                let p = self.scan_binding_ident()?;
                // Reject duplicate parameter names (early error in strict mode).
                if params[..nparams].contains(&p) || nparams >= params.len() {
                    return None;
                }
                params[nparams] = p;
                nparams += 1;
                self.skip_ws()?;
                if self.peek() == Some(b',') {
                    self.bump(1);
                    self.skip_ws()?;
                    if self.peek() == Some(b')') {
                        break;
                    }
                    continue;
                }
                break;
            }
        }
        self.expect_byte(b')')?;
        self.expect_byte(b'{')?;
        let saved_loop = self.loop_depth;
        let saved_switch = self.switch_depth;
        self.loop_depth = 0;
        self.switch_depth = 0;
        let res = self.body_inner(depth + 1);
        self.loop_depth = saved_loop;
        self.switch_depth = saved_switch;
        res.map(|_| ())
    }

    #[inline]
    fn expr(&mut self, allow_in: bool, depth: u8) -> Option<()> {
        self.expr_assignable(allow_in, depth).map(|_| ())
    }

    fn expr_assignable(&mut self, allow_in: bool, depth: u8) -> Option<bool> {
        let mut assignable = self.assign_expr(allow_in, depth)?;
        loop {
            self.skip_ws()?;
            if self.peek() == Some(b',') {
                self.bump(1);
                assignable = false;
                self.assign_expr(allow_in, depth)?;
            } else {
                return Some(assignable);
            }
        }
    }

    fn assign_expr(&mut self, allow_in: bool, depth: u8) -> Option<bool> {
        if depth > MAX_DEPTH {
            return None;
        }
        let lhs_assignable = self.binary_expr(allow_in, depth + 1)?;
        self.skip_ws()?;
        let len = self.s.len();
        if self.i >= len {
            return Some(lhs_assignable);
        }
        let b = self.s[self.i];
        let next = self.s.get(self.i + 1).copied().unwrap_or(0);
        let next2 = self.s.get(self.i + 2).copied().unwrap_or(0);
        let next3 = self.s.get(self.i + 3).copied().unwrap_or(0);

        // Ternary `? :`
        if b == b'?' && next != b'?' && next != b'.' {
            self.bump(1);
            self.assign_expr(true, depth + 1)?;
            self.expect_byte(b':')?;
            self.assign_expr(allow_in, depth + 1)?;
            return Some(false);
        }

        // Assignment operators.
        let assign_len = match b {
            b'=' if next != b'=' && next != b'>' => 1,
            b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' if next == b'=' => 2,
            b'<' if next == b'<' && next2 == b'=' => 3,
            b'>' if next == b'>' && next2 == b'=' => 3,
            b'>' if next == b'>' && next2 == b'>' && next3 == b'=' => 4,
            _ => 0,
        };
        if assign_len > 0 {
            if !lhs_assignable {
                return None;
            }
            self.bump(assign_len);
            self.assign_expr(allow_in, depth + 1)?;
            return Some(false);
        }

        Some(lhs_assignable)
    }

    fn binary_expr(&mut self, allow_in: bool, depth: u8) -> Option<bool> {
        let mut lhs_assignable = self.unary_expr(depth)?;
        loop {
            self.skip_ws()?;
            let len = self.s.len();
            if self.i >= len {
                return Some(lhs_assignable);
            }
            let b = self.s[self.i];
            let next = self.s.get(self.i + 1).copied().unwrap_or(0);
            let next2 = self.s.get(self.i + 2).copied().unwrap_or(0);

            let op_len = match b {
                b'=' | b'!' if next == b'=' && next2 == b'=' => 3,
                b'>' if next == b'>' && next2 == b'>' && self.s.get(self.i + 3) != Some(&b'=') => 3,
                b'=' | b'!' | b'<' | b'>' if next == b'=' => 2,
                b'<' if next == b'<' && next2 != b'=' => 2,
                b'>' if next == b'>' && next2 != b'=' && next2 != b'>' => 2,
                b'&' if next == b'&' && next2 != b'=' => 2,
                b'|' if next == b'|' && next2 != b'=' => 2,
                b'+' if next != b'+' && next != b'=' => 1,
                b'-' if next != b'-' && next != b'=' => 1,
                b'*' if next != b'*' && next != b'=' => 1,
                b'/' if next != b'=' && next != b'/' && next != b'*' => 1,
                b'%' | b'<' | b'>' | b'&' | b'|' | b'^' if next != b'=' => 1,
                b'i' => {
                    if self.eat_keyword(b"instanceof") || (allow_in && self.eat_keyword(b"in")) {
                        lhs_assignable = false;
                        self.unary_expr(depth)?;
                        continue;
                    }
                    0
                }
                _ => 0,
            };
            if op_len == 0 {
                return Some(lhs_assignable);
            }
            self.bump(op_len);
            lhs_assignable = false;
            self.unary_expr(depth)?;
        }
    }

    fn unary_expr(&mut self, depth: u8) -> Option<bool> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_ws()?;
        let len = self.s.len();
        if self.i >= len {
            return None;
        }
        let b = self.s[self.i];
        let next = self.s.get(self.i + 1).copied().unwrap_or(0);
        match b {
            b'+' if next == b'+' => {
                self.bump(2);
                if !self.unary_expr(depth + 1)? {
                    return None;
                }
                return Some(false);
            }
            b'-' if next == b'-' => {
                self.bump(2);
                if !self.unary_expr(depth + 1)? {
                    return None;
                }
                return Some(false);
            }
            b'!' | b'~' | b'+' | b'-' => {
                self.bump(1);
                self.unary_expr(depth + 1)?;
                return Some(false);
            }
            b't' if self.eat_keyword(b"typeof") => {
                self.unary_expr(depth + 1)?;
                return Some(false);
            }
            b'v' if self.eat_keyword(b"void") => {
                self.unary_expr(depth + 1)?;
                return Some(false);
            }
            _ => {}
        }

        let assignable = self.lhs_expr(depth)?;

        // Postfix `++` / `--` (no LineTerminator allowed before operator).
        let saw_nl = self.skip_ws()?;
        if !saw_nl && self.i + 1 < self.s.len() {
            let p0 = self.s[self.i];
            let p1 = self.s[self.i + 1];
            if (p0 == b'+' && p1 == b'+') || (p0 == b'-' && p1 == b'-') {
                if !assignable {
                    return None;
                }
                self.bump(2);
                return Some(false);
            }
        }
        Some(assignable)
    }

    fn lhs_expr(&mut self, depth: u8) -> Option<bool> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_ws()?;
        let mut assignable = if self.eat_keyword(b"new") {
            self.member_expr_only(depth + 1)?;
            self.skip_ws()?;
            if self.peek() == Some(b'(') {
                self.call_args(depth + 1)?;
            }
            false
        } else {
            self.primary_expr(depth + 1)?
        };

        // Call & member chain: `.prop`, `[expr]`, `(args)`.
        loop {
            self.skip_ws()?;
            match self.peek() {
                Some(b'.') => {
                    if self.s.get(self.i + 1) == Some(&b'.') {
                        return None;
                    }
                    self.bump(1);
                    self.skip_ws()?;
                    // Any ASCII identifier or keyword is a valid property name.
                    self.scan_ident()?;
                    assignable = true;
                }
                Some(b'[') => {
                    self.bump(1);
                    self.expr(true, depth + 1)?;
                    self.expect_byte(b']')?;
                    assignable = true;
                }
                Some(b'(') => {
                    self.call_args(depth + 1)?;
                    assignable = false;
                }
                _ => return Some(assignable),
            }
        }
    }

    /// Member expression for `new <MemberExpr>` (no unparenthesized calls before args).
    fn member_expr_only(&mut self, depth: u8) -> Option<()> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_ws()?;
        if self.eat_keyword(b"new") {
            self.member_expr_only(depth + 1)?;
            self.skip_ws()?;
            if self.peek() == Some(b'(') {
                self.call_args(depth + 1)?;
            }
        } else {
            self.primary_expr(depth + 1)?;
        }
        loop {
            self.skip_ws()?;
            match self.peek() {
                Some(b'.') => {
                    if self.s.get(self.i + 1) == Some(&b'.') {
                        return None;
                    }
                    self.bump(1);
                    self.skip_ws()?;
                    self.scan_ident()?;
                }
                Some(b'[') => {
                    self.bump(1);
                    self.expr(true, depth + 1)?;
                    self.expect_byte(b']')?;
                }
                _ => return Some(()),
            }
        }
    }

    fn call_args(&mut self, depth: u8) -> Option<()> {
        self.expect_byte(b'(')?;
        self.skip_ws()?;
        if self.peek() == Some(b')') {
            self.bump(1);
            return Some(());
        }
        loop {
            self.skip_ws()?;
            if self.peek() == Some(b')') {
                self.bump(1);
                return Some(());
            }
            self.assign_expr(true, depth + 1)?;
            self.skip_ws()?;
            if self.peek() == Some(b',') {
                self.bump(1);
                continue;
            }
            return self.expect_byte(b')');
        }
    }

    fn primary_expr(&mut self, depth: u8) -> Option<bool> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_ws()?;
        let b = self.peek()?;
        match b {
            b'"' | b'\'' => {
                self.scan_string()?;
                Some(false)
            }
            b'0'..=b'9' | b'.' => {
                self.scan_number()?;
                Some(false)
            }
            b'(' => {
                self.bump(1);
                self.expr(true, depth + 1)?;
                self.expect_byte(b')')?;
                // Conservatively treat parenthesized expressions as non-assignable;
                // bail out if followed by `=>` (arrow function).
                self.skip_ws()?;
                if self.peek() == Some(b'=') && self.s.get(self.i + 1) == Some(&b'>') {
                    return None;
                }
                Some(false)
            }
            b'[' => {
                self.bump(1);
                loop {
                    self.skip_ws()?;
                    match self.peek()? {
                        b']' => {
                            self.bump(1);
                            return Some(false);
                        }
                        b',' => {
                            self.bump(1);
                        }
                        _ => {
                            self.assign_expr(true, depth + 1)?;
                            self.skip_ws()?;
                            if self.peek() == Some(b',') {
                                self.bump(1);
                            } else {
                                self.expect_byte(b']')?;
                                return Some(false);
                            }
                        }
                    }
                }
            }
            b'{' => {
                self.bump(1);
                loop {
                    self.skip_ws()?;
                    if self.peek()? == b'}' {
                        self.bump(1);
                        return Some(false);
                    }
                    // Explicit `key : value` only (no shorthand `=`, getters, methods, or `__proto__`).
                    match self.peek()? {
                        b'"' | b'\'' => {
                            let key_start = self.i;
                            self.scan_string()?;
                            let key = &self.s[key_start + 1..self.i - 1];
                            if key == b"__proto__" || key.contains(&b'\\') {
                                return None;
                            }
                        }
                        b'0'..=b'9' => self.scan_number()?,
                        c if is_ident_start(c) => {
                            if self.scan_ident()? == b"__proto__" {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                    self.expect_byte(b':')?;
                    self.assign_expr(true, depth + 1)?;
                    self.skip_ws()?;
                    if self.peek() == Some(b',') {
                        self.bump(1);
                        continue;
                    }
                    self.expect_byte(b'}')?;
                    return Some(false);
                }
            }
            c if is_ident_start(c) => {
                if self.eat_keyword(b"function") {
                    self.nested_function(false, depth + 1)?;
                    return Some(false);
                }
                let ident = self.scan_ident()?;
                if is_forbidden_value_ident(ident) {
                    return None;
                }
                if matches!(ident, b"this" | b"true" | b"false" | b"null") {
                    return Some(false);
                }
                // Bail out on single-ident arrow `x => ...`.
                let saved = (self.i, self.line, self.col);
                let saw_nl = self.skip_ws()?;
                if !saw_nl && self.peek() == Some(b'=') && self.s.get(self.i + 1) == Some(&b'>') {
                    return None;
                }
                self.i = saved.0;
                self.line = saved.1;
                self.col = saved.2;
                Some(true)
            }
            _ => None,
        }
    }
}
