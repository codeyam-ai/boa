//! Boa's lexer cursor that manages the input byte stream.

use crate::source::{ReadChar, UTF8Input};
use boa_ast::{LinearPosition, LinearSpan, Position, PositionGroup, SourceText, Span};
use std::io::{self, Error, ErrorKind};

/// Cursor over the source code.
#[derive(Debug)]
pub(super) struct Cursor<R> {
    iter: R,
    pos: Position,
    module: bool,
    strict: bool,
    peeked: [Option<u32>; 4],
    source_collector: SourceText,
}

impl<R> Cursor<R> {
    /// Gets the current position of the cursor in the source code.
    #[inline]
    pub(super) fn pos_group(&self) -> PositionGroup {
        PositionGroup::new(self.pos, self.linear_pos())
    }

    /// Gets the current position of the cursor in the source code.
    #[inline]
    pub(super) const fn pos(&self) -> Position {
        self.pos
    }

    /// Gets the current linear position of the cursor in the source code.
    #[inline]
    pub(super) fn linear_pos(&self) -> LinearPosition {
        self.source_collector.cur_linear_position()
    }

    pub(super) fn take_source(&mut self) -> SourceText {
        let replace_with = SourceText::with_capacity(0);
        std::mem::replace(&mut self.source_collector, replace_with)
    }

    /// Disables source-text buffering while preserving [`LinearPosition`] tracking
    /// starting at `offset` (used for sub-parsers like lazy function re-parsing).
    #[inline]
    pub(super) fn disable_source_collection(&mut self, offset: usize) {
        self.source_collector = SourceText::disabled_with_offset(offset);
    }

    /// Advances the position to the next column.
    #[inline]
    fn next_column(&mut self) {
        let current_line = self.pos.line_number();
        let next_column = self.pos.column_number() + 1;
        self.pos = Position::new(current_line, next_column);
    }

    /// Advances the position to the next line.
    #[inline]
    fn next_line(&mut self) {
        let next_line = self.pos.line_number() + 1;
        self.pos = Position::new(next_line, 1);
    }

    /// Returns if strict mode is currently active.
    pub(super) const fn strict(&self) -> bool {
        self.strict
    }

    /// Sets the current strict mode.
    pub(super) fn set_strict(&mut self, strict: bool) {
        self.strict = strict;
    }

    /// Returns if the module mode is currently active.
    pub(super) const fn module(&self) -> bool {
        self.module
    }

    /// Sets the current goal symbol to module.
    pub(super) fn set_module(&mut self, module: bool) {
        self.module = module;
        self.strict = module;
    }
}

impl<R: ReadChar> Cursor<R> {
    /// Creates a new Lexer cursor.
    pub(super) fn new(inner: R) -> Self {
        let cap = inner.size_hint().max(4 * 1024);
        Self {
            iter: inner,
            pos: Position::new(1, 1),
            strict: false,
            module: false,
            peeked: [None; 4],
            source_collector: SourceText::with_capacity(cap),
        }
    }

    /// Creates a new Lexer cursor that tracks [`LinearPosition`] from `offset`
    /// without allocating or buffering source text.
    pub(super) fn new_without_source(inner: R, offset: usize) -> Self {
        Self {
            iter: inner,
            pos: Position::new(1, 1),
            strict: false,
            module: false,
            peeked: [None; 4],
            source_collector: SourceText::disabled_with_offset(offset),
        }
    }

    /// Peeks the next n bytes, the maximum number of peeked bytes is 4 (n <= 4).
    pub(super) fn peek_n(&mut self, n: u8) -> Result<&[Option<u32>; 4], Error> {
        let peeked = self.peeked.iter().filter(|c| c.is_some()).count();
        let needs_peek = n as usize - peeked;

        for i in 0..needs_peek {
            let next = self.iter.next_char()?;
            self.peeked[i + peeked] = next;
        }

        Ok(&self.peeked)
    }

    /// Peeks the next UTF-8 character in u32 code point.
    #[inline]
    pub(super) fn peek_char(&mut self) -> Result<Option<u32>, Error> {
        if let Some(c) = self.peeked[0] {
            return Ok(Some(c));
        }

        let next = self.iter.next_char()?;
        self.peeked[0] = next;
        Ok(next)
    }

    pub(super) fn next_if(&mut self, c: u32) -> io::Result<bool> {
        if self.peek_char()? == Some(c) {
            self.next_char()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Applies the predicate to the next character and returns the result.
    /// Returns false if the next character is not a valid ascii or there is no next character.
    /// Otherwise returns the result from the predicate on the ascii in char
    ///
    /// The buffer is not incremented.
    pub(super) fn next_is_ascii_pred<F>(&mut self, pred: &F) -> io::Result<bool>
    where
        F: Fn(char) -> bool,
    {
        Ok(match self.peek_char()? {
            Some(byte) if (0..=0x7F).contains(&byte) =>
            {
                #[allow(clippy::cast_possible_truncation)]
                pred(char::from(byte as u8))
            }
            Some(_) | None => false,
        })
    }

    /// Fills the buffer with all bytes until the stop byte is found.
    /// Returns error when reaching the end of the buffer.
    ///
    /// Note that all bytes up until the stop byte are added to the buffer, including the byte right before.
    pub(super) fn take_until(&mut self, stop: u32, buf: &mut Vec<u32>) -> io::Result<()> {
        loop {
            if self.next_if(stop)? {
                return Ok(());
            } else if let Some(c) = self.next_char()? {
                buf.push(c);
            } else {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    format!("Unexpected end of file when looking for character {stop}"),
                ));
            }
        }
    }

    /// Fills a mutable slice up to the ends while characters are alphabetic. Returns
    /// the number of characters read, or `N+1` if the buffer was filled but there were
    /// still characters after.
    pub(super) fn take_array_alphabetic<const N: usize>(
        &mut self,
        arr: &mut [u32; N],
    ) -> io::Result<usize> {
        for (i, out) in arr.iter_mut().enumerate() {
            match self.peek_char()? {
                // A..Z | a..z
                Some(0x41..=0x5A | 0x61..=0x7A) => {
                    *out = self.next_char()?.expect("Already checked.");
                }
                _ => return Ok(i),
            }
        }
        // Check the next character and return N+1 if it's alphabetic.
        match self.peek_char() {
            // A..Z | a..z
            Ok(Some(0x41..=0x5A | 0x61..=0x7A)) => Ok(N + 1),
            _ => Ok(N),
        }
    }

    /// Retrieves the next UTF-8 character.
    #[inline]
    pub(crate) fn next_char(&mut self) -> Result<Option<u32>, Error> {
        let ch = if let Some(c) = self.peeked[0] {
            self.peeked[0] = None;
            if self.peeked[1].is_some() {
                self.peeked.rotate_left(1);
            }
            Some(c)
        } else {
            self.iter.next_char()?
        };

        if let Some(ch) = ch {
            if ch < 0x80 && ch != 0x0A && ch != 0x0D {
                #[allow(clippy::cast_possible_truncation)]
                self.source_collector.push_u16(ch as u16);
                self.next_column();
                return Ok(Some(ch));
            }
            self.source_collector.collect_code_point(ch);
            match ch {
                0xD => {
                    // Try to take a newline if it's next, for windows "\r\n" newlines
                    // Otherwise, treat as a Mac OS9 bare '\r' newline
                    if self.peek_char()? == Some(0xA) {
                        self.peeked[0] = None;
                        if self.peeked[1].is_some() {
                            self.peeked.rotate_left(1);
                        }
                        self.source_collector.push_u16(0xA);
                    }
                    self.next_line();
                }
                // '\n' | '\u{2028}' | '\u{2029}'
                0xA | 0x2028 | 0x2029 => self.next_line(),
                _ => self.next_column(),
            }
        }

        Ok(ch)
    }

    /// Bulk-consumes remaining ASCII identifier-part bytes directly from the underlying
    /// UTF-8 buffer when no lookahead chars are queued. Returns `true` if the identifier
    /// terminated cleanly on a non-ident, non-escape, ASCII byte inside the buffer.
    #[inline]
    pub(super) fn consume_ascii_ident_tail(&mut self, out: &mut [u8; 64], len: &mut usize) -> bool {
        if self.peeked[0].is_some() {
            return false;
        }
        let slice = self.iter.buffered_slice();
        if slice.is_empty() {
            return false;
        }
        let mut n = 0usize;
        let max_n = (out.len() - *len).min(slice.len());
        while n < max_n {
            let b = slice[n];
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'$' {
                out[*len + n] = b;
                n += 1;
            } else {
                // Non-ident ASCII terminator (and not `\` unicode escape): identifier is complete!
                if b < 0x80 && b != b'\\' {
                    if n > 0 {
                        self.source_collector.extend_from_ascii(&slice[..n]);
                        self.iter.advance_buffered(n);
                        self.pos = Position::new(
                            self.pos.line_number(),
                            self.pos.column_number() + n as u32,
                        );
                        *len += n;
                    }
                    return true;
                }
                break;
            }
        }
        if n > 0 {
            self.source_collector.extend_from_ascii(&slice[..n]);
            self.iter.advance_buffered(n);
            self.pos = Position::new(self.pos.line_number(), self.pos.column_number() + n as u32);
            *len += n;
        }
        false
    }

    /// Fast path for plain base-10 integer literals (`0` or `1..=999_999_999`)
    /// directly on the unread UTF-8 buffer without allocating a temporary `Vec<u8>`.
    /// Returns `None` without mutating cursor state on floats, exponents, hex/oct/bin,
    /// `BigInts`, numeric separators, trailing identifiers, or buffer boundaries.
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn try_consume_ascii_uint(&mut self, init: u8) -> Option<i32> {
        if !init.is_ascii_digit() || self.peeked[0].is_some() {
            return None;
        }
        let slice = self.iter.buffered_slice();
        if init == b'0' {
            let next = *slice.first()?;
            if next < 0x80
                && !next.is_ascii_alphanumeric()
                && next != b'.'
                && next != b'_'
                && next != b'$'
            {
                return Some(0);
            }
            return None;
        }
        let mut val: i32 = i32::from(init - b'0');
        let mut n = 0usize;
        let max_n = 8usize.min(slice.len());
        while n < max_n {
            let b = slice[n];
            if b.is_ascii_digit() {
                val = val * 10 + i32::from(b - b'0');
                n += 1;
            } else {
                if b < 0x80 && !b.is_ascii_alphabetic() && b != b'.' && b != b'_' && b != b'$' {
                    if n > 0 {
                        self.source_collector.extend_from_ascii(&slice[..n]);
                        self.iter.advance_buffered(n);
                        self.pos = Position::new(
                            self.pos.line_number(),
                            self.pos.column_number() + n as u32,
                        );
                    }
                    return Some(val);
                }
                return None;
            }
        }
        None
    }

    /// Fast path for plain ASCII string literals with no escapes or line terminators
    /// that fit in the current unread UTF-8 buffer. Interns directly from the UTF-8
    /// slice without allocating a temporary `Vec<u16>`. Returns `None` without mutating
    /// cursor state if the string contains escapes, non-ASCII bytes, line terminators,
    /// or crosses a buffer boundary.
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn try_consume_ascii_string(
        &mut self,
        quote: u8,
        interner: &mut boa_interner::Interner,
    ) -> Option<boa_interner::Sym> {
        if self.peeked[0].is_some() {
            return None;
        }
        let slice = self.iter.buffered_slice();
        let mut i = 0usize;
        while i < slice.len() {
            let b = slice[i];
            if b == quote {
                let s = std::str::from_utf8(&slice[..i]).expect("ascii");
                let sym = interner.get_or_intern(s);
                self.source_collector.extend_from_ascii(&slice[..=i]);
                self.iter.advance_buffered(i + 1);
                self.pos = Position::new(
                    self.pos.line_number(),
                    self.pos.column_number() + (i + 1) as u32,
                );
                return Some(sym);
            }
            if b >= 0x80 || b == b'\\' || b == b'\n' || b == b'\r' {
                return None;
            }
            i += 1;
        }
        None
    }

    /// Fast-path pre-scanner for empty-parameter simple function declarations (`() { ... }`)
    /// directly on the unread UTF-8 byte buffer. Returns `Some((body_span, close_end, span))`
    /// ONLY when the body is strictly validated as an early-error-free, declaration-free
    /// simple statement list; on any other construct or potential syntax error, mutates
    /// ZERO state and returns `None` so the full recursive-descent parser runs cleanly.
    #[inline]
    pub(super) fn try_prescan_empty_params_and_body(
        &mut self,
    ) -> Option<(LinearSpan, LinearPosition, Span)> {
        if self.peeked[0].is_some() {
            return None;
        }
        let slice = self.iter.ensure_buffered(4096).ok()?;
        let mut i = 0usize;
        let mut line = self.pos.line_number();
        let mut col = self.pos.column_number();

        // Expect `(`
        while i < slice.len() && matches!(slice[i], b' ' | b'\t') {
            i += 1;
            col += 1;
        }
        if i >= slice.len() || slice[i] != b'(' {
            return None;
        }
        i += 1;
        col += 1;

        // Expect `)` (empty parameter list)
        while i < slice.len() && matches!(slice[i], b' ' | b'\t') {
            i += 1;
            col += 1;
        }
        if i >= slice.len() || slice[i] != b')' {
            return None;
        }
        i += 1;
        col += 1;

        // Expect `{`
        while i < slice.len() && matches!(slice[i], b' ' | b'\t') {
            i += 1;
            col += 1;
        }
        if i >= slice.len() || slice[i] != b'{' {
            return None;
        }
        let open_pos = Position::new(line, col);
        i += 1;
        col += 1;
        let body_start_offset = i;

        let slice_len = slice.len();
        let mut close_idx_opt =
            super::prescan::prescan_body(slice, i, &mut line, &mut col, self.strict);
        if close_idx_opt.is_none() && slice_len < 16384 {
            let slice2 = self.iter.ensure_buffered(16384).ok()?;
            if slice2.len() > slice_len {
                line = open_pos.line_number();
                col = open_pos.column_number() + 1;
                close_idx_opt =
                    super::prescan::prescan_body(slice2, i, &mut line, &mut col, self.strict);
            }
        }
        let close_idx = close_idx_opt?;
        let close_end_pos = Position::new(line, col);

        // Validation succeeded: commit all consumed ASCII bytes to SourceText and cursor pos.
        let base_linear = self.source_collector.cur_linear_position().pos();
        self.source_collector
            .extend_from_ascii(&self.iter.buffered_slice()[..=close_idx]);
        self.iter.advance_buffered(close_idx + 1);
        self.pos = close_end_pos;

        let body_span = LinearSpan::new(
            LinearPosition::new(base_linear + body_start_offset),
            LinearPosition::new(base_linear + close_idx),
        );
        let close_end = LinearPosition::new(base_linear + close_idx + 1);
        Some((body_span, close_end, Span::new(open_pos, close_end_pos)))
    }

    /// Fast-path pre-scanner for `{ <simple_body> }` after non-empty simple parameters.
    #[inline]
    pub(super) fn try_prescan_body(&mut self) -> Option<(LinearSpan, LinearPosition, Span)> {
        if self.peeked[0].is_some() {
            return None;
        }
        let slice = self.iter.ensure_buffered(4096).ok()?;
        let mut i = 0usize;
        let mut line = self.pos.line_number();
        let mut col = self.pos.column_number();

        while i < slice.len() && matches!(slice[i], b' ' | b'\t') {
            i += 1;
            col += 1;
        }
        if i >= slice.len() || slice[i] != b'{' {
            return None;
        }
        let open_pos = Position::new(line, col);
        i += 1;
        col += 1;
        let body_start_offset = i;

        let slice_len = slice.len();
        let mut close_idx_opt =
            super::prescan::prescan_body(slice, i, &mut line, &mut col, self.strict);
        if close_idx_opt.is_none() && slice_len < 16384 {
            let slice2 = self.iter.ensure_buffered(16384).ok()?;
            if slice2.len() > slice_len {
                line = open_pos.line_number();
                col = open_pos.column_number() + 1;
                close_idx_opt =
                    super::prescan::prescan_body(slice2, i, &mut line, &mut col, self.strict);
            }
        }
        let close_idx = close_idx_opt?;
        let close_end_pos = Position::new(line, col);

        let base_linear = self.source_collector.cur_linear_position().pos();
        self.source_collector
            .extend_from_ascii(&self.iter.buffered_slice()[..=close_idx]);
        self.iter.advance_buffered(close_idx + 1);
        self.pos = close_end_pos;

        let body_span = LinearSpan::new(
            LinearPosition::new(base_linear + body_start_offset),
            LinearPosition::new(base_linear + close_idx),
        );
        let close_end = LinearPosition::new(base_linear + close_idx + 1);
        Some((body_span, close_end, Span::new(open_pos, close_end_pos)))
    }

    /// Whole-declaration fast path for non-strict simple function declarations
    /// (`function <ident>() { <simple_body> }`) directly on the buffered UTF-8 slice,
    /// avoiding `Token`/`BufferedLexer` ring-buffer traffic and `skip_html_close` per line.
    /// Mutates ZERO cursor state on bailout (`None`).
    #[inline]
    pub(super) fn try_prescan_simple_function_decl(
        &mut self,
        interner: &mut boa_interner::Interner,
    ) -> Option<boa_ast::function::FunctionDeclaration> {
        if self.peeked[0].is_some() {
            return None;
        }
        let slice = self.iter.ensure_buffered(256).ok()?;
        let len = slice.len();
        let mut i = 0usize;
        let mut line = self.pos.line_number();
        let mut col = self.pos.column_number();

        // Skip leading ASCII whitespace/newlines (leaving `-->` HTML close comments untouched
        // because they start with `-`, not `f`).
        while i < len {
            match slice[i] {
                b' ' | b'\t' => {
                    i += 1;
                    col += 1;
                }
                b'\n' => {
                    i += 1;
                    line += 1;
                    col = 1;
                }
                _ => break,
            }
        }
        if i + 12 >= len || !slice[i..].starts_with(b"function") {
            return None;
        }
        let fn_start_offset = i;
        i += 8;
        col += 8;
        // Must have whitespace after `function` (rejects `function*` and `functionFoo`).
        if i >= len || !matches!(slice[i], b' ' | b'\t') {
            return None;
        }
        while i < len && matches!(slice[i], b' ' | b'\t') {
            i += 1;
            col += 1;
        }

        // Scan ASCII identifier name.
        if i >= len || !is_ascii_ident_start(slice[i]) {
            return None;
        }
        let name_start_pos = Position::new(line, col);
        let name_start = i;
        i += 1;
        while i < len && is_ascii_ident_part(slice[i]) {
            i += 1;
        }
        if i >= len || slice[i] >= 0x80 || slice[i] == b'\\' {
            return None;
        }
        let name_bytes = &slice[name_start..i];
        if is_forbidden_prescan_ident(name_bytes)
            || matches!(name_bytes, b"this" | b"true" | b"false" | b"null")
        {
            return None;
        }
        col += (i - name_start) as u32;
        let name_end_pos = Position::new(line, col);

        // Expect `()`
        while i < len && matches!(slice[i], b' ' | b'\t') {
            i += 1;
            col += 1;
        }
        if i >= len || slice[i] != b'(' {
            return None;
        }
        i += 1;
        col += 1;
        while i < len && matches!(slice[i], b' ' | b'\t') {
            i += 1;
            col += 1;
        }
        if i >= len || slice[i] != b')' {
            return None;
        }
        i += 1;
        col += 1;

        // Expect `{`
        while i < len && matches!(slice[i], b' ' | b'\t') {
            i += 1;
            col += 1;
        }
        if i >= len || slice[i] != b'{' {
            return None;
        }
        let open_pos = Position::new(line, col);
        i += 1;
        col += 1;
        let body_start_offset = i;

        let close_idx = prescan_simple_body(slice, i, &mut line, &mut col)?;
        let close_end_pos = Position::new(line, col);

        // Validation succeeded: intern the function name and commit bytes to SourceText.
        let name_str = std::str::from_utf8(name_bytes).expect("ascii");
        let name_sym = interner.get_or_intern(name_str);
        let base_linear = self.source_collector.cur_linear_position().pos();
        self.source_collector
            .extend_from_ascii(&slice[..=close_idx]);
        self.iter.advance_buffered(close_idx + 1);
        self.pos = close_end_pos;

        let body_span = LinearSpan::new(
            LinearPosition::new(base_linear + body_start_offset),
            LinearPosition::new(base_linear + close_idx),
        );
        let close_end = LinearPosition::new(base_linear + close_idx + 1);
        let decl_linear_span = LinearSpan::new(
            LinearPosition::new(base_linear + fn_start_offset),
            close_end,
        );
        let name =
            boa_ast::expression::Identifier::new(name_sym, Span::new(name_start_pos, name_end_pos));
        let body = boa_ast::function::FunctionBody::new_lazy(
            body_span,
            close_end,
            Span::new(open_pos, close_end_pos),
        );
        Some(boa_ast::function::FunctionDeclaration::new(
            name,
            boa_ast::function::FormalParameterList::default(),
            body,
            decl_linear_span,
        ))
    }
}

/// Strictly validates a simple, declaration-free, ASCII-only ECMAScript function body
/// starting just after `{` and ending at the matching `}`. Returns the index of `}`
/// (with `line`/`col` updated to the position just after `}`), or `None` to fall back
/// to the full parser without mutating cursor state.
fn prescan_simple_body(slice: &[u8], mut i: usize, line: &mut u32, col: &mut u32) -> Option<usize> {
    let len = slice.len();
    loop {
        while i < len {
            match slice[i] {
                b' ' | b'\t' => {
                    i += 1;
                    *col += 1;
                }
                b'\n' => {
                    i += 1;
                    *line += 1;
                    *col = 1;
                }
                _ => break,
            }
        }
        if i >= len {
            return None;
        }
        match slice[i] {
            b'}' => {
                *col += 1;
                return Some(i);
            }
            b';' => {
                i += 1;
                *col += 1;
            }
            _ => {
                // Optional leading `return` statement.
                if slice[i..].starts_with(b"return")
                    && i + 6 < len
                    && !is_ascii_ident_part(slice[i + 6])
                {
                    i += 6;
                    *col += 6;
                    while i < len && matches!(slice[i], b' ' | b'\t') {
                        i += 1;
                        *col += 1;
                    }
                    if i >= len {
                        return None;
                    }
                    if matches!(slice[i], b';' | b'\n' | b'}') {
                        if slice[i] == b';' {
                            i += 1;
                            *col += 1;
                        } else if slice[i] == b'\n' {
                            i += 1;
                            *line += 1;
                            *col = 1;
                        }
                        continue;
                    }
                }

                // Parse a strictly validated simple expression (no newlines inside expression).
                prescan_simple_expr(slice, &mut i, col, 0)?;

                // Skip horizontal whitespace before statement terminator.
                while i < len && matches!(slice[i], b' ' | b'\t') {
                    i += 1;
                    *col += 1;
                }
                if i >= len {
                    return None;
                }
                match slice[i] {
                    b';' => {
                        i += 1;
                        *col += 1;
                    }
                    b'\n' => {
                        i += 1;
                        *line += 1;
                        *col = 1;
                    }
                    b'}' => {}
                    _ => return None,
                }
            }
        }
    }
}

#[inline]
const fn is_ascii_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

#[inline]
const fn is_ascii_ident_part(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

/// Returns `true` if `ident` is a keyword or special identifier (`eval`, `arguments`, `super`,
/// `let`, `yield`, `await`, etc.) that should fall back to the full parser.
#[inline]
fn is_forbidden_prescan_ident(ident: &[u8]) -> bool {
    if ident.len() < 2 || ident.len() > 10 || !ident.iter().all(u8::is_ascii_lowercase) {
        return false;
    }
    if matches!(ident, b"this" | b"true" | b"false" | b"null") {
        return false;
    }
    matches!(
        ident,
        b"if"
            | b"in"
            | b"do"
            | b"of"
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

fn prescan_simple_expr(slice: &[u8], i: &mut usize, col: &mut u32, depth: u8) -> Option<()> {
    if depth > 4 {
        return None;
    }
    let len = slice.len();
    let skip_ws = |idx: &mut usize, c: &mut u32| {
        while *idx < len && matches!(slice[*idx], b' ' | b'\t') {
            *idx += 1;
            *c += 1;
        }
    };

    skip_ws(i, col);
    if *i >= len {
        return None;
    }

    // Parse primary + prefix/postfix unary.
    let mut lhs_assignable = prescan_simple_unary(slice, i, col, depth)?;

    loop {
        skip_ws(i, col);
        if *i >= len {
            return Some(());
        }
        let b = slice[*i];
        let next = slice.get(*i + 1).copied().unwrap_or(0);
        let next2 = slice.get(*i + 2).copied().unwrap_or(0);

        let (op_len, needs_assignable) = match b {
            b'=' if next == b'=' && next2 == b'=' => (3, false),
            b'!' if next == b'=' && next2 == b'=' => (3, false),
            b'=' if next == b'=' => (2, false),
            b'!' if next == b'=' => (2, false),
            b'<' | b'>' if next == b'=' => (2, false),
            b'&' if next == b'&' => (2, false),
            b'|' if next == b'|' => (2, false),
            b'+' | b'-' | b'*' if next == b'=' => (2, true),
            b'=' => (1, true),
            b'+' if next != b'+' => (1, false),
            b'-' if next != b'-' => (1, false),
            b'*' if next != b'*' => (1, false),
            b'%' | b'<' | b'>' | b'&' | b'|' | b'^' if !matches!(next, b'=' | b'<' | b'>') => {
                (1, false)
            }
            _ => return Some(()),
        };

        if needs_assignable && !lhs_assignable {
            return None;
        }

        *i += op_len;
        *col += op_len as u32;
        skip_ws(i, col);
        if *i >= len {
            return None;
        }
        lhs_assignable = prescan_simple_unary(slice, i, col, depth)?;
        if !needs_assignable {
            lhs_assignable = false;
        }
    }
}

/// Returns `Some(is_assignable_lhs)` for a unary/postfix/primary expression.
fn prescan_simple_unary(slice: &[u8], i: &mut usize, col: &mut u32, depth: u8) -> Option<bool> {
    let len = slice.len();
    if *i >= len {
        return None;
    }
    let b = slice[*i];
    let next = slice.get(*i + 1).copied().unwrap_or(0);

    // Prefix `++` / `--` requires an assignable target and produces a non-assignable result.
    if (b == b'+' && next == b'+') || (b == b'-' && next == b'-') {
        *i += 2;
        *col += 2;
        while *i < len && matches!(slice[*i], b' ' | b'\t') {
            *i += 1;
            *col += 1;
        }
        let target_assignable = prescan_simple_postfix(slice, i, col, depth, false)?;
        if !target_assignable {
            return None;
        }
        return Some(false);
    }

    // Simple prefix `!` / `~` / `+` / `-` (reject `++`/`--` immediately after `+`/`-`).
    if matches!(b, b'!' | b'~') || (matches!(b, b'+' | b'-') && next != b) {
        *i += 1;
        *col += 1;
        while *i < len && matches!(slice[*i], b' ' | b'\t') {
            *i += 1;
            *col += 1;
        }
        prescan_simple_unary(slice, i, col, depth + 1)?;
        return Some(false);
    }

    prescan_simple_postfix(slice, i, col, depth, true)
}

fn prescan_simple_postfix(
    slice: &[u8],
    i: &mut usize,
    col: &mut u32,
    depth: u8,
    allow_update: bool,
) -> Option<bool> {
    let len = slice.len();
    if *i >= len {
        return None;
    }
    let b = slice[*i];
    let mut assignable = if is_ascii_ident_start(b) {
        let start = *i;
        *i += 1;
        while *i < len && is_ascii_ident_part(slice[*i]) {
            *i += 1;
        }
        if *i < len && (slice[*i] >= 0x80 || slice[*i] == b'\\') {
            return None;
        }
        let ident = &slice[start..*i];
        if is_forbidden_prescan_ident(ident) {
            return None;
        }
        *col += (*i - start) as u32;
        !matches!(ident, b"this" | b"true" | b"false" | b"null")
    } else if b.is_ascii_digit() {
        let start = *i;
        if b == b'0' {
            *i += 1;
            // Reject octal/hex/binary/float/BigInt literals in pre-scanner.
            if *i < len
                && (slice[*i].is_ascii_alphanumeric() || slice[*i] == b'.' || slice[*i] == b'_')
            {
                return None;
            }
        } else {
            while *i < len && slice[*i].is_ascii_digit() {
                *i += 1;
            }
            if *i < len
                && (slice[*i].is_ascii_alphabetic() || slice[*i] == b'.' || slice[*i] == b'_')
            {
                return None;
            }
        }
        *col += (*i - start) as u32;
        false
    } else if b == b'(' {
        *i += 1;
        *col += 1;
        prescan_simple_expr(slice, i, col, depth + 1)?;
        while *i < len && matches!(slice[*i], b' ' | b'\t') {
            *i += 1;
            *col += 1;
        }
        if *i >= len || slice[*i] != b')' {
            return None;
        }
        *i += 1;
        *col += 1;
        false
    } else {
        return None;
    };

    // Postfix member access (`.ident`, `[expr]`) and calls `(...)`.
    loop {
        while *i < len && matches!(slice[*i], b' ' | b'\t') {
            *i += 1;
            *col += 1;
        }
        if *i >= len {
            return Some(assignable);
        }
        match slice[*i] {
            b'.' => {
                *i += 1;
                *col += 1;
                while *i < len && matches!(slice[*i], b' ' | b'\t') {
                    *i += 1;
                    *col += 1;
                }
                if *i >= len || !is_ascii_ident_start(slice[*i]) {
                    return None;
                }
                let start = *i;
                *i += 1;
                while *i < len && is_ascii_ident_part(slice[*i]) {
                    *i += 1;
                }
                if *i < len && (slice[*i] >= 0x80 || slice[*i] == b'\\') {
                    return None;
                }
                *col += (*i - start) as u32;
                assignable = true;
            }
            b'[' => {
                *i += 1;
                *col += 1;
                prescan_simple_expr(slice, i, col, depth + 1)?;
                while *i < len && matches!(slice[*i], b' ' | b'\t') {
                    *i += 1;
                    *col += 1;
                }
                if *i >= len || slice[*i] != b']' {
                    return None;
                }
                *i += 1;
                *col += 1;
                assignable = true;
            }
            b'(' => {
                *i += 1;
                *col += 1;
                while *i < len && matches!(slice[*i], b' ' | b'\t') {
                    *i += 1;
                    *col += 1;
                }
                if *i < len && slice[*i] == b')' {
                    *i += 1;
                    *col += 1;
                } else {
                    let mut args = 0u8;
                    loop {
                        args += 1;
                        if args > 8 {
                            return None;
                        }
                        prescan_simple_expr(slice, i, col, depth + 1)?;
                        while *i < len && matches!(slice[*i], b' ' | b'\t') {
                            *i += 1;
                            *col += 1;
                        }
                        if *i >= len {
                            return None;
                        }
                        if slice[*i] == b',' {
                            *i += 1;
                            *col += 1;
                        } else if slice[*i] == b')' {
                            *i += 1;
                            *col += 1;
                            break;
                        } else {
                            return None;
                        }
                    }
                }
                assignable = false;
            }
            b'+' if allow_update && slice.get(*i + 1) == Some(&b'+') => {
                if !assignable {
                    return None;
                }
                *i += 2;
                *col += 2;
                return Some(false);
            }
            b'-' if allow_update && slice.get(*i + 1) == Some(&b'-') => {
                if !assignable {
                    return None;
                }
                *i += 2;
                *col += 2;
                return Some(false);
            }
            _ => return Some(assignable),
        }
    }
}

impl<'a> From<&'a [u8]> for Cursor<UTF8Input<&'a [u8]>> {
    fn from(input: &'a [u8]) -> Self {
        Self::new(UTF8Input::new(input))
    }
}
