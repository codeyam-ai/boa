//! Cursor implementation for the parser.
mod buffered_lexer;

use crate::{
    Error,
    lexer::{InputElement, Lexer, Token, TokenKind},
    parser::{OrAbrupt, ParseResult},
    source::ReadChar,
};
use boa_ast::{LinearPosition, PositionGroup, Punctuator, Spanned};
use boa_interner::Interner;
use buffered_lexer::BufferedLexer;

/// The result of a peek for a semicolon.
#[derive(Debug)]
pub(super) enum SemicolonResult<'s> {
    Found(Option<&'s Token>),
    NotFound(&'s Token),
}

/// Token cursor.
///
/// This internal structure gives basic testable operations to the parser.
#[derive(Debug)]
pub(super) struct Cursor<R> {
    buffered_lexer: BufferedLexer<R>,

    /// Tracks if the cursor is in a arrow function declaration.
    arrow: bool,

    /// Indicate if the cursor is used in `JSON.parse`.
    json_parse: bool,

    /// Whether function bodies may be pre-scanned lazily against the retained `SourceText`.
    /// Disabled for `parse_script`/`parse_module` callers that discard `SourceText`.
    allow_prescan: bool,

    /// A unique identifier for each parser instance.
    /// This is used to generate unique identifiers tagged template literals.
    identifier: u32,

    /// Tracks the number of tagged templates that are currently being parsed.
    tagged_templates_count: u32,

    /// Monotonic counters for syntactic constructs so early-error AST walks can be skipped
    /// whenever the construct did not appear within the parsed subtree.
    cover_initialized_name_count: u32,
    super_count: u32,
    new_target_count: u32,
    label_or_jump_count: u32,
    direct_eval_count: u32,
}

impl<R> Cursor<R>
where
    R: ReadChar,
{
    /// Creates a new cursor with the given reader.
    pub(super) fn new(reader: R) -> Self {
        Self {
            buffered_lexer: Lexer::new(reader).into(),
            arrow: false,
            json_parse: false,
            allow_prescan: false,
            identifier: 0,
            tagged_templates_count: 0,
            cover_initialized_name_count: 0,
            super_count: 0,
            new_target_count: 0,
            label_or_jump_count: 0,
            direct_eval_count: 0,
        }
    }

    /// Creates a new cursor that tracks [`LinearPosition`] from `offset` without
    /// allocating or buffering source text.
    pub(super) fn new_without_source(reader: R, offset: usize) -> Self {
        Self {
            buffered_lexer: BufferedLexer::new_without_source(reader, offset),
            arrow: false,
            json_parse: false,
            allow_prescan: false,
            identifier: 0,
            tagged_templates_count: 0,
            cover_initialized_name_count: 0,
            super_count: 0,
            new_target_count: 0,
            label_or_jump_count: 0,
            direct_eval_count: 0,
        }
    }

    /// Sets the goal symbol of the cursor to `Module`.
    pub(super) fn set_module(&mut self) {
        self.buffered_lexer.set_module(true);
    }

    /// Returns `true` if the cursor is currently parsing a `Module`.
    pub(super) const fn module(&self) -> bool {
        self.buffered_lexer.module()
    }

    #[inline]
    pub(super) fn set_goal(&mut self, elm: InputElement) {
        self.buffered_lexer.set_goal(elm);
    }

    /// Lexes the next tokens as a regex assuming that the starting '/' has already been consumed.
    /// If `init_with_eq` is `true`, then assuming that the starting '/=' has already been consumed.
    pub(super) fn lex_regex(
        &mut self,
        start: PositionGroup,
        interner: &mut Interner,
        init_with_eq: bool,
    ) -> ParseResult<Token> {
        self.buffered_lexer.lex_regex(start, interner, init_with_eq)
    }

    pub(super) fn lex_template(
        &mut self,
        start: PositionGroup,
        interner: &mut Interner,
    ) -> ParseResult<Token> {
        self.buffered_lexer.lex_template(start, interner)
    }

    /// Advances the cursor and returns the next token.
    #[inline]
    pub(super) fn next(&mut self, interner: &mut Interner) -> ParseResult<Option<Token>> {
        self.buffered_lexer.next(true, interner)
    }

    /// Advances the cursor without returning the next token.
    ///
    /// # Panics
    ///
    /// This function will panic if there is no further token in the cursor.
    #[inline]
    #[track_caller]
    pub(super) fn advance(&mut self, interner: &mut Interner) {
        self.next(interner)
            .expect("tried to advance cursor, but the buffer was empty");
    }

    /// Peeks a future token, without consuming it or advancing the cursor.
    /// This peeking **skips** line terminators.
    ///
    /// You can skip some tokens with the `skip_n` option.
    #[inline]
    pub(super) fn peek(
        &mut self,
        skip_n: usize,
        interner: &mut Interner,
    ) -> ParseResult<Option<&Token>> {
        self.buffered_lexer.peek(skip_n, true, interner)
    }

    /// Peeks a future token, without consuming it or advancing the cursor.
    /// This peeking **does not skips** line terminators.
    ///
    /// You can skip some tokens with the `skip_n` option.
    #[inline]
    pub(super) fn peek_no_skip_line_term(
        &mut self,
        skip_n: usize,
        interner: &mut Interner,
    ) -> ParseResult<Option<&Token>> {
        self.buffered_lexer.peek(skip_n, false, interner)
    }

    /// Gets the current strict mode for the cursor.
    pub(super) const fn strict(&self) -> bool {
        self.buffered_lexer.strict()
    }

    /// Sets the strict mode to strict or non-strict.
    pub(super) fn set_strict(&mut self, strict: bool) {
        self.buffered_lexer.set_strict(strict);
    }

    /// Returns if the cursor is currently in an arrow function declaration.
    pub(super) const fn arrow(&self) -> bool {
        self.arrow
    }

    /// Set if the cursor is currently in a arrow function declaration.
    pub(super) fn set_arrow(&mut self, arrow: bool) {
        self.arrow = arrow;
    }

    /// Returns if the cursor is currently used in `JSON.parse`.
    pub(super) const fn json_parse(&self) -> bool {
        self.json_parse
    }

    /// Set if the cursor is currently used in `JSON.parse`.
    pub(super) fn set_json_parse(&mut self, json_parse: bool) {
        self.json_parse = json_parse;
    }

    /// Set the identifier of the cursor.
    #[inline]
    pub(super) fn set_identifier(&mut self, identifier: u32) {
        self.identifier = identifier;
    }

    /// Get the identifier for a tagged template.
    #[inline]
    pub(super) fn tagged_template_identifier(&mut self) -> u64 {
        self.tagged_templates_count += 1;

        let identifier = u64::from(self.identifier);
        let count = u64::from(self.tagged_templates_count);

        (count << 32) | identifier
    }

    /// Returns an error if the next token is not of kind `kind`.
    pub(super) fn expect<K>(
        &mut self,
        kind: K,
        context: &'static str,
        interner: &mut Interner,
    ) -> ParseResult<Token>
    where
        K: Into<TokenKind>,
    {
        let next_token = self.next(interner).or_abrupt()?;
        let kind = kind.into();

        if next_token.kind() == &kind {
            Ok(next_token)
        } else {
            Err(Error::expected(
                [kind.to_string(interner)],
                next_token.to_string(interner),
                next_token.span(),
                context,
            ))
        }
    }

    /// It will peek for the next token, to see if it's a semicolon.
    ///
    /// It will automatically insert a semicolon if needed, as specified in the [spec][spec].
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-automatic-semicolon-insertion
    pub(super) fn peek_semicolon(
        &mut self,
        interner: &mut Interner,
    ) -> ParseResult<SemicolonResult<'_>> {
        self.peek_no_skip_line_term(0, interner)?
            .map_or(Ok(SemicolonResult::Found(None)), |tk| match tk.kind() {
                TokenKind::Punctuator(Punctuator::Semicolon | Punctuator::CloseBlock)
                | TokenKind::LineTerminator => Ok(SemicolonResult::Found(Some(tk))),
                _ => Ok(SemicolonResult::NotFound(tk)),
            })
    }

    /// Consumes the next token if it is a semicolon, or returns a `Error` if it's not.
    ///
    /// It will automatically insert a semicolon if needed, as specified in the [spec][spec].
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-automatic-semicolon-insertion
    pub(super) fn expect_semicolon(
        &mut self,
        context: &'static str,
        interner: &mut Interner,
    ) -> ParseResult<()> {
        match self.peek_semicolon(interner)? {
            SemicolonResult::Found(Some(tk)) => match *tk.kind() {
                TokenKind::Punctuator(Punctuator::Semicolon) | TokenKind::LineTerminator => {
                    let _next = self.buffered_lexer.next(false, interner)?;
                    Ok(())
                }
                _ => Ok(()),
            },
            SemicolonResult::Found(None) => Ok(()),
            SemicolonResult::NotFound(tk) => Err(Error::expected(
                [";".to_owned()],
                tk.to_string(interner),
                tk.span(),
                context,
            )),
        }
    }

    /// It will make sure that the peeked token (skipping n tokens) is not a line terminator.
    ///
    /// It expects that the token stream does not end here.
    ///
    /// This is just syntactic sugar for a `.peek(skip_n)` call followed by a check that the result
    /// is not a line terminator or `None`.
    pub(super) fn peek_expect_no_lineterminator(
        &mut self,
        skip_n: usize,
        context: &'static str,
        interner: &mut Interner,
    ) -> ParseResult<&Token> {
        let tok = self.peek_no_skip_line_term(skip_n, interner).or_abrupt()?;

        if tok.kind() == &TokenKind::LineTerminator {
            Err(Error::unexpected(
                tok.to_string(interner),
                tok.span(),
                context,
            ))
        } else {
            Ok(tok)
        }
    }

    /// Check if the peeked token is a line terminator.
    pub(super) fn peek_is_line_terminator(
        &mut self,
        skip_n: usize,
        interner: &mut Interner,
    ) -> ParseResult<Option<bool>> {
        self.peek_no_skip_line_term(skip_n, interner)?
            .map_or(Ok(None), |t| {
                Ok(Some(t.kind() == &TokenKind::LineTerminator))
            })
    }

    /// Advance the cursor to the next token and retrieve it, only if it's of `kind` type.
    ///
    /// When the next token is a `kind` token, get the token, otherwise return `None`.
    ///
    /// No next token also returns None.
    pub(super) fn next_if<K>(
        &mut self,
        kind: K,
        interner: &mut Interner,
    ) -> ParseResult<Option<Token>>
    where
        K: Into<TokenKind>,
    {
        if let Some(token) = self.peek(0, interner)?
            && token.kind() == &kind.into()
        {
            self.next(interner)
        } else {
            Ok(None)
        }
    }

    /// Gets current linear position in the source code.
    #[inline]
    pub(super) fn linear_pos(&self) -> LinearPosition {
        self.buffered_lexer.linear_pos()
    }

    pub(super) fn take_source(&mut self) -> boa_ast::SourceText {
        self.buffered_lexer.take_source()
    }

    /// Disables source-text buffering while preserving [`LinearPosition`] tracking from `offset`.
    #[inline]
    pub(super) fn disable_source_collection(&mut self, offset: usize) {
        self.buffered_lexer.disable_source_collection(offset);
    }

    /// Sets whether lazy function-body pre-scanning is allowed.
    #[inline]
    pub(super) fn set_allow_prescan(&mut self, allow: bool) {
        self.allow_prescan = allow;
    }

    #[inline]
    pub(super) fn try_prescan_empty_params_and_body(
        &mut self,
    ) -> Option<(boa_ast::LinearSpan, LinearPosition, boa_ast::Span)> {
        if !self.allow_prescan {
            return None;
        }
        self.buffered_lexer.try_prescan_empty_params_and_body()
    }

    #[inline]
    pub(super) fn try_prescan_body(
        &mut self,
    ) -> Option<(boa_ast::LinearSpan, LinearPosition, boa_ast::Span)> {
        if !self.allow_prescan {
            return None;
        }
        self.buffered_lexer.try_prescan_body()
    }

    #[inline]
    pub(super) const fn seen_private_identifier(&self) -> bool {
        self.buffered_lexer.seen_private_identifier()
    }

    #[inline]
    pub(super) const fn cover_initialized_name_count(&self) -> u32 {
        self.cover_initialized_name_count
    }

    #[inline]
    pub(super) fn mark_cover_initialized_name(&mut self) {
        self.cover_initialized_name_count = self.cover_initialized_name_count.wrapping_add(1);
    }

    #[inline]
    pub(super) const fn super_count(&self) -> u32 {
        self.super_count
    }

    #[inline]
    pub(super) fn mark_super(&mut self) {
        self.super_count = self.super_count.wrapping_add(1);
    }

    #[inline]
    pub(super) const fn new_target_count(&self) -> u32 {
        self.new_target_count
    }

    #[inline]
    pub(super) fn mark_new_target(&mut self) {
        self.new_target_count = self.new_target_count.wrapping_add(1);
    }

    #[inline]
    pub(super) const fn label_or_jump_count(&self) -> u32 {
        self.label_or_jump_count
    }

    #[inline]
    pub(super) fn mark_label_or_jump(&mut self) {
        self.label_or_jump_count = self.label_or_jump_count.wrapping_add(1);
    }

    #[inline]
    pub(super) const fn direct_eval_count(&self) -> u32 {
        self.direct_eval_count
    }

    #[inline]
    pub(super) fn mark_call_if_direct_eval(&mut self, callee: &boa_ast::Expression) {
        if let boa_ast::Expression::Identifier(ident) = callee.flatten()
            && ident.sym() == boa_interner::Sym::EVAL
        {
            self.direct_eval_count = self.direct_eval_count.wrapping_add(1);
        }
    }

    #[inline]
    pub(super) fn try_prescan_simple_function_decl(
        &mut self,
        interner: &mut Interner,
    ) -> Option<boa_ast::function::FunctionDeclaration> {
        if !self.allow_prescan {
            return None;
        }
        self.buffered_lexer
            .try_prescan_simple_function_decl(interner)
    }
}
