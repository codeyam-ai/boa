//! This module implements lexing for identifiers (foo, myvar, etc.) used in ECMAScript.

use crate::lexer::{
    Cursor, Error, StringLiteral, Token, TokenKind, Tokenizer, token::ContainsEscapeSequence,
};
use crate::source::ReadChar;
use boa_ast::PositionGroup;
use boa_interner::Interner;
use icu_properties::props::{IdContinue, IdStart};
use icu_properties::{CodePointSetData, CodePointSetDataBorrowed};
/// Identifier lexing.
///
/// More information:
///  - [ECMAScript reference][spec]
///  - [MDN documentation][mdn]
///
/// [spec]: https://tc39.es/ecma262/#prod-Identifier
/// [mdn]: https://developer.mozilla.org/en-US/docs/Glossary/Identifier
#[derive(Debug, Clone, Copy)]
pub(super) struct Identifier {
    init: char,
}

impl Identifier {
    /// Creates a new identifier/keyword lexer.
    pub(super) const fn new(init: char) -> Self {
        Self { init }
    }

    /// Checks if a character is `IdentifierStart` as per ECMAScript standards.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-names-and-keywords
    #[inline]
    pub(super) fn is_identifier_start(ch: u32) -> bool {
        if ch < 0x80 {
            return matches!(
                ch as u8,
                b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'$'
            );
        }
        const ID_START: CodePointSetDataBorrowed<'static> = CodePointSetData::new::<IdStart>();
        ID_START.contains32(ch)
    }

    /// Checks if a character is `IdentifierPart` as per ECMAScript standards.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-names-and-keywords
    #[inline]
    fn is_identifier_part(ch: u32) -> bool {
        if ch < 0x80 {
            return matches!(
                ch as u8,
                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'$'
            );
        }
        const ID_CONTINUE: CodePointSetDataBorrowed<'static> =
            CodePointSetData::new::<IdContinue>();
        matches!(ch, 0x200C /* <ZWNJ> */ | 0x200D /* <ZWJ> */) || ID_CONTINUE.contains32(ch)
    }
}

impl<R> Tokenizer<R> for Identifier {
    fn lex(
        &mut self,
        cursor: &mut Cursor<R>,
        start_pos: PositionGroup,
        interner: &mut Interner,
    ) -> Result<Token, Error>
    where
        R: ReadChar,
    {
        // Stack fast path for common ASCII identifiers/keywords up to 64 bytes
        // (avoids heap `String` allocation and per-byte `peek_char`/`next_char` calls).
        if self.init.is_ascii() && self.init != '\\' {
            let mut buf = [0u8; 64];
            buf[0] = self.init as u8;
            let mut len = 1usize;

            if cursor.consume_ascii_ident_tail(&mut buf, &mut len) {
                let name_str = std::str::from_utf8(&buf[..len]).expect("ascii");
                return Ok(Token::new_by_position_group(
                    Self::classify_identifier(name_str, false, interner),
                    start_pos,
                    cursor.pos_group(),
                ));
            }

            let mut fell_back: Option<(String, bool)> = None;

            loop {
                match cursor.peek_char()? {
                    Some(ch)
                        if ch < 0x80
                            && matches!(
                                ch as u8,
                                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'$'
                            ) =>
                    {
                        cursor.next_char()?;
                        if len < buf.len() {
                            buf[len] = ch as u8;
                            len += 1;
                        } else {
                            let mut s = String::with_capacity(len + 16);
                            // SAFETY: `buf[..len]` contains only ASCII bytes.
                            s.push_str(std::str::from_utf8(&buf[..len]).expect("ascii"));
                            s.push(ch as u8 as char);
                            fell_back = Some(Self::finish_identifier_name(
                                cursor, s, false,
                            )?);
                            break;
                        }
                    }
                    Some(0x005C /* \ */) if cursor.peek_n(2)?[1] == Some(0x75) /* u */ => {
                        let mut s = String::with_capacity(len + 16);
                        s.push_str(std::str::from_utf8(&buf[..len]).expect("ascii"));
                        fell_back = Some(Self::finish_identifier_name(cursor, s, false)?);
                        break;
                    }
                    Some(ch) if ch >= 0x80 && Self::is_identifier_part(ch) => {
                        cursor.next_char()?;
                        let mut s = String::with_capacity(len + 16);
                        s.push_str(std::str::from_utf8(&buf[..len]).expect("ascii"));
                        s.push(char::try_from(ch).expect("checked character value"));
                        fell_back = Some(Self::finish_identifier_name(cursor, s, false)?);
                        break;
                    }
                    _ => break,
                }
            }

            let (name_str, contains_escaped_chars) = match &fell_back {
                Some((s, esc)) => (s.as_str(), *esc),
                None => (std::str::from_utf8(&buf[..len]).expect("ascii"), false),
            };
            return Ok(Token::new_by_position_group(
                Self::classify_identifier(name_str, contains_escaped_chars, interner),
                start_pos,
                cursor.pos_group(),
            ));
        }

        let (identifier_name, contains_escaped_chars) =
            Self::take_identifier_name(cursor, start_pos, self.init)?;
        let token_kind =
            Self::classify_identifier(identifier_name.as_str(), contains_escaped_chars, interner);

        Ok(Token::new_by_position_group(
            token_kind,
            start_pos,
            cursor.pos_group(),
        ))
    }
}

impl Identifier {
    #[inline]
    fn classify_identifier(
        identifier_name: &str,
        contains_escaped_chars: bool,
        interner: &mut Interner,
    ) -> TokenKind {
        let bytes = identifier_name.as_bytes();
        // Every ECMAScript keyword and `true`/`false`/`null` is 2..=10 lowercase ASCII letters.
        if bytes.len() >= 2 && bytes.len() <= 10 && bytes.iter().all(u8::is_ascii_lowercase) {
            if let Ok(keyword) = identifier_name.parse() {
                return TokenKind::Keyword((keyword, contains_escaped_chars));
            }
            if identifier_name == "true" {
                return TokenKind::BooleanLiteral((
                    true,
                    ContainsEscapeSequence(contains_escaped_chars),
                ));
            }
            if identifier_name == "false" {
                return TokenKind::BooleanLiteral((
                    false,
                    ContainsEscapeSequence(contains_escaped_chars),
                ));
            }
            if identifier_name == "null" {
                return TokenKind::NullLiteral(ContainsEscapeSequence(contains_escaped_chars));
            }
        }
        TokenKind::IdentifierName((
            interner.get_or_intern(identifier_name),
            ContainsEscapeSequence(contains_escaped_chars),
        ))
    }

    fn finish_identifier_name<R>(
        cursor: &mut Cursor<R>,
        mut identifier_name: String,
        mut contains_escaped_chars: bool,
    ) -> Result<(String, bool), Error>
    where
        R: ReadChar,
    {
        loop {
            let ch = match cursor.peek_char()? {
                Some(0x005C /* \ */) if cursor.peek_n(2)?[1] == Some(0x75) /* u */ => {
                    let pos = cursor.pos();
                    let _next = cursor.next_char();
                    let _next = cursor.next_char();
                    let ch = StringLiteral::take_unicode_escape_sequence(cursor, pos)?;

                    if Self::is_identifier_part(ch) {
                        contains_escaped_chars = true;
                        ch
                    } else {
                        return Err(Error::Syntax("invalid identifier part".into(), pos));
                    }
                }
                Some(ch) if Self::is_identifier_part(ch) => {
                    cursor.next_char()?;
                    ch
                }
                _ => break,
            };

            identifier_name.push(char::try_from(ch).expect("checked character value"));
        }

        Ok((identifier_name, contains_escaped_chars))
    }

    pub(super) fn take_identifier_name<R>(
        cursor: &mut Cursor<R>,
        start_pos: PositionGroup,
        init: char,
    ) -> Result<(String, bool), Error>
    where
        R: ReadChar,
    {
        let mut contains_escaped_chars = false;
        let identifier_name = if init == '\\' && cursor.next_if(0x75 /* u */)? {
            let ch = StringLiteral::take_unicode_escape_sequence(cursor, start_pos.position())?;

            if Self::is_identifier_start(ch) {
                contains_escaped_chars = true;
                String::from(
                    char::try_from(ch)
                        .expect("all identifier starts must be convertible to strings"),
                )
            } else {
                return Err(Error::syntax("invalid identifier start", start_pos));
            }
        } else {
            // The caller guarantees that `init` is a valid identifier start
            String::from(init)
        };

        Self::finish_identifier_name(cursor, identifier_name, contains_escaped_chars)
    }
}
