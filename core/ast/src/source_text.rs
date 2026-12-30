use std::borrow::Cow;

use crate::{LinearPosition, LinearSpan};

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
enum SourceTextInner {
    /// Pure ASCII bytes (each byte is 1 UTF-16 code unit).
    Ascii(Vec<u8>),
    /// Full UTF-16 code units (promoted lazily on the first non-ASCII code point).
    Utf16(Vec<u16>),
    /// Length-tracking-only mode for sub-parsers that discard collected source
    /// while preserving exact [`LinearPosition`] offsets into a parent [`SourceText`].
    Disabled(usize),
}

/// Source text.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
pub struct SourceText {
    inner: SourceTextInner,
}

impl SourceText {
    /// Constructs a new, empty `SourceText` with at least the specified capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: SourceTextInner::Ascii(Vec::with_capacity(capacity)),
        }
    }

    /// Constructs a non-allocating `SourceText` that only tracks [`LinearPosition`]
    /// starting at `offset` without storing any characters.
    #[must_use]
    pub const fn disabled_with_offset(offset: usize) -> Self {
        Self {
            inner: SourceTextInner::Disabled(offset),
        }
    }

    /// Get current `LinearPosition`.
    #[inline]
    #[must_use]
    pub fn cur_linear_position(&self) -> LinearPosition {
        let len = match &self.inner {
            SourceTextInner::Ascii(v) => v.len(),
            SourceTextInner::Utf16(v) => v.len(),
            SourceTextInner::Disabled(len) => *len,
        };
        LinearPosition::new(len)
    }

    /// Returns the raw ASCII byte slice for `span` if this source text is stored as pure ASCII.
    #[inline]
    #[must_use]
    pub fn as_ascii_span(&self, span: LinearSpan) -> Option<&[u8]> {
        match &self.inner {
            SourceTextInner::Ascii(v) => Some(&v[span.start().pos()..span.end().pos()]),
            SourceTextInner::Utf16(_) | SourceTextInner::Disabled(_) => None,
        }
    }

    /// Get code points from `pos` to the current end.
    #[must_use]
    pub fn get_code_points_from_pos(&self, pos: LinearPosition) -> Cow<'_, [u16]> {
        match &self.inner {
            SourceTextInner::Ascii(v) => {
                Cow::Owned(v[pos.pos()..].iter().map(|&b| u16::from(b)).collect())
            }
            SourceTextInner::Utf16(v) => Cow::Borrowed(&v[pos.pos()..]),
            SourceTextInner::Disabled(_) => Cow::Borrowed(&[]),
        }
    }

    /// Get code points within `span`.
    #[must_use]
    pub fn get_code_points_from_span(&self, span: LinearSpan) -> Cow<'_, [u16]> {
        match &self.inner {
            SourceTextInner::Ascii(v) => Cow::Owned(
                v[span.start().pos()..span.end().pos()]
                    .iter()
                    .map(|&b| u16::from(b))
                    .collect(),
            ),
            SourceTextInner::Utf16(v) => {
                Cow::Borrowed(&v[span.start().pos()..span.end().pos()])
            }
            SourceTextInner::Disabled(_) => Cow::Borrowed(&[]),
        }
    }

    /// Extracts `span` as a UTF-8 `String` without unnecessary UTF-16 conversion for ASCII text.
    #[must_use]
    pub fn span_to_string(&self, span: LinearSpan) -> String {
        match &self.inner {
            SourceTextInner::Ascii(v) => {
                let bytes = &v[span.start().pos()..span.end().pos()];
                // SAFETY: Every byte pushed into `SourceTextInner::Ascii` is `< 0x80`.
                String::from_utf8(bytes.to_vec()).expect("ascii source text is valid UTF-8")
            }
            SourceTextInner::Utf16(v) => {
                String::from_utf16_lossy(&v[span.start().pos()..span.end().pos()])
            }
            SourceTextInner::Disabled(_) => String::new(),
        }
    }

    /// Remove last code point.
    #[inline]
    pub fn remove_last_code_point(&mut self) {
        match &mut self.inner {
            SourceTextInner::Ascii(v) => {
                v.pop();
            }
            SourceTextInner::Utf16(v) => {
                v.pop();
            }
            SourceTextInner::Disabled(len) => {
                *len = len.saturating_sub(1);
            }
        }
    }

    #[cold]
    fn promote_to_utf16(&mut self, extra: usize) -> &mut Vec<u16> {
        let SourceTextInner::Ascii(ascii) =
            std::mem::replace(&mut self.inner, SourceTextInner::Disabled(0))
        else {
            unreachable!("promote_to_utf16 called on non-Ascii storage");
        };
        let mut wide = Vec::with_capacity(ascii.capacity().max(ascii.len() + extra));
        wide.extend(ascii.iter().map(|&b| u16::from(b)));
        self.inner = SourceTextInner::Utf16(wide);
        match &mut self.inner {
            SourceTextInner::Utf16(v) => v,
            _ => unreachable!(),
        }
    }

    /// Push a single BMP UTF-16 code unit directly.
    #[inline]
    pub fn push_u16(&mut self, cu: u16) {
        match &mut self.inner {
            SourceTextInner::Ascii(v) => {
                if cu < 0x80 {
                    #[allow(clippy::cast_possible_truncation)]
                    v.push(cu as u8);
                } else {
                    self.promote_to_utf16(1).push(cu);
                }
            }
            SourceTextInner::Utf16(v) => v.push(cu),
            SourceTextInner::Disabled(len) => *len += 1,
        }
    }

    /// Bulk-append a slice of ASCII bytes in a single reserve+copy.
    #[inline]
    pub fn extend_from_ascii(&mut self, bytes: &[u8]) {
        match &mut self.inner {
            SourceTextInner::Ascii(v) => v.extend_from_slice(bytes),
            SourceTextInner::Utf16(v) => {
                v.reserve(bytes.len());
                v.extend(bytes.iter().map(|&b| u16::from(b)));
            }
            SourceTextInner::Disabled(len) => *len += bytes.len(),
        }
    }

    /// Collect code point.
    ///
    /// # Panics
    ///
    /// On invalid code point.
    #[inline]
    pub fn collect_code_point(&mut self, cp: u32) {
        if cp < 0x10000 {
            #[allow(clippy::cast_possible_truncation)]
            self.push_u16(cp as u16);
            return;
        }
        let cp = cp - 0x10000;
        let cu1 = (cp / 0x400 + 0xD800)
            .try_into()
            .expect("Invalid code point");
        let cu2 = (cp % 0x400 + 0xDC00)
            .try_into()
            .expect("Invalid code point");
        match &mut self.inner {
            SourceTextInner::Ascii(_) => {
                let v = self.promote_to_utf16(2);
                v.push(cu1);
                v.push(cu2);
            }
            SourceTextInner::Utf16(v) => {
                v.push(cu1);
                v.push(cu2);
            }
            SourceTextInner::Disabled(len) => *len += 2,
        }
    }

    /// Shrinks the backing buffer to fit its actual length.
    pub fn shrink_to_fit(&mut self) {
        match &mut self.inner {
            SourceTextInner::Ascii(v) => v.shrink_to_fit(),
            SourceTextInner::Utf16(v) => v.shrink_to_fit(),
            SourceTextInner::Disabled(_) => {}
        }
    }

    /// Approximate heap bytes occupied by this source text's backing buffer.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match &self.inner {
            SourceTextInner::Ascii(v) => v.capacity(),
            SourceTextInner::Utf16(v) => v.capacity().saturating_mul(size_of::<u16>()),
            SourceTextInner::Disabled(_) => 0,
        }
    }
}

const DEFAULT_CAPACITY: usize = 4 * 1024;

impl Default for SourceText {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_storage_promotes_to_utf16_and_disabled_tracks_len() {
        let mut st = SourceText::with_capacity(16);
        st.extend_from_ascii(b"hello");
        assert_eq!(st.cur_linear_position().pos(), 5);
        let span = LinearSpan::new(LinearPosition::new(0), LinearPosition::new(5));
        assert_eq!(st.as_ascii_span(span), Some(b"hello".as_slice()));
        assert_eq!(st.span_to_string(span), "hello");
        // Non-ASCII code point promotes to UTF-16 while preserving existing ASCII prefix.
        st.collect_code_point(0x1F600);
        assert_eq!(st.cur_linear_position().pos(), 7);
        assert!(st.byte_len() >= 14);
        assert_eq!(st.as_ascii_span(span), None);
        assert_eq!(st.span_to_string(span), "hello");

        let mut dis = SourceText::disabled_with_offset(10);
        dis.extend_from_ascii(b"abcdef");
        dis.collect_code_point(0x1F600);
        assert_eq!(dis.cur_linear_position().pos(), 18);
        assert_eq!(dis.byte_len(), 0);
        assert!(dis.get_code_points_from_span(span).is_empty());
    }
}
