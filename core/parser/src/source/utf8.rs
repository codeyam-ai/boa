use super::ReadChar;
use std::io::{self, Read};

const UTF8_BUF_SIZE: usize = 16384;

/// Input for UTF-8 encoded sources.
#[derive(Debug)]
pub struct UTF8Input<R> {
    reader: R,
    buf: [u8; UTF8_BUF_SIZE],
    pos: usize,
    len: usize,
    size_hint: usize,
}

impl<R: Read> UTF8Input<R> {
    /// Creates a new `UTF8Input` from a UTF-8 encoded source.
    pub(crate) fn new(reader: R) -> Self {
        Self::with_size_hint(reader, 0)
    }

    /// Creates a new `UTF8Input` with a known source byte-length hint.
    pub(crate) fn with_size_hint(reader: R, size_hint: usize) -> Self {
        Self {
            reader,
            buf: [0u8; UTF8_BUF_SIZE],
            pos: 0,
            len: 0,
            size_hint,
        }
    }

    #[cold]
    fn refill(&mut self) -> io::Result<Option<u8>> {
        loop {
            match self.reader.read(&mut self.buf) {
                Ok(0) => return Ok(None),
                Ok(n) => {
                    self.len = n;
                    self.pos = 1;
                    return Ok(Some(self.buf[0]));
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// Retrieves the next byte.
    #[inline(always)]
    fn next_byte(&mut self) -> io::Result<Option<u8>> {
        if self.pos < self.len {
            let b = self.buf[self.pos];
            self.pos += 1;
            return Ok(Some(b));
        }
        self.refill()
    }
}

impl<R: Read> ReadChar for UTF8Input<R> {
    #[inline]
    fn size_hint(&self) -> usize {
        self.size_hint
    }

    #[inline]
    fn buffered_slice(&self) -> &[u8] {
        &self.buf[self.pos..self.len]
    }

    #[inline]
    fn advance_buffered(&mut self, n: usize) {
        debug_assert!(self.pos + n <= self.len);
        self.pos += n;
    }

    #[inline]
    fn ensure_buffered(&mut self, min_bytes: usize) -> io::Result<&[u8]> {
        let avail = self.len - self.pos;
        if avail < min_bytes {
            if avail > 0 && self.pos > 0 {
                self.buf.copy_within(self.pos..self.len, 0);
            }
            self.pos = 0;
            self.len = avail;
            while self.len < min_bytes && self.len < UTF8_BUF_SIZE {
                match self.reader.read(&mut self.buf[self.len..]) {
                    Ok(0) => break,
                    Ok(n) => self.len += n,
                    Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(&self.buf[self.pos..self.len])
    }

    /// Retrieves the next unchecked char in u32 code point.
    #[inline]
    fn next_char(&mut self) -> io::Result<Option<u32>> {
        // Ultra-fast ASCII path directly from the in-memory chunk buffer.
        if self.pos < self.len {
            let b = self.buf[self.pos];
            if b < 128 {
                self.pos += 1;
                return Ok(Some(u32::from(b)));
            }
        }

        // Decode UTF-8
        let x = match self.next_byte()? {
            Some(b) if b >= 128 => b,         // UTF-8 codepoint
            b => return Ok(b.map(u32::from)), // ASCII or None
        };

        // Multibyte case follows
        // Decode from a byte combination out of: [[[x y] z] w]
        // NOTE: Performance is sensitive to the exact formulation here
        let init = utf8_first_byte(x, 2);
        let y = self.next_byte()?.unwrap_or(0);
        let mut ch = utf8_acc_cont_byte(init, y);
        if x >= 0xE0 {
            // [[x y z] w] case
            // 5th bit in 0xE0 .. 0xEF is always clear, so `init` is still valid
            let z = self.next_byte()?.unwrap_or(0);
            let y_z = utf8_acc_cont_byte(u32::from(y & CONT_MASK), z);
            ch = (init << 12) | y_z;
            if x >= 0xF0 {
                // [x y z w] case
                // use only the lower 3 bits of `init`
                let w = self.next_byte()?.unwrap_or(0);
                ch = ((init & 7) << 18) | utf8_acc_cont_byte(y_z, w);
            }
        }

        Ok(Some(ch))
    }
}

/// Zero-copy input for in-memory UTF-8 byte slices.
///
/// Unlike [`UTF8Input`], this reader reads directly from the borrowed byte slice
/// without a 16 KiB staging buffer or `memmove` shifts during lookahead/pre-scanning.
#[derive(Debug)]
pub struct UTF8SliceInput<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> UTF8SliceInput<'a> {
    /// Creates a new `UTF8SliceInput` over `bytes`.
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline(always)]
    fn next_byte(&mut self) -> Option<u8> {
        let b = *self.bytes.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }
}

impl ReadChar for UTF8SliceInput<'_> {
    #[inline]
    fn size_hint(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    fn buffered_slice(&self) -> &[u8] {
        &self.bytes[self.pos..]
    }

    #[inline]
    fn advance_buffered(&mut self, n: usize) {
        debug_assert!(self.pos + n <= self.bytes.len());
        self.pos += n;
    }

    #[inline]
    fn ensure_buffered(&mut self, _min_bytes: usize) -> io::Result<&[u8]> {
        Ok(&self.bytes[self.pos..])
    }

    #[inline]
    fn next_char(&mut self) -> io::Result<Option<u32>> {
        let Some(&x) = self.bytes.get(self.pos) else {
            return Ok(None);
        };
        self.pos += 1;
        if x < 128 {
            return Ok(Some(u32::from(x)));
        }

        let init = utf8_first_byte(x, 2);
        let y = self.next_byte().unwrap_or(0);
        let mut ch = utf8_acc_cont_byte(init, y);
        if x >= 0xE0 {
            let z = self.next_byte().unwrap_or(0);
            let y_z = utf8_acc_cont_byte(u32::from(y & CONT_MASK), z);
            ch = (init << 12) | y_z;
            if x >= 0xF0 {
                let w = self.next_byte().unwrap_or(0);
                ch = ((init & 7) << 18) | utf8_acc_cont_byte(y_z, w);
            }
        }
        Ok(Some(ch))
    }
}

/// Mask of the value bits of a continuation byte.
const CONT_MASK: u8 = 0b0011_1111;

/// Returns the initial codepoint accumulator for the first byte.
/// The first byte is special, only want bottom 5 bits for width 2, 4 bits
/// for width 3, and 3 bits for width 4.
fn utf8_first_byte(byte: u8, width: u32) -> u32 {
    u32::from(byte & (0x7F >> width))
}

/// Returns the value of `ch` updated with continuation byte `byte`.
fn utf8_acc_cont_byte(ch: u32, byte: u8) -> u32 {
    (ch << 6) | u32::from(byte & CONT_MASK)
}
