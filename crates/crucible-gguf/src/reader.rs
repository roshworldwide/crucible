//! A bounds-checked, little-endian cursor over a byte slice.
//!
//! Every read returns [`GgufError::UnexpectedEof`] rather than panicking when the
//! buffer is too short — this is the crate's primary defence against malformed input.

use crate::error::{GgufError, Result};

/// A forward-only cursor over a borrowed byte slice.
pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    /// Wraps a byte slice at offset 0.
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Current read offset.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Borrows and consumes the next `n` bytes, or errors if fewer remain.
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(GgufError::ShapeOverflow)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(GgufError::UnexpectedEof {
                offset: self.pos,
                need: n,
                have: self.data.len().saturating_sub(self.pos),
            })?;
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    pub(crate) fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(crate) fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(crate) fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    pub(crate) fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    pub(crate) fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    /// Reads a GGUF string: a `u64` byte length followed by UTF-8 data.
    pub(crate) fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| GgufError::ShapeOverflow)?;
        let bytes = self.take(len)?;
        // Avoids an extra allocation only on the error path; the happy path copies once.
        core::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| GgufError::InvalidUtf8)
    }
}

#[cfg(test)]
mod tests {
    use super::Cursor;

    #[test]
    fn reads_little_endian_scalars() {
        let bytes = [0x01u8, 0x00, 0x00, 0x00, 0x02, 0x00];
        let mut c = Cursor::new(&bytes);
        assert_eq!(c.read_u32().unwrap(), 1);
        assert_eq!(c.read_u16().unwrap(), 2);
        assert_eq!(c.pos(), 6);
        assert!(c.read_u8().is_err()); // EOF
    }

    #[test]
    fn reads_string() {
        // len=3 (u64 LE) + "abc"
        let mut bytes = vec![3u8, 0, 0, 0, 0, 0, 0, 0];
        bytes.extend_from_slice(b"abc");
        let mut c = Cursor::new(&bytes);
        assert_eq!(c.read_string().unwrap(), "abc");
    }

    #[test]
    fn truncated_string_errors() {
        let mut bytes = vec![9u8, 0, 0, 0, 0, 0, 0, 0]; // claims 9 bytes
        bytes.extend_from_slice(b"abc");
        let mut c = Cursor::new(&bytes);
        assert!(c.read_string().is_err());
    }
}
