//! Zero-dependency, panic-free binary envelope and IEEE-754 half-precision (`f16`) codec for
//! compact embedded neural weight packs (`EDELTA01`, `EFIRE001`, `EPOLR001`, `EREACT01`,
//! `ECAO0001`, `EDNS0001`).
//!
//! All six weight formats share the same 12-byte little-endian envelope:
//! - `[0..8]`: 8-byte ASCII magic tag
//! - `[8..12]`: `u32` little-endian JSON header byte length
//! - `[12..12 + header_len]`: UTF-8 JSON header bytes
//! - `[12 + header_len..]`: contiguous little-endian `f32`, `f16`, or `u32` tensor payload

use thiserror::Error;

/// Errors returned while decoding or encoding a binary weight-pack envelope or tensor payload.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BinaryCodecError {
    /// Input was shorter than 12 bytes or did not begin with the expected 8-byte magic header.
    #[error("invalid or missing {} magic header", format_magic(.expected))]
    InvalidMagic {
        /// Expected 8-byte format magic tag.
        expected: [u8; 8],
    },
    /// Byte length or cursor arithmetic overflowed `usize`.
    #[error("binary payload length overflow")]
    LengthOverflow,
    /// Input ended before the declared JSON header length.
    #[error("truncated binary header (expected {expected} bytes, available {available})")]
    TruncatedHeader {
        /// Declared header byte count.
        expected: usize,
        /// Available header bytes in the buffer.
        available: usize,
    },
    /// Input ended before the requested tensor slice.
    #[error("truncated binary payload (expected {expected} bytes, available {available})")]
    TruncatedPayload {
        /// Requested byte count.
        expected: usize,
        /// Remaining unread bytes in the payload.
        available: usize,
    },
    /// JSON header exceeded the 4 GiB (`u32::MAX`) length prefix limit.
    #[error("binary header length ({0} bytes) exceeds u32::MAX")]
    HeaderTooLarge(usize),
    /// Decoded tensor element was `NaN` or infinite where finite values are required.
    #[error("non-finite floating-point value in binary payload")]
    NonFiniteFloat,
    /// Unread trailing bytes remained after decoding all expected tensors.
    #[error("trailing bytes in binary payload ({0} unread bytes)")]
    TrailingBytes(usize),
}

fn format_magic(magic: &[u8; 8]) -> String {
    String::from_utf8_lossy(magic).into_owned()
}

/// Validates an 8-byte magic tag and 4-byte little-endian JSON header length prefix, returning
/// `(header_json_bytes, payload_reader)`.
pub fn split_envelope<'a>(
    bytes: &'a [u8],
    magic: &[u8; 8],
) -> Result<(&'a [u8], BinaryReader<'a>), BinaryCodecError> {
    let prefix = bytes
        .get(..12)
        .ok_or(BinaryCodecError::InvalidMagic { expected: *magic })?;
    let actual_magic = prefix
        .get(..8)
        .ok_or(BinaryCodecError::InvalidMagic { expected: *magic })?;
    if actual_magic != magic {
        return Err(BinaryCodecError::InvalidMagic { expected: *magic });
    }
    let len_slice = prefix
        .get(8..12)
        .ok_or(BinaryCodecError::InvalidMagic { expected: *magic })?;
    let len_arr: [u8; 4] = len_slice
        .try_into()
        .map_err(|_| BinaryCodecError::InvalidMagic { expected: *magic })?;
    let header_len = u32::from_le_bytes(len_arr) as usize;
    let header_end = 12usize
        .checked_add(header_len)
        .ok_or(BinaryCodecError::LengthOverflow)?;
    let header_bytes =
        bytes
            .get(12..header_end)
            .ok_or_else(|| BinaryCodecError::TruncatedHeader {
                expected: header_len,
                available: bytes.len().saturating_sub(12),
            })?;
    let payload = bytes.get(header_end..).unwrap_or(&[]);
    Ok((header_bytes, BinaryReader::new(payload)))
}

/// Appends the 8-byte magic tag, `u32` little-endian header length, and raw JSON header bytes
/// into `out`.
pub fn write_envelope_header(
    out: &mut Vec<u8>,
    magic: &[u8; 8],
    header_bytes: &[u8],
) -> Result<(), BinaryCodecError> {
    let header_len = u32::try_from(header_bytes.len())
        .map_err(|_| BinaryCodecError::HeaderTooLarge(header_bytes.len()))?;
    out.extend_from_slice(magic);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    Ok(())
}

/// Bounds-checked sequential little-endian binary payload reader (`indexing_slicing = "deny"`).
#[derive(Debug, Clone, Copy)]
pub struct BinaryReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> BinaryReader<'a> {
    /// Creates a new reader positioned at byte offset `0` of `bytes`.
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }

    /// Number of unread bytes remaining in the payload.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.cursor)
    }

    /// Returns `true` if all payload bytes have been consumed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    /// Verifies that no trailing unread bytes remain in the payload.
    pub fn ensure_exhausted(&self) -> Result<(), BinaryCodecError> {
        let rem = self.remaining();
        if rem != 0 {
            return Err(BinaryCodecError::TrailingBytes(rem));
        }
        Ok(())
    }

    /// Advances the cursor by `count` bytes and returns the borrowed slice.
    pub fn read_bytes(&mut self, count: usize) -> Result<&'a [u8], BinaryCodecError> {
        let end = self
            .cursor
            .checked_add(count)
            .ok_or(BinaryCodecError::LengthOverflow)?;
        let slice = self
            .bytes
            .get(self.cursor..end)
            .ok_or(BinaryCodecError::TruncatedPayload {
                expected: count,
                available: self.remaining(),
            })?;
        self.cursor = end;
        Ok(slice)
    }

    /// Reads `count` little-endian `u32` words.
    pub fn read_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, BinaryCodecError> {
        let byte_len = count
            .checked_mul(4)
            .ok_or(BinaryCodecError::LengthOverflow)?;
        let slice = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Reads `count` little-endian `f32` values.
    pub fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, BinaryCodecError> {
        let byte_len = count
            .checked_mul(4)
            .ok_or(BinaryCodecError::LengthOverflow)?;
        let slice = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Reads `count` little-endian `f32` values, rejecting any non-finite (`NaN`/`±Inf`) element.
    pub fn read_f32_vec_finite(&mut self, count: usize) -> Result<Vec<f32>, BinaryCodecError> {
        let byte_len = count
            .checked_mul(4)
            .ok_or(BinaryCodecError::LengthOverflow)?;
        let slice = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(BinaryCodecError::NonFiniteFloat);
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Reads `count` little-endian `f32` values promoted losslessly to `f64`.
    pub fn read_f32_as_f64_vec(&mut self, count: usize) -> Result<Vec<f64>, BinaryCodecError> {
        let byte_len = count
            .checked_mul(4)
            .ok_or(BinaryCodecError::LengthOverflow)?;
        let slice = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<4>().0 {
            out.push(f64::from(f32::from_le_bytes(chunk)));
        }
        Ok(out)
    }

    /// Reads `count` little-endian IEEE-754 binary16 (`f16`) values decoded to `f32`.
    pub fn read_f16_as_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, BinaryCodecError> {
        let byte_len = count
            .checked_mul(2)
            .ok_or(BinaryCodecError::LengthOverflow)?;
        let slice = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<2>().0 {
            out.push(f16_to_f32(u16::from_le_bytes(chunk)));
        }
        Ok(out)
    }

    /// Reads `count` little-endian IEEE-754 binary16 (`f16`) values decoded to `f32`, rejecting any
    /// non-finite (`NaN`/`±Inf`) element.
    pub fn read_f16_as_f32_vec_finite(
        &mut self,
        count: usize,
    ) -> Result<Vec<f32>, BinaryCodecError> {
        let byte_len = count
            .checked_mul(2)
            .ok_or(BinaryCodecError::LengthOverflow)?;
        let slice = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<2>().0 {
            let v = f16_to_f32(u16::from_le_bytes(chunk));
            if !v.is_finite() {
                return Err(BinaryCodecError::NonFiniteFloat);
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Reads `count` little-endian IEEE-754 binary16 (`f16`) values decoded to `f64`.
    pub fn read_f16_as_f64_vec(&mut self, count: usize) -> Result<Vec<f64>, BinaryCodecError> {
        let byte_len = count
            .checked_mul(2)
            .ok_or(BinaryCodecError::LengthOverflow)?;
        let slice = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<2>().0 {
            out.push(f16_to_f64(u16::from_le_bytes(chunk)));
        }
        Ok(out)
    }

    /// Convenience helper reading `count` weight elements as `f64` from either `f16` or `f32`.
    pub fn read_weights_f64(
        &mut self,
        count: usize,
        use_f16: bool,
    ) -> Result<Vec<f64>, BinaryCodecError> {
        if use_f16 {
            self.read_f16_as_f64_vec(count)
        } else {
            self.read_f32_as_f64_vec(count)
        }
    }

    /// Convenience helper reading `count` finite weight elements as `f32` from either `f16` or `f32`.
    pub fn read_weights_f32_finite(
        &mut self,
        count: usize,
        use_f16: bool,
    ) -> Result<Vec<f32>, BinaryCodecError> {
        if use_f16 {
            self.read_f16_as_f32_vec_finite(count)
        } else {
            self.read_f32_vec_finite(count)
        }
    }
}

/// Pure-safe IEEE-754 binary16 (`f16`) to `f32` decoder (zero `unsafe`).
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        #[allow(clippy::cast_sign_loss)]
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac != 0 { 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

/// Pure-safe IEEE-754 binary16 (`f16`) to `f64` decoder (lossless widening of [`f16_to_f32`]).
#[must_use]
pub fn f16_to_f64(bits: u16) -> f64 {
    f64::from(f16_to_f32(bits))
}

#[must_use]
fn f32_to_f16_impl(value: f32, clamp_finite: bool) -> u16 {
    let bits = value.to_bits();
    #[allow(clippy::cast_possible_truncation)]
    let sign = ((bits >> 16) & 0x8000) as u16;
    #[allow(clippy::cast_possible_wrap)]
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let overflow_bits = if clamp_finite { 0x7BFF } else { 0x7C00 };
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | overflow_bits;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        #[allow(clippy::cast_sign_loss)]
        let shift = (14 - new_exp) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let half = (mant >> shift) as u16;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = u16::from(rem > halfway || (rem == halfway && (half & 1) != 0));
        return sign | (half + round);
    }
    #[allow(clippy::cast_possible_truncation)]
    let half_mant = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let combined = ((new_exp as u16) << 10) + half_mant + round;
    if combined >= 0x7C00 {
        sign | overflow_bits
    } else {
        sign | combined
    }
}

/// Pure-safe IEEE-754 `f32 -> f16` round-to-nearest-even encoder (overflow maps to `±Inf`).
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    f32_to_f16_impl(value, false)
}

/// Pure-safe IEEE-754 `f32 -> f16` round-to-nearest-even encoder clamping finite overflow to
/// `±65504.0` (`0x7BFF`) so neural weight quantization never produces `±Inf`.
#[must_use]
pub fn f32_to_f16_clamped(value: f32) -> u16 {
    f32_to_f16_impl(value, true)
}

/// Appends `vals` encoded as little-endian `f32` bytes into `out`.
pub fn append_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Appends `vals` narrowed to little-endian `f32` bytes into `out`.
pub fn append_f32_from_f64_slice(out: &mut Vec<u8>, vals: &[f64]) {
    for &v in vals {
        #[allow(clippy::cast_possible_truncation)]
        let f = v as f32;
        out.extend_from_slice(&f.to_le_bytes());
    }
}

/// Appends `vals` quantized to little-endian IEEE-754 `f16` bytes into `out`.
pub fn append_f16_from_f32_slice(out: &mut Vec<u8>, vals: &[f32], clamp_finite: bool) {
    for &v in vals {
        let bits = if clamp_finite {
            f32_to_f16_clamped(v)
        } else {
            f32_to_f16(v)
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
}

/// Appends `vals` quantized to little-endian IEEE-754 `f16` bytes into `out`.
pub fn append_f16_from_f64_slice(out: &mut Vec<u8>, vals: &[f64], clamp_finite: bool) {
    for &v in vals {
        #[allow(clippy::cast_possible_truncation)]
        let f = v as f32;
        let bits = if clamp_finite {
            f32_to_f16_clamped(f)
        } else {
            f32_to_f16(f)
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
}

/// Appends `vals` as either `f16` or `f32` little-endian weight bytes into `out`.
pub fn append_weights_from_f64_slice(
    out: &mut Vec<u8>,
    vals: &[f64],
    use_f16: bool,
    clamp_finite: bool,
) {
    if use_f16 {
        append_f16_from_f64_slice(out, vals, clamp_finite);
    } else {
        append_f32_from_f64_slice(out, vals);
    }
}

/// Appends `vals` as either `f16` or `f32` little-endian weight bytes into `out`.
pub fn append_weights_from_f32_slice(
    out: &mut Vec<u8>,
    vals: &[f32],
    use_f16: bool,
    clamp_finite: bool,
) {
    if use_f16 {
        append_f16_from_f32_slice(out, vals, clamp_finite);
    } else {
        append_f32_slice(out, vals);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_special_and_subnormal_values() {
        assert_eq!(f16_to_f32(f32_to_f16(0.0)).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f16_to_f32(f32_to_f16(-0.0)).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
        assert_eq!(f16_to_f32(f32_to_f16(-2.5)), -2.5);
        assert_eq!(f16_to_f32(f32_to_f16(65504.0)), 65504.0);
        assert!(f16_to_f32(f32_to_f16(100_000.0)).is_infinite());
        assert_eq!(f16_to_f32(f32_to_f16_clamped(100_000.0)), 65504.0);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(-100_000.0)), -65504.0);
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());

        // Smallest positive f16 subnormal: 2^-24
        let min_sub = f16_to_f32(0x0001);
        assert!((min_sub - 2.0_f32.powi(-24)).abs() < 1e-12);
        assert_eq!(f32_to_f16(min_sub), 0x0001);
    }

    #[test]
    fn envelope_roundtrip_and_error_cases() {
        let magic = b"ETEST001";
        let header = br#"{"schema_version":1}"#;
        let mut buf = Vec::new();
        write_envelope_header(&mut buf, magic, header).expect("write header");
        append_f32_from_f64_slice(&mut buf, &[1.25, -3.5]);
        append_f16_from_f64_slice(&mut buf, &[0.5, -0.25], true);

        let (hdr, mut r) = split_envelope(&buf, magic).expect("split envelope");
        assert_eq!(hdr, header);
        assert_eq!(r.read_f32_as_f64_vec(2).expect("f32"), vec![1.25, -3.5]);
        assert_eq!(r.read_f16_as_f64_vec(2).expect("f16"), vec![0.5, -0.25]);
        r.ensure_exhausted().expect("exhausted");

        assert!(matches!(
            split_envelope(b"SHORT", magic),
            Err(BinaryCodecError::InvalidMagic { .. })
        ));
        assert!(matches!(
            split_envelope(b"BADMAGIC\x00\x00\x00\x00", magic),
            Err(BinaryCodecError::InvalidMagic { .. })
        ));
        assert!(matches!(
            split_envelope(b"ETEST001\x10\x00\x00\x00abc", magic),
            Err(BinaryCodecError::TruncatedHeader { .. })
        ));
    }
}
