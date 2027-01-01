//! Pure-Rust PNG and APNG image encoders (`flate2`, `unsafe_code = "forbid"`).

/// Encodes an RGBA8 pixel buffer into a spec-compliant, DEFLATE-compressed PNG image
/// (pure Rust via `flate2`, `unsafe_code = "forbid"`).
pub fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let zlib = encode_rgba_zlib_compressed(width, height, rgba)?;

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // 8-bit depth
    ihdr[9] = 6; // RGBA color type
    write_png_chunk(&mut out, *b"IHDR", &ihdr);
    write_png_chunk(&mut out, *b"IDAT", &zlib);
    write_png_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

fn encode_rgba_zlib_compressed(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Write;

    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "Image dimensions overflow.".to_string())?;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(format!(
            "Invalid RGBA buffer length {} for {}x{} frame.",
            rgba.len(),
            width,
            height
        ));
    }
    let row_bytes = (width as usize) * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        let start = y * row_bytes;
        let row = &rgba[start..start + row_bytes];
        // Filter type 1 (Sub) compresses smooth molecular shading 10-30x better than stored blocks.
        raw.push(1u8);
        for (x, &b) in row.iter().enumerate() {
            let left = if x >= 4 { row[x - 4] } else { 0 };
            raw.push(b.wrapping_sub(left));
        }
    }
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(&raw)
        .map_err(|e| format!("PNG zlib compression failed: {e}"))?;
    enc.finish()
        .map_err(|e| format!("PNG zlib finish failed: {e}"))
}

/// Encodes a sequence of equal-sized RGBA8 frames into a lossless, DEFLATE-compressed,
/// browser- and macOS-native **Animated PNG (APNG)** (`IHDR` + `acTL` + `fcTL` + `IDAT`/`fdAT` +
/// `IEND`, `unsafe_code = "forbid"`).
pub fn encode_rgba8_apng(
    width: u32,
    height: u32,
    frames_rgba: &[Vec<u8>],
    fps: u16,
) -> Result<Vec<u8>, String> {
    if frames_rgba.is_empty() {
        return Err("Cannot encode APNG with zero frames.".to_string());
    }
    if frames_rgba.len() == 1 {
        return encode_rgba8_png(width, height, &frames_rgba[0]);
    }
    let num_frames = u32::try_from(frames_rgba.len()).unwrap_or(u32::MAX);
    let delay_num: u16 = 1;
    let delay_den: u16 = fps.clamp(1, 60);

    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    write_png_chunk(&mut out, *b"IHDR", &ihdr);

    // acTL: num_frames, num_plays (0 = infinite loop)
    let mut actl = [0u8; 8];
    actl[0..4].copy_from_slice(&num_frames.to_be_bytes());
    actl[4..8].copy_from_slice(&0u32.to_be_bytes());
    write_png_chunk(&mut out, *b"acTL", &actl);

    let mut seq_num: u32 = 0;
    for (idx, frame) in frames_rgba.iter().enumerate() {
        let zlib = encode_rgba_zlib_compressed(width, height, frame)?;
        let mut fctl = [0u8; 26];
        fctl[0..4].copy_from_slice(&seq_num.to_be_bytes());
        seq_num = seq_num.wrapping_add(1);
        fctl[4..8].copy_from_slice(&width.to_be_bytes());
        fctl[8..12].copy_from_slice(&height.to_be_bytes());
        // x_offset = 0, y_offset = 0
        fctl[20..22].copy_from_slice(&delay_num.to_be_bytes());
        fctl[22..24].copy_from_slice(&delay_den.to_be_bytes());
        fctl[24] = 0; // APNG_DISPOSE_OP_NONE
        fctl[25] = 0; // APNG_BLEND_OP_SOURCE
        write_png_chunk(&mut out, *b"fcTL", &fctl);

        if idx == 0 {
            write_png_chunk(&mut out, *b"IDAT", &zlib);
        } else {
            let mut fdat = Vec::with_capacity(4 + zlib.len());
            fdat.extend_from_slice(&seq_num.to_be_bytes());
            seq_num = seq_num.wrapping_add(1);
            fdat.extend_from_slice(&zlib);
            write_png_chunk(&mut out, *b"fdAT", &fdat);
        }
    }

    write_png_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, &chunk_type);
    crc = crc32_update(crc, data) ^ 0xFFFF_FFFF;
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}
