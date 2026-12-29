//! Pure-Rust, zero-dependency ISO BMFF (`.mp4`) video muxer for royalty-free AV1 (`av01`) and
//! VP9 (`vp09`) bitstreams (`unsafe_code = "forbid"`, native desktop & `wasm32`).
//!
//! Produces fast-start (`ftyp` → `moov` → `mdat`) MP4 files with BT.709 `colr` signaling, `pasp`
//! square pixels, `stss` random-access sync sample tables, and spec-compliant `av1C` / `vpcC`
//! codec configuration boxes so exports play natively in QuickTime, Safari, Chrome, Firefox, VLC,
//! and presentation software.

/// Royalty-free video codec stored inside the `.mp4` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mp4VideoCodec {
    /// AOMedia Video 1 (`av01` + `av1C`, 8-bit 4:2:0 Main profile).
    Av1 {
        /// AV1 `seq_level_idx_0` (e.g., `8` = Level 4.0, `9` = Level 4.1, `12` = Level 5.0).
        level_idx: u8,
    },
    /// VP9 (`vp09` + `vpcC`, Profile 0, 8-bit 4:2:0 — used as `wasm32` WebCodecs fallback).
    Vp9 {
        /// VP9 level multiplied by 10 (e.g., `31` = Level 3.1, `41` = Level 4.1).
        level: u8,
    },
}

/// Video track geometry and timing metadata for [`Mp4Muxer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mp4VideoTrackConfig {
    /// Codec identifier and level metadata.
    pub codec: Mp4VideoCodec,
    /// Coded frame width in pixels (even, `16..=65535`).
    pub width: u32,
    /// Coded frame height in pixels (even, `16..=65535`).
    pub height: u32,
    /// Constant playback frame rate in frames per second (`1..=60`).
    pub fps: u16,
}

/// Recommended AV1 `seq_level_idx_0` for a given resolution and frame rate (AV1 Annex A.3).
#[must_use]
pub fn av1_level_idx_for(width: u32, height: u32, fps: u16) -> u8 {
    let pixels = u64::from(width) * u64::from(height);
    let rate = pixels * u64::from(fps.max(1));
    if pixels <= 147_456 && rate <= 4_423_680 {
        0 // 2.0
    } else if pixels <= 665_856 && rate <= 19_975_680 {
        4 // 3.0
    } else if pixels <= 1_065_024 && rate <= 31_950_720 {
        5 // 3.1
    } else if pixels <= 2_359_296 && rate <= 70_778_880 {
        8 // 4.0 (up to 1080p30)
    } else if pixels <= 2_359_296 && rate <= 141_557_760 {
        9 // 4.1 (up to 1080p60)
    } else if pixels <= 8_912_896 && rate <= 267_386_880 {
        12 // 5.0 (up to 4K30)
    } else {
        13 // 5.1 (up to 4K60)
    }
}

/// Streaming fast-start ISO BMFF `.mp4` muxer.
pub struct Mp4Muxer {
    cfg: Mp4VideoTrackConfig,
    /// Concatenated raw media samples that will become the `mdat` payload.
    mdat: Vec<u8>,
    /// Byte size of each encoded sample in presentation order.
    sample_sizes: Vec<u32>,
    /// 1-based indices of random-access keyframes (`stss`).
    sync_samples: Vec<u32>,
    /// Extracted AV1 Sequence Header OBU for `av1C.configOBUs` (populated from first keyframe).
    av1_config_obus: Vec<u8>,
}

impl Mp4Muxer {
    /// Creates a new fast-start MP4 muxer for a single video track.
    #[must_use]
    pub fn new(cfg: Mp4VideoTrackConfig) -> Self {
        Self {
            cfg,
            mdat: Vec::new(),
            sample_sizes: Vec::new(),
            sync_samples: Vec::new(),
            av1_config_obus: Vec::new(),
        }
    }

    /// Number of encoded video frames pushed so far.
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.sample_sizes.len()
    }

    /// Appends one encoded video frame sample.
    ///
    /// For AV1 tracks, Temporal Delimiter OBUs (`obu_type == 2`) are stripped per AV1-ISOBMFF
    /// §2.4 and the first Sequence Header OBU (`obu_type == 1`) is captured into `av1C.configOBUs`.
    pub fn push_sample(&mut self, raw_sample: &[u8], is_keyframe: bool) -> Result<(), String> {
        if raw_sample.is_empty() {
            return Err("Cannot mux an empty video sample.".to_string());
        }
        let sample_index_1based = u32::try_from(self.sample_sizes.len() + 1)
            .map_err(|_| "Video frame count exceeds MP4 sample table limit.".to_string())?;

        let start = self.mdat.len();
        match self.cfg.codec {
            Mp4VideoCodec::Av1 { .. } => {
                sanitize_av1_sample_into(raw_sample, &mut self.mdat, &mut self.av1_config_obus);
                if self.mdat.len() == start {
                    // Fallback if sample consisted of unrecognized framing: store verbatim.
                    self.mdat.extend_from_slice(raw_sample);
                }
            }
            Mp4VideoCodec::Vp9 { .. } => {
                self.mdat.extend_from_slice(raw_sample);
            }
        }

        let written = self.mdat.len() - start;
        let size_u32 = u32::try_from(written)
            .map_err(|_| "Single video frame exceeds 4 GiB MP4 sample limit.".to_string())?;
        self.sample_sizes.push(size_u32);
        if is_keyframe || sample_index_1based == 1 {
            self.sync_samples.push(sample_index_1based);
        }
        Ok(())
    }

    /// Finalizes the fast-start `.mp4` container (`ftyp` → `moov` → `mdat`) and returns the bytes.
    pub fn finish(self) -> Result<Vec<u8>, String> {
        if self.sample_sizes.is_empty() {
            return Err("Cannot finalize MP4 video with zero frames.".to_string());
        }

        let ftyp = build_ftyp(self.cfg.codec);
        let mdat_large = self.mdat.len() + 8 > u32::MAX as usize;
        let mdat_header_len: u64 = if mdat_large { 16 } else { 8 };

        // First pass: measure exact `moov` size using 32-bit `stco` (or 64-bit `co64` if needed).
        let probe_moov = self.build_moov(0, false)?;
        let tentative_offset = (ftyp.len() as u64) + (probe_moov.len() as u64) + mdat_header_len;
        let use_co64 = tentative_offset > u64::from(u32::MAX);
        let moov_size = if use_co64 {
            self.build_moov(0, true)?.len() as u64
        } else {
            probe_moov.len() as u64
        };
        let mdat_data_offset = (ftyp.len() as u64) + moov_size + mdat_header_len;
        let moov = self.build_moov(mdat_data_offset, use_co64)?;

        let total_len = ftyp.len() + moov.len() + (mdat_header_len as usize) + self.mdat.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&ftyp);
        out.extend_from_slice(&moov);
        if mdat_large {
            out.extend_from_slice(&1u32.to_be_bytes());
            out.extend_from_slice(b"mdat");
            let total_mdat = (self.mdat.len() as u64) + 16;
            out.extend_from_slice(&total_mdat.to_be_bytes());
        } else {
            let total_mdat = u32::try_from(self.mdat.len() + 8)
                .map_err(|_| "MP4 mdat box size overflow.".to_string())?;
            out.extend_from_slice(&total_mdat.to_be_bytes());
            out.extend_from_slice(b"mdat");
        }
        out.extend_from_slice(&self.mdat);
        Ok(out)
    }

    fn build_moov(&self, mdat_data_offset: u64, use_co64: bool) -> Result<Vec<u8>, String> {
        const SAMPLE_DELTA: u32 = 1_000;
        let fps = u32::from(self.cfg.fps.clamp(1, 60));
        let timescale = fps * SAMPLE_DELTA;
        let sample_count = u32::try_from(self.sample_sizes.len())
            .map_err(|_| "Sample count overflow.".to_string())?;
        let duration = u64::from(sample_count) * u64::from(SAMPLE_DELTA);
        let duration_u32 = u32::try_from(duration).unwrap_or(u32::MAX);

        let mvhd = build_mvhd(timescale, duration_u32);
        let tkhd = build_tkhd(duration_u32, self.cfg.width, self.cfg.height);
        let mdhd = build_mdhd(timescale, duration_u32);
        let hdlr = build_hdlr_vide();
        let vmhd = build_vmhd();
        let dinf = build_dinf();

        let stsd = self.build_stsd()?;
        let stts = build_stts(sample_count, SAMPLE_DELTA);
        let stss = build_stss(&self.sync_samples);
        let stsc = build_stsc(sample_count);
        let stsz = build_stsz(&self.sample_sizes);
        let chunk_offsets = if use_co64 {
            build_co64(mdat_data_offset)
        } else {
            let off32 = u32::try_from(mdat_data_offset)
                .map_err(|_| "MP4 chunk offset exceeds 32-bit stco.".to_string())?;
            build_stco(off32)
        };

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        if !stss.is_empty() {
            stbl_body.extend_from_slice(&stss);
        }
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&chunk_offsets);
        let stbl = wrap_box(*b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&vmhd);
        minf_body.extend_from_slice(&dinf);
        minf_body.extend_from_slice(&stbl);
        let minf = wrap_box(*b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = wrap_box(*b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        trak_body.extend_from_slice(&mdia);
        let trak = wrap_box(*b"trak", &trak_body);

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&mvhd);
        moov_body.extend_from_slice(&trak);
        Ok(wrap_box(*b"moov", &moov_body))
    }

    fn build_stsd(&self) -> Result<Vec<u8>, String> {
        let w16 = u16::try_from(self.cfg.width)
            .map_err(|_| "Video width exceeds 16-bit MP4 VisualSampleEntry.".to_string())?;
        let h16 = u16::try_from(self.cfg.height)
            .map_err(|_| "Video height exceeds 16-bit MP4 VisualSampleEntry.".to_string())?;

        let (entry_tag, codec_box) = match self.cfg.codec {
            Mp4VideoCodec::Av1 { level_idx } => {
                (*b"av01", build_av1c(level_idx, &self.av1_config_obus))
            }
            Mp4VideoCodec::Vp9 { level } => (*b"vp09", build_vpcc(level)),
        };

        let mut entry = Vec::with_capacity(128 + codec_box.len());
        entry.extend_from_slice(&[0u8; 6]); // reserved
        entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
        entry.extend_from_slice(&[0u8; 16]); // pre_defined + reserved
        entry.extend_from_slice(&w16.to_be_bytes());
        entry.extend_from_slice(&h16.to_be_bytes());
        entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi horiz
        entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi vert
        entry.extend_from_slice(&0u32.to_be_bytes()); // reserved
        entry.extend_from_slice(&1u16.to_be_bytes()); // frame_count = 1
        let mut compressor = [0u8; 32];
        let name = b"Eutactic";
        compressor[0] = name.len() as u8;
        compressor[1..=name.len()].copy_from_slice(name);
        entry.extend_from_slice(&compressor);
        entry.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
        entry.extend_from_slice(&0xFFFFu16.to_be_bytes()); // pre_defined = -1
        entry.extend_from_slice(&codec_box);
        entry.extend_from_slice(&build_colr_bt709());
        entry.extend_from_slice(&build_pasp());

        let sample_entry = wrap_box(entry_tag, &entry);
        let mut body = Vec::with_capacity(4 + sample_entry.len());
        body.extend_from_slice(&1u32.to_be_bytes()); // entry_count = 1
        body.extend_from_slice(&sample_entry);
        Ok(wrap_full_box(*b"stsd", 0, 0, &body))
    }
}

/// Walks an AV1 low-overhead OBU bitstream, strips `OBU_TEMPORAL_DELIMITER` (`obu_type == 2`),
/// captures the first `OBU_SEQUENCE_HEADER` (`obu_type == 1`) into `config_obus` if still empty,
/// and appends every remaining OBU (guaranteed `obu_has_size_field = 1`) into `dst`.
fn sanitize_av1_sample_into(src: &[u8], dst: &mut Vec<u8>, config_obus: &mut Vec<u8>) {
    let mut pos = 0usize;
    while pos < src.len() {
        let header = src[pos];
        // Forbidden bit (MSB) must be 0 in valid AV1 OBUs.
        if (header & 0x80) != 0 {
            break;
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_ext = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;

        let mut cursor = pos + 1;
        if has_ext {
            if cursor >= src.len() {
                break;
            }
            cursor += 1;
        }

        let (payload_start, payload_len, next_pos) = if has_size {
            let Some((sz, leb_len)) = read_leb128(&src[cursor..]) else {
                break;
            };
            let p_start = cursor + leb_len;
            let Some(p_end) = p_start.checked_add(sz) else {
                break;
            };
            if p_end > src.len() {
                break;
            }
            (p_start, sz, p_end)
        } else {
            let sz = src.len().saturating_sub(cursor);
            (cursor, sz, src.len())
        };

        // Per AV1-ISOBMFF §2.4, Temporal Delimiter OBUs must not appear in MP4 samples.
        if obu_type != 2 {
            let out_start = dst.len();
            if has_size {
                dst.extend_from_slice(&src[pos..next_pos]);
            } else {
                // Rewrite header with `obu_has_size_field = 1` + LEB128 payload size.
                dst.push(header | 0x02);
                if has_ext {
                    dst.push(src[pos + 1]);
                }
                write_leb128(payload_len, dst);
                dst.extend_from_slice(&src[payload_start..next_pos]);
            }
            if obu_type == 1 && config_obus.is_empty() {
                config_obus.extend_from_slice(&dst[out_start..]);
            }
        }

        pos = next_pos;
    }
}

fn read_leb128(bytes: &[u8]) -> Option<(usize, usize)> {
    let mut value: u64 = 0;
    for (i, &b) in bytes.iter().take(8).enumerate() {
        value |= u64::from(b & 0x7F) << (i * 7);
        if (b & 0x80) == 0 {
            let sz = usize::try_from(value).ok()?;
            return Some((sz, i + 1));
        }
    }
    None
}

fn write_leb128(mut value: usize, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn wrap_box(tag: [u8; 4], body: &[u8]) -> Vec<u8> {
    let size = u32::try_from(8 + body.len()).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(body);
    out
}

fn wrap_full_box(tag: [u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let size = u32::try_from(12 + body.len()).unwrap_or(u32::MAX);
    let vf = (u32::from(version) << 24) | (flags & 0x00FF_FFFF);
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(&vf.to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn build_ftyp(codec: Mp4VideoCodec) -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    body.extend_from_slice(b"isom");
    body.extend_from_slice(&512u32.to_be_bytes());
    body.extend_from_slice(b"isom");
    body.extend_from_slice(b"iso2");
    match codec {
        Mp4VideoCodec::Av1 { .. } => body.extend_from_slice(b"av01"),
        Mp4VideoCodec::Vp9 { .. } => body.extend_from_slice(b"vp09"),
    }
    body.extend_from_slice(b"mp41");
    wrap_box(*b"ftyp", &body)
}

fn build_av1c(level_idx: u8, config_obus: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + config_obus.len());
    body.push(0x81); // marker = 1, version = 1
    body.push(level_idx & 0x1F); // seq_profile = 0 (Main), seq_level_idx_0
    // tier=0 (Main), high_bitdepth=0, twelve_bit=0, monochrome=0,
    // chroma_subsampling_x=1, chroma_subsampling_y=1 (4:2:0), chroma_sample_position=0
    body.push(0x0C);
    body.push(0x00); // initial_presentation_delay_present = 0
    body.extend_from_slice(config_obus);
    wrap_box(*b"av1C", &body)
}

fn build_vpcc(level: u8) -> Vec<u8> {
    // VPCodecConfigurationRecord (version 1, flags 0):
    // profile=0, level, bitDepth=8 (4 bits) | chromaSubsampling=0 (3 bits) | fullRange=0 (1 bit),
    // BT.709 primaries/transfer/matrix = (1, 1, 1), codecIntializationDataSize = 0.
    let body = [0u8, level, 0x80, 1, 1, 1, 0, 0];
    wrap_full_box(*b"vpcC", 1, 0, &body)
}

fn build_colr_bt709() -> Vec<u8> {
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&1u16.to_be_bytes()); // BT.709 primaries
    body.extend_from_slice(&1u16.to_be_bytes()); // BT.709 transfer
    body.extend_from_slice(&1u16.to_be_bytes()); // BT.709 matrix
    body.push(0x00); // limited (TV) range
    wrap_box(*b"colr", &body)
}

fn build_pasp() -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    wrap_box(*b"pasp", &body)
}

fn build_mvhd(timescale: u32, duration: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(96);
    body.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    body.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    body.extend_from_slice(&timescale.to_be_bytes());
    body.extend_from_slice(&duration.to_be_bytes());
    body.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    body.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
    body.extend_from_slice(&[0u8; 10]); // reserved
    write_unity_matrix(&mut body);
    body.extend_from_slice(&[0u8; 24]); // pre_defined
    body.extend_from_slice(&2u32.to_be_bytes()); // next_track_id
    wrap_full_box(*b"mvhd", 0, 0, &body)
}

fn build_tkhd(duration: u32, width: u32, height: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(80);
    body.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    body.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    body.extend_from_slice(&1u32.to_be_bytes()); // track_id = 1
    body.extend_from_slice(&0u32.to_be_bytes()); // reserved
    body.extend_from_slice(&duration.to_be_bytes());
    body.extend_from_slice(&[0u8; 8]); // reserved
    body.extend_from_slice(&0u16.to_be_bytes()); // layer
    body.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
    body.extend_from_slice(&0u16.to_be_bytes()); // volume (video = 0)
    body.extend_from_slice(&0u16.to_be_bytes()); // reserved
    write_unity_matrix(&mut body);
    body.extend_from_slice(&(width << 16).to_be_bytes());
    body.extend_from_slice(&(height << 16).to_be_bytes());
    // flags: 0x000003 = track_enabled | track_in_movie
    wrap_full_box(*b"tkhd", 0, 0x0000_0003, &body)
}

fn build_mdhd(timescale: u32, duration: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(20);
    body.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    body.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    body.extend_from_slice(&timescale.to_be_bytes());
    body.extend_from_slice(&duration.to_be_bytes());
    body.extend_from_slice(&0x55C4u16.to_be_bytes()); // "und"
    body.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    wrap_full_box(*b"mdhd", 0, 0, &body)
}

fn build_hdlr_vide() -> Vec<u8> {
    let mut body = Vec::with_capacity(36);
    body.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    body.extend_from_slice(b"vide");
    body.extend_from_slice(&[0u8; 12]); // reserved
    body.extend_from_slice(b"Eutactic Video\0");
    wrap_full_box(*b"hdlr", 0, 0, &body)
}

fn build_vmhd() -> Vec<u8> {
    wrap_full_box(*b"vmhd", 0, 1, &[0u8; 8])
}

fn build_dinf() -> Vec<u8> {
    let url_box = wrap_full_box(*b"url ", 0, 1, &[]);
    let mut dref_body = Vec::with_capacity(4 + url_box.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url_box);
    let dref = wrap_full_box(*b"dref", 0, 0, &dref_body);
    wrap_box(*b"dinf", &dref)
}

fn build_stts(sample_count: u32, sample_delta: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(12);
    body.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    body.extend_from_slice(&sample_count.to_be_bytes());
    body.extend_from_slice(&sample_delta.to_be_bytes());
    wrap_full_box(*b"stts", 0, 0, &body)
}

fn build_stss(sync_samples: &[u32]) -> Vec<u8> {
    if sync_samples.is_empty() {
        return Vec::new();
    }
    let count = u32::try_from(sync_samples.len()).unwrap_or(u32::MAX);
    let mut body = Vec::with_capacity(4 + sync_samples.len() * 4);
    body.extend_from_slice(&count.to_be_bytes());
    for &idx in sync_samples {
        body.extend_from_slice(&idx.to_be_bytes());
    }
    wrap_full_box(*b"stss", 0, 0, &body)
}

fn build_stsc(sample_count: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(16);
    body.extend_from_slice(&1u32.to_be_bytes()); // entry_count = 1
    body.extend_from_slice(&1u32.to_be_bytes()); // first_chunk = 1
    body.extend_from_slice(&sample_count.to_be_bytes()); // samples_per_chunk
    body.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index = 1
    wrap_full_box(*b"stsc", 0, 0, &body)
}

fn build_stsz(sizes: &[u32]) -> Vec<u8> {
    let count = u32::try_from(sizes.len()).unwrap_or(u32::MAX);
    let mut body = Vec::with_capacity(8 + sizes.len() * 4);
    body.extend_from_slice(&0u32.to_be_bytes()); // variable sample sizes
    body.extend_from_slice(&count.to_be_bytes());
    for &sz in sizes {
        body.extend_from_slice(&sz.to_be_bytes());
    }
    wrap_full_box(*b"stsz", 0, 0, &body)
}

fn build_stco(offset: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&offset.to_be_bytes());
    wrap_full_box(*b"stco", 0, 0, &body)
}

fn build_co64(offset: u64) -> Vec<u8> {
    let mut body = Vec::with_capacity(12);
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&offset.to_be_bytes());
    wrap_full_box(*b"co64", 0, 0, &body)
}

fn write_unity_matrix(out: &mut Vec<u8>) {
    let matrix: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];
    for m in matrix {
        out.extend_from_slice(&m.to_be_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_box_offset(data: &[u8], tag: &[u8; 4]) -> Option<usize> {
        data.windows(4).position(|w| w == tag)
    }

    #[test]
    fn av1_muxer_strips_temporal_delimiter_and_populates_av1c_and_faststart_stco() {
        let mut muxer = Mp4Muxer::new(Mp4VideoTrackConfig {
            codec: Mp4VideoCodec::Av1 {
                level_idx: av1_level_idx_for(1280, 720, 24),
            },
            width: 1280,
            height: 720,
            fps: 24,
        });
        // OBU_TEMPORAL_DELIMITER (type=2, has_size=1, size=0) = [0x12, 0x00]
        // OBU_SEQUENCE_HEADER (type=1, has_size=1, size=3, payload=[1,2,3]) = [0x0A, 0x03, 1, 2, 3]
        // OBU_FRAME (type=6, has_size=1, size=4, payload=[9,8,7,6]) = [0x32, 0x04, 9, 8, 7, 6]
        let keyframe = [0x12u8, 0x00, 0x0A, 0x03, 1, 2, 3, 0x32, 0x04, 9, 8, 7, 6];
        let interframe = [0x12u8, 0x00, 0x32, 0x02, 4, 5];
        muxer.push_sample(&keyframe, true).expect("push keyframe");
        muxer
            .push_sample(&interframe, false)
            .expect("push interframe");
        let mp4 = muxer.finish().expect("finish mp4");

        // Verify top-level box order: ftyp -> moov -> mdat (fast-start)
        let ftyp_size = u32::from_be_bytes([mp4[0], mp4[1], mp4[2], mp4[3]]) as usize;
        assert_eq!(&mp4[4..8], b"ftyp");
        let moov_size = u32::from_be_bytes([
            mp4[ftyp_size],
            mp4[ftyp_size + 1],
            mp4[ftyp_size + 2],
            mp4[ftyp_size + 3],
        ]) as usize;
        assert_eq!(&mp4[ftyp_size + 4..ftyp_size + 8], b"moov");
        let mdat_off = ftyp_size + moov_size;
        let mdat_size = u32::from_be_bytes([
            mp4[mdat_off],
            mp4[mdat_off + 1],
            mp4[mdat_off + 2],
            mp4[mdat_off + 3],
        ]) as usize;
        assert_eq!(&mp4[mdat_off + 4..mdat_off + 8], b"mdat");
        assert_eq!(mdat_off + mdat_size, mp4.len());

        // Verify TD OBUs were stripped: mdat payload = 11 bytes (keyframe) + 4 bytes (interframe) = 15 bytes.
        assert_eq!(mdat_size - 8, 15);
        assert_eq!(
            &mp4[mdat_off + 8..],
            &[
                0x0A, 0x03, 1, 2, 3, 0x32, 0x04, 9, 8, 7, 6, 0x32, 0x02, 4, 5
            ]
        );

        // Verify av1C contains the extracted Sequence Header OBU [0x0A, 0x03, 1, 2, 3].
        let av1c_pos = find_box_offset(&mp4, b"av1C").expect("av1C present");
        let av1c_payload = &mp4[av1c_pos + 4..av1c_pos + 13];
        assert_eq!(av1c_payload[0], 0x81);
        assert_eq!(&av1c_payload[4..9], &[0x0A, 0x03, 1, 2, 3]);

        // Verify stco points exactly to `mdat_off + 8`.
        let stco_pos = find_box_offset(&mp4, b"stco").expect("stco present");
        let stco_val = u32::from_be_bytes([
            mp4[stco_pos + 12],
            mp4[stco_pos + 13],
            mp4[stco_pos + 14],
            mp4[stco_pos + 15],
        ]) as usize;
        assert_eq!(stco_val, mdat_off + 8);
    }

    #[test]
    fn vp9_muxer_produces_valid_faststart_mp4() {
        let mut muxer = Mp4Muxer::new(Mp4VideoTrackConfig {
            codec: Mp4VideoCodec::Vp9 { level: 31 },
            width: 640,
            height: 360,
            fps: 30,
        });
        muxer.push_sample(&[0x82, 0x49, 0x83, 0x42], true).unwrap();
        let mp4 = muxer.finish().unwrap();
        assert!(find_box_offset(&mp4, b"vp09").is_some());
        assert!(find_box_offset(&mp4, b"vpcC").is_some());
        assert!(find_box_offset(&mp4, b"colr").is_some());
    }
}
