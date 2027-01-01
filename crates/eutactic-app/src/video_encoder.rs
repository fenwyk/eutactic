//! Royalty-free AV1 / VP9 `.mp4` video encoding (`rav1e` pure Rust on desktop, browser WebCodecs
//! `VideoEncoder` on `wasm32`) plus BT.709 RGBA8 → YUV420p conversion (`unsafe_code = "forbid"`).

use crate::mp4_muxer::{Mp4Muxer, Mp4VideoCodec, Mp4VideoTrackConfig, av1_level_idx_for};

/// Export container/codec format selectable in the Studio Capture (`F9`) modal and CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoExportFormat {
    /// Royalty-free AV1 inside a fast-start `.mp4` container (desktop `rav1e`, web WebCodecs `av01`/`vp09`).
    Mp4Av1,
    /// Lossless DEFLATE-compressed Animated PNG (`.apng`).
    Apng,
    /// Folder of numbered lossless PNG frames (`frame_0000.png` / `sim_0000.png`).
    PngSequence,
}

impl VideoExportFormat {
    /// Ordered list for UI selectors.
    pub const ALL: [Self; 3] = [Self::Mp4Av1, Self::Apng, Self::PngSequence];

    /// Plain-language display label for UI dropdowns.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Mp4Av1 => "MP4 Video (AV1, .mp4)",
            Self::Apng => "Animated PNG (Lossless, .apng)",
            Self::PngSequence => "PNG Frame Sequence (Folder)",
        }
    }

    /// Converts a dropdown index into a [`VideoExportFormat`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Apng,
            2 => Self::PngSequence,
            _ => Self::Mp4Av1,
        }
    }

    /// Parses a CLI `--format` flag (`mp4`, `apng`, `png`).
    #[must_use]
    pub fn from_cli_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mp4" | "av1" => Some(Self::Mp4Av1),
            "apng" => Some(Self::Apng),
            "png" | "pngs" | "sequence" => Some(Self::PngSequence),
            _ => None,
        }
    }
}

/// Ensures even frame dimensions (`>= 16`) required by 4:2:0 video codecs.
#[must_use]
pub fn even_video_dimensions(width: u32, height: u32) -> (u32, u32) {
    let w = (width & !1).max(16);
    let h = (height & !1).max(16);
    (w, h)
}

/// Converts an RGBA8 frame (`src_w × src_h`) into 8-bit limited-range BT.709 planar YUV420
/// (`y_plane`, `u_plane`, `v_plane`) cropped cleanly to even `(dst_w, dst_h)`.
pub fn rgba8_to_yuv420p_bt709(
    rgba: &[u8],
    src_size: (u32, u32),
    dst_size: (u32, u32),
    y_out: &mut [u8],
    u_out: &mut [u8],
    v_out: &mut [u8],
) -> Result<(), String> {
    let sw = src_size.0 as usize;
    let sh = src_size.1 as usize;
    let dw = dst_size.0 as usize;
    let dh = dst_size.1 as usize;
    if dw == 0 || dh == 0 || !dw.is_multiple_of(2) || !dh.is_multiple_of(2) {
        return Err(format!(
            "YUV420p requires positive even dimensions, got {dw}×{dh}."
        ));
    }
    if dw > sw || dh > sh {
        return Err(format!(
            "Target video size {dw}×{dh} exceeds source RGBA buffer {sw}×{sh}."
        ));
    }
    if rgba.len() < sw.saturating_mul(sh).saturating_mul(4) {
        return Err("RGBA frame buffer is smaller than declared dimensions.".to_string());
    }
    let cw = dw / 2;
    let ch = dh / 2;
    if y_out.len() < dw * dh || u_out.len() < cw * ch || v_out.len() < cw * ch {
        return Err("YUV420p output plane buffer is too small.".to_string());
    }

    // BT.709 studio-range (limited TV: Y in [16..235], Cb/Cr in [16..240]) fixed-point Q15:
    //   Y  =  16 + ( 5987*R + 20124*G +  2028*B + 16384) >> 15
    //   Cb = 128 + (-3296*R - 11092*G + 14388*B + 16384) >> 15
    //   Cr = 128 + (14388*R - 13073*G -  1315*B + 16384) >> 15
    for y in 0..dh {
        let src_row = y * sw * 4;
        let dst_row = y * dw;
        for x in 0..dw {
            let p = src_row + x * 4;
            let r = i32::from(rgba[p]);
            let g = i32::from(rgba[p + 1]);
            let b = i32::from(rgba[p + 2]);
            let luma = 16 + ((5_987 * r + 20_124 * g + 2_028 * b + 16_384) >> 15);
            y_out[dst_row + x] = luma.clamp(16, 235) as u8;
        }
    }

    for cy in 0..ch {
        let r0 = (cy * 2) * sw * 4;
        let r1 = (cy * 2 + 1) * sw * 4;
        let c_row = cy * cw;
        for cx in 0..cw {
            let x0 = cx * 8;
            let x1 = x0 + 4;
            let r = (i32::from(rgba[r0 + x0])
                + i32::from(rgba[r0 + x1])
                + i32::from(rgba[r1 + x0])
                + i32::from(rgba[r1 + x1])
                + 2)
                >> 2;
            let g = (i32::from(rgba[r0 + x0 + 1])
                + i32::from(rgba[r0 + x1 + 1])
                + i32::from(rgba[r1 + x0 + 1])
                + i32::from(rgba[r1 + x1 + 1])
                + 2)
                >> 2;
            let b = (i32::from(rgba[r0 + x0 + 2])
                + i32::from(rgba[r0 + x1 + 2])
                + i32::from(rgba[r1 + x0 + 2])
                + i32::from(rgba[r1 + x1 + 2])
                + 2)
                >> 2;
            let cb = 128 + ((-3_296 * r - 11_092 * g + 14_388 * b + 16_384) >> 15);
            let cr = 128 + ((14_388 * r - 13_073 * g - 1_315 * b + 16_384) >> 15);
            u_out[c_row + cx] = cb.clamp(16, 240) as u8;
            v_out[c_row + cx] = cr.clamp(16, 240) as u8;
        }
    }

    Ok(())
}

/// Streaming pure-Rust desktop AV1-in-MP4 encoder backed by `rav1e` (BSD-2, royalty-free).
#[cfg(not(target_arch = "wasm32"))]
pub struct Av1Mp4Encoder {
    ctx: rav1e::Context<u8>,
    muxer: Mp4Muxer,
    width: u32,
    height: u32,
    y_scratch: Vec<u8>,
    u_scratch: Vec<u8>,
    v_scratch: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Av1Mp4Encoder {
    /// Initializes a fast, high-clarity pure-Rust AV1 encoder for `(width, height, fps)`.
    pub fn new(width: u32, height: u32, fps: u16) -> Result<Self, String> {
        use rav1e::prelude::{
            ChromaSamplePosition, ChromaSampling, ColorDescription, ColorPrimaries, Config,
            EncoderConfig, MatrixCoefficients, PixelRange, Rational, SpeedSettings,
            TransferCharacteristics, Tune,
        };

        let (w, h) = even_video_dimensions(width, height);
        let fps = fps.clamp(1, 60);
        let level_idx = av1_level_idx_for(w, h, fps);

        let mut enc = EncoderConfig::with_speed_preset(10);
        enc.width = w as usize;
        enc.height = h as usize;
        enc.bit_depth = 8;
        enc.chroma_sampling = ChromaSampling::Cs420;
        enc.chroma_sample_position = ChromaSamplePosition::Unknown;
        enc.pixel_range = PixelRange::Limited;
        enc.color_description = Some(ColorDescription {
            color_primaries: ColorPrimaries::BT709,
            transfer_characteristics: TransferCharacteristics::BT709,
            matrix_coefficients: MatrixCoefficients::BT709,
        });
        enc.time_base = Rational {
            num: 1,
            den: u64::from(fps),
        };
        enc.level_idx = Some(level_idx);
        enc.low_latency = true;
        // Crisp scientific/molecular edges without ballooning bitrate.
        enc.quantizer = 72;
        enc.min_quantizer = 48;
        enc.tune = Tune::Psychovisual;
        enc.set_key_frame_interval(12, u64::from(fps) * 2);
        // Enable 2×2 tile parallelism for fast multi-core encoding on 720p/1080p frames.
        if w >= 512 && h >= 256 {
            enc.tile_cols = 2;
            enc.tile_rows = 2;
        }
        enc.speed_settings = SpeedSettings::from_preset(10);

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);

        let cfg = Config::new().with_encoder_config(enc).with_threads(threads);
        let ctx: rav1e::Context<u8> = cfg
            .new_context()
            .map_err(|e| format!("Failed initializing AV1 video encoder: {e}"))?;

        let muxer = Mp4Muxer::new(Mp4VideoTrackConfig {
            codec: Mp4VideoCodec::Av1 { level_idx },
            width: w,
            height: h,
            fps,
        });

        let cw = (w as usize) / 2;
        let ch = (h as usize) / 2;
        Ok(Self {
            ctx,
            muxer,
            width: w,
            height: h,
            y_scratch: vec![0u8; (w as usize) * (h as usize)],
            u_scratch: vec![0u8; cw * ch],
            v_scratch: vec![0u8; cw * ch],
        })
    }

    /// Encoded video width/height (guaranteed even).
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Encodes one RGBA8 frame (`src_w × src_h`) and drains any ready AV1 packets straight into the MP4 muxer.
    pub fn push_rgba_frame(&mut self, rgba: &[u8], src_w: u32, src_h: u32) -> Result<(), String> {
        rgba8_to_yuv420p_bt709(
            rgba,
            (src_w, src_h),
            (self.width, self.height),
            &mut self.y_scratch,
            &mut self.u_scratch,
            &mut self.v_scratch,
        )?;

        let mut frame = self.ctx.new_frame();
        frame.planes[0].copy_from_raw_u8(&self.y_scratch, self.width as usize, 1);
        frame.planes[1].copy_from_raw_u8(&self.u_scratch, (self.width as usize) / 2, 1);
        frame.planes[2].copy_from_raw_u8(&self.v_scratch, (self.width as usize) / 2, 1);

        loop {
            match self.ctx.send_frame(frame) {
                Ok(()) => break,
                Err(rav1e::prelude::EncoderStatus::EnoughData) => {
                    self.drain_ready_packets()?;
                    // Rebuild frame only if encoder buffer was full; practically unreachable in low_latency mode.
                    frame = self.ctx.new_frame();
                    frame.planes[0].copy_from_raw_u8(&self.y_scratch, self.width as usize, 1);
                    frame.planes[1].copy_from_raw_u8(&self.u_scratch, (self.width as usize) / 2, 1);
                    frame.planes[2].copy_from_raw_u8(&self.v_scratch, (self.width as usize) / 2, 1);
                }
                Err(status) => {
                    return Err(format!(
                        "AV1 encoder rejected frame ({}).",
                        describe_rav1e_status(status)
                    ));
                }
            }
        }
        self.drain_ready_packets()
    }

    /// Flushes remaining frames from `rav1e` and returns the finalized fast-start `.mp4` bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        self.ctx.flush();
        loop {
            match self.ctx.receive_packet() {
                Ok(pkt) => {
                    let is_key = pkt.frame_type == rav1e::prelude::FrameType::KEY;
                    self.muxer.push_sample(&pkt.data, is_key)?;
                }
                Err(rav1e::prelude::EncoderStatus::Encoded) => {}
                Err(rav1e::prelude::EncoderStatus::LimitReached) => break,
                Err(rav1e::prelude::EncoderStatus::NeedMoreData) => break,
                Err(status) => {
                    return Err(format!(
                        "AV1 encoder flush failed ({}).",
                        describe_rav1e_status(status)
                    ));
                }
            }
        }
        self.muxer.finish()
    }

    fn drain_ready_packets(&mut self) -> Result<(), String> {
        loop {
            match self.ctx.receive_packet() {
                Ok(pkt) => {
                    let is_key = pkt.frame_type == rav1e::prelude::FrameType::KEY;
                    self.muxer.push_sample(&pkt.data, is_key)?;
                }
                Err(rav1e::prelude::EncoderStatus::Encoded) => {}
                Err(
                    rav1e::prelude::EncoderStatus::NeedMoreData
                    | rav1e::prelude::EncoderStatus::LimitReached,
                ) => break,
                Err(status) => {
                    return Err(format!(
                        "AV1 encoder packet error ({}).",
                        describe_rav1e_status(status)
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn describe_rav1e_status(status: rav1e::prelude::EncoderStatus) -> &'static str {
    match status {
        rav1e::prelude::EncoderStatus::NeedMoreData => "more input frames needed",
        rav1e::prelude::EncoderStatus::EnoughData => "encoder input buffer full",
        rav1e::prelude::EncoderStatus::LimitReached => "frame limit reached",
        rav1e::prelude::EncoderStatus::Encoded => "frame encoded without packet",
        rav1e::prelude::EncoderStatus::Failure => "internal encoder failure",
        rav1e::prelude::EncoderStatus::NotReady => "encoder not ready",
    }
}

/// Browser-native WebCodecs `VideoEncoder` (`av01` with `vp09` fallback) muxed via [`Mp4Muxer`].
#[cfg(target_arch = "wasm32")]
pub struct WebCodecsMp4Encoder {
    encoder: js_sys::Object,
    samples: std::rc::Rc<std::cell::RefCell<Vec<(Vec<u8>, bool)>>>,
    encode_err: std::rc::Rc<std::cell::RefCell<Option<String>>>,
    _output_cb: wasm_bindgen::closure::Closure<dyn FnMut(wasm_bindgen::JsValue)>,
    _error_cb: wasm_bindgen::closure::Closure<dyn FnMut(wasm_bindgen::JsValue)>,
    codec: Mp4VideoCodec,
    width: u32,
    height: u32,
    fps: u16,
    frame_index: u64,
}

#[cfg(target_arch = "wasm32")]
impl WebCodecsMp4Encoder {
    /// Probes browser WebCodecs for royalty-free AV1 (`av01`) first, then VP9 (`vp09`).
    /// Returns `Ok(None)` if the browser does not expose WebCodecs video encoding (caller falls back to APNG).
    pub async fn try_new(width: u32, height: u32, fps: u16) -> Result<Option<Self>, String> {
        use wasm_bindgen::JsCast;
        use wasm_bindgen::JsValue;
        use wasm_bindgen::closure::Closure;
        use wasm_bindgen_futures::JsFuture;

        let global = js_sys::global();
        let encoder_ctor = js_sys::Reflect::get(&global, &JsValue::from_str("VideoEncoder"))
            .unwrap_or(JsValue::UNDEFINED);
        let vf_ctor = js_sys::Reflect::get(&global, &JsValue::from_str("VideoFrame"))
            .unwrap_or(JsValue::UNDEFINED);
        if encoder_ctor.is_undefined() || vf_ctor.is_undefined() {
            return Ok(None);
        }

        let (w, h) = even_video_dimensions(width, height);
        let fps = fps.clamp(1, 60);
        let av1_level = av1_level_idx_for(w, h, fps);
        let av1_codec_str = format!("av01.0.{av1_level:02}M.08");
        let vp9_level: u8 = if w * h > 921_600 { 41 } else { 31 };
        let vp9_codec_str = format!("vp09.00.{vp9_level:02}.08");
        let bitrate =
            (u64::from(w) * u64::from(h) * u64::from(fps) / 8).clamp(1_500_000, 12_000_000);

        let candidates = [
            (
                av1_codec_str,
                Mp4VideoCodec::Av1 {
                    level_idx: av1_level,
                },
            ),
            (vp9_codec_str, Mp4VideoCodec::Vp9 { level: vp9_level }),
        ];

        let mut chosen: Option<(js_sys::Object, Mp4VideoCodec)> = None;
        let is_supported_fn =
            js_sys::Reflect::get(&encoder_ctor, &JsValue::from_str("isConfigSupported"))
                .ok()
                .and_then(|v| v.dyn_into::<js_sys::Function>().ok());

        for (codec_str, mp4_codec) in candidates {
            let cfg = js_sys::Object::new();
            let _ = js_sys::Reflect::set(
                &cfg,
                &JsValue::from_str("codec"),
                &JsValue::from_str(&codec_str),
            );
            let _ = js_sys::Reflect::set(
                &cfg,
                &JsValue::from_str("width"),
                &JsValue::from_f64(f64::from(w)),
            );
            let _ = js_sys::Reflect::set(
                &cfg,
                &JsValue::from_str("height"),
                &JsValue::from_f64(f64::from(h)),
            );
            let _ = js_sys::Reflect::set(
                &cfg,
                &JsValue::from_str("framerate"),
                &JsValue::from_f64(f64::from(fps)),
            );
            let _ = js_sys::Reflect::set(
                &cfg,
                &JsValue::from_str("bitrate"),
                &JsValue::from_f64(bitrate as f64),
            );
            if let Some(ref check_fn) = is_supported_fn {
                if let Ok(promise_val) = check_fn.call1(&encoder_ctor, &cfg)
                    && let Ok(promise) = promise_val.dyn_into::<js_sys::Promise>()
                    && let Ok(res) = JsFuture::from(promise).await
                    && js_sys::Reflect::get(&res, &JsValue::from_str("supported"))
                        .ok()
                        .and_then(|v| v.as_bool())
                        == Some(true)
                {
                    chosen = Some((cfg, mp4_codec));
                    break;
                }
            }
        }

        let Some((cfg_obj, codec)) = chosen else {
            return Ok(None);
        };

        let samples: std::rc::Rc<std::cell::RefCell<Vec<(Vec<u8>, bool)>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let encode_err: std::rc::Rc<std::cell::RefCell<Option<String>>> =
            std::rc::Rc::new(std::cell::RefCell::new(None));

        let samples_cb = std::rc::Rc::clone(&samples);
        let output_cb = Closure::<dyn FnMut(JsValue)>::new(move |chunk: JsValue| {
            let byte_len = js_sys::Reflect::get(&chunk, &JsValue::from_str("byteLength"))
                .ok()
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as u32;
            let is_key = js_sys::Reflect::get(&chunk, &JsValue::from_str("type"))
                .ok()
                .and_then(|v| v.as_string())
                .is_some_and(|t| t == "key");
            if byte_len > 0
                && let Ok(copy_to) = js_sys::Reflect::get(&chunk, &JsValue::from_str("copyTo"))
                && let Ok(copy_fn) = copy_to.dyn_into::<js_sys::Function>()
            {
                let buf = js_sys::Uint8Array::new_with_length(byte_len);
                if copy_fn.call1(&chunk, &buf).is_ok() {
                    samples_cb.borrow_mut().push((buf.to_vec(), is_key));
                }
            }
        });

        let err_cb_slot = std::rc::Rc::clone(&encode_err);
        let error_cb = Closure::<dyn FnMut(JsValue)>::new(move |err: JsValue| {
            let msg = err
                .as_string()
                .or_else(|| {
                    js_sys::Reflect::get(&err, &JsValue::from_str("message"))
                        .ok()
                        .and_then(|v| v.as_string())
                })
                .unwrap_or_else(|| "Browser WebCodecs video encoder error.".to_string());
            *err_cb_slot.borrow_mut() = Some(msg);
        });

        let init = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&init, &JsValue::from_str("output"), output_cb.as_ref());
        let _ = js_sys::Reflect::set(&init, &JsValue::from_str("error"), error_cb.as_ref());

        let ctor_fn: js_sys::Function = encoder_ctor
            .dyn_into()
            .map_err(|_| "VideoEncoder constructor is not callable.".to_string())?;
        let args = js_sys::Array::of1(&init);
        let encoder: js_sys::Object = js_sys::Reflect::construct(&ctor_fn, &args)
            .map_err(|_| "Failed constructing browser VideoEncoder.".to_string())?
            .dyn_into()
            .map_err(|_| "Unexpected VideoEncoder object.".to_string())?;

        let configure_fn: js_sys::Function =
            js_sys::Reflect::get(&encoder, &JsValue::from_str("configure"))
                .map_err(|_| "VideoEncoder.configure unavailable.".to_string())?
                .dyn_into()
                .map_err(|_| "VideoEncoder.configure is not callable.".to_string())?;
        configure_fn
            .call1(&encoder, &cfg_obj)
            .map_err(|_| "VideoEncoder.configure failed.".to_string())?;

        Ok(Some(Self {
            encoder,
            samples,
            encode_err,
            _output_cb: output_cb,
            _error_cb: error_cb,
            codec,
            width: w,
            height: h,
            fps,
            frame_index: 0,
        }))
    }

    /// Submits one RGBA8 frame to browser WebCodecs `VideoEncoder`.
    pub fn push_rgba_frame(&mut self, rgba: &[u8], src_w: u32, src_h: u32) -> Result<(), String> {
        use wasm_bindgen::JsCast;
        use wasm_bindgen::JsValue;

        if let Some(err) = self.encode_err.borrow().as_ref() {
            return Err(err.clone());
        }

        // Crop to even dimensions if the viewport had odd width/height.
        let cropped: std::borrow::Cow<'_, [u8]> = if src_w == self.width && src_h == self.height {
            std::borrow::Cow::Borrowed(rgba)
        } else {
            let sw = src_w as usize;
            let dw = self.width as usize;
            let dh = self.height as usize;
            let mut buf = Vec::with_capacity(dw * dh * 4);
            for y in 0..dh {
                let row = y * sw * 4;
                buf.extend_from_slice(&rgba[row..row + dw * 4]);
            }
            std::borrow::Cow::Owned(buf)
        };

        let global = js_sys::global();
        let vf_ctor: js_sys::Function =
            js_sys::Reflect::get(&global, &JsValue::from_str("VideoFrame"))
                .map_err(|_| "VideoFrame unavailable.".to_string())?
                .dyn_into()
                .map_err(|_| "VideoFrame constructor is not callable.".to_string())?;

        let u8arr = js_sys::Uint8Array::from(cropped.as_ref());
        let ts_us = (self.frame_index * 1_000_000) / u64::from(self.fps.max(1));
        let dur_us = 1_000_000 / u64::from(self.fps.max(1));

        let init = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &init,
            &JsValue::from_str("format"),
            &JsValue::from_str("RGBA"),
        );
        let _ = js_sys::Reflect::set(
            &init,
            &JsValue::from_str("codedWidth"),
            &JsValue::from_f64(f64::from(self.width)),
        );
        let _ = js_sys::Reflect::set(
            &init,
            &JsValue::from_str("codedHeight"),
            &JsValue::from_f64(f64::from(self.height)),
        );
        let _ = js_sys::Reflect::set(
            &init,
            &JsValue::from_str("timestamp"),
            &JsValue::from_f64(ts_us as f64),
        );
        let _ = js_sys::Reflect::set(
            &init,
            &JsValue::from_str("duration"),
            &JsValue::from_f64(dur_us as f64),
        );

        let vf_args = js_sys::Array::of2(&u8arr, &init);
        let vf = js_sys::Reflect::construct(&vf_ctor, &vf_args)
            .map_err(|_| "Failed creating browser VideoFrame.".to_string())?;

        let encode_fn: js_sys::Function =
            js_sys::Reflect::get(&self.encoder, &JsValue::from_str("encode"))
                .map_err(|_| "VideoEncoder.encode unavailable.".to_string())?
                .dyn_into()
                .map_err(|_| "VideoEncoder.encode is not callable.".to_string())?;
        let enc_opts = js_sys::Object::new();
        let is_key = self.frame_index == 0 || self.frame_index % (u64::from(self.fps) * 2) == 0;
        let _ = js_sys::Reflect::set(
            &enc_opts,
            &JsValue::from_str("keyFrame"),
            &JsValue::from_bool(is_key),
        );
        let enc_res = encode_fn.call2(&self.encoder, &vf, &enc_opts);

        if let Ok(close_val) = js_sys::Reflect::get(&vf, &JsValue::from_str("close"))
            && let Ok(close_fn) = close_val.dyn_into::<js_sys::Function>()
        {
            let _ = close_fn.call0(&vf);
        }
        enc_res.map_err(|_| "VideoEncoder.encode failed.".to_string())?;
        self.frame_index += 1;
        Ok(())
    }

    /// Flushes browser WebCodecs and muxes all encoded chunks into a fast-start `.mp4` byte buffer.
    pub async fn finish(self) -> Result<Vec<u8>, String> {
        use wasm_bindgen::JsCast;
        use wasm_bindgen::JsValue;
        use wasm_bindgen_futures::JsFuture;

        let flush_fn: js_sys::Function =
            js_sys::Reflect::get(&self.encoder, &JsValue::from_str("flush"))
                .map_err(|_| "VideoEncoder.flush unavailable.".to_string())?
                .dyn_into()
                .map_err(|_| "VideoEncoder.flush is not callable.".to_string())?;
        let promise: js_sys::Promise = flush_fn
            .call0(&self.encoder)
            .map_err(|_| "VideoEncoder.flush failed.".to_string())?
            .dyn_into()
            .map_err(|_| "VideoEncoder.flush did not return a Promise.".to_string())?;
        JsFuture::from(promise)
            .await
            .map_err(|_| "Browser WebCodecs flush failed.".to_string())?;

        if let Ok(close_val) = js_sys::Reflect::get(&self.encoder, &JsValue::from_str("close"))
            && let Ok(close_fn) = close_val.dyn_into::<js_sys::Function>()
        {
            let _ = close_fn.call0(&self.encoder);
        }
        if let Some(err) = self.encode_err.borrow().as_ref() {
            return Err(err.clone());
        }

        let mut muxer = Mp4Muxer::new(Mp4VideoTrackConfig {
            codec: self.codec,
            width: self.width,
            height: self.height,
            fps: self.fps,
        });
        for (data, is_key) in self.samples.borrow().iter() {
            muxer.push_sample(data, *is_key)?;
        }
        muxer.finish()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn rav1e_av1_mp4_encoder_produces_valid_faststart_mp4() {
        let w = 160u32;
        let h = 90u32;
        let mut enc = Av1Mp4Encoder::new(w, h, 24).expect("init rav1e AV1 encoder");
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for f in 0..6u32 {
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    rgba[idx] = ((x + f * 12) % 256) as u8;
                    rgba[idx + 1] = ((y * 2) % 256) as u8;
                    rgba[idx + 2] = 180;
                    rgba[idx + 3] = 255;
                }
            }
            enc.push_rgba_frame(&rgba, w, h).expect("encode AV1 frame");
        }
        let mp4 = enc.finish().expect("finalize AV1 MP4");
        assert!(mp4.len() > 256, "expected non-trivial AV1 MP4 payload");
        assert_eq!(&mp4[4..8], b"ftyp");
        assert!(mp4.windows(4).any(|w| w == b"av01"));
        assert!(mp4.windows(4).any(|w| w == b"av1C"));
        assert!(mp4.windows(4).any(|w| w == b"colr"));
        assert!(mp4.windows(4).any(|w| w == b"mdat"));
    }

    #[test]
    fn bt709_conversion_maps_black_and_white_to_studio_range() {
        let black = [0u8, 0, 0, 255].repeat(4);
        let mut y = [0u8; 4];
        let mut u = [0u8; 1];
        let mut v = [0u8; 1];
        rgba8_to_yuv420p_bt709(&black, (2, 2), (2, 2), &mut y, &mut u, &mut v).unwrap();
        assert_eq!(y, [16, 16, 16, 16]);
        assert_eq!(u, [128]);
        assert_eq!(v, [128]);

        let white = [255u8, 255, 255, 255].repeat(4);
        rgba8_to_yuv420p_bt709(&white, (2, 2), (2, 2), &mut y, &mut u, &mut v).unwrap();
        assert_eq!(y, [235, 235, 235, 235]);
        assert_eq!(u, [128]);
        assert_eq!(v, [128]);
    }
}
