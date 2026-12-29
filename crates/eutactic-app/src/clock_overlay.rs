//! Pure-Rust anti-aliased RGBA8 simulation clock overlay (`fs` / `ps` / `ns`) for exported
//! simulation PNG frames and lossless Animated PNG (`.apng`) clips.
//!
//! Renders a crisp optical-bench translucent pill with analytical capsule-SDF vector numerals at
//! the bottom-left corner of any RGBA8 frame (`unsafe_code = "forbid"`, zero external font
//! dependencies, `wasm32`-clean).

/// Formats an elapsed simulation time in femtoseconds into a compact tabular display string:
/// - `< 1000 fs` → `"0.00 fs"`, `"450.00 fs"`
/// - `1000 fs .. 1e6 fs` → `"1.20 ps"`, `"12.00 ps"`
/// - `>= 1e6 fs` → `"1.250 ns"`
#[must_use]
pub fn format_sim_clock(time_fs: f64) -> String {
    let t = if time_fs.is_finite() {
        time_fs.max(0.0)
    } else {
        0.0
    };
    if t < 1_000.0 {
        format!("{t:.2} fs")
    } else if t < 1_000_000.0 {
        format!("{:.2} ps", t * 1.0e-3)
    } else {
        format!("{:.3} ns", t * 1.0e-6)
    }
}

/// Stamps a crisp anti-aliased simulation clock pill (`0.00 fs` / `12.00 ps`) onto the bottom-left
/// corner of an RGBA8 image buffer in-place.
pub fn stamp_simulation_clock_rgba(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    time_fs: f64,
    dark_backdrop: bool,
) {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width < 64 || height < 48 || rgba.len() < expected {
        return;
    }

    let text = format_sim_clock(time_fs);
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }

    // Scale typography cleanly with capture height (18 px @ 720p, 24 px @ 1000p, 34 px @ 1600p).
    let glyph_h = ((height as f32) * 0.025).clamp(14.0, 42.0);
    let glyph_w = glyph_h * 0.62;
    let advance = glyph_h * 0.68;
    let stroke_r = (glyph_h * 0.072).clamp(0.95, 3.2);

    let pad_x = glyph_h * 0.65;
    let pad_y = glyph_h * 0.42;
    let dot_r = glyph_h * 0.16;
    let dot_gap = glyph_h * 0.55;

    let text_w = (chars.len() as f32) * advance - (advance - glyph_w);
    let pill_w = pad_x * 2.0 + dot_r * 2.0 + dot_gap + text_w;
    let pill_h = pad_y * 2.0 + glyph_h;
    let corner_r = (pill_h * 0.22).clamp(4.0, 12.0);

    let margin = ((height as f32) * 0.022).clamp(10.0, 36.0);
    let x0 = margin;
    let y0 = (height as f32 - margin - pill_h).max(4.0);
    let x1 = (x0 + pill_w).min(width as f32 - 4.0);
    let y1 = (y0 + pill_h).min(height as f32 - 4.0);

    let (bg_rgb, bg_a, border_rgb, border_a, ink_rgb, dot_rgb) = if dark_backdrop {
        (
            [11.0_f32, 15.0, 20.0],
            0.80_f32,
            [56.0_f32, 198.0, 212.0],
            0.42_f32,
            [236.0_f32, 242.0, 248.0],
            [56.0_f32, 198.0, 212.0],
        )
    } else {
        (
            [244.0_f32, 247.0, 250.0],
            0.88_f32,
            [10.0_f32, 115.0, 130.0],
            0.45_f32,
            [17.0_f32, 22.0, 29.0],
            [10.0_f32, 115.0, 130.0],
        )
    };

    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let hx = 0.5 * (x1 - x0);
    let hy = 0.5 * (y1 - y0);

    let px_min = (x0 - 2.0).floor().max(0.0) as u32;
    let px_max = (x1 + 2.0).ceil().min(width as f32) as u32;
    let py_min = (y0 - 2.0).floor().max(0.0) as u32;
    let py_max = (y1 + 2.0).ceil().min(height as f32) as u32;

    // 1. Rounded translucent optical-bench pill + 1px hairline rim.
    for py in py_min..py_max {
        let fy = py as f32 + 0.5;
        for px in px_min..px_max {
            let fx = px as f32 + 0.5;
            let sd = sd_rounded_box(fx - cx, fy - cy, hx, hy, corner_r);
            let fill_cov = (0.5 - sd).clamp(0.0, 1.0);
            if fill_cov > 0.0 {
                blend_pixel(rgba, width, px, py, bg_rgb, bg_a * fill_cov);
            }
            let rim_cov = (1.0 - (sd + 0.5).abs()).clamp(0.0, 1.0);
            if rim_cov > 0.0 {
                blend_pixel(rgba, width, px, py, border_rgb, border_a * rim_cov);
            }
        }
    }

    // 2. Optical Teal status indicator dot at left of pill.
    let dot_cx = x0 + pad_x + dot_r;
    let dot_cy = y0 + pad_y + glyph_h * 0.52;
    let d_min_x = (dot_cx - dot_r - 1.5).floor().max(0.0) as u32;
    let d_max_x = (dot_cx + dot_r + 1.5).ceil().min(width as f32) as u32;
    let d_min_y = (dot_cy - dot_r - 1.5).floor().max(0.0) as u32;
    let d_max_y = (dot_cy + dot_r + 1.5).ceil().min(height as f32) as u32;
    for py in d_min_y..d_max_y {
        let dy = py as f32 + 0.5 - dot_cy;
        for px in d_min_x..d_max_x {
            let dx = px as f32 + 0.5 - dot_cx;
            let cov = (dot_r + 0.5 - dx.hypot(dy)).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_pixel(rgba, width, px, py, dot_rgb, cov);
            }
        }
    }

    // 3. Anti-aliased capsule-SDF tabular glyphs.
    let text_x0 = x0 + pad_x + dot_r * 2.0 + dot_gap;
    let text_y0 = y0 + pad_y;
    for (idx, ch) in chars.iter().copied().enumerate() {
        let gx0 = text_x0 + (idx as f32) * advance;
        let segs = glyph_segments(ch);
        if segs.is_empty() && ch != '.' {
            continue;
        }
        let g_min_x = (gx0 - stroke_r - 1.5).floor().max(0.0) as u32;
        let g_max_x = (gx0 + glyph_w + stroke_r + 1.5).ceil().min(width as f32) as u32;
        let g_min_y = (text_y0 - stroke_r - 1.5).floor().max(0.0) as u32;
        let g_max_y = (text_y0 + glyph_h * 1.12 + stroke_r + 1.5)
            .ceil()
            .min(height as f32) as u32;

        for py in g_min_y..g_max_y {
            let fy = py as f32 + 0.5;
            for px in g_min_x..g_max_x {
                let fx = px as f32 + 0.5;
                let mut d = f32::INFINITY;
                if ch == '.' {
                    let dot_x = gx0 + 0.50 * glyph_w;
                    let dot_y = text_y0 + 0.85 * glyph_h;
                    d = (fx - dot_x).hypot(fy - dot_y) - stroke_r * 1.35;
                } else {
                    for &((ax, ay), (bx, by)) in segs {
                        let sd = sd_segment(
                            fx,
                            fy,
                            gx0 + ax * glyph_w,
                            text_y0 + ay * glyph_h,
                            gx0 + bx * glyph_w,
                            text_y0 + by * glyph_h,
                        ) - stroke_r;
                        d = d.min(sd);
                    }
                }
                let cov = (0.6 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    blend_pixel(rgba, width, px, py, ink_rgb, cov);
                }
            }
        }
    }
}

#[inline]
fn sd_rounded_box(px: f32, py: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = px.abs() - hx + r;
    let qy = py.abs() - hy + r;
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r
}

#[inline]
fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = bax * bax + bay * bay;
    let h = if denom > 1.0e-8 {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (pax - bax * h).hypot(pay - bay * h)
}

#[inline]
fn blend_pixel(rgba: &mut [u8], width: u32, x: u32, y: u32, rgb: [f32; 3], alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 0.0 {
        return;
    }
    let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
    let Some(dst) = rgba.get_mut(idx..idx + 4) else {
        return;
    };
    let inv = 1.0 - a;
    dst[0] = (rgb[0] * a + f32::from(dst[0]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[1] = (rgb[1] * a + f32::from(dst[1]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[2] = (rgb[2] * a + f32::from(dst[2]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[3] = 255;
}

type Seg = ((f32, f32), (f32, f32));

const GLYPH_0: &[Seg] = &[
    ((0.26, 0.12), (0.74, 0.12)),
    ((0.74, 0.12), (0.86, 0.28)),
    ((0.86, 0.28), (0.86, 0.72)),
    ((0.86, 0.72), (0.74, 0.88)),
    ((0.74, 0.88), (0.26, 0.88)),
    ((0.26, 0.88), (0.14, 0.72)),
    ((0.14, 0.72), (0.14, 0.28)),
    ((0.14, 0.28), (0.26, 0.12)),
];
const GLYPH_1: &[Seg] = &[
    ((0.30, 0.25), (0.54, 0.12)),
    ((0.54, 0.12), (0.54, 0.88)),
    ((0.26, 0.88), (0.80, 0.88)),
];
const GLYPH_2: &[Seg] = &[
    ((0.18, 0.26), (0.32, 0.12)),
    ((0.32, 0.12), (0.70, 0.12)),
    ((0.70, 0.12), (0.84, 0.26)),
    ((0.84, 0.26), (0.84, 0.39)),
    ((0.84, 0.39), (0.16, 0.88)),
    ((0.16, 0.88), (0.86, 0.88)),
];
const GLYPH_3: &[Seg] = &[
    ((0.20, 0.18), (0.36, 0.12)),
    ((0.36, 0.12), (0.72, 0.12)),
    ((0.72, 0.12), (0.84, 0.26)),
    ((0.84, 0.26), (0.72, 0.48)),
    ((0.44, 0.48), (0.72, 0.48)),
    ((0.72, 0.48), (0.86, 0.66)),
    ((0.86, 0.66), (0.74, 0.88)),
    ((0.74, 0.88), (0.34, 0.88)),
    ((0.34, 0.88), (0.18, 0.80)),
];
const GLYPH_4: &[Seg] = &[
    ((0.70, 0.88), (0.70, 0.12)),
    ((0.70, 0.12), (0.14, 0.64)),
    ((0.14, 0.64), (0.88, 0.64)),
];
const GLYPH_5: &[Seg] = &[
    ((0.82, 0.12), (0.22, 0.12)),
    ((0.22, 0.12), (0.18, 0.46)),
    ((0.18, 0.46), (0.68, 0.46)),
    ((0.68, 0.46), (0.84, 0.62)),
    ((0.84, 0.62), (0.84, 0.74)),
    ((0.84, 0.74), (0.70, 0.88)),
    ((0.70, 0.88), (0.26, 0.88)),
    ((0.26, 0.88), (0.16, 0.80)),
];
const GLYPH_6: &[Seg] = &[
    ((0.78, 0.16), (0.64, 0.12)),
    ((0.64, 0.12), (0.34, 0.12)),
    ((0.34, 0.12), (0.16, 0.34)),
    ((0.16, 0.34), (0.16, 0.74)),
    ((0.16, 0.74), (0.32, 0.88)),
    ((0.32, 0.88), (0.70, 0.88)),
    ((0.70, 0.88), (0.84, 0.72)),
    ((0.84, 0.72), (0.84, 0.58)),
    ((0.84, 0.58), (0.70, 0.46)),
    ((0.70, 0.46), (0.18, 0.46)),
];
const GLYPH_7: &[Seg] = &[((0.16, 0.12), (0.86, 0.12)), ((0.86, 0.12), (0.40, 0.88))];
const GLYPH_8: &[Seg] = &[
    ((0.28, 0.12), (0.72, 0.12)),
    ((0.72, 0.12), (0.82, 0.28)),
    ((0.82, 0.28), (0.70, 0.48)),
    ((0.70, 0.48), (0.30, 0.48)),
    ((0.30, 0.48), (0.18, 0.28)),
    ((0.18, 0.28), (0.28, 0.12)),
    ((0.70, 0.48), (0.86, 0.68)),
    ((0.86, 0.68), (0.74, 0.88)),
    ((0.74, 0.88), (0.26, 0.88)),
    ((0.26, 0.88), (0.14, 0.68)),
    ((0.14, 0.68), (0.30, 0.48)),
];
const GLYPH_9: &[Seg] = &[
    ((0.22, 0.84), (0.36, 0.88)),
    ((0.36, 0.88), (0.66, 0.88)),
    ((0.66, 0.88), (0.84, 0.66)),
    ((0.84, 0.66), (0.84, 0.26)),
    ((0.84, 0.26), (0.68, 0.12)),
    ((0.68, 0.12), (0.30, 0.12)),
    ((0.30, 0.12), (0.16, 0.28)),
    ((0.16, 0.28), (0.16, 0.42)),
    ((0.16, 0.42), (0.30, 0.54)),
    ((0.30, 0.54), (0.82, 0.54)),
];
const GLYPH_F: &[Seg] = &[
    ((0.76, 0.12), (0.52, 0.12)),
    ((0.52, 0.12), (0.40, 0.24)),
    ((0.40, 0.24), (0.40, 0.88)),
    ((0.20, 0.44), (0.70, 0.44)),
];
const GLYPH_P: &[Seg] = &[
    ((0.20, 0.36), (0.20, 1.04)),
    ((0.20, 0.44), (0.38, 0.36)),
    ((0.38, 0.36), (0.70, 0.36)),
    ((0.70, 0.36), (0.84, 0.52)),
    ((0.84, 0.52), (0.84, 0.72)),
    ((0.84, 0.72), (0.70, 0.88)),
    ((0.70, 0.88), (0.38, 0.88)),
    ((0.38, 0.88), (0.20, 0.80)),
];
const GLYPH_N: &[Seg] = &[
    ((0.20, 0.36), (0.20, 0.88)),
    ((0.20, 0.48), (0.42, 0.36)),
    ((0.42, 0.36), (0.70, 0.36)),
    ((0.70, 0.36), (0.82, 0.52)),
    ((0.82, 0.52), (0.82, 0.88)),
];
const GLYPH_S: &[Seg] = &[
    ((0.78, 0.42), (0.64, 0.36)),
    ((0.64, 0.36), (0.30, 0.36)),
    ((0.30, 0.36), (0.18, 0.48)),
    ((0.18, 0.48), (0.30, 0.58)),
    ((0.30, 0.58), (0.70, 0.64)),
    ((0.70, 0.64), (0.82, 0.76)),
    ((0.82, 0.76), (0.68, 0.88)),
    ((0.68, 0.88), (0.30, 0.88)),
    ((0.30, 0.88), (0.18, 0.82)),
];

fn glyph_segments(ch: char) -> &'static [Seg] {
    match ch {
        '0' => GLYPH_0,
        '1' => GLYPH_1,
        '2' => GLYPH_2,
        '3' => GLYPH_3,
        '4' => GLYPH_4,
        '5' => GLYPH_5,
        '6' => GLYPH_6,
        '7' => GLYPH_7,
        '8' => GLYPH_8,
        '9' => GLYPH_9,
        'f' => GLYPH_F,
        'p' => GLYPH_P,
        'n' => GLYPH_N,
        's' => GLYPH_S,
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_sim_clock_scales_cleanly_across_fs_ps_ns() {
        assert_eq!(format_sim_clock(0.0), "0.00 fs");
        assert_eq!(format_sim_clock(42.5), "42.50 fs");
        assert_eq!(format_sim_clock(999.99), "999.99 fs");
        assert_eq!(format_sim_clock(1_000.0), "1.00 ps");
        assert_eq!(format_sim_clock(12_000.0), "12.00 ps");
        assert_eq!(format_sim_clock(1_500_000.0), "1.500 ns");
        assert_eq!(format_sim_clock(-5.0), "0.00 fs");
        assert_eq!(format_sim_clock(f64::NAN), "0.00 fs");
    }

    #[test]
    fn stamp_simulation_clock_draws_visible_pill_and_glyphs_without_panicking() {
        let (w, h) = (640u32, 400u32);
        let mut dark = vec![11u8; (w * h * 4) as usize];
        for px in dark.as_chunks_mut::<4>().0 {
            px[0] = 11;
            px[1] = 15;
            px[2] = 20;
            px[3] = 255;
        }
        stamp_simulation_clock_rgba(&mut dark, w, h, 12_340.0, true);

        // Verify bright glyph pixels were stamped inside the bottom-left quadrant.
        let mut bright_pixels = 0usize;
        for y in (h - 90)..h {
            for x in 0..240 {
                let idx = ((y * w + x) * 4) as usize;
                if dark[idx] > 180 && dark[idx + 1] > 180 && dark[idx + 2] > 180 {
                    bright_pixels += 1;
                }
            }
        }
        assert!(
            bright_pixels > 80,
            "expected anti-aliased bright clock numerals in bottom-left corner, got {bright_pixels}"
        );

        // Tiny buffers must safely no-op without panic.
        let mut tiny = vec![0u8; 16 * 16 * 4];
        stamp_simulation_clock_rgba(&mut tiny, 16, 16, 0.0, false);
    }
}
