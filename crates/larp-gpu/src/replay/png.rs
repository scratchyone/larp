//! Reading back the pictures a replay writes (`crate::screenshot`'s
//! PNGs): 8-bit RGB or RGBA, not interlaced, for `larp replay-diff`'s
//! pixel compare (HOME-3059).

/// A decoded picture: `channels` bytes a pixel, rows top to bottom.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    pub pixels: Vec<u8>,
}

/// A picture too empty to vouch for anything: at least this share of its
/// pixels black, or its mean luminance (0..255) under [`DARK_MEAN`]. Two
/// trivial pictures being equal says nothing of the replay (the black
/// frames of cap2 to cap7 matched their black captures).
pub const ZERO_SHARE: f64 = 0.99;
pub const DARK_MEAN: f64 = 2.0;

impl Image {
    /// The share of pixels that are not black (r = g = b = 0).
    pub fn nonblack_share(&self) -> f64 {
        let n = self.width as usize * self.height as usize;
        if n == 0 {
            return 0.0;
        }
        let black = (0..n)
            .filter(|i| self.pixels[i * self.channels..i * self.channels + 3] == [0, 0, 0])
            .count();
        1.0 - black as f64 / n as f64
    }

    /// Why the picture is trivial ([`ZERO_SHARE`], [`DARK_MEAN`]), if it is.
    pub fn trivial(&self) -> Option<String> {
        let n = self.width as usize * self.height as usize;
        if n == 0 {
            return Some("no pixels".into());
        }
        let (mut zero, mut luma) = (0usize, 0f64);
        for i in 0..n {
            let at = i * self.channels;
            let [r, g, b] = [self.pixels[at], self.pixels[at + 1], self.pixels[at + 2]];
            if r == 0 && g == 0 && b == 0 {
                zero += 1;
            }
            luma += 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
        }
        let (share, mean) = (zero as f64 / n as f64, luma / n as f64);
        if share >= ZERO_SHARE {
            Some(format!("{:.2}% of its pixels black", share * 100.0))
        } else if mean < DARK_MEAN {
            Some(format!("mean luminance {mean:.2} of 255"))
        } else {
            None
        }
    }

    /// The pixel at `(x, y)` as RGB (alpha dropped).
    pub fn rgb(&self, x: u32, y: u32) -> [u8; 3] {
        let at = (y as usize * self.width as usize + x as usize) * self.channels;
        [self.pixels[at], self.pixels[at + 1], self.pixels[at + 2]]
    }
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i16::from(a) + i16::from(b) - i16::from(c);
    let (pa, pb, pc) = (
        (p - i16::from(a)).abs(),
        (p - i16::from(b)).abs(),
        (p - i16::from(c)).abs(),
    );
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Decodes a PNG of 8-bit RGB or RGBA without interlacing.
pub fn decode(png: &[u8]) -> anyhow::Result<Image> {
    use anyhow::{bail, ensure};
    ensure!(png.starts_with(b"\x89PNG\r\n\x1a\n"), "not a PNG");
    let mut at = 8;
    let mut header: Option<(u32, u32, usize)> = None;
    let mut idat = Vec::new();
    while at + 12 <= png.len() {
        let len = u32::from_be_bytes(png[at..at + 4].try_into()?) as usize;
        let kind = &png[at + 4..at + 8];
        ensure!(at + 12 + len <= png.len(), "a PNG chunk runs past the file");
        let data = &png[at + 8..at + 8 + len];
        match kind {
            b"IHDR" => {
                ensure!(len == 13, "a PNG header of {len} bytes");
                let width = u32::from_be_bytes(data[0..4].try_into()?);
                let height = u32::from_be_bytes(data[4..8].try_into()?);
                let (depth, colour, interlace) = (data[8], data[9], data[12]);
                ensure!(depth == 8, "a PNG of {depth}-bit samples (8 only)");
                ensure!(interlace == 0, "an interlaced PNG");
                let channels = match colour {
                    2 => 3,
                    6 => 4,
                    _ => bail!("a PNG of colour type {colour} (RGB or RGBA only)"),
                };
                header = Some((width, height, channels));
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    let Some((width, height, channels)) = header else {
        bail!("a PNG with no header")
    };
    let stride = width as usize * channels;
    let want = (stride + 1) * height as usize;
    let mut raw = vec![0u8; want];
    let (got, rc) = zlib_rs::decompress_slice(&mut raw, &idat, zlib_rs::InflateConfig::default());
    let got = got.len();
    ensure!(
        rc == zlib_rs::ReturnCode::Ok,
        "the PNG's data does not inflate ({rc:?})"
    );
    ensure!(got == want, "the PNG's data is {got} bytes, not {want}");
    let mut pixels = vec![0u8; stride * height as usize];
    for y in 0..height as usize {
        let filter = raw[y * (stride + 1)];
        let line = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (done, rest) = pixels.split_at_mut(y * stride);
        let up = if y == 0 {
            None
        } else {
            Some(&done[(y - 1) * stride..])
        };
        let row = &mut rest[..stride];
        for x in 0..stride {
            let a = if x >= channels { row[x - channels] } else { 0 };
            let b = up.map_or(0, |u| u[x]);
            let c = if x >= channels {
                up.map_or(0, |u| u[x - channels])
            } else {
                0
            };
            let add = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                4 => paeth(a, b, c),
                f => bail!("PNG row {y} has filter {f}"),
            };
            row[x] = line[x].wrapping_add(add);
        }
    }
    Ok(Image {
        width,
        height,
        channels,
        pixels,
    })
}

/// The blake3 of a PNG's size and RGB pixels, in hex: equal for the same
/// picture whatever its encoding.
pub fn pixels_hash(png: &[u8]) -> anyhow::Result<String> {
    let image = decode(png)?;
    let mut h = blake3::Hasher::new();
    h.update(&image.width.to_le_bytes());
    h.update(&image.height.to_le_bytes());
    for y in 0..image.height {
        for x in 0..image.width {
            h.update(&image.rgb(x, y));
        }
    }
    Ok(h.finalize().to_hex().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_screenshot_encoder_round_trips_through_every_filter() {
        // A picture whose rows make the encoder pick different filters:
        // flat, ramps across and down, and noise.
        let (w, h) = (37u32, 23u32);
        let mut rgb = Vec::new();
        let mut seed = 0x1234_5678u32;
        for y in 0..h {
            for x in 0..w {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let px = match y % 4 {
                    0 => [9, 9, 9],
                    1 => [x as u8 * 7, x as u8 * 3, 200],
                    2 => [y as u8 * 11, 50, x as u8],
                    _ => [(seed >> 24) as u8, (seed >> 16) as u8, (seed >> 8) as u8],
                };
                rgb.extend(px);
            }
        }
        let png = crate::screenshot::encode_png(w, h, &rgb);
        let image = decode(&png).unwrap();
        assert_eq!((image.width, image.height, image.channels), (w, h, 3));
        assert_eq!(image.pixels, rgb);
        assert_eq!(image.rgb(1, 1), [7, 3, 200]);
        assert_eq!(
            pixels_hash(&png).unwrap(),
            pixels_hash(&crate::screenshot::encode_png(w, h, &rgb)).unwrap()
        );
        rgb[5] ^= 1;
        assert_ne!(
            pixels_hash(&png).unwrap(),
            pixels_hash(&crate::screenshot::encode_png(w, h, &rgb)).unwrap()
        );
    }

    #[test]
    fn what_is_not_an_rgb_png_is_refused() {
        assert!(decode(b"GIF89a").is_err());
        let mut png = crate::screenshot::encode_png(2, 2, &[0; 12]);
        png[8 + 8 + 9] = 0; // colour type: greyscale
        assert!(decode(&png).is_err());
    }
}

#[cfg(test)]
mod trivial_tests {
    use super::Image;

    fn img(px: &[[u8; 3]]) -> Image {
        Image {
            width: px.len() as u32,
            height: 1,
            channels: 3,
            pixels: px.iter().flatten().copied().collect(),
        }
    }

    #[test]
    fn black_and_near_black_pictures_are_trivial_real_ones_are_not() {
        assert!(img(&[[0, 0, 0]; 100]).trivial().is_some(), "all black");
        let mut mostly = vec![[0u8, 0, 0]; 100];
        mostly[0] = [255, 255, 255];
        assert!(img(&mostly).trivial().is_some(), "99% black");
        assert!(
            img(&[[1, 1, 1]; 100]).trivial().is_some(),
            "dark: mean luminance 1"
        );
        let real: Vec<[u8; 3]> = (0..100u8).map(|i| [i, i.wrapping_mul(2), 200]).collect();
        assert!(img(&real).trivial().is_none());
    }
}
