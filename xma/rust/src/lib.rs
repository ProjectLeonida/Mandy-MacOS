//! C ABI over the vendored `xma` crate for port/xma: one decoder per SHAPE XMA context, fed one 2048-byte XMA2
//! packet at a time (the engine builds a single-frame packet per frame), output as interleaved s16 into a buffer
//! owned by the caller. No allocation crosses the boundary and no panic leaves it.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

use xma::wmapro::{Codec, Config, WmaPro};
use xma::{f32_to_s16, XMA_FRAME_SAMPLES, XMA_PACKET_BYTES};

pub const GTA6RT_XMA_OK: i32 = 0;
pub const GTA6RT_XMA_INVALID_ARGUMENT: i32 = 1;
pub const GTA6RT_XMA_INVALID_FORMAT: i32 = 2;
pub const GTA6RT_XMA_OUTPUT_TOO_SMALL: i32 = 3;
pub const GTA6RT_XMA_DECODE_ERROR: i32 = 4;
pub const GTA6RT_XMA_PANIC: i32 = 5;

pub struct Gta6rtXmaDecoder {
    dec: WmaPro,
    channels: usize,
    sample_rate: u32,
}

static FAST: AtomicBool = AtomicBool::new(false);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fast_s16(v: f32) -> i16 {
    let c = (v * 32768.0).clamp(-32768.0, 32767.0);
    let t = c as i32;
    let d = c - t as f32;
    (t + (d >= 0.5) as i32 - (d <= -0.5) as i32) as i16
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn fast_s16(v: f32) -> i16 {
    f32_to_s16(v)
}

fn interleave_fast(dst: &mut [i16], frame: &[Vec<f32>]) {
    match frame {
        [m] => {
            for (o, &x) in dst.iter_mut().zip(m.iter()) {
                *o = fast_s16(x);
            }
        }
        [l, r] => {
            for ((o, &a), &b) in dst.chunks_exact_mut(2).zip(l.iter()).zip(r.iter()) {
                o[0] = fast_s16(a);
                o[1] = fast_s16(b);
            }
        }
        _ => {
            let ch = frame.len();
            for (i, o) in dst.chunks_exact_mut(ch).enumerate() {
                for c in 0..ch {
                    o[c] = fast_s16(frame[c][i]);
                }
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn gta6rt_xma_decoder_set_fast(on: i32) {
    FAST.store(on != 0, Ordering::Relaxed);
    xma::bits::set_fast_peek(on != 0);
}

fn make(sample_rate: u32, channels: usize) -> Option<WmaPro> {
    let mut dec = WmaPro::new(&Config {
        codec: Codec::Xma2,
        sample_rate,
        channels,
        block_align: XMA_PACKET_BYTES,
        decode_flags: 0x10d6,
        bits_per_sample: 16,
    })
    .ok()?;
    dec.set_skip_first_frame(false);
    Some(dec)
}

/// # Safety
/// `out` must be writable for one pointer.
#[no_mangle]
pub unsafe extern "C" fn gta6rt_xma_decoder_create(sample_rate: u32, channels: u32, out: *mut *mut Gta6rtXmaDecoder) -> i32 {
    if out.is_null() {
        return GTA6RT_XMA_INVALID_ARGUMENT;
    }
    unsafe { *out = ptr::null_mut() };
    if sample_rate == 0 || !(channels == 1 || channels == 2) {
        return GTA6RT_XMA_INVALID_FORMAT;
    }
    match catch_unwind(|| make(sample_rate, channels as usize)) {
        Ok(Some(dec)) => {
            let boxed = Box::new(Gta6rtXmaDecoder { dec, channels: channels as usize, sample_rate });
            unsafe { *out = Box::into_raw(boxed) };
            GTA6RT_XMA_OK
        }
        Ok(None) => GTA6RT_XMA_INVALID_FORMAT,
        Err(_) => GTA6RT_XMA_PANIC,
    }
}

/// # Safety
/// `decoder` is null or a live handle not in use by another call.
#[no_mangle]
pub unsafe extern "C" fn gta6rt_xma_decoder_destroy(decoder: *mut Gta6rtXmaDecoder) {
    if !decoder.is_null() {
        drop(unsafe { Box::from_raw(decoder) });
    }
}

/// Back to the state of a new decoder (no overlap, no saved bits).
/// # Safety
/// `decoder` is a live handle not in use by another call.
#[no_mangle]
pub unsafe extern "C" fn gta6rt_xma_decoder_reset(decoder: *mut Gta6rtXmaDecoder) -> i32 {
    let Some(d) = (unsafe { decoder.as_mut() }) else { return GTA6RT_XMA_INVALID_ARGUMENT };
    match catch_unwind(AssertUnwindSafe(|| make(d.sample_rate, d.channels))) {
        Ok(Some(dec)) => {
            d.dec = dec;
            GTA6RT_XMA_OK
        }
        Ok(None) => GTA6RT_XMA_INVALID_FORMAT,
        Err(_) => GTA6RT_XMA_PANIC,
    }
}

/// Decodes one 2048-byte XMA2 packet. Writes `*frames` frames of 512 interleaved s16 samples per channel into
/// `out` (capacity `out_samples` s16 values). A frame that does not fit is an error, never truncated.
/// # Safety
/// `decoder` is a live handle not in use by another call; `packet` holds 2048 readable bytes; `out` holds
/// `out_samples` writable s16; `frames` is writable.
#[no_mangle]
pub unsafe extern "C" fn gta6rt_xma_decoder_packet(
    decoder: *mut Gta6rtXmaDecoder,
    packet: *const u8,
    out: *mut i16,
    out_samples: usize,
    frames: *mut u32,
) -> i32 {
    if frames.is_null() {
        return GTA6RT_XMA_INVALID_ARGUMENT;
    }
    unsafe { *frames = 0 };
    let Some(d) = (unsafe { decoder.as_mut() }) else { return GTA6RT_XMA_INVALID_ARGUMENT };
    if packet.is_null() || (out.is_null() && out_samples != 0) {
        return GTA6RT_XMA_INVALID_ARGUMENT;
    }
    let input = unsafe { slice::from_raw_parts(packet, XMA_PACKET_BYTES) };
    unsafe { decode(d, input, out, out_samples, frames) }
}

unsafe fn decode(d: &mut Gta6rtXmaDecoder, input: &[u8], out: *mut i16, out_samples: usize, frames: *mut u32) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        d.dec.packet_done = true;
        d.dec.decode_packet(input)
    }));
    let decoded = match result {
        Ok(f) => f,
        Err(_) => return GTA6RT_XMA_PANIC,
    };
    let ch = d.channels;
    let need = decoded.len() * XMA_FRAME_SAMPLES * ch;
    if need > out_samples {
        return GTA6RT_XMA_OUTPUT_TOO_SMALL;
    }
    let dst = unsafe { slice::from_raw_parts_mut(out, out_samples) };
    let fast = FAST.load(Ordering::Relaxed);
    let mut at = 0;
    for frame in &decoded {
        if frame.len() != ch || frame.iter().any(|c| c.len() != XMA_FRAME_SAMPLES) {
            return GTA6RT_XMA_DECODE_ERROR;
        }
        if fast {
            interleave_fast(&mut dst[at..at + XMA_FRAME_SAMPLES * ch], frame);
            at += XMA_FRAME_SAMPLES * ch;
            continue;
        }
        for i in 0..XMA_FRAME_SAMPLES {
            for c in 0..ch {
                dst[at] = f32_to_s16(frame[c][i]);
                at += 1;
            }
        }
    }
    unsafe { *frames = decoded.len() as u32 };
    GTA6RT_XMA_OK
}

/// Number of f32 values in an exported state.
/// # Safety
/// `decoder` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn gta6rt_xma_decoder_state_len(decoder: *const Gta6rtXmaDecoder) -> usize {
    unsafe { decoder.as_ref() }.map_or(0, |d| d.dec.state_len())
}

/// # Safety
/// `decoder` is a live handle; `state` holds `len` writable f32.
#[no_mangle]
pub unsafe extern "C" fn gta6rt_xma_decoder_export(decoder: *const Gta6rtXmaDecoder, state: *mut f32, len: usize) -> i32 {
    let Some(d) = (unsafe { decoder.as_ref() }) else { return GTA6RT_XMA_INVALID_ARGUMENT };
    if state.is_null() {
        return GTA6RT_XMA_INVALID_ARGUMENT;
    }
    let s = unsafe { slice::from_raw_parts_mut(state, len) };
    if d.dec.export_state(s) { GTA6RT_XMA_OK } else { GTA6RT_XMA_OUTPUT_TOO_SMALL }
}

/// # Safety
/// `decoder` is a live handle not in use by another call; `state` holds `len` readable f32.
#[no_mangle]
pub unsafe extern "C" fn gta6rt_xma_decoder_import(decoder: *mut Gta6rtXmaDecoder, state: *const f32, len: usize) -> i32 {
    let Some(d) = (unsafe { decoder.as_mut() }) else { return GTA6RT_XMA_INVALID_ARGUMENT };
    if state.is_null() {
        return GTA6RT_XMA_INVALID_ARGUMENT;
    }
    let s = unsafe { slice::from_raw_parts(state, len) };
    if d.dec.import_state(s) { GTA6RT_XMA_OK } else { GTA6RT_XMA_INVALID_FORMAT }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xma::bits::Bits;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            ((z ^ (z >> 31)) >> 16) as u32
        }
    }

    #[test]
    fn fast_s16_is_round_half_away() {
        let mut r = Rng(1);
        let mut checked = 0u64;
        let mut check = |v: f32| {
            assert_eq!(fast_s16(v), f32_to_s16(v), "v = {v:e} ({:#x})", v.to_bits());
            checked += 1;
        };
        for k in -70000i32..=70000 {
            let x = k as f32 / 2.0 / 32768.0;
            for u in [x, f32::from_bits(x.to_bits().wrapping_add(1)), f32::from_bits(x.to_bits().wrapping_sub(1))] {
                check(u);
            }
        }
        for v in [0.0, -0.0, f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, 1e-45, -1e-45] {
            check(v);
        }
        for _ in 0..20_000_000 {
            check(f32::from_bits(r.next()));
            check((r.next() as f32 / 2147483648.0 - 1.0) * 1.25);
        }
        assert!(checked > 40_000_000);
    }

    #[test]
    fn peek_word_matches_peek_bytes() {
        let mut r = Rng(2);
        let mut hits = 0u64;
        for _ in 0..4000 {
            let len = 1 + (r.next() % 64) as usize;
            let buf: Vec<u8> = (0..len).map(|_| r.next() as u8).collect();
            let size = (r.next() as usize) % (len * 8 + 9);
            let mut b = Bits::new(buf, size);
            for _ in 0..400 {
                b.pos = (r.next() as usize) % (len * 8 + 40);
                let n = r.next() % 33;
                if let Some(v) = b.peek_word(n) {
                    assert_eq!(v, b.peek_bytes(n), "pos {} n {} len {} size {}", b.pos, n, len, size);
                    hits += 1;
                }
            }
        }
        assert!(hits > 100_000, "only {hits} positions took the word path");
    }
}
