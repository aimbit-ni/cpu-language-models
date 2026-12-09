//! Products with whole numbers of 8 bits, for 1 thought at a time. A vector times a matrix reads every weight exactly 1 time, so the reading decides the time.
//! Weights with 8 bits need a quarter of it: 85 billion products/s on the M1 Max, with 32 bits 16 to 21. Only for answering, the training keeps 32 bits.

use std::arch::aarch64::*;
use std::arch::asm;

/// Outputs that are computed side by side, and the longest vector.
const SIDE: usize = 32;
const LONGEST: usize = 512;

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Line([i8; 64]);

/// `sum` += 4 times 4 products, with the 4 numbers of `x` at `lane`.
macro_rules! sdot {
    ($sum:expr, $m:expr, $x:expr, $lane:literal) => { asm!(concat!("sdot {s:v}.4s, {m:v}.16b, {x:v}.4b[", $lane, "]"), s = inout(vreg) $sum, m = in(vreg) $m, x = in(vreg) $x, options(pure, nomem, nostack)) };
}

/// `x` as whole numbers from -127 to 127, and what 1 of them is worth.
fn whole(x: &[f32], out: &mut [i8]) -> f32 {
    let (groups, rest) = x.as_chunks::<16>();
    let mut tops = [1e-30f32; 16];
    for x in groups { for (t, x) in tops.iter_mut().zip(x) { *t = if x.abs() > *t { x.abs() } else { *t }; } }
    let top = tops.iter().chain(rest).fold(0f32, |a, b| a.max(b.abs()));
    let (to, (small, small_rest)) = (127.0 / top, out[..x.len()].as_chunks_mut::<16>());
    // SAFETY: 16 numbers on both sides.
    unsafe {
        for (o, x) in small.iter_mut().zip(groups) {
            let w: [int16x4_t; 4] = std::array::from_fn(|q| vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x.as_ptr().add(q * 4)), to))));
            vst1q_s8(o.as_mut_ptr(), vcombine_s8(vmovn_s16(vcombine_s16(w[0], w[1])), vmovn_s16(vcombine_s16(w[2], w[3]))));
        }
    }
    for (o, x) in small_rest.iter_mut().zip(rest) { *o = (x * to).round_ties_even() as i8; }
    top / 127.0
}

/// A matrix with `k` inputs and `n` outputs. Every output has its own worth of 1.
pub struct Matrix { k: usize, n: usize, values: Vec<Line>, worth: Vec<f32> }

impl Matrix {
    /// `m`: a row of `n` numbers for every input.
    pub fn new(m: &[f32], k: usize, n: usize) -> Self {
        assert!(m.len() == k * n && k <= LONGEST);
        let (wide, deep) = (n.next_multiple_of(SIDE), k.next_multiple_of(16));
        let worth: Vec<f32> = (0..n).map(|j| (0..k).fold(0f32, |a, i| a.max(m[i * n + j].abs())).max(1e-30) / 127.0).collect();
        let mut values = vec![Line([0; 64]); wide * deep / 64];
        // Panels of 32 outputs; in a panel 4 inputs after each other; there the 4 weights of an output lie beside each other.
        for i in 0..k { for j in 0..n { let at = j / SIDE * SIDE * deep + i / 4 * 4 * SIDE + j % SIDE * 4 + i % 4; values[at / 64].0[at % 64] = (m[i * n + j] / worth[j]).round_ties_even() as i8; } }
        Matrix { k, n, values, worth }
    }

    /// out += x * matrix
    pub fn add(&self, x: &[f32], out: &mut [f32]) {
        assert!(x.len() == self.k && out.len() == self.n);
        let (mut small, deep) = ([0i8; LONGEST], self.k.next_multiple_of(16));
        let worth = whole(x, &mut small);
        let mut sums = [0i32; SIDE];
        for (panel, (out, scale)) in out.chunks_mut(SIDE).zip(self.worth.chunks(SIDE)).enumerate() {
            // SAFETY: `values` has SIDE * deep numbers per panel, `small` has at least `deep`.
            unsafe { Self::panel((self.values.as_ptr() as *const i8).add(panel * SIDE * deep), small.as_ptr(), deep, &mut sums); }
            for ((o, s), w) in out.iter_mut().zip(&sums).zip(scale) { *o += *s as f32 * (w * worth); }
        }
    }
    #[inline(always)]
    unsafe fn panel(m: *const i8, x: *const i8, deep: usize, out: &mut [i32; SIDE]) {
        let (mut a, mut b) = ([vdupq_n_s32(0); 8], [vdupq_n_s32(0); 8]);
        for i in (0..deep).step_by(16) {
            let (m, x) = (m.add(i * SIDE), vld1q_s8(x.add(i)));
            for q in 0..8 { sdot!(a[q], vld1q_s8(m.add(q * 16)), x, "0"); }
            for q in 0..8 { sdot!(b[q], vld1q_s8(m.add(128 + q * 16)), x, "1"); }
            for q in 0..8 { sdot!(a[q], vld1q_s8(m.add(256 + q * 16)), x, "2"); }
            for q in 0..8 { sdot!(b[q], vld1q_s8(m.add(384 + q * 16)), x, "3"); }
        }
        for q in 0..8 { vst1q_s32(out.as_mut_ptr().add(q * 4), vaddq_s32(a[q], b[q])); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{exact, noise};

    /// The error of 8 bits stays at about 1% of the size of the result, for all sizes, also those that are not a multiple of 16 or 32.
    #[test]
    fn near_the_exact_product() {
        let mut z = 3u64;
        for (k, n) in [(128, 384), (256, 384), (128, 34), (16, 16), (40, 100)] {
            let (x, m, start) = (noise(&mut z, k, 1.0), noise(&mut z, k * n, 0.1), noise(&mut z, n, 1.0));
            let (mut got, mut want) = (start.clone(), start);
            Matrix::new(&m, k, n).add(&x, &mut got);
            exact(&x, false, &m, false, 1, k, n, true, &mut want);
            near(&got, &want, 0.1 * (k as f32).sqrt());
        }
    }
    fn near(got: &[f32], want: &[f32], size: f32) {
        let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / size;
        assert!(worst < 0.03, "{worst}");
    }
}
