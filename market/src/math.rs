//! The arithmetic that all parts share: matrix products, small loops over vectors, and start values.

use std::sync::atomic::{AtomicBool, Ordering};

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
}
const ROW_MAJOR: i32 = 101;
fn turned(t: bool) -> i32 { if t { 112 } else { 111 } }

/// Big products use factors of 16 bits (`half.rs`).
pub static HALF: AtomicBool = AtomicBool::new(false);

/// c = a (m x k) * b (k x n). `ta`, `tb`: the matrix lies there transposed. `add`: c += .
pub fn mul(a: &[f32], ta: bool, b: &[f32], tb: bool, m: usize, k: usize, n: usize, add: bool, c: &mut [f32]) {
    let fits = m % 32 == 0 && n % 64 == 0 && k % 8 == 0 && m * n * k >= 1 << 22;
    if fits && HALF.load(Ordering::Relaxed) { return crate::half::mul(a, ta, b, tb, m, k, n, add, c); }
    exact(a, ta, b, tb, m, k, n, add, c)
}

/// The same, always with 32 bits.
pub fn exact(a: &[f32], ta: bool, b: &[f32], tb: bool, m: usize, k: usize, n: usize, add: bool, c: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    let (la, lb) = (if ta { m } else { k }, if tb { k } else { n });
    // SAFETY: the sizes are checked above.
    unsafe { cblas_sgemm(ROW_MAJOR, turned(ta), turned(tb), m as i32, n as i32, k as i32, 1.0, a.as_ptr(), la as i32, b.as_ptr(), lb as i32, add as u32 as f32, c.as_mut_ptr(), n as i32) }
}

/// The sum of the products. Reads only multiples of 16 numbers.
#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    if cfg!(test) { assert!(a.len() % 16 == 0 && a.len() == b.len(), "dot leaves out what is over a multiple of 16: {} {}", a.len(), b.len()); }
    let mut acc = [0f32; 16];
    for (ca, cb) in a.chunks_exact(16).zip(b.chunks_exact(16)) { for j in 0..16 { acc[j] = ca[j].mul_add(cb[j], acc[j]); } }
    let x: [f32; 8] = std::array::from_fn(|j| acc[j] + acc[j + 8]);
    let y: [f32; 4] = std::array::from_fn(|j| x[j] + x[j + 4]);
    (y[0] + y[2]) + (y[1] + y[3])
}

/// y += a * x
#[inline(always)]
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) { for (y, x) in y.iter_mut().zip(x) { *y = x.mul_add(a, *y); } }

/// The mean square of `x`, for the sums of squares of the rows.
#[inline(always)]
pub fn mean_square(x: &[f32]) -> f32 { dot(x, x) / x.len() as f32 }

/// e to the x, with an error of about 1e-5.
#[inline(always)]
pub fn fexp(x: f32) -> f32 {
    let t = (x * std::f32::consts::LOG2_E).clamp(-126.0, 126.0);
    let w = t.floor();
    let f = t - w;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355_8))));
    f32::from_bits(((w as i32 + 127) as u32) << 23) * p
}
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + fexp(-x)) }

/// Every row of `x` gets a mean square of 1. `inv`: what it was multiplied with, for the way back.
pub fn even(x: &[f32], w: usize, out: &mut [f32], inv: &mut [f32]) {
    for ((x, o), inv) in x.chunks_exact(w).zip(out.chunks_exact_mut(w)).zip(inv) {
        *inv = 1.0 / (dot(x, x) / w as f32 + 1e-6).sqrt();
        for d in 0..w { o[d] = x[d] * *inv; }
    }
}
/// `ga`: the gradient at the rows after `even`. Adds the gradient before it to `g`.
pub fn even_back(after: &[f32], w: usize, ga: &[f32], inv: &[f32], g: &mut [f32]) {
    for (((a, ga), g), inv) in after.chunks_exact(w).zip(ga.chunks_exact(w)).zip(g.chunks_exact_mut(w)).zip(inv) {
        let along = dot(a, ga) / w as f32;
        for d in 0..w { g[d] += (ga[d] - along * a[d]) * inv; }
    }
}

/// `out` = the 32 rows of `m` (`a.len()` numbers each, a multiple of 16) times `a`.
#[inline(always)]
pub fn times(m: &[f32], a: &[f32], out: &mut [f32; 32]) {
    use std::arch::aarch64::*;
    let w = a.len();
    assert!(m.len() == 32 * w && w % 16 == 0);
    // SAFETY: the lengths are checked above.
    unsafe {
        for i in (0..32).step_by(4) {
            let r = m.as_ptr().add(i * w);
            let mut s = [[vdupq_n_f32(0.0); 4]; 4];
            for j in (0..w).step_by(16) {
                let x: [float32x4_t; 4] = [vld1q_f32(a.as_ptr().add(j)), vld1q_f32(a.as_ptr().add(j + 4)), vld1q_f32(a.as_ptr().add(j + 8)), vld1q_f32(a.as_ptr().add(j + 12))];
                for (k, s) in s.iter_mut().enumerate() { for q in 0..4 { s[q] = vfmaq_f32(s[q], vld1q_f32(r.add(k * w + j + 4 * q)), x[q]); } }
            }
            let t: [float32x4_t; 4] = [0, 1, 2, 3].map(|k: usize| vaddq_f32(vaddq_f32(s[k][0], s[k][1]), vaddq_f32(s[k][2], s[k][3])));
            vst1q_f32(out.as_mut_ptr().add(i), vpaddq_f32(vpaddq_f32(t[0], t[1]), vpaddq_f32(t[2], t[3])));
        }
    }
}

/// Tells the cache that this row is needed soon.
#[inline(always)]
pub fn prefetch(row: &[f32]) {
    // SAFETY: only a hint to the cache, for addresses inside of the row.
    unsafe { for c in row.chunks(32) { std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) c.as_ptr(), options(nostack, readonly, preserves_flags)); } }
}

/// Evenly spread random numbers with the spread `scale`. `z` is the seed and goes on.
pub fn noise(z: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    let mut next = || {
        *z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*z >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.46 * scale
    };
    (0..n).map(|_| next()).collect()
}
