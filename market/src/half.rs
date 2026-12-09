//! Matrix products with numbers of 16 bits on the matrix unit of the CPU. 1 command multiplies 32 x 32 numbers and adds them up.
//! Factors and sums inside of 1 product have 16 bits, the results are added with 32 bits. A number of 16 bits ends at 65,504. A sum that gets larger is added again with 32 bits.

use std::arch::aarch64::*;
use std::arch::asm;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// How many blocks of 32 x 64 sums were too large for 16 bits so far.
pub static TOO_LARGE: AtomicUsize = AtomicUsize::new(0);

macro_rules! unit { ($op:literal, $v:expr) => { asm!(concat!(".word (0x201000 + (", $op, " << 5) + 0)"), in("x0") $v as u64, options(nostack)) } }

#[repr(align(128))]
#[derive(Clone, Copy)]
#[allow(dead_code)] // only read through pointers
struct Line([u16; 64]);

#[derive(Default)]
struct Room { a: Vec<Line>, b: Vec<Line> }
thread_local! { static ROOM: std::cell::RefCell<Room> = std::cell::RefCell::new(Room::default()); }

#[inline(always)]
unsafe fn narrow(p: *const f32) -> uint16x8_t {
    let o: uint16x8_t;
    asm!("fcvtn {o:v}.4h, {a:v}.4s", "fcvtn2 {o:v}.8h, {b:v}.4s", a = in(vreg) vld1q_f32(p), b = in(vreg) vld1q_f32(p.add(4)), o = out(vreg) o, options(pure, nomem, nostack));
    o
}

/// `k` rows with 32 numbers side by side, as they lie.
unsafe fn pack(src: *const f32, wide: usize, k: usize, dst: *mut u16) {
    for i in 0..k { for j in 0..4 { vst1q_u16(dst.add(i * 32 + j * 8), narrow(src.add(i * wide + j * 8))); } }
}
/// The same from 32 rows with `k` numbers (a multiple of 8): row and column change places.
unsafe fn pack_turned(src: *const f32, wide: usize, k: usize, dst: *mut u16) {
    for r in (0..32).step_by(8) {
        for c in (0..k).step_by(8) {
            let x: [uint16x8_t; 8] = std::array::from_fn(|i| narrow(src.add((r + i) * wide + c)));
            let t1: [uint32x4_t; 8] = std::array::from_fn(|i| { let (a, b) = (x[i & !1], x[i | 1]); vreinterpretq_u32_u16(if i & 1 == 0 { vtrn1q_u16(a, b) } else { vtrn2q_u16(a, b) }) });
            let t2: [uint64x2_t; 8] = std::array::from_fn(|i| { let (a, b) = (t1[i & !2], t1[i | 2]); vreinterpretq_u64_u32(if i & 2 == 0 { vtrn1q_u32(a, b) } else { vtrn2q_u32(a, b) }) });
            for i in 0..8 {
                let (a, b) = (t2[i & 3], t2[(i & 3) + 4]);
                vst1q_u16(dst.add((c + i) * 32 + r), vreinterpretq_u16_u64(if i < 4 { vtrn1q_u64(a, b) } else { vtrn2q_u64(a, b) }));
            }
        }
    }
}

/// 32 x 64 sums over `k` (even) products, `b` and `b2` are the left and the right 32 columns. `out`: 32 rows of 64 numbers.
unsafe fn tile(a: *const u16, b: *const u16, b2: *const u16, k: usize, out: *mut u16) {
    for i in (0..k).step_by(2) {
        let (r, x) = ((i as u64 / 2 & 3) * 2, (i as u64 / 2 & 1) * 4);
        unit!("1", a.add(i * 32) as u64 | r << 56 | 1 << 62);
        unit!("0", b.add(i * 32) as u64 | x << 56 | 1 << 62);
        unit!("0", b2.add(i * 32) as u64 | (x + 2) << 56 | 1 << 62);
        let fresh = if i == 0 { 1u64 << 27 } else { 0 };
        unit!("15", (x * 64) << 10 | r * 64 | fresh);
        unit!("15", ((x + 2) * 64) << 10 | r * 64 | 1 << 20 | fresh);
        unit!("15", ((x + 1) * 64) << 10 | (r + 1) * 64);
        unit!("15", ((x + 3) * 64) << 10 | (r + 1) * 64 | 1 << 20);
    }
    for j in (0..64u64).step_by(2) { unit!("5", out.add(j as usize * 32) as u64 | j << 56 | 1 << 62); }
}

/// Whether one of the 32 x 64 sums is infinite or no number.
unsafe fn too_large(sums: *const u16) -> bool {
    let (mut most, bits) = (vdupq_n_u16(0), vdupq_n_u16(0x7fff));
    for i in (0..32 * 64).step_by(8) { most = vmaxq_u16(most, vandq_u16(vld1q_u16(sums.add(i)), bits)); }
    vmaxvq_u16(most) >= 0x7c00
}
/// The same sums as `tile`, with 32 bits. It is slow and hardly ever needed.
#[cold]
unsafe fn tile_exact(a: *const u16, b: *const u16, b2: *const u16, k: usize, out: &mut [f32; 32 * 64]) {
    out.fill(0.0);
    let wide = |p: *const u16| -> [f32; 32] { let mut x = [0.0; 32]; for q in 0..2 { for (v, y) in widen(p.add(q * 16)).into_iter().enumerate() { vst1q_f32(x.as_mut_ptr().add(q * 16 + v * 4), y); } } x };
    for i in 0..k {
        let (a, left, right) = (wide(a.add(i * 32)), wide(b.add(i * 32)), wide(b2.add(i * 32)));
        for (r, a) in a.into_iter().enumerate() { for c in 0..32 { out[r * 64 + c] += a * left[c]; out[r * 64 + 32 + c] += a * right[c]; } }
    }
}

/// 16 numbers of 16 bits to 32 bits.
#[inline(always)]
unsafe fn widen(p: *const u16) -> [float32x4_t; 4] {
    let (l, h) = (vld1q_u16(p), vld1q_u16(p.add(8)));
    let (a, b, c, d): (float32x4_t, float32x4_t, float32x4_t, float32x4_t);
    asm!("fcvtl {a:v}.4s, {l:v}.4h", "fcvtl2 {b:v}.4s, {l:v}.8h", "fcvtl {c:v}.4s, {h:v}.4h", "fcvtl2 {d:v}.4s, {h:v}.8h", l = in(vreg) l, h = in(vreg) h, a = out(vreg) a, b = out(vreg) b, c = out(vreg) c, d = out(vreg) d, options(pure, nomem, nostack));
    [a, b, c, d]
}

/// The product of 2 packed factors. The unit is switched on before its commands and off after them.
unsafe fn run(pa: *const u16, pb: *const u16, m: usize, k: usize, n: usize, add: bool, c: *mut f32) {
    let mut sums = [Line([0; 64]); 32];
    asm!("nop", "nop", "nop", ".word (0x201000 + (17 << 5) + 0)", options(nostack));
    // At most 256 products go into 1 sum of 16 bits, then it is added with 32 bits.
    for (j, i, from) in (0..n).step_by(64).flat_map(|j| (0..m).step_by(32).flat_map(move |i| (0..k).step_by(256).map(move |from| (j, i, from)))) {
        {
            let add = add || from > 0;
            let o = from * 32;
            tile(pa.add(i * k + o), pb.add(j * k + o), pb.add((j + 32) * k + o), (k - from).min(256), sums.as_mut_ptr() as *mut u16);
            let z = sums.as_ptr() as *const u16;
            if too_large(z) {
                TOO_LARGE.fetch_add(1, Relaxed);
                let mut exact = [0f32; 32 * 64];
                tile_exact(pa.add(i * k + o), pb.add(j * k + o), pb.add((j + 32) * k + o), (k - from).min(256), &mut exact);
                for (r, x) in exact.chunks_exact(64).enumerate() { for (q, x) in x.iter().enumerate() { let o = c.add((i + r) * n + j + q); *o = if add { *o + x } else { *x }; } }
                continue;
            }
            for r in 0..32 {
                let o = c.add((i + r) * n + j);
                for q in 0..4 {
                    let x = widen(z.add(r * 64 + q * 16));
                    for (v, x) in x.into_iter().enumerate() { let o = o.add(q * 16 + v * 4); vst1q_f32(o, if add { vaddq_f32(x, vld1q_f32(o)) } else { x }); }
                }
            }
        }
    }
    asm!("nop", "nop", "nop", ".word (0x201000 + (17 << 5) + 1)", options(nostack));
}

/// c (m x n) = a (m x k) * b (k x n), or with the transposed of one; `add`: c += . m is a multiple of 32, n of 64, k of 8.
pub fn mul(a: &[f32], ta: bool, b: &[f32], tb: bool, m: usize, k: usize, n: usize, add: bool, c: &mut [f32]) {
    assert!(m % 32 == 0 && n % 64 == 0 && k % 8 == 0 && a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    ROOM.with(|room| {
        let room = &mut *room.borrow_mut();
        let zero = Line([0; 64]);
        if room.a.len() * 64 < m * k { room.a.resize(m * k / 64 + 1, zero); }
        if room.b.len() * 64 < k * n { room.b.resize(k * n / 64 + 1, zero); }
        let (pa, pb) = (room.a.as_mut_ptr() as *mut u16, room.b.as_mut_ptr() as *mut u16);
        // SAFETY: all sizes are checked above.
        unsafe {
            for i in (0..m).step_by(32) { if ta { pack(a.as_ptr().add(i), m, k, pa.add(i * k)) } else { pack_turned(a.as_ptr().add(i * k), k, k, pa.add(i * k)) } }
            for j in (0..n).step_by(32) { if tb { pack_turned(b.as_ptr().add(j * k), k, k, pb.add(j * k)) } else { pack(b.as_ptr().add(j), n, k, pb.add(j * k)) } }
            run(pa, pb, m, k, n, add, c.as_mut_ptr());
        }
    });
}

#[cfg(test)]
mod tests {
    use crate::math::{exact, noise};
    use std::time::Instant;

    #[test]
    fn same_as_exact() {
        let mut z = 5u64;
        for (m, k, n) in [(32, 8, 64), (64, 256, 128), (256, 256, 768), (256, 768, 256), (768, 256, 256)] {
            for kind in 0..4 {
                let (ta, tb, add) = (kind & 1 == 1, kind & 2 == 2, kind > 1);
                let (a, b, c) = (noise(&mut z, m * k, 1.0), noise(&mut z, k * n, 0.06), noise(&mut z, m * n, 1.0));
                let (mut x, mut y) = (c.clone(), c.clone());
                super::mul(&a, ta, &b, tb, m, k, n, add, &mut x);
                exact(&a, ta, &b, tb, m, k, n, add, &mut y);
                let size = (y.iter().map(|y| y * y).sum::<f32>() / y.len() as f32).sqrt();
                let worst = x.iter().zip(&y).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / size;
                let mean = (x.iter().zip(&y).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / y.len() as f32).sqrt() / size;
                println!("{m} x {k} x {n} kind {kind}: mean error {mean:.5}, worst {worst:.5}");
                assert!(mean < 3e-3);
                assert!(worst < 4e-2, "{m} {k} {n} kind {kind}: {worst}");
            }
        }
    }

    /// Sums over 65,504 come out right too: many places that all want the same.
    #[test]
    fn large_sums() {
        let (m, k, n) = (64, 512, 128);
        let mut z = 7u64;
        let [a, b] = [(m * k, 30.0), (k * n, 20.0)].map(|(len, mean)| noise(&mut z, len, 1.0).into_iter().map(|x| x + mean).collect::<Vec<f32>>());
        for add in [false, true] {
            let (mut x, before) = (vec![5f32; m * n], super::TOO_LARGE.load(super::Relaxed));
            let mut y = x.clone();
            super::mul(&a, false, &b, false, m, k, n, add, &mut x);
            exact(&a, false, &b, false, m, k, n, add, &mut y);
            assert!(super::TOO_LARGE.load(super::Relaxed) > before && y[0] > 2.0 * 65504.0);
            for (x, y) in x.iter().zip(&y) { assert!((x - y).abs() < 2e-3 * y, "{x} {y}"); }
        }
    }

    #[test]
    #[ignore]
    fn speed() {
        for (m, k, n) in [(256, 256, 768), (256, 512, 1536), (256, 768, 2304)] {
            for threads in [1, 8] {
                for half in [false, true] {
                    let reps = 400_000_000_000usize / (m * k * n) / 8;
                    let t = Instant::now();
                    std::thread::scope(|s| { for _ in 0..threads { s.spawn(move || {
                        let mut z = 5u64;
                        let (a, b, mut c) = (noise(&mut z, m * k, 1.0), noise(&mut z, k * n, 0.06), vec![0f32; m * n]);
                        for _ in 0..reps { if half { super::mul(&a, false, &b, false, m, k, n, false, &mut c) } else { exact(&a, false, &b, false, m, k, n, false, &mut c) } }
                        std::hint::black_box(&c);
                    }); } });
                    println!("{m} x {k} x {n}, {threads} threads, {}: {:.0} billion/s", if half { "16 bits" } else { "32 bits" }, (threads * reps * m * k * n) as f64 / t.elapsed().as_secs_f64() / 1e9);
                }
            }
        }
    }
}
