//! Only + and -: what stands in the place of products of vectors (`PLUS=1`). A weight is +1, 0 or -1, and 1 power of 2 (a shift) belongs to each matrix or row. Behind
//! every such weight stands a number with 32 bits that learns in small steps and decides which of the 3 it is. That one is not needed for an answer.

/// The power of 2 that is nearest to `x`.
#[inline(always)]
fn shift(x: f32) -> f32 { x.log2().round().exp2() }

/// `out` = `w` with +1, 0 and -1, times a power of 2. What is smaller than half of the mean size is 0.
pub fn signs(w: &[f32], out: &mut [f32]) {
    let mean = w.iter().map(|x| x.abs()).sum::<f32>() / w.len() as f32;
    if mean < 1e-9 { out.fill(0.0); return; }
    let (one, least) = (shift(1.25 * mean), 0.5 * mean);
    for (o, &x) in out.iter_mut().zip(w) { *o = if x > least { one } else if x < -least { -one } else { 0.0 }; }
}

/// A number goes round like the hand of a clock: up to 1, back down to -1 and up again, with a period of 4. It needs only a modulo and a minus.
#[inline(always)]
pub fn wrap(x: f32) -> f32 { let r = x - 4.0 * (0.25 * x).round_ties_even(); if r > 1.0 { 2.0 - r } else if r < -1.0 { -2.0 - r } else { r } }
/// Its slope: up or down.
#[inline(always)]
pub fn wrap_slope(x: f32) -> f32 { let r = x - 4.0 * (0.25 * x).round_ties_even(); if r.abs() > 1.0 { -1.0 } else { 1.0 } }

/// Every row of `x` gets a mean size of about 1, by a shift. `inv`: the shift, for the way back.
pub fn even(x: &[f32], w: usize, out: &mut [f32], inv: &mut [f32]) {
    for ((x, o), inv) in x.chunks_exact(w).zip(out.chunks_exact_mut(w)).zip(inv) {
        *inv = shift(0.8 / (x.iter().map(|x| x.abs()).sum::<f32>() / w as f32 + 1e-3));
        for d in 0..w { o[d] = x[d] * *inv; }
    }
}
/// The shift counts as given.
pub fn even_back(w: usize, ga: &[f32], inv: &[f32], g: &mut [f32]) { for ((ga, g), inv) in ga.chunks_exact(w).zip(g.chunks_exact_mut(w)).zip(inv) { for d in 0..w { g[d] += ga[d] * inv; } } }
