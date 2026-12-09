//! Steps of a matrix that are equally strong in every direction (Muon). With plain steps a few strong directions of the gradient decide everything, and the many weak ones, in
//! which the differences between similar contexts lie, hardly learn.

use std::ops::Range;
use std::sync::Mutex;
use crate::math::exact;

/// So many places of all threads together are 1 step.
const PLACES: usize = 8192;
/// The part of the direction that is kept from step to step.
const KEEP: f32 = 0.95;

/// Where a matrix lies in the dense weights.
#[derive(Clone)]
pub struct Grid { pub at: usize, pub rows: usize, pub cols: usize }
impl Grid { pub fn all(&self) -> Range<usize> { self.at..self.at + self.rows * self.cols } }

/// `sum`: the gradients of all threads since the last step, and of how many places. `direction`: what is kept from step to step. Both as long as all grids together.
pub struct EvenSteps { grids: Vec<Grid>, sum: Mutex<(Vec<f32>, usize)>, direction: Mutex<Vec<f32>> }

impl EvenSteps {
    pub fn new(grids: Vec<Grid>) -> Self {
        let n = grids.iter().map(|g| g.rows * g.cols).sum();
        EvenSteps { grids, sum: Mutex::new((vec![0.0; n], 0)), direction: Mutex::new(vec![0.0; n]) }
    }
    /// `g`: the gradient of 1 thread at all dense weights over `n` places. The part of the matrices is empty afterwards. When enough places are together, the matrices in `w` take a step.
    pub fn learn(&self, w: &mut [f32], g: &mut [f32], n: usize, step: f32) {
        let (all, places) = {
            let mut sum = self.sum.lock().unwrap();
            let mut at = 0;
            for grid in &self.grids { for (s, g) in sum.0[at..].iter_mut().zip(&mut g[grid.all()]) { *s += *g; *g = 0.0; } at += grid.rows * grid.cols; }
            sum.1 += n;
            if sum.1 < PLACES { return; }
            let empty = (vec![0.0; sum.0.len()], 0);
            std::mem::replace(&mut *sum, empty)
        };
        let mut direction = self.direction.lock().unwrap();
        let mut at = 0;
        for grid in &self.grids {
            let here = at..at + grid.rows * grid.cols;
            at = here.end;
            // A round that is not there yet.
            if all[here.clone()].iter().all(|&x| x == 0.0) { continue; }
            let mut m: Vec<f32> = all[here.clone()].iter().map(|x| x / places as f32).collect();
            for (g, d) in m.iter_mut().zip(&mut direction[here]) { *d = KEEP * *d + *g; *g += KEEP * *d; }
            straighten(&mut m, grid.rows, grid.cols);
            for (w, m) in w[grid.all()].iter_mut().zip(&m) { *w -= step * m; }
        }
    }
}

/// The matrix `m` becomes 1 whose directions all have about the strength 1.
fn straighten(m: &mut Vec<f32>, rows: usize, cols: usize) {
    let size = m.iter().map(|x| (x * x) as f64).sum::<f64>().sqrt().max(1e-12) as f32;
    m.iter_mut().for_each(|x| *x /= size);
    // With s = m m' (or m' m, the smaller one): m = (3.4445 - 4.7750 s + 2.0315 s s) m, 5 times.
    let (wide, k) = (rows <= cols, rows.min(cols));
    let (mut s, mut p, mut next) = (vec![0.0; k * k], vec![0.0; k * k], vec![0.0; rows * cols]);
    for _ in 0..5 {
        exact(m, !wide, m, wide, k, rows.max(cols), k, false, &mut s);
        exact(&s, false, &s, false, k, k, k, false, &mut p);
        for (p, s) in p.iter_mut().zip(&s) { *p = 2.0315 * *p - 4.7750 * *s; }
        for i in 0..k { p[i * k + i] += 3.4445; }
        if wide { exact(&p, false, m, false, k, k, cols, false, &mut next); } else { exact(m, false, &p, false, rows, k, k, false, &mut next); }
        std::mem::swap(m, &mut next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{dot, noise};

    /// A matrix with 1 very strong direction gets directions of about the same strength, wide or tall.
    #[test]
    fn all_directions_get_the_same_strength() {
        for (rows, cols) in [(16, 64), (64, 16)] {
            let (mut m, strong) = (noise(&mut 7, rows * cols, 0.1), noise(&mut 9, rows + cols, 1.0));
            for i in 0..rows { for j in 0..cols { m[i * cols + j] += strong[i] * strong[rows + j]; } }
            let before = m.clone();
            straighten(&mut m, rows, cols);
            // The length of a direction of the smaller side behind the matrix is its strength.
            let k = rows.min(cols);
            for z in 1..6u64 {
                let mut x = noise(&mut (z * 99), k, 1.0);
                let long = dot(&x, &x).sqrt();
                x.iter_mut().for_each(|x| *x /= long);
                let y: Vec<f32> = if rows <= cols { (0..cols).map(|j| (0..rows).map(|i| x[i] * m[i * cols + j]).sum()).collect() } else { (0..rows).map(|i| dot(&m[i * cols..(i + 1) * cols], &x)).collect() };
                let strength = dot(&y, &y).sqrt();
                assert!((0.5..1.5).contains(&strength), "{rows} x {cols}: {strength}");
            }
            assert!(dot(&m, &before) > 0.0);
        }
    }
}
