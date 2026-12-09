//! What the text is about: every ID has a learned row, and the rows of all IDs so far are added up at 3 speeds, so that an ID counts half after 24 to 700 others. To read
//! an ID costs only these 3 sums. While learning, the error of a place goes back along the same sums to all earlier IDs of the text.

use crate::plus;
use crate::traders::Shared;
use crate::math::{axpy, even, even_back, mean_square};
use crate::meaning::MEANING;
use crate::text::VOCAB;

/// After so many IDs an ID counts half.
const HALF: [f32; 3] = [24.0, 100.0, 700.0];
pub const SPEEDS: usize = HALF.len();
const W: usize = MEANING;
/// All sums of 1 place.
pub const SUMS: usize = SPEEDS * W;
/// An ID that makes up this part of all text counts half at the start.
const COMMON: f32 = 1e-3;

/// `rows`: in the order of the meanings.
pub struct Topic { pub rows: Shared<f32>, moved: Shared<f32>, fade: [f32; SPEEDS], only_plus: bool }

/// The sums of a text: as they are, and with a mean square of 1 (`even`).
#[derive(Default)]
pub struct Sums { pub now: Vec<f32>, all: Vec<f32>, pub even: Vec<f32>, inverse: Vec<f32>, g: Vec<f32>, pub g_rows: Vec<f32> }

impl Topic {
    /// Starts with the counted meanings, less their mean.
    pub fn new(meanings: &[f32], count: &[u32], place: &[u16], only_plus: bool) -> Self {
        let all: f32 = count.iter().map(|&n| n as f32).sum();
        let row = |y: usize| &meanings[y * W..(y + 1) * W];
        let mut mean = [0f32; W];
        for y in 0..VOCAB { axpy(&mut mean, count[y] as f32 / all, row(y)); }
        let mut rows = vec![0f32; VOCAB * W];
        for y in 0..VOCAB {
            let (p, weight) = (place[y] as usize, (W as f32).sqrt() * COMMON / (COMMON + count[y] as f32 / all));
            for d in 0..W { rows[p * W + d] = weight * (row(y)[d] - mean[d]); }
        }
        Topic { rows: Shared::new(rows), moved: Shared::new(vec![1e-2; VOCAB]), only_plus,
            // A sum less its 32nd, its 128th, ... is a shift and a minus.
            fade: if only_plus { [5, 7, 10].map(|k| 1.0 - (-k as f32).exp2()) } else { HALF.map(|h| (-1.0 / h).exp2()) } }
    }
    /// The sums go on with 1 ID.
    fn pass(&self, p: u16, now: &mut Vec<f32>) {
        now.resize(SUMS, 0.0);
        let v = self.rows.row(p as usize, W);
        for (sum, fade) in now.chunks_exact_mut(W).zip(self.fade) { for d in 0..W { sum[d] = sum[d] * fade + v[d]; } }
    }
    /// The sums after every ID of `ids`. `s.now`: the sums before them, and afterwards those after them.
    pub fn add(&self, ids: &[u16], s: &mut Sums) {
        s.all.clear();
        for &p in ids {
            self.pass(p, &mut s.now);
            s.all.extend_from_slice(&s.now);
        }
        s.even.resize(s.all.len(), 0.0);
        s.inverse.resize(ids.len() * SPEEDS, 0.0);
        if self.only_plus { plus::even(&s.all, W, &mut s.even, &mut s.inverse); } else { even(&s.all, W, &mut s.even, &mut s.inverse); }
    }
    /// `g`: the gradient at the even sums. Gives the gradient at the row of every ID of the text.
    pub fn back(&self, g: &[f32], s: &mut Sums) {
        let n = g.len() / SUMS;
        s.g.clear();
        s.g.resize(n * SUMS, 0.0);
        if self.only_plus { plus::even_back(W, g, &s.inverse, &mut s.g); } else { even_back(&s.even, W, g, &s.inverse, &mut s.g); }
        s.g_rows.clear();
        s.g_rows.resize(n * W, 0.0);
        let mut later = [0f32; SUMS];
        for t in (0..n).rev() {
            let to = &mut s.g_rows[t * W..(t + 1) * W];
            for ((later, g), fade) in later.chunks_exact_mut(W).zip(s.g[t * SUMS..].chunks_exact(W)).zip(self.fade) { for d in 0..W { later[d] = later[d] * fade + g[d]; to[d] += later[d]; } }
        }
    }
    pub fn learn(&self, ids: &[u16], s: &Sums, step: f32) {
        for (&p, g) in ids.iter().zip(s.g_rows.chunks_exact(W)) {
            let moved = self.moved.at(p as usize);
            *moved += mean_square(g);
            axpy(self.rows.row(p as usize, W), -step / moved.sqrt(), g);
        }
    }
}
