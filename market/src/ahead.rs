//! Aims further ahead than 1 word. From what the market holds at a place it also has to tell what the next 4, 32 and 256 IDs are about: the sum of their counted meanings, rare
//! IDs count more. So everyone who has spoken at a place is also paid for what comes much later, and not only for the next ID. Only used while learning and in the tests.

use crate::traders::D;
use crate::math::{axpy, dot, mul};
use crate::meaning::MEANING;
use crate::text::VOCAB;

/// So many IDs are told together.
const FAR: [usize; 3] = [4, 32, 256];
pub const AIMS: usize = FAR.len();
const W: usize = MEANING;
const ALL: usize = AIMS * W;
/// From what the market holds to all aims. They start with 0.
pub const AHEAD_WEIGHTS: usize = D * ALL;
/// An ID that makes up this part of all text counts half.
const COMMON: f32 = 1e-3;

/// `rows`: what is told of an ID, in the order of the meanings. They are counted before and stay as they are, else the easiest way would be to make all of them equal.
pub struct Ahead { rows: Vec<f32> }

/// What 1 thread keeps of a text. `errors`: what was told less what came, per place. `loss`: the sum over the text. `left` and `there`: per aim the sum of the squared errors and
/// how many places had it. What is told has the mean square 1, so 1 - left / there is the part that was foreseen.
#[derive(Default)]
pub struct Told { sums: Vec<f32>, errors: Vec<f32>, pub loss: f64, pub left: [f64; AIMS], pub there: [f64; AIMS] }

impl Ahead {
    pub fn new(meanings: &[f32], count: &[u32], place: &[u16]) -> Self {
        let all: f32 = count.iter().map(|&n| n as f32).sum();
        let row = |y: usize| &meanings[y * W..(y + 1) * W];
        let mut mean = [0f32; W];
        for y in 0..VOCAB { axpy(&mut mean, count[y] as f32 / all, row(y)); }
        let mut rows = vec![0f32; VOCAB * W];
        for y in 0..VOCAB {
            let (p, weight) = (place[y] as usize, COMMON / (COMMON + count[y] as f32 / all));
            for d in 0..W { rows[p * W + d] = weight * (row(y)[d] - mean[d]); }
        }
        Ahead { rows }
    }
    /// `h`: what the market holds at every place of `ids`. `part`: how much the aims count beside the next ID.
    pub fn tell(&self, w: &[f32], part: f32, ids: &[u16], h: &[f32], s: &mut Told) {
        let n = ids.len();
        s.sums.clear();
        s.sums.resize(W, 0.0);
        for (t, &p) in ids.iter().enumerate() { s.sums.extend_from_within(t * W..); axpy(&mut s.sums[(t + 1) * W..], 1.0, &self.rows[p as usize * W..(p as usize + 1) * W]); }
        s.errors.resize(n * ALL, 0.0);
        s.errors.truncate(n * ALL);
        mul(h, false, w, false, n, D, ALL, false, &mut s.errors);
        s.loss = 0.0;
        for (t, errors) in s.errors.chunks_exact_mut(ALL).enumerate() {
            for (k, e) in errors.chunks_exact_mut(W).enumerate() {
                let end = (t + FAR[k]).min(n - 1);
                // At the end of a text an aim is there only when at least half of its IDs are.
                if 2 * (end - t) < FAR[k] { e.fill(0.0); continue; }
                let (a, b) = (&s.sums[(t + 1) * W..(t + 2) * W], &s.sums[(end + 1) * W..(end + 2) * W]);
                let came: [f32; W] = std::array::from_fn(|d| b[d] - a[d]);
                let even = (W as f32 / (dot(&came, &came) + 1e-12)).sqrt();
                for d in 0..W { e[d] -= even * came[d]; }
                let left = (dot(e, e) / W as f32) as f64;
                s.left[k] += left;
                s.there[k] += 1.0;
                s.loss += 0.5 * part as f64 * left;
                e.iter_mut().for_each(|e| *e *= part / W as f32);
            }
        }
    }
    /// `g`: the gradient at h is added, `g_w`: that at the weights too.
    pub fn back(&self, w: &[f32], h: &[f32], s: &Told, g: &mut [f32], g_w: &mut [f32]) {
        let n = h.len() / D;
        mul(&s.errors, false, w, true, n, ALL, D, true, g);
        mul(h, true, &s.errors, false, D, n, ALL, true, g_w);
    }
}
