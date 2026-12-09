//! Hands that go round. Every ID turns 8 hands by learned parts of a turn, and where all of them stand is a point. An ID that opens something turns them away, the one that closes
//! it turns them back, so after a closed part the point is where it was before. Only + and modulo are needed, and an ID of a prompt costs 8 additions.
//!
//! A place asks: when was the text last at this point, and what came next there? The point that is asked for is the own one, turned by what the thought says. The search goes back
//! 1 place after the other. Every place fits with some probability, and the first one that fits takes the answer: share = fits * (none after it did). So the last time counts.

use crate::even_steps::Grid;
use crate::traders::{Shared, D};
use crate::math::{axpy, dot, even, even_back, mean_square, mul, noise, sigmoid};
use crate::text::VOCAB;

const H: usize = 8;
const ASKS: usize = 2;
/// What the thought says per question: how far every hand is turned, and how well a place has to fit.
const SAYS: usize = H + 1;
const S: usize = ASKS * SAYS;
pub const HAND_WEIGHTS: usize = D * S + S;
/// A question looks back so far.
const FAR: usize = 1024;
/// So much worse fits a place whose hand stands 1 whole turn away. Nearer than `SOFT` it counts less and less, so that a hand can come to rest.
const PER_TURN: f32 = 4.0;
const SOFT: f32 = 0.03;
/// With all hands right a place fits with sigmoid of this at the start.
const FITS: f32 = 4.0;
/// So many places are compared at once.
const BLOCK: usize = 16;
/// The search ends when only this much is left, and smaller shares than this say nothing. The tests do without both, they are jumps.
const LEFT: f32 = if cfg!(test) { 0.0 } else { 1e-2 };
const SMALL: f32 = if cfg!(test) { 0.0 } else { 3e-3 };
/// At the start an ID hardly turns the hands: who does not know yet what an ID opens or closes should not move the point. With large turns at the start the hands that had not
/// learned yet led the others astray.
const TURN_AT_START: f32 = 0.02;
/// How far the turns move.
const TURN_STEP: f32 = 0.004;

pub fn new_weights(z: &mut u64) -> Vec<f32> {
    let mut w = noise(z, D * S, 0.1 / (D as f32).sqrt() / std::f32::consts::TAU);
    // The first question starts with the own point, the second one a little beside it.
    let turns = noise(z, H, 0.05);
    for a in 0..ASKS { w.extend(turns.iter().map(|x| if a == 0 { 0.0 } else { *x })); w.push(FITS); }
    w
}
pub fn grid(at: usize) -> Grid { Grid { at, rows: D, cols: S } }

/// `turns`: per ID how far it turns every hand, in parts of a whole turn. `values`: per ID and question what it says when it came next at a found place.
pub struct Hands { pub turns: Shared<f32>, turns_moved: Shared<f32>, pub values: Shared<f32>, values_moved: Shared<f32> }

/// What 1 thread knows of a text. `points`: per hand where it stood after every place. The rest belongs to the places that were read last. Per question, the places it has met
/// lie from `first` on, the nearest one first.
#[derive(Default)]
pub struct Trail {
    ids: Vec<u16>, points: [Vec<f32>; H],
    thought: Vec<f32>, inverse: Vec<f32>, says: Vec<f32>,
    first: Vec<usize>, fits: Vec<f32>, shares: Vec<f32>,
    g_says: Vec<f32>, g_thought: Vec<f32>, g_scores: Vec<f32>, g_points: [Vec<f32>; H], pub g_values: Vec<f32>, pub g_turns: Vec<f32>,
}
impl Trail { pub fn forget(&mut self) { self.ids.clear(); self.points.iter_mut().for_each(|p| p.clear()); } }

/// The way from one hand to another, the shorter one round.
#[inline(always)]
fn apart(a: f32, b: f32) -> f32 { let x = a - b; x - x.round() }
/// What being apart costs, and how that changes.
#[inline(always)]
fn cost(x: f32) -> f32 { let x = x.abs(); if x < SOFT { x * x * 0.5 / SOFT } else { x - 0.5 * SOFT } }
#[inline(always)]
fn slope(x: f32) -> f32 { (x / SOFT).clamp(-1.0, 1.0) }
#[inline(always)]
pub fn value(p: u16, ask: usize) -> usize { p as usize * ASKS + ask }

impl Hands {
    pub fn new() -> Self {
        let turns = noise(&mut 555u64, VOCAB * H, TURN_AT_START);
        Hands { turns: Shared::new(turns), turns_moved: Shared::new(vec![1e-4; VOCAB]), values: Shared::new(vec![0.0; VOCAB * ASKS * D]), values_moved: Shared::new(vec![1e-2; VOCAB * ASKS]) }
    }
    /// The next IDs of the text turn the hands.
    pub fn turn(&self, ids: &[u16], s: &mut Trail) {
        for &p in ids {
            s.ids.push(p);
            for (points, turn) in s.points.iter_mut().zip(self.turns.row(p as usize, H).iter()) { let x = points.last().copied().unwrap_or(0.0) + turn; points.push(x - x.round()); }
        }
    }

    /// The places that were just turned ask all places before them. The answers are added to `h`. The questions are so few products that they need no 8 bits while answering.
    pub fn ask(&self, w: &[f32], s: &mut Trail, h: &mut [f32]) {
        let n = h.len() / D;
        for (x, size) in [(&mut s.thought, n * D), (&mut s.inverse, n), (&mut s.says, n * S)] { x.resize(size, 0.0); }
        even(h, D, &mut s.thought, &mut s.inverse);
        mul(&s.thought, false, &w[..D * S], false, n, D, S, false, &mut s.says);
        for x in [&mut s.fits, &mut s.shares] { x.clear(); }
        s.first.clear();
        let begin = s.ids.len() - n;
        for (t, h) in h.chunks_exact_mut(D).enumerate() {
            axpy_all(&mut s.says[t * S..(t + 1) * S], &w[D * S..]);
            for a in 0..ASKS { s.first.push(s.fits.len()); self.search(a, begin + t, t, s, h); }
        }
        s.first.push(s.fits.len());
    }
    /// Question `a` of place `i`, from the place before it back.
    fn search(&self, a: usize, i: usize, t: usize, s: &mut Trail, h: &mut [f32]) {
        let says = &s.says[t * S + a * SAYS..t * S + (a + 1) * SAYS];
        let target: [f32; H] = std::array::from_fn(|k| s.points[k][i] + says[k]);
        let (mut end, least, mut left) = (i, i.saturating_sub(FAR), 1.0);
        while end > least {
            let from = end.saturating_sub(BLOCK).max(least);
            let mut fits = [says[H]; BLOCK];
            for (points, target) in s.points.iter().zip(target) { for (x, p) in fits.iter_mut().zip(&points[from..end]) { *x -= PER_TURN * cost(apart(target, *p)); } }
            for x in &mut fits { *x = sigmoid(*x); }
            for j in (from..end).rev() {
                let share = left * fits[j - from];
                s.fits.push(fits[j - from]);
                s.shares.push(share);
                if share > SMALL { axpy(h, share, self.values.row(value(s.ids[j + 1], a), D)); }
                left -= share;
                if left < LEFT { return; }
            }
            end = from;
        }
    }

    /// `g`: the gradient at the sum with the answers, afterwards the one before the questions. Only for a text that was read in 1 piece.
    pub fn back(&self, w: &[f32], s: &mut Trail, g: &mut [f32], g_w: &mut [f32]) {
        let n = g.len() / D;
        assert_eq!(n, s.ids.len());
        for (x, size) in [(&mut s.g_says, n * S), (&mut s.g_thought, n * D), (&mut s.g_values, n * ASKS * D), (&mut s.g_turns, n * H)] { x.clear(); x.resize(size, 0.0); }
        for x in &mut s.g_points { x.clear(); x.resize(n, 0.0); }
        for t in 0..n { if mean_square(&g[t * D..(t + 1) * D]) > 0.0 { for a in 0..ASKS { self.search_back(a, t, s, &g[t * D..(t + 1) * D]); } } }
        for says in s.g_says.chunks_exact(S) { axpy_all(&mut g_w[D * S..], says); }
        mul(&s.thought, true, &s.g_says, false, D, n, S, true, &mut g_w[..D * S]);
        mul(&s.g_says, false, &w[..D * S], true, n, S, D, false, &mut s.g_thought);
        even_back(&s.thought, D, &s.g_thought, &s.inverse, g);
        // A turn moves the point of its place and of all later ones.
        for (k, points) in s.g_points.iter().enumerate() { let mut later = 0.0; for t in (0..n).rev() { later += points[t]; s.g_turns[t * H + k] = later; } }
    }
    /// A place that fits better takes the share of all places behind it.
    fn search_back(&self, a: usize, t: usize, s: &mut Trail, g: &[f32]) {
        let met = s.first[t * ASKS + a]..s.first[t * ASKS + a + 1];
        let n = met.len();
        if n == 0 { return; }
        let (fits, shares) = (&s.fits[met.clone()], &s.shares[met]);
        s.g_scores.clear();
        s.g_scores.resize(n, 0.0);
        let mut farther = 0.0;
        // Place `k` of the search is place t - 1 - k of the text, and what came next there is t - k.
        for k in (0..n).rev() {
            let costs = if shares[k] > SMALL {
                axpy(&mut s.g_values[((t - k) * ASKS + a) * D..((t - k) * ASKS + a + 1) * D], shares[k], g);
                shares[k] * dot(g, self.values.row(value(s.ids[t - k], a), D))
            } else { 0.0 };
            s.g_scores[k] = (1.0 - fits[k]) * costs - fits[k] * farther;
            farther += costs;
        }
        let at = t * S + a * SAYS;
        s.g_says[at + H] = s.g_scores.iter().sum();
        for k in 0..H {
            let (points, target) = (&s.points[k], s.points[k][t] + s.says[at + k]);
            let (there, mut sum) = (&mut s.g_points[k][t - n..t], 0.0);
            for ((g, p), score) in there.iter_mut().zip(&points[t - n..t]).zip(s.g_scores.iter().rev()) {
                let x = score * PER_TURN * slope(apart(target, *p));
                *g += x;
                sum -= x;
            }
            s.g_says[at + k] = sum;
            s.g_points[k][t] += sum;
        }
    }
    pub fn learn(&self, ids: &[u16], s: &Trail, left: f32, value_step: f32) {
        for (t, &p) in ids.iter().enumerate() {
            let g = &s.g_turns[t * H..(t + 1) * H];
            let size = g.iter().map(|x| x * x).sum::<f32>() / H as f32;
            if size > 0.0 {
                let moved = self.turns_moved.at(p as usize);
                *moved += size;
                let step = left * TURN_STEP / moved.sqrt();
                for (x, g) in self.turns.row(p as usize, H).iter_mut().zip(g) { *x -= step * g; }
            }
            for a in 0..ASKS {
                let (i, g) = (value(p, a), &s.g_values[(t * ASKS + a) * D..(t * ASKS + a + 1) * D]);
                let size = mean_square(g);
                if size == 0.0 { continue; }
                let moved = self.values_moved.at(i);
                *moved += size;
                axpy(self.values.row(i, D), -value_step / moved.sqrt(), g);
            }
        }
    }
}
/// y += x, for any length.
#[inline(always)]
fn axpy_all(y: &mut [f32], x: &[f32]) { for (y, x) in y.iter_mut().zip(x) { *y += x; } }
