//! An office: all opinions of a place come together here and are multiplied with each other, so a good hint can open or close another one. It is the only part with
//! dense weights, beside the first level of the output. All places of a text are computed at once.

use crate::even_steps::{EvenSteps, Grid};
use crate::plus;
use crate::rules::Way;
use crate::traders::{Shared, D};
use std::sync::Mutex;
use crate::eight::Matrix;
use crate::math::{even, even_back, mul, noise};

/// Products per office.
pub const K: usize = 2 * D;
const IN: usize = D * 2 * K;
const SHIFT: usize = 2 * K;
/// D x 2K into the office, 2K that are added, K x D out of it.
pub const OFFICE: usize = IN + SHIFT + K * D;

/// How much is let through, and how that changes.
#[inline(always)]
fn gate(x: f32) -> f32 { 0.5 + 0.5 * x / (2.0 + x.abs()) }
#[inline(always)]
fn slope(gate: f32) -> f32 { let m = gate.min(1.0 - gate); m * m }

pub fn new_office(z: &mut u64) -> Vec<f32> {
    let mut w = noise(z, IN, 1.0 / (D as f32).sqrt());
    w.extend(vec![0.0; SHIFT + K * D]);
    w
}

/// c = (c +) a (n x k) * w (k x out). `small`: the same weights with 8 bits, for answering, where 1 place comes after the other.
pub fn times(small: Option<&Matrix>, a: &[f32], w: &[f32], n: usize, k: usize, out: usize, add: bool, c: &mut [f32]) {
    let Some(small) = small else { return mul(a, false, w, false, n, k, out, add, c) };
    if !add { c[..n * out].fill(0.0); }
    for (a, c) in a[..n * k].chunks_exact(k).zip(c.chunks_exact_mut(out)) { small.add(a, c); }
}
/// The 2 matrices of an office with 8 bits.
pub struct Small { into: Matrix, out: Matrix }
impl Small { pub fn new(w: &[f32]) -> Self { Small { into: Matrix::new(&w[..IN], D, 2 * K), out: Matrix::new(&w[IN + SHIFT..OFFICE], K, D) } } }

/// What 1 thread keeps of 1 office until it learns.
#[derive(Default)]
pub struct Work { even: Vec<f32>, inverse: Vec<f32>, inner: Vec<f32>, out: Vec<f32>, g_out: Vec<f32>, g_inner: Vec<f32>, g_even: Vec<f32> }

impl Work {
    /// h += what the office says about h. `w`: its weights.
    pub fn say(&mut self, w: &[f32], small: Option<&Small>, only_plus: bool, way: Way, h: &mut [f32]) {
        let n = h.len() / D;
        self.even.resize(n * D, 0.0);
        self.inverse.resize(n, 0.0);
        self.inner.resize(n * 2 * K, 0.0);
        self.out.resize(n * K, 0.0);
        if only_plus { plus::even(h, D, &mut self.even, &mut self.inverse); } else { even(h, D, &mut self.even, &mut self.inverse); }
        times(small.map(|s| &s.into), &self.even, &w[..IN], n, D, 2 * K, false, &mut self.inner);
        for (inner, out) in self.inner[..n * 2 * K].chunks_exact_mut(2 * K).zip(self.out.chunks_exact_mut(K)) {
            for (x, s) in inner.iter_mut().zip(&w[IN..IN + SHIFT]) { *x += s; }
            let (a, b) = inner.split_at_mut(K);
            match way {
                Way::Product => for k in 0..K { b[k] = gate(b[k]); out[k] = a[k] * b[k]; },
                Way::OpenOrClosed => for k in 0..K { b[k] = gate(b[k]); out[k] = if b[k] > 0.5 { a[k] } else { 0.0 }; },
                Way::Wrap => for k in 0..K { out[k] = plus::wrap(a[k]) - plus::wrap(b[k]); },
            }
        }
        times(small.map(|s| &s.out), &self.out, &w[IN + SHIFT..OFFICE], n, K, D, true, h);
    }
    /// `g`: the gradient at h behind the office, afterwards that before it. `g_w`: that at the weights is added.
    pub fn back(&mut self, w: &[f32], only_plus: bool, way: Way, g: &mut [f32], g_w: &mut [f32]) {
        let n = g.len() / D;
        self.g_out.resize(n * K, 0.0);
        self.g_inner.resize(n * 2 * K, 0.0);
        self.g_even.resize(n * D, 0.0);
        mul(&self.out[..n * K], true, g, false, K, n, D, true, &mut g_w[IN + SHIFT..OFFICE]);
        mul(g, false, &w[IN + SHIFT..OFFICE], true, n, D, K, false, &mut self.g_out);
        for ((inner, g_inner), g_out) in self.inner.chunks_exact(2 * K).zip(self.g_inner.chunks_exact_mut(2 * K)).zip(self.g_out.chunks_exact(K)) {
            let ((a, b), (ga, gb)) = (inner.split_at(K), g_inner.split_at_mut(K));
            match way {
                Way::Product => for k in 0..K { ga[k] = g_out[k] * b[k]; gb[k] = g_out[k] * a[k] * slope(b[k]); },
                Way::OpenOrClosed => for k in 0..K { ga[k] = if b[k] > 0.5 { g_out[k] } else { 0.0 }; gb[k] = g_out[k] * a[k] * slope(b[k]); },
                Way::Wrap => for k in 0..K { ga[k] = g_out[k] * plus::wrap_slope(a[k]); gb[k] = -g_out[k] * plus::wrap_slope(b[k]); },
            }
            for (s, g) in g_w[IN..IN + SHIFT].iter_mut().zip(g_inner.iter()) { *s += g; }
        }
        mul(&self.even[..n * D], true, &self.g_inner, false, D, n, 2 * K, true, &mut g_w[..IN]);
        mul(&self.g_inner, false, &w[..IN], true, n, 2 * K, D, false, &mut self.g_even);
        if only_plus { plus::even_back(D, &self.g_even, &self.inverse, g); } else { even_back(&self.even[..n * D], D, &self.g_even, &self.inverse, g); }
    }
}

/// The matrices of an office, where they lie in its weights.
pub const MATRICES: [std::ops::Range<usize>; 2] = [0..IN, IN + SHIFT..OFFICE];
pub fn grids(at: usize) -> [Grid; 2] { [Grid { at, rows: D, cols: 2 * K }, Grid { at: at + IN + SHIFT, rows: K, cols: D }] }

/// Dense weights that all threads use. 1 thread at a time changes them, with Adam. `signs`: these parts of them have only +1, 0 and -1, and what learns lies in `behind`. `even`: the matrices that can take steps of their own.
pub struct Dense { pub w: Shared<f32>, even: EvenSteps, state: Mutex<(Vec<f32>, Vec<f32>, i32)>, signs: Vec<std::ops::Range<usize>>, behind: Shared<f32> }
impl Dense {
    pub fn new(w: Vec<f32>, signs: Vec<std::ops::Range<usize>>, grids: Vec<Grid>) -> Self {
        let (n, behind) = (w.len(), if signs.is_empty() { vec![] } else { w.clone() });
        let d = Dense { w: Shared::new(w), even: EvenSteps::new(grids), state: Mutex::new((vec![0.0; n], vec![0.0; n], 0)), signs, behind: Shared::new(behind) };
        d.show_signs();
        d
    }
    fn show_signs(&self) { for r in &self.signs { plus::signs(&self.behind.all()[r.clone()], &mut self.w.all()[r.clone()]); } }
    /// `g`: the sum over `n` places. It is empty afterwards. `even_step`: that of the matrices, 0: they take the same steps as everything else.
    pub fn learn(&self, g: &mut [f32], n: usize, step: f32, even_step: f32) {
        if even_step > 0.0 { self.even.learn(self.w.all(), g, n, even_step); }
        let (b1, b2, scale) = (0.9f32, 0.99f32, 1.0 / n as f32);
        let mut state = self.state.lock().unwrap();
        let (m, v, time) = &mut *state;
        *time += 1;
        let (c1, c2) = (1.0 / (1.0 - b1.powi(*time)), 1.0 / (1.0 - b2.powi(*time)));
        let learns = if self.signs.is_empty() { self.w.all() } else { self.behind.all() };
        for (((w, g), m), v) in learns.iter_mut().zip(g).zip(m.iter_mut()).zip(v.iter_mut()) {
            let x = *g * scale;
            *m = b1 * *m + (1.0 - b1) * x;
            *v = b2 * *v + (1.0 - b2) * x * x;
            *w -= step * *m * c1 / ((*v * c2).sqrt() + 1e-6);
            *g = 0.0;
        }
        if self.signs.is_empty() { return; }
        // Only what lies between the parts with signs is copied, so no other thread sees the numbers behind them.
        let mut from = 0;
        for r in self.signs.iter().cloned().chain([self.w.all().len()..self.w.all().len()]) { self.w.all()[from..r.start].copy_from_slice(&self.behind.all()[from..r.start]); from = r.end; }
        self.show_signs();
    }
}
