//! The prices. Every branch of the output tree (64, 32 and 32 branches, `tree.rs`) has a profile of qualities. Its price comes from how well the profile fits
//! to what the market holds, and from where the attention points. All prices of a level together are 1, so the prices of all IDs together are 1 too.

use crate::plus;
use crate::points::{Offer, Offers, LEVELS, TRUSTS};
use crate::traders::{Shared, D};
use crate::eight::Matrix;
use crate::math::{axpy, fexp, mean_square, mul, noise, times};
use crate::meaning::MEANING;
use crate::tree::{way, FIRST, NODES};
use crate::text::{NONE, VOCAB};

/// Errors smaller than this are left out, to save time. The tests compare exact gradients, so there all of them count.
const SMALL: f32 = if cfg!(test) { 0.0 } else { 1e-3 };
/// The profiles of the first level and what is added there lie in the dense weights.
pub const FIRST_WEIGHTS: usize = FIRST * D + FIRST;

/// `profiles`: 32 per node below the first level. `signs`: the same with +1, 0 and -1, when only + is allowed. `trust`: how much an offer counts.
pub struct Prices { profiles: Shared<f32>, signs: Option<Shared<f32>>, moved: Shared<f32>, shift: Shared<f32>, shift_moved: Shared<f32>, trust: Shared<f32>, trust_moved: Shared<f32> }

/// What 1 thread keeps of the prices of a text.
#[derive(Default)]
pub struct Deals { first: Vec<f32>, below: Vec<[[f32; 32]; 2]>, pub losses: Vec<f64> }

impl Prices {
    /// The profiles start with the mean meaning of the IDs below a branch, the rest is random. Returns also the weights of the first level.
    pub fn new(meanings: &[f32], count: &[u32], place: &[u16], only_plus: bool) -> (Self, Vec<f32>) {
        let mut z = 11u64;
        let (mut below, mut first) = (noise(&mut z, NODES * 32 * D, 0.1), noise(&mut z, FIRST * D, 0.1));
        let (mut n_below, mut n_first) = (vec![0.05f64; NODES * 32], vec![0.05f64; FIRST]);
        for y in 0..VOCAB {
            let (b, nodes) = way(place[y]);
            n_first[b] += count[y] as f64;
            for (node, b) in nodes { n_below[node * 32 + b] += count[y] as f64; }
        }
        let mut mean = [0f32; MEANING];
        let all: f32 = count.iter().map(|&n| n as f32).sum();
        for y in 0..VOCAB { axpy(&mut mean, count[y] as f32 / all, &meanings[y * MEANING..(y + 1) * MEANING]); }
        for y in 0..VOCAB {
            let v: Vec<f32> = meanings[y * MEANING..(y + 1) * MEANING].iter().zip(&mean).map(|(v, m)| 2.0 * (v - m)).collect();
            let (b, nodes) = way(place[y]);
            axpy(&mut first[b * D..b * D + MEANING], (count[y] as f64 / n_first[b]) as f32, &v);
            for (node, b) in nodes { let i = node * 32 + b; axpy(&mut below[i * D..i * D + MEANING], (count[y] as f64 / n_below[i]) as f32, &v); }
        }
        let logs = |n: &[f64], side: usize| -> Vec<f32> { n.chunks_exact(side).flat_map(|c| { let all: f64 = c.iter().sum(); c.iter().map(move |n| (n / all).ln() as f32).collect::<Vec<_>>() }).collect() };
        first.extend(logs(&n_first, FIRST));
        let signs = only_plus.then(|| { let mut s = below.clone(); below.chunks_exact(D).zip(s.chunks_exact_mut(D)).for_each(|(b, s)| plus::signs(b, s)); Shared::new(s) });
        let prices = Prices { profiles: Shared::new(below), signs, moved: Shared::new(vec![1e-2; NODES * 32]), shift: Shared::new(logs(&n_below, 32)), shift_moved: Shared::new(vec![1e-2; NODES * 32]),
            trust: Shared::new(vec![0.0; TRUSTS]), trust_moved: Shared::new(vec![1.0; TRUSTS]) };
        (prices, first)
    }

    /// What an answer needs, without the first level.
    pub fn numbers(&self) -> [&mut [f32]; 3] { [self.profiles.all(), self.shift.all(), self.trust.all()] }
    /// The scores of the branches of a level on the way to a place of the tree, for 1 thought.
    pub fn scores(&self, w: &[f32], small: Option<&Matrix>, h: &[f32], level: usize, place: u16, offers: &[Offer]) -> Vec<f32> {
        let mut out = vec![0.0; if level == 0 { FIRST } else { 32 }];
        if level == 0 { self.first(w, small, h, &mut out); } else {
            let node = way(place).1[level - 1].0;
            times(self.seen().row(node, 32 * D), h, (&mut out[..]).try_into().unwrap());
            for (x, s) in out.iter_mut().zip(self.shift.row(node, 32).iter()) { *x += *s; }
        }
        for &(b, k) in offers { out[b as usize] += *self.trust.at(k as usize); }
        out
    }
    /// All profiles below the first level.
    pub fn all(&self) -> &[f32] { self.profiles.all() }
    /// The profiles as a deal sees them.
    #[inline(always)]
    fn seen(&self) -> &Shared<f32> { self.signs.as_ref().unwrap_or(&self.profiles) }

    /// How well the profiles of the first level fit to h, with what is added there.
    fn first(&self, w: &[f32], small: Option<&Matrix>, h: &[f32], out: &mut [f32]) {
        let n = h.len() / D;
        match small { Some(_) => crate::office::times(small, h, &[], n, D, FIRST, false, out), None => mul(h, false, &w[..FIRST * D], true, n, D, FIRST, false, out) }
        for x in out[..n * FIRST].chunks_exact_mut(FIRST) { for (x, s) in x.iter_mut().zip(&w[FIRST * D..FIRST_WEIGHTS]) { *x += s; } }
    }
    /// The first level with 8 bits.
    pub fn small(w: &[f32]) -> Matrix { let turned: Vec<f32> = (0..D).flat_map(|q| (0..FIRST).map(move |b| (q, b))).map(|(q, b)| w[b * D + q]).collect(); Matrix::new(&turned, D, FIRST) }

    /// The 3 most probable of the first branches at every place, without the offers.
    pub fn top(&self, w: &[f32], small: Option<&Matrix>, h: &[f32], d: &mut Deals, mut found: impl FnMut(usize, [usize; 3])) {
        let n = h.len() / D;
        d.first.resize(n * FIRST, 0.0);
        self.first(w, small, h, &mut d.first);
        for (t, x) in d.first.chunks_exact(FIRST).enumerate() {
            let mut best = [(f32::NEG_INFINITY, 0); 3];
            for (b, &x) in x.iter().enumerate() {
                let v = (x, b);
                if v.0 > best[2].0 { best[2] = v; if v.0 > best[1].0 { best.swap(1, 2); if v.0 > best[0].0 { best.swap(0, 1); } } }
            }
            found(t, best.map(|b| b.1));
        }
    }

    /// The deal of every place: its loss, and all errors. `next`: what came, in the order of the meanings, or `NONE`.
    pub fn deal(&self, w: &[f32], small: Option<&Matrix>, h: &[f32], next: &[u32], offers: &Offers, d: &mut Deals) {
        let n = next.len();
        d.first.resize(n * FIRST, 0.0);
        d.below.resize(n, [[0.0; 32]; 2]);
        d.losses.clear();
        d.losses.resize(n, 0.0);
        self.first(w, small, h, &mut d.first);
        for t in 0..n {
            let first: &mut [f32; FIRST] = (&mut d.first[t * FIRST..(t + 1) * FIRST]).try_into().unwrap();
            if next[t] == NONE { first.fill(0.0); continue; }
            let ((branch, nodes), from) = (way(next[t] as u16), offers.from[t]);
            for &(b, k) in &offers.list[from[0]..from[1]] { first[b as usize] += *self.trust.at(k as usize); }
            d.losses[t] = errors(first, branch);
            for (l, (node, branch)) in nodes.into_iter().enumerate() {
                let x = &mut d.below[t][l];
                times(self.seen().row(node, 32 * D), &h[t * D..(t + 1) * D], x);
                for (x, s) in x.iter_mut().zip(self.shift.row(node, 32).iter()) { *x += *s; }
                for &(b, k) in &offers.list[from[l + 1]..from[l + 2]] { x[b as usize] += *self.trust.at(k as usize); }
                d.losses[t] += errors(x, branch);
            }
        }
    }

    /// `g`: the gradient at h. `g_w`: that at the weights of the first level is added.
    pub fn back(&self, w: &[f32], h: &[f32], next: &[u32], d: &Deals, g: &mut [f32], g_w: &mut [f32]) {
        let n = next.len();
        mul(&d.first, false, &w[..FIRST * D], false, n, FIRST, D, false, g);
        mul(&d.first, true, h, false, FIRST, n, D, true, &mut g_w[..FIRST * D]);
        for e in d.first.chunks_exact(FIRST) { axpy(&mut g_w[FIRST * D..FIRST_WEIGHTS], 1.0, e); }
        for t in (0..n).filter(|&t| next[t] != NONE) {
            for ((node, _), e) in way(next[t] as u16).1.into_iter().zip(&d.below[t]) {
                for (row, &e) in self.seen().row(node, 32 * D).chunks_exact(D).zip(e) { if e.abs() > SMALL { axpy(&mut g[t * D..(t + 1) * D], e, row); } }
            }
        }
    }

    /// The profiles below the first level and the trust in the offers learn.
    pub fn learn(&self, h: &[f32], next: &[u32], offers: &Offers, d: &Deals, step: f32, trust_step: f32) {
        for t in (0..next.len()).filter(|&t| next[t] != NONE) {
            let (h, from) = (&h[t * D..(t + 1) * D], offers.from[t]);
            let size = mean_square(h);
            for ((node, _), e) in way(next[t] as u16).1.into_iter().zip(&d.below[t]) {
                for (b, &e) in e.iter().enumerate().filter(|x| x.1.abs() > SMALL) {
                    let (i, e2) = (node * 32 + b, e * e);
                    let (moved, shift_moved) = (self.moved.at(i), self.shift_moved.at(i));
                    *moved += e2 * size;
                    *shift_moved += e2;
                    axpy(self.profiles.row(i, D), -step * e / moved.sqrt(), h);
                    if let Some(s) = &self.signs { plus::signs(self.profiles.row(i, D), s.row(i, D)); }
                    *self.shift.at(i) -= step * e / shift_moved.sqrt();
                }
            }
            for l in 0..LEVELS {
                for &(b, k) in &offers.list[from[l]..from[l + 1]] {
                    let e = if l == 0 { d.first[t * FIRST + b as usize] } else { d.below[t][l - 1][b as usize] };
                    let moved = self.trust_moved.at(k as usize);
                    *moved += e * e;
                    *self.trust.at(k as usize) -= trust_step * e / moved.sqrt();
                }
            }
        }
    }
}

/// The scores become prices, less 1 at what came: the errors. Returns the loss.
#[inline(always)]
fn errors<const N: usize>(x: &mut [f32; N], right: usize) -> f64 {
    let top = x.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
    for x in x.iter_mut() { *x = fexp(*x - top); }
    let part = 1.0 / x.iter().sum::<f32>();
    for x in x.iter_mut() { *x *= part; }
    let loss = -((x[right].max(1e-30)) as f64).ln();
    x[right] -= 1.0;
    loss
}
