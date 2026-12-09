//! Full attention between thoughts. Before every office each place asks all places before it, and gets back what they think, not which IDs stood there. The places have asked too
//! in the round before, so a round builds on what all others have found. Every head has a question, a key and an answer of 32 numbers.
//! The key of a place is made from its own thought and from that of the place before it. Questions and keys start with the same random matrix, so like finds like from the first step
//! on, and only what to do with it has to be learned. From different random matrices the attention never got going.
//! Every ID has a face. The thought of a place starts with it, so the places can be told apart: the traders say what comes next, not who stands there.
//! How far a place is away is known by turning questions and keys: like hands of different speed, only the difference of 2 places is left when they are compared.

use crate::even_steps::Grid;
use crate::traders::{Shared, D};
use std::sync::OnceLock;
use crate::math::{axpy, dot, even, even_back, exact, fexp, mean_square, mul, noise};
use crate::meaning::MEANING;
use crate::text::VOCAB;

const K: usize = 32;
pub const HEADS: usize = D / K;
/// Per head 5 matrices: from the thought to the question, to the key, to the answer, from the thought of the place before to the key (D x K each), and from the answer to the market
/// (K x D), which starts with 0. Then the key of nobody.
const ONE: usize = D * K;
const QUESTION: usize = 0;
const KEY: usize = ONE;
const ANSWER: usize = 2 * ONE;
const BEFORE: usize = 3 * ONE;
const OUT: usize = 4 * ONE;
const NOBODY: usize = 5 * ONE;
const HEAD: usize = 5 * ONE + K;
pub const ATTEND_WEIGHTS: usize = HEADS * HEAD;
/// The matrices by name and where they begin in a head, for the measurement of how large they get.
pub const MATRICES: [(&str, usize); 5] = [("question", QUESTION), ("key", KEY), ("answer", ANSWER), ("before", BEFORE), ("out", OUT)];
/// The matrix that begins at `part`, of every head.
pub fn of_all_heads(part: usize) -> impl Iterator<Item = std::ops::Range<usize>> { (0..HEADS).map(move |h| h * HEAD + part..h * HEAD + part + ONE) }
/// These heads know how far away a place is.
fn knows_distance(head: usize) -> bool { head % 2 == 1 }
/// The places are worked through in blocks. A place sees its own block and the one before it, so at least 512 and up to 1,024 places. The tests go over borders of blocks too.
const BLOCK: usize = if cfg!(test) { 16 } else { 512 };
/// The fastest hand turns by 1 (a 6th of the circle) per place, the slowest by 1 in so many places.
const SLOWEST: f32 = 1024.0;
/// A head whose best place gets less than this has found nothing that a trader could wake on.
const SURE: f32 = 0.05;

/// The first half of the heads starts with the question "what came after a place like this", the second one with "where was a place like this".
pub fn new_weights(z: &mut u64) -> Vec<f32> {
    let mut w = vec![0.0; ATTEND_WEIGHTS];
    for (head, w) in w.chunks_exact_mut(HEAD).enumerate() {
        let like = noise(z, ONE, 1.0 / (D as f32).sqrt());
        w[QUESTION..QUESTION + ONE].copy_from_slice(&like);
        let key = if head < HEADS / 2 { BEFORE } else { KEY };
        w[key..key + ONE].copy_from_slice(&like);
        w[ANSWER..ANSWER + ONE].copy_from_slice(&noise(z, ONE, 1.0 / (D as f32).sqrt()));
    }
    w
}
pub fn grids(at: usize) -> Vec<Grid> { (0..HEADS).flat_map(|h| (0..5).map(move |i| { let from = i * ONE; Grid { at: at + h * HEAD + from, rows: if from == OUT { K } else { D }, cols: if from == OUT { D } else { K } } })).collect() }

/// So large are the numbers of a face at the start, about as large as those of a thought.
const FACE: f32 = 0.5;
/// The first numbers of a face start as the counted meaning, so similar IDs look alike. The others start with random numbers, so that also IDs with the same meaning can be told apart.
const MEANS: usize = if D / 2 < MEANING { D / 2 } else { MEANING };
pub struct Faces { pub rows: Shared<f32>, moved: Shared<f32> }
impl Faces {
    /// `meanings`: `MEANING` numbers per ID, `place`: where the row of an ID lies.
    pub fn new(meanings: &[f32], count: &[u32], place: &[u16]) -> Self {
        let meaning = |y: usize| &meanings[y * MEANING..y * MEANING + MEANS];
        let all: f32 = count.iter().map(|&n| n as f32).sum();
        let mut mean = [0f32; MEANS];
        for y in 0..VOCAB { axpy(&mut mean, count[y] as f32 / all, meaning(y)); }
        let mut rows = noise(&mut 888u64, VOCAB * D, FACE);
        for y in 0..VOCAB {
            let v: Vec<f32> = meaning(y).iter().zip(&mean).map(|(v, m)| v - m).collect();
            let (size, at) = (FACE * (MEANS as f32 / (dot(&v, &v) + 1e-9)).sqrt(), place[y] as usize * D);
            for (x, v) in rows[at..at + MEANS].iter_mut().zip(&v) { *x = size * v; }
        }
        Faces { rows: Shared::new(rows), moved: Shared::new(vec![1e-2; VOCAB]) }
    }
    pub fn look(&self, ids: &[u16], faces: &mut Vec<f32>) { faces.clear(); for &p in ids { faces.extend_from_slice(self.rows.row(p as usize, D)); } }
    pub fn learn(&self, ids: &[u16], g: &[f32], step: f32) {
        for (&p, g) in ids.iter().zip(g.chunks_exact(D)) {
            let moved = self.moved.at(p as usize);
            *moved += mean_square(g);
            axpy(self.rows.row(p as usize, D), -step / moved.sqrt(), g);
        }
    }
}

/// Of 1 head: the questions of the places that were read last (`plain`: before they were turned), the keys and answers of the whole text, how much each place counted and how much
/// nobody did, and what came out.
#[derive(Default)]
struct Head { plain: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, parts: Vec<f32>, nobody: Vec<f32>, out: Vec<f32> }
/// The place that counts most for a head, and how much.
#[derive(Clone, Copy)]
pub struct Found { pub place: u32, pub share: f32 }
impl Found {
    /// Which ID stood there, and what came after it. It lies before the place that asks, so that is known too.
    pub fn ids(&self, text: &[u16]) -> (u16, u16) { (text[self.place as usize], text[self.place as usize + 1]) }
}
/// Up to so many places away, for the measurement.
pub const FAR: [usize; 4] = [4, 16, 128, usize::MAX];
/// What 1 thread keeps of a round. `before`: the thoughts of the places before those that were read last, `last`: that of the newest one. `best`: per place and head the earlier place
/// that counted most.
#[derive(Default)]
pub struct Round {
    read: usize, even: Vec<f32>, inverse: Vec<f32>, before: Vec<f32>, last: Vec<f32>, heads: [Head; HEADS], pub best: Vec<[Option<Found>; HEADS]>,
    g_even: Vec<f32>, room: [Vec<f32>; 6],
    /// Only to measure: per head which part of the attention goes to nobody and to the places at the distances of `FAR`.
    pub far: Option<[[f64; FAR.len() + 1]; HEADS]>,
}
impl Round { pub fn forget(&mut self) { self.read = 0; self.last.clear(); for h in &mut self.heads { h.k.clear(); h.v.clear(); } } }

/// The blocks of the places `begin..end`: the places that ask, and the first one that they see.
fn blocks(begin: usize, end: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut a = begin;
    std::iter::from_fn(move || (a < end).then(|| { let (from, b) = ((a / BLOCK).saturating_sub(1) * BLOCK, ((a / BLOCK + 1) * BLOCK).min(end)); let x = (a, b, from); a = b; x }))
}
/// Cosine and sine of all hands at every place, for texts up to this length.
const LONGEST: usize = 1 << 14;
fn hands() -> &'static [f32] {
    static ALL: OnceLock<Vec<f32>> = OnceLock::new();
    ALL.get_or_init(|| (0..LONGEST).flat_map(|t| (0..K / 2).flat_map(move |i| { let (s, c) = (t as f32 * SLOWEST.powf(-(i as f32) / (K / 2) as f32)).sin_cos(); [c, s] })).collect())
}
/// The places `first..` turn their numbers by their place. `way`: 1 there, -1 back.
fn turn(x: &mut [f32], first: usize, way: f32) {
    assert!(first + x.len() / K <= LONGEST, "a text has at most {LONGEST} IDs");
    for (x, hands) in x.chunks_exact_mut(K).zip(hands()[first * K..].chunks_exact(K)) {
        for i in (0..K).step_by(2) { let (a, b, c, s) = (x[i], x[i + 1], hands[i], way * hands[i + 1]); x[i] = a * c - b * s; x[i + 1] = a * s + b * c; }
    }
}
fn room(x: &mut Vec<f32>, n: usize) -> &mut [f32] { x.resize(n.max(x.len()), 0.0); &mut x[..n] }

impl Round {
    /// Nobody asks at the next `n` places, to measure what the attention brings.
    pub fn silence(&mut self, n: usize) { self.best.clear(); self.best.resize(n, [None; HEADS]); }
    /// The next places of the text ask. The answers are added to `h`.
    pub fn say(&mut self, w: &[f32], h: &mut [f32]) {
        let (n, begin) = (h.len() / D, self.read);
        self.read = begin + n;
        self.see(h);
        self.silence(n);
        for (number, (head, w)) in self.heads.iter_mut().zip(w.chunks_exact(HEAD)).enumerate() {
            head.prepare(w, &self.even, &self.before, begin, knows_distance(number));
            head.find(begin, |t, found| self.best[t][number] = Some(found));
            if let Some(far) = &mut self.far { head.measure(begin, &mut far[number]); }
            mul(&head.out, false, &w[OUT..NOBODY], false, n, K, D, true, h);
        }
    }
    /// What the places look like to the attention, and the places before them.
    fn see(&mut self, h: &[f32]) {
        let n = h.len() / D;
        self.even.resize(n * D, 0.0);
        self.inverse.resize(n, 0.0);
        even(h, D, &mut self.even, &mut self.inverse);
        self.last.resize(D, 0.0);
        self.before.clear();
        self.before.extend_from_slice(&self.last);
        self.before.extend_from_slice(&self.even[..(n - 1) * D]);
        self.last.copy_from_slice(&self.even[(n - 1) * D..]);
    }

    /// `g`: the gradient at h behind the round, afterwards that before it. `g_w`: that at the weights is added. Only for a text that was read in 1 piece.
    pub fn back(&mut self, w: &[f32], g: &mut [f32], g_w: &mut [f32]) {
        let n = g.len() / D;
        assert_eq!(n, self.read);
        self.g_even.clear();
        self.g_even.resize(n * D, 0.0);
        let [g_out, g_q, g_k, g_v, g_s, g_before] = &mut self.room;
        for (number, ((head, w), g_w)) in self.heads.iter().zip(w.chunks_exact(HEAD)).zip(g_w.chunks_exact_mut(HEAD)).enumerate() {
            let (g_out, g_q, g_k, g_v) = (room(g_out, n * K), room(g_q, n * K), room(g_k, n * K), room(g_v, n * K));
            mul(&head.out, true, g, false, K, n, D, true, &mut g_w[OUT..NOBODY]);
            mul(g, false, &w[OUT..NOBODY], true, n, D, K, false, g_out);
            let g_nobody = head.find_back(g_out, g_q, g_k, g_v, g_s);
            if knows_distance(number) { turn(g_q, 0, -1.0); turn(g_k, 0, -1.0); }
            // Nobody was compared with the question before it was turned.
            for ((g_q, q), g) in g_q.chunks_exact_mut(K).zip(head.plain.chunks_exact(K)).zip(&g_nobody) { axpy(g_q, *g, &w[NOBODY..]); axpy(&mut g_w[NOBODY..], *g, q); }
            for (g, at) in [(&*g_q, QUESTION), (&*g_k, KEY), (&*g_v, ANSWER)] {
                mul(&self.even, true, g, false, D, n, K, true, &mut g_w[at..at + ONE]);
                mul(g, false, &w[at..at + ONE], true, n, K, D, true, &mut self.g_even);
            }
            mul(&self.before, true, g_k, false, D, n, K, true, &mut g_w[BEFORE..BEFORE + ONE]);
            let g_before = room(g_before, n * D);
            mul(g_k, false, &w[BEFORE..BEFORE + ONE], true, n, K, D, false, g_before);
            for (g, x) in self.g_even.iter_mut().zip(&g_before[D..]) { *g += x; }
        }
        even_back(&self.even, D, &self.g_even, &self.inverse, g);
    }
}

impl Head {
    /// Questions, keys and answers of the places from `begin` on.
    fn prepare(&mut self, w: &[f32], even: &[f32], before: &[f32], begin: usize, distance: bool) {
        let n = even.len() / D;
        for (x, size) in [(&mut self.plain, n * K), (&mut self.out, n * K), (&mut self.k, (begin + n) * K), (&mut self.v, (begin + n) * K)] { x.resize(size, 0.0); }
        mul(even, false, &w[QUESTION..], false, n, D, K, false, &mut self.plain);
        mul(even, false, &w[KEY..], false, n, D, K, false, &mut self.k[begin * K..]);
        mul(before, false, &w[BEFORE..], false, n, D, K, true, &mut self.k[begin * K..]);
        mul(even, false, &w[ANSWER..], false, n, D, K, false, &mut self.v[begin * K..]);
        self.q.clone_from(&self.plain);
        if distance { turn(&mut self.q, begin, 1.0); turn(&mut self.k[begin * K..], begin, 1.0); }
        self.nobody.clear();
        self.nobody.extend(self.plain.chunks_exact(K).map(|q| dot(q, &w[NOBODY..])));
    }
    /// Every question goes to all places before its own one. In the score of the own place stands that of nobody, who says nothing. `best(t, found)`: where most was found.
    fn find(&mut self, begin: usize, mut best: impl FnMut(usize, Found)) {
        let end = begin + self.plain.len() / K;
        self.parts.clear();
        for (a, b, from) in blocks(begin, end) {
            let (m, wide, at) = (b - a, b - from, self.parts.len());
            self.parts.resize(at + m * wide, 0.0);
            let parts = &mut self.parts[at..];
            let here = (a - begin) * K..(b - begin) * K;
            exact(&self.q[here.clone()], false, &self.k[from * K..b * K], true, m, K, wide, false, parts);
            for (i, p) in parts.chunks_exact_mut(wide).enumerate() {
                let (t, own) = (a + i - begin, a + i - from);
                p[own] = self.nobody[t];
                shares(&mut p[..=own]);
                self.nobody[t] = p[own];
                p[own..].fill(0.0);
                let top = p[..own].iter().fold(0f32, |a, &b| if b > a { b } else { a });
                if top > SURE { if let Some(j) = p[..own].iter().position(|&x| x == top) { best(t, Found { place: (from + j) as u32, share: top }); } }
            }
            exact(parts, false, &self.v[from * K..b * K], false, m, wide, K, false, &mut self.out[here]);
        }
    }
    /// Adds to `far` how the attention of the last places is spread, nobody first.
    fn measure(&self, begin: usize, far: &mut [f64; FAR.len() + 1]) {
        let mut at = 0;
        for (a, b, from) in blocks(begin, begin + self.nobody.len()) {
            for i in a..b {
                far[0] += self.nobody[i - begin] as f64;
                let row = &self.parts[at + (i - a) * (b - from)..][..i - from];
                for (j, &p) in row.iter().enumerate() { let away = i - from - j; far[1 + FAR.iter().position(|&f| away <= f).unwrap()] += p as f64; }
            }
            at += (b - a) * (b - from);
        }
    }
    /// From the gradient at what came out to those at questions, keys and answers, and at the scores of nobody.
    fn find_back(&self, g_out: &[f32], g_q: &mut [f32], g_k: &mut [f32], g_v: &mut [f32], g_s: &mut Vec<f32>) -> Vec<f32> {
        let (n, mut at, mut g_nobody) = (g_out.len() / K, 0, vec![]);
        for x in [&mut *g_k, &mut *g_v] { x.fill(0.0); }
        for (a, b, from) in blocks(0, n) {
            let (m, wide) = (b - a, b - from);
            let parts = &self.parts[at..at + m * wide];
            at += m * wide;
            exact(parts, true, &g_out[a * K..b * K], false, wide, m, K, true, &mut g_v[from * K..b * K]);
            let g_s = room(g_s, m * wide);
            exact(&g_out[a * K..b * K], false, &self.v[from * K..b * K], true, m, K, wide, false, g_s);
            for (i, (p, g)) in parts.chunks_exact(wide).zip(g_s.chunks_exact_mut(wide)).enumerate() {
                let own = a + i - from;
                let mean: f32 = p[..own].iter().zip(&g[..own]).map(|(p, g)| p * g).sum();
                for (g, p) in g[..own].iter_mut().zip(p) { *g = SHARP * p * (*g - mean); }
                g[own..].fill(0.0);
                g_nobody.push(-SHARP * self.nobody[a + i] * mean);
            }
            exact(g_s, false, &self.k[from * K..b * K], false, m, wide, K, false, &mut g_q[a * K..b * K]);
            exact(g_s, true, &self.q[a * K..b * K], false, wide, m, K, true, &mut g_k[from * K..b * K]);
        }
        g_nobody
    }
}

/// Scores are divided by the root of the numbers of a key.
const SHARP: f32 = 0.176_776_7;
/// The scores become parts that are 1 together.
fn shares(x: &mut [f32]) {
    let top = x.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
    for x in x.iter_mut() { *x = fexp(SHARP * (*x - top)); }
    let part = 1.0 / x.iter().sum::<f32>();
    for x in x.iter_mut() { *x *= part; }
}
