//! The notebook. Every place of the text, also in a prompt, keeps 64 accounts. From its ID it works out what goes into each account and how much of the old is kept, so a note
//! can stay for the whole text or be crossed out at once. The second round does the same, but it reads what the first one has written there, so it builds on it.
//! While learning, the errors of all later places go back along the accounts to the place that has written the note.

use crate::even_steps::Grid;
use crate::office::times;
use crate::traders::{Shared, D};
use crate::eight::Matrix;
use crate::math::{axpy, dot, even, even_back, mean_square, mul, noise, sigmoid};
use crate::meaning::MEANING;
use crate::text::VOCAB;

/// Accounts per round, as many as an ID has numbers.
const N: usize = MEANING;
/// The weights of a round: from what a place knows to what is written and what is kept (N x 2N), what is added to both, and from the accounts to the market (N x D).
const IN: usize = N * 2 * N;
const SHIFT: usize = 2 * N;
const ROUND: usize = IN + SHIFT + N * D;
pub fn weights(rounds: usize) -> usize { rounds * ROUND }
/// After so many IDs a note counts half at the start: from the first to the last account.
const HALF: [f32; 2] = [16.0, 512.0];

/// How much of account `d` is kept per ID at the start.
fn kept(d: usize) -> f32 { (-1.0 / (HALF[0] * (HALF[1] / HALF[0]).powf(d as f32 / (N - 1) as f32))).exp2() }

pub fn new_weights(z: &mut u64, rounds: usize) -> Vec<f32> {
    let mut w = vec![];
    for _ in 0..rounds {
        // What is kept depends on the ID only a little at the start.
        let start = noise(z, IN, 1.0 / (N as f32).sqrt());
        w.extend(start.iter().enumerate().map(|(i, x)| if i % (2 * N) < N { *x } else { 0.3 * x }));
        w.extend(vec![0.0; N]);
        w.extend((0..N).map(|d| (kept(d) / (1.0 - kept(d))).ln()));
        w.extend(noise(z, N * D, 0.02));
    }
    w
}
/// The matrices, for the even steps.
pub fn grids(at: usize, rounds: usize) -> Vec<Grid> { (0..rounds).flat_map(|r| { let at = at + r * ROUND; [Grid { at, rows: N, cols: 2 * N }, Grid { at: at + IN + SHIFT, rows: N, cols: D }] }).collect() }

/// The 2 matrices of every round with 8 bits.
pub struct SmallNotes(Vec<[Matrix; 2]>);
impl SmallNotes { pub fn new(w: &[f32]) -> Self { SmallNotes(w.chunks_exact(ROUND).map(|w| [Matrix::new(&w[..IN], N, 2 * N), Matrix::new(&w[IN + SHIFT..], N, D)]).collect()) } }

/// `rows`: what an ID is for the notebook, in the order of the meanings. `lift`: old accounts move slowly and are small, this makes all of them about equally large.
pub struct Notebook { pub rows: Shared<f32>, moved: Shared<f32>, lift: [f32; N] }

/// What 1 thread keeps of 1 round. `x`: what a place knows before it. `inner`: what is written and what is kept. `start`: the accounts before the text that is read now.
/// `said`: the accounts after every place, lifted.
#[derive(Default)]
struct Round { now: Vec<f32>, start: Vec<f32>, x: Vec<f32>, even: Vec<f32>, inverse: Vec<f32>, inner: Vec<f32>, said: Vec<f32>, said_even: Vec<f32>, said_inverse: Vec<f32> }
/// What 1 thread keeps of the notebook of a text. `g_x`: after the way back the gradient at the row of every ID.
#[derive(Default)]
pub struct Pages { rounds: Vec<Round>, g_x: Vec<f32>, g_said: Vec<f32>, g_even: Vec<f32>, g_inner: Vec<f32> }
impl Pages { pub fn forget(&mut self) { for r in &mut self.rounds { r.now.fill(0.0); } } #[cfg(test)] pub fn g_rows(&self) -> &[f32] { &self.g_x } }

impl Notebook {
    /// The rows start with the counted meanings, all with the same size.
    pub fn new(meanings: &[f32], count: &[u32], place: &[u16]) -> Self {
        let all: f32 = count.iter().map(|&n| n as f32).sum();
        let mut mean = [0f32; N];
        for y in 0..VOCAB { axpy(&mut mean, count[y] as f32 / all, &meanings[y * N..(y + 1) * N]); }
        let mut rows = vec![0f32; VOCAB * N];
        for y in 0..VOCAB {
            let v: Vec<f32> = meanings[y * N..(y + 1) * N].iter().zip(&mean).map(|(v, m)| v - m).collect();
            let p = place[y] as usize;
            axpy(&mut rows[p * N..(p + 1) * N], (N as f32 / (dot(&v, &v) + 1e-9)).sqrt(), &v);
        }
        Notebook { rows: Shared::new(rows), moved: Shared::new(vec![1e-2; VOCAB]), lift: std::array::from_fn(|d| (2.0 / (1.0 - kept(d))).sqrt()) }
    }

    /// All places of `ids` write their notes. `h`: what the market holds there, what the accounts say is added. Without it (in a prompt) the notes are only written.
    pub fn write(&self, w: &[f32], small: Option<&SmallNotes>, ids: &[u16], s: &mut Pages, mut h: Option<&mut [f32]>) {
        let n = ids.len();
        s.rounds.resize_with(w.len() / ROUND, Round::default);
        for (k, w) in w.chunks_exact(ROUND).enumerate() {
            let (before, r) = s.rounds.split_at_mut(k);
            let r = &mut r[0];
            for (x, size) in [(&mut r.now, N), (&mut r.x, n * N), (&mut r.even, n * N), (&mut r.inverse, n), (&mut r.inner, n * 2 * N), (&mut r.said, n * N), (&mut r.said_even, n * N), (&mut r.said_inverse, n)] { x.resize(size, 0.0); }
            match before.last() {
                None => for (x, &p) in r.x.chunks_exact_mut(N).zip(ids) { x.copy_from_slice(self.rows.row(p as usize, N)); },
                Some(b) => for ((x, known), said) in r.x.iter_mut().zip(&b.x).zip(&b.said) { *x = known + said; },
            }
            even(&r.x, N, &mut r.even, &mut r.inverse);
            times(small.map(|q| &q.0[k][0]), &r.even, &w[..IN], n, N, 2 * N, false, &mut r.inner);
            r.start.clone_from(&r.now);
            for (inner, said) in r.inner.chunks_exact_mut(2 * N).zip(r.said.chunks_exact_mut(N)) {
                for (x, s) in inner.iter_mut().zip(&w[IN..IN + SHIFT]) { *x += s; }
                let (new, keep) = inner.split_at_mut(N);
                for d in 0..N {
                    keep[d] = sigmoid(keep[d]);
                    r.now[d] = keep[d] * r.now[d] + (1.0 - keep[d]) * new[d];
                    said[d] = self.lift[d] * r.now[d];
                }
            }
            let Some(h) = h.as_deref_mut() else { continue };
            even(&r.said, N, &mut r.said_even, &mut r.said_inverse);
            times(small.map(|q| &q.0[k][1]), &r.said_even, &w[IN + SHIFT..], n, N, D, true, h);
        }
    }

    /// `g`: the gradient at h. `g_w`: that at the weights is added.
    pub fn back(&self, w: &[f32], s: &mut Pages, g: &[f32], g_w: &mut [f32]) {
        let n = g.len() / D;
        s.g_x.clear();
        s.g_x.resize(n * N, 0.0);
        for (x, size) in [(&mut s.g_said, n * N), (&mut s.g_even, n * N), (&mut s.g_inner, n * 2 * N)] { x.resize(size, 0.0); }
        for ((r, w), g_w) in s.rounds.iter().zip(w.chunks_exact(ROUND)).zip(g_w.chunks_exact_mut(ROUND)).rev() {
            mul(&r.said_even, true, g, false, N, n, D, true, &mut g_w[IN + SHIFT..]);
            mul(g, false, &w[IN + SHIFT..], true, n, D, N, false, &mut s.g_even);
            // The round behind it has read the accounts too: what it knows is what was known here and what was said.
            s.g_said.copy_from_slice(&s.g_x);
            even_back(&r.said_even, N, &s.g_even, &r.said_inverse, &mut s.g_said);
            self.along(r, &s.g_said, &mut s.g_inner);
            mul(&r.even, true, &s.g_inner, false, N, n, 2 * N, true, &mut g_w[..IN]);
            for g in s.g_inner.chunks_exact(2 * N) { axpy(&mut g_w[IN..IN + SHIFT], 1.0, g); }
            mul(&s.g_inner, false, &w[..IN], true, n, 2 * N, N, false, &mut s.g_even);
            even_back(&r.even, N, &s.g_even, &r.inverse, &mut s.g_x);
        }
    }
    /// From the last place to the first: what the accounts of a place were worth for it and for all later ones.
    fn along(&self, r: &Round, g_said: &[f32], g_inner: &mut [f32]) {
        let mut later = [0f32; N];
        for t in (0..g_said.len() / N).rev() {
            let (new, keep) = r.inner[t * 2 * N..(t + 1) * 2 * N].split_at(N);
            let (g_new, g_keep) = g_inner[t * 2 * N..(t + 1) * 2 * N].split_at_mut(N);
            for d in 0..N {
                let old = if t == 0 { r.start[d] } else { r.said[(t - 1) * N + d] / self.lift[d] };
                let g = self.lift[d] * g_said[t * N + d] + later[d];
                g_new[d] = g * (1.0 - keep[d]);
                g_keep[d] = g * (old - new[d]) * keep[d] * (1.0 - keep[d]);
                later[d] = g * keep[d];
            }
        }
    }
    pub fn learn(&self, ids: &[u16], s: &Pages, step: f32) {
        for (&p, g) in ids.iter().zip(s.g_x.chunks_exact(N)) {
            let moved = self.moved.at(p as usize);
            *moved += mean_square(g);
            axpy(self.rows.row(p as usize, N), -step / moved.sqrt(), g);
        }
    }
}
