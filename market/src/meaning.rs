//! What an ID means, counted before the training: what stands before and after it in the first IDs of the text. The counts with the most frequent IDs are
//! taken as the log of how much more often than by chance, and their 64 main directions give every ID a vector. These vectors are the start of the ID rows.
//! They also make the output tree: all IDs are cut in 2 halves along the direction in which they differ most, each half again, 16 times. So a branch of the
//! tree holds IDs that stand in similar places. Nothing about the IDs is given by hand.

use crate::math::{axpy, dot};
use crate::text::VOCAB;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Numbers per ID.
pub const MEANING: usize = 64;
const K: usize = MEANING;
/// Frequent IDs that are counted as neighbours, per side.
const C: usize = 1024;
const THREADS: usize = 8;
const PER_THREAD: usize = VOCAB / THREADS;

/// `vectors`: MEANING numbers per ID, length 1. `neighbours`: how many counted neighbours an ID had.
pub struct Meanings { pub vectors: Vec<f32>, neighbours: Vec<f32> }

fn noise(z: &mut u64) -> f32 {
    *z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*z >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

impl Meanings {
    /// `by_count`: all IDs, the most frequent first.
    pub fn count(ids: &[u16], by_count: &[usize]) -> Meanings {
        let (mut counts, neighbours, columns) = count_neighbours(ids, &by_count[..C]);
        more_than_by_chance(&mut counts, &neighbours, &columns);
        let mut vectors = main_directions(&counts);
        for v in vectors.chunks_exact_mut(K) {
            let n = dot(v, v).sqrt().max(1e-6);
            v.iter_mut().for_each(|x| *x /= n);
        }
        Meanings { vectors, neighbours }
    }

    /// The place of every ID in the output tree.
    pub fn plant(&self) -> Vec<u16> {
        let mut order: Vec<usize> = (0..VOCAB).collect();
        let mut size = VOCAB;
        while size > 1 {
            let next = AtomicUsize::new(0);
            let groups: Vec<std::sync::Mutex<&mut [usize]>> = order.chunks_mut(size).map(std::sync::Mutex::new).collect();
            std::thread::scope(|s| {
                for _ in 0..THREADS { s.spawn(|| while let Some(g) = groups.get(next.fetch_add(1, Ordering::Relaxed)) { self.cut(&mut g.lock().unwrap()); }); }
            });
            size /= 2;
        }
        let mut place = vec![0u16; VOCAB];
        order.iter().enumerate().for_each(|(p, &y)| place[y] = p as u16);
        place
    }

    /// Sorts a group so that its halves differ most: along the main direction of its vectors. IDs seen often count more.
    fn cut(&self, group: &mut [usize]) {
        let row = |y: usize| &self.vectors[y * K..(y + 1) * K];
        let weight = |y: usize| (1.0 + self.neighbours[y]).ln();
        let (mut mean, mut sum) = ([0f32; K], 0f32);
        for &y in group.iter() { axpy(&mut mean, weight(y), row(y)); sum += weight(y); }
        mean.iter_mut().for_each(|x| *x /= sum.max(1e-6));
        let mut z = group.len() as u64 + 7;
        let mut direction = [0f32; K];
        direction.iter_mut().for_each(|x| *x = noise(&mut z));
        for _ in 0..12 {
            let mut better = [0f32; K];
            let off = dot(&direction, &mean);
            for &y in group.iter() {
                let p = (dot(row(y), &direction) - off) * weight(y);
                axpy(&mut better, p, row(y));
                axpy(&mut better, -p, &mean);
            }
            let length = dot(&better, &better).sqrt();
            if length < 1e-9 { break; }
            for (d, b) in direction.iter_mut().zip(&better) { *d = b / length; }
        }
        let mut by: Vec<(f32, usize)> = group.iter().map(|&y| (dot(row(y), &direction), y)).collect();
        by.select_nth_unstable_by(group.len() / 2, |a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        group.iter_mut().zip(&by).for_each(|(g, b)| *g = b.1);
    }
}

/// Per ID how often each of the frequent IDs stood before it (C numbers) and after it (C numbers); the sum per ID; the sum per column.
fn count_neighbours(ids: &[u16], frequent: &[usize]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut column = vec![u16::MAX; VOCAB];
    frequent.iter().enumerate().for_each(|(c, &y)| column[y] = c as u16);
    let one_side = |before: bool| {
        let mut m = vec![0f32; VOCAB * C];
        for w in ids.windows(2) {
            let (y, neighbour) = if before { (w[1], w[0]) } else { (w[0], w[1]) };
            let c = column[neighbour as usize];
            if c != u16::MAX { m[y as usize * C + c as usize] += 1.0; }
        }
        m
    };
    let (before, behind) = std::thread::scope(|s| { let t = s.spawn(|| one_side(true)); let behind = one_side(false); (t.join().unwrap(), behind) });
    let (mut counts, mut neighbours, mut columns) = (vec![0f32; VOCAB * 2 * C], vec![0f32; VOCAB], vec![0f32; 2 * C]);
    for y in 0..VOCAB {
        for (side, from) in [&before, &behind].into_iter().enumerate() {
            let from = &from[y * C..(y + 1) * C];
            counts[(2 * y + side) * C..(2 * y + side + 1) * C].copy_from_slice(from);
            for c in 0..C { neighbours[y] += from[c]; columns[side * C + c] += from[c]; }
        }
    }
    (counts, neighbours, columns)
}

/// A count becomes the log of how much more often it is than by chance, 0 when it is not more. Rare counts are trusted less.
fn more_than_by_chance(counts: &mut [f32], neighbours: &[f32], columns: &[f32]) {
    let all: f32 = neighbours.iter().sum();
    std::thread::scope(|s| {
        for (m, neighbours) in counts.chunks_mut(PER_THREAD * 2 * C).zip(neighbours.chunks(PER_THREAD)) {
            s.spawn(move || for (row, n) in m.chunks_exact_mut(2 * C).zip(neighbours) {
                for (x, c) in row.iter_mut().zip(columns).filter(|x| *x.0 > 0.0) { *x = (*x * all / (n * c)).ln().max(0.0) * *x / (*x + 1.0); }
            });
        }
    });
}

/// Every row of `m` along the K directions in which the rows differ most: 3 rounds of multiplying with the matrix and back.
fn main_directions(m: &[f32]) -> Vec<f32> {
    let mut z = 42u64;
    let mut directions: Vec<f32> = (0..2 * C * K).map(|_| noise(&mut z)).collect();
    orthogonal(&mut directions);
    let mut along = vec![0f32; VOCAB * K];
    rows_along(m, &directions, &mut along);
    for _ in 0..3 {
        let sums: Vec<Vec<f32>> = std::thread::scope(|s| {
            let t: Vec<_> = m.chunks(PER_THREAD * 2 * C).zip(along.chunks(PER_THREAD * K)).map(|(m, along)| s.spawn(move || {
                let mut sum = vec![0f32; 2 * C * K];
                for (row, along) in m.chunks_exact(2 * C).zip(along.chunks_exact(K)) {
                    for (c, &x) in row.iter().enumerate().filter(|x| *x.1 != 0.0) { axpy(&mut sum[c * K..(c + 1) * K], x, along); }
                }
                sum
            })).collect();
            t.into_iter().map(|t| t.join().unwrap()).collect()
        });
        directions.fill(0.0);
        sums.iter().for_each(|s| directions.iter_mut().zip(s).for_each(|(a, b)| *a += b));
        orthogonal(&mut directions);
        rows_along(m, &directions, &mut along);
    }
    along
}
fn rows_along(m: &[f32], directions: &[f32], along: &mut [f32]) {
    std::thread::scope(|s| {
        for (m, along) in m.chunks(PER_THREAD * 2 * C).zip(along.chunks_mut(PER_THREAD * K)) {
            s.spawn(move || for (row, along) in m.chunks_exact(2 * C).zip(along.chunks_exact_mut(K)) {
                along.fill(0.0);
                for (c, &x) in row.iter().enumerate().filter(|x| *x.1 != 0.0) { axpy(along, x, &directions[c * K..(c + 1) * K]); }
            });
        }
    });
}
/// The columns of `a` (rows of K numbers) become orthogonal, each of length 1.
fn orthogonal(a: &mut [f32]) {
    for k in 0..K {
        for j in 0..k {
            let p: f32 = a.chunks_exact(K).map(|r| r[k] * r[j]).sum();
            a.chunks_exact_mut(K).for_each(|r| r[k] -= p * r[j]);
        }
        let n = a.chunks_exact(K).map(|r| r[k] * r[k]).sum::<f32>().sqrt().max(1e-12);
        a.chunks_exact_mut(K).for_each(|r| r[k] /= n);
    }
}
