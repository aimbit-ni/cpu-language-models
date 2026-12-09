//! Answers of a finished market, and its file. 1 stream on 1 thread, the dense weights have 8 bits. Python calls it (`market.py`).
//!
//! Here an ID is the one of GPT-2. The market has 2 more in front: 0 ends a document, 1 starts one. Both are the ID between 2 documents of GPT-2.

use crate::desk::{Desk, Market, Quick};
use crate::rules::Rules;
use std::ffi::{c_char, CStr};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::time::Instant;
use crate::meaning::MEANING;
use crate::tree::FIRST;
use crate::text::{NONE, VOCAB};

/// IDs of GPT-2, and the one between 2 documents.
const IDS: usize = 50257;
const BETWEEN: u32 = 50256;
const START: u16 = 1;

fn inside(id: u32) -> u16 { if id == BETWEEN { START } else { id as u16 + 2 } }
/// `None`: this number belongs to no ID.
fn outside(id: u16) -> Option<u32> { if id < 2 { Some(BETWEEN) } else { Some(id as u32 - 2).filter(|&y| y < BETWEEN) } }

/// The bytes of plain numbers.
fn bytes<T: Copy>(x: &mut [T]) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, std::mem::size_of_val(x)) } }

impl Market {
    /// Everything that an answer needs. `given`: the settings of the run, they go into FILE.shape, without the names of files.
    pub fn save(&self, file: &str, given: &[String]) {
        assert!(self.rules.plus == 0, "a market with + and - alone cannot be saved");
        let mut o = BufWriter::with_capacity(1 << 22, File::create(file).unwrap());
        o.write_all(&(self.growth.rounds() as u32).to_le_bytes()).unwrap();
        o.write_all(bytes(&mut self.place.clone())).unwrap();
        for x in self.numbers() { o.write_all(x).unwrap(); }
        o.flush().unwrap();
        let shape: Vec<&str> = given.iter().map(|x| x.as_str()).filter(|x| !["TEXT=", "PANEL=", "SAVE=", "PLACES=", "BOUNDS="].iter().any(|n| x.starts_with(n))).collect();
        std::fs::write(format!("{file}.shape"), shape.join("\n")).unwrap();
    }
    pub fn open(file: &str) -> Market {
        let shape = std::fs::read_to_string(format!("{file}.shape")).unwrap_or_else(|e| panic!("{file}.shape: {e}"));
        let mut i = File::open(file).unwrap_or_else(|e| panic!("{file}: {e}"));
        let (mut rounds, mut place) = ([0u8; 4], vec![0u16; VOCAB]);
        i.read_exact(&mut rounds).unwrap();
        i.read_exact(bytes(&mut place)).unwrap();
        let m = Market::new(&vec![1; VOCAB], &vec![0.0; VOCAB * MEANING], place, Rules::read(&shape.lines().map(String::from).collect::<Vec<_>>()));
        m.growth.grow_to(u32::from_le_bytes(rounds) as usize);
        for x in m.numbers() { i.read_exact(x).unwrap(); }
        assert!(i.read(&mut [0u8; 4]).unwrap() == 0, "{file} has another shape");
        m
    }
    /// All learned numbers that an answer needs, as bytes.
    #[allow(clippy::mut_from_ref)]
    fn numbers(&self) -> Vec<&mut [u8]> {
        let mut all: Vec<&mut [u8]> = [self.dense.w.all(), self.faces.rows.all(), self.topic.rows.all(), self.notebook.rows.all()].into_iter().chain(self.prices.numbers()).chain(self.traders.numbers()).map(bytes).collect();
        if let Some(h) = &self.hands { all.extend([bytes(h.turns.all()), bytes(h.values.all())]); }
        all.push(bytes(self.traders.people()));
        all
    }
}

/// A market that is ready to answer. `id_at`: the ID at every place of the output tree.
pub struct Answerer { market: Market, quick: Quick, id_at: Vec<u16> }
impl Answerer {
    pub fn new(market: Market) -> Self {
        let mut id_at = vec![0; VOCAB];
        for (y, &p) in market.place.iter().enumerate() { id_at[p as usize] = y as u16; }
        Answerer { quick: Quick::new(&market), market, id_at }
    }
}

/// A text that is being read.
struct Stream<'a> { a: &'a Answerer, desk: Desk }
impl<'a> Stream<'a> {
    fn new(a: &'a Answerer) -> Self { Stream { a, desk: Desk::new() } }
    /// Goes on with `ids`. Before the start of a document everything is forgotten, as while learning. `at`: called after every document with the place of its first ID and how many it has.
    fn read(&mut self, ids: &[u16], mut at: impl FnMut(&Self, usize, usize)) {
        let mut begin = 0;
        while begin < ids.len() {
            let end = (begin + 1..ids.len()).find(|&i| ids[i] == START).unwrap_or(ids.len());
            if ids[begin] == START { self.desk.forget(); }
            let places: Vec<u16> = ids[begin..end].iter().map(|&y| self.a.market.place[y as usize]).collect();
            self.desk.answer(&self.a.market, Some(&self.a.quick), &places, &vec![NONE; places.len()], false);
            at(self, begin, end - begin);
            begin = end;
        }
    }
    /// The shares of the branches of a level, on the way to a place of the tree, after the ID `t` of those that were read last.
    fn shares(&self, t: usize, level: usize, place: u16) -> Vec<f64> {
        let x = self.desk.scores(&self.a.market, &self.a.quick, t, level, place);
        let top = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let x: Vec<f64> = x.iter().map(|x| ((x - top) as f64).exp()).collect();
        let sum: f64 = x.iter().sum();
        x.iter().map(|x| x / sum).collect()
    }
    fn of_inside(&self, t: usize, id: u16) -> f64 {
        let place = self.a.market.place[id as usize];
        let branches = [place >> 10, place >> 5 & 31, place & 31];
        (0..3).map(|l| self.shares(t, l, place)[branches[l] as usize]).product()
    }
    /// The probability of 1 ID.
    fn probability(&self, t: usize, id: u32) -> f64 { if id == BETWEEN { self.of_inside(t, 0) + self.of_inside(t, 1) } else { self.of_inside(t, inside(id)) } }
    /// The probabilities of all IDs.
    fn distribution(&self, t: usize, out: &mut [f64]) {
        let mut free = 0.0;
        out.fill(0.0);
        let first = self.shares(t, 0, 0);
        for a in 0..FIRST {
            let second = self.shares(t, 1, (a << 10) as u16);
            for b in 0..32 {
                let node = a << 10 | b << 5;
                for (c, p) in self.shares(t, 2, node as u16).into_iter().enumerate() {
                    let p = first[a] * second[b] * p;
                    match outside(self.a.id_at[node | c]) { Some(id) => out[id as usize] += p, None => free += p }
                }
            }
        }
        out.iter_mut().for_each(|x| *x /= 1.0 - free);
    }
    /// 1 ID by chance, with 1 even number from 0 to 1.
    fn draw(&self, t: usize, mut u: f64) -> u32 {
        let a = pick(&mut u, &self.shares(t, 0, 0));
        let b = pick(&mut u, &self.shares(t, 1, (a << 10) as u16));
        let node = a << 10 | b << 5;
        outside(self.a.id_at[node | pick(&mut u, &self.shares(t, 2, node as u16))]).unwrap_or(BETWEEN)
    }
    fn most_probable(&self, t: usize) -> u32 {
        let mut all = vec![0f64; IDS];
        self.distribution(t, &mut all);
        (0..IDS).fold(0, |a, b| if all[b] > all[a] { b } else { a }) as u32
    }
}

/// Which of the things with the probabilities `p` the number `u` meets. Afterwards `u` is even between 0 and 1 again.
fn pick(u: &mut f64, p: &[f64]) -> usize {
    let (mut sum, mut last) = (0.0, (0, 0.0, 1.0));
    for (at, &x) in p.iter().enumerate().filter(|x| *x.1 > 0.0) {
        last = (at, sum, x);
        if *u < sum + x { break; }
        sum += x;
    }
    *u = ((*u - last.1) / last.2).clamp(0.0, 1.0 - 1e-12);
    last.0
}

/// Up to `out.len()` new IDs, by chance with `uniforms`, or the most probable ones without. Ends behind the end of a document, or before it without chance. Returns how many there are,
/// and the seconds to the first one.
fn answer(a: &Answerer, ids: &[u32], uniforms: Option<&[f64]>, out: &mut [u32]) -> (usize, f64) {
    let (start, mut first, mut s, mut last, mut n) = (Instant::now(), 0.0, Stream::new(a), 0, 0);
    s.read(&ids.iter().map(|&y| inside(y)).collect::<Vec<_>>(), |_, _, n| last = n - 1);
    while n < out.len() {
        let id = uniforms.map_or_else(|| s.most_probable(last), |u| s.draw(last, u[n]));
        if n == 0 { first = start.elapsed().as_secs_f64(); }
        if id == BETWEEN && uniforms.is_none() { break; }
        out[n] = id;
        n += 1;
        if id == BETWEEN { break; }
        if n < out.len() { s.read(&[inside(id)], |_, _, _| ()); last = 0; }
    }
    (n, first)
}

// What Python calls. It gives arrays of the lengths named here.
unsafe fn list<'a, T>(p: *const T, n: usize) -> &'a [T] { std::slice::from_raw_parts(p, n) }
unsafe fn read_ids(ids: *const u32, n: usize) -> Vec<u16> { list(ids, n).iter().map(|&y| inside(y)).collect() }

/// # Safety
/// `file` is a C string.
#[no_mangle]
pub unsafe extern "C" fn mk_open(file: *const c_char) -> *mut Answerer {
    crate::math::HALF.store(true, std::sync::atomic::Ordering::Relaxed);
    Box::into_raw(Box::new(Answerer::new(Market::open(CStr::from_ptr(file).to_str().unwrap()))))
}
/// How many numbers are stored.
/// # Safety
/// `a` comes from `mk_open`, here and below.
#[no_mangle]
pub unsafe extern "C" fn mk_weights(a: *const Answerer) -> u64 { (*a).market.numbers().iter().map(|x| x.len() as u64 / 4).sum() }
/// The probability of the next ID after every ID but the last: n - 1 numbers. With `token` (not u32::MAX) that of this ID after every ID: n numbers.
/// # Safety
/// `ids`: n numbers, `out`: n - 1 or n.
#[no_mangle]
pub unsafe extern "C" fn mk_probabilities(a: *const Answerer, ids: *const u32, n: usize, token: u32, out: *mut f64) {
    let (given, answers) = (list(ids, n), if token == u32::MAX { n - 1 } else { n });
    let out = std::slice::from_raw_parts_mut(out, answers);
    Stream::new(&*a).read(&read_ids(ids, answers), |s, begin, n| for t in 0..n { out[begin + t] = s.probability(t, if token == u32::MAX { given[begin + t + 1] } else { token }); });
}
/// The loss of the last ID.
/// # Safety
/// `ids`: n numbers, at least 2.
#[no_mangle]
pub unsafe extern "C" fn mk_last(a: *const Answerer, ids: *const u32, n: usize) -> f64 {
    let (mut p, wanted) = (0.0f64, list(ids, n)[n - 1]);
    Stream::new(&*a).read(&read_ids(ids, n - 1), |s, begin, k| if begin + k == n - 1 { p = s.probability(k - 1, wanted) });
    -p.max(1e-300).ln()
}
/// The probabilities of all IDs after the last one: 50,257 numbers.
/// # Safety
/// `ids`: n numbers, `out`: 50,257.
#[no_mangle]
pub unsafe extern "C" fn mk_distribution(a: *const Answerer, ids: *const u32, n: usize, out: *mut f64) {
    let out = std::slice::from_raw_parts_mut(out, IDS);
    Stream::new(&*a).read(&read_ids(ids, n), |s, begin, k| if begin + k == n { s.distribution(k - 1, out) });
}
/// See `answer`. Without `uniforms` (null) the most probable IDs. `first`: the seconds to the first new ID.
/// # Safety
/// `ids`: n numbers, `uniforms` and `out`: `most` numbers.
#[no_mangle]
pub unsafe extern "C" fn mk_answer(a: *const Answerer, ids: *const u32, n: usize, uniforms: *const f64, most: usize, out: *mut u32, first: *mut f64) -> usize {
    let (new, seconds) = answer(&*a, list(ids, n), (!uniforms.is_null()).then(|| list(uniforms, most)), std::slice::from_raw_parts_mut(out, most));
    *first = seconds;
    new
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desk::tests::{next, taught};

    /// A market from its file gives the probabilities of the learning program, whether the IDs come at once or 1 by 1, and all of them together are 1.
    #[test]
    fn the_file_answers_like_the_market() {
        let (m, places) = taught(&["POINT=1"]);
        let file = std::env::temp_dir().join(format!("market-{}", std::process::id())).to_str().unwrap().to_string();
        let given = ["ROOM=14", "KNOCKS=0", "EVEN_STEP=0", "OFFICES=2"].map(String::from);
        m.save(&file, &given);
        let mut desk = Desk::new();
        desk.read(&m, &places, &next(&places), false);
        let wanted: Vec<f64> = desk.deals.losses.iter().map(|l| (-l).exp()).collect();
        let a = Answerer::new(Market::open(&file));
        for end in ["", ".shape"] { std::fs::remove_file(format!("{file}{end}")).unwrap(); }
        // In the test an ID is its own place. All of these IDs are over 1, so no document starts.
        let same = |t: usize, got: f64| assert!((got - wanted[t]).abs() < 0.1 * wanted[t] + 1e-4, "{t}: {got} {}", wanted[t]);
        Stream::new(&a).read(&places, |s, _, n| for t in 0..n - 1 { same(t, s.of_inside(t, places[t + 1])) });
        let mut s = Stream::new(&a);
        for t in 0..places.len() - 1 { s.read(&places[t..t + 1], |_, _, _| ()); same(t, s.of_inside(0, places[t + 1])); }
        let mut all = vec![0.0; IDS];
        s.distribution(0, &mut all);
        assert!((all.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
    /// With many numbers every thing comes as often as its probability says.
    #[test]
    fn picks_by_probability() {
        let (p, mut count) = ([0.1, 0.0, 0.6, 0.3], [0; 4]);
        for i in 0..1000 { let mut u = (i as f64 + 0.5) / 1000.0; count[pick(&mut u, &p)] += 1; assert!((0.0..1.0).contains(&u)); }
        assert_eq!(count, [100, 0, 600, 300]);
    }
}
