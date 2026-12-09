//! The traders. Each one works for 1 signal and holds shares in D qualities. An ID has a profile of these qualities (`prices.rs`), so who buys a quality lifts all IDs
//! that have it. The money of a trader decides whether it lives: who earns less than rent and pressure is bankrupt, and its place goes to the next one who asks.

use crate::rules::Rules;
use crate::signals::{origin, KINDS, ORIGINS};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use crate::math::{axpy, dot, mean_square, prefetch};

/// Qualities, the numbers of a thought.
pub const D: usize = if cfg!(feature = "wide") { 256 } else if cfg!(feature = "narrow") { 64 } else { 128 };
/// Steps of how experienced a trader is.
const EXPERIENCE: usize = 16;
/// Places that a new trader can choose from.
const WAYS: usize = 4;
const DOOR: usize = 1 << 24;
/// What a trader earns on average forgets deals after about so many. Before the first few deals others hope for the best.
const LONG: f32 = 2000.0;
const HOPE: f32 = 0.03;
const YOUNG: f32 = 6.0;
/// A busy trader moves only after every 8th deal, else all threads wait for its memory.
const BUSY: f32 = 50_000.0;
pub const NOBODY: u32 = u32::MAX;

/// Numbers that all threads read and write without locks. 2 threads at the same place can lose a small change, which does no harm here.
pub struct Shared<T>(UnsafeCell<Vec<T>>);
// SAFETY: only plain numbers lie here, and no one relies on a change of another thread arriving.
unsafe impl<T: Send> Sync for Shared<T> {}
#[allow(clippy::mut_from_ref)]
impl<T> Shared<T> {
    pub fn new(x: Vec<T>) -> Self { Shared(UnsafeCell::new(x)) }
    #[inline(always)]
    pub fn all(&self) -> &mut [T] { unsafe { &mut *self.0.get() } }
    #[inline(always)]
    pub fn at(&self, i: usize) -> &mut T { &mut self.all()[i] }
    #[inline(always)]
    pub fn row(&self, i: usize, wide: usize) -> &mut [T] { &mut self.all()[i * wide..(i + 1) * wide] }
}

#[inline(always)]
pub fn mix(x: u64) -> u64 { let x = (x ^ x >> 31).wrapping_mul(0x9E37_79B9_7F4A_7C15); let x = (x ^ x >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9); x ^ x >> 32 }

/// `moved`: how much its row was moved so far. `origin`: where its signal comes from. `earns`: the mean profit per deal, with what the buyers of its signal pay.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Trader { name: u32, money: f32, deals: f32, earns: f32, moved: f32, origin: u32, rest: [u32; 2] }

/// A signal at a place of the text, the trader who works for it (or `NOBODY`), and where its 2 sellers stand in the list of single signals.
#[derive(Clone, Copy)]
pub struct Signal { pub name: u64, pub kind: u8, pub trader: u32, pub sellers: [u32; 2] }
impl Signal { pub fn new(name: u64, kind: usize) -> Self { Signal { name, kind: kind as u8, trader: NOBODY, sellers: [NOBODY; 2] } } }

/// All signals of a text. Those of place `t` lie from `from[t]` to `from[t + 1]`.
#[derive(Default)]
pub struct Crowd { pub list: Vec<Signal>, pub from: Vec<usize> }
impl Crowd {
    pub fn clear(&mut self) { self.list.clear(); self.from.clear(); self.from.push(0); }
    /// The signals of 1 more place are complete.
    pub fn next(&mut self) { self.from.push(self.list.len()); }
    pub fn of(&self, t: usize) -> std::ops::Range<usize> { self.from[t]..self.from[t + 1] }
}

/// What 1 thread needs to pay everyone: the profits, and per kind of trust the sum of what it was worth and of the squares.
pub struct Till { pub paid: Vec<f32>, trust: Vec<[f32; 2]>, lot: u32 }
impl Till { pub fn new() -> Self { Till { paid: vec![], trust: vec![[0.0; 2]; KINDS * EXPERIENCE], lot: 1 } } }

/// What the market would lose without a trader. `x`: what a little more of his shares would have earned. When he holds just enough that is 0 on average, because the
/// price knows what he knows. Half of the square is what he has brought into the price (on average over many deals the squares measure how much the price bends).
#[inline(always)]
fn missed(x: f32, r: &Rules) -> f32 { if r.missed { x + 0.5 * x * x } else { x } }

pub struct Traders {
    list: Shared<Trader>,
    rows: Shared<f32>,
    door: Shared<u8>,
    /// How much a trader counts, by the kind of its signal and its experience.
    trust: Shared<f32>,
    trust_moved: Shared<f32>,
    places: u64,
    pub opened: AtomicUsize,
    pub bankrupt: AtomicUsize,
    /// Per origin: how many signals there were while learning, how many of them had no trader, and how many traders opened.
    came: [[AtomicUsize; 3]; ORIGINS.len()],
}

impl Traders {
    pub fn new(r: &Rules) -> Self {
        let n = 1usize << r.room;
        Traders { list: Shared::new(vec![Trader::default(); n]), rows: Shared::new(vec![0.0; n * D]), door: Shared::new(vec![0; DOOR]), trust: Shared::new(vec![1.0; KINDS * EXPERIENCE]),
            trust_moved: Shared::new(vec![1.0; KINDS * EXPERIENCE]), places: (n / WAYS) as u64 - 1, opened: AtomicUsize::new(0), bankrupt: AtomicUsize::new(0), came: Default::default() }
    }
    #[inline(always)]
    fn first(&self, name: u64) -> usize { (mix(name) & self.places) as usize * WAYS }
    pub fn all_rows(&self) -> &[f32] { self.rows.all() }
    /// What an answer needs: the rows and the trust, and who works where.
    pub fn numbers(&self) -> [&mut [f32]; 2] { [self.rows.all(), self.trust.all()] }
    #[allow(clippy::mut_from_ref)]
    pub fn people(&self) -> &mut [Trader] { self.list.all() }
    #[cfg(test)]
    pub fn row_of(&self, t: u32) -> &mut [f32] { self.rows.row(t as usize, D) }

    #[cfg(test)]
    pub fn change_all_but(&self, t: u32) { for (i, row) in self.rows.all().chunks_exact_mut(D).enumerate() { if i != t as usize { row.iter_mut().for_each(|x| *x = 1.0 - *x); } } }

    /// Who works for the signals from place `from` of the list on. `learn`: if there is nobody, somebody asks for one.
    pub fn find(&self, crowd: &mut Crowd, from: usize, learn: Option<&Rules>) {
        let mut count = [[0; 3]; ORIGINS.len()];
        for i in from..crowd.list.len() {
            if let Some(s) = crowd.list.get(i + 12) {
                let first = self.first(s.name);
                // SAFETY: a hint that never fails.
                unsafe { std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) self.list.at(first) as *const Trader, options(nostack, readonly)); }
            }
            let o = origin(crowd.list[i].kind);
            let (trader, new) = self.find_one(crowd.list[i].name, o as u32, learn);
            crowd.list[i].trader = trader;
            count[o][0] += 1;
            count[o][1] += (trader == NOBODY || new) as usize;
            count[o][2] += new as usize;
        }
        if learn.is_some() { for (all, here) in self.came.iter().zip(count) { for (a, n) in all.iter().zip(here) { if n > 0 { a.fetch_add(n, Relaxed); } } } }
    }
    /// The trader, and whether it has just opened.
    #[inline(always)]
    fn find_one(&self, name: u64, origin: u32, learn: Option<&Rules>) -> (u32, bool) {
        let (first, short) = (self.first(name), (mix(name) >> 32) as u32 | 1);
        for i in first..first + WAYS { if self.list.at(i).name == short { return (i as u32, false); } }
        let t = learn.map_or(NOBODY, |r| self.open(first, short, name, origin, r));
        (t, t != NOBODY)
    }
    /// After a few times somebody may open, when a place is empty or its owner is bankrupt.
    #[inline(never)]
    fn open(&self, first: usize, short: u32, name: u64, origin: u32, r: &Rules) -> u32 {
        let knocks = self.door.at((mix(name) >> 24) as usize & (DOOR - 1));
        if *knocks < r.knocks { *knocks += 1; return NOBODY; }
        let mut poorest = first;
        for i in first..first + WAYS {
            let t = self.list.at(i);
            if t.name == 0 { poorest = i; break; }
            t.money -= r.pressure;
            if t.money < self.list.at(poorest).money { poorest = i; }
        }
        let t = self.list.at(poorest);
        if t.name != 0 {
            if t.money >= 0.0 { return NOBODY; }
            self.bankrupt.fetch_add(1, Relaxed);
        }
        self.rows.row(poorest, D).fill(0.0);
        self.opened.fetch_add(1, Relaxed);
        *t = Trader { name: short, money: r.entry, origin, ..Default::default() };
        poorest as u32
    }
    /// 1 line per origin: how many signals came, asked and opened while learning, how many traders are there now, and what they have together.
    pub fn origins(&self) -> Vec<String> {
        let mut now = [(0usize, 0f64); ORIGINS.len()];
        for t in self.list.all().iter().filter(|t| t.name != 0) { let n = &mut now[t.origin as usize]; n.0 += 1; n.1 += t.money as f64; }
        ORIGINS.iter().zip(&self.came).zip(now).map(|((name, came), (there, money))| {
            let [signals, asked, opened] = [0, 1, 2].map(|i| came[i].load(Relaxed));
            format!("{{\"origin\": \"{name}\", \"signals\": {signals}, \"asked\": {asked}, \"opened\": {opened}, \"there\": {there}, \"money\": {money:.0}}}")
        }).collect()
    }
    /// What others think that the trader earns per deal. Nobody earns nothing.
    #[inline(always)]
    pub fn earns(&self, trader: u32) -> f32 { if trader == NOBODY { return 0.0; } let t = self.list.at(trader as usize); if t.deals < YOUNG { HOPE } else { t.earns } }
    #[inline(always)]
    fn trust_at(&self, kind: u8, deals: f32) -> usize { kind as usize * EXPERIENCE + (deals as u32 + 1).ilog2().min(EXPERIENCE as u32 - 1) as usize }

    /// Everyone who is awake adds his row to the sum of his place.
    pub fn speak(&self, crowd: &Crowd, h: &mut [f32]) {
        for (t, h) in h.chunks_exact_mut(D).enumerate() {
            for s in &crowd.list[crowd.of(t)] {
                if s.trader != NOBODY { axpy(h, *self.trust.at(self.trust_at(s.kind, self.list.at(s.trader as usize).deals)), self.rows.row(s.trader as usize, D)); }
            }
            if t + 3 < crowd.from.len() - 1 { for s in &crowd.list[crowd.of(t + 2)] { if s.trader != NOBODY { prefetch(self.rows.row(s.trader as usize, D)); } } }
        }
    }

    /// The text is over. `g`: what 1 more of every quality would have cost at every place. Everyone is paid and moves his row. `till.paid`: the profits, 1 per signal.
    pub fn learn(&self, crowd: &Crowd, g: &[f32], r: &Rules, left: f32, till: &mut Till) {
        till.paid.clear();
        till.paid.resize(crowd.list.len(), 0.0);
        for (t, g) in g.chunks_exact(D).enumerate() {
            let size = mean_square(g);
            if size == 0.0 { continue; }
            if t + 3 < crowd.from.len() - 1 { for s in &crowd.list[crowd.of(t + 2)] { if s.trader != NOBODY { prefetch(self.rows.row(s.trader as usize, D)); } } }
            for i in crowd.of(t) {
                let s = crowd.list[i];
                if s.trader == NOBODY { continue; }
                let (trader, row) = (self.list.at(s.trader as usize), self.rows.row(s.trader as usize, D));
                let (k, worth) = (self.trust_at(s.kind, trader.deals), -dot(row, g));
                let trust = *self.trust.at(k);
                till.paid[i] = missed(trust * worth, r);
                till.trust[k][0] += worth;
                till.trust[k][1] += worth * worth;
                if trader.deals > BUSY { till.lot = till.lot.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); if till.lot >> 29 != 0 { continue; } }
                trader.money += till.paid[i] - r.rent;
                trader.deals += 1.0;
                trader.moved += trust * trust * size;
                axpy(row, -left * r.row_step * trust / (1e-2 + trader.moved).sqrt(), g);
            }
        }
        // With only + everyone counts 1.
        if r.plus & 4 > 0 { return; }
        for (k, t) in till.trust.iter_mut().enumerate().filter(|x| x.1[1] > 0.0) {
            let moved = self.trust_moved.at(k);
            *moved += t[1];
            *self.trust.at(k) += left * r.trust_step * 0.1 * t[0] / moved.sqrt();
            *t = [0.0; 2];
        }
    }
    /// Signals that were made of others pay a part of their profit to the 2 sellers.
    pub fn pay_sellers(&self, made: &Crowd, made_paid: &[f32], paid: &mut [f32], r: &Rules) {
        for (s, p) in made.list.iter().zip(made_paid) { for seller in s.sellers { if seller != NOBODY { paid[seller as usize] += 0.5 * r.royalty * p; } } }
    }
    /// What everyone earns on average.
    pub fn remember(&self, crowd: &Crowd, paid: &[f32]) {
        for (s, p) in crowd.list.iter().zip(paid).filter(|x| x.0.trader != NOBODY) { let t = self.list.at(s.trader as usize); t.earns += (p - t.earns) / t.deals.clamp(1.0, LONG); }
    }
    /// Only the richest traders stay: this part of the places that there are. Returns how many that are.
    pub fn send_away(&self, stay: f64) -> usize {
        let mut money: Vec<f32> = self.list.all().iter().filter(|t| t.name != 0).map(|t| t.money).collect();
        money.sort_unstable_by(|a, b| b.total_cmp(a));
        let least = money[((self.list.all().len() as f64 * stay) as usize).min(money.len() - 1)];
        for t in self.list.all() { if t.money < least { t.name = 0; } }
        self.list.all().iter().filter(|t| t.name != 0).count()
    }
    /// The part of all that was earned that belongs to the richest 1% and 10% of the traders.
    pub fn richest(&self, r: &Rules) -> [f64; 2] {
        let mut money: Vec<f64> = self.list.all().iter().filter(|t| t.name != 0).map(|t| (t.money - r.entry).max(0.0) as f64).collect();
        money.sort_unstable_by(|a, b| b.total_cmp(a));
        let all: f64 = money.iter().sum();
        [100, 10].map(|k| money[..money.len() / k].iter().sum::<f64>() / all.max(1e-9))
    }
    /// How many traders there are, and how many of them have more money than at the start.
    pub fn alive(&self, r: &Rules) -> (usize, usize) { self.list.all().iter().filter(|t| t.name != 0).fold((0, 0), |a, t| (a.0 + 1, a.1 + (t.money > r.entry) as usize)) }
}
