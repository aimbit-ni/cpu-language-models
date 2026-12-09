//! The work of 1 thread. A text goes through the market in these steps, and everything learns only after the text, so nobody earns with a text he is just learning from:
//! (1) The thought of a place starts with the face of its ID. The topic, the notebook and the hands add what they know of the whole text. (2) Rounds that build on each other: every
//! place asks all places before it what they think, traders wake on what was found, and an office puts it all together. After the first round traders also see what the market
//! expects. (3) The prices and the deal. They see what was thought, not the face, so there is no direct way from an ID to the next one.
//!
//! No part looks at the last IDs directly. What stood earlier in the text is known only from the attention, and from the 3 parts that sum up the whole text.

use crate::ahead::{Ahead, Told, AHEAD_WEIGHTS};
use crate::attend::{self, Faces, ATTEND_WEIGHTS};
use crate::even_steps::Grid;
use crate::growth::Growth;
use crate::hands::{self, Hands, Trail, HAND_WEIGHTS};
use crate::notebook::{self, Notebook, Pages, SmallNotes};
use crate::office::{times, Dense, Small, Work, MATRICES, OFFICE};
use crate::points::Offers;
use crate::prices::{Deals, Prices, FIRST_WEIGHTS};
use crate::rules::Rules;
use crate::signals::{self, MOST_ROUNDS};
use crate::topic::{Sums, Topic, SUMS};
use crate::traders::{mix, Crowd, Till, Traders, D, NOBODY};
use crate::eight::Matrix;
use crate::math::{axpy, mean_square, mul, noise};
use crate::tree::FIRST;
use crate::text::NONE;

/// `hands`: only when they are asked.
pub struct Market { pub traders: Traders, pub topic: Topic, pub notebook: Notebook, pub ahead: Ahead, pub hands: Option<Hands>, pub faces: Faces, pub prices: Prices, pub dense: Dense, pub place: Vec<u16>, pub growth: Growth, pub rules: Rules }

/// Where the dense weights lie: the first level of the prices, the way from the topic (SUMS x D), then the offices, the notebook, the aims ahead, the rounds of attention, and the questions for the hands.
const TOPIC: usize = FIRST_WEIGHTS;
const OFFICES: usize = TOPIC + SUMS * D;
fn office(l: usize) -> std::ops::Range<usize> { OFFICES + l * OFFICE..OFFICES + (l + 1) * OFFICE }
fn notes(r: &Rules) -> std::ops::Range<usize> { let from = office(r.offices).start; from..from + notebook::weights(r.notes) }
fn aims(r: &Rules) -> std::ops::Range<usize> { let from = notes(r).end; from..from + AHEAD_WEIGHTS }
fn attends(r: &Rules, l: usize) -> std::ops::Range<usize> { let from = aims(r).end + l * ATTEND_WEIGHTS; from..from + ATTEND_WEIGHTS }
fn hand_asks(r: &Rules) -> std::ops::Range<usize> { let from = attends(r, r.offices).start; from..from + HAND_WEIGHTS }

impl Market {
    /// `count`: how often an ID was seen, `meanings`: its counted meaning, `place`: where it lies in their order.
    pub fn new(count: &[u32], meanings: &[f32], place: Vec<u16>, rules: Rules) -> Self {
        assert!((1..=MOST_ROUNDS).contains(&rules.offices), "1 to {MOST_ROUNDS} rounds");
        assert!(rules.even_step == 0.0 || rules.plus == 0, "even steps are not made for + and - alone");
        let (prices, mut dense) = Prices::new(meanings, count, &place, rules.plus & 2 > 0);
        let mut z = 5u64;
        dense.extend(noise(&mut z, SUMS * D, 0.02));
        for _ in 0..rules.offices { dense.extend(crate::office::new_office(&mut z)); }
        dense.extend(notebook::new_weights(&mut z, rules.notes));
        dense.extend(vec![0.0; AHEAD_WEIGHTS]);
        for _ in 0..rules.offices { dense.extend(attend::new_weights(&mut z)); }
        if rules.hands { dense.extend(hands::new_weights(&mut z)); }
        // The matrices that can take even steps.
        let mut grids: Vec<Grid> = (0..rules.offices).flat_map(|l| crate::office::grids(office(l).start)).chain([Grid { at: TOPIC, rows: SUMS, cols: D }]).collect();
        grids.extend(notebook::grids(notes(&rules).start, rules.notes));
        grids.extend((0..rules.offices).flat_map(|l| attend::grids(attends(&rules, l).start)));
        if rules.hands { grids.push(hands::grid(hand_asks(&rules).start)); }
        // All matrices that can have only +1, 0 and -1: the profiles of the first level row by row, the way from the topic, and the offices.
        let mut signs = vec![];
        if rules.plus & 2 > 0 { signs.extend((0..FIRST).map(|b| b * D..(b + 1) * D)); }
        if rules.plus & 4 > 0 { signs.push(TOPIC..OFFICES); }
        if rules.plus & 1 > 0 { signs.extend((0..rules.offices).flat_map(|l| MATRICES.map(|m| office(l).start + m.start..office(l).start + m.end))); }
        Market {
            traders: Traders::new(&rules), topic: Topic::new(meanings, count, &place, rules.plus & 4 > 0), notebook: Notebook::new(meanings, count, &place), ahead: Ahead::new(meanings, count, &place),
            hands: rules.hands.then(Hands::new), faces: Faces::new(meanings, count, &place), prices, dense: Dense::new(dense, signs, grids), place, growth: Growth::new(&rules), rules,
        }
    }
}

impl Market {
    /// Which parts have numbers that are none any more.
    pub fn broken(&self) -> Vec<&'static str> {
        let mut parts: Vec<(&str, &[f32])> = vec![("dense weights", self.dense.w.all()), ("faces", self.faces.rows.all()), ("topic", self.topic.rows.all()), ("notebook", self.notebook.rows.all()), ("prices", self.prices.all()), ("traders", self.traders.all_rows())];
        if let Some(h) = &self.hands { parts.extend([("turns of the hands", &*h.turns.all()), ("answers of the hands", &*h.values.all())]); }
        parts.into_iter().filter(|p| p.1.iter().any(|x| !x.is_finite())).map(|p| p.0).collect()
    }
    /// How large the matrices of every round are: the root of the mean square and the largest number. Weights that grow without end break the learning sooner or later.
    pub fn sizes(&self) -> String {
        let w = &*self.dense.w.all();
        let show = |name: &str, parts: Vec<std::ops::Range<usize>>| {
            let all = || parts.iter().flat_map(|r| &w[r.clone()]);
            format!("\"{name}\": [{:.3}, {:.2}]", (all().map(|x| (x * x) as f64).sum::<f64>() / all().count() as f64).sqrt(), all().fold(0f32, |a, x| a.max(x.abs())))
        };
        let round = |l: usize| {
            let (asks, works) = (attends(&self.rules, l).start, office(l).start);
            let attention = attend::MATRICES.iter().map(|&(name, part)| show(name, attend::of_all_heads(part).map(|r| asks + r.start..asks + r.end).collect()));
            let office = ["office_in", "office_out"].into_iter().zip(MATRICES).map(|(name, r)| show(name, vec![works + r.start..works + r.end]));
            format!("{{{}}}", attention.chain(office).collect::<Vec<_>>().join(", "))
        };
        (0..self.growth.rounds()).map(round).collect::<Vec<_>>().join(", ")
    }
}

/// The dense weights with 8 bits, for answering.
pub struct Quick { topic: Matrix, notes: SmallNotes, offices: Vec<Small>, first: Matrix }
impl Quick {
    pub fn new(m: &Market) -> Self {
        let w = &*m.dense.w.all();
        Quick { topic: Matrix::new(&w[TOPIC..OFFICES], SUMS, D), notes: SmallNotes::new(&w[notes(&m.rules)]), offices: (0..m.growth.rounds()).map(|l| Small::new(&w[office(l)])).collect(), first: Prices::small(w) }
    }
}

/// At these places all traders are silent, only the one who is always there is not.
fn sleep(asleep: &[bool], crowd: &mut Crowd) {
    for (t, _) in asleep.iter().enumerate().filter(|x| *x.1) { for i in crowd.of(t) { if crowd.list[i].kind != 0 { crowd.list[i].trader = NOBODY; } } }
}

/// The first step of the work after which some numbers were none any more, and its round.
pub type Broke = Option<(&'static str, usize)>;
/// Looks at the numbers `x` after a step. An infinite number or none times 0 is not 0.
fn look_at(x: &[f32], step: &'static str, round: usize, broke: &mut Broke) {
    if broke.is_some() { return; }
    let mut sums = [0f32; 16];
    for x in x.chunks_exact(16) { for (s, x) in sums.iter_mut().zip(x) { *s += x * 0.0; } }
    if sums.iter().any(|s| *s != 0.0) { *broke = Some((step, round)); }
}

pub struct Desk {
    pub broke: Broke,
    /// All IDs of the text so far, and how many rounds there were when it was read last.
    text: Vec<u16>,
    rounds: usize,
    /// Per round the attention, the traders who wake on what it has found, those who wake on 2 finds together, and the office.
    pub attended: [attend::Round; MOST_ROUNDS],
    found: [Crowd; MOST_ROUNDS],
    pairs: [Crowd; MOST_ROUNDS],
    work: [Work; MOST_ROUNDS],
    watchers: Crowd,
    /// Where the attention points.
    offers: Offers,
    faces: Vec<f32>,
    g_faces: Vec<f32>,
    /// Only to measure what the attention brings: nobody asks.
    pub no_attention: bool,
    /// Which part of the run is over.
    pub done: f32,
    pages: Pages,
    trail: Trail,
    /// What is told further ahead than the next ID.
    pub told: Told,
    sums: Sums,
    /// At which places the traders sleep now (empty: nowhere), and the number from which that is drawn. `alone`: they sleep everywhere, for the tests.
    asleep: Vec<bool>,
    lot: u64,
    pub alone: bool,
    pub deals: Deals,
    /// The thoughts with the faces while the rounds go on, afterwards without them. `view`: without them in between, for the traders who watch the price.
    h: Vec<f32>,
    view: Vec<f32>,
    g: Vec<f32>,
    g_topic: Vec<f32>,
    /// The gradient at the dense weights over some texts, and of how many places.
    g_dense: Vec<f32>,
    places: usize,
    till: Till,
    pub awake: u64,
    pub asked: u64,
    /// The sum of the mean squares of what the market holds at a place.
    pub size: f64,
}

impl Desk {
    pub fn new() -> Self {
        Desk {
            broke: None, text: vec![], rounds: 0, attended: Default::default(), found: Default::default(), pairs: Default::default(), work: Default::default(), watchers: Crowd::default(), offers: Offers::default(), faces: vec![], g_faces: vec![],
            no_attention: false, done: 1.0, pages: Pages::default(), trail: Trail::default(), told: Told::default(), sums: Sums::default(), asleep: vec![], lot: 1, alone: false, deals: Deals::default(), h: vec![], view: vec![],
            g: vec![], g_topic: vec![], g_dense: vec![], places: 0, till: Till::new(), awake: 0, asked: 0, size: 0.0,
        }
    }
    /// A new text begins.
    pub fn forget(&mut self) { self.text.clear(); self.sums.now.clear(); self.pages.forget(); self.trail.forget(); self.attended.iter_mut().for_each(|a| a.forget()); }

    /// Goes on reading the text with `ids`. `next`: what came after each of them, or `NONE`, both in the order of the meanings. The losses are in `deals`.
    pub fn read(&mut self, m: &Market, ids: &[u16], next: &[u32], learn: bool) { self.answer(m, None, ids, next, learn) }
    /// The same. `quick`: with weights of 8 bits.
    pub fn answer(&mut self, m: &Market, quick: Option<&Quick>, ids: &[u16], next: &[u32], learn: bool) {
        let (r, n, w, may) = (&m.rules, ids.len(), &*m.dense.w.all(), learn.then_some(&m.rules));
        self.text.extend_from_slice(ids);
        self.rounds = m.growth.rounds();
        self.draw_asleep(n, if self.alone { 1.0 } else if learn { r.pause_at(self.done) } else { 0.0 });
        m.faces.look(ids, &mut self.faces);
        self.h.clone_from(&self.faces);
        if r.topic {
            m.topic.add(ids, &mut self.sums);
            times(quick.map(|q| &q.topic), &self.sums.even, &w[TOPIC..OFFICES], n, SUMS, D, true, &mut self.h);
        }
        look_at(&self.h, "topic", 0, &mut self.broke);
        m.notebook.write(&w[notes(r)], quick.map(|q| &q.notes), ids, &mut self.pages, Some(&mut self.h));
        look_at(&self.h, "notebook", 0, &mut self.broke);
        if let Some(x) = &m.hands { x.turn(ids, &mut self.trail); x.ask(&w[hand_asks(r)], &mut self.trail, &mut self.h); }
        look_at(&self.h, "hands", 0, &mut self.broke);
        for l in 0..self.rounds {
            self.attend(m, l, may);
            look_at(&self.h, "attention and traders", l + 1, &mut self.broke);
            self.work[l].say(&w[office(l)], quick.map(|q| &q.offices[l]), r.plus & 1 > 0, r.way(), &mut self.h);
            look_at(&self.h, "office", l + 1, &mut self.broke);
            if l == 0 && r.watch { self.watch(m, quick, may); }
        }
        for (h, f) in self.h.iter_mut().zip(&self.faces) { *h -= f; }
        self.point(r, next);
        m.prices.deal(w, quick.map(|q| &q.first), &self.h, next, &self.offers, &mut self.deals);
        // While answering nobody asks what comes much later.
        if quick.is_none() && n > 1 { m.ahead.tell(&w[aims(r)], r.ahead, ids, &self.h, &mut self.told); }
        self.asked += n as u64;
        self.size += self.h.chunks_exact(D).map(|h| mean_square(h) as f64).sum::<f64>();
        let watchers = r.watch.then_some(&self.watchers);
        self.awake += self.found[..self.rounds].iter().chain(&self.pairs[..self.rounds]).chain(watchers).map(|c| c.list.iter().filter(|s| s.trader != NOBODY).count() as u64).sum::<u64>();
    }

    /// Every place asks all places before it. Then the traders wake on what was found, alone and in pairs.
    fn attend(&mut self, m: &Market, l: usize, may: Option<&Rules>) {
        let (round, found, pairs, n) = (&mut self.attended[l], &mut self.found[l], &mut self.pairs[l], self.h.len() / D);
        if self.no_attention { round.silence(n); } else { round.say(&m.dense.w.all()[attends(&m.rules, l)], &mut self.h); }
        for c in [&mut *found, &mut *pairs] { c.clear(); }
        for best in &round.best { signals::from_heads(l, if m.rules.traders { best } else { &[None; attend::HEADS] }, &self.text, found); }
        m.traders.find(found, 0, may);
        signals::pairs(l, found, &m.traders, &m.rules, pairs);
        m.traders.find(pairs, 0, may);
        for c in [found, pairs] { sleep(&self.asleep, c); m.traders.speak(c, &mut self.h); }
    }
    /// Traders wake on what the market expects now.
    fn watch(&mut self, m: &Market, quick: Option<&Quick>, may: Option<&Rules>) {
        self.view.clear();
        self.view.extend(self.h.iter().zip(&self.faces).map(|(h, f)| h - f));
        let watchers = &mut self.watchers;
        watchers.clear();
        m.prices.top(m.dense.w.all(), quick.map(|q| &q.first), &self.view, &mut self.deals, |_, top| signals::from_price(top, watchers));
        m.traders.find(watchers, 0, may);
        sleep(&self.asleep, watchers);
        m.traders.speak(watchers, &mut self.h);
    }
    /// The places where the heads point are offers for the price.
    fn point(&mut self, r: &Rules, next: &[u32]) {
        self.offers.clear();
        let rounds = if r.point { &self.attended[..self.rounds] } else { &[] };
        for (t, &next) in next.iter().enumerate() { self.offers.add(rounds.iter().map(|a| &a.best[t]), &self.text, (next != NONE).then_some(next as u16)); }
    }
    /// For answering: the scores of the branches of a level on the way to a place of the tree, after the ID `t` of those that were read last.
    pub fn scores(&self, m: &Market, quick: &Quick, t: usize, level: usize, place: u16) -> Vec<f32> {
        let rounds = if m.rules.point { &self.attended[..self.rounds] } else { &[] };
        let mut offers = Offers::default();
        offers.add(rounds.iter().map(|a| &a.best[t]), &self.text, Some(place));
        let from = offers.from[0];
        m.prices.scores(m.dense.w.all(), Some(&quick.first), &self.h[t * D..(t + 1) * D], level, place, &offers.list[from[level]..from[level + 1]])
    }
    /// Draws the places of the trading pause.
    fn draw_asleep(&mut self, n: usize, part: f32) {
        self.asleep.clear();
        if part > 0.0 { for _ in 0..n { self.lot = mix(self.lot.wrapping_add(0x9E37_79B9)); self.asleep.push((self.lot >> 40) as f32 / (1u64 << 24) as f32 <= part); } }
    }

    /// The way back through the same steps. `pay`: what happens with the gradient at the places where traders have spoken, with those who were made of them, the last ones first.
    fn back(&mut self, m: &Market, next: &[u32], mut pay: impl FnMut(&Crowd, Option<&Crowd>, &[f32], &mut Till)) {
        let (r, n, w) = (&m.rules, next.len(), &*m.dense.w.all());
        self.g.resize(n * D, 0.0);
        self.g.truncate(n * D);
        self.g_dense.resize(w.len(), 0.0);
        m.prices.back(w, &self.h, next, &self.deals, &mut self.g, &mut self.g_dense);
        if n > 1 { m.ahead.back(&w[aims(r)], &self.h, &self.told, &mut self.g, &mut self.g_dense[aims(r)]); }
        for (t, _) in next.iter().enumerate().filter(|x| *x.1 != NONE) { axpy(&mut self.g[t * D..(t + 1) * D], r.hold, &self.h[t * D..(t + 1) * D]); }
        look_at(&self.g, "way back through the prices and aims", 0, &mut self.broke);
        // The faces were taken away before the prices, and stood at the beginning of the thoughts.
        self.g_faces.clear();
        self.g_faces.extend(self.g.iter().map(|g| -g));
        for l in (0..self.rounds).rev() {
            if l == 0 && r.watch { pay(&self.watchers, None, &self.g, &mut self.till); }
            self.work[l].back(&w[office(l)], r.plus & 1 > 0, r.way(), &mut self.g, &mut self.g_dense[office(l)]);
            look_at(&self.g, "way back through the office", l + 1, &mut self.broke);
            pay(&self.found[l], Some(&self.pairs[l]), &self.g, &mut self.till);
            self.attended[l].back(&w[attends(r, l)], &mut self.g, &mut self.g_dense[attends(r, l)]);
            look_at(&self.g, "way back through the attention", l + 1, &mut self.broke);
        }
        if let Some(x) = &m.hands { x.back(&w[hand_asks(r)], &mut self.trail, &mut self.g, &mut self.g_dense[hand_asks(r)]); }
        look_at(&self.g, "way back through the hands", 0, &mut self.broke);
        m.notebook.back(&w[notes(r)], &mut self.pages, &self.g, &mut self.g_dense[notes(r)]);
        if r.topic {
            mul(&self.sums.even, true, &self.g, false, SUMS, n, D, true, &mut self.g_dense[TOPIC..OFFICES]);
            self.g_topic.resize(n * SUMS, 0.0);
            mul(&self.g, false, &w[TOPIC..OFFICES], true, n, D, SUMS, false, &mut self.g_topic);
            m.topic.back(&self.g_topic[..n * SUMS], &mut self.sums);
        }
        for (f, g) in self.g_faces.iter_mut().zip(&self.g) { *f += g; }
        look_at(&self.g_dense, "gradient of the dense weights", 0, &mut self.broke);
        self.places += next.iter().filter(|&&y| y != NONE).count();
    }

    /// The text that was just read is over: everyone is paid and learns. `left`: which part of the steps is still taken.
    pub fn learn(&mut self, m: &Market, ids: &[u16], next: &[u32], left: f32) {
        let r = &m.rules;
        self.back(m, next, |crowd, pairs, g, till| {
            let mut made = vec![];
            if let Some(c) = pairs { m.traders.learn(c, g, r, left, till); m.traders.remember(c, &till.paid); made = std::mem::take(&mut till.paid); }
            m.traders.learn(crowd, g, r, left, till);
            if let Some(c) = pairs { m.traders.pay_sellers(c, &made, &mut till.paid, r); }
            m.traders.remember(crowd, &till.paid);
        });
        // Nothing is learned from broken numbers, so the rest of the market stays as it was.
        if self.broke.is_some() { return; }
        m.prices.learn(&self.h, next, &self.offers, &self.deals, left * r.profile_step, left * r.trust_step);
        if r.topic { m.topic.learn(ids, &self.sums, left * r.topic_step); }
        m.notebook.learn(ids, &self.pages, left * r.topic_step);
        m.faces.learn(ids, &self.g_faces, left * r.topic_step);
        if let Some(x) = &m.hands { x.learn(ids, &self.trail, left, left * r.row_step); }
        if self.places >= 1024 { m.dense.learn(&mut self.g_dense, self.places, left * r.office_step, left * r.even_step); self.places = 0; }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The matrices take plain steps here: for an even one the few texts of a test are too short.
    pub fn small(given: &[&str]) -> Market {
        let given: Vec<String> = given.iter().chain(&["ROOM=14", "KNOCKS=0", "EVEN_STEP=0", "OFFICES=2"]).map(|x| x.to_string()).collect();
        Market::new(&vec![1u32; 65536], &noise(&mut 3, 65536 * 64, 0.12), (0..=u16::MAX).collect(), Rules::read(&given))
    }
    fn text(z: &mut u64, n: usize) -> Vec<u16> { (0..n).map(|_| { *z = mix(*z + 1); 2 + (*z % 60) as u16 * 1000 }).collect() }
    pub fn next(ids: &[u16]) -> Vec<u32> { ids[1..].iter().map(|&y| y as u32).chain([NONE]).collect() }
    /// The loss of the next IDs and of the aims ahead.
    fn all_losses(d: &Desk) -> f64 { d.deals.losses.iter().sum::<f64>() + d.told.loss }
    fn loss(m: &Market, ids: &[u16]) -> f64 { let mut d = Desk::new(); d.read(m, ids, &next(ids), false); all_losses(&d) }
    /// A market that has learned from a few texts.
    pub fn taught(given: &[&str]) -> (Market, Vec<u16>) {
        let (m, mut d, mut z) = (small(given), Desk::new(), 5u64);
        for _ in 0..30 { let t = text(&mut z, 120); d.forget(); d.read(&m, &t, &next(&t), true); d.learn(&m, &t, &next(&t), 1.0); }
        (m, text(&mut z, 40))
    }
    /// The change of the loss when `x` changes a little, against the gradient.
    fn check(m: &Market, t: &[u16], name: String, x: &mut f32, by: f32, want: f32) {
        let old = *x;
        *x = old + by; let up = loss(m, t);
        *x = old - by; let down = loss(m, t);
        *x = old;
        let got = ((up - down) / (2.0 * by) as f64) as f32;
        assert!((got - want).abs() < 0.05 * want.abs().max(0.2), "{name}: small change {got}, gradient {want}");
    }
    /// The numbers of these weights with the biggest gradients. They say most.
    fn biggest(g: &[f32], range: std::ops::Range<usize>, n: usize) -> Vec<usize> {
        let mut by_size: Vec<usize> = range.collect();
        by_size.sort_by(|&a, &b| g[b].abs().total_cmp(&g[a].abs()));
        by_size.truncate(n);
        by_size
    }

    /// No part looks at the last IDs directly. Without the attention and the 3 parts that sum up the whole text, nothing that stood before a place changes its
    /// price. With the attention it does.
    #[test]
    fn only_the_attention_knows_what_stood_before() {
        let (m, t) = taught(&["TOPIC=0", "NOTES=0", "HANDS=0"]);
        let mut other = t.clone();
        other[..20].iter_mut().for_each(|y| *y = y.wrapping_add(3000));
        let losses = |ids: &[u16], no_attention: bool| { let mut d = Desk::new(); d.no_attention = no_attention; d.read(&m, ids, &next(ids), false); d.deals.losses[20..].to_vec() };
        let apart = |no_attention: bool| losses(&t, no_attention).iter().zip(losses(&other, no_attention)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(apart(true) == 0.0, "something else looks at earlier IDs: {}", apart(true));
        assert!(apart(false) > 1e-3, "the attention does not look at earlier IDs: {}", apart(false));
    }

    /// A new round changes no price at first, and then it learns.
    #[test]
    fn a_new_round_says_nothing_at_first() {
        let (m, t) = taught(&["GROW=0.1", "OFFICES=2"]);
        assert_eq!(m.growth.rounds(), 1);
        let before = loss(&m, &t);
        while m.growth.rounds() < 2 { m.growth.saw(500.0, 100); }
        let after = loss(&m, &t);
        assert!((before - after).abs() < 1e-4, "{before} {after}");
        let mut d = Desk::new();
        for _ in 0..30 { d.forget(); d.read(&m, &t, &next(&t), true); d.learn(&m, &t, &next(&t), 1.0); }
        assert!(m.dense.w.all()[office(1)][OFFICE - D..].iter().any(|x| *x != 0.0), "the new round does not learn");
    }

    /// The prices of all IDs together are 1.
    #[test]
    fn prices_are_probabilities() {
        let (m, t) = taught(&[]);
        let (mut d, t, mut sum) = (Desk::new(), &t[..9], 0.0);
        for y in 0..65536u32 {
            d.forget();
            let mut next = vec![NONE; 9];
            next[8] = y;
            d.read(&m, t, &next, false);
            sum += (-d.deals.losses[8]).exp();
        }
        assert!((sum - 1.0).abs() < 1e-3, "{sum}");
    }

    /// What comes later does not change an earlier price, and reading ID by ID gives the same as the whole text at once.
    #[test]
    fn does_not_look_ahead_and_goes_on_reading() { for more in ["OFFICES=2", "OFFICES=4", "HANDS=0"] { reads_on(more); } }
    fn reads_on(more: &str) {
        let (m, t) = taught(&[more]);
        let mut d = Desk::new();
        d.read(&m, &t, &next(&t), false);
        let all = d.deals.losses.clone();
        let mut other = t.clone();
        other[25..].iter_mut().for_each(|y| *y = y.wrapping_add(3000));
        d.forget();
        d.read(&m, &other, &next(&other), false);
        for i in 0..24 { assert!((all[i] - d.deals.losses[i]).abs() < 1e-4, "{i}"); }
        d.forget();
        for (i, y) in next(&t).into_iter().enumerate() { d.read(&m, &t[i..i + 1], &[y], false); assert!((all[i] - d.deals.losses[0]).abs() < 1e-2, "{i}: {} {}", all[i], d.deals.losses[0]); }
    }

    /// The weights with 8 bits give nearly the same losses, but not exactly the same: else they would not be used. How much they cost on real text is measured at the end of every run.
    #[test]
    fn small_weights_are_used_and_near() {
        let (m, t) = taught(&[]);
        let (mut a, mut b) = (Desk::new(), Desk::new());
        a.answer(&m, None, &t, &next(&t), false);
        b.answer(&m, Some(&Quick::new(&m)), &t, &next(&t), false);
        let apart: Vec<f64> = a.deals.losses.iter().zip(&b.deals.losses).map(|(a, b)| (a - b).abs()).collect();
        let (worst, changed) = (apart.iter().fold(0.0f64, |a, &b| a.max(b)), apart.iter().filter(|&&x| x > 1e-6).count());
        println!("worst {worst}, changed {changed} of {}", t.len());
        assert!(worst < 0.5 && changed > t.len() / 2, "worst {worst}, changed {changed}");
    }

    /// The gradients of all dense weights, the rows of topic, notebook and faces, and the row of a trader, against small changes. Traders who wake on what was found and offers jump
    /// when a head points somewhere else, so they are not there.
    const NO_JUMPS: [&str; 5] = ["ROOM=12", "WATCH=0", "HOLD=0", "TRADERS=0", "POINT=0"];
    #[test]
    fn gradients() { for more in ["WRAP=0", "WRAP=1", "OFFICES=4", "NOTES=1"] { gradients_with(more); } }
    fn gradients_with(more: &str) {
        let (m, t) = taught(&[&NO_JUMPS[..], &["HANDS=0", more]].concat());
        let (mut d, y, r) = (Desk::new(), next(&t), &m.rules);
        d.read(&m, &t, &y, false);
        let (mut always, mut g_always) = (NOBODY, vec![]);
        d.back(&m, &y, |crowd, _, g, _| if let Some(s) = crowd.list.iter().find(|s| s.kind == 0) { always = s.trader; g_always = g.to_vec(); });
        let parts = attends(r, 0).start..attends(r, r.offices).start;
        let parts = parts.step_by(ATTEND_WEIGHTS / 16).map(|at| at..at + ATTEND_WEIGHTS / 16);
        for range in [0..FIRST_WEIGHTS, TOPIC..OFFICES, notes(r), aims(r)].into_iter().chain((0..r.offices).map(office)).chain(parts) {
            for i in biggest(&d.g_dense, range, 5) { check(&m, &t, format!("{more}, dense weight {i}"), &mut m.dense.w.all()[i], 1e-2, d.g_dense[i]); }
        }
        let at = |g: &[f32], wide: usize, q: usize| t.iter().zip(g.chunks_exact(wide)).filter(|x| *x.0 == t[3]).map(|x| x.1[q]).sum::<f32>();
        for q in [0, 9, 63] {
            check(&m, &t, format!("topic {q}"), &mut m.topic.rows.row(t[3] as usize, 64)[q], 1e-2, at(&d.sums.g_rows, 64, q));
            check(&m, &t, format!("row of the notebook {q}"), &mut m.notebook.rows.row(t[3] as usize, 64)[q], 1e-2, at(d.pages.g_rows(), 64, q));
        }
        let g: Vec<f32> = (0..D).map(|q| at(&d.g_faces, D, q)).collect();
        for q in biggest(&g, 0..D, 8) { check(&m, &t, format!("face {q}"), &mut m.faces.rows.row(t[3] as usize, D)[q], 1e-2, g[q]); }
        for q in [1, D / 2 + 6] {
            let want: f32 = g_always.chunks_exact(D).map(|g| g[q]).sum();
            // Its trust is nearly 1, so the size is right within some percent.
            let x = &mut m.traders.row_of(always)[q];
            let (old, by) = (*x, 2e-2f32);
            *x = old + by; let up = loss(&m, &t);
            *x = old - by; let down = loss(&m, &t);
            *x = old;
            let got = ((up - down) / (2.0 * by) as f64) as f32;
            assert!((got - want).abs() < 0.3 * want.abs().max(0.3), "row {q}: small change {got}, gradient {want}");
        }
    }

    /// The questions for the hands, the turns and the answers, against small changes.
    #[test]
    fn gradients_of_the_hands() {
        let (m, t) = taught(&NO_JUMPS);
        let (mut d, y) = (Desk::new(), next(&t));
        d.read(&m, &t, &y, false);
        d.back(&m, &y, |_, _, _, _| {});
        for i in biggest(&d.g_dense, hand_asks(&m.rules), 8) { check(&m, &t, format!("weight {i}"), &mut m.dense.w.all()[i], 1e-3, d.g_dense[i]); }
        let (x, all) = (m.hands.as_ref().unwrap(), |g: &[f32], wide: usize, at: usize| t.iter().zip(g.chunks_exact(wide)).filter(|x| *x.0 == t[3]).map(|x| x.1[at]).sum::<f32>());
        for h in 0..8 { check(&m, &t, format!("turn of hand {h}"), &mut x.turns.row(t[3] as usize, 8)[h], 1e-3, all(&d.trail.g_turns, 8, h)); }
        for a in 0..2 { for q in [0, 9, D - 28] { check(&m, &t, format!("answer {a}, {q}"), &mut x.values.row(hands::value(t[3], a), D)[q], 1e-2, all(&d.trail.g_values, 2 * D, a * D + q)); } }
    }

    /// When all traders sleep, the price no longer depends on who they are, and in a pause they learn nothing.
    #[test]
    fn who_sleeps_is_silent_and_learns_nothing() {
        let (m, t) = taught(&[]);
        let alone = || { let mut d = Desk::new(); d.alone = true; d.read(&m, &t, &next(&t), false); (d.awake, d.deals.losses.iter().sum::<f64>()) };
        let before = alone();
        assert_eq!(before.0, t.len() as u64, "only the one who is always there is awake");
        let always = { let mut d = Desk::new(); d.read(&m, &t, &next(&t), false); d.found[0].list.iter().find(|s| s.kind == 0).unwrap().trader };
        let with = loss(&m, &t);
        m.traders.change_all_but(always);
        assert!((alone().1 - before.1).abs() < 1e-9 && (loss(&m, &t) - with).abs() > 1e-3);
    }

    /// With only + and - all matrices have 1 size of number and 0, and the market still learns.
    #[test]
    fn only_plus_has_3_values() {
        let (m, t) = taught(&["PLUS=7"]);
        for r in MATRICES { let w = &m.dense.w.all()[office(0)][r]; let one = w.iter().fold(0f32, |a, b| a.max(b.abs())); assert!(one > 0.0 && one.log2().fract() == 0.0 && w.iter().all(|x| *x == 0.0 || x.abs() == one)); }
        let per_place = loss(&m, &t) / (t.len() - 1) as f64;
        assert!(per_place < 7.0, "{per_place}");
    }

    /// A pair that nobody has seen while learning comes a second time in a text: the attention finds what came after it the first time.
    /// The texts are short, because in the tests a place sees only 16 to 32 places.
    #[test]
    fn a_new_pair_is_found_again_in_the_text() {
        const PAIRS: usize = 7;
        let (m, mut d, mut z) = (small(&["TOPIC=0", "NOTES=0", "HANDS=0"]), Desk::new(), 4u64);
        let mut text = || { let pairs: Vec<[u16; 2]> = (0..PAIRS).map(|_| { z = mix(z + 1); [2 + (z % 20_000) as u16, 30_000 + (z >> 32) as u16 % 20_000] }).collect(); [pairs.concat(), pairs.concat()].concat() };
        for _ in 0..2000 { let t = text(); d.forget(); d.read(&m, &t, &next(&t), true); d.learn(&m, &t, &next(&t), 1.0); }
        let new: Vec<_> = (0..10).map(|_| text()).collect();
        // The loss of the second half of a pair, the first and the second time.
        let things = |no_attention: bool| [0, 2 * PAIRS].map(|from| new.iter().map(|t| {
            let mut d = Desk::new();
            d.no_attention = no_attention;
            d.read(&m, t, &next(t), false);
            (from..from + 2 * PAIRS).step_by(2).map(|i| d.deals.losses[i]).sum::<f64>()
        }).sum::<f64>() / (10 * PAIRS) as f64);
        let (with, without) = (things(false), things(true));
        println!("first and second time: with attention {with:?}, without {without:?}");
        assert!(with[0] > 6.0 && with[1] < 3.0 && without[1] > 6.0, "with {with:?}, without {without:?}");
    }
}
