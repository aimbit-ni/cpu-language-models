//! Which signals wake a trader. None of them looks at the last IDs. A signal comes from what a head of the attention has found anywhere in the text: which ID stood
//! there, what came after it, and the fine classes (16 IDs, from the order of the meanings) of both. The classes can be sold: the traders who earn best at a place make new signals
//! of 2 of them, so what 2 heads have found at different places comes together. The other signals come from what the market expects.

use crate::attend::{Found, HEADS};
use crate::rules::Rules;
use crate::traders::{mix, Crowd, Signal, Traders, NOBODY};

pub const MOST_ROUNDS: usize = 8;
/// So many heads of a round wake traders, the first ones.
const WAKE: usize = if HEADS < 4 { HEADS } else { 4 };
/// Signals per head: the 2 IDs, which are never combined, so no trader knows an exact sequence of IDs, and their 2 classes.
const PER_HEAD: usize = 4;
const SOLD: usize = 2;
/// The kinds: 0 is always there, then come those of every round (the heads that wake traders, and their pairs), then those from the price.
const PAIRS: usize = WAKE * PER_HEAD;
const PER_ROUND: usize = PAIRS + 1;
const PRICE: usize = 1 + MOST_ROUNDS * PER_ROUND;
pub const KINDS: usize = PRICE + 2;

/// Where a signal comes from, for the count of who comes and who stays.
pub const ORIGINS: [&str; 5] = ["always", "found_ids", "found_classes", "pairs", "watchers"];
pub fn origin(kind: u8) -> usize {
    match kind as usize { 0 => 0, k if k >= PRICE => 4, k if (k - 1) % PER_ROUND == PAIRS => 3, k if sold(k) => 2, _ => 1 }
}
fn sold(kind: usize) -> bool { (1..PRICE).contains(&kind) && (kind - 1) % PER_ROUND < PAIRS && (kind - 1) % PER_ROUND % PER_HEAD >= SOLD }
fn name(kind: usize, what: u64) -> u64 { mix(what << 8 | kind as u64 + 1) }

/// The signals of 1 place after a round. `found`: the place that counts most for every head. `text`: all IDs so far.
pub fn from_heads(round: usize, found: &[Option<Found>; HEADS], text: &[u16], crowd: &mut Crowd) {
    if round == 0 { crowd.list.push(Signal::new(name(0, 0), 0)); }
    for (head, found) in found.iter().take(WAKE).enumerate() {
        let Some(found) = found else { continue };
        let (stood, after) = found.ids(text);
        for (k, what) in [stood, after, stood >> 4, after >> 4].into_iter().enumerate() {
            let kind = 1 + round * PER_ROUND + head * PER_HEAD + k;
            crowd.list.push(Signal::new(name(kind, what as u64), kind));
        }
    }
    crowd.next();
}

/// The signals that the best sellers of every place make together.
pub fn pairs(round: usize, found: &Crowd, traders: &Traders, r: &Rules, out: &mut Crowd) {
    let mut best: Vec<(f32, usize)> = vec![];
    for t in 0..found.from.len() - 1 {
        best.clear();
        best.extend(found.of(t).filter(|&i| sold(found.list[i].kind as usize) && found.list[i].trader != NOBODY).map(|i| (traders.earns(found.list[i].trader), i)));
        best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        best.truncate(r.sellers);
        let pairs = (1..best.len()).flat_map(|b| (0..b).map(move |a| (a, b)));
        for (a, b) in pairs.take(r.deals) {
            let (x, y) = (best[a].1, best[b].1);
            // A sum, so that the same 2 signals give the same name in every order.
            let name = found.list[x].name.wrapping_add(found.list[y].name);
            out.list.push(Signal { name, kind: (1 + round * PER_ROUND + PAIRS) as u8, trader: NOBODY, sellers: [x as u32, y as u32] });
        }
        out.next();
    }
}

/// What the market expects now is a signal too: the 2 and the 3 most probable of the 64 first branches.
pub fn from_price(top: [usize; 3], crowd: &mut Crowd) {
    let (a, b, c) = (top[0] as u64, top[1] as u64, top[2] as u64);
    for (k, what) in [a << 6 | b, a << 12 | b << 6 | c].into_iter().enumerate() { crowd.list.push(Signal::new(name(PRICE + k, what), PRICE + k)); }
    crowd.next();
}
