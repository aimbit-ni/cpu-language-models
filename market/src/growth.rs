//! The market starts small and grows when it stops learning. A new round of attention and office says nothing at first, because the last matrix of both starts with 0. So what was
//! learned stays, and the new round learns only what is still missing. As long as the market is small it reads much faster.

use crate::rules::Rules;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

/// The loss of so many places is compared with that of as many before them. They are all read for the first time, so this is the loss on unseen text.
const PLACES: usize = if cfg!(test) { 100 } else { 2_000_000 };

/// `least`: when the loss falls by less than this over `PLACES`, the next round comes.
pub struct Growth { rounds: AtomicUsize, most: usize, least: f64, seen: Mutex<Seen> }
#[derive(Default)]
struct Seen { sum: f64, n: usize, all: usize, before: Option<f64> }

impl Growth {
    /// Without growing all rounds are there from the start.
    pub fn new(r: &Rules) -> Self { Growth { rounds: AtomicUsize::new(if r.grow > 0.0 { 1 } else { r.offices }), most: r.offices, least: r.grow as f64, seen: Mutex::default() } }
    /// How many rounds there are now.
    pub fn rounds(&self) -> usize { self.rounds.load(Relaxed) }
    /// The market comes from a file and has so many rounds.
    pub fn grow_to(&self, rounds: usize) { assert!((1..=self.most).contains(&rounds)); self.rounds.store(rounds, Relaxed); }
    /// `n` more places were read, with this sum of losses. Returns a line for the log when the market has grown.
    pub fn saw(&self, sum: f64, n: usize) -> Option<String> {
        if self.rounds() == self.most { return None; }
        let mut s = self.seen.lock().unwrap();
        s.sum += sum;
        s.n += n;
        s.all += n;
        if s.n < PLACES { return None; }
        let loss = s.sum / s.n as f64;
        (s.sum, s.n) = (0.0, 0);
        // After growing the next loss is only the one to compare with.
        let gain = s.before.replace(loss)? - loss;
        if gain >= self.least { return None; }
        s.before = None;
        let rounds = self.rounds.fetch_add(1, Relaxed) + 1;
        Some(format!("{{\"grown\": {rounds}, \"places\": {}, \"loss\": {loss:.4}, \"gain_before\": {gain:.4}}}", s.all))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// It grows when the loss stands still, not before, and not beyond the most rounds.
    #[test]
    fn grows_at_a_plateau() {
        let g = Growth::new(&Rules::read(&["GROW=0.1", "OFFICES=2"].map(String::from)));
        for (loss, rounds) in [(5.0, 1), (4.0, 1), (3.95, 2), (3.95, 2), (3.95, 2)] { g.saw(loss * 100.0, 100); assert_eq!(g.rounds(), rounds, "{loss}"); }
        assert_eq!(Growth::new(&Rules::read(&["OFFICES=3".to_string()])).rounds(), 3);
    }
}
