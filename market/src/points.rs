//! Where the attention points. The place that counts most for a head makes 2 offers for the price: the ID that stood there, and the one that came after it. How much an offer moves
//! the price is trust, learned per head and per how sure it is, not per ID. So a name that no one has ever seen can be said again.
//!
//! An ID is its place in the order of the meanings (16 bits). On the 3 levels of the output tree it is the branch of 6, 5 and 5 bits.

use crate::attend::{Found, HEADS};
use crate::signals::MOST_ROUNDS;

pub const LEVELS: usize = 3;
/// How many bits lie below the branch of a level, and how many it has.
const BELOW: [u32; LEVELS] = [10, 5, 0];
const BITS: [u32; LEVELS] = [6, 5, 5];
/// Steps of how sure a head is, and the classes of IDs that have a trust of their own.
const STEPS: usize = 8;
const CLASSES: usize = 64;
const PER_CLASS: usize = MOST_ROUNDS * HEADS * 2 * STEPS;
/// How many kinds of trust there are.
pub const TRUSTS: usize = LEVELS * CLASSES * PER_CLASS;

/// An offer: the branch on this level, and which trust decides how much it counts.
pub type Offer = (u8, u32);
/// All offers for the places of a text, per place and level.
#[derive(Default)]
pub struct Offers { pub list: Vec<Offer>, pub from: Vec<[usize; LEVELS + 1]> }

impl Offers {
    pub fn clear(&mut self) { self.list.clear(); self.from.clear(); }
    /// The offers of the next place. `found`: per round what its heads have found. `next`: what came, only offers on the way to it can matter. None: nobody asks.
    pub fn add<'a>(&mut self, found: impl Iterator<Item = &'a [Option<Found>; HEADS]> + Clone, text: &[u16], next: Option<u16>) {
        let mut from = [self.list.len(); LEVELS + 1];
        for l in 0..LEVELS {
            if let Some(next) = next {
                for (round, heads) in found.clone().enumerate() {
                    for (head, found) in heads.iter().enumerate() {
                        let Some(found) = found else { continue };
                        let (stood, after) = found.ids(text);
                        let sure = (found.share * STEPS as f32) as usize;
                        let kind = ((round * HEADS + head) * 2) * STEPS + sure.min(STEPS - 1);
                        self.list.extend([(stood, kind), (after, kind + STEPS)].into_iter().filter_map(|(id, kind)| offer(l, id, next, kind)));
                    }
                }
            }
            from[l + 1] = self.list.len();
        }
        self.from.push(from);
    }
}
fn offer(level: usize, id: u16, next: u16, kind: usize) -> Option<Offer> {
    let (id, next, above) = (id as usize, next as usize, BELOW[level] + BITS[level]);
    (id >> above == next >> above).then(|| ((id >> BELOW[level] & ((1 << BITS[level]) - 1)) as u8, ((level * CLASSES + (id >> 10)) * PER_CLASS + kind) as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::way;

    /// Offers of the right ID lie on its way through the tree, on every level.
    #[test]
    fn offers_lie_on_the_way() {
        let text = [40_000u16, 12_345, 7];
        let mut found = [None; HEADS];
        found[0] = Some(Found { place: 0, share: 0.9 });
        let mut o = Offers::default();
        o.add([found].iter(), &text, Some(12_345));
        let (first, nodes) = way(12_345);
        let branches = [first, nodes[0].1, nodes[1].1];
        for l in 0..LEVELS { assert!(o.list[o.from[0][l]..o.from[0][l + 1]].iter().any(|x| x.0 as usize == branches[l]), "level {l}"); }
        // 40,000 is an offer on the first level only.
        assert_eq!(o.list.len(), 4);
    }
}
