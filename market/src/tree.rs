//! The output is a tree with 3 levels. The first level has `FIRST` branches, each of them 32, each of those 32 IDs. IDs that stand in similar places of the text lie close to each
//! other (`meaning.rs`). The probability of an ID is the product of the 3 shares on its way, so 1 ID needs 128 rows instead of 65,536.

use crate::text::VOCAB;

pub const FIRST: usize = VOCAB / 1024;
/// The nodes of the second level (the first `FIRST`) and of the third.
pub const NODES: usize = FIRST + FIRST * 32;

/// The branch that leads to an ID on the first level, and the (node, branch) on the 2 levels below.
pub fn way(place: u16) -> (usize, [(usize, usize); 2]) {
    let r = place as usize;
    (r >> 10, [(r >> 10, (r >> 5) & 31), (FIRST + (r >> 5), r & 31)])
}
