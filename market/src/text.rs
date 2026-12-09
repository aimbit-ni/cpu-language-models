//! The IDs of the text: what the numbers mean, the training text with its filter against repeats, and the test files.
//!
//! An ID of the model is the ID of GPT-2 + 2. 0 ends a document and 1 starts one. `MARK` is a cut: nothing is known of what stands before it.
//! While reading, every position has the ID that is fed and the ID that is asked for. `NONE` = nothing is fed there, the memory of the text is emptied.

use crate::rules::Files;
use std::io::Read;

pub const VOCAB: usize = 65536;
pub const END: u16 = 0;
pub const MARK: u16 = u16::MAX;
pub const NONE: u32 = u32::MAX;

/// The output tree and the meaning of the IDs are counted on so many IDs at the start of the text.
pub const COUNTED: usize = 64_000_000;
/// So many IDs more than needed are read.
const SPARE: usize = 4096;

/// Which runs of 8 IDs were there already: 1 bit per hash, 2^32 bits. After about 1.2B IDs it is so full that it finds too much.
struct Runs { bits: Vec<u64>, here: Vec<u64> }
impl Runs {
    fn new() -> Self { Runs { bits: vec![0; 1 << 26], here: vec![] } }
    /// Whether at most the part `same` of the runs of this document stood in the text before. Only then they count as known from now on.
    fn is_new(&mut self, document: &[u16], same: f32) -> bool {
        if document.len() < 8 { return true; }
        let hash = |run: &[u16]| run.iter().fold(0u64, |h, &y| (h ^ y as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)) >> 32;
        self.here.clear();
        self.here.extend(document.windows(8).map(hash));
        let known = self.here.iter().filter(|&&h| self.bits[(h >> 6) as usize] >> (h & 63) & 1 == 1).count();
        if known as f32 > same * self.here.len() as f32 { return false; }
        for &h in &self.here { self.bits[(h >> 6) as usize] |= 1 << (h & 63); }
        true
    }
}

/// The first `needed` IDs of the training text, without documents that mostly repeat earlier ones. Ends with an error when the file is too short.
pub fn read_text(files: &Files, needed: usize) -> Vec<u16> {
    let wanted = needed.max(COUNTED) + SPARE;
    let mut ids = Vec::with_capacity(wanted + (1 << 25));
    let mut file = std::fs::File::open(&files.text).unwrap_or_else(|e| panic!("{}: {e}", files.text));
    let (mut runs, mut block) = (Runs::new(), vec![0u8; 1 << 26]);
    // Where the END before the document stands, whether the document has IDs, and how many IDs there are since the last cut.
    let (mut begin, mut inside, mut since_cut) = (0, false, 0);
    while ids.len() < wanted {
        let n = fill(&mut file, &mut block);
        if n == 0 { break; }
        for id in block[..n].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])) {
            if id == END {
                if inside { if runs.is_new(&ids[(begin + 1).min(ids.len())..], files.same) { begin = ids.len(); } else { ids.truncate(begin); } }
                inside = false;
                ids.push(END);
                continue;
            }
            inside = true;
            if files.window > 0 && since_cut == files.window { ids.push(MARK); since_cut = 0; }
            since_cut += 1;
            ids.push(id);
        }
    }
    assert!(ids.len() >= wanted, "{} has only {} IDs without repeats, {wanted} are needed (SAME=1 keeps all repeats)", files.text, ids.len());
    ids
}

/// Reads until the block is full or the file ends.
fn fill(file: &mut std::fs::File, block: &mut [u8]) -> usize {
    let mut n = 0;
    while n < block.len() {
        let k = file.read(&mut block[n..]).unwrap();
        if k == 0 { break; }
        n += k;
    }
    n
}

/// A test file as it is read. Per position: the ID that is fed, and the ID that is asked for.
pub struct TestFile { pub number: usize, pub ids: Vec<u16>, pub fed: Vec<u32>, pub next: Vec<u32> }
impl TestFile {
    fn new(number: usize, ids: &[u16]) -> TestFile {
        let asked = |x: fn(&[u16]) -> u16| ids.windows(2).map(|w| if w[0] == END { NONE } else { x(w) as u32 }).collect();
        TestFile { number, ids: ids.to_vec(), fed: asked(|w| w[0]), next: asked(|w| w[1]) }
    }
}

/// The unseen windows, and the same windows with other text before the last 128 IDs (for the edit value). The longest first.
pub struct Panel { pub heldout: Vec<TestFile>, pub edited: Vec<TestFile> }
impl Panel {
    pub fn read(folder: &str) -> Panel { Panel { heldout: read_files(folder, "heldout"), edited: read_files(folder, "edited") } }
}
fn read_files(folder: &str, name: &str) -> Vec<TestFile> {
    let read = |end: &str| std::fs::read(format!("{folder}/{name}.{end}")).unwrap_or_else(|e| panic!("{folder}/{name}.{end}: {e}"));
    let ids: Vec<u16> = read("u32").chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u16).collect();
    let offsets: Vec<usize> = read("offsets").chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as usize).collect();
    let mut files: Vec<TestFile> = offsets.windows(2).enumerate().map(|(k, w)| TestFile::new(k, &ids[w[0]..w[1]])).collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.ids.len()));
    files
}
