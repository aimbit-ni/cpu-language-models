//! All settings of the market, in 1 place. Every one can be given as NAME=number.

#[derive(Debug, Clone)]
pub struct Rules {
    /// IDs that are learned, where they begin in the text, and tests on the way.
    pub ids: usize,
    pub from: usize,
    /// How often the same IDs are read, 1 time after the other.
    pub times: usize,
    pub marks: usize,
    /// There is room for 2 to the power of this many traders.
    pub room: usize,
    /// How far everything moves after a text: the rows of the traders, the profiles of the IDs, their rows for the topic, the trust, and the offices.
    pub row_step: f32,
    pub profile_step: f32,
    pub topic_step: f32,
    pub trust_step: f32,
    pub office_step: f32,
    /// Steps of the matrices that are equally strong in every direction (`even_steps.rs`). 0: they take the steps of all other dense weights.
    pub even_step: f32,
    /// The part of all these steps that is left at the end, and the part of the run in which they grow.
    pub fade: f32,
    pub warm: f32,
    /// What it costs when the sum of all shares at a place is large: this part of it is taken back at every deal. Without it the market gets too sure of itself over time.
    pub hold: f32,
    /// Money: what a new trader starts with, what it pays per deal, and what it pays when another one wants its place.
    pub entry: f32,
    pub rent: f32,
    pub pressure: f32,
    /// A trader is paid for what would be missed without him, not only for what a little more of him would bring.
    pub missed: bool,
    /// So often somebody has to ask for a trader before it may open.
    pub knocks: u8,
    /// Signals that can be sold: how many sellers take part at a place, and how many new signals they make together (0: no trade of signals).
    pub sellers: usize,
    pub deals: usize,
    /// The part of the profit of a combined signal that goes to its 2 sellers.
    pub royalty: f32,
    /// How many rounds there are (1 to 8), each with attention and an office, and whether traders watch the price after the first one.
    pub offices: usize,
    /// The market starts with 1 round, and another one comes whenever the loss has fallen by less than this over 2M IDs (`growth.rs`). 0: all rounds are there from the start.
    pub grow: f32,
    pub watch: bool,
    /// Whether the text is added up as a topic, whether traders wake on what the attention finds, and whether the places where it points are offers for the price.
    pub topic: bool,
    pub traders: bool,
    pub point: bool,
    /// Where an answer needs only + and - (`plus.rs`), as a sum: 1 in the offices, 2 at the profiles, 4 in the topic and the trust. 7: everywhere.
    pub plus: usize,
    /// Rounds of the notebook (`notebook.rs`), and how much the aims further ahead than the next ID count (`ahead.rs`).
    pub notes: usize,
    pub ahead: f32,
    /// Hands that every ID turns, and 2 questions for the last time they stood like this (`hands.rs`).
    pub hands: bool,
    /// Trading pause: at this part of the places all traders except the one who is always there sleep while learning, so the others learn to do without them.
    pub pause: f32,
    /// In this first part of the run the traders come in: at its start all of them sleep everywhere, at its end only in the pause.
    pub school: f32,
    /// Numbers go round in the offices (modulo) instead of being multiplied.
    pub wrap: bool,
    /// At the end the poorest traders are sent away step by step, and the rest is tested.
    pub send_away: bool,
}

/// How the numbers of an office are put together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Way { Product, OpenOrClosed, Wrap }

impl Rules {
    /// At which part of the places the traders sleep, when the part `done` of the run is over.
    pub fn pause_at(&self, done: f32) -> f32 { if done < self.school { self.pause + (1.0 - self.pause) * (1.0 - done / self.school) } else { self.pause } }
    pub fn way(&self) -> Way { if self.wrap { Way::Wrap } else if self.plus & 1 > 0 { Way::OpenOrClosed } else { Way::Product } }
    pub fn read(given: &[String]) -> Rules {
        let known = ["IDS", "FROM", "TIMES", "MARKS", "ROOM", "ROW_STEP", "PROFILE_STEP", "TOPIC_STEP", "TRUST_STEP", "OFFICE_STEP", "EVEN_STEP", "FADE", "WARM", "HOLD", "ENTRY", "RENT", "PRESSURE", "KNOCKS", "MISSED", "SELLERS", "DEALS", "ROYALTY", "OFFICES", "GROW", "WATCH", "TOPIC", "TRADERS", "POINT", "NOTES", "AHEAD", "HANDS", "SCHOOL", "PAUSE", "PLUS", "WRAP", "SEND_AWAY", "BOUNDS", "PLACES", "SAVE", "TEXT", "PANEL", "WINDOW", "SAME"];
        for g in given { assert!(known.contains(&g.split('=').next().unwrap()), "unknown setting: {g}"); }
        let n = |name: &str, or: f64| given.iter().find_map(|x| x.strip_prefix(name)?.strip_prefix('=')).map_or(or, |x| x.parse().unwrap_or_else(|_| panic!("{name} is no number: {x}")));
        Rules {
            ids: n("IDS", 8e6) as usize, from: n("FROM", 0.0) as usize, times: n("TIMES", 1.0) as usize, marks: n("MARKS", 4.0) as usize, room: n("ROOM", 21.0) as usize,
            row_step: n("ROW_STEP", 0.04) as f32, profile_step: n("PROFILE_STEP", 0.07) as f32, topic_step: n("TOPIC_STEP", 0.05) as f32,
            trust_step: n("TRUST_STEP", 0.1) as f32, office_step: n("OFFICE_STEP", 0.0005) as f32, even_step: n("EVEN_STEP", 0.01) as f32, fade: n("FADE", 0.1) as f32, warm: n("WARM", 0.03) as f32, hold: n("HOLD", 0.003) as f32,
            entry: n("ENTRY", 0.2) as f32, rent: n("RENT", 0.0001) as f32, pressure: n("PRESSURE", 0.0002) as f32, knocks: n("KNOCKS", 3.0) as u8, missed: n("MISSED", 1.0) != 0.0,
            sellers: n("SELLERS", 5.0) as usize, deals: n("DEALS", 8.0) as usize, royalty: n("ROYALTY", 0.3) as f32,
            offices: n("OFFICES", 4.0) as usize, grow: n("GROW", 0.0) as f32, watch: n("WATCH", 1.0) != 0.0, topic: n("TOPIC", 1.0) != 0.0, traders: n("TRADERS", 1.0) != 0.0, point: n("POINT", 1.0) != 0.0,
            notes: n("NOTES", 2.0) as usize, ahead: n("AHEAD", 1.0) as f32, hands: n("HANDS", 1.0) != 0.0, pause: n("PAUSE", 0.3) as f32, school: n("SCHOOL", 0.2) as f32, plus: n("PLUS", 0.0) as usize, wrap: n("WRAP", 0.0) != 0.0, send_away: n("SEND_AWAY", 0.0) != 0.0,
        }
    }
}

/// The text that is learned and the test files.
pub struct Files {
    pub text: String,
    /// The folder with `heldout` and `edited` (`shared/prepare.py`).
    pub panel: String,
    /// After so many IDs the text is cut, so that the market also learns to begin inside a document. 0: documents stay whole.
    pub window: usize,
    /// A document is skipped when more than this part of its runs of 8 IDs stood in the text before.
    pub same: f32,
}
impl Files {
    pub fn read(given: &[String]) -> Files {
        let text = |name: &str, or: &str| given.iter().find_map(|x| x.strip_prefix(name)?.strip_prefix('=')).unwrap_or(or).to_string();
        let number = |name: &str, or: &str| { let x = text(name, or); x.parse::<f64>().unwrap_or_else(|_| panic!("{name} is no number: {x}")) };
        Files { text: text("TEXT", "../data/train.u16"), panel: text("PANEL", "../data/panel"), window: number("WINDOW", "0") as usize, same: number("SAME", "0.25") as f32 }
    }
}
