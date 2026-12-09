//! A language model as a market of traders. The thought of a place starts with the face of its ID, and rounds build on each other: every place asks all places before it
//! (`attend.rs`), traders wake on what was found and hold shares in qualities (`traders.rs`, `signals.rs`), and an office multiplies the opinions (`office.rs`). Who earns lives, who loses
//! is bankrupt and makes room. The whole text is there as a topic (`topic.rs`), a notebook (`notebook.rs`) and hands that go round (`hands.rs`). The prices are the probabilities of the
//! next ID (`prices.rs`). `desk.rs` is the way of a text through all of it, `growth.rs` lets the market grow, `answer.rs` is the file and the answers. Settings: `rules.rs`.
//!
//! Below that lie the tools: `text.rs` (training text and test files), `meaning.rs` (what an ID means, counted), `tree.rs` (the output tree), `math.rs`, `half.rs` and `eight.rs`
//! (products with 32, 16 and 8 bits).

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("This program needs a Mac with an Apple chip: it uses Accelerate, NEON and the matrix unit of the CPU (half.rs).");

pub mod ahead;
pub mod answer;
pub mod attend;
pub mod desk;
pub mod eight;
pub mod even_steps;
pub mod growth;
pub mod half;
pub mod hands;
pub mod math;
pub mod meaning;
pub mod notebook;
pub mod office;
pub mod plus;
pub mod points;
pub mod prices;
pub mod rules;
pub mod signals;
pub mod text;
pub mod topic;
pub mod traders;
pub mod tree;
