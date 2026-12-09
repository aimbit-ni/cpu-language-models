//! The program that learns. What the market is stands in `lib.rs`.
//!
//!     VECLIB_MAXIMUM_THREADS=1 target/release/market IDS=80e6 MARKS=8 GROW=0.03 SAVE=models/stories.model

use market_lib::ahead::AIMS;
use market_lib::desk::{Desk, Market, Quick};
use market_lib::rules::{Files, Rules};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
use market_lib::half::TOO_LARGE;
use market_lib::meaning::Meanings;
use market_lib::text::{read_text, Panel, TestFile, COUNTED, END, MARK, NONE, VOCAB};

const THREADS: usize = 8;
/// IDs of 1 job. A job knows nothing of the text before it.
const JOB: usize = 8192;
/// The edit value is measured on the last so many IDs of a window, and the first so many windows are the stored ones.
const LAST: usize = 128;
const STORED: usize = 32;

/// Reads a piece of the training text and learns from it text by text. Returns the sum of the losses before learning and the number of deals.
fn learn(m: &Market, desk: &mut Desk, ids: &[u16], left: f32) -> (f64, usize) {
    let (mut sum, mut n) = (0.0, 0);
    for (begin, text) in texts(ids) {
        let places: Vec<u16> = text.iter().map(|&y| m.place[y as usize]).collect();
        let next: Vec<u32> = (begin + 1..begin + 1 + text.len()).map(|i| match ids.get(i) { Some(&y) if y != MARK => m.place[y as usize] as u32, _ => NONE }).collect();
        desk.forget();
        desk.read(m, &places, &next, true);
        sum += desk.deals.losses.iter().sum::<f64>();
        n += next.iter().filter(|&&y| y != NONE).count();
        desk.learn(m, &places, &next, left);
        stop_if_broken(m, desk, &places);
    }
    (sum, n)
}
/// When numbers are none any more, going on makes no sense. The line says after which step that was seen first, and which weights are broken.
fn stop_if_broken(m: &Market, desk: &Desk, text: &[u16]) {
    let Some((step, round)) = desk.broke else { return };
    let different = text.iter().collect::<std::collections::HashSet<_>>().len();
    println!("ABORT: broken numbers after the step '{step}' of round {round}, broken weights {:?}, in a text of {} IDs, {different} different ones, when the part {:.4} of the run was over, {} blocks of sums were too large for 16 bits", m.broken(), text.len(), desk.done, TOO_LARGE.load(Relaxed));
    std::process::exit(1);
}
/// The texts of a piece with their beginnings: what stands between ends of documents and cuts.
fn texts(ids: &[u16]) -> impl Iterator<Item = (usize, &[u16])> {
    let mut begin = 0;
    ids.split(|&y| y == END || y == MARK).map(move |t| { let at = begin; begin += t.len() + 1; (at, t) }).filter(|t| !t.1.is_empty())
}

/// The losses of a test file, without learning.
fn losses(m: &Market, quick: Option<&Quick>, desk: &mut Desk, file: &TestFile) -> Vec<f64> {
    let (mut out, mut i) = (vec![], 0);
    while i < file.fed.len() {
        if file.fed[i] == NONE { i += 1; continue; }
        let end = (i..file.fed.len()).find(|&j| file.fed[j] == NONE).unwrap_or(file.fed.len());
        let place = |y: &u32| m.place[*y as usize];
        desk.forget();
        desk.answer(m, quick, &file.fed[i..end].iter().map(place).collect::<Vec<_>>(), &file.next[i..end].iter().map(|y| place(y) as u32).collect::<Vec<_>>(), false);
        out.extend_from_slice(&desk.deals.losses);
        i = end;
    }
    out
}
/// `alone`: without all traders except the one who is always there. That is what the market has generalized.
/// Also returns which part of the meaning of the next 4, 32 and 256 IDs was foreseen.
fn test_files(m: &Market, quick: Option<&Quick>, alone: bool, files: &[TestFile]) -> (Vec<Vec<f64>>, [f64; AIMS]) {
    let (mut all, [_, _, foreseen @ ..]) = parallel(0..files.len(), |desk, job| { desk.alone = alone; (files[job].number, losses(m, quick, desk, &files[job])) });
    all.sort_by_key(|x| x.0);
    (all.into_iter().map(|x| x.1).collect(), foreseen)
}

/// All jobs on all threads, in any order. Also returns how many traders were awake per deal, how large the sum of their shares was (mean square), and which part of every aim
/// ahead was foreseen.
fn parallel<T: Send>(jobs: std::ops::Range<usize>, work: impl Fn(&mut Desk, usize) -> T + Sync) -> (Vec<T>, [f64; 2 + AIMS]) {
    let next = AtomicUsize::new(jobs.start);
    let run = || {
        let (mut desk, mut out) = (Desk::new(), vec![]);
        loop {
            let job = next.fetch_add(1, Relaxed);
            if job >= jobs.end { return (out, [desk.awake as f64, desk.size], desk.asked as f64, desk.told.left, desk.told.there); }
            out.push(work(&mut desk, job));
        }
    };
    let parts: Vec<_> = std::thread::scope(|s| (0..THREADS).map(|_| s.spawn(run)).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
    let asked = parts.iter().map(|p| p.2).sum::<f64>().max(1.0);
    let numbers = std::array::from_fn(|i| if i < 2 { parts.iter().map(|p| p.1[i]).sum::<f64>() / asked } else { 1.0 - parts.iter().map(|p| p.3[i - 2]).sum::<f64>() / parts.iter().map(|p| p.4[i - 2]).sum::<f64>().max(1.0) });
    (parts.into_iter().flat_map(|p| p.0).collect(), numbers)
}
fn mean<'a>(x: impl Iterator<Item = &'a f64>) -> f64 { let (sum, n) = x.fold((0.0, 0), |a, x| (a.0 + x, a.1 + 1)); sum / n as f64 }

/// The losses that the edit value looks at.
fn last(losses: &[f64]) -> &[f64] { &losses[losses.len().saturating_sub(LAST)..] }

/// The held-out of all windows, and all numbers of the test as part of a line of the log.
fn test(m: &Market, panel: &Panel) -> (f64, String) {
    let [(own, foreseen), (alone, _), (edited, _)] = [(&panel.heldout, false), (&panel.heldout, true), (&panel.edited, false)].map(|(files, alone)| test_files(m, None, alone, files));
    let rise: Vec<Vec<f64>> = own.iter().zip(&edited).map(|(a, b)| last(a).iter().zip(last(b)).map(|(a, b)| b - a).collect()).collect();
    let heldout = mean(own.iter().flatten());
    let late = mean(own.iter().flat_map(|x| &x[x.len().min(512)..]));
    let alone = mean(alone.iter().flatten());
    (heldout, format!("\"heldout\": {heldout:.4}, \"alone\": {alone:.4}, \"foreseen\": {foreseen:.3?}, \"edit\": {:.4}, \"first_32\": {:.4}, \"first_32_edit\": {:.4}, \"late\": {late:.4}", mean(rise.iter().flatten()), mean(own[..STORED.min(own.len())].iter().flatten()), mean(rise[..STORED.min(own.len())].iter().flatten())))
}

/// 1 thread with weights of 8 bits: reads 1,984 IDs, then deals 64 times. Median in µs for the prompt and for the new IDs. Without the way from text to IDs and back, and
/// the IDs that come are given instead of drawn.
fn speed(m: &Market, quick: &Quick, panel: &Panel) -> (f64, f64) {
    let (mut desk, mut times) = (Desk::new(), vec![]);
    let ids: Vec<u16> = panel.heldout.iter().flat_map(|f| &f.ids).filter(|&&y| y != END).map(|&y| m.place[y as usize]).collect();
    for ids in ids.chunks_exact(2049) {
        desk.forget();
        let t = Instant::now();
        // Every place of the prompt has to think, because later ones ask what it thinks.
        desk.answer(m, Some(quick), &ids[..1984], &[NONE; 1984], false);
        let prompt = t.elapsed().as_secs_f64() * 1e6;
        for i in 1984..2048 { desk.answer(m, Some(quick), &ids[i..i + 1], &[ids[i + 1] as u32], false); }
        times.push((prompt, t.elapsed().as_secs_f64() * 1e6 - prompt));
    }
    let median = |mut x: Vec<f64>| { x.sort_by(f64::total_cmp); x[x.len() / 2] };
    (median(times.iter().map(|t| t.0).collect()), median(times.iter().map(|t| t.1).collect()))
}

/// The loss of every place of the test files: number of the file, place of the ID that was asked for, loss.
fn write_places(path: &str, panel: &Panel, losses: &[Vec<f64>]) {
    let mut out = String::new();
    for file in &panel.heldout {
        let asked = (0..file.fed.len()).filter(|&i| file.fed[i] != NONE);
        for (i, loss) in asked.zip(&losses[file.number]) { out += &format!("{}\t{}\t{loss:.5}\n", file.number, i + 1); }
    }
    std::fs::write(path, out).unwrap();
}

/// What the attention brings: the loss on 32 windows with it, and when nobody may ask in the finished model. And how far it looks: per round which part of it goes to nobody and to
/// the places up to 4, up to 16, up to 128 and more IDs away.
fn report_attention(m: &Market, panel: &Panel) {
    let files = &panel.heldout[..STORED.min(panel.heldout.len())];
    let loss = |desk: &mut Desk| mean(files.iter().flat_map(|f| losses(m, None, desk, f)).collect::<Vec<f64>>().iter());
    let (mut with, mut without) = (Desk::new(), Desk::new());
    with.attended.iter_mut().for_each(|a| a.far = Some(Default::default()));
    without.no_attention = true;
    println!("{{\"attention\": \"loss\", \"with\": {:.4}, \"without\": {:.4}}}", loss(&mut with), loss(&mut without));
    for (round, a) in with.attended[..m.growth.rounds()].iter().enumerate() {
        for (head, far) in a.far.unwrap().iter().enumerate() {
            let all: f64 = far.iter().sum();
            let [nobody, to_4, to_16, to_128, further] = far.map(|x| x / all);
            println!("{{\"attention\": \"far\", \"round\": {round}, \"head\": {head}, \"nobody\": {nobody:.3}, \"up_to_4\": {to_4:.3}, \"up_to_16\": {to_16:.3}, \"up_to_128\": {to_128:.3}, \"further\": {further:.3}}}");
        }
    }
}

/// "1:5.95,4:5.60": the highest held-out at a mark.
fn bounds(given: &[String]) -> Vec<(usize, f64)> {
    let all = given.iter().find_map(|x| x.strip_prefix("BOUNDS=")).unwrap_or("");
    all.split(',').filter(|x| !x.is_empty()).map(|x| { let (m, b) = x.split_once(':').expect("mark:bound"); (m.parse().unwrap(), b.parse().unwrap()) }).collect()
}

fn main() {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let (rules, bounds) = (Rules::read(&given), bounds(&given));
    println!("{rules:?}");
    let (files, save) = (Files::read(&given), given.iter().find_map(|x| x.strip_prefix("SAVE=")));
    // Better an error now than after the whole run.
    if let Some(folder) = save.and_then(|x| std::path::Path::new(x).parent()) { std::fs::create_dir_all(folder).unwrap(); }
    market_lib::math::HALF.store(true, Relaxed);
    let (text, panel) = (read_text(&files, rules.from + rules.ids + JOB), Panel::read(&files.panel));
    let start = Instant::now();
    let mut count = vec![0u32; VOCAB];
    text[..COUNTED].iter().for_each(|&y| count[y as usize] += 1);
    count[MARK as usize] = 0;
    let mut by_count: Vec<usize> = (0..VOCAB).collect();
    by_count.sort_by_key(|&y| (std::cmp::Reverse(count[y]), y));
    let meanings = Meanings::count(&text[..COUNTED], &by_count);
    // `once`: the jobs of 1 reading.
    let (once, marks) = (rules.ids / JOB, rules.marks);
    let jobs = once * rules.times;
    assert!(rules.from + once * JOB < text.len(), "there are only {} IDs", text.len());
    let m = Market::new(&count, &meanings.vectors, meanings.plant(), rules);
    println!("{{\"prepared_s\": {:.1}}}", start.elapsed().as_secs_f64());

    let mut learned_s = 0.0;
    for mark in 1..=marks {
        let (part, t) = ((mark - 1) * jobs / marks..mark * jobs / marks, Instant::now());
        let (sums, [awake, size, ..]) = parallel(part.clone(), |desk, job| {
            let (done, r) = (job as f32 / jobs as f32, &m.rules);
            // The steps grow over the first part and then get smaller until the end.
            let at = r.from + job % once * JOB;
            desk.done = done;
            let (sum, n) = learn(&m, desk, &text[at..at + JOB + 1], ((done + 0.002) / r.warm).min(1.0) * (r.fade + (1.0 - r.fade) * (1.0 - done)));
            if let Some(line) = m.growth.saw(sum, n) { println!("{line}"); }
            (sum, n)
        });
        let s = t.elapsed().as_secs_f64();
        learned_s += s;
        let (sum, n) = sums.iter().fold((0.0, 0), |a, x| (a.0 + x.0, a.1 + x.1));
        let ((heldout, numbers), (alive, rich)) = (test(&m, &panel), m.traders.alive(&m.rules));
        println!("{{\"mark\": {mark}, \"ids\": {}, \"s\": {learned_s:.1}, \"ids_per_s\": {:.0}, \"learning_loss\": {:.4}, {numbers}, \"awake\": {awake:.1}, \"h\": {size:.3}, \"traders\": {alive}, \"richer_than_at_the_start\": {rich}, \"opened\": {}, \"bankrupt\": {}, \"too_large_for_16_bits\": {}}}",
            part.end * JOB, part.len() as f64 * JOB as f64 / s, sum / n as f64, m.traders.opened.load(Relaxed), m.traders.bankrupt.load(Relaxed), TOO_LARGE.load(Relaxed));
        println!("{{\"sizes_at\": {mark}, \"rounds\": [{}]}}", m.sizes());
        if let Some(&(_, bound)) = bounds.iter().find(|b| b.0 == mark) {
            if !(heldout <= bound) { println!("ABORT: {heldout:.4} at mark {mark}, bound {bound}"); std::process::exit(1); }
        }
    }
    if let Some(path) = save { m.save(path, &given); }
    let quick = Quick::new(&m);
    let (exact, with_8) = (test_files(&m, None, false, &panel.heldout).0, test_files(&m, Some(&quick), false, &panel.heldout).0);
    let small = mean(with_8.iter().flatten());
    let apart = exact.iter().flatten().zip(with_8.iter().flatten()).map(|(a, b)| (a - b).abs()).sum::<f64>() / exact.iter().flatten().count() as f64;
    let (prompt, new) = speed(&m, &quick, &panel);
    println!("{{\"speed\": 1, \"heldout_8_bits\": {small:.5}, \"mean_difference_per_place\": {apart:.5}, \"prompt_us\": {prompt:.0}, \"new_ids_us\": {new:.0}, \"all_us\": {:.0}}}", prompt + new);
    let [top, tenth] = m.traders.richest(&m.rules);
    println!("{{\"richest_1_percent_have\": {top:.3}, \"richest_10_percent_have\": {tenth:.3}}}");
    for line in m.traders.origins() { println!("{line}"); }
    report_attention(&m, &panel);
    if m.rules.send_away {
        for stay in [0.5, 0.25, 0.1, 0.05, 0.02, 0.0] {
            let n = m.traders.send_away(stay);
            let (heldout, _) = test(&m, &panel);
            println!("{{\"stay\": {stay}, \"traders\": {n}, \"heldout\": {heldout:.4}}}");
        }
    }
    if let Some(path) = given.iter().find_map(|x| x.strip_prefix("PLACES=")) { write_places(path, &panel, &exact); }
    println!("{{\"finished_s\": {learned_s:.1}}}");
}
