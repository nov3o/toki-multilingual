//! tmbench <plain|parity> <tokenizer.json> <data_dir> <langs, comma-separated> <total bytes> <vocab> <out_dir> <byte_level 0|1>
//!
//! Trains the BpeTrainer (plain) or the ParityBpeTrainer (parity) of the HF `tokenizers` checkout this crate is
//! built against. Each language gives the first <total bytes> / N bytes of <data_dir>/text/<code>.txt (cut after a
//! '\n'); the parity trainer also gets <data_dir>/flores/dev/<code>.txt as that language's dev set. The plain trainer
//! gets all languages' lines as one corpus. Lines (with their '\n') are normalized and pre-tokenized by the parts of
//! <tokenizer.json> (as hfbench in the toki benchmark); byte-level words are mapped to the GPT-2 byte alphabet.
//! The parity trainer runs with total_symbols, so num_merges = vocab gives a vocab of about <vocab>.
//! Threads: RAYON_NUM_THREADS. Writes out_dir/merges.txt and out_dir/vocab.txt. Prints feed_s= train_s=.
#[cfg(feature = "mi")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
use std::cell::RefCell;
use std::io::Write;
use tk_encode::pipeline::{normalize_all, PreTokenize, PreTokenizerScratch};
use tk_train::{BpeTrainer, ParityBpeTrainer};
use tk_train::Trainer;

fn byte_chars() -> [char; 256] {
    let mut bs: Vec<u32> = (33..127).chain(161..173).chain(174..256).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut t = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        t[*b as usize] = char::from_u32(c).unwrap();
    }
    t
}

thread_local! {
    static SCRATCH: RefCell<(PreTokenizerScratch, Vec<bitcannon::Span>)> = RefCell::new(Default::default());
}

/// the first `n` bytes of `path`, extended to the end of that line
fn head(path: &str, n: usize) -> String {
    use std::io::{BufRead, Read};
    let mut f = std::io::BufReader::new(std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")));
    let mut b = Vec::with_capacity(n + 4096);
    (&mut f).take(n as u64).read_to_end(&mut b).unwrap();
    if b.last().is_some_and(|&c| c != b'\n') {
        f.read_until(b'\n', &mut b).unwrap();
    }
    String::from_utf8_lossy(&b).into_owned()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (kind, tok, data, langs) = (&a[1], &a[2], &a[3], a[4].split(',').collect::<Vec<_>>());
    let (total, vocab, out, byte_level) = (a[5].parse::<usize>().unwrap(), a[6].parse::<usize>().unwrap(), &a[7], a[8] == "1");
    std::fs::create_dir_all(out).unwrap();
    let mut j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(tok).unwrap()).unwrap();
    if byte_level {
        let alpha: serde_json::Map<String, serde_json::Value> = byte_chars().iter().enumerate().map(|(i, c)| (c.to_string(), i.into())).collect();
        j["model"]["vocab"] = alpha.into();
        j["model"]["merges"] = serde_json::Value::Array(vec![]);
    }
    let tk = tk_serialize::from_json(&tk_convert::canonicalize_str(&j.to_string()).unwrap()).unwrap();
    let (norms, pre, map) = (tk.get_normalizers(), tk.get_pre_tokenizer(), byte_chars());
    let process = |s: &str| -> tk_encode::Result<Vec<String>> {
        let text = normalize_all(norms, s)?;
        SCRATCH.with(|c| {
            let (scratch, spans) = &mut *c.borrow_mut();
            spans.clear();
            pre.pre_tokenize(&text, scratch, spans)?;
            Ok(spans
                .iter()
                .map(|sp| {
                    let w = &text[sp.start as usize..sp.end as usize];
                    if byte_level { w.bytes().map(|x| map[x as usize]).collect() } else { w.to_string() }
                })
                .collect())
        })
    };
    let per = total / langs.len();
    let t0 = std::time::Instant::now();
    let texts: Vec<String> = langs.iter().map(|c| head(&format!("{data}/text/{c}.txt"), per)).collect();
    let read_s = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let (vocab_map, merges, feed_s);
    if kind == "plain" {
        let mut tr = BpeTrainer::builder().vocab_size(vocab).show_progress(false).build();
        tr.feed(texts.iter().flat_map(|t| t.split_inclusive('\n')), process).unwrap();
        feed_s = t0.elapsed().as_secs_f64();
        let r = tr.train_vocab().unwrap();
        (vocab_map, merges) = (r.0, r.1);
    } else {
        let mut tr = ParityBpeTrainer::builder().num_merges(vocab).total_symbols(true).show_progress(false).build();
        for (l, (c, t)) in langs.iter().zip(&texts).enumerate() {
            tr.feed_language_from_iter(l, t.split_inclusive('\n'), process).unwrap();
            let dev = std::fs::read_to_string(format!("{data}/flores/dev/{c}.txt")).unwrap();
            tr.feed_dev_language_from_iter(l, dev.split_inclusive('\n'), process).unwrap();
        }
        feed_s = t0.elapsed().as_secs_f64();
        let r = tr.do_train().unwrap();
        (vocab_map, merges) = (r.0, r.1);
    }
    let train_s = t0.elapsed().as_secs_f64() - feed_s;
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}/merges.txt")).unwrap());
    for (l, r) in &merges {
        writeln!(f, "{l} {r}").unwrap();
    }
    let mut v: Vec<_> = vocab_map.iter().collect();
    v.sort_by_key(|x| *x.1);
    let mut g = std::io::BufWriter::new(std::fs::File::create(format!("{out}/vocab.txt")).unwrap());
    for (t, i) in v {
        writeln!(g, "{i}\t{t}").unwrap();
    }
    println!("read_s={read_s:.3} feed_s={feed_s:.3} train_s={train_s:.3} merges={}", merges.len());
}
