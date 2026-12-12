/// Load text sequence data for the binary language model.
///
/// Supports two formats:
///   - v1 (legacy): text_sequences.bin — train/test only, no magic header
///   - v2 (corpus): corpus_sequences.bin — train/val/test, magic 0x42495441
///
/// Auto-detected by checking the first 4 bytes for the magic number.

use std::fs;

/// Legacy dataset with train/test only (v1 format).
pub struct TextDataset {
    pub n_train: usize,
    pub n_test: usize,
    pub context_len: usize,
    pub vocab_size: usize,
    pub train_contexts: Vec<Vec<u8>>,
    pub train_targets: Vec<u8>,
    pub test_contexts: Vec<Vec<u8>>,
    pub test_targets: Vec<u8>,
}

/// Corpus dataset with train/val/test splits (v2 format).
pub struct CorpusDataset {
    pub n_train: usize,
    pub n_val: usize,
    pub n_test: usize,
    pub context_len: usize,
    pub vocab_size: usize,
    pub train_contexts: Vec<Vec<u8>>,
    pub train_targets: Vec<u8>,
    pub val_contexts: Vec<Vec<u8>>,
    pub val_targets: Vec<u8>,
    pub test_contexts: Vec<Vec<u8>>,
    pub test_targets: Vec<u8>,
}

const MAGIC: u32 = 0x42495441; // "BITA"

fn read_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

/// Read N context vectors of the given length from data at the given offset.
/// Returns the new offset after reading.
fn read_contexts(data: &[u8], offset: usize, n: usize, context_len: usize) -> (Vec<Vec<u8>>, usize) {
    let mut contexts = Vec::with_capacity(n);
    let mut off = offset;
    for _ in 0..n {
        let ctx = data[off..off + context_len].to_vec();
        contexts.push(ctx);
        off += context_len;
    }
    (contexts, off)
}

/// Load v1 (legacy) text data — train/test only.
pub fn load_text_data(path: &str) -> TextDataset {
    let data = fs::read(path).unwrap_or_else(|e| {
        panic!(
            "Failed to read {}: {}\nRun `python export_text_data.py` first.",
            path, e
        )
    });

    let n_train = read_u32(&data, 0) as usize;
    let n_test = read_u32(&data, 4) as usize;
    let context_len = read_u32(&data, 8) as usize;
    let vocab_size = read_u32(&data, 12) as usize;

    let mut offset = 16;

    let (train_contexts, new_off) = read_contexts(&data, offset, n_train, context_len);
    offset = new_off;

    let train_targets = data[offset..offset + n_train].to_vec();
    offset += n_train;

    let (test_contexts, new_off) = read_contexts(&data, offset, n_test, context_len);
    offset = new_off;
    let _ = offset; // suppress unused warning

    let test_targets = data[new_off..new_off + n_test].to_vec();

    TextDataset {
        n_train,
        n_test,
        context_len,
        vocab_size,
        train_contexts,
        train_targets,
        test_contexts,
        test_targets,
    }
}

/// Load v2 corpus data — train/val/test splits with magic header.
pub fn load_corpus_data(path: &str) -> CorpusDataset {
    let data = fs::read(path).unwrap_or_else(|e| {
        panic!(
            "Failed to read {}: {}\nRun `python export_corpus.py` first.",
            path, e
        )
    });

    let magic = read_u32(&data, 0);
    assert_eq!(magic, MAGIC, "Invalid magic number: expected 0x{:08X}, got 0x{:08X}", MAGIC, magic);

    let _version = read_u32(&data, 4);
    let context_len = read_u32(&data, 8) as usize;
    let vocab_size = read_u32(&data, 12) as usize;
    let n_train = read_u32(&data, 16) as usize;
    let n_val = read_u32(&data, 20) as usize;
    let n_test = read_u32(&data, 24) as usize;

    let mut offset = 28;

    // Train
    let (train_contexts, new_off) = read_contexts(&data, offset, n_train, context_len);
    offset = new_off;
    let train_targets = data[offset..offset + n_train].to_vec();
    offset += n_train;

    // Val
    let (val_contexts, new_off) = read_contexts(&data, offset, n_val, context_len);
    offset = new_off;
    let val_targets = data[offset..offset + n_val].to_vec();
    offset += n_val;

    // Test
    let (test_contexts, new_off) = read_contexts(&data, offset, n_test, context_len);
    offset = new_off;
    let _ = offset;
    let test_targets = data[new_off..new_off + n_test].to_vec();

    CorpusDataset {
        n_train,
        n_val,
        n_test,
        context_len,
        vocab_size,
        train_contexts,
        train_targets,
        val_contexts,
        val_targets,
        test_contexts,
        test_targets,
    }
}

/// Auto-detect format and load: returns either a CorpusDataset (v2) or a
/// TextDataset promoted to CorpusDataset (v1, with empty val split).
pub fn load_auto(path: &str) -> CorpusDataset {
    let data = fs::read(path).unwrap_or_else(|e| {
        panic!("Failed to read {}: {}", path, e)
    });

    let first_u32 = read_u32(&data, 0);
    if first_u32 == MAGIC {
        // v2 format
        drop(data); // free memory before re-reading via load_corpus_data
        load_corpus_data(path)
    } else {
        // v1 format — promote to CorpusDataset with empty val
        drop(data);
        let legacy = load_text_data(path);
        CorpusDataset {
            n_train: legacy.n_train,
            n_val: 0,
            n_test: legacy.n_test,
            context_len: legacy.context_len,
            vocab_size: legacy.vocab_size,
            train_contexts: legacy.train_contexts,
            train_targets: legacy.train_targets,
            val_contexts: Vec::new(),
            val_targets: Vec::new(),
            test_contexts: legacy.test_contexts,
            test_targets: legacy.test_targets,
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Random-access sample sources + zero-copy raw byte-span corpus (text8 scale-up)
// ═══════════════════════════════════════════════════════════════════

/// Random-access (context, target) source shared by materialized and raw-span splits.
pub trait Samples {
    fn len(&self) -> usize;
    fn context(&self, i: usize) -> &[u8];
    fn target(&self, i: usize) -> u8;
}

/// Borrowed view over legacy materialized `Vec<Vec<u8>>` splits.
pub struct VecSamples<'a> {
    pub contexts: &'a [Vec<u8>],
    pub targets: &'a [u8],
}

impl Samples for VecSamples<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.contexts.len()
    }
    #[inline]
    fn context(&self, i: usize) -> &[u8] {
        &self.contexts[i]
    }
    #[inline]
    fn target(&self, i: usize) -> u8 {
        self.targets[i]
    }
}

/// Stride-1 windows borrowed from one raw byte span: sample i = (raw[i..i+ctx], raw[i+ctx]).
/// Same pairing as `export_corpus.create_sequences_from_text` / `tools/export_text8_pilot.py`.
pub struct RawSplit {
    pub raw: Vec<u8>,
    pub context_len: usize,
}

impl Samples for RawSplit {
    #[inline]
    fn len(&self) -> usize {
        self.raw.len().saturating_sub(self.context_len)
    }
    #[inline]
    fn context(&self, i: usize) -> &[u8] {
        &self.raw[i..i + self.context_len]
    }
    #[inline]
    fn target(&self, i: usize) -> u8 {
        self.raw[i + self.context_len]
    }
}

impl RawSplit {
    /// Materialize windows `range` as legacy `(Vec<Vec<u8>>, targets)` (for APIs that need slices,
    /// e.g. chunked ngram-pcp training). Cost: `range.len() * (context_len + 25)` bytes.
    pub fn materialize(&self, range: std::ops::Range<usize>) -> (Vec<Vec<u8>>, Vec<u8>) {
        let ctx = range.clone().map(|i| self.context(i).to_vec()).collect();
        let tgt = range.map(|i| self.target(i)).collect();
        (ctx, tgt)
    }
}

/// text8 train/val/test as three raw byte spans read straight from the file (no window copies).
pub struct RawCorpusDataset {
    pub train: RawSplit,
    pub val: RawSplit,
    pub test: RawSplit,
}

pub const TEXT8_LEN: u64 = 100_000_000;
pub const TEXT8_VAL: (u64, u64) = (90_000_000, 90_100_000);
pub const TEXT8_TEST: (u64, u64) = (95_000_000, 95_100_000);

fn read_span(f: &mut fs::File, start: u64, end: u64) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut buf = vec![0u8; (end - start) as usize];
    f.seek(SeekFrom::Start(start))?;
    f.read_exact(&mut buf)?;
    Ok(buf)
}

impl RawCorpusDataset {
    /// Read ONLY train `0..train_bytes`, val and test spans from a raw text8 file.
    pub fn load_text8(path: &str, train_bytes: usize, context_len: usize) -> Self {
        let mut f = fs::File::open(path).unwrap_or_else(|e| panic!("Failed to open {}: {}", path, e));
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        assert_eq!(len, TEXT8_LEN, "{} is {} bytes, expected text8 = {}", path, len, TEXT8_LEN);
        assert!(
            train_bytes as u64 <= TEXT8_VAL.0,
            "--train-bytes {} would overlap the val split at {}",
            train_bytes,
            TEXT8_VAL.0
        );
        let mut rd = |a: u64, b: u64| {
            RawSplit { raw: read_span(&mut f, a, b).expect("text8 span read failed"), context_len }
        };
        let train = rd(0, train_bytes as u64);
        let val = rd(TEXT8_VAL.0, TEXT8_VAL.1);
        let test = rd(TEXT8_TEST.0, TEXT8_TEST.1);
        RawCorpusDataset { train, val, test }
    }

    /// Heap bytes held by the corpus (the three raw spans).
    pub fn memory_bytes(&self) -> usize {
        self.train.raw.capacity() + self.val.raw.capacity() + self.test.raw.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text8() -> &'static str {
        ["/tmp/text8", "/tmp/text8_dl/text8"].into_iter().find(|p| std::path::Path::new(p).is_file()).unwrap_or("/tmp/text8")
    }
    const PILOT: &str = "../text8_pilot_sequences.bin";

    fn assert_same<A: Samples, B: Samples>(a: &A, b: &B, name: &str) {
        assert_eq!(a.len(), b.len(), "{} length", name);
        for i in 0..a.len() {
            assert!(a.context(i) == b.context(i) && a.target(i) == b.target(i), "{} sample {} differs", name, i);
        }
    }

    #[test]
    fn raw_text8_matches_legacy_pilot_bin() {
        if !std::path::Path::new(text8()).is_file() || !std::path::Path::new(PILOT).exists() {
            eprintln!("SKIP raw_text8_matches_legacy_pilot_bin: {} or {} missing", text8(), PILOT);
            return;
        }
        let raw = RawCorpusDataset::load_text8(text8(), 1_000_000, 128);
        let legacy = load_auto(PILOT);
        assert_eq!(legacy.context_len, 128);
        let l = &legacy;
        assert_same(&raw.train, &VecSamples { contexts: &l.train_contexts, targets: &l.train_targets }, "train");
        assert_same(&raw.val, &VecSamples { contexts: &l.val_contexts, targets: &l.val_targets }, "val");
        assert_same(&raw.test, &VecSamples { contexts: &l.test_contexts, targets: &l.test_targets }, "test");
        assert_eq!(raw.train.len(), 999_872);
    }

    #[test]
    fn raw_10m_corpus_memory_bounded() {
        if !std::path::Path::new(text8()).is_file() {
            eprintln!("SKIP raw_10m_corpus_memory_bounded: {} missing", text8());
            return;
        }
        let raw = RawCorpusDataset::load_text8(text8(), 10_000_000, 128);
        assert_eq!(raw.train.len(), 10_000_000 - 128);
        let corpus = raw.memory_bytes();
        let eval = crate::stats::streaming_eval_buffer_bytes(raw.test.len());
        // traversal is O(1) (CoprimeOrder: 3 usizes); counted as 0 heap bytes.
        let total = corpus + eval;
        eprintln!("10M corpus={} B  eval buffers={} B  total={} B", corpus, eval, total);
        assert!(corpus <= 10_200_000);
        assert!(total < 50 * 1024 * 1024, "corpus+eval = {} B >= 50 MiB", total);
    }

    #[test]
    fn raw_split_windows() {
        let s = RawSplit { raw: b"abcdefg".to_vec(), context_len: 3 };
        assert_eq!(s.len(), 4);
        assert_eq!((s.context(0), s.target(0)), (&b"abc"[..], b'd'));
        assert_eq!((s.context(3), s.target(3)), (&b"def"[..], b'g'));
        let (c, t) = s.materialize(1..3);
        assert_eq!(c, vec![b"bcd".to_vec(), b"cde".to_vec()]);
        assert_eq!(t, b"ef".to_vec());
    }
}
