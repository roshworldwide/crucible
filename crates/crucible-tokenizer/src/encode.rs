//! SPM encoding: text → token ids via the SentencePiece bigram-merge algorithm.
//!
//! Mirrors llama.cpp's `llm_tokenizer_spm`: seed one symbol per char, greedily merge the
//! adjacent pair whose concatenation is the highest-scoring known token, then emit each
//! surviving piece's id (or its raw bytes as `<0xNN>` byte tokens if unknown).

use crate::decode::SPM_SPACE;
use crate::vocab::Vocab;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// A span of the working text, as a node in a doubly-linked list (`prev`/`next` are
/// symbol indices, or `-1`). A merged-away symbol is marked by `len == 0`.
struct Symbol {
    start: usize,
    len: usize,
    prev: i64,
    next: i64,
}

/// A candidate merge of two adjacent symbols whose concatenation is a known token.
#[derive(PartialEq)]
struct Bigram {
    left: i64,
    right: i64,
    score: f32,
    /// Byte length of the merged text — used to reject stale heap entries.
    len: usize,
}

// `Eq` is required by `BinaryHeap`. f32 is not truly `Eq`, but `cmp` below is total
// (NaN folds into the tie-break), which is what the heap actually relies on; scores from
// GGUF are finite in practice.
impl Eq for Bigram {}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max = highest score; tie-break = smallest `left` index (so it sorts "greater").
        match self.score.partial_cmp(&other.score) {
            Some(Ordering::Equal) | None => other.left.cmp(&self.left),
            Some(ord) => ord,
        }
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Vocab {
    /// Encodes `text` into token ids, optionally bracketing with BOS/EOS.
    ///
    /// Always produces a segmentation (unknown characters fall back to their UTF-8 bytes
    /// as `<0xNN>` tokens, or the unknown token if the vocab has none), so it is infallible.
    #[must_use]
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(b) = self.bos_id {
                out.push(b);
            }
        }
        self.encode_spm(text, &mut out);
        if add_eos {
            if let Some(e) = self.eos_id {
                out.push(e);
            }
        }
        out
    }

    /// The core SPM pass (no BOS/EOS): preprocess, build symbols, merge, then emit (with
    /// byte fallback). No recursive resegmentation is needed: a bigram is only ever queued
    /// when its concatenated span is a known token, so every merged symbol's span is itself
    /// a known token.
    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
        // 1. Normalize: space → ▁, with one leading ▁ if `add_space_prefix`.
        let mut work = String::with_capacity(text.len() + SPM_SPACE.len_utf8());
        if self.add_space_prefix {
            work.push(SPM_SPACE);
        }
        for ch in text.chars() {
            work.push(if ch == ' ' { SPM_SPACE } else { ch });
        }
        if work.is_empty() {
            return;
        }

        // 2. One symbol per UTF-8 char, linked left→right.
        let mut syms: Vec<Symbol> = Vec::new();
        for (start, ch) in work.char_indices() {
            let idx = syms.len() as i64;
            syms.push(Symbol {
                start,
                len: ch.len_utf8(),
                prev: idx - 1,
                next: idx + 1,
            });
        }
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        }

        // 3. Seed the heap with every adjacent known-token bigram.
        let mut heap: BinaryHeap<Bigram> = BinaryHeap::new();
        for i in 1..syms.len() {
            self.try_add_bigram(&mut heap, &syms, &work, (i - 1) as i64, i as i64);
        }

        // 4. Greedily merge the best bigram, rejecting stale ones, until the heap drains.
        while let Some(top) = heap.pop() {
            let (l, r) = (top.left as usize, top.right as usize);
            let (Some(ls), Some(rs)) = (syms.get(l), syms.get(r)) else {
                continue;
            };
            // Stale: an endpoint was consumed, or its span changed since this was queued.
            if ls.len == 0 || rs.len == 0 || ls.len + rs.len != top.len {
                continue;
            }
            let r_next = rs.next;
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            syms[l].next = r_next;
            if r_next >= 0 {
                syms[r_next as usize].prev = top.left;
            }
            let (l_prev, l_next) = (syms[l].prev, syms[l].next);
            self.try_add_bigram(&mut heap, &syms, &work, l_prev, top.left);
            self.try_add_bigram(&mut heap, &syms, &work, top.left, l_next);
        }

        // 5. Emit surviving pieces (byte fallback for unknown spans).
        let mut i: i64 = 0;
        while i >= 0 {
            let Some(sym) = syms.get(i as usize) else {
                break;
            };
            let piece = work.get(sym.start..sym.start + sym.len).unwrap_or("");
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                for &b in piece.as_bytes() {
                    out.push(self.byte_to_id[b as usize].unwrap_or(self.unk_resolved));
                }
            }
            i = sym.next;
        }
    }

    /// Pushes the `(left, right)` merge onto the heap iff its concatenated span is a known
    /// token (keyed by that token's score). No-ops on dead/out-of-range symbols.
    fn try_add_bigram(
        &self,
        heap: &mut BinaryHeap<Bigram>,
        syms: &[Symbol],
        text: &str,
        left: i64,
        right: i64,
    ) {
        if left < 0 || right < 0 {
            return;
        }
        let (Some(l), Some(r)) = (syms.get(left as usize), syms.get(right as usize)) else {
            return;
        };
        if l.len == 0 || r.len == 0 {
            return;
        }
        let Some(piece) = text.get(l.start..r.start + r.len) else {
            return;
        };
        if let Some(&id) = self.token_to_id.get(piece) {
            let score = self
                .scores
                .get(id as usize)
                .copied()
                .unwrap_or(f32::NEG_INFINITY);
            heap.push(Bigram {
                left,
                right,
                score,
                len: piece.len(),
            });
        }
    }
}
