use crate::decode::SPM_SPACE;
use crate::vocab::Vocab;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

struct Symbol {
    start: usize,
    len: usize,
    prev: i64,
    next: i64,
}

#[derive(PartialEq)]
struct Bigram {
    left: i64,
    right: i64,
    score: f32,
    len: usize,
}

impl Eq for Bigram {}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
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

    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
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

        let mut heap: BinaryHeap<Bigram> = BinaryHeap::new();
        for i in 1..syms.len() {
            self.try_add_bigram(&mut heap, &syms, &work, (i - 1) as i64, i as i64);
        }

        while let Some(top) = heap.pop() {
            let (l, r) = (top.left as usize, top.right as usize);
            let (Some(ls), Some(rs)) = (syms.get(l), syms.get(r)) else {
                continue;
            };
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
