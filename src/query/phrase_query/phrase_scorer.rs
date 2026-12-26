use std::cmp::Ordering;
use std::collections::HashMap;

use crate::docset::{DocSet, TERMINATED};
use crate::fieldnorm::FieldNormReader;
use crate::postings::Postings;
use crate::query::bm25::Bm25Weight;
use crate::query::{Intersection, Scorer};
use crate::{DocId, Score, Term};

struct PostingsWithOffset<TPostings> {
    offset: u32,
    ordinal: usize,
    postings: TPostings,
}

impl<TPostings: Postings> PostingsWithOffset<TPostings> {
    fn new(
        segment_postings: TPostings,
        offset: u32,
        ordinal: usize,
    ) -> PostingsWithOffset<TPostings> {
        PostingsWithOffset {
            offset,
            ordinal,
            postings: segment_postings,
        }
    }

    pub fn positions(&mut self, output: &mut Vec<u32>) {
        self.postings.positions_with_offset(self.offset, output)
    }
}

impl<TPostings: Postings> DocSet for PostingsWithOffset<TPostings> {
    fn advance(&mut self) -> DocId {
        self.postings.advance()
    }

    fn seek(&mut self, target: DocId) -> DocId {
        self.postings.seek(target)
    }

    fn doc(&self) -> DocId {
        self.postings.doc()
    }

    fn size_hint(&self) -> u32 {
        self.postings.size_hint()
    }
}

pub struct PhraseScorer<TPostings: Postings> {
    intersection_docset: Intersection<PostingsWithOffset<TPostings>, PostingsWithOffset<TPostings>>,
    matcher: PhraseMatcher,
    phrase_count: u32,
    fieldnorm_reader: FieldNormReader,
    similarity_weight_opt: Option<Bm25Weight>,
}

pub(crate) struct PhraseMatcher {
    num_terms: usize,
    // Scratch buffers reused by both segment scoring and single-document evaluation. Matching
    // clears or overwrites their contents while retaining capacity to avoid per-document
    // allocations; consequently, capacity tracks the largest document seen by this matcher.
    left_positions: Vec<u32>,
    right_positions: Vec<u32>,
    window: Option<PositionWindow>,
}

/// Returns true if and only if the two sorted arrays contain a common element
fn intersection_exists(left: &[u32], right: &[u32]) -> bool {
    let mut left_index = 0;
    let mut right_index = 0;
    while left_index < left.len() && right_index < right.len() {
        let left_val = left[left_index];
        let right_val = right[right_index];
        match left_val.cmp(&right_val) {
            Ordering::Less => {
                left_index += 1;
            }
            Ordering::Equal => {
                return true;
            }
            Ordering::Greater => {
                right_index += 1;
            }
        }
    }
    false
}

pub(crate) fn intersection_count(left: &[u32], right: &[u32]) -> usize {
    let mut left_index = 0;
    let mut right_index = 0;
    let mut count = 0;
    while left_index < left.len() && right_index < right.len() {
        let left_val = left[left_index];
        let right_val = right[right_index];
        match left_val.cmp(&right_val) {
            Ordering::Less => {
                left_index += 1;
            }
            Ordering::Equal => {
                count += 1;
                left_index += 1;
                right_index += 1;
            }
            Ordering::Greater => {
                right_index += 1;
            }
        }
    }
    count
}

/// Intersect twos sorted arrays `left` and `right` and outputs the
/// resulting array in left.
///
/// Returns the length of the intersection
#[inline]
fn intersection(left: &mut Vec<u32>, right: &[u32]) {
    let mut left_index = 0;
    let mut right_index = 0;
    let mut count = 0;
    let left_len = left.len();
    let right_len = right.len();
    while left_index < left_len && right_index < right_len {
        let left_val = left[left_index];
        let right_val = right[right_index];
        match left_val.cmp(&right_val) {
            Ordering::Less => {
                left_index += 1;
            }
            Ordering::Equal => {
                left[count] = left_val;
                count += 1;
                left_index += 1;
                right_index += 1;
            }
            Ordering::Greater => {
                right_index += 1;
            }
        }
    }
    left.truncate(count);
}

/// Each slot aligns raw positions by its own query offset, even when several
/// occurrences of one term share a single posting list.
struct Slot {
    posting: usize,
    first: usize,
    previous: Option<usize>,
    shift: i64,
}

struct PositionWindow {
    slots: Vec<Slot>,
    positions: Vec<Vec<u32>>,
    cursors: Vec<usize>,
    slop: i64,
}

impl PositionWindow {
    fn new(num_terms: usize, slop: u32) -> Self {
        let slots = (0..num_terms)
            .map(|i| Slot {
                posting: i,
                first: i,
                previous: None,
                shift: 0,
            })
            .collect();
        Self {
            slots,
            positions: vec![Vec::new(); num_terms],
            cursors: vec![0; num_terms],
            slop: i64::from(slop),
        }
    }

    /// A common window of aligned positions budgets gaps across the entire phrase.
    /// Shifting a pair of adjacent terms past one another costs two positions.
    /// Each cursor advances monotonically, independently of posting-list order.
    fn count(&mut self, mut load: impl FnMut(usize, &mut Vec<u32>), stop_at_first: bool) -> u32 {
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.previous.is_none() {
                load(slot.posting, &mut self.positions[i]);
            }
        }
        self.cursors.fill(0);
        let mut count = 0;
        let mut lower = 0i64;
        loop {
            let mut min = i64::MAX;
            let mut max = i64::MIN;
            for (i, slot) in self.slots.iter().enumerate() {
                let positions = &self.positions[slot.first];
                let mut required = lower - slot.shift;
                if let Some(previous) = slot.previous {
                    // A document position cannot satisfy two occurrences of a term.
                    let prev = self.cursors[previous];
                    required = required.max(i64::from(positions[prev]) + 1);
                    self.cursors[i] = self.cursors[i].max(prev + 1);
                }
                let cursor = &mut self.cursors[i];
                loop {
                    let Some(&position) = positions.get(*cursor) else {
                        return count;
                    };
                    if i64::from(position) >= required {
                        let aligned = i64::from(position) + slot.shift;
                        min = min.min(aligned);
                        max = max.max(aligned);
                        break;
                    }
                    *cursor += 1;
                }
            }
            // Positions below this bound can never fit because the right edge only grows.
            lower = max - self.slop;
            if min >= lower {
                if stop_at_first {
                    return 1;
                }
                count += 1;
                // Consume each slot once. Overlaps such as "a a" in "a a a" still count.
                for cursor in &mut self.cursors {
                    *cursor += 1;
                }
            }
        }
    }
}

impl PhraseMatcher {
    pub(crate) fn new(num_terms: usize, slop: u32) -> Self {
        PhraseMatcher {
            num_terms,
            left_positions: Vec::new(),
            right_positions: Vec::new(),
            window: (slop > 0).then(|| PositionWindow::new(num_terms, slop)),
        }
    }

    pub(crate) fn for_terms(terms: &[(usize, Term)], slop: u32) -> Self {
        let mut matcher = Self::new(terms.len(), slop);
        let mut seen = HashMap::with_capacity(terms.len());
        let max_offset = terms.last().unwrap().0;
        // Custom gaps can be as wide as u32::MAX. Align them in i64, outside the
        // posting decoder, so adding the offset cannot wrap a document position.
        if matcher.window.is_none() && max_offset - terms[0].0 > terms.len() - 1 {
            matcher.window = Some(PositionWindow::new(terms.len(), slop));
        }
        for (i, (_, term)) in terms.iter().enumerate() {
            if let Some(previous) = seen.insert(term, i) {
                let window = matcher
                    .window
                    .get_or_insert_with(|| PositionWindow::new(terms.len(), slop));
                let first = window.slots[previous].first;
                let slot = &mut window.slots[i];
                slot.first = first;
                slot.previous = Some(previous);
            }
        }
        if let Some(window) = &mut matcher.window {
            for (slot, (offset, _)) in window.slots.iter_mut().zip(terms) {
                slot.shift = (max_offset - offset) as i64;
            }
        }
        matcher
    }

    /// Only the exact intersection path reads pre-aligned postings.
    pub(crate) fn posting_offset(&self, offset: usize) -> u32 {
        if self.window.is_some() {
            0
        } else {
            offset as u32
        }
    }

    pub(crate) fn is_repeated(&self, i: usize) -> bool {
        matches!(&self.window, Some(window) if window.slots[i].previous.is_some())
    }

    pub(crate) fn phrase_exists(
        &mut self,
        load_positions: impl FnMut(usize, &mut Vec<u32>),
    ) -> bool {
        if let Some(window) = &mut self.window {
            return window.count(load_positions, true) != 0;
        }
        self.compute_phrase_match(load_positions);
        intersection_exists(&self.left_positions, &self.right_positions)
    }

    pub(crate) fn phrase_count(&mut self, load_positions: impl FnMut(usize, &mut Vec<u32>)) -> u32 {
        if let Some(window) = &mut self.window {
            return window.count(load_positions, false);
        }
        self.compute_phrase_match(load_positions);
        intersection_count(&self.left_positions, &self.right_positions) as u32
    }

    pub(crate) fn get_intersection(&mut self) -> &[u32] {
        intersection(&mut self.left_positions, &self.right_positions);
        &self.left_positions
    }

    fn compute_phrase_match(&mut self, mut load_positions: impl FnMut(usize, &mut Vec<u32>)) {
        load_positions(0, &mut self.left_positions);
        for i in 1..self.num_terms - 1 {
            load_positions(i, &mut self.right_positions);
            intersection(&mut self.left_positions, &self.right_positions);
            if self.left_positions.is_empty() {
                return;
            }
        }
        load_positions(self.num_terms - 1, &mut self.right_positions);
    }
}

impl<TPostings: Postings> PhraseScorer<TPostings> {
    pub(crate) fn new_with_offset(
        term_postings: Vec<(usize, TPostings)>,
        similarity_weight_opt: Option<Bm25Weight>,
        fieldnorm_reader: FieldNormReader,
        slop: u32,
        offset: usize,
    ) -> Self {
        let matcher = PhraseMatcher::new(term_postings.len(), slop);
        Self::with_matcher(
            term_postings,
            similarity_weight_opt,
            fieldnorm_reader,
            matcher,
            offset,
        )
    }

    pub(crate) fn with_matcher(
        term_postings_with_offset: Vec<(usize, TPostings)>,
        similarity_weight_opt: Option<Bm25Weight>,
        fieldnorm_reader: FieldNormReader,
        mut matcher: PhraseMatcher,
        offset: usize,
    ) -> Self {
        let max_offset = term_postings_with_offset
            .iter()
            .map(|&(offset, _)| offset)
            .max()
            .unwrap_or(0)
            + offset;
        let num_docsets = term_postings_with_offset.len();
        let postings_with_offsets = term_postings_with_offset
            .into_iter()
            .enumerate()
            .map(|(ordinal, (offset, postings))| {
                PostingsWithOffset::new(
                    postings,
                    matcher.posting_offset(max_offset - offset),
                    ordinal,
                )
            })
            .collect::<Vec<_>>();
        let mut intersection_docset = Intersection::new(postings_with_offsets);
        // Intersection sorts by document frequency. Keep the windows in query order.
        if let Some(window) = &mut matcher.window {
            for posting in 0..num_docsets {
                let ordinal = intersection_docset.docset_mut_specialized(posting).ordinal;
                window.slots[ordinal].posting = posting;
            }
        }
        let mut scorer = PhraseScorer {
            intersection_docset,
            matcher,
            phrase_count: 0u32,
            similarity_weight_opt,
            fieldnorm_reader,
        };
        if scorer.doc() != TERMINATED && !scorer.phrase_match() {
            scorer.advance();
        }
        scorer
    }

    pub fn phrase_count(&self) -> u32 {
        self.phrase_count
    }

    pub(crate) fn get_intersection(&mut self) -> &[u32] {
        self.matcher.get_intersection()
    }

    fn phrase_match(&mut self) -> bool {
        let intersection_docset = &mut self.intersection_docset;
        let load_positions = |index: usize, output: &mut Vec<u32>| {
            intersection_docset
                .docset_mut_specialized(index)
                .positions(output);
        };
        if self.similarity_weight_opt.is_some() {
            let count = self.matcher.phrase_count(load_positions);
            self.phrase_count = count;
            count > 0u32
        } else {
            self.matcher.phrase_exists(load_positions)
        }
    }
}

impl<TPostings: Postings> DocSet for PhraseScorer<TPostings> {
    fn advance(&mut self) -> DocId {
        loop {
            let doc = self.intersection_docset.advance();
            if doc == TERMINATED || self.phrase_match() {
                return doc;
            }
        }
    }

    fn seek(&mut self, target: DocId) -> DocId {
        debug_assert!(target >= self.doc());
        let doc = self.intersection_docset.seek(target);
        if doc == TERMINATED || self.phrase_match() {
            return doc;
        }
        self.advance()
    }

    fn doc(&self) -> DocId {
        self.intersection_docset.doc()
    }

    fn size_hint(&self) -> u32 {
        self.intersection_docset.size_hint()
    }
}

impl<TPostings: Postings> Scorer for PhraseScorer<TPostings> {
    fn score(&mut self) -> Score {
        let doc = self.doc();
        let fieldnorm_id = self.fieldnorm_reader.fieldnorm_id(doc);
        if let Some(similarity_weight) = self.similarity_weight_opt.as_ref() {
            similarity_weight.score(fieldnorm_id, self.phrase_count)
        } else {
            1.0f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_intersection_sym(left: &[u32], right: &[u32], expected: &[u32]) {
        for (a, b) in [(left, right), (right, left)] {
            let mut positions = a.to_vec();
            assert_eq!(intersection_count(a, b), expected.len());
            intersection(&mut positions, b);
            assert_eq!(positions, expected);
        }
    }

    #[test]
    fn test_intersection() {
        test_intersection_sym(&[1], &[1], &[1]);
        test_intersection_sym(&[1], &[2], &[]);
        test_intersection_sym(&[], &[2], &[]);
        test_intersection_sym(&[5, 7], &[1, 5, 10, 12], &[5]);
        test_intersection_sym(&[1, 5, 6, 9, 10, 12], &[6, 8, 9, 12], &[6, 9, 12]);
    }
    fn check_window(lists: &[&[u32]], slop: u32, expected: u32) {
        let mut matcher = PhraseMatcher::new(lists.len(), slop);
        let load = |i: usize, output: &mut Vec<u32>| {
            output.clear();
            output.extend_from_slice(lists[i]);
        };
        assert_eq!(matcher.phrase_count(load), expected);
        assert_eq!(matcher.phrase_exists(load), expected != 0);
    }

    #[test]
    fn test_slop() {
        check_window(&[&[1], &[2]], 1, 1);
        check_window(&[&[1], &[3]], 1, 0);
        check_window(&[&[1], &[3]], 2, 1);
        check_window(&[&[], &[2]], 100000, 0);
        check_window(&[&[5, 7, 11], &[1, 5, 10, 12]], 1, 2);
        for slop in [1, 10] {
            check_window(&[&[1, 5, 6, 9, 10, 12], &[6, 8, 9, 12]], slop, 4);
        }
        check_window(&[&[1, 3, 5], &[2, 4, 6]], 1, 3);
        check_window(&[&[1, 3, 5], &[2, 4, 6]], 0, 0);
        check_window(&[&[1, 2], &[1]], 1, 1);
        check_window(&[&[3], &[4]], 2, 1);
        check_window(&[&[11], &[10, 12]], 1, 1);
        check_window(&[&[10, 12], &[11]], 1, 1);
        check_window(&[&[0, 1], &[1, 2]], 1, 2);
    }

    #[test]
    fn test_multi_term_slop_is_independent_of_posting_order() {
        check_window(&[&[1], &[2], &[2]], 1, 1);
        check_window(&[&[2], &[1], &[2]], 1, 1);
        check_window(&[&[2], &[2], &[1]], 1, 1);
        check_window(&[&[2], &[2], &[1], &[2]], 1, 1);
        check_window(&[&[1], &[2], &[2], &[2]], 1, 1);
        check_window(&[&[1], &[2], &[1]], 1, 1);
        check_window(&[&[1], &[3], &[2]], 1, 0);
        check_window(&[&[1], &[3], &[2]], 2, 1);
    }
}

#[cfg(all(test, feature = "unstable"))]
mod bench {

    use test::Bencher;

    use super::*;

    fn bench_window(b: &mut Bencher, lists: &[&[u32]]) {
        let mut matcher = PhraseMatcher::new(lists.len(), 2);
        b.iter(|| {
            matcher.phrase_count(|i, output| {
                output.clear();
                output.extend_from_slice(lists[i]);
            })
        });
    }

    #[bench]
    fn bench_intersection_short_slop(b: &mut Bencher) {
        bench_window(b, &[&[1, 5, 10, 12], &[5, 7], &[6, 10]]);
    }

    #[bench]
    fn bench_intersection_short(b: &mut Bencher) {
        let mut left = Vec::new();
        b.iter(|| {
            left.clear();
            left.extend_from_slice(&[1, 5, 10, 12]);
            let right = [5, 7];
            intersection(&mut left, &right);
        });
    }

    #[bench]
    fn bench_intersection_medium_slop(b: &mut Bencher) {
        let data: Vec<u32> = (0..100).collect();
        bench_window(b, &[&data, &[5, 7, 55, 200]]);
    }

    #[bench]
    fn bench_intersection_medium_multi_term_slop(b: &mut Bencher) {
        let data: Vec<u32> = (0..100).collect();
        bench_window(b, &[&data, &[5, 7, 55, 200], &[8, 10, 56]]);
    }

    #[bench]
    fn bench_intersection_medium(b: &mut Bencher) {
        let mut left = Vec::new();
        let left_data: Vec<u32> = (0..100).collect();
        b.iter(|| {
            left.clear();
            left.extend_from_slice(&left_data);
            let right = [5, 7, 55, 200];
            intersection(&mut left, &right);
        });
    }

    #[bench]
    fn bench_intersection_count_short(b: &mut Bencher) {
        b.iter(|| {
            let left = [1, 5, 10, 12];
            let right = [5, 7];
            intersection_count(&left, &right);
        });
    }
}
