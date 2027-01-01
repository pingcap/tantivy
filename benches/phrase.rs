use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use tantivy::query::{EnableScoring, PhraseQuery, Query};
use tantivy::schema::{Schema, TEXT};
use tantivy::{doc, Index, IndexWriter, Term};

const CANDIDATES: u32 = 256;

fn bench_phrase(c: &mut Criterion) {
    let abc = ["a", "b", "c"];
    let aac = ["a", "a", "c"];
    for (case, slop, terms, prefix, expected) in [
        ("miss", 1, abc, "a x x b ", 0),
        // b is inside a's range but too far from either occurrence.
        ("sparse_miss", 1, abc, "a x x x b x x x a ", 0),
        ("hit", 1, abc, "a b ", CANDIDATES),
        ("repeat_miss", 0, aac, "a ", 0),
        ("repeat_hit", 0, aac, "a a ", CANDIDATES),
        ("late_hit", 1, abc, "a x x b x x ", CANDIDATES),
    ] {
        let mut group = c.benchmark_group(format!("phrase_slop_{slop}/{case}"));
        let frequencies: &[usize] = if case == "late_hit" {
            &[2, 4, 8, 16, 64, 1024]
        } else {
            &[1, 64, 4096]
        };
        for &frequency in frequencies {
            let mut schema = Schema::builder();
            let field = schema.add_text_field("body", TEXT);
            let index = Index::create_in_ram(schema.build());
            let mut writer: IndexWriter = index.writer_with_num_threads(1, 50_000_000).unwrap();
            let text = if case == "late_hit" {
                // Both first lists are long, only the last pair matches, and c occurs once.
                format!("{}a b c", prefix.repeat(frequency - 1))
            } else {
                format!("{prefix}{}", "c ".repeat(frequency))
            };
            for _ in 0..CANDIDATES {
                writer.add_document(doc!(field => text.as_str())).unwrap();
            }
            // Keep c last in document-frequency order even when it occurs just once per document.
            writer.add_document(doc!(field => "c")).unwrap();
            writer.commit().unwrap();
            drop(writer);
            let searcher = index.reader().unwrap().searcher();
            assert_eq!(searcher.segment_readers().len(), 1);
            let segment = searcher.segment_reader(0);
            let terms = terms.map(|word| Term::from_field_text(field, word));
            let mut query = PhraseQuery::new(terms.to_vec());
            query.set_slop(slop);

            for (mode, scoring) in [
                ("filter", EnableScoring::disabled_from_searcher(&searcher)),
                ("score", EnableScoring::enabled_from_searcher(&searcher)),
            ] {
                let weight = query.weight(scoring).unwrap();
                assert_eq!(weight.count(segment).unwrap(), expected);
                let id = BenchmarkId::new(mode, frequency);
                group.bench_function(id, |b| {
                    b.iter(|| {
                        let mut sum = 0.0;
                        weight
                            .for_each(segment, &mut |_, score| sum += score)
                            .unwrap();
                        sum
                    });
                });
            }
        }
    }
}

criterion_group!(benches, bench_phrase);
criterion_main!(benches);
