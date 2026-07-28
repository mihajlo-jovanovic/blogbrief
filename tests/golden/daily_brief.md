# Daily Blog Brief — July 20, 2026

_6 posts selected from 6 new items · approximately 1 minute_

## Key themes

Today's posts are mostly about defaults that turned out to be expensive, in retrieval indexes, in database indexes, and in evaluation harnesses.

## Retrieval and storage

Three posts measure a default rather than asserting one, and all three report the size of the tradeoff they found.

### [What we learned putting a vector index behind a 40k-document corpus](https://blog.example.test/vector-index)

A team swapped a keyword index for a vector one and found the chunking strategy mattered more than the embedding model.

- Recall@10 went from 61% to 72% at the same token budget
- Fixed-size 512-token splits cut sentences in half; sentence windows did not
- The sentence-window index cost 2.3x the storage and 4x the build time
- Measure chunking before shopping for a better embedding model

### [SQLite's WAL mode is not a write-scaling strategy](https://blog.example.test/sqlite-wal)

WAL mode removes the reader-blocks-writer problem but leaves the single writer exactly where it was.

- p50 improved 40%; p99 write latency was unchanged
- A reader-scaling benchmark reads as a write win and is not one
- Checkpoint starvation appeared only under sustained reads
- A single-writer database is a capacity decision WAL does not defer

### [Partial indexes paid for themselves in a week](https://blog.example.test/partial-indexes)

Replacing three full indexes with partial ones on a 400M-row table cut write amplification without touching read plans.

- Index footprint fell from 71GB to 9GB
- Bulk insert throughput rose 3.1x; no query plan regressed
- Index size is a write cost, and most rows are never queried

## Measurement and operations

Two arguments about instruments that quietly stop telling the truth.

### [Your tokenizer is quietly changing your eval numbers](https://other.example.test/tokenizer-drift)

Two tokenizer revisions of the same model family produced a four-point gap on an unchanged benchmark.

- Four points of accuracy moved with no change to weights or prompts
- Whitespace handling accounted for most of the gap
- Pin the tokenizer revision or the eval measures the tokenizer

### [Against dashboards](https://other.example.test/against-dashboards)

An argument that dashboards encode yesterday's outage and quietly stop being read.

- Alerting on a question beats maintaining a wall of answered ones

## Worth noting

- [A postmortem of the npm token leak](https://other.example.test/npm-postmortem) — The token leaked through a CI log, and stayed valid for nine days.

---

Sources checked: 2  
New articles discovered: 6  
Articles analyzed: 6  
Articles included: 6  
Articles failed: 1
