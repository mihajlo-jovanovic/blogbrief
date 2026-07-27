# Daily Blog Brief — July 20, 2026

_3 posts selected from 3 new items · approximately 1 minute_

## Key themes

Two posts revisit assumptions about how data is stored and retrieved, and a third reads as a reminder that credentials leak through the boring paths.

## Retrieval and storage

Both posts measure a default that turned out to be wrong, and both report the size of the tradeoff rather than asserting a winner.

### What we learned putting a vector index behind a 40k-document corpus

Replacing a keyword index with a vector one moved recall@10 from 61% to 72%, but only after the chunking strategy changed: fixed-size 512-token splits cut sentences in half, while a sentence-window strategy kept the surrounding context. The window index cost 2.3x the storage and 4x the build time.

**Why it matters:** The default chunking in most tutorials is the thing to measure first, not the embedding model.

**Technical details:**

- Recall@10 went from 61% to 72% at the same token budget
- The sentence-window index was 2.3x larger
- Cross-encoder reranking added 3 points of recall and 180ms of p95 latency

[Read the original](https://blog.example.test/vector-index)

### SQLite's WAL mode is not a write-scaling strategy

WAL mode removes the reader-blocks-writer problem but leaves a single writer, so a benchmark that scales readers looks like a write win and is not one. The post shows a workload where enabling WAL improved p50 by 40% and left p99 write latency unchanged.

**Why it matters:** A single-writer database is a capacity decision, and WAL does not change it.

**Technical details:**

- p50 improved 40%; p99 write latency was unchanged
- Checkpoint starvation showed up only under sustained reads

[Read the original](https://blog.example.test/sqlite-wal)

## Worth noting

- [A postmortem of the npm token leak](https://other.example.test/npm-postmortem) — The token leaked through a CI log, and stayed valid for nine days.

---

Sources checked: 2  
New articles discovered: 3  
Articles analyzed: 3  
Articles included: 3  
Articles failed: 1
