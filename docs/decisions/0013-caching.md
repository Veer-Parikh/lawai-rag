# ADR-0013: Cached results: a strict guard, an epoch in every key, and no question text in Redis

- **Status:** Accepted
- **Date:** 2026-12-23
- **Deciders:** Claude Opus 5.6 (Phase 6; the owner delegated the design of the caches in the revamp spec)
- **Related:** [revamp spec](../superpowers/specs/2026-12-21-rag-learning-revamp-design.md) §5.9, [ADR-0010](0010-query-understanding.md) point 9, `src/bharat_law/cache/`,
  [Phase 6 audit](../audits/2026-12-23-phase-6.md)

## Context

The spec asks for exact, embedding, retrieval and semantic caches in Redis. A semantic hit needs a similarity of at least 0.95 and identical entities. Measured with our
embedding model, that rule gives a wrong answer for 115 of 187 pairs of different questions: "can a son claim maintenance from his father" and "can a
father claim maintenance from his son" have a similarity of 0.991 and name no entity at all.

## Decision

1. **The guard also compares the wording:** the text as it was typed, except for "please" and "what is" at the start, an article right after that, "of the" before an Act, capital letters
   and the sign at the end. "Define", "definition of" and "meaning of" count as the same. The test for each part of this list is not whether two questions mean the same, but whether a search finds
   the same for both. This is stricter than the spec. `flags.cache.semantic_guard = "entities"` gives the rule of the spec, for the comparison in Phase 11.
2. **An epoch in every key** (`Retriever.epoch`): code (as it was when the process started), settings, collection, a change counter of the ledger, the state of the record files and of
   the crosswalk, and the day. It is read before the search. Nothing is ever deleted by hand. The spec's `corpus_version` alone is not enough: it stays `v1` while documents are added.
3. **Lookups come after planning.** The key of the retrieval layer is the plan. A lookup before planning would save about 2 ms and would need the plan, with the user's words, in Redis.
4. **No text of a question in Redis,** only hashes, vectors and results. The doubts of a plan quote the question, so they are not stored; a question that gets a stored result has the same
   doubts in its own plan. Our own sentences may name a section or a day ("No text was found for IPC s. 9917"). Sessions stay in the memory of the process (ADR-0010, point 9).
5. **A Redis that writes to disk is not used.** Every new connection first reads `save` and `appendonly` (`core/clients.py`), because another server can take the place of the first one
   without an error that anybody sees. `/health` then says `down`.
6. **The flag `exact` waits for Phase 7:** it is for written answers, and there are none yet. Their key will be the plan key, a hash of the question as it was typed, the prompt version and the model.
   The plan key alone is not enough: it ignores capital letters, as the search does, but an A summary is a kind of police report and "a summary" is not. A similar question may share the *evidence* of
   another one, never its written answer.
7. **Multi-query and HyDE run after the lookups** (`Planner.widen`), so a stored result costs no LLM call.
8. **Not stored:** questions that were asked back or refused, and results in which something was missing (`partial`).
9. **The vector index is the one of Redis 8,** FLAT, with the guard as a filter inside the search.
10. **The reply says that it was stored** (`cache`: layer, age, similarity), and `fresh: true` searches again.
11. **A question waits for its turn** in `RedisStore`, which lets in as many as there are connections. The default pool raises an error when all are in use, which is the same class of error as an outage.
    Whoever had to wait first asks again whether Redis is still there: in the queue of the pool, 400 questions at once would wait for a silent Redis one after the other, the last one 10.6 s.
    The vectors of several texts are looked up in one call and stored in one: 58 single lookups took all connections for one question.

## Consequences

- 0 wrong answers on the 187 labelled pairs, and 10 instead of 51 hits on the 66 pairs with the same meaning. Real paraphrases ("penalty for stealing") almost never hit, with either guard.
- With this guard, similarity is only a second check. A hash of the text would find the same entries without a vector index.
- Every deployment and every index step empties the caches in effect. That is intended.
- The epoch costs about 2 ms per question.
- Two equal questions at the same moment are both searched. Phase 9 can change that if load tests show a need.
- **A Redis that answers slowly makes questions slower,** at 400 ms per answer by 2.5 to 4 s. Only one that does not answer within 0.5 s is left alone. We do not pause for a slow one: in a busy moment
  every call looks slow, and then the cache is needed most.
- **The epoch knows only what our own code reports.** `chunk` or `index` from a checkout older than this phase do not raise the counter, and a chunk store that is replaced by hand goes unnoticed for up to a day.

## Alternatives considered

- **A higher threshold** with the guard of the spec: at 0.99 there are still 37 wrong hits and only 17 right ones; at 0.995 two wrong ones and one right one.
- **Leave more out of the wording.** The first version also dropped plural endings, "is", "do" and signs: 44 right hits and 94 wrong ones ("a woman who is trafficked" and "a woman who trafficked"). The second
  dropped all articles: 36 and 69 ("is 304 a bailable" and "is 304 bailable": many people type 304A like that). The third still dropped "explain", "tell me", "give me" and "definition of": 13 and 3 ("give me copy
  of fir free of cost" finds other sections than the same words without "give me"). Each had passed all pairs that were known when it was written.
- **Ask an LLM or the reranker whether two questions are the same:** slower than the budget of 60 ms, and it can be wrong too.
- **Delete entries when something changes:** every writer would have to know about the cache.
- **An index in the process (hnswlib):** another dependency, lost with every restart, and entries would have to be expired by our own code.
