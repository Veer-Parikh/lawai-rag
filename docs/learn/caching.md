# Learn: caching

A search takes about a second here, and people ask the same things. A cache answers the second person from what the first one got. That is
easy. The hard part is to know when two questions are *the same*, and when an answer has become *old*. Code: [`cache/`](../../src/bharat_law/cache/).

## Three layers

| Layer | Question it answers | Key | Kept |
| --- | --- | --- | --- |
| Embedding | Did we compute the vector of this text? | model + text | 7 days; also in the memory of the process |
| Retrieval | Did we search for exactly this? | the *plan* of the question | 24 h |
| Semantic | Did we search for almost this? | the nearest earlier vector, plus a guard | 24 h |

The key of the retrieval layer is not what the user typed, but what the planner made of it. "u/s 302 I.P.C." and "Section 302 IPC" become the
same plan, so they share one entry. A follow-up ("and for theft?") is looked up as the complete question that it became.

We do not look anything up *before* planning. Planning takes 1 to 4 ms, so there is little to win, and the entry would have had to
contain the plan, and with it the words of the user. Written answers get their own layer in Phase 7 (flag `exact`), when there are some.

## Why similarity is not sameness

A semantic cache embeds the question, looks for the nearest earlier one, and takes its answer if the similarity is high, say 0.95. Many tutorials stop
there. These are measured with our model:

| Similarity | | |
| --- | --- | --- |
| 0.991 | can a **son** claim maintenance from his **father** | can a **father** claim maintenance from his **son** |
| 0.990 | statement **to** the police **by** a witness | statement **to** a witness **by** the police |
| 0.967 | when is a dying declaration admissible | when is a dying declaration **not** admissible |
| 0.758 | punishment for murder | what sentence does a murderer get |

The first three pairs need different answers, the last pair needs the same one. **No threshold separates them.** An embedding says what a text is
*about*, and a question and its opposite are about the same thing.

So similarity only proposes, and a **guard** decides. The guard of our spec compares what a question names: sections, Acts, dates, courts, intent. That
stops 302 and 304. It does not stop father and son, because neither names a section. Our guard therefore also compares the text itself. It leaves
out only "please" and "what is" at the start, an article right after that, "of the" before an Act, capital letters, and the sign at the end.

| Guard | Wrong answers (187 pairs that must not share one) | Right hits (66 pairs with the same meaning) |
| --- | --- | --- |
| similarity ≥ 0.95 and the same entities (our spec) | 115 | 51 |
| also the same words, without plural endings, articles, "is", "do" and signs (our first version) | 94 | 44 |
| also the same text, except for all articles and an opening such as "please explain" or "tell me" (second version) | 69 | 36 |
| the same, but an article may be missing only right after the opening (third version) | 3 | 13 |
| the same, but only "please", "what is" and "define" count as an opening (now) | 0 | 10 |

We lose four of five good hits, and all of the wrong ones. A lost hit costs a second. A wrong hit is a wrong statement about the law.

**An honest consequence:** with this guard the vector index does little. A hash of the remaining text would find the same entries. The
index stays as a second check, and because Phase 11 will compare both guards (`semantic_guard`).

### Who writes the test pairs?

Our first version removed more, and each part looked like a detail. It passed all 50 pairs that its author had written. Then a reviewer who had not
written it tried 142 other pairs, and 65 of them would have got a wrong answer:

| | |
| --- | --- |
| what should police do with a woman who **is** trafficked | what should police do with a woman who trafficked |
| what are the **terms** of bail | what is the **term** of bail |
| is **1/2** kg of charas a commercial quantity | is **1-2** kg of charas a commercial quantity |
| police kahe roko, mat jaane do (*stop him, do not let him go*) | police kahe roko mat, jaane do (*do not stop him, let him go*) |

So we wrote a second version, and it passed all pairs, the reviewer's too. The reviewer made new ones. Now one small word was enough:

| | |
| --- | --- |
| is 304 **a** bailable (*304A, as many people type it. Yes.*) | is 304 bailable (*No.*) |
| **a** beating father punishment (*he beats somebody*) | beating father punishment (*somebody beats him*) |
| warrant **a** gaya hai (*Hindi: a warrant has come*) | warrant gaya hai (*the warrant has gone*) |

58 of 79 new pairs shared an answer. There are two lessons. Whoever writes a rule thinks of the cases that the rule already handles, so **the pairs should come from
somebody else**. And pairs that helped to write a rule cannot show how good it is: we had read the reviewer's first pairs while writing the second version. **Only new pairs
can show it.** That is why the held-out questions of our search benchmark may never lead to a change in the code.

The third version was attacked with 275 new pairs. No two questions that shared an answer had another meaning, in wordings that people really type. But the reviewer also searched both and compared
what was found:

| | |
| --- | --- |
| **give me** copy of fir free of cost (*finds the free copy of a judgment, BNSS 404*) | copy of fir free of cost (*finds the free copy of the FIR, BNSS 173*) |

Both mean the same, and "give me" says nothing about the law. It still changes the vector and the ranking, so the second person would have got the worse result of the first one.
So "the same meaning" was the wrong question. The right one is: **would a search find the same?** That can be measured. Most of the pairs are in `benchmarks/cache_pairs.yaml`.

## When is an answer old?

Expiry times alone are not enough: a day is a long time after a correction. Deleting entries when something changes is error-prone, because
somebody has to think of every change. We put everything that an answer depends on **into the key**, as one hash, the *epoch*:

- the program itself (a hash of our source files, taken when it starts: later the files may be newer than the program that runs) and the settings;
- the collection behind the alias, its graph and its copy of the vectors (another graph finds other neighbours, although no document changed), and a counter that goes
  up whenever a document is chunked or indexed;
- the record files: sources and links, and the mapping of old to new sections;
- the day. "In force" is true for a day.

If one of them changes, the next question has another key and finds nothing. Nobody deletes anything; the old entries expire.

**The order matters.** The epoch is read *before* the search. If the corpus changes in between, a new result is stored under the old key, where nobody looks for
it. The other way round, an old result would be stored under the new key and shown for a day.

## What a cache knows about people

The keys are hashes, so nobody can read a question there. That is not enough, because a stored *result* can quote the question. "What ABCDE1234F refers to
was not understood" is a useful remark for the user, and a tax number in the cache. Such remarks are left out before storing, and a question that gets the
stored result adds its own. Look at the values too, not only at the keys. Section numbers and days can still be there, in our own sentences: "No text was found for IPC s. 9917."

**A Redis that writes to a disk gets nothing at all.** Vectors come from questions, and nothing about a question may reach a disk (rule R5). The API asks Redis for its
settings instead of trusting the compose file, and it asks on every new connection. The first version asked once. But another Redis can answer at the same address
a second later, and no error shows it. One gap is left: if somebody changes the settings of a running Redis by hand, we notice it only at the next new connection.

## A cache must be allowed to fail

- **Redis is gone:** the first question waits at most half a second, then Redis is left alone for ten seconds. Without that pause every question
  would wait. The metric counts `error`, the log says it once a minute, and `/health` says that Redis is down.
- **Many questions at once** are not an outage, but looked like one. The client library raises an error when all 20 connections are in use, and our code then switched the
  cache off for ten seconds, at the busiest moment. Of 100 equal questions at once 74 were searched, and that took 46 seconds. Now a question waits for a
  free connection, and 400 at once take 1.5 seconds.
- **Both together** were the next trap. If Redis hangs in such a moment, each group of 20 waits half a second for it, then the next group does the same, and the last of 400 questions has waited over
  ten seconds. So whoever had to wait asks again whether Redis is still there. Now all 400 are through after half a second.
- **One question can be a rush too.** To see what an unusual question wants, we compare it with 58 examples, and need their vectors. One lookup after the other, with a Redis that needs 100 ms per answer: 122 calls, 17 seconds.
  All at the same moment: one question took all connections, and now and then a lookup ran into the timeout, which switched the cache off. Redis can answer many keys in one call (`MGET`) and store many in one (a pipeline).
  Now it is 8 calls and about 5 seconds. **When many small questions go to the same place, look for the call that asks them together** before you ask them at the same time.
- **Redis is full:** it drops the entries that were not used for longest (`allkeys-lru`). If it refuses to store something, the metric counts `not_stored`.
- **Something was missing** in a result, for example a file that could not be read: it is shown with its warning, but not stored.

## What it costs, what it brings

Measured on the owner's laptop:

| | p50 | p95 | p95 on battery |
| --- | --- | --- | --- |
| Search | 589 ms | 753 ms | 2,200 ms |
| Instant answer from the records | 15 ms | 56 ms | |
| Stored, same plan | 4 ms | 7 ms | 20 ms |
| Stored, similar question | 16 ms | 21 ms | 57 ms |

The same code on the same laptop is three times slower on battery. **A time without the circumstances says little.** Ours also change with whatever else runs at that moment.

The first version took 44 ms for a stored answer, on a busy processor. 35 of them went into one line: counting the 38,000 rows of the ledger to see whether anything had changed. A counter
that is raised with every change takes 0.7 ms. In a cache, the question "is this still valid?" is asked every time, so it must be the cheapest part.

## Things to try

```powershell
python -I -m bharat_law.benchmarks.cache                      # wrong answers per guard, and times
$env:BL_FLAGS__CACHE__SEMANTIC_GUARD = "entities"             # the guard of the spec: the benchmark now fails, and says why
```

Ask `POST /search` the same question twice and look at `cache` in the reply. `"fresh": true` searches again. In Prometheus:
`sum by (layer, result) (rate(bl_cache_requests_total[5m]))`.
