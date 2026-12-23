# Learn: query understanding

Search finds text that resembles a question. It does not know what the question wants. This note explains what happens before the
search, and why many questions never reach it. Code: [`plan.py`](../../src/bharat_law/query/plan.py) and its neighbours in
[`query/`](../../src/bharat_law/query/).

```text
question ─► clean ─► entities ─► intent ─► route ─┬─► fast      answer from our records, no search
                                    ▲             ├─► search    hybrid search, with filters read from the question
             follow-up? rewrite ────┘             ├─► clarify   ask back
                                                  └─► refuse    not about law
```

## Clean and read

People type "u/s 302 I.P.C.", "498a ipc", "BNS 103 (2)". Cleaning unifies quotes, spaces and abbreviations. Regular expressions then read
the **entities**: Acts, sections, dates, courts, years and case citations. Rules suit this job. The set of Acts is known, a rule never
invents a section, and every rule has a test.

Dates are the hard part, because the law changed on one day. "On 1 June 2024" names one legal position, so it becomes a date filter.
"In 2024" names two. Guessing would be wrong half of the time, so we say so and ask for the day.

## Intent: rules, then centroids

Nine intents, from `exact_lookup` to `out_of_scope`. Rules decide the clear ones: a section and nothing else is a lookup, "vs" between two
sections is a comparison. For the rest we compare meanings:

1. Four intents cannot be told apart by rules: `conceptual`, `case_law`, `advice_seeking` and `out_of_scope`. Each has 10 to 20 example
   questions. We embed them and average the vectors: that is the **centroid** of the group.
2. The question is embedded too. The nearest centroid wins, if it leads clearly. Otherwise the question counts as `conceptual`, which
   is simply searched.

This is the smallest useful classifier: no training, no extra model, and a new example is one line of YAML. An LLM would do it better
but costs a slow, rationed call per question.

The two mistakes are not equal. Searching for a pizza recipe wastes a second. Refusing a real legal question fails the user. So a
refusal needs a second sign: no legal word anywhere in the question.

## The fast path

"Is IPC 302 still in force?" has one correct answer, and we have it on record. The fast path fills templates from the chunk store, the
crosswalk and the dates in `legal/acts.py`, in milliseconds. A search could only rank texts that look similar.

Its rule is: **certain, or not at all.** Every part of the question has to be accounted for. If a word is not explained by the section shown, or a
number was not read, there is more to it than a lookup, and the normal search takes over. The numbers matter most. "Is IPC no. 497 in force?" once
lost its number on the way, and got a correct answer to another question: whether the IPC is in force.

A template is only as true as its records, and that is where this phase went wrong first. A review asked for the old section behind BNS 308,
extortion. We answered "none: it is new". Our parser had read the table's "383-389" as an empty cell. The answer was instant, fluent and
false. Two habits follow. A parser must stop at what it cannot read, instead of skipping it. And a sentence should say what the record
says ("the mapping table has no row for…"), not what we conclude from it ("there is no…").

The source can be wrong too. The official-looking table prints section 288 beside a heading that belongs to 228. We found it by comparing the texts of every
pair: two sections that correspond should share words. Such a correction is written down in code with its reason, so that anyone can check it.

## Follow-ups

"And what is the punishment for that?" matches hundreds of texts and means none of them. An LLM rewrites it with the earlier
questions of the session: "What is the punishment for section 379 IPC?" The new question is then planned from the start and may well
take the fast path.

LLMs like to help. Asked for "and under the BNS?" they may answer "section 103 BNS" from memory. That could be right, but nobody has
checked it. So a rewrite that contains a number, an Act, a case or a name nobody typed is thrown away. So is "section 302 BNS" after a question
about 302 IPC: both parts were typed, but not together. The opposite mistake is as bad: "What does
the corresponding section say?" is a fine sentence, but the subject is gone. That is thrown away too, and the user is asked back.

## Two ways to search better, switched off

- **Multi-query.** Three other wordings are searched as well, and all lists are fused. It helps when the user's words are not the law's.
- **HyDE.** An LLM invents a passage that could answer the question, and we search for real passages like it. An invented passage is
  often closer to a statute than the question is. It is only a search key and is never shown as evidence.

In a trial with six hard questions, multi-query found the right section for two that failed without it, and HyDE for none. Six
questions prove nothing. Phase 11 measures both properly.

## Things to try

```powershell
python -I -m bharat_law.benchmarks.smoke --only fast-date fast-date-unclear ask-back-act talk-punishment
$env:BL_FLAGS__QUERY__FAST_PATH = "false"      # the same lookups through the search
$env:BL_FLAGS__QUERY__MULTI_QUERY = "true"     # one Gemini call per question; then --only concept-sudden-fight
```

The `plan` in the reply of `POST /search` shows every step: what was read, what was rewritten, and which filters were set.
