# Learn: streaming an answer

A language model needs two to four seconds for an answer. It writes one word after the other, so we can show the first ones after about a second. That is
streaming, and the libraries do it for you. The interesting part is everything around it: what may be shown, how it ends, and what happens when somebody
leaves. Code: [`generation/stream.py`](../../src/bharat_law/generation/stream.py), [`api/routers/chat.py`](../../src/bharat_law/api/routers/chat.py).

## Two clocks

| Clock | Begins with the question, ends with | Why it matters |
| --- | --- | --- |
| Time to first token (TTFT) | the first word | It decides how fast the tool *feels* |
| Total | the checked answer | It decides how fast the tool *is* |

Streaming changes only the first one. What helps both is doing less before the model starts: a search takes about a second here, and a stored result none.

Watch out for what is counted. "The model answers in 0.7 s" says nothing if the search before it took 3 s. Our times begin when the question arrives.

## Server-Sent Events

The browser asks once, and the server keeps the connection open and sends lines of text:

```text
event: token
data: {"text": "Murder is punished with "}

event: final
data: {"state": "answered", "text": "Murder is punished with death or imprisonment for life [1].", ...}
```

A blank line ends an event. That is the whole protocol. WebSockets can do more (both directions), and need more: we only talk in one.

Browsers have `EventSource` for it, but that sends `GET` only, and then the question would stand in the address, in every log on the way (rule R5). So we use `POST`,
and the page reads the stream with `fetch`.

Our events:

```text
meta ─► token ─► token ─► … ─► final
                          └──► error
```

- `meta` has the sources. They are there seconds before the answer is finished, and a lawyer can already read them.
- `token` is a piece of a **draft**.
- `final` **replaces** the draft. `error` says that there is no answer.

## The draft and the answer

Here two wishes collide. Users want the first word at once. We want to check every sentence before anybody believes it, and a check needs the finished text.

| Way | First word | Risk |
| --- | --- | --- |
| Check first, then show | after 3 to 5 s | none |
| Check sentence by sentence | after 1.5 to 2 s | A sentence that is wrong only together with a later one gets through; text vanishes in the middle |
| **Show a draft, then replace it** | after 1 to 2 s | For some seconds there is something on the screen that nobody has checked |

We took the last one. It works only if the page *says* that it is a draft, and if whoever reads the stream takes `final` and not the sum of the tokens.

One sentence is an exception. If the sources do not answer, the model writes "The sources do not answer this question." We hold back a text that begins like this until it is
clear how it goes on. "The sources do not answer whether bail is possible, but …" is an answer and is shown; the bare sentence never is.

## Everything ends in one of two ways

Once the first event is sent, the status 200 is sent as well. It cannot become a 503 any more. So a failure in the middle needs an event of its own, and there is one rule: **a stream has exactly
one `final` or one `error`. If neither came, it was cut.** Without that rule, half an answer looks like a short one: "Bail can be granted" may have gone on with "only if".

What can go wrong in the middle:

| | How it looks | What we make of it |
| --- | --- | --- |
| The model reaches its limit | The text ends in the middle of a sentence. **The library reports no error**, only a field: `finish_reason = MAX_TOKENS` | `error: incomplete` |
| A filter of the provider stops it | The same, `SAFETY` or `RECITATION`; or no text at all | `error: incomplete` |
| The connection drops | An exception while reading | `error: unavailable`; never a second try, because a part is shown already |
| The first word does not come | Nothing | `error: timeout` after 15 s |
| The minute or the day is used up | 429 for both. Only a name in the details tells them apart | `busy` ("try again in a moment") or `quota` ("tomorrow") |

The first line is the one that most programs get wrong.

## Somebody leaves

A user closes the page. The model would write on, and we would pay for it. Our server notices it when it wants to send the next piece, and closes its generator. That has to go through all layers to the
connection to Gemini. In Python it does not do so by itself:

```python
async for piece in pieces:      # if this loop is left early, ``pieces`` stays open until the garbage collector comes
    yield piece

async with aclosing(pieces):    # this closes it now
    async for piece in pieces:
        yield piece
```

We had `aclosing` in all of our layers, and the request ran on all the same: the Gemini library has generators inside each other and does not close the inner ones. A test with a real connection showed it, a
test with a fake client did not. Now we cancel a last read, which goes through all of them (`_hang_up` in `gemini.py`).

`POST /chat`, without a stream, notices nothing when the client leaves. It writes to the end. That is documented and not solved.

## Thinking costs the first word

Gemini 2.5 can think before it writes. Thoughts come before the first word, so they are all part of TTFT. We switched them off, and the first word came after about a second instead of several.

But then the model declined "marital rape exception" with the exception as its second source: *"Sexual intercourse by a man with his own wife … is not rape"*. The words were different, and without thinking it did not see
that this is the same thing.

| Setting | Result with the same sources |
| --- | --- |
| no thinking | declined, each time |
| the question as "What **is the** marital rape exception?" | answered |
| the question as "What **is** marital rape exception?" | declined |
| budget of 256 tokens | answered twice, declined once |
| budget of 512 or 1,024 tokens | answered in all tries that had room to finish |

The second and third line are a warning. We had already written code that turns a subject into a question, because the first try worked. One more try showed that this was chance.

So: think only when it matters. If the model declines, it is asked **once more, with time to think**. Nothing has been shown yet, so nobody sees the change. Questions that are answered at once pay nothing.

"Nothing has been shown yet" has to be true. At first we held back only the exact sentence that means "not in the sources". But a model also says "The sources provided do not contain …". Those words were shown, then came the second answer
behind them, and the draft was two drafts in one. Now the first words are held back as long as they could still become a refusal. And if something was shown, there is no second look.

Two calls also need two times a limit, or one limit for both. The user waits for one answer, so both calls share its time.

Two traps here. Thoughts count as output, so the limit for the answer has to grow. And the budget is a wish: for 512 the model used between 842 and 1,218 tokens.

## Measure what you think you measure

Our first measurement had pauses of 26 s in every second or third question. The search index was busy with something else at that time, so we took that for the reason. It was wrong. The pauses came in the search
in one question and in the model in the next, and that cannot be one slow part.

The benchmark was the reason. It should measure without a cache, so it had a Redis client for an address where no Redis was. That client patiently tried again and again, with growing pauses, and gave up after 26 s. The
client of our API gives up after half a second. The benchmark timed its own trick.

## Things to try

- `curl -N -X POST localhost:8000/chat/stream -H "Content-Type: application/json" -d "{\"query\": \"what is anticipatory bail\"}"` and watch the events. `-N` switches off the buffer of curl.
- Ask the same question twice, and compare `source` and `timings_ms`.
- `BL_ANSWER__MAX_TOKENS=64`: every longer answer ends as `incomplete`, and not as half an answer.
- `BL_ANSWER__THINKING_TOKENS=1024`: compare `first_token` in `python -I -m bharat_law.benchmarks.answers --set concept-dev`. Each answer costs one of the free requests of the day.
- `BL_FLAGS__LLM__SECOND_LOOK=false`, and count the abstentions.
- Press Ctrl+C during a long answer and look at `bl_answers_total{state="left"}` in `/metrics`.
