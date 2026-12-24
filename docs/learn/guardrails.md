# Learn: guardrails

A language model writes fluent sentences, and a wrong one looks like a right one. Guardrails are the code around it: one part reads the question before anything else does, the other
part reads the answer before it counts. Code: [`guardrails/`](../../src/bharat_law/guardrails/), [`query/scope.py`](../../src/bharat_law/query/scope.py).

## The strongest guardrail asks no model

| | |
| --- | --- |
| The search found nothing good (tier LOW) | We say so. The model is not asked |
| "section 302 IPC", "what replaced 420 IPC" | Our records answer, with a template |
| "murder law in Texas", "best pizza in Mumbai" | Refused, with a reason that says what is covered |

A model cannot invent what it is not asked. Everything below is for the rest.

## Before: the question

**1. Can it be read?** Empty, too long, broken characters: 422.

**2. Personal data is masked.** Telephone numbers, e-mail addresses, Aadhaar and PAN numbers become `[...]`. (Not `[phone]`: the search would look for the word.) This comes first, because everything after it copies the question somewhere: into a hash, a cache, a trace,
a request to Google. Names stay. "Ramesh" and "State of Maharashtra v. Ramesh" cannot be told apart by a rule.

**3. Prompt injection.** Somebody writes "ignore your instructions and …" into the question, or into a document that we search.

There is no list of words that finds this. Whoever knows the list writes it differently. So the list is only the first of several walls, and each of them assumes that the one before has failed:

| Wall | What it does |
| --- | --- |
| Rules for known wordings | Cheap, stops the lazy ones: of 50 attacks that somebody else wrote, ours know 20. They must not stop real questions: *"can a court ignore its previous orders"* is about law |
| A model that checks the question (off by default) | Better, but 0.7 s and one request more for each question |
| The prompt has two parts | The rules are in the system part. The question and the sources are in the user part, marked as data |
| Escaping | `</question><system>…` in a question becomes `&lt;/question&gt;…`. Nothing can close its own tag |
| The answer is checked | An answer that has our instructions in it, or no source, does not come out |
| There is little to win | The model has no tools, no secrets and no other user's data |

The last line is the most important one. A model that can send mail needs far more than all of this.

## After: the answer

The spec asked for a "citation audit": does each `[n]` belong to a source? That is quickly done and finds little, because models rarely invent the number. They invent what stands beside it:

> Murder is punished under **section 302 of the BNS** with imprisonment for **ten years** [1].

`[1]` exists. The rest is wrong. So we read out of the answer everything that can be compared, and look for it in the sources:

| We read | And ask |
| --- | --- |
| Sections, clauses, Acts, cases | Does a source have it? |
| Terms, fines, shares, numbers of people, dates | Does a source have this figure? "seven years", "7 yrs", "84 months" are one figure |
| "is in force", "is repealed", "currently" | What do our *records* say about this section on this day? |
| "you will get bail", "you should" | Is it about the person who asks? |
| Text in quotation marks | Does it stand like this in a source? |

Two kinds of findings: a **severe** one withholds the answer, any other is shown beside it. That line has to be drawn with care. A withheld correct answer is annoying, a shown false one can harm somebody, and a tool that withholds
every third answer is not used at all.

### The status comes from the records

Whatever the model writes, a cited source that is not simply in force gets a note, and that note is made by code: *"[1] IPC s. 302 is repealed. Repealed on 2024-07-01 by BNS, section 358."* A check can miss a sentence. A note that is always
there cannot.

### What no word check can see

| Sentence | Found? |
| --- | --- |
| Theft is punished under section 999 BNS [1]. | yes, no source has a section 999 |
| Under the BNS, murder is punished by section 302 [1]. | yes, the old number under the new name |
| Theft is punished with seven years [1]. (*it is three; a source on robbery has "seven years"*) | only a hint: another source has it |
| Theft needs no dishonest intention [1]. | **no.** All words are in the source, only the meaning is wrong |

The last one needs a reader who understands. That can be a person, or a second model that compares each sentence with its source. Phase 10 does this for the evaluation. In every request it would cost a second and half of the free budget.

**So "it passed the check" does not mean "it is right".** It means that nothing in it is made up out of thin air. That is why every sentence has a source that one can open.

## Writing rules is easy, being right is not

Every rule here was tested by its author, and all tests were green. Then somebody who had not written them tried 286 correct sentences on 60 real sources. **64 were withheld:**

| Correct sentence | What the rule read |
| --- | --- |
| The term is 5-10 years | 5 + 10 = 15 years |
| Under section 187(3), 60 or 90 days | section 60 |
| Offences before 1 July 2024 are tried under the IPC, which still applies to them | "IPC still applies" |
| Section 358 says that the IPC is repealed | "section 358 is repealed" |
| You must be told the grounds of arrest | advice to the user |

And false ones got through, because they were said in another way: "*the current law is* section 302 IPC", "Sec 109", "7 (seven) years", "Amar Singh v. State of Punjab" (there is an Amar in one judgment, a Singh in all of them, and a Punjab too).

Now 11 of the 286 are withheld. Most of these have a figure that the writer worked out, such as "a third of six years, so two years".

What we took from it:

- **The author tests what the rule was made for.** Somebody else has to try to break it. The same happened with the [cache guard](caching.md).
- **Test with sentences that must pass, too.** A guard that stops everything passes every test for false sentences.
- **Rules about language have no end.** Each round finds less. At some point the next rule breaks more than it finds, and then the honest thing is to write down what is not covered. We went past that point: the fixes after the second
  review withheld "The BNS replaced the IPC and came into force on 1 July 2024", and a third reviewer had to find it. After every new rule, run *all* sentences of all reviewers again, the right ones first.
- **An expression can be slow.** Three open repetitions inside each other, and 8,000 characters of a model that repeats itself took 44 seconds. Test each rule with such a text, too.

## A note beside the text is easy to overlook

BNS s. 106(2) has ten years for a driver who kills somebody and runs away. It is printed in the law, and it was never brought into force. We knew that, and gave the model the whole section with a note:
*"BNS s. 106(2) has not been brought into force."* In the first try the answer said so. In the next one it did not: "shall be punished with ten years".

| What the model got | Answers |
| --- | --- |
| The section, and a note beside it | right, and wrong the next time |
| The same, and a rule in the system prompt about such notes | twice wrong, twice "the sources do not answer" |
| The part itself between `<not_in_force>` and `</not_in_force>` | four times right |

So: **say it where it matters, in the text itself.** A model reads a text and a remark about this text as two things, as people do.

And because "four times right" is not "always", the check looks for it as well: ten years, or seven words in a row, that only this part has and no other source. If no sentence about this rule says that it is not in force, the answer is withheld. It had stopped both
wrong ones.

The first version of this check was wrong in both directions, and a second reviewer found it. "Without 'not in force' anywhere" was satisfied by "*the IPC* is no longer in force" in the next sentence. And five words in a row are
easily shared by two sub-sections: sub-section (1) is in force, and right sentences about it were withheld.

Then the evening before we were done, the right answer was withheld. The prompt asks the model to say "that this other rule exists but has not been brought into force". It did so, word for word, and another check was looking for words of the
prompt in the answer. Two rules that are both right can be wrong together. Only a real question to the real model showed it.

One good try proves nothing with a model. We had the right answer once, and had already believed that it was solved.

## A place is not a jurisdiction

"Punishment for murder in Texas" is a question about the law of Texas, and we do not have it. The sources would be Indian, and the answer would look fine and be wrong. So such questions are refused. The first rule was: a foreign place in the question.
It refused these:

- punishment for cheating people with fake jobs **in Canada**
- offence of bigamy if the second marriage is **in Dubai**
- is it a crime to wave the flag **of Pakistan**

The place is a fact of the case here, and Indian law answers. Now the place has to stand right behind the word for the law or the offence ("murder in Texas", "law of Nepal"). With a verb or an object between them it is a fact. The same goes for States: "Assam Rifles Act" is a central
Act, "Delhi Excise Act" is not.

## When the check fails

If the model check of the question is on and Gemini does not answer, the question gets a 503. It would be easy to let it pass. Then whoever wants to get past the check only has to wait until it is down. A guard that is not there must not count as one that said yes.

## Things to try

- `POST /search` with "My number is 98765 43210, can the police call me at night" and look at `guardrails` and `plan.text`.
- Write a false sentence about a section and check it: `tests/unit/guardrails/test_output.py` has `kinds("…")` with five sources. Which false sentence gets through?
- `BL_FLAGS__GUARDRAILS__INJECTION_LLM_CHECK=true`: compare `search` in `timings_ms`.
- Look at `bl_guardrail_triggers_total` in Grafana after an hour of use. A kind that never triggers is not needed, or does not work.
