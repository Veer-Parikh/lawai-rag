"""The queries of the study: our own questions, and sentences from passages of the corpus.

The questions are what people ask, but there are only a few hundred. Sentences are plenty, and easier: each comes from a passage that is in the index. So recall is reported for
both kinds, and a configuration has to pass for both.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from bharat_law.benchmarks.ann.corpus import SEED
from bharat_law.benchmarks.ann.measure import Questions
from bharat_law.benchmarks.cache import load_pairs
from bharat_law.benchmarks.smoke import load_queries
from bharat_law.ingest.chunking.windows import split_sentences
from bharat_law.ingest.parent_store import ParentStore

_WORDS = range(8, 41)  # shorter ones are headings and page numbers, longer ones are not split well
_BATCH = 500  # passages read at a time


def own_questions() -> list[str]:
    """Each once. Not the held-out ones (rule R12), and no follow-ups: "and under the BNS?" means nothing without the question before it."""
    queries = [q for name in ("smoke", "concept-dev") for q in load_queries(name)]
    asked = dict.fromkeys([q.query for q in queries] + [pair.a for pair in load_pairs()])
    follow_ups = {q.query for q in queries if q.after}
    return [text for text in asked if text not in follow_ups]


def sentences(store: ParentStore, ids: np.ndarray, count: int, *, seed: int = SEED) -> list[str]:
    """One sentence each from ``count`` random passages."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    chosen: dict[str, None] = {}  # keeps the order, and every sentence once
    for start in range(0, len(order), _BATCH):
        batch = ids[order[start:start + _BATCH]].astype(str).tolist()
        passages = store.get_chunks(batch)
        for chunk_id in batch:
            fit = [s for s in split_sentences(passages[chunk_id].text) if len(s.split()) in _WORDS]
            if fit:
                chosen[fit[rng.integers(len(fit))]] = None
            if len(chosen) == count:
                return list(chosen)
    raise ValueError(f"only {len(chosen)} different sentences of a usable length, {count} are needed")


def sample(store: ParentStore, ids: np.ndarray, embed_query: Callable[[str], np.ndarray], *, count: int = 500, seed: int = SEED) -> Questions:
    """Our own questions, at most half of ``count`` and spread over the whole list, filled up with sentences."""
    own = own_questions()
    asked = [own[n] for n in np.linspace(0, len(own) - 1, min(len(own), count // 2)).astype(int)]
    texts = asked + sentences(store, ids, count - len(asked), seed=seed)
    groups = np.array(["question"] * len(asked) + ["passage"] * (count - len(asked)))
    return Questions(texts, groups, np.stack([embed_query(text) for text in texts]))


def save_questions(folder: Path, questions: Questions) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "queries.json").unlink(missing_ok=True)  # written last, so vectors and texts always belong together
    np.save(folder / "queries.npy", questions.vectors)
    listed = [{"group": group, "text": text} for group, text in zip(questions.groups.tolist(), questions.texts, strict=True)]
    (folder / "queries.json").write_text(json.dumps(listed, ensure_ascii=False, indent=1), encoding="utf-8")


def load_questions(folder: Path) -> Questions:
    if not (folder / "queries.json").exists():
        raise FileNotFoundError(f"no queries in {folder}: run `prepare` first")
    listed = json.loads((folder / "queries.json").read_text(encoding="utf-8"))
    return Questions([q["text"] for q in listed], np.array([q["group"] for q in listed]), np.load(folder / "queries.npy"))
