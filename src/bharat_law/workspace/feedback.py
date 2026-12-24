"""What researchers report about answers, and the review queue that an administrator works through.

    report -> open -> confirmed or dismissed -> (confirmed) promoted: one line in the file of reviewed cases

The text of a question and its answer is kept only if the researcher shares it (rule R5). Without it a report can be looked at, but not become a case. The
file of cases only grows (rule R12): Phase 10 reads it into a versioned dataset.
"""
from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

Kind = Literal["helpful", "wrong_source", "stale_status", "missing_authority", "poor_explanation"]
Status = Literal["open", "confirmed", "dismissed", "promoted"]
STATUSES: tuple[Status, ...] = ("open", "confirmed", "dismissed", "promoted")
CATEGORY: dict[str, str] = {  # of the problems, in the evaluation
    "wrong_source": "source-priority",
    "stale_status": "temporal",
    "missing_authority": "citation",
    "poor_explanation": "explanation",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    report_json TEXT NOT NULL,
    status TEXT,
    reviewer_note TEXT,
    expected_json TEXT NOT NULL DEFAULT '[]',
    must_abstain INTEGER NOT NULL DEFAULT 0,
    resolved_by TEXT,
    resolved_at TEXT,
    case_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_feedback_status ON feedback(status);
"""
_COLUMNS = "id, created_at, report_json, status, reviewer_note, expected_json, must_abstain, resolved_by, resolved_at, case_id"


@dataclass(frozen=True)
class Report:
    kind: str
    query_hash: str  # the one of the answer it is about
    question: str | None = field(default=None, repr=False)  # these two only if they were shared, and without personal numbers
    answer: str | None = field(default=None, repr=False)
    comment: str | None = field(default=None, repr=False)
    sources: Sequence[dict[str, str | None]] = ()  # anchor, label and status, as they were shown
    tier: str | None = None
    state: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    config_hash: str | None = None


@dataclass(frozen=True)
class Item(Report):
    id: int = 0
    created_at: str = ""
    status: str | None = None  # None: praise, which nobody has to look at
    reviewer_note: str | None = None
    expected_anchors: Sequence[str] = ()
    must_abstain: bool = False
    resolved_by: str | None = None
    resolved_at: str | None = None
    case_id: str | None = None


def _item(row: Sequence[Any]) -> Item:
    return Item(**json.loads(row[2]), id=row[0], created_at=row[1], status=row[3], reviewer_note=row[4], expected_anchors=json.loads(row[5]),
                must_abstain=bool(row[6]), resolved_by=row[7], resolved_at=row[8], case_id=row[9])


def _now() -> str:
    return datetime.now(UTC).isoformat()


class FeedbackStore:
    def __init__(self, path: Path, *, cases: Path) -> None:
        self._path, self._cases = path, cases
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _open(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """``write``: nobody else can decide about an item between reading and writing it."""
        db = sqlite3.connect(self._path, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            if db.in_transaction:  # ``executescript`` ends one
                db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def add(self, report: Report) -> Item:
        if report.kind != "helpful" and report.kind not in CATEGORY:
            raise ValueError(f"there is no kind of feedback {report.kind!r}")
        with self._open(write=True) as db:
            cursor = db.execute("INSERT INTO feedback (created_at, report_json, status) VALUES (?, ?, ?)",
                                (_now(), json.dumps(asdict(report), ensure_ascii=False), "open" if report.kind in CATEGORY else None))
            return self._read(db, int(cursor.lastrowid or 0))

    @staticmethod
    def _read(db: sqlite3.Connection, item_id: int) -> Item:
        row = db.execute(f"SELECT {_COLUMNS} FROM feedback WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(f"there is no report {item_id}")
        return _item(row)

    def get(self, item_id: int) -> Item:
        with self._open() as db:
            return self._read(db, item_id)

    def items(self, status: Status | None = None, *, limit: int = 100) -> list[Item]:
        """The problems, newest first."""
        with self._open() as db:
            rows = db.execute(f"SELECT {_COLUMNS} FROM feedback WHERE {'status = ?' if status else 'status IS NOT NULL'} ORDER BY id DESC LIMIT ?",
                              (status, limit) if status else (limit,)).fetchall()
        return [_item(row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self._open() as db:
            found = dict(db.execute("SELECT status, COUNT(*) FROM feedback WHERE status IS NOT NULL GROUP BY status").fetchall())
        return {status: found.get(status, 0) for status in STATUSES}

    def resolve(self, item_id: int, *, status: Literal["open", "confirmed", "dismissed"], by: str, note: str | None = None,
                expected_anchors: Sequence[str] | None = None, must_abstain: bool | None = None) -> Item:
        """What is None stays as it is."""
        with self._open(write=True) as db:
            self._undecided(db, item_id)
            done = status != "open"
            db.execute("UPDATE feedback SET status = ?, reviewer_note = COALESCE(?, reviewer_note), expected_json = COALESCE(?, expected_json), "
                       "must_abstain = COALESCE(?, must_abstain), resolved_by = ?, resolved_at = ? WHERE id = ?",
                       (status, note, None if expected_anchors is None else json.dumps(list(expected_anchors)), None if must_abstain is None else int(must_abstain),
                        by if done else None, _now() if done else None, item_id))
            return self._read(db, item_id)

    def _undecided(self, db: sqlite3.Connection, item_id: int) -> Item:
        item = self._read(db, item_id)
        if item.status is None:
            raise KeyError(f"report {item_id} is not a problem")
        if item.status == "promoted":
            raise ValueError("this report is already an evaluation case, and cases do not change")
        return item

    def promote(self, item_id: int, *, by: str) -> dict[str, Any]:
        """Append the report to the reviewed cases."""
        with self._open(write=True) as db:
            item = self._undecided(db, item_id)
            if item.status != "confirmed":
                raise ValueError("confirm the problem before it becomes an evaluation case")
            if not item.question:
                raise ValueError("the researcher did not share the question, so it cannot become an evaluation case")
            if not item.expected_anchors and not item.must_abstain:
                raise ValueError("say what is expected: anchors, or that there must be no answer")
            case_id = f"review-{item.id}"
            case = self._written(case_id)
            if case is None:
                case = {"id": case_id, "category": CATEGORY[item.kind], "question": item.question, "expected_anchors": list(item.expected_anchors),
                        "must_abstain": item.must_abstain,
                        "provenance": {"source": "review-queue", "reported_as": item.kind, "reported_at": item.created_at, "reviewed_by": by, "review_note": item.reviewer_note}}
                self._append(case)
            db.execute("UPDATE feedback SET status = 'promoted', case_id = ?, resolved_by = ?, resolved_at = ? WHERE id = ?", (case_id, by, _now(), item_id))
            return case

    def _written(self, case_id: str) -> dict[str, Any] | None:
        """A case that got into the file before the program was stopped."""
        if not self._cases.exists():
            return None
        cases: list[dict[str, Any]] = [json.loads(line) for line in self._cases.read_text(encoding="utf-8").splitlines() if line.strip()]
        return next((case for case in cases if case["id"] == case_id), None)

    def _append(self, case: dict[str, Any]) -> None:
        with self._cases.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(case, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
