from __future__ import annotations

from bharat_law.query.sessions import Sessions


def test_the_last_questions_oldest_first():
    sessions = Sessions(turns=2, ttl_s=60, limit=10)
    for question in ("one", "two", "three"):
        sessions.add("a" * 16, question)
    assert sessions.history("a" * 16) == ("two", "three")
    assert sessions.history("b" * 16) == ()


def test_a_session_is_forgotten_after_a_while():
    now = [0.0]
    sessions = Sessions(turns=2, ttl_s=60, limit=10, clock=lambda: now[0])
    sessions.add("a", "one")
    now[0] = 59
    assert sessions.history("a") == ("one",)
    now[0] = 61
    assert sessions.history("a") == () and len(sessions) == 0


def test_the_least_recent_session_makes_room():
    sessions = Sessions(turns=2, ttl_s=60, limit=2)
    sessions.add("a", "one")
    sessions.add("b", "two")
    sessions.add("a", "three")
    sessions.add("c", "four")
    assert sessions.history("b") == () and sessions.history("a") == ("one", "three")


def test_nothing_leaks_through_repr():
    sessions = Sessions(turns=2, ttl_s=60, limit=2)
    sessions.add("session-id", "my secret question")
    assert "secret" not in repr(sessions) and "session-id" not in repr(sessions)
