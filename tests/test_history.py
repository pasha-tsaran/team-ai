from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest
from haystack import Document

from history import History


@pytest.fixture
def history(tmp_path: Path) -> Iterator[History]:
    with closing(History(tmp_path / "data" / "chat.sqlite")) as db:
        yield db


def message(number: int, scope: str = "group:1") -> Document:
    return Document(
        id=f"{scope}:{number}",
        content=f"Предложение №{number}",
        meta={"scope": scope, "author": "Анна", "timestamp": 12345},
    )


def test_whole_session_overrides_recent_window(history: History) -> None:
    for number in [8, 2, 4]:
        history.record(message(number))
    assert history.start("group:1")
    assert history.context("group:1", limit=2) == [message(2), message(4)]

    first = message(7)
    history.record(first)
    assert not history.start("group:1")
    history.record(message(5))
    active = history.context("group:1", limit=1)
    assert [doc.id for doc in active] == [first.id, message(5).id]
    assert "session_id" not in first.meta

    session_id = history.stop("group:1")
    assert session_id
    assert active[0].meta == {**first.meta, "session_id": session_id}
    history.record(message(9))
    assert history.session("group:1", session_id) == active
    assert history.context("group:1", limit=1) == [message(9)]


def test_separate_topics_and_sessions(history: History) -> None:
    history.start("group:1")
    history.start("group:2")
    history.record(message(1))
    history.record(message(1, "group:2"))
    one = history.stop("group:1")
    two = history.stop("group:2")
    assert one and two and one != two
    assert history.session("group:1", two) == []
    assert history.session("group:2", one) == []
    assert [doc.id for doc in history.context("group:2")] == ["group:2:1"]

    history.complete(one)
    assert history.start("group:1")
    assert not history.record(message(1))
    other = history.stop("group:1")
    assert other and other != one
    assert history.session("group:1", other) == []
    assert [doc.id for doc in history.session("group:1", one)] == ["group:1:1"]
    history.complete(other)
    assert history.stop("group:1") is None
    assert history.stop("group:2") == two


def test_retry_indexing_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "messages.sqlite"
    with closing(History(path)) as db:
        assert db.record(message(3))
        assert db.record(message(2))
        assert db.pending(limit=1) == [message(3)]
        db.mark_indexed([message(3).id])

    with closing(History(path)) as db:
        assert not db.record(message(3))
        assert db.pending() == [message(2)]
        db.mark_indexed([message(2).id])
        assert db.pending() == []
        assert db.context("group:1") == [message(3), message(2)]


def test_retry_summary_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "messages.sqlite"
    with closing(History(path)) as db:
        assert db.stop("group:1") is None
        db.start("group:1")
        db.record(message(1))

    with closing(History(path)) as db:
        db.record(message(2))
        session_id = db.stop("group:1")
        assert session_id
        assert [doc.meta["session_id"] for doc in db.pending()] == [session_id] * 2

    with closing(History(path)) as db:
        assert db.stop("group:1") == session_id
        db.complete(session_id)
        assert db.stop("group:1") is None
        assert len(db.session("group:1", session_id)) == 2
