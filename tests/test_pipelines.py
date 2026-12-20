from unittest.mock import Mock

import pytest
from haystack import Document
from haystack.dataclasses import ChatMessage

from pipelines import PipelineManager


def doc(number, text, scope="chat-1"):
    return Document(
        id=f"{scope}:{number}",
        content=text,
        meta={
            "author": "Мария",
            "message_id": number,
            "scope": scope,
            "timestamp": "2026-12-20T14:01:00+03:00",
        },
    )


@pytest.fixture
def manager():
    obj = PipelineManager.__new__(PipelineManager)
    obj.summarization_pipeline = Mock()
    obj.summarization_pipeline.run.return_value = {
        "llm": {"replies": [ChatMessage.from_assistant("Вывод [17]")]}
    }
    return obj


def test_long_session_no_omissions(manager):
    docs = [doc(i, f"референс-{i:04d} " + "й" * 3000) for i in range(100)]
    manager.summarize(docs)
    calls = manager.summarization_pipeline.run.call_args_list
    assert len(calls) > 2
    raw = "".join(str(c) for c in calls)
    for i in range(100):
        assert raw.count(f"референс-{i:04d}") == 1
    assert "Вывод" in str(calls[-1])


def test_factual_source_in_answer(manager):
    answer = manager.answer("Что думаешь?", [doc(17, "Проверка завтра")])
    assert all(value in answer for value in ("Мария", "14:01", "Проверка завтра"))


def test_blank_reply_does_not_close_session(manager):
    manager.summarization_pipeline.run.return_value = {"llm": {"replies": []}}
    with pytest.raises(RuntimeError):
        manager.summarize([doc(7, "Старт")])


def test_partial_write_must_retry(manager):
    manager.indexing_pipeline = Mock()
    manager.indexing_pipeline.run.return_value = {"writer": {"documents_written": 1}}
    with pytest.raises(RuntimeError):
        manager.index([doc(1, "Старт"), doc(2, "Конец")])


def test_search_rejects_foreign_scope_even_if_store_ignores_filter(manager):
    manager.query_pipeline = Mock()
    manager.query_pipeline.run.return_value = {
        "retriever": {"documents": [doc(4, "Можно"), doc(7, "Чужое", "chat-2")]}
    }
    assert [d.content for d in manager.search("chat-1", "вопрос")] == ["Можно"]
