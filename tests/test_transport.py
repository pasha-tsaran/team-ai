"""Три настоящих пайплайна. На границе HTTP отвечают локальные заглушки."""

import json
import socket
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import telebot
from haystack import Document

import bot
from config import load_settings
from pipelines import PipelineManager

VECTOR = [0.25] * 1536
FIELD = {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}
INDEX = {
    "name": "team-ai",
    "host": "index.example.invalid",
    "status": {"ready": True, "state": "Ready"},
    "schema": {"fields": {"vector": FIELD}},
    "deployment": None,
    "deletion_protection": "disabled",
}


@pytest.fixture
def offline_config(tmp_path, monkeypatch):
    def deny_network(*args, **kwargs):
        pytest.fail("Запрещено обращаться в сеть во время теста")

    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("PINECONE_CONTROLLER_HOST", raising=False)
    example = Path(__file__).parents[1] / ".env.example"
    env = tmp_path / ".env"
    env.write_text(
        example.read_text(encoding="utf-8")
        + "\nTELEGRAM_BOT_TOKEN=1:test\nOPENAI_API_KEY=test-proxy\nPINECONE_API_KEY=test-db\n",
        encoding="utf-8",
    )
    return load_settings(env)


@pytest.fixture
def backend(offline_config, monkeypatch):
    doc = Document(
        id="1:-33:0:77",
        content="Срок — пятница",
        meta={
            "scope": "1:-33:0",
            "author": "Анна",
            "username": "ann",
            "timestamp": "2026-12-20T14:00:00+03:00",
            "message_id": 77,
            "chat_id": "-33",
            "user_id": "23",
            "thread_id": 0,
            "date": 1797764400,
        },
    )
    vectors, inputs, prompts = [], [], []

    def proxy(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-proxy"
        body = json.loads(request.read())
        if str(request.url) == "https://api.proxyapi.ru/v1/embeddings":
            assert body["model"] == "openai/text-embedding-3-small"
            inputs.append(body["input"])
            count = 1 if isinstance(body["input"], str) else len(body["input"])
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": body["model"],
                    "data": [
                        {"index": i, "object": "embedding", "embedding": VECTOR}
                        for i in range(count)
                    ],
                    "usage": {"prompt_tokens": 4, "total_tokens": 4},
                },
            )
        assert str(request.url) == "https://api.proxyapi.ru/v1/chat/completions"
        assert body["model"] == "openai/gpt-4o-mini"
        prompts.append(json.dumps(body["messages"], ensure_ascii=False))
        message = {"role": "assistant", "content": "Анна предложила пятницу [77]."}
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "created": 1797764400,
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    def pinecone(request: httpx.Request) -> httpx.Response:
        assert request.headers["api-key"] == "test-db"
        if str(request.url) == "https://api.pinecone.io/indexes":
            assert request.method == "GET"
            return httpx.Response(200, json={"indexes": [INDEX]})
        if str(request.url) == "https://api.pinecone.io/indexes/team-ai":
            return httpx.Response(200, json=INDEX)
        assert request.url.host == INDEX["host"]
        if request.url.path == "/describe_index_stats":
            return httpx.Response(200, json={"dimension": 1536, "namespaces": {}})
        body = json.loads(request.read())
        assert body["namespace"] == "team-messages"
        if request.url.path == "/vectors/upsert":
            vectors.extend(body["vectors"])
            return httpx.Response(200, json={"upsertedCount": len(body["vectors"])})
        assert request.url.path == "/query"
        assert body["vector"] == VECTOR
        assert body["filter"] == {"scope": {"$eq": doc.meta["scope"]}}
        assert body["includeMetadata"]
        # Даже при ошибке фильтра на стороне БД чужая тема не попадает в запрос к LLM.
        other = {"scope": "1:-33:7", "content": "Чужая тема"}
        matches = [
            {"id": "1:-33:7:78", "score": 1.0, "values": VECTOR, "metadata": other},
            *({**v, "score": 0.99} for v in vectors),
        ]
        return httpx.Response(200, json={"matches": matches})

    def dispatch(request: httpx.Request) -> httpx.Response:
        return proxy(request) if request.url.host == "api.proxyapi.ru" else pinecone(request)

    transport = httpx.MockTransport(dispatch)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport.handle_request)

    return SimpleNamespace(doc=doc, inputs=inputs, prompts=prompts, vectors=vectors)


def test_only_proxyapi_uses_selected_interface(offline_config, monkeypatch):
    addresses = []
    init_transport = httpx.HTTPTransport.__init__

    def init(self, *args, **kwargs):
        addresses.append(kwargs.get("local_address"))
        init_transport(self, *args, **kwargs)

    monkeypatch.setattr(httpx.HTTPTransport, "__init__", init)
    config = replace(offline_config, proxyapi_local_address="192.0.2.1")
    with closing(PipelineManager(config)) as manager:
        for pipeline, name in (
            (manager.indexing_pipeline, "embedder"),
            (manager.query_pipeline, "embedder"),
            (manager.summarization_pipeline, "llm"),
        ):
            component = pipeline.get_component(name)
            component.warm_up()
            assert str(component.client.base_url) == "https://api.proxyapi.ru/v1/"
            assert component.client.timeout.connect <= 5
            assert component.client.max_retries == 0
        assert [a for a in addresses if a] == ["192.0.2.1"] * 3


@pytest.mark.parametrize("address", [None, "192.0.2.1"])
def test_index_search_and_generation_over_http(offline_config, backend, address):
    offline_config = replace(offline_config, proxyapi_local_address=address)
    question = "Какой срок?"
    doc, inputs, prompts, vectors = backend.doc, backend.inputs, backend.prompts, backend.vectors
    with closing(PipelineManager(offline_config)) as manager:
        manager.index([doc])
        meta = {**doc.meta, "content": doc.content}
        assert vectors == [{"id": doc.id, "values": VECTOR, "metadata": meta}]

        found = manager.search(doc.meta["scope"], question)
        assert doc.content in inputs[0][0]
        assert doc.meta["author"] in inputs[0][0]
        assert inputs[1] == question
        assert len(found) == 1
        assert found[0].content == doc.content
        assert found[0].meta == doc.meta
        assert "пятницу" in manager.summarize(found)
        answer = manager.answer(question, found)
        assert "пятницу" in answer and doc.content in answer
        assert len(prompts) == 2
        for prompt in prompts:
            assert doc.content in prompt
            assert doc.meta["author"] in prompt
            assert doc.meta["timestamp"] in prompt
            assert "Чужая тема" not in prompt
        assert question in prompts[-1]


def test_startup_dispatch_and_stop_with_offline_services(
    offline_config, backend, monkeypatch, tmp_path
):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    me = {"id": 1, "is_bot": True, "first_name": "Бот", "username": "WorkBot"}
    group = {"id": -33, "type": "supergroup", "title": "Планирование"}
    sent = []

    def telegram(token, method_name, params=None, **kwargs):
        assert token == "1:test"
        if method_name == "getMe":
            return {
                **me,
                "can_join_groups": True,
                "can_read_all_group_messages": True,
                "supports_guest_queries": False,
                "supports_inline_queries": False,
                "can_connect_to_business": False,
                "has_main_web_app": False,
                "has_topics_enabled": False,
                "allows_users_to_create_topics": False,
                "has_topic_sidebar": False,
                "can_manage_bots": False,
                "supports_join_request_queries": False,
                "needs_inline_query_location": False,
            }
        if method_name == "getWebhookInfo":
            return {"url": "", "has_custom_certificate": False, "pending_update_count": 0}
        if method_name == "getUpdates":
            assert json.loads(params["allowed_updates"]) == ["message"]
            lines = [
                "/start_listening",
                "Срок — пятница",
                "Нужны тесты",
                "@WorkBot Что думаешь?",
                "/stop_listening",
            ]
            return [
                {
                    "update_id": i,
                    "message": {
                        "message_id": i,
                        "chat": group,
                        "date": 1797764400 + i,
                        "from": {
                            "id": i,
                            "is_bot": False,
                            "first_name": "Анна" if i == 77 else "Иван",
                        },
                        "text": text,
                    },
                }
                for i, text in enumerate(lines, start=76)
            ]
        assert method_name == "sendMessage" and params["chat_id"] == "-33"
        sent.append(params["text"])
        return {
            "message_id": 100 + len(sent),
            "chat": group,
            "date": 1797764500,
            "from": me,
            "text": sent[-1],
        }

    def one_poll(client, **kwargs):
        assert not kwargs["skip_pending"]
        assert not client.threaded
        client.process_new_updates(client.get_updates(allowed_updates=kwargs["allowed_updates"]))

    monkeypatch.setattr(telebot.apihelper, "_make_request", telegram)
    monkeypatch.setattr(telebot.TeleBot, "infinity_polling", one_poll)
    monkeypatch.setattr(bot, "load_settings", lambda: offline_config)
    assert bot.main() == 0
    assert len(sent) == 3 and "Срок — пятница" in sent[1] and "Итог обсуждения" in sent[2]
    assert len(backend.vectors) == 3
    assert len({v["metadata"]["session_id"] for v in backend.vectors}) == 1
    assert len(backend.prompts) == 2
    assert all("Нужны тесты" in p and "Срок — пятница" in p for p in backend.prompts)


def test_incompatible_index(offline_config, backend, monkeypatch):
    monkeypatch.setitem(FIELD, "dimension", 1024)
    with pytest.raises(ValueError, match="1536"):
        bot.check_index(offline_config)
