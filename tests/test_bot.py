from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import telebot
from telebot import types

from bot import Assistant, flush, index_worker, install_handlers, main, run
from config import load_settings
from history import History
from pipelines import PipelineManager


def raw(number, text, chat=-31, topic=None, **fields):
    data = {
        "message_id": number,
        "chat": {"id": chat, "type": "supergroup"},
        "from": {"id": 71, "is_bot": False, "first_name": "Света", "username": "sveta"},
        "date": 1797764400 + number,
    }
    if text is not None:
        data["text"] = text
    if topic:
        data.update(message_thread_id=topic, is_topic_message=True)
    return {**data, **fields}


def msg(*args, **kwargs):
    return types.Message.de_json(raw(*args, **kwargs))


@pytest.fixture
def assistant(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TELEGRAM_BOT_TOKEN=1:test\nPINECONE_API_KEY=test\nOPENAI_API_KEY=test\n"
        "ALLOWED_CHAT_IDS=-31,-32\nTIMEZONE=Europe/Moscow\n",
        encoding="utf-8",
    )
    config = load_settings(env_file)
    bot = telebot.TeleBot(config.telegram_token, threaded=False)
    bot.send_message = Mock()
    me = types.User(1, True, "Помощник", username="WorkBot")
    ai = Mock(spec=PipelineManager)
    ai.search.return_value = []
    ai.answer.return_value = "Проверка важнее скорости."
    ai.summarize.return_value = "Согласовали пятницу."
    history = History(tmp_path / "chat.sqlite")

    def request_index():
        flush(history, ai)

    service = Assistant(bot, me, config, history, ai, request_index)
    install_handlers(service)
    yield service
    history.close()


def test_group_scenario_with_actual_telebot_dispatch(assistant):
    bot = assistant.bot
    bot.process_new_messages(
        [
            msg(1, "Ранее хотели в четверг."),
            msg(2, "/start_listening@WorkBot"),
            msg(3, "Предлагаю пятницу."),
            msg(
                4,
                "Согласен, нужен тест.",
                **{"from": {"id": 72, "first_name": "Дима", "is_bot": False}},
            ),
            msg(5, "@WorkBot Что думаешь?"),
            msg(6, "/stop_listening"),
            msg(7, "После обсуждения."),
        ]
    )
    ai = assistant.ai
    assert ai.index.call_count == 5
    question, docs = ai.answer.call_args.args
    assert question == "Что думаешь?"
    assert [d.meta["author"] for d in docs] == ["Света", "Дима"]
    assert docs[0].meta["username"] == "sveta"
    assert docs[0].meta["timestamp"].endswith("+03:00")
    assert "пятницу" in ai.search.call_args.args[1]
    assert [d.meta["message_id"] for d in ai.summarize.call_args.args[0]] == [3, 4, 5]
    assert bot.send_message.call_count == 3
    assert "Согласовали пятницу" in bot.send_message.call_args.args[1]
    assert assistant.history.pending() == []


def test_isolation_filters_and_mentions(assistant):
    bot = assistant.bot
    bot.process_new_messages(
        [
            msg(1, "/start@SomeoneElse"),
            msg(2, "Не наш чат", chat=-999),
            msg(3, "Робот", **{"from": {"id": 9, "is_bot": True, "first_name": "Other"}}),
            msg(4, "Секретная тема", topic=12),
            msg(5, "Другой чат", chat=-32),
            msg(6, "/start", topic=13),
            msg(7, "/start_listening", topic=13),
            msg(8, "Запуск", topic=13),
            msg(9, "a@WorkBot.ru", topic=13),
            msg(10, "@WorkBotHelper", topic=13),
            msg(
                11,
                "👍 Бот, какой срок?",
                topic=13,
                entities=[
                    {
                        "type": "text_mention",
                        "offset": 3,
                        "length": 3,
                        "user": {"id": 1, "is_bot": True, "first_name": "Бот"},
                    }
                ],
            ),
            msg(12, "/stop@workbot", topic=13),
        ]
    )
    assert assistant.ai.answer.call_count == 1
    assert assistant.ai.answer.call_args.args[0].endswith("какой срок?")
    assert assistant.ai.index.call_count == 6
    assert [d.meta["message_id"] for d in assistant.ai.summarize.call_args.args[0]] == [
        8,
        9,
        10,
        11,
    ]
    assert all(c.kwargs["message_thread_id"] == 13 for c in bot.send_message.call_args_list)


def test_reply_and_caption(assistant):
    photo = [{"file_id": "test", "file_unique_id": "test", "width": 1, "height": 1}]
    assistant.handle(msg(1, None, photo=photo, caption="Срок перенесли на июнь"))
    reply = raw(7, "Уточни", **{"from": {"id": 1, "is_bot": True, "first_name": "WorkBot"}})
    assistant.handle(msg(8, "Какой месяц?", reply_to_message=reply, message_thread_id=7))
    question, docs = assistant.ai.answer.call_args.args
    assert question == "Какой месяц?"
    assert "июнь" in docs[0].content
    assert docs[0].meta["content_type"] == "photo"
    assert assistant.bot.send_message.call_args.kwargs["message_thread_id"] is None


def test_queue_and_retry_summary(assistant):
    ai = assistant.ai
    ai.index.side_effect = TimeoutError("do-not-log")
    assistant.handle(msg(1, "/start"))
    assistant.handle(msg(2, "Проверить сборку"))
    assert len(assistant.history.pending()) == 1
    ai.index.side_effect = None
    ai.summarize.side_effect = TimeoutError("do-not-log")
    assistant.handle(msg(3, "/stop"))
    assert not assistant.history.pending()
    ai.summarize.side_effect = None
    assistant.handle(msg(4, "/stop"))
    assert ai.summarize.call_count == 2
    assert len(ai.summarize.call_args.args[0]) == 1
    assistant.handle(msg(5, "/stop"))
    assert ai.summarize.call_count == 2
    assert "do-not-log" not in str(assistant.bot.send_message.call_args_list)


def test_empty_session_duplicate_and_no_echo(assistant):
    assistant.handle(msg(1, "/start"))
    assistant.handle(msg(2, "/stop"))
    assert not assistant.ai.summarize.called
    assistant.handle(msg(3, "@workbot Что думаешь?"))
    assistant.handle(msg(3, "@workbot Что думаешь?"))
    assert not assistant.ai.answer.called
    assistant.ai.index.assert_called_once()


def test_fallback_and_long_reply(assistant):
    assistant.ai.search.side_effect = TimeoutError()
    assistant.ai.answer.return_value = "Проверка. " * 800
    assistant.handle(msg(1, "Выкладываем?"))
    assistant.handle(msg(2, "@WORKBOT Что думаешь?"))
    replies = [c.args[1] for c in assistant.bot.send_message.call_args_list]
    assert len(replies) > 1
    assert all(0 < len(reply) <= 4096 for reply in replies)
    assert "поиск" in "".join(replies).lower()


def test_unconfigured_main_never_connects(monkeypatch, capsys):
    def missing():
        raise ValueError("Заполните TELEGRAM_BOT_TOKEN")

    monkeypatch.setattr("bot.load_settings", missing)
    assert main() == 2
    assert "TELEGRAM_BOT_TOKEN" in capsys.readouterr().err


def test_mention_in_reply_keeps_an_old_message(assistant):
    assistant.handle(msg(1, "Макет ждём к маю"))
    for i in range(2, 20):
        assistant.handle(msg(i, "Обсуждение офиса"))
    assistant.handle(msg(20, "@WorkBot Что думаешь?", reply_to_message=raw(1, "Макет ждём к маю")))
    question, docs = assistant.ai.answer.call_args.args
    assert "[1]" in question
    assert "Макет" in assistant.ai.search.call_args.args[1]
    assert docs[0].content == "Макет ждём к маю"


def test_start_cannot_discard_unsent_summary(assistant):
    assistant.handle(msg(1, "/start_listening"))
    assistant.handle(msg(2, "Старая тема"))
    assistant.ai.summarize.side_effect = TimeoutError()
    assistant.handle(msg(3, "/stop_listening"))
    assistant.handle(msg(4, "/start_listening"))
    assert "/stop_listening" in assistant.bot.send_message.call_args.args[1]
    assistant.ai.summarize.side_effect = None
    assistant.handle(msg(5, "/stop_listening"))
    assert assistant.ai.summarize.call_count == 2
    assert assistant.ai.summarize.call_args.args[0][0].content == "Старая тема"


def test_rejected_document_does_not_block_another_group(assistant):
    class InvalidInput(RuntimeError):
        status_code = 400

    def reject_bad(docs):
        if any(doc.content == "bad" for doc in docs):
            raise InvalidInput()

    assistant.ai.index.side_effect = reject_bad
    assistant.handle(msg(1, "bad"))
    assistant.handle(msg(2, "Можно", chat=-32))
    assert [doc.content for doc in assistant.history.pending()] == ["bad"]
    assert assistant.ai.index.call_count <= 5


def test_slow_index_does_not_block_mention_or_stop(assistant, monkeypatch, tmp_path):
    """Запись первой реплики ещё идёт, а ответ и итог уже отправлены."""
    started, release, expired = Event(), Event(), Event()
    indexed = []

    def blocked_index(docs):
        if not started.is_set():
            started.set()
            if not release.wait(3):
                expired.set()
        indexed.extend(d.meta["message_id"] for d in docs)

    def one_poll(client, **kwargs):
        assert not client.threaded and not kwargs["skip_pending"]
        try:
            client.process_new_messages([msg(1, "/start_listening"), msg(2, "Первая")])
            assert started.wait(3)
            client.process_new_messages(
                [msg(n, f"Реплика {n}") for n in range(3, 8)]
                + [msg(8, "@WorkBot Что думаешь?"), msg(9, "/stop_listening")]
            )
            assert len(assistant.ai.answer.call_args.args[1]) == 6
            assert len(assistant.ai.summarize.call_args.args[0]) == 7
            assert client.send_message.call_count == 3
            assert not expired.is_set(), "Бот дождался таймаута индексации до ответа"
        finally:
            release.set()

    me = SimpleNamespace(id=1, username="WorkBot", can_read_all_group_messages=True)
    assistant.ai.index.side_effect = blocked_index
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr("bot.check_index", Mock())
    monkeypatch.setattr("bot.PipelineManager", Mock(return_value=assistant.ai))
    monkeypatch.setattr(telebot.TeleBot, "get_me", Mock(return_value=me))
    webhook = SimpleNamespace(url="")
    monkeypatch.setattr(telebot.TeleBot, "get_webhook_info", Mock(return_value=webhook))
    monkeypatch.setattr(telebot.TeleBot, "infinity_polling", one_poll)
    monkeypatch.setattr(telebot.TeleBot, "send_message", Mock())
    run(assistant.config)
    assert indexed == list(range(2, 9))


def test_worker_retries_pending_message_without_new_telegram_updates(
    assistant, monkeypatch, tmp_path
):
    wake = Event()
    assistant.request_index = wake.set
    assistant.handle(msg(1, "Реплика перед сбоем"))
    assert wake.is_set()
    assistant.ai.index.side_effect = [TimeoutError(), None]
    monkeypatch.setattr("bot.PipelineManager", Mock(return_value=assistant.ai))
    shutdown = Mock(spec=Event)
    shutdown.is_set.side_effect = [False, True]
    shutdown.wait.side_effect = [False, True]  # После первой паузы разрешаем одну попытку.
    index_worker(tmp_path / "chat.sqlite", assistant.config, wake, shutdown)
    shutdown.wait.assert_called_once_with(30)
    assert assistant.ai.index.call_count == 2
    assert assistant.history.pending() == []
