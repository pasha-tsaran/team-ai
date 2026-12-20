"""Групповой помощник. Запуск из виртуального окружения: python bot.py."""

import logging
import os
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from threading import Event, Thread

os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "false"

import telebot
from haystack import Document
from haystack.core.errors import PipelineRuntimeError
from pinecone import NotFoundException, Pinecone, PineconeException
from pinecone.models.indexes import DenseVectorField
from telebot import types, util
from telebot.apihelper import ApiException

from config import Settings, load_settings
from history import History
from messages import command, question_for, to_document, topic_id
from pipelines import PipelineManager
from telegram_transport import telegram_connection

log = logging.getLogger("team_bot")


def report(stage: str, error: Exception) -> int | None:
    """Не выводим тела запросов и URL Telegram с токеном."""
    while error.__cause__:
        error = error.__cause__
    status = (
        getattr(error, "status_code", None)
        or getattr(error, "error_code", None)
        or getattr(error, "status", None)
    )
    log.error("%s — %s%s", stage, type(error).__name__, f" (HTTP {status})" if status else "")
    return status


def flush(history: History, ai: PipelineManager) -> bool:
    """Подтверждаем запись только после успешного ответа DocumentWriter."""
    now = int(time.time())
    batch_size = 32
    while docs := history.pending(batch_size, ready_at=now):
        try:
            ai.index(docs)
        except (PipelineRuntimeError, RuntimeError, OSError) as exc:
            status = report("Индексация отложена, сообщения остались в очереди", exc)
            if status in {400, 413, 422}:
                # Отделить некорректный документ, не задерживая другие группы.
                if len(docs) == 1:
                    history.defer(docs[0].id, now + 3600)
                batch_size = 1
                continue
            return False
        history.mark_indexed([d.id for d in docs])
        log.info("Pinecone подтвердил запись сообщений — %d", len(docs))
    return True


def index_worker(path: Path, config: Settings, wake: Event, shutdown: Event) -> None:
    """SQLite и сетевые клиенты принадлежат своему потоку. Очередь хранится на диске."""
    while True:
        try:
            with closing(History(path)) as history, closing(PipelineManager(config)) as ai:
                while True:
                    wake.wait(timeout=30)  # Проверяем также ранее отложенные реплики.
                    wake.clear()
                    final = shutdown.is_set()
                    if not flush(history, ai):
                        break
                    if final:
                        return
        except Exception as exc:  # noqa: BLE001 — перезапускаем обработчик очереди после сбоя
            report("Сбой фоновой индексации", exc)
        if shutdown.wait(30):
            return
        wake.set()


class Assistant:
    def __init__(
        self,
        bot: telebot.TeleBot,
        me: types.BotFullInfo,
        config: Settings,
        history: History,
        ai: PipelineManager,
        request_index: Callable[[], None],
    ):
        self.bot = bot
        self.me = me
        self.config = config
        self.history = history
        self.ai = ai
        self.request_index = request_index

    def send(self, message: types.Message, text: str) -> None:
        for part in util.smart_split(text, chars_per_string=3800):
            if part.strip():
                self.bot.send_message(
                    message.chat.id,
                    part,
                    message_thread_id=topic_id(message) or None,
                    reply_parameters=types.ReplyParameters(
                        message_id=message.message_id, allow_sending_without_reply=True
                    ),
                    link_preview_options=types.LinkPreviewOptions(is_disabled=True),
                )

    def stop(self, message: types.Message, scope: str) -> None:
        session_id = self.history.stop(scope)
        if not session_id:
            self.send(message, "Обсуждение ещё не начато. Отправьте /start_listening.")
            return
        docs = self.history.session(scope, session_id)
        try:
            if docs:
                summary = self.ai.summarize(docs)
                self.send(message, f"Итог обсуждения · {len(docs)} сообщ.\n\n{summary}")
                log.info("Итог обсуждения отправлен.")
            else:
                self.send(message, "Между командами не было сообщений.")
        except (PipelineRuntimeError, RuntimeError, OSError, ApiException) as exc:
            report("Не удалось подготовить или отправить резюме", exc)
            self.send(message, "Реплики сохранены. Повторите /stop_listening для получения итога.")
            return
        self.history.complete(session_id)

    def answer(
        self, message: types.Message, question: str, current: Document, recent: list[Document]
    ) -> None:
        scope = current.meta["scope"]
        # Общий вопрос сам по себе плохо подходит для семантического поиска.
        query = question
        reply_id = current.meta.get("reply_to")
        original = self.history.lookup(scope, reply_id) if reply_id else None
        if original:
            question = f"Вопрос о реплике [{reply_id}]. {question}"
            query = question + "\n" + (original.content or "")[:1200]
            recent = [*recent, original]
        elif len(question) < 60 and recent:
            query += "\n" + "\n".join((d.content or "")[:350] for d in recent[-4:])
        notice = ""
        try:
            matches = self.ai.search(scope, query)
        except (PipelineRuntimeError, RuntimeError, OSError) as exc:
            report("Сбой поиска по истории", exc)
            matches = []
            notice = "Поиск по архиву недоступен. Учитываю только локальную переписку.\n\n"
        # Pinecone может ещё не видеть свежие записи. Локальные оригиналы приоритетны.
        unique = {
            d.id: d
            for d in [*matches, *recent]
            if d.id != current.id and d.meta.get("scope") == scope
        }
        docs = sorted(unique.values(), key=lambda d: (d.meta["date"], d.meta["message_id"]))
        if not docs:
            self.send(
                message, notice + "Пока нет сообщений по этой теме. Напишите, что обсуждаете."
            )
            return
        try:
            result = self.ai.answer(question, docs)
        except (PipelineRuntimeError, RuntimeError, OSError) as exc:
            report("Сбой генерации ответа", exc)
            self.send(message, "Не удалось получить ответ от модели. Повторите вопрос позже.")
            return
        self.send(message, notice + result)
        log.info("Ответ на вопрос отправлен.")

    def handle(self, message: types.Message) -> None:
        if not message.sender_chat and (not message.from_user or message.from_user.is_bot):
            return
        cmd = command(message, self.me.username)
        if message.chat.type not in {"group", "supergroup"}:
            if cmd == "start" and message.chat.type == "private":
                self.send(
                    message, "Добавьте меня в группу и разрешите читать сообщения через @BotFather."
                )
            return
        if self.config.allowed_chats and message.chat.id not in self.config.allowed_chats:
            return
        scope = f"{self.me.id}:{message.chat.id}:{topic_id(message)}"
        if cmd == "other":
            return
        if cmd == "start":
            started = self.history.start(scope)
            if started is None:
                self.send(message, "Сначала получите предыдущий итог командой /stop_listening.")
            elif started:
                log.info("Начато обсуждение в группе.")
                self.send(
                    message,
                    "Начинаю обсуждение. Для итога отправьте /stop_listening.\n"
                    f"Вопрос можно задать так — @{self.me.username} Что думаешь?\n"
                    "История сохраняется и вне обсуждения. Текст и данные авторов "
                    "хранятся локально и в Pinecone. Запросы к OpenAI идут через ProxyAPI.",
                )
            else:
                self.send(message, "Обсуждение уже идёт. Все реплики с первого запуска сохранены.")
            return
        if cmd == "stop":
            self.request_index()
            self.stop(message, scope)
            return
        question = question_for(message, self.me)
        recent = self.history.context(scope) if question else []
        doc = to_document(message, scope, self.config.timezone)
        if self.history.record(doc):
            self.request_index()
            if question:
                self.answer(message, question, doc, recent)


def install_handlers(assistant: Assistant) -> None:
    @assistant.bot.message_handler(func=lambda _: True, content_types=util.content_type_media)
    def on_message(message: types.Message) -> None:
        try:
            assistant.handle(message)
        except Exception as exc:  # noqa: BLE001 — ошибка одного update не должна прервать обработку остальных
            report("Ошибка обработки сообщения", exc)


def check_index(config: Settings) -> None:
    # Не создаём индекс из-за опечатки в названии, проверяем его до записи.
    try:
        with Pinecone(api_key=config.pinecone_key) as client:
            info = client.indexes.describe(config.index_name)
    except NotFoundException as exc:
        raise ValueError(
            f"В Pinecone не найден индекс {config.index_name}. Проверьте PINECONE_INDEX_NAME."
        ) from exc
    if not info.status.ready:
        raise ValueError("Индекс Pinecone ещё не готов. Дождитесь статуса Ready.")
    dense = [f for f in info.schema.fields.values() if isinstance(f, DenseVectorField)]
    if len(dense) != 1 or dense[0].dimension != config.dimension or dense[0].metric != "cosine":
        raise ValueError(
            f"Нужен индекс Pinecone dense, размерность {config.dimension}, cosine, без встроенной модели."
        )


def run(config: Settings) -> None:
    # Порядок /start → реплики → /stop должен совпадать с порядком обновлений Telegram.
    bot = telebot.TeleBot(config.telegram_token, threaded=False)
    me = bot.get_me()
    if bot.get_webhook_info().url:
        raise ValueError("Для бота уже настроен webhook. Нужен отдельный бот для polling.")
    check_index(config)
    storage = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".local" / "share")
    path = storage / "TeamAiBot" / f"{me.id}-{config.index_name}.sqlite3"
    with closing(History(path)) as history, closing(PipelineManager(config)) as ai:
        wake, shutdown = Event(), Event()
        assistant = Assistant(bot, me, config, history, ai, wake.set)
        install_handlers(assistant)
        if not me.can_read_all_group_messages:
            log.warning(
                "Проверьте Group Privacy в @BotFather, иначе бот может не видеть обычные сообщения."
            )
        log.info(
            "Бот @%s запущен. Индекс %s. Для остановки нажмите Ctrl+C.",
            me.username,
            config.index_name,
        )
        worker = Thread(target=index_worker, args=(path, config, wake, shutdown), name="indexer")
        wake.set()  # Обработать очередь с прошлого запуска.
        worker.start()
        try:
            bot.infinity_polling(skip_pending=False, allowed_updates=["message"], logger_level=None)
        finally:
            shutdown.set()
            wake.set()
            worker.join()


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(levelname)s | %(message)s")
    log.setLevel(logging.INFO)
    # У Haystack в тексте исключения могут быть данные документов. Ошибки пишет report().
    logging.getLogger("haystack.components.embedders.openai_document_embedder").setLevel(
        logging.CRITICAL
    )
    try:
        with telegram_connection():
            run(load_settings())
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        log.info("Остановлено.")
    except (ApiException, PineconeException, OSError, sqlite3.Error, PipelineRuntimeError) as exc:
        report("Запуск не удался. Проверьте Telegram, Pinecone и подключение к сети", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
