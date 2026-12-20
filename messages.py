"""Преобразование групповых сообщений Telegram в документы Haystack."""

import re
from datetime import datetime
from zoneinfo import ZoneInfo

from haystack import Document
from telebot import types

COMMAND = re.compile(
    r"^/(start_listening|stop_listening|start|stop)(?:@(\w+))?(?:\s|$)", re.IGNORECASE
)


def topic_id(message: types.Message) -> int:
    # У обычного ответа тоже может быть message_thread_id.
    return (message.message_thread_id or 0) if message.is_topic_message else 0


def command(message: types.Message, username: str) -> str | None:
    match = COMMAND.match(message.text or "")
    if not match:
        return None
    target = match[2]
    if target and target.casefold() != username.casefold():
        return "other"
    return match[1].lower().split("_")[0]


def question_for(message: types.Message, me: types.BotFullInfo) -> str | None:
    text = message.text or message.caption or ""
    reply = message.reply_to_message
    called = bool(reply and reply.from_user and reply.from_user.id == me.id)
    # Упоминание по имени может не содержать @username. Telegram считает смещения в UTF-16.
    entities = message.entities or message.caption_entities or []
    for entity in sorted(entities, key=lambda e: e.offset, reverse=True):
        if entity.type == "text_mention" and entity.user and entity.user.id == me.id:
            data = text.encode("utf-16-le")
            end = 2 * (entity.offset + entity.length)
            text = (data[: 2 * entity.offset] + data[end:]).decode("utf-16-le")
            called = True
    pattern = rf"(?<![\w@])@{re.escape(me.username)}(?![a-zA-Z0-9_])"
    text, mentions = re.subn(pattern, "", text, flags=re.IGNORECASE)
    if called or mentions:
        return text.strip(" \n\t,:—-") or "Что думаешь?"
    return None


def to_document(message: types.Message, scope: str, timezone: ZoneInfo) -> Document:
    user = message.from_user
    sender = message.sender_chat
    if sender:
        author = message.author_signature or sender.title or "Анонимный отправитель"
        user_id, username = sender.id, sender.username
    else:
        author = f"{user.first_name} {user.last_name or ''}".strip()
        user_id, username = user.id, user.username
    text = message.text or message.caption
    if message.content_type == "poll":
        text = message.poll.question
    if not text or not text.strip():
        text = f"[Вложение типа {message.content_type}, без текста]"
    meta = {
        "scope": scope,
        "message_id": message.message_id,
        "chat_id": str(message.chat.id),
        "thread_id": topic_id(message),
        "user_id": str(user_id),
        "author": author,
        "username": username or "",
        "sender_type": "chat" if sender else "user",
        "date": message.date,
        "content_type": message.content_type,
        "timestamp": datetime.fromtimestamp(message.date, timezone).isoformat(),
    }
    if message.reply_to_message:
        meta["reply_to"] = message.reply_to_message.message_id
    return Document(id=f"{scope}:{message.message_id}", content=text, meta=meta)
