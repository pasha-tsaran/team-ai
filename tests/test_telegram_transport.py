from urllib.parse import parse_qs

import requests
import telebot

from telegram_transport import telegram_connection


def test_long_russian_reply_uses_short_url_and_keeps_reply_metadata(monkeypatch):
    seen = []

    def capture(session, request, **kwargs):
        seen.append(request)
        raise StopIteration

    monkeypatch.setattr(requests.Session, "send", capture)
    monkeypatch.setattr("telegram_transport.time.sleep", lambda _: None)
    previous = telebot.apihelper.CUSTOM_REQUEST_SENDER
    with telegram_connection():
        client = telebot.TeleBot("1:test", threaded=False)
        text = "Кира предложила бюджет 30 000 ₽.\n" * 95
        try:
            client.send_message(-33, text, reply_parameters=telebot.types.ReplyParameters(8))
        except StopIteration:
            pass
    assert telebot.apihelper.CUSTOM_REQUEST_SENDER is previous
    (request,) = seen
    assert request.method == "POST"
    assert request.url.endswith("/sendMessage")
    chunks = list(request.body)
    assert 1 < len(chunks) and all(0 < len(c) <= 900 for c in chunks)
    body = b"".join(chunks)
    assert len(body) == int(request.headers["Content-Length"])
    fields = parse_qs(body.decode("ascii"))
    assert fields["text"] == [text] and fields["chat_id"] == ["-33"]
    assert '"message_id": 8' in fields["reply_parameters"][0]
