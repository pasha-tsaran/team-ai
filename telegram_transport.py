"""Отправка длинных ответов Telegram одним сообщением по нестабильному соединению."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from urllib.parse import urlencode

import requests
from telebot import apihelper


class _Form:
    """Content-Length известен заранее. Текст сообщения не попадает в URL."""

    def __init__(self, params: dict):
        self.data = urlencode(params, doseq=True).encode("ascii")

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Iterator[bytes]:
        # На этом VPN крупные записи зависали. Даём коротким блокам уйти раздельно.
        size = 850
        for i in range(0, len(self), size):
            if i:
                time.sleep(0.025)
            yield self.data[i : i + size]


@contextmanager
def telegram_connection() -> Iterator[None]:
    """Хук PyTelegramBotAPI только на время работы процесса. Повторов отправки нет."""
    previous = apihelper.CUSTOM_REQUEST_SENDER
    with requests.Session() as session:

        def send(method, url, *, params=None, files=None, **kwargs):
            if url.endswith("/sendMessage") and method.lower() == "post" and not files:
                return session.post(
                    url,
                    data=_Form(params),
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    **kwargs,
                )
            return session.request(method, url, params=params, files=files, **kwargs)

        apihelper.CUSTOM_REQUEST_SENDER = send
        try:
            yield
        finally:
            apihelper.CUSTOM_REQUEST_SENDER = previous
