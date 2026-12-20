"""Настройки читаются один раз при запуске. Секреты не выводятся в лог."""

import os
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import psutil
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
PROXY_URL = "https://api.proxyapi.ru/v1"


@dataclass(frozen=True)
class Settings:
    telegram_token: str = field(repr=False)
    openai_key: str = field(repr=False)
    pinecone_key: str = field(repr=False)
    index_name: str
    chat_model: str
    embedding_model: str
    base_url: str
    timezone: ZoneInfo
    allowed_chats: frozenset[int]
    proxyapi_local_address: str | None = field(default=None, repr=False)

    @property
    def dimension(self) -> int:
        return 3072 if self.embedding_model.endswith("-large") else 1536


def load_settings(path: Path = ROOT / ".env") -> Settings:
    values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)

    def get(key: str, default: str = "") -> str:
        # Пустые переменные в рабочем .env не подхватывают чужие ключи из системы.
        return (values.get(key, os.getenv(key, default)) or "").strip()

    required = ("TELEGRAM_BOT_TOKEN", "OPENAI_API_KEY", "PINECONE_API_KEY")
    if missing := [key for key in required if not get(key)]:
        raise ValueError("Заполните в .env " + ", ".join(missing))
    if not re.fullmatch(r"\d+:[\w-]+", get("TELEGRAM_BOT_TOKEN")):
        raise ValueError("Проверьте TELEGRAM_BOT_TOKEN от @BotFather.")
    base_url = get("OPENAI_BASE_URL", PROXY_URL).rstrip("/")
    if base_url != PROXY_URL:
        raise ValueError(f"Для ProxyAPI установите OPENAI_BASE_URL={PROXY_URL}")
    model = get("OPENAI_MODEL", "openai/gpt-4o-mini")
    if not re.fullmatch(r"openai/[\w.-]+", model):
        raise ValueError("OPENAI_MODEL должна иметь вид openai/gpt-4o-mini.")
    embedding = get("EMBEDDING_MODEL", "openai/text-embedding-3-small")
    if embedding not in {"openai/text-embedding-3-small", "openai/text-embedding-3-large"}:
        raise ValueError("Проверьте EMBEDDING_MODEL. Пример — openai/text-embedding-3-small.")
    index = get("PINECONE_INDEX_NAME", "team-ai")
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?", index):
        raise ValueError("Проверьте PINECONE_INDEX_NAME. Пример — team-ai.")
    try:
        timezone = ZoneInfo(get("TIMEZONE", "Europe/Moscow"))
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("Проверьте TIMEZONE. Пример — Europe/Moscow.") from exc
    try:
        chats = frozenset(int(v) for v in get("ALLOWED_CHAT_IDS").split(",") if v.strip())
    except ValueError as exc:
        raise ValueError("ALLOWED_CHAT_IDS принимает числовые ID групп через запятую.") from exc
    local_address = None
    if interface := get("PROXYAPI_INTERFACE"):
        addresses = psutil.net_if_addrs().get(interface, [])
        local_address = next((a.address for a in addresses if a.family == socket.AF_INET), None)
        if not local_address:
            raise ValueError("Проверьте PROXYAPI_INTERFACE. У адаптера нет адреса IPv4.")
    return Settings(
        telegram_token=get("TELEGRAM_BOT_TOKEN"),
        openai_key=get("OPENAI_API_KEY"),
        pinecone_key=get("PINECONE_API_KEY"),
        index_name=index,
        chat_model=model,
        embedding_model=embedding,
        base_url=base_url,
        timezone=timezone,
        allowed_chats=chats,
        proxyapi_local_address=local_address,
    )
