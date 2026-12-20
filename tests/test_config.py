from pathlib import Path
from socket import AF_INET
from types import SimpleNamespace

import psutil
import pytest

from config import Settings, load_settings


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    example = Path(__file__).parents[1] / ".env.example"
    text = example.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line and not line.startswith("#"):
            monkeypatch.delenv(line.split("=")[0], raising=False)
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_require_all_secrets(env_file):
    with pytest.raises(ValueError) as err:
        load_settings(env_file)
    for name in ("TELEGRAM_BOT_TOKEN", "OPENAI_API_KEY", "PINECONE_API_KEY"):
        assert name in str(err.value)


@pytest.fixture
def configured(env_file, monkeypatch):
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111111:example-token")
    monkeypatch.setenv("OPENAI_API_KEY", "example-proxy-key")
    monkeypatch.setenv("PINECONE_API_KEY", "example-db-key")
    return env_file


def test_config_and_no_keys_in_repr(configured, monkeypatch):
    monkeypatch.setenv("ALLOWED_CHAT_IDS", "-1001, -1002")
    config = load_settings(configured)
    assert isinstance(config, Settings)
    assert config.allowed_chats == {-1001, -1002}
    assert config.base_url == "https://api.proxyapi.ru/v1"
    assert config.chat_model == "openai/gpt-4o-mini"
    assert config.embedding_model == "openai/text-embedding-3-small"
    assert config.proxyapi_local_address is None
    assert "example-" not in repr(config)


def test_proxyapi_interface(configured, monkeypatch):
    ethernet = SimpleNamespace(family=AF_INET, address="192.0.2.1")
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {"Ethernet": [ethernet]})
    monkeypatch.setenv("PROXYAPI_INTERFACE", "Ethernet")
    assert load_settings(configured).proxyapi_local_address == ethernet.address
    monkeypatch.setenv("PROXYAPI_INTERFACE", "unavailable")
    with pytest.raises(ValueError, match="PROXYAPI_INTERFACE"):
        load_settings(configured)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        ("OPENAI_BASE_URL", "https://api.proxyapi.ru.invalid/v1"),
        ("OPENAI_MODEL", "qwen/example"),
        ("EMBEDDING_MODEL", "model-from-other-provider"),
        ("PINECONE_INDEX_NAME", "My_index"),
        ("ALLOWED_CHAT_IDS", "private"),
        ("TIMEZONE", "Unknown/Place"),
    ],
)
def test_bad_input(configured, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=key):
        load_settings(configured)
