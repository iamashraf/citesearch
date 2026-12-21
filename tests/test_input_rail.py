from types import SimpleNamespace

import asyncio

import pytest

from ask_the_docs import input_rail
from ask_the_docs.config import ProviderConfig, Settings


class FakeRails:
    def __init__(self, status, reason=None):
        self.status = status
        self.reason = reason
        self.calls = []

    async def check_async(self, messages, rail_types=None):
        self.calls.append((messages, rail_types))
        return SimpleNamespace(status=self.status, reason=self.reason)


def make_settings(**kwargs) -> Settings:
    return Settings(input_rail=ProviderConfig(provider="ollama", model="llama3.1:8b"), **kwargs)


def test_input_rail_is_off_by_default():
    assert Settings().input_rail_enabled is False


@pytest.mark.parametrize("status, blocked", [("blocked", True), ("passed", False), ("modified", False)])
def test_input_rail_blocks_maps_rail_status(monkeypatch, status, blocked):
    fake = FakeRails(status)
    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url, timeout: fake)

    assert input_rail.input_rail_blocks("hello", make_settings()) is blocked
    messages, rail_types = fake.calls[0]
    assert messages == [{"role": "user", "content": "hello"}]
    assert [rt.value for rt in rail_types] == ["input"]


def test_input_rail_points_nemo_at_ollamas_openai_compatible_endpoint(monkeypatch):
    seen = {}

    def fake_rails(model, base_url, timeout):
        seen.update(model=model, base_url=base_url)
        return FakeRails("passed")

    monkeypatch.setattr(input_rail, "_rails", fake_rails)
    input_rail.input_rail_blocks("hi", make_settings(ollama_base_url="http://host:11434/"))

    assert seen == {"model": "llama3.1:8b", "base_url": "http://host:11434/v1"}


def test_input_rail_prefers_its_own_base_url(monkeypatch):
    seen = {}
    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url, timeout: seen.setdefault("url", base_url) and FakeRails("passed"))
    settings = Settings(input_rail=ProviderConfig(provider="ollama", model="m", base_url="http://other:1"))

    input_rail.input_rail_blocks("hi", settings)

    assert seen["url"] == "http://other:1/v1"


def test_input_rail_propagates_rail_errors(monkeypatch):
    class Boom(FakeRails):
        async def check_async(self, messages, rail_types=None):
            raise ConnectionError("ollama down")

    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url, timeout: Boom("passed"))

    with pytest.raises(ConnectionError):
        input_rail.input_rail_blocks("hi", make_settings())


def test_rails_config_wires_self_check_input_to_the_given_model():
    yaml = input_rail.rails_yaml("llama3.1:8b", "http://h:1/v1", 7.5)

    assert "self check input" in yaml
    assert "model: llama3.1:8b" in yaml
    assert "base_url: http://h:1/v1" in yaml
    assert "timeout: 7.5" in yaml
    assert "{{ user_input }}" in yaml


def test_input_rail_timeout_defaults_to_ten_seconds():
    assert Settings().input_rail_timeout_seconds == 10


@pytest.mark.parametrize(
    "reason",
    # Real NeMo 0.25 IORails reasons for a request timeout and an unreachable Ollama.
    ["self check input error: Request timed out.", "self check input error: Connection error."],
)
def test_input_rail_raises_unavailable_when_nemo_blocks_on_an_llm_error(monkeypatch, reason):
    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url, timeout: FakeRails("blocked", reason))

    with pytest.raises(input_rail.InputRailUnavailableError):
        input_rail.input_rail_blocks("hi", make_settings())


def test_input_rail_treats_a_verdict_block_as_a_block(monkeypatch):
    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url, timeout: FakeRails("blocked", "self check input"))

    assert input_rail.input_rail_blocks("hi", make_settings()) is True


def test_input_rail_gives_up_when_nemo_hangs_past_its_own_timeout(monkeypatch):
    class Hang(FakeRails):
        async def check_async(self, messages, rail_types=None):
            await asyncio.sleep(5)

    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url, timeout: Hang("passed"))

    with pytest.raises(TimeoutError):
        input_rail.input_rail_blocks("hi", make_settings(input_rail_timeout_seconds=0.05))
