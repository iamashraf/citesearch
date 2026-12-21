from types import SimpleNamespace

import pytest

from ask_the_docs import input_rail
from ask_the_docs.config import ProviderConfig, Settings


class FakeRails:
    def __init__(self, status):
        self.status = status
        self.calls = []

    async def check_async(self, messages, rail_types=None):
        self.calls.append((messages, rail_types))
        return SimpleNamespace(status=self.status)


def make_settings(**kwargs) -> Settings:
    return Settings(input_rail=ProviderConfig(provider="ollama", model="llama3.1:8b"), **kwargs)


def test_input_rail_is_off_by_default():
    assert Settings().input_rail_enabled is False


@pytest.mark.parametrize("status, blocked", [("blocked", True), ("passed", False), ("modified", False)])
def test_input_rail_blocks_maps_rail_status(monkeypatch, status, blocked):
    fake = FakeRails(status)
    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url: fake)

    assert input_rail.input_rail_blocks("hello", make_settings()) is blocked
    messages, rail_types = fake.calls[0]
    assert messages == [{"role": "user", "content": "hello"}]
    assert [rt.value for rt in rail_types] == ["input"]


def test_input_rail_points_nemo_at_ollamas_openai_compatible_endpoint(monkeypatch):
    seen = {}

    def fake_rails(model, base_url):
        seen.update(model=model, base_url=base_url)
        return FakeRails("passed")

    monkeypatch.setattr(input_rail, "_rails", fake_rails)
    input_rail.input_rail_blocks("hi", make_settings(ollama_base_url="http://host:11434/"))

    assert seen == {"model": "llama3.1:8b", "base_url": "http://host:11434/v1"}


def test_input_rail_prefers_its_own_base_url(monkeypatch):
    seen = {}
    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url: seen.setdefault("url", base_url) and FakeRails("passed"))
    settings = Settings(input_rail=ProviderConfig(provider="ollama", model="m", base_url="http://other:1"))

    input_rail.input_rail_blocks("hi", settings)

    assert seen["url"] == "http://other:1/v1"


def test_input_rail_propagates_rail_errors(monkeypatch):
    class Boom(FakeRails):
        async def check_async(self, messages, rail_types=None):
            raise ConnectionError("ollama down")

    monkeypatch.setattr(input_rail, "_rails", lambda model, base_url: Boom("passed"))

    with pytest.raises(ConnectionError):
        input_rail.input_rail_blocks("hi", make_settings())


def test_rails_config_wires_self_check_input_to_the_given_model():
    yaml = input_rail.rails_yaml("llama3.1:8b", "http://h:1/v1")

    assert "self check input" in yaml
    assert "model: llama3.1:8b" in yaml
    assert "base_url: http://h:1/v1" in yaml
    assert "{{ user_input }}" in yaml
