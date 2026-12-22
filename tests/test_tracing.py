import logging

from citesearch.config import ProviderConfig, Settings
from citesearch.tracing import configure_logging, configure_metrics, configure_tracing


def make_settings() -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
        otel_exporter_endpoint="http://test-jaeger:4317",
    )


class FakeProvider:
    def __init__(self, resource=None):
        self.resource = resource
        self.processors = []

    def add_span_processor(self, processor):
        self.processors.append(processor)


def _patch_sdk(monkeypatch, exporter_calls, provider_calls):
    monkeypatch.setattr("citesearch.tracing._configured", False)
    monkeypatch.setattr(
        "citesearch.tracing.OTLPSpanExporter",
        lambda endpoint, insecure=True: exporter_calls.append(endpoint) or object(),
    )
    monkeypatch.setattr("citesearch.tracing.BatchSpanProcessor", lambda exporter: object())

    def fake_provider(resource=None):
        provider_calls.append(resource)
        return FakeProvider(resource)

    monkeypatch.setattr("citesearch.tracing.TracerProvider", fake_provider)
    monkeypatch.setattr("citesearch.tracing.trace.set_tracer_provider", lambda provider: None)


def test_configure_tracing_sets_up_an_exporter_with_the_configured_endpoint(monkeypatch):
    exporter_calls, provider_calls = [], []
    _patch_sdk(monkeypatch, exporter_calls, provider_calls)

    configure_tracing("citesearch-app", make_settings())

    assert exporter_calls == ["http://test-jaeger:4317"]


def test_configure_tracing_sets_the_service_name_resource(monkeypatch):
    exporter_calls, provider_calls = [], []
    _patch_sdk(monkeypatch, exporter_calls, provider_calls)
    captured = {}
    monkeypatch.setattr(
        "citesearch.tracing.Resource.create",
        staticmethod(lambda attrs: captured.setdefault("attrs", attrs)),
    )

    configure_tracing("citesearch-worker", make_settings())

    assert captured["attrs"]["service.name"] == "citesearch-worker"


def test_configure_tracing_is_idempotent(monkeypatch):
    exporter_calls, provider_calls = [], []
    _patch_sdk(monkeypatch, exporter_calls, provider_calls)

    configure_tracing("citesearch-app", make_settings())
    configure_tracing("citesearch-app", make_settings())

    assert len(exporter_calls) == 1


def test_configure_tracing_instruments_redis_and_requests(monkeypatch):
    """Review finding: the worker only got Redis/requests spans because
    cli.py happens to import api.py (which calls instrument() at module
    level) for every subcommand -- a wiring that works by accident. Both
    instrument() calls belong here, in the one function every entrypoint
    (api.py's lifespan, worker.py's run_worker) actually calls."""
    exporter_calls, provider_calls = [], []
    _patch_sdk(monkeypatch, exporter_calls, provider_calls)
    instrumented = []
    monkeypatch.setattr(
        "citesearch.tracing.RedisInstrumentor",
        lambda: type("R", (), {"instrument": lambda self: instrumented.append("redis")})(),
    )
    monkeypatch.setattr(
        "citesearch.tracing.RequestsInstrumentor",
        lambda: type("Q", (), {"instrument": lambda self: instrumented.append("requests")})(),
    )

    configure_tracing("citesearch-worker", make_settings())

    assert set(instrumented) == {"redis", "requests"}


class FakeMetricReader:
    def __init__(self, exporter):
        self.exporter = exporter


class FakeMeterProvider:
    def __init__(self, resource=None, metric_readers=None):
        self.resource = resource
        self.metric_readers = metric_readers


def _patch_metrics_sdk(monkeypatch, exporter_calls, reader_calls, provider_calls):
    monkeypatch.setattr("citesearch.tracing._metrics_configured", False)
    monkeypatch.setattr(
        "citesearch.tracing.OTLPMetricExporter",
        lambda endpoint, insecure=True: exporter_calls.append(endpoint) or object(),
    )

    def fake_reader(exporter):
        reader = FakeMetricReader(exporter)
        reader_calls.append(reader)
        return reader

    monkeypatch.setattr("citesearch.tracing.PeriodicExportingMetricReader", fake_reader)

    def fake_provider(resource=None, metric_readers=None):
        provider = FakeMeterProvider(resource, metric_readers)
        provider_calls.append(provider)
        return provider

    monkeypatch.setattr("citesearch.tracing.MeterProvider", fake_provider)
    monkeypatch.setattr("citesearch.tracing.metrics.set_meter_provider", lambda provider: None)


def test_configure_metrics_sets_up_an_exporter_with_the_configured_endpoint(monkeypatch):
    exporter_calls, reader_calls, provider_calls = [], [], []
    _patch_metrics_sdk(monkeypatch, exporter_calls, reader_calls, provider_calls)

    configure_metrics("citesearch-app", make_settings())

    assert exporter_calls == ["http://test-jaeger:4317"]


def test_configure_metrics_sets_the_service_name_resource(monkeypatch):
    exporter_calls, reader_calls, provider_calls = [], [], []
    _patch_metrics_sdk(monkeypatch, exporter_calls, reader_calls, provider_calls)
    captured = {}
    monkeypatch.setattr(
        "citesearch.tracing.Resource.create",
        staticmethod(lambda attrs: captured.setdefault("attrs", attrs)),
    )

    configure_metrics("citesearch-worker", make_settings())

    assert captured["attrs"]["service.name"] == "citesearch-worker"


def test_configure_metrics_wires_the_reader_into_the_provider(monkeypatch):
    """The reader must actually reach the provider, not just get created."""
    exporter_calls, reader_calls, provider_calls = [], [], []
    _patch_metrics_sdk(monkeypatch, exporter_calls, reader_calls, provider_calls)

    configure_metrics("citesearch-app", make_settings())

    assert len(reader_calls) == 1
    assert provider_calls[-1].metric_readers == [reader_calls[-1]]


def test_configure_metrics_is_idempotent(monkeypatch):
    exporter_calls, reader_calls, provider_calls = [], [], []
    _patch_metrics_sdk(monkeypatch, exporter_calls, reader_calls, provider_calls)

    configure_metrics("citesearch-app", make_settings())
    configure_metrics("citesearch-app", make_settings())

    assert len(exporter_calls) == 1
    assert len(provider_calls) == 1


class FakeLoggerProvider:
    def __init__(self, resource=None):
        self.resource = resource
        self.processors = []

    def add_log_record_processor(self, processor):
        self.processors.append(processor)


def _patch_logging_sdk(monkeypatch, exporter_calls, provider_calls, handler_calls):
    monkeypatch.setattr("citesearch.tracing._logging_configured", False)
    monkeypatch.setattr(logging.getLogger("citesearch"), "handlers", [])
    monkeypatch.setattr(
        "citesearch.tracing.OTLPLogExporter",
        lambda endpoint, insecure=True: exporter_calls.append(endpoint) or object(),
    )
    monkeypatch.setattr(
        "citesearch.tracing.BatchLogRecordProcessor", lambda exporter: object()
    )

    def fake_provider(resource=None):
        provider_calls.append(resource)
        return FakeLoggerProvider(resource)

    monkeypatch.setattr("citesearch.tracing.LoggerProvider", fake_provider)
    monkeypatch.setattr("citesearch.tracing.logs_api.set_logger_provider", lambda provider: None)

    def fake_handler(level=logging.NOTSET, logger_provider=None):
        handler_calls.append({"level": level, "logger_provider": logger_provider})
        return logging.NullHandler()

    monkeypatch.setattr("citesearch.tracing.LoggingHandler", fake_handler)


def test_configure_logging_sets_up_an_exporter_with_the_configured_endpoint(monkeypatch):
    exporter_calls, provider_calls, handler_calls = [], [], []
    _patch_logging_sdk(monkeypatch, exporter_calls, provider_calls, handler_calls)

    configure_logging("citesearch-app", make_settings())

    assert exporter_calls == ["http://test-jaeger:4317"]


def test_configure_logging_sets_the_service_name_resource(monkeypatch):
    exporter_calls, provider_calls, handler_calls = [], [], []
    _patch_logging_sdk(monkeypatch, exporter_calls, provider_calls, handler_calls)
    captured = {}
    monkeypatch.setattr(
        "citesearch.tracing.Resource.create",
        staticmethod(lambda attrs: captured.setdefault("attrs", attrs)),
    )

    configure_logging("citesearch-worker", make_settings())

    assert captured["attrs"]["service.name"] == "citesearch-worker"


def test_configure_logging_is_idempotent(monkeypatch):
    exporter_calls, provider_calls, handler_calls = [], [], []
    _patch_logging_sdk(monkeypatch, exporter_calls, provider_calls, handler_calls)

    configure_logging("citesearch-app", make_settings())
    configure_logging("citesearch-app", make_settings())

    assert len(exporter_calls) == 1
    assert len(provider_calls) == 1
    assert len(logging.getLogger("citesearch").handlers) == 1


def test_configure_logging_attaches_the_handler_to_its_own_logger_provider(monkeypatch):
    exporter_calls, provider_calls, handler_calls = [], [], []
    _patch_logging_sdk(monkeypatch, exporter_calls, provider_calls, handler_calls)

    configure_logging("citesearch-app", make_settings())

    assert len(handler_calls) == 1
    handler_provider = handler_calls[0]["logger_provider"]
    assert isinstance(handler_provider, FakeLoggerProvider)
    assert len(handler_provider.processors) == 1
