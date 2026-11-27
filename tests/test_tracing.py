"""Tests for Langfuse tracing initialization."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import agent.utils.tracing as tracing


@pytest.fixture(autouse=True)
def _reset_tracing_state():
    tracing._langfuse_handler = None
    yield
    tracing._langfuse_handler = None


def _mock_secrets(values: dict[str, str | None]):
    def _get(key: str, default: str | None = None) -> str | None:
        return values.get(key, default)

    return _get


def _install_otel_mocks(monkeypatch: pytest.MonkeyPatch, provider=None):
    provider = provider or SimpleNamespace(add_span_processor=MagicMock())
    trace_mod = SimpleNamespace(get_tracer_provider=lambda: provider)
    otel_mod = SimpleNamespace(trace=trace_mod)
    monkeypatch.setitem(__import__("sys").modules, "opentelemetry", otel_mod)
    monkeypatch.setitem(__import__("sys").modules, "opentelemetry.trace", trace_mod)
    monkeypatch.setitem(
        __import__("sys").modules,
        "agent.utils.tracing_diagnostics",
        SimpleNamespace(LangfuseAttributesProcessor=MagicMock(return_value="attrs-processor")),
    )
    return provider


def test_get_langfuse_handler_returns_none_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(tracing.SecretsManager, "get", _mock_secrets({}))
    langfuse_ctor = MagicMock()
    monkeypatch.setattr(tracing, "Langfuse", langfuse_ctor)

    assert tracing.get_langfuse_handler() is None
    langfuse_ctor.assert_not_called()


def test_get_langfuse_handler_singleton(monkeypatch: pytest.MonkeyPatch):
    tracing._langfuse_handler = "existing"
    langfuse_ctor = MagicMock()
    monkeypatch.setattr(tracing, "Langfuse", langfuse_ctor)

    assert tracing.get_langfuse_handler() == "existing"
    langfuse_ctor.assert_not_called()


def test_get_langfuse_handler_initializes_and_wraps(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        tracing.SecretsManager,
        "get",
        _mock_secrets(
            {
                "LANGFUSE_PUBLIC_KEY": "pk",
                "LANGFUSE_SECRET_KEY": "sk",
                "LANGFUSE_BASE_URL": "https://langfuse.example.com/",
            }
        ),
    )

    langfuse_ctor = MagicMock()
    handler_ctor = MagicMock(return_value="handler")
    monkeypatch.setattr(tracing, "Langfuse", langfuse_ctor)
    monkeypatch.setattr(tracing, "CallbackHandler", handler_ctor)

    resource_manager = SimpleNamespace(_instances={})

    def _fake_langfuse(*, public_key, **kwargs):
        resource_manager._instances[public_key] = SimpleNamespace(
            public_key=public_key,
            tracer_provider=SimpleNamespace(
                _active_span_processor=SimpleNamespace(_span_processors=[])
            ),
        )
        return MagicMock()

    langfuse_ctor.side_effect = _fake_langfuse
    monkeypatch.setattr(tracing, "LangfuseResourceManager", resource_manager)
    monkeypatch.setattr(tracing, "_wrap_internal_exporter_with_diagnostics", MagicMock())
    provider = _install_otel_mocks(monkeypatch)

    handler = tracing.get_langfuse_handler()

    assert handler == "handler"
    langfuse_ctor.assert_called_once_with(
        public_key="pk",
        secret_key="sk",
        base_url="https://langfuse.example.com",
    )
    handler_ctor.assert_called_once_with()
    provider.add_span_processor.assert_called_once_with("attrs-processor")
    tracing._wrap_internal_exporter_with_diagnostics.assert_called_once_with()


def test_get_langfuse_handler_returns_none_on_init_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(
        tracing.SecretsManager,
        "get",
        _mock_secrets({"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"}),
    )
    langfuse_ctor = MagicMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(tracing, "Langfuse", langfuse_ctor)
    monkeypatch.setattr(tracing, "CallbackHandler", MagicMock())

    with caplog.at_level(logging.WARNING):
        handler = tracing.get_langfuse_handler()

    assert handler is None
    assert tracing._langfuse_handler is None
    assert "Failed to initialize Langfuse handler" in caplog.text


def test_log_langfuse_effective_config_warns_when_instance_missing(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(tracing, "LangfuseResourceManager", SimpleNamespace(_instances={}))

    with caplog.at_level(logging.WARNING):
        tracing._log_langfuse_effective_config(public_key="pk")

    assert "Langfuse effective config unavailable" in caplog.text
