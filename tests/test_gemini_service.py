from types import SimpleNamespace
from unittest.mock import Mock

import app.gemini_service as gemini_service


def test_live_token_uses_supported_v1beta_model(monkeypatch):
    create_token = Mock(return_value=SimpleNamespace(name="auth_tokens/test-token"))
    client = SimpleNamespace(auth_tokens=SimpleNamespace(create=create_token))
    client_factory = Mock(return_value=client)
    monkeypatch.setattr(gemini_service, "_api_key", lambda: "test-api-key")
    monkeypatch.setattr(
        gemini_service,
        "genai",
        SimpleNamespace(Client=client_factory),
    )

    token, error = gemini_service.create_live_token()

    assert token == "auth_tokens/test-token"
    assert error is None
    client_factory.assert_called_once_with(
        api_key="test-api-key",
        http_options={"api_version": "v1beta"},
    )
    config = create_token.call_args.kwargs["config"]
    assert config["live_connect_constraints"]["model"] == "gemini-live-1"
    assert config["live_connect_constraints"]["config"]["response_modalities"] == [
        "AUDIO"
    ]


def test_live_token_reports_404_as_model_access_problem(monkeypatch):
    class NotFoundError(Exception):
        code = 404

    create_token = Mock(side_effect=NotFoundError("Not Found"))
    client = SimpleNamespace(auth_tokens=SimpleNamespace(create=create_token))
    monkeypatch.setattr(gemini_service, "_api_key", lambda: "test-api-key")
    monkeypatch.setattr(
        gemini_service,
        "genai",
        SimpleNamespace(Client=Mock(return_value=client)),
    )

    token, error = gemini_service.create_live_token()

    assert token is None
    assert error is not None
    assert "HTTP 404" in error
    assert "gemini-live-1" in error
