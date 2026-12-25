from unittest.mock import patch

from windows_use.cli.registry import (
    get_models,
    get_provider_display,
    get_providers,
    provider_requires_api_key,
)
from windows_use.providers.trustedrouter import ChatTrustedRouter
from windows_use.providers.trustedrouter.llm import TRUSTEDROUTER_BASE_URL


@patch("windows_use.providers.openai.llm.AsyncOpenAI")
@patch("windows_use.providers.openai.llm.OpenAI")
def test_trustedrouter_defaults(mock_openai, mock_async_openai, monkeypatch):
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    monkeypatch.delenv("TRUSTEDROUTER_API_BASE", raising=False)

    llm = ChatTrustedRouter()

    assert llm.provider == "trustedrouter"
    assert llm.model_name == "deepseek/deepseek-v4-flash"
    assert llm.base_url == TRUSTEDROUTER_BASE_URL
    mock_openai.assert_called_once_with(
        api_key="tr-key",
        base_url=TRUSTEDROUTER_BASE_URL,
        timeout=600.0,
        max_retries=2,
    )
    mock_async_openai.assert_called_once_with(
        api_key="tr-key",
        base_url=TRUSTEDROUTER_BASE_URL,
        timeout=600.0,
        max_retries=2,
    )


def test_trustedrouter_sends_app_title():
    llm = ChatTrustedRouter(api_key="tr-key")

    assert llm.client.default_headers["X-Title"] == "Windows-Use"
    assert llm.aclient.default_headers["X-Title"] == "Windows-Use"


def test_trustedrouter_is_available_in_cli_registry():
    assert ("TrustedRouter", "trustedrouter") in get_providers()
    assert ("DeepSeek V4 Flash (recommended)", "deepseek/deepseek-v4-flash") in get_models(
        "trustedrouter"
    )
    assert get_provider_display("trustedrouter") == "TrustedRouter"
    assert provider_requires_api_key("trustedrouter") is True
