"""TrustedRouter LLM provider via its OpenAI-compatible API."""

import os

from windows_use.providers.openai.llm import ChatOpenAI

TRUSTEDROUTER_BASE_URL = "https://api.trustedrouter.com/v1"
TRUSTEDROUTER_HEADERS = {"X-Title": "Windows-Use"}


class ChatTrustedRouter(ChatOpenAI):
    """Chat model served through TrustedRouter's OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str = "deepseek/deepseek-v4-flash",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 600.0,
        max_retries: int = 2,
        temperature: float | None = None,
        **kwargs,
    ):
        api_key = api_key or os.environ.get("TRUSTEDROUTER_API_KEY")
        base_url = base_url or os.environ.get("TRUSTEDROUTER_API_BASE") or TRUSTEDROUTER_BASE_URL
        super().__init__(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            temperature=temperature,
            **kwargs,
        )
        self.client = self.client.with_options(default_headers=TRUSTEDROUTER_HEADERS)
        self.aclient = self.aclient.with_options(default_headers=TRUSTEDROUTER_HEADERS)

    @property
    def provider(self) -> str:
        return "trustedrouter"
