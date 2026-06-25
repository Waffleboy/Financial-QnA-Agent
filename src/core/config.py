"""Central configuration for ConvFinQA agent."""

from functools import lru_cache
from typing import cast

from pydantic import Field
from pydantic_ai.models import KnownModelName, Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.providers.azure import AzureProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.logger import get_logger

logger = get_logger(__name__)


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    model: str = Field(
        default="gpt-4o",
        description="Model name, e.g. 'gpt-4o', 'anthropic:claude-sonnet-4-5'",
    )
    api_key: str | None = Field(
        default=None,
        description="API key override. If unset, provider-specific env vars are used.",
    )
    api_base: str | None = Field(
        default=None,
        description="Custom base URL for OpenAI-compatible endpoints (Ollama, vLLM, etc).",
    )

    # Azure
    azure_endpoint: str | None = Field(
        default=None,
        description="Azure OpenAI endpoint. If set, uses Azure provider.",
    )
    azure_api_version: str = Field(
        default="2025-04-01-preview",
        description="Azure API version.",
    )

    # Agent - all sampling parameters default to None so they are only sent
    # to the API when explicitly configured.  This avoids 400 errors from
    # models that don't support certain parameters (e.g. reasoning models
    # reject temperature/top_p/penalties).
    temperature: float | None = Field(
        default=None,
        description="LLM sampling temperature. 0 = deterministic.",
    )
    max_tokens: int | None = Field(
        default=None,
        description="Maximum number of tokens to generate.",
    )
    top_p: float | None = Field(
        default=None,
        description="Nucleus sampling cutoff. 1.0 = disabled.",
    )
    seed: int | None = Field(
        default=None,
        description="Random seed for reproducible outputs.",
    )
    timeout: float = Field(
        default=30.0,
        description="Request timeout in seconds.",
    )
    presence_penalty: float | None = Field(
        default=None,
        description="Penalize tokens that have appeared at all. 0 = disabled.",
    )
    frequency_penalty: float | None = Field(
        default=None,
        description="Penalize tokens by existing frequency. 0 = disabled.",
    )
    verbose: bool = Field(
        default=False,
        description="Enable verbose agent responses with explanations.",
    )
    use_responses_api: bool = Field(
        default=False,
        description="Use OpenAI Responses API instead of Chat Completions API. "
        "Required for models like gpt-5.4-pro that only support the Responses API.",
    )

    # UI
    max_records_displayed: int = Field(
        default=999,
        description="Maximum number of records to show in the record selector dropdown.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def get_model(model_override: str | None = None) -> Model | KnownModelName:
    """Build a Pydantic AI model from settings.

    Args:
        model_override: If provided, use this model name instead of the one in
            settings.  Azure / custom-endpoint routing still applies so that
            callers (e.g. eval judge & simulator) go through the same provider.
    """
    settings = get_settings()
    effective_model = model_override or settings.model
    # Strip provider prefix when routing through Azure/custom endpoint,
    # since the provider is already set explicitly.
    bare_model = (
        effective_model.split(":", 1)[-1] if ":" in effective_model else effective_model
    )

    # for Azure OpenAI if you use it, else pydantic handles by default
    if settings.azure_endpoint:
        if not settings.api_key:
            raise ValueError(
                "AZURE_ENDPOINT is set but API_KEY is missing. "
                "Set API_KEY in your .env or environment variables."
            )
        if not settings.azure_endpoint.startswith(("http://", "https://")):
            raise ValueError(
                f"AZURE_ENDPOINT must be an HTTP(S) URL, got: {settings.azure_endpoint}"
            )
        provider = AzureProvider(
            azure_endpoint=settings.azure_endpoint,
            api_version=settings.azure_api_version,
            api_key=settings.api_key,
        )
        model: OpenAIResponsesModel | OpenAIChatModel
        if settings.use_responses_api:
            model = OpenAIResponsesModel(bare_model, provider=provider)
        else:
            model = OpenAIChatModel(bare_model, provider=provider)
        logger.info(
            "Using model '%s' via Azure (%s): %s",
            bare_model,
            "responses" if settings.use_responses_api else "chat",
            settings.azure_endpoint,
        )
        return model

    # Custom OpenAI-compatible endpoint - meant for litellm / Ollama etc.
    if settings.api_base:
        if not settings.api_base.startswith(("http://", "https://")):
            raise ValueError(
                f"API_BASE must be an HTTP(S) URL, got: {settings.api_base}"
            )
        openai_provider = OpenAIProvider(
            base_url=settings.api_base, api_key=settings.api_key
        )
        if settings.use_responses_api:
            model = OpenAIResponsesModel(bare_model, provider=openai_provider)
        else:
            model = OpenAIChatModel(bare_model, provider=openai_provider)
        logger.info(
            "Using model '%s' via custom endpoint (%s): %s",
            bare_model,
            "responses" if settings.use_responses_api else "chat",
            settings.api_base,
        )
        return model

    # Native pydantic-ai routing (e.g. 'openai:gpt-4o', 'anthropic:claude-...')
    model_name = effective_model
    if ":" not in model_name:
        model_name = f"openai:{model_name}"

    logger.info("Using model '%s'", model_name)
    return cast(KnownModelName, model_name)


def get_model_settings() -> ModelSettings:
    """Build a Pydantic AI ModelSettings from application settings.

    Only includes parameters that were explicitly set (non-None) so
    unsupported parameters are never sent to the API.
    """
    settings = get_settings()
    ms = ModelSettings(timeout=settings.timeout)
    optional: dict[str, float | int | None] = {
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "top_p": settings.top_p,
        "seed": settings.seed,
        "presence_penalty": settings.presence_penalty,
        "frequency_penalty": settings.frequency_penalty,
    }
    for key, value in optional.items():
        if value is not None:
            ms[key] = value  # type: ignore[literal-required]
    return ms
