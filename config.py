"""Configuration helpers for the VPg02 Pinecone project.

Loads settings from environment variables and an optional ``.env`` file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Load key=value pairs from a .env file into environment variables.

    Existing environment variables are not overwritten.

    Args:
        path: Path to the .env file.

    Returns:
        None.
    """
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(slots=True)
class Settings:
    """Application settings loaded from environment variables.

    Attributes:
        pinecone_api_key: Pinecone API key.
        pinecone_index: Pinecone index name.
        pinecone_cloud: Pinecone serverless cloud.
        pinecone_region: Pinecone serverless region.
        pinecone_dimension: Vector dimension for index/embeddings.
        telegram_bot_token: Telegram bot token for aiogram.
        proxyapi_key: ProxyAPI key for OpenAI-compatible requests.
        proxyapi_base_url: Base URL for ProxyAPI OpenAI-compatible endpoint.
        chat_model: Chat model name used for generation/answers.
        embedding_model: Embedding model name used for vectorization.
    """

    pinecone_api_key: str
    pinecone_index: str
    pinecone_cloud: str
    pinecone_region: str
    pinecone_dimension: int
    telegram_bot_token: str
    proxyapi_key: str
    proxyapi_base_url: str
    chat_model: str
    embedding_model: str


def get_settings(env_path: str | Path = ".env") -> Settings:
    """Read application settings from environment variables.

    Args:
        env_path: Path to .env file to load before reading settings.

    Returns:
        Settings: Parsed application settings.

    Raises:
        ValueError: If numeric settings are invalid.
    """
    load_dotenv(env_path)

    dimension_raw = os.getenv("PINECONE_DIMENSION", "1536").strip()
    try:
        dimension = int(dimension_raw)
    except ValueError as exc:
        raise ValueError("PINECONE_DIMENSION must be an integer") from exc

    return Settings(
        pinecone_api_key=os.getenv("PINECONE_API_KEY", "").strip(),
        pinecone_index=os.getenv("PINECONE_INDEX", "zerotest").strip() or "zerotest",
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws").strip() or "aws",
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1").strip() or "us-east-1",
        pinecone_dimension=dimension,
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        proxyapi_key=os.getenv("PROXYAPI_KEY", "").strip(),
        proxyapi_base_url=os.getenv(
            "PROXYAPI_BASE_URL", "https://api.proxyapi.ru/openai/v1"
        ).strip(),
        chat_model=os.getenv("CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()
        or "text-embedding-3-small",
    )
