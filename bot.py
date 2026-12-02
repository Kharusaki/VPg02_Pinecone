"""Telegram bot interface for semantic Q&A over Pinecone.

The bot answers user questions by retrieving relevant vectors from Pinecone
and generating a grounded response through an OpenAI-compatible ProxyAPI model.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from config import Settings, get_settings
from llm import ask_with_context, create_openai_client, get_embedding
from pine import PineconeClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

router = Router()

PINE_CLIENT: PineconeClient | None = None
LLM_CLIENT: Any = None
SETTINGS: Settings | None = None


def format_matches(matches: list[dict[str, Any]]) -> str:
    """Format Pinecone matches for display in Telegram.

    Args:
        matches: List of Pinecone match dictionaries.

    Returns:
        str: Human-readable formatted match list.
    """
    if not matches:
        return "Ничего не найдено."

    lines: list[str] = []
    for i, match in enumerate(matches, start=1):
        match_id = match.get("id", "?")
        score = match.get("score")
        metadata = match.get("metadata") or {}
        text = metadata.get("text") or ""
        score_str = f"{float(score):.4f}" if isinstance(score, (int, float)) else "n/a"
        lines.append(f"{i}. ID: {match_id}\nScore: {score_str}\nText: {text}")
    return "\n\n".join(lines)


def _semantic_search_sync(
    pine_client: PineconeClient,
    llm_client: Any,
    embedding_model: str,
    query: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Run semantic search in Pinecone for a text query.

    Args:
        pine_client: Initialized Pinecone client.
        llm_client: OpenAI-compatible client used for embeddings.
        embedding_model: Embedding model name.
        query: User query text.
        top_k: Number of matches to return.

    Returns:
        list[dict[str, Any]]: Pinecone matches.

    Raises:
        ValueError: If query is empty.
        Exception: If embedding or Pinecone query fails.
    """
    query = query.strip()
    if not query:
        raise ValueError("query must not be empty")

    vector = get_embedding(llm_client, text=query, model=embedding_model)
    result = pine_client.query_vectors(
        vector=vector,
        top_k=top_k,
        include_metadata=True,
        include_values=False,
        query_text=query,
    )
    return list(result.get("matches", []))


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Handle /start command.

    Args:
        message: Incoming Telegram message.

    Returns:
        None.
    """
    await message.answer(
        "Привет! Я бот для поиска и ответов по базе Pinecone.\n\n"
        "Отправь вопрос текстом - я найду релевантные фрагменты и отвечу.\n"
        "Команды:\n"
        "/search <запрос> - показать ID и тексты из Pinecone\n"
        "/help - помощь"
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Handle /help command.

    Args:
        message: Incoming Telegram message.

    Returns:
        None.
    """
    await message.answer(
        "Как пользоваться:\n"
        "1. Просто напиши вопрос - получишь ответ на основе Pinecone.\n"
        "2. /search <запрос> - семантический поиск, покажет ID, score и текст.\n"
        "3. Для загрузки данных используй fulfillment.py."
    )


@router.message(Command("search"))
async def cmd_search(message: Message) -> None:
    """Handle /search command for raw semantic search results.

    Args:
        message: Incoming Telegram message.

    Returns:
        None.
    """
    if PINE_CLIENT is None or LLM_CLIENT is None or SETTINGS is None:
        await message.answer("Сервис не инициализирован. Проверьте настройки.")
        return

    text = message.text or ""
    query = text.partition(" ")[2].strip()
    if not query:
        await message.answer("Использование: /search <запрос>")
        return

    try:
        matches = await asyncio.to_thread(
            _semantic_search_sync,
            PINE_CLIENT,
            LLM_CLIENT,
            SETTINGS.embedding_model,
            query,
            5,
        )
        await message.answer(format_matches(matches))
    except Exception as exc:
        logger.exception("Search failed")
        await message.answer(f"Ошибка поиска: {exc}")


@router.message(F.text)
async def handle_question(message: Message) -> None:
    """Handle regular text messages as knowledge-base questions.

    Args:
        message: Incoming Telegram message.

    Returns:
        None.
    """
    if PINE_CLIENT is None or LLM_CLIENT is None or SETTINGS is None:
        await message.answer("Сервис не инициализирован. Проверьте настройки.")
        return

    question = (message.text or "").strip()
    if not question:
        return

    try:
        matches = await asyncio.to_thread(
            _semantic_search_sync,
            PINE_CLIENT,
            LLM_CLIENT,
            SETTINGS.embedding_model,
            question,
            5,
        )
        contexts = []
        for m in matches:
            metadata = m.get("metadata") or {}
            contexts.append(
                {
                    "id": m.get("id"),
                    "score": m.get("score"),
                    "text": metadata.get("text", ""),
                }
            )

        answer = await asyncio.to_thread(
            ask_with_context,
            LLM_CLIENT,
            question=question,
            contexts=contexts,
            model=SETTINGS.chat_model,
        )
        ids = [str(m.get("id")) for m in matches if m.get("id") is not None]
        ids_line = ", ".join(ids) if ids else "нет"
        await message.answer(f"{answer}\n\nНайденные ID: {ids_line}")
    except Exception as exc:
        logger.exception("Question handling failed")
        await message.answer(f"Ошибка при обработке запроса: {exc}")


async def main() -> None:
    """Run the Telegram bot.

    Args:
        None.

    Returns:
        None.

    Raises:
        RuntimeError: If required configuration is missing.
    """
    global PINE_CLIENT, LLM_CLIENT, SETTINGS

    settings = get_settings()
    missing = []
    if not settings.telegram_bot_token:
        missing.append("TELEGRAM_BOT_TOKEN")
    if not settings.pinecone_api_key:
        missing.append("PINECONE_API_KEY")
    if not settings.proxyapi_key:
        missing.append("PROXYAPI_KEY")
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )

    SETTINGS = settings
    PINE_CLIENT = PineconeClient(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        dimension=settings.pinecone_dimension,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
    )
    LLM_CLIENT = create_openai_client(settings.proxyapi_key, settings.proxyapi_base_url)

    bot = Bot(token=settings.telegram_bot_token)
    dp = Dispatcher()
    dp.include_router(router)

    logger.info("Bot starting, index=%s", settings.pinecone_index)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
