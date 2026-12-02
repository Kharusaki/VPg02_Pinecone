"""LLM and embedding helpers using an OpenAI-compatible ProxyAPI endpoint."""

from __future__ import annotations

from typing import Any

from openai import OpenAI


def create_openai_client(api_key: str, base_url: str) -> OpenAI:
    """Create an OpenAI-compatible client configured for ProxyAPI.

    Args:
        api_key: ProxyAPI key.
        base_url: Base URL for the OpenAI-compatible API.

    Returns:
        OpenAI: Configured client instance.

    Raises:
        ValueError: If api_key or base_url is empty.
    """
    if not api_key or not api_key.strip():
        raise ValueError("PROXYAPI_KEY is not set")
    if not base_url or not base_url.strip():
        raise ValueError("PROXYAPI_BASE_URL is not set")
    return OpenAI(api_key=api_key.strip(), base_url=base_url.strip())


def get_embedding(
    client: OpenAI,
    text: str,
    model: str = "text-embedding-3-small",
) -> list[float]:
    """Generate an embedding vector for a text string.

    Args:
        client: OpenAI-compatible client.
        text: Input text to embed.
        model: Embedding model name.

    Returns:
        list[float]: Embedding vector values.

    Raises:
        ValueError: If text is empty.
        Exception: If the embedding request fails.
    """
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("text must be a non-empty string")

    response = client.embeddings.create(model=model, input=clean_text)
    return list(response.data[0].embedding)


def generate_facts(
    client: OpenAI,
    topic: str,
    count: int,
    model: str = "gpt-4o-mini",
) -> list[str]:
    """Generate a list of factual knowledge statements on a topic.

    Args:
        client: OpenAI-compatible client.
        topic: Topic to generate facts about.
        count: Number of facts to generate.
        model: Chat model name.

    Returns:
        list[str]: Generated facts/statements, trimmed and filtered.

    Raises:
        ValueError: If topic is empty or count is invalid.
        Exception: If the chat completion request fails.
    """
    topic = topic.strip()
    if not topic:
        raise ValueError("topic must be a non-empty string")
    if count <= 0:
        raise ValueError("count must be a positive integer")

    prompt = (
        f"Сгенерируй ровно {count} уникальных фактов/утверждений для базы знаний "
        f"на тему: {topic}. "
        "Каждый факт должен быть самодостаточным, понятным и информативным. "
        "Верни только факты, по одному на строку, без нумерации, "
        "без маркеров и без дополнительного текста."
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты помогаешь наполнять базу знаний. "
                    "Формулируй точные, краткие и полезные факты/утверждения."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
    )

    content = response.choices[0].message.content or ""
    facts: list[str] = []
    for line in content.splitlines():
        cleaned = line.strip().lstrip("-*•").strip()
        # Remove common numbering like "1.", "1)", "1:"
        while cleaned and cleaned[0].isdigit():
            cleaned = cleaned[1:].lstrip()
        if cleaned[:1] in ".):":
            cleaned = cleaned[1:].strip()
        if cleaned:
            facts.append(cleaned)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for fact in facts:
        key = fact.lower()
        if key not in seen:
            seen.add(key)
            unique.append(fact)

    return unique[:count]


def ask_with_context(
    client: OpenAI,
    question: str,
    contexts: list[dict[str, Any]],
    model: str = "gpt-4o-mini",
) -> str:
    """Answer a user question using retrieved Pinecone contexts.

    Args:
        client: OpenAI-compatible client.
        question: User question.
        contexts: Retrieved context items. Each item may include ``id``,
            ``score``, and ``text``/metadata text.
        model: Chat model name.

    Returns:
        str: Model answer grounded in provided context.

    Raises:
        ValueError: If question is empty.
        Exception: If the chat completion request fails.
    """
    question = question.strip()
    if not question:
        raise ValueError("question must be a non-empty string")

    context_lines = []
    for i, ctx in enumerate(contexts, start=1):
        ctx_id = ctx.get("id", "?")
        score = ctx.get("score")
        text = ctx.get("text") or ctx.get("metadata", {}).get("text") or ""
        score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "n/a"
        context_lines.append(f"[{i}] id={ctx_id} score={score_str}\n{text}")
    context_block = "\n\n".join(context_lines) if context_lines else "Контекст не найден."

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты ассистент, отвечающий на вопросы пользователя по базе знаний. "
                    "Используй предоставленный контекст из Pinecone. "
                    "Если контекста недостаточно, честно скажи об этом. "
                    "В ответе указывай ID релевантных фрагментов, если они есть."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Вопрос: {question}\n\n"
                    f"Контекст из Pinecone:\n{context_block}"
                ),
            },
        ],
        temperature=0.2,
    )
    return (response.choices[0].message.content or "").strip()
