"""CLI tool for generating knowledge-base fact dumps and ingesting them into Pinecone.

Usage examples:
    python fulfillment.py generate --topic "Python" --count 10
    python fulfillment.py ingest --file data/facts.json
    python fulfillment.py run --topic "Python" --count 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from config import get_settings
from llm import create_openai_client, generate_facts, get_embedding
from pine import PineconeClient


DEFAULT_DUMP_PATH = Path("data/facts.json")


def _ensure_parent(path: Path) -> None:
    """Ensure the parent directory for a file path exists.

    Args:
        path: Target file path.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)


def save_dump(items: list[str], path: Path) -> Path:
    """Save generated knowledge facts to a JSON dump file.

    Args:
        items: List of fact/assertion strings.
        path: Destination JSON file path.

    Returns:
        Path: Path to the saved dump file.

    Raises:
        ValueError: If items is empty.
        OSError: If the file cannot be written.
    """
    if not items:
        raise ValueError("items must not be empty")

    _ensure_parent(path)
    payload = {
        "count": len(items),
        "facts": items,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_dump(path: Path) -> list[str]:
    """Load knowledge facts from a JSON dump file.

    Args:
        path: Path to the JSON dump file.

    Returns:
        list[str]: List of fact/assertion strings.

    Raises:
        FileNotFoundError: If the dump file does not exist.
        ValueError: If the dump format is invalid or empty.
    """
    if not path.exists():
        raise FileNotFoundError(f"Dump file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("facts", "items", "questions"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
        else:
            raise ValueError(
                "Invalid dump format: expected list or {'facts': [...]} "
                "(also supports 'items'/'questions')"
            )
    else:
        raise ValueError("Invalid dump format: expected JSON list or object")

    cleaned = [str(item).strip() for item in items if str(item).strip()]
    if not cleaned:
        raise ValueError("Dump contains no facts")
    return cleaned


def build_vectors(
    items: list[str],
    embed_fn,
) -> list[dict[str, Any]]:
    """Build Pinecone vector records from knowledge fact strings.

    For each fact, creates a record where:
    - ``id`` is the ordinal number (1-based) as a string.
    - ``metadata['text']`` contains the original fact/assertion.
    - ``values`` contains the embedding vector from ``embed_fn``.

    Args:
        items: List of fact/assertion strings.
        embed_fn: Callable that accepts a string and returns a list[float].

    Returns:
        list[dict[str, Any]]: Vector records ready for Pinecone upsert.

    Raises:
        ValueError: If items is empty.
        Exception: If embedding generation fails.
    """
    if not items:
        raise ValueError("items must not be empty")

    vectors: list[dict[str, Any]] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        vector_id = str(idx)
        print(f"[{idx}/{total}] Embedding: {item}")
        values = embed_fn(item)
        vectors.append(
            {
                "id": vector_id,
                "values": values,
                "metadata": {
                    "text": item,
                    "ordinal": idx,
                },
            }
        )
    return vectors


def ingest_items(
    items: list[str],
    *,
    pinecone_api_key: str,
    index_name: str,
    dimension: int,
    cloud: str,
    region: str,
    embed_fn,
    namespace: str = "",
    batch_size: int = 100,
) -> dict[str, Any]:
    """Embed knowledge facts and upsert them into Pinecone.

    Args:
        items: Facts/assertions to ingest.
        pinecone_api_key: Pinecone API key.
        index_name: Target Pinecone index name.
        dimension: Vector dimension for index creation.
        cloud: Pinecone serverless cloud.
        region: Pinecone serverless region.
        embed_fn: Function that converts text to embedding vector.
        namespace: Optional Pinecone namespace.
        batch_size: Number of vectors per upsert request.

    Returns:
        dict[str, Any]: Summary including total items, upserted count,
        index name, and namespace.

    Raises:
        ValueError: If input arguments are invalid.
        Exception: If Pinecone or embedding operations fail.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    client = PineconeClient(
        api_key=pinecone_api_key,
        index_name=index_name,
        dimension=dimension,
        cloud=cloud,
        region=region,
    )

    vectors = build_vectors(items, embed_fn)
    upserted_total = 0
    for start in range(0, len(vectors), batch_size):
        batch = vectors[start : start + batch_size]
        result = client.upsert_vectors(batch, namespace=namespace)
        upserted_total += int(result.get("upserted_count", len(batch)))
        print(
            f"Upserted batch {start // batch_size + 1}: "
            f"{len(batch)} vectors (index={index_name}, namespace='{namespace}')"
        )

    return {
        "index": index_name,
        "namespace": namespace,
        "total_items": len(items),
        "upserted_count": upserted_total,
    }


def cmd_generate(args: argparse.Namespace) -> int:
    """Handle the ``generate`` CLI command.

    Args:
        args: Parsed CLI arguments.

    Returns:
        int: Process exit code.
    """
    settings = get_settings()
    if not settings.proxyapi_key:
        print("Error: PROXYAPI_KEY is not set in environment/.env", file=sys.stderr)
        return 1

    topic = args.topic.strip() if args.topic else input("Тема для базы знаний: ").strip()
    count = args.count or int(input("Количество фактов/утверждений: ").strip())
    out_path = Path(args.out)

    llm = create_openai_client(settings.proxyapi_key, settings.proxyapi_base_url)
    print(f"Generating {count} facts about '{topic}' using {settings.chat_model}...")
    facts = generate_facts(llm, topic=topic, count=count, model=settings.chat_model)

    if not facts:
        print("Error: model returned no facts", file=sys.stderr)
        return 1

    save_dump(facts, out_path)
    print(f"Saved {len(facts)} facts to {out_path}")
    for i, fact in enumerate(facts, start=1):
        print(f"{i}. {fact}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """Handle the ``ingest`` CLI command.

    Args:
        args: Parsed CLI arguments.

    Returns:
        int: Process exit code.
    """
    settings = get_settings()
    missing = []
    if not settings.pinecone_api_key:
        missing.append("PINECONE_API_KEY")
    if not settings.proxyapi_key:
        missing.append("PROXYAPI_KEY")
    if missing:
        print(f"Error: missing environment variables: {', '.join(missing)}", file=sys.stderr)
        return 1

    dump_path = Path(args.file)
    items = load_dump(dump_path)
    print(f"Loaded {len(items)} facts from {dump_path}")

    llm = create_openai_client(settings.proxyapi_key, settings.proxyapi_base_url)

    def embed_fn(text: str) -> list[float]:
        return get_embedding(llm, text=text, model=settings.embedding_model)

    summary = ingest_items(
        items,
        pinecone_api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        dimension=settings.pinecone_dimension,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
        embed_fn=embed_fn,
        namespace=args.namespace,
        batch_size=args.batch_size,
    )
    print("Ingest complete:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Handle the ``search`` CLI command for semantic search.

    Args:
        args: Parsed CLI arguments.

    Returns:
        int: Process exit code.
    """
    settings = get_settings()
    missing = []
    if not settings.pinecone_api_key:
        missing.append("PINECONE_API_KEY")
    if not settings.proxyapi_key:
        missing.append("PROXYAPI_KEY")
    if missing:
        print(f"Error: missing environment variables: {', '.join(missing)}", file=sys.stderr)
        return 1

    query = args.query.strip() if args.query else input("Поисковый запрос: ").strip()
    if not query:
        print("Error: query must not be empty", file=sys.stderr)
        return 1

    llm = create_openai_client(settings.proxyapi_key, settings.proxyapi_base_url)
    pine_client = PineconeClient(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        dimension=settings.pinecone_dimension,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
    )

    vector = get_embedding(llm, text=query, model=settings.embedding_model)
    result = pine_client.query_vectors(
        vector=vector,
        top_k=args.top_k,
        namespace=args.namespace,
        include_metadata=True,
        include_values=False,
        query_text=query,
    )
    matches = result.get("matches", [])
    if not matches:
        print("No matches found.")
        print("Raw response:")
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str)[:4000])
        return 0

    print(f"Query: {query}")
    print(f"Matches: {len(matches)}")
    for i, match in enumerate(matches, start=1):
        match_id = match.get("id", "?")
        score = match.get("score")
        metadata = match.get("metadata") or {}
        text = metadata.get("text", "")
        score_str = f"{float(score):.4f}" if isinstance(score, (int, float)) else "n/a"
        print("-" * 40)
        print(f"{i}. ID: {match_id}")
        print(f"   Score: {score_str}")
        print(f"   Text: {text}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    """Handle the ``stats`` CLI command.

    Args:
        args: Parsed CLI arguments.

    Returns:
        int: Process exit code.
    """
    settings = get_settings()
    if not settings.pinecone_api_key:
        print("Error: PINECONE_API_KEY is not set", file=sys.stderr)
        return 1
    client = PineconeClient(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        dimension=settings.pinecone_dimension,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
    )
    stats = client.describe_index_stats()
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Handle the ``run`` CLI command: generate facts then ingest them.

    Args:
        args: Parsed CLI arguments.

    Returns:
        int: Process exit code.
    """
    gen_code = cmd_generate(args)
    if gen_code != 0:
        return gen_code
    # Reuse args for ingest; cmd_ingest reads args.file and namespace/batch_size
    ingest_args = argparse.Namespace(
        file=args.out,
        namespace=args.namespace,
        batch_size=args.batch_size,
    )
    return cmd_ingest(ingest_args)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Args:
        None.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser = argparse.ArgumentParser(
        description="Generate knowledge-base fact dumps and ingest them into Pinecone."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate facts/assertions and save a dump")
    gen.add_argument("--topic", type=str, help="Topic for knowledge-base generation")
    gen.add_argument("--count", type=int, help="Number of facts to generate")
    gen.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_DUMP_PATH),
        help=f"Output dump path (default: {DEFAULT_DUMP_PATH})",
    )
    gen.set_defaults(func=cmd_generate)

    ing = sub.add_parser("ingest", help="Ingest a fact dump into Pinecone")
    ing.add_argument(
        "--file",
        type=str,
        default=str(DEFAULT_DUMP_PATH),
        help=f"Input dump path (default: {DEFAULT_DUMP_PATH})",
    )
    ing.add_argument("--namespace", type=str, default="", help="Pinecone namespace")
    ing.add_argument("--batch-size", type=int, default=100, help="Upsert batch size")
    ing.set_defaults(func=cmd_ingest)

    run = sub.add_parser("run", help="Generate facts and ingest them")
    run.add_argument("--topic", type=str, help="Topic for knowledge-base generation")
    run.add_argument("--count", type=int, help="Number of facts to generate")
    run.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_DUMP_PATH),
        help=f"Dump path (default: {DEFAULT_DUMP_PATH})",
    )
    run.add_argument("--namespace", type=str, default="", help="Pinecone namespace")
    run.add_argument("--batch-size", type=int, default=100, help="Upsert batch size")
    run.set_defaults(func=cmd_run)

    search = sub.add_parser("search", help="Semantic search in Pinecone")
    search.add_argument("--query", type=str, help="Search query text")
    search.add_argument("--top-k", type=int, default=5, help="Number of matches")
    search.add_argument("--namespace", type=str, default="", help="Pinecone namespace")
    search.set_defaults(func=cmd_search)

    stats = sub.add_parser("stats", help="Show Pinecone index stats")
    stats.set_defaults(func=cmd_stats)

    return parser


def main() -> int:
    """CLI entry point.

    Args:
        None.

    Returns:
        int: Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
