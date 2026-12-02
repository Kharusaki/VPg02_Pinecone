"""Pinecone client module for vector storage operations.

This module provides a thin, documented wrapper around the Pinecone SDK
for connecting to an index and performing common vector operations.
"""

from __future__ import annotations

from typing import Any

from pinecone import Pinecone, ServerlessSpec


class PineconeClient:
    """Client for connecting to Pinecone and managing vectors.

    Args:
        api_key: Pinecone API key used for authentication.
        index_name: Name of the Pinecone index to use.
        dimension: Vector dimension used when creating the index if it does not exist.
        metric: Distance metric for the index. Defaults to ``"cosine"``.
        cloud: Serverless cloud provider for index creation. Defaults to ``"aws"``.
        region: Serverless region for index creation. Defaults to ``"us-east-1"``.

    Attributes:
        api_key: Stored Pinecone API key.
        index_name: Target Pinecone index name.
        dimension: Expected vector dimension.
        metric: Similarity metric used by the index.
        cloud: Cloud provider for serverless index creation.
        region: Region for serverless index creation.
        pc: Initialized Pinecone SDK client.
        index: Pinecone index handle used for data operations.
    """

    def __init__(
        self,
        api_key: str,
        index_name: str,
        dimension: int = 1536,
        metric: str = "cosine",
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        """Initialize the Pinecone client and connect to the target index.

        Args:
            api_key: Pinecone API key used for authentication.
            index_name: Name of the Pinecone index to use.
            dimension: Vector dimension used when creating the index if needed.
            metric: Distance metric for index similarity search.
            cloud: Serverless cloud provider for index creation.
            region: Serverless region for index creation.

        Returns:
            None.

        Raises:
            ValueError: If required arguments are empty or invalid.
            Exception: If Pinecone initialization or connection fails.
        """
        if not api_key or not api_key.strip():
            raise ValueError("api_key must be a non-empty string")
        if not index_name or not index_name.strip():
            raise ValueError("index_name must be a non-empty string")
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer")

        self.api_key = api_key.strip()
        self.index_name = index_name.strip()
        self.dimension = dimension
        self.metric = metric
        self.cloud = cloud
        self.region = region

        self.pc = Pinecone(api_key=self.api_key)
        self.index = self._connect()

    def _connect(self) -> Any:
        """Connect to the configured Pinecone index, creating it if necessary.

        Args:
            None.

        Returns:
            Any: Pinecone index object used for data-plane operations.

        Raises:
            Exception: If index listing, creation, or connection fails.
        """
        self.ensure_index()
        return self.pc.Index(self.index_name)

    def ensure_index(self) -> dict[str, Any]:
        """Ensure the configured index exists, creating it when missing.

        Args:
            None.

        Returns:
            dict[str, Any]: Status information with keys:
                - ``index_name``: The index name.
                - ``created``: Whether the index was created in this call.
                - ``dimension``: Index dimension.
                - ``metric``: Index metric.

        Raises:
            Exception: If Pinecone index operations fail.
        """
        existing_indexes = self.pc.list_indexes()
        names: list[str] = []
        if hasattr(existing_indexes, "names"):
            names = list(existing_indexes.names())
        else:
            for idx in existing_indexes:
                if isinstance(idx, dict):
                    names.append(str(idx.get("name", "")))
                else:
                    names.append(str(getattr(idx, "name", "")))

        created = False
        if self.index_name not in names:
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
            created = True
        return {
            "index_name": self.index_name,
            "created": created,
            "dimension": self.dimension,
            "metric": self.metric,
        }

    def upsert_vectors(
        self,
        vectors: list[dict[str, Any]],
        namespace: str = "",
    ) -> dict[str, Any]:
        """Write or update vectors in the Pinecone index.

        Args:
            vectors: List of vector records. Each record should contain:
                - ``id`` (str): Unique vector identifier.
                - ``values`` (list[float]): Embedding values.
                - ``metadata`` (dict[str, Any], optional): Metadata payload.
            namespace: Optional Pinecone namespace. Defaults to empty namespace.

        Returns:
            dict[str, Any]: Upsert response from Pinecone, typically including
            ``upserted_count``.

        Raises:
            ValueError: If vectors list is empty or records are malformed.
            Exception: If the upsert request fails.
        """
        if not vectors:
            raise ValueError("vectors must be a non-empty list")

        normalized: list[dict[str, Any]] = []
        for i, item in enumerate(vectors):
            if not isinstance(item, dict):
                raise ValueError(f"vectors[{i}] must be a dict")
            vector_id = str(item.get("id", "")).strip()
            values = item.get("values")
            if not vector_id:
                raise ValueError(f"vectors[{i}] must contain a non-empty 'id'")
            if not isinstance(values, list) or not values:
                raise ValueError(f"vectors[{i}] must contain non-empty 'values' list")
            record: dict[str, Any] = {"id": vector_id, "values": values}
            metadata = item.get("metadata")
            if metadata is not None:
                if not isinstance(metadata, dict):
                    raise ValueError(f"vectors[{i}].metadata must be a dict when provided")
                record["metadata"] = metadata
            normalized.append(record)

        try:
            response = self.index.upsert(vectors=normalized, namespace=namespace)
            return self._to_dict(response)
        except Exception as exc:
            if self._is_document_schema_error(exc):
                return self._upsert_records_for_document_index(normalized, namespace=namespace)
            raise

    def _is_document_schema_error(self, exc: Exception) -> bool:
        """Check whether an exception indicates a document-schema index conflict.

        Args:
            exc: Exception raised by Pinecone SDK.

        Returns:
            bool: True if the index requires document API writes.
        """
        msg = str(exc).lower()
        return "document schema" in msg or "documents api" in msg

    def _upsert_records_for_document_index(
        self,
        vectors: list[dict[str, Any]],
        namespace: str = "",
    ) -> dict[str, Any]:
        """Upsert data into a document-schema index using record/document APIs.

        This fallback is used when the index does not accept classic vector writes.

        Args:
            vectors: Normalized vector records containing id/values/metadata.
            namespace: Pinecone namespace.

        Returns:
            dict[str, Any]: Normalized upsert response.

        Raises:
            Exception: If no compatible document upsert method is available.
        """
        # Build records for integrated/document indexes. We store text in common fields.
        records: list[dict[str, Any]] = []
        for rec in vectors:
            metadata = rec.get("metadata") or {}
            text = str(metadata.get("text", "")).strip()
            record: dict[str, Any] = {"_id": str(rec["id"])}
            if text:
                # Common embed field names across Pinecone document/integrated indexes
                record["chunk_text"] = text
                record["text"] = text
                record["content"] = text
            # Preserve useful metadata fields as flat fields where possible
            for k, v in metadata.items():
                if k in {"text", "content", "chunk_text"}:
                    continue
                if isinstance(v, (str, int, float, bool)) or v is None:
                    record[k] = v
            records.append(record)

        # Try modern SDK methods
        for method_name in ("upsert_records", "upsert"):
            method = getattr(self.index, method_name, None)
            if method is None:
                continue
            try:
                if method_name == "upsert_records":
                    # SDK variants: upsert_records(namespace=..., records=[...]) or upsert_records(records, namespace=...)
                    try:
                        response = method(namespace=namespace, records=records)
                    except TypeError:
                        response = method(records, namespace=namespace)
                else:
                    continue
                data = self._to_dict(response)
                if "upserted_count" not in data:
                    data["upserted_count"] = len(records)
                data["mode"] = "document"
                return data
            except TypeError:
                continue
            except Exception:
                # If this specific method fails, try other fallbacks below
                pass

        # Fallback: direct REST documents upsert
        return self._upsert_documents_rest(records, namespace=namespace)

    def _upsert_documents_rest(
        self,
        records: list[dict[str, Any]],
        namespace: str = "",
    ) -> dict[str, Any]:
        """Upsert records through Pinecone documents REST API.

        Args:
            records: Document records with ``_id`` and text/metadata fields.
            namespace: Pinecone namespace.

        Returns:
            dict[str, Any]: Normalized response.

        Raises:
            Exception: If REST request fails.
        """
        import json
        import urllib.error
        import urllib.request

        desc = self.pc.describe_index(self.index_name)
        host = getattr(desc, "host", None) or (desc.get("host") if isinstance(desc, dict) else None)
        if not host:
            raise RuntimeError("Could not determine Pinecone index host for documents upsert")
        host = str(host).replace("https://", "").replace("http://", "").strip("/")
        ns = namespace.strip("/") if namespace else "__default__"
        url = f"https://{host}/namespaces/{ns}/documents/upsert"

        payloads = [
            {"documents": records},
            {"records": records},
            records,
        ]
        errors: list[str] = []
        for payload in payloads:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, method="POST")
            req.add_header("Content-Type", "application/json")
            req.add_header("Api-Key", self.api_key)
            req.add_header("X-Pinecone-API-Version", "2026-07")
            req.add_header("Accept", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    data = json.loads(raw) if raw else {}
                if not isinstance(data, dict):
                    data = {"raw": data}
                # Some APIs return errors inside 200 body
                if data.get("error") or data.get("errors"):
                    errors.append(f"payload={type(payload).__name__}: {data}")
                    continue
                data.setdefault("upserted_count", len(records))
                data["mode"] = "document-rest"
                data["endpoint"] = url
                return data
            except urllib.error.HTTPError as exc:
                body_text = exc.read().decode("utf-8", errors="replace")
                errors.append(f"payload={type(payload).__name__} status={exc.code}: {body_text}")
            except Exception as exc:
                errors.append(f"payload={type(payload).__name__}: {exc}")

        raise RuntimeError("Documents upsert failed for all payload formats:\n" + "\n".join(errors))

    def fetch_vectors(self, ids: list[str], namespace: str = "") -> dict[str, Any]:
        """Read vectors by their IDs from the Pinecone index.

        Args:
            ids: List of vector IDs to fetch.
            namespace: Optional Pinecone namespace. Defaults to empty namespace.

        Returns:
            dict[str, Any]: Fetch response containing requested vectors under
            the ``vectors`` key and namespace information.

        Raises:
            ValueError: If ids is empty or contains invalid values.
            Exception: If the fetch request fails.
        """
        clean_ids = [str(v).strip() for v in ids if str(v).strip()]
        if not clean_ids:
            raise ValueError("ids must contain at least one non-empty id")

        response = self.index.fetch(ids=clean_ids, namespace=namespace)
        return self._to_dict(response)

    def query_vectors(
        self,
        vector: list[float],
        top_k: int = 5,
        namespace: str = "",
        filter: dict[str, Any] | None = None,
        include_metadata: bool = True,
        include_values: bool = False,
        query_text: str | None = None,
    ) -> dict[str, Any]:
        """Search for similar vectors in the Pinecone index.

        Args:
            vector: Query embedding vector.
            top_k: Maximum number of matches to return. Defaults to ``5``.
            namespace: Optional Pinecone namespace. Defaults to empty namespace.
            filter: Optional metadata filter for the query.
            include_metadata: Whether to include metadata in matches.
            include_values: Whether to include vector values in matches.
            query_text: Optional original text query. Used as fallback for
                document-schema indexes that require text search.

        Returns:
            dict[str, Any]: Query response containing ``matches`` with IDs,
            scores, and optionally metadata/values.

        Raises:
            ValueError: If vector is empty or top_k is invalid.
            Exception: If the query request fails.
        """
        if not isinstance(vector, list) or not vector:
            raise ValueError("vector must be a non-empty list of floats")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        try:
            response = self.index.query(
                vector=vector,
                top_k=top_k,
                namespace=namespace,
                filter=filter,
                include_metadata=include_metadata,
                include_values=include_values,
            )
            return self._to_dict(response)
        except Exception as exc:
            if self._is_document_schema_error(exc) and query_text:
                return self.search_text(query=query_text, top_k=top_k, namespace=namespace, filter=filter)
            raise

    def search_text(
        self,
        query: str,
        top_k: int = 5,
        namespace: str = "",
        filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Search an integrated/document-schema index by text.

        Args:
            query: Text query to search for.
            top_k: Maximum number of matches to return.
            namespace: Optional Pinecone namespace.
            filter: Optional metadata filter.

        Returns:
            dict[str, Any]: Query-like response with ``matches`` list containing
            ``id``, ``score``, and ``metadata.text`` when available.

        Raises:
            ValueError: If query is empty or top_k invalid.
            Exception: If search request fails.
        """
        query = query.strip()
        if not query:
            raise ValueError("query must be a non-empty string")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        # Try SDK integrated search methods
        for method_name in ("search_records", "search"):
            method = getattr(self.index, method_name, None)
            if method is None:
                continue
            try:
                if method_name == "search_records":
                    try:
                        response = method(
                            namespace=namespace,
                            query={"inputs": {"text": query}, "top_k": top_k},
                            fields=["text", "content", "ordinal"],
                        )
                    except TypeError:
                        response = method(namespace, {"inputs": {"text": query}, "top_k": top_k})
                else:
                    response = method(namespace=namespace, query={"inputs": {"text": query}, "top_k": top_k})
                return self._normalize_search_response(response)
            except Exception:
                continue

        # REST fallback for documents search
        return self._search_documents_rest(query=query, top_k=top_k, namespace=namespace, filter=filter)

    def _search_documents_rest(
        self,
        query: str,
        top_k: int = 5,
        namespace: str = "",
        filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Search document-schema index via REST API.

        Args:
            query: Text query.
            top_k: Number of matches.
            namespace: Namespace.
            filter: Optional metadata filter.

        Returns:
            dict[str, Any]: Normalized match response.
        """
        import json
        import urllib.error
        import urllib.request

        desc = self.pc.describe_index(self.index_name)
        host = getattr(desc, "host", None) or (desc.get("host") if isinstance(desc, dict) else None)
        if not host:
            raise RuntimeError("Could not determine Pinecone index host for documents search")
        host = str(host).replace("https://", "").replace("http://", "").strip("/")
        ns = namespace.strip("/") if namespace else "__default__"
        urls = [
            f"https://{host}/namespaces/{ns}/documents/search",
            f"https://{host}/records/namespaces/{ns}/search",
        ]

        payloads: list[dict[str, Any]] = [
            {
                "top_k": top_k,
                "score_by": [{"type": "semantic", "field": "chunk_text", "query": query}],
                "include_fields": ["chunk_text", "text", "content", "ordinal"],
            },
            {
                "top_k": top_k,
                "score_by": [{"type": "semantic", "field": "chunk_text", "input": query}],
                "include_fields": ["chunk_text", "text", "content", "ordinal"],
            },
            {
                "top_k": top_k,
                "score_by": [{"type": "text", "field": "chunk_text", "query": query}],
                "include_fields": ["chunk_text", "text", "content", "ordinal"],
            },
            {
                "top_k": top_k,
                "score_by": [{"type": "semantic", "query": query, "field": "chunk_text"}],
                "include_fields": ["chunk_text", "text", "content", "ordinal"],
            },
        ]
        errors: list[str] = []
        for url in urls:
            for payload in payloads:
                body_payload = dict(payload)
                if filter is not None:
                    body_payload["filter"] = filter
                body = json.dumps(body_payload).encode("utf-8")
                req = urllib.request.Request(url, data=body, method="POST")
                req.add_header("Content-Type", "application/json")
                req.add_header("Api-Key", self.api_key)
                req.add_header("X-Pinecone-API-Version", "2026-07")
                req.add_header("Accept", "application/json")
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        raw = resp.read().decode("utf-8", errors="replace")
                        data = json.loads(raw) if raw else {}
                    if isinstance(data, dict) and (data.get("error") or data.get("errors")):
                        errors.append(f"{url} payload={payload}: {data}")
                        continue
                    return self._normalize_search_response(data)
                except urllib.error.HTTPError as exc:
                    body_text = exc.read().decode("utf-8", errors="replace")
                    errors.append(f"{url} status={exc.code}: {body_text}")
                except Exception as exc:
                    errors.append(f"{url}: {exc}")

        raise RuntimeError("Documents search failed:\n" + "\n".join(errors))

    def _normalize_search_response(self, response: Any) -> dict[str, Any]:
        """Normalize document search responses to a query-like matches format.

        Args:
            response: SDK or REST response.

        Returns:
            dict[str, Any]: Dict with ``matches`` key.
        """
        data = self._to_dict(response)

        hits = None
        if isinstance(data.get("matches"), list):
            hits = data["matches"]
        elif isinstance(data.get("result"), dict) and isinstance(data["result"].get("hits"), list):
            hits = data["result"]["hits"]
        elif isinstance(data.get("hits"), list):
            hits = data["hits"]
        elif isinstance(data.get("documents"), list):
            hits = data["documents"]
        elif isinstance(data.get("records"), list):
            hits = data["records"]

        if hits is None:
            return data

        matches: list[dict[str, Any]] = []
        for hit in hits or []:
            if not isinstance(hit, dict):
                continue
            hit_id = hit.get("_id") or hit.get("id")
            score = hit.get("_score") or hit.get("score")
            fields = hit.get("fields") if isinstance(hit.get("fields"), dict) else {}
            # Flatten: some APIs put fields at top-level
            text = (
                fields.get("text")
                or fields.get("content")
                or fields.get("chunk_text")
                or hit.get("text")
                or hit.get("content")
                or hit.get("chunk_text")
                or ""
            )
            metadata = {"text": str(text)}
            for k, v in {**fields, **hit}.items():
                if k in {"_id", "id", "_score", "score", "fields"}:
                    continue
                if isinstance(v, (str, int, float, bool)) or v is None:
                    metadata.setdefault(k, v)
            matches.append(
                {
                    "id": str(hit_id) if hit_id is not None else "",
                    "score": score,
                    "metadata": metadata,
                }
            )
        return {"matches": matches, "raw": data}

    def delete_vectors(
        self,
        ids: list[str] | None = None,
        delete_all: bool = False,
        namespace: str = "",
        filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Delete vectors from the Pinecone index.

        Args:
            ids: Specific vector IDs to delete. Optional when ``delete_all`` or
                ``filter`` is provided.
            delete_all: If ``True``, deletes all vectors in the namespace.
            namespace: Optional Pinecone namespace. Defaults to empty namespace.
            filter: Optional metadata filter selecting vectors to delete.

        Returns:
            dict[str, Any]: Delete response from Pinecone, or a normalized
            status dictionary.

        Raises:
            ValueError: If neither ids, delete_all, nor filter is provided.
            Exception: If the delete request fails.
        """
        clean_ids = [str(v).strip() for v in (ids or []) if str(v).strip()]
        if not clean_ids and not delete_all and filter is None:
            raise ValueError("provide ids, delete_all=True, or filter")

        kwargs: dict[str, Any] = {"namespace": namespace}
        if clean_ids:
            kwargs["ids"] = clean_ids
        if delete_all:
            kwargs["delete_all"] = True
        if filter is not None:
            kwargs["filter"] = filter

        response = self.index.delete(**kwargs)
        data = self._to_dict(response)
        if not data:
            data = {
                "status": "ok",
                "deleted_ids": clean_ids,
                "delete_all": delete_all,
                "namespace": namespace,
            }
        return data

    def describe_index_stats(self) -> dict[str, Any]:
        """Get statistics for the current Pinecone index.

        Args:
            None.

        Returns:
            dict[str, Any]: Index statistics, including dimension, vector counts,
            and namespace summaries when available.

        Raises:
            Exception: If the stats request fails.
        """
        response = self.index.describe_index_stats()
        return self._to_dict(response)

    @staticmethod
    def _to_dict(response: Any) -> dict[str, Any]:
        """Convert a Pinecone SDK response object to a plain dictionary.

        Args:
            response: Response object returned by the Pinecone SDK.

        Returns:
            dict[str, Any]: Dictionary representation of the response, or an
            empty dictionary if the response cannot be converted.
        """
        if response is None:
            return {}
        if isinstance(response, dict):
            return response
        if hasattr(response, "to_dict"):
            try:
                data = response.to_dict()
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        if hasattr(response, "__dict__"):
            try:
                data = dict(response.__dict__)
                if data:
                    return data
            except Exception:
                pass
        try:
            return dict(response)
        except Exception:
            return {"raw": str(response)}
