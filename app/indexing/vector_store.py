from typing import Dict, List, Optional

import chromadb
from chromadb.api.models.Collection import Collection

from app.config import COLLECTION_NAME, VECTOR_STORE_DIR


def get_collection():
    """
    Create or load the local Chroma collection.
    """
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


def list_indexed_documents() -> List[Dict]:
    """
    List documents currently indexed in the vector store.

    The vector store contains chunks, not documents directly.
    So we rebuild a document-level view by grouping chunks by source.
    """
    collection = get_collection()

    results = collection.get(
        include=["metadatas"],
    )

    metadatas = results.get("metadatas", [])

    grouped_documents = {}

    for metadata in metadatas:
        if not metadata:
            continue

        source = metadata.get("source")

        if not source:
            continue

        if source not in grouped_documents:
            grouped_documents[source] = {
                "source": source,
                "chunk_count": 0,
                "pages": set(),
                "document_ids": set(),
                "content_hashes": set(),
            }

        grouped_documents[source]["chunk_count"] += 1

        page = metadata.get("page")
        document_id = metadata.get("document_id")
        content_hash = metadata.get("content_hash")

        if page is not None:
            grouped_documents[source]["pages"].add(page)

        if document_id:
            grouped_documents[source]["document_ids"].add(document_id)

        if content_hash:
            grouped_documents[source]["content_hashes"].add(content_hash)

    documents = []

    for document in grouped_documents.values():
        pages = sorted(document["pages"])

        documents.append(
            {
                "source": document["source"],
                "chunk_count": document["chunk_count"],
                "page_count": len(pages),
                "pages": pages,
                "document_ids": sorted(document["document_ids"]),
                "content_hashes": sorted(document["content_hashes"]),
            }
        )

    return sorted(documents, key=lambda item: item["source"])


def count_chunks_by_source(source: str) -> int:
    """
    Count chunks already stored for a given source document.
    """
    collection = get_collection()

    results = collection.get(
        where={"source": source},
    )

    return len(results["ids"])


def delete_chunks_by_source(source: str) -> int:
    """
    Delete all chunks linked to a given source document.

    Returns the number of chunks that were found before deletion.
    """
    collection = get_collection()

    existing_count = count_chunks_by_source(source)

    if existing_count == 0:
        return 0

    collection.delete(
        where={"source": source},
    )

    return existing_count


def upsert_chunks(
    chunks: List[Dict],
    embeddings: List[List[float]],
    collection: Optional[Collection] = None,
) -> int:
    """
    Store chunks, metadata, and embeddings in Chroma.

    We use upsert instead of add so running the script multiple times
    updates existing chunks instead of crashing on duplicate IDs.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must be equal. "
            "Got {} chunks and {} embeddings.".format(
                len(chunks),
                len(embeddings),
            )
        )

    if not chunks:
        return 0

    ids = [chunk["metadata"]["chunk_id"] for chunk in chunks]
    documents = [chunk["content"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    if collection is None:
        collection = get_collection()

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return len(chunks)


def get_vector_store_count() -> int:
    """
    Return the number of stored chunks in the collection.
    """
    collection = get_collection()
    return collection.count()


def _document_filter(source_filter, document_ids):
    filters = []
    if source_filter:
        filters.append({"source": source_filter})
    if document_ids is not None:
        filters.append({"document_id": {"$in": document_ids}})
    if len(filters) > 1:
        return {"$and": filters}
    return filters[0] if filters else None


def small_topic_chunks(collection, document_ids, source_filter=None):
    """Return all passages in reading order, or None when search is needed."""
    if not document_ids:
        return []
    # One extra record distinguishes an exact fit from a truncated result.
    result = collection.get(
        where=_document_filter(source_filter, document_ids),
        limit=65,
        include=["documents", "metadatas"],
    )
    texts = result["documents"]
    if len(texts) > 64 or sum(map(len, texts)) > 32_000:
        return None

    def reading_order(chunk):
        metadata = chunk["metadata"]
        # IDs end in _p<page>_c<number>. Lexical order puts c10 before c2.
        number = metadata["chunk_id"].rsplit("_c", 1)[-1]
        return metadata["document_id"], metadata["page"], int(number)

    chunks = [
        {"content": text, "metadata": metadata}
        for text, metadata in zip(texts, result["metadatas"])
    ]
    return sorted(chunks, key=reading_order)


def query_similar_chunks(
    query_embedding: List[float],
    top_k: int = 3,
    source_filter: Optional[str] = None,
    collection: Optional[Collection] = None,
    document_ids: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Similarity search over the vector store.

    Optional filters restrict retrieval to a source or a set of document IDs.
    """
    if document_ids == []:
        return []

    if collection is None:
        collection = get_collection()

    query_arguments = {
        "query_embeddings": [query_embedding],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }

    where = _document_filter(source_filter, document_ids)
    if where:
        query_arguments["where"] = where

    results = collection.query(**query_arguments)

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved_chunks = []

    for document, metadata, distance in zip(documents, metadatas, distances):
        retrieved_chunks.append(
            {
                "content": document,
                "metadata": metadata,
                "distance": distance,
            }
        )

    return retrieved_chunks
