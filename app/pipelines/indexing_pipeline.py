from pathlib import Path
from typing import Dict, List, Optional

from chromadb.api.models.Collection import Collection

from app.ingestion.document_loader import (
    UnreadablePDFError,
    load_pdf_pages,
    load_uploaded_pdf_pages,
)
from app.indexing.chunker import chunk_pages
from app.indexing.embeddings import OpenAIEmbeddingService
from app.indexing.vector_store import (
    delete_chunks_by_source,
    get_vector_store_count,
    upsert_chunks,
)


class DocumentIndexingPipeline:
    """
    Pipeline responsible for indexing documents into the vector store.

    This pipeline handles:
    - removing old chunks for the same source
    - PDF loading
    - text extraction
    - chunking
    - embedding creation
    - storing chunks in Chroma
    """

    def __init__(
        self,
        embedding_service: Optional[OpenAIEmbeddingService] = None,
    ):
        self.embedding_service = embedding_service or OpenAIEmbeddingService()

    def index_pdf(self, file_path: Path) -> Dict:
        """
        Index one PDF file into the vector store.

        Before indexing, old chunks from the same source are deleted
        to avoid stale retrieval results.
        """
        deleted_chunks = delete_chunks_by_source(file_path.name)

        pages = load_pdf_pages(file_path)
        chunks = chunk_pages(pages)

        embeddings = self._embed_chunks(chunks)

        stored_count = upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
        )

        total_count = get_vector_store_count()

        document_id = None
        content_hash = None

        if chunks:
            document_id = chunks[0]["metadata"].get("document_id")
            content_hash = chunks[0]["metadata"].get("content_hash")

        return {
            "document": file_path.name,
            "document_id": document_id,
            "content_hash": content_hash,
            "deleted_existing_chunks": deleted_chunks,
            "pages_extracted": len(pages),
            "chunks_created": len(chunks),
            "embeddings_created": len(embeddings),
            "chunks_stored": stored_count,
            "total_chunks_in_vector_store": total_count,
        }

    def index_upload(
        self, content: bytes, source: str, document_id: str, collection: Collection
    ) -> None:
        """Index an uploaded PDF in the supplied collection."""
        pages = load_uploaded_pdf_pages(content, source, document_id)
        chunks = chunk_pages(pages)
        if not chunks:
            raise UnreadablePDFError("This PDF has no readable text.")

        embeddings = self._embed_chunks(chunks)
        upsert_chunks(chunks, embeddings, collection=collection)

    def _embed_chunks(self, chunks: List[Dict]) -> List[List[float]]:
        return self.embedding_service.embed_texts([chunk["content"] for chunk in chunks])
