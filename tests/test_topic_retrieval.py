import pytest

from app.generation.prompt_builder import build_rag_prompt
from app.retrieval.retriever import TopicRetriever
from app.topic_store import TopicStore


def add_passages(collection, doc, texts):
    ids = [f"{doc}_p1_c{i}" for i in range(1, len(texts) + 1)]
    collection.add(
        ids=ids[::-1],
        documents=texts[::-1],
        embeddings=[[1.0, 0.0]] * len(ids),
        metadatas=[
            dict(document_id=doc, source=f"{doc}.pdf", page=1, chunk_id=key)
            for key in reversed(ids)
        ],
    )


def test_short_topic_includes_all_employers_in_reading_order(tmp_path):
    collection = TopicStore(tmp_path).collection("example")
    add_passages(collection, "removed", ["Excluded"] * 70)
    employers = ["Northwind", "Contoso", "Fabrikam", "Tailspin"]
    texts = ["Profil", "Compétences", "Projets", "Expériences professionnelles"]
    for year, company in enumerate(employers, 2020):
        texts.extend([f"Analyste {year}", company])
    add_passages(collection, "cv", texts)
    add_passages(collection, "other", ["Another version"])
    # No embedding service is necessary when every eligible passage fits.
    retriever = TopicRetriever(object(), collection, ["cv", "other"])
    question = "Which companies did I work for?"
    chunks = retriever.retrieve(question)
    assert [chunk["content"] for chunk in chunks] == texts + ["Another version"]
    assert [chunk["rank"] for chunk in chunks] == list(range(1, len(chunks) + 1))
    prompt = build_rag_prompt(question, chunks)
    assert all(company in prompt for company in employers)
    assert "Excluded" not in prompt
    assert len(retriever.retrieve(question, source_filter="cv.pdf")) == len(texts)
    assert retriever.retrieve(question, source_filter="removed.pdf") == []


@pytest.mark.parametrize("count,size", [(65, 20), (42, 800)])
def test_large_topic_uses_filtered_similarity_search(tmp_path, count, size):
    class Embeddings:
        def embed_query(self, query):
            assert query == "What changed?"
            return [1.0, 0.0]

    collection = TopicStore(tmp_path).collection("large")
    add_passages(collection, "report", ["x" * size] * count)
    add_passages(collection, "removed", ["Excluded"])
    retriever = TopicRetriever(Embeddings(), collection, ["report"])
    chunks = retriever.retrieve("What changed?")
    assert len(chunks) == min(count, retriever.top_k)
    assert all(chunk["document_id"] == "report" and chunk["distance"] is not None
               for chunk in chunks)
