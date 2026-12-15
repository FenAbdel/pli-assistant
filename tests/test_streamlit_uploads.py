from dataclasses import dataclass
from pathlib import Path

import pymupdf
import streamlit as st
from streamlit.testing.v1 import AppTest

from app import config
from app.generation.citation_formatter import build_sources
from app.indexing import embeddings, vector_store
from app.pipelines import rag_pipeline
from app.topic_store import TopicStore


@dataclass
class Upload:
    file_id: str
    name: str
    content: bytes

    def getvalue(self):
        return self.content


def make_pdf(text):
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), text)
        return pdf.tobytes()


def chat_titles(tab):
    return [button.label for button in tab.button if (button.key or "").startswith("select-")]


def test_saved_topics_share_documents_across_separate_chats(monkeypatch, tmp_path):
    embedded_texts = []
    answer_contexts = []
    answer_histories = []

    class FakeEmbeddings:
        def embed_texts(self, texts):
            embedded_texts.extend(texts)
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, query):
            return [1.0, 0.0]

    class FakeAnswerGenerator:
        def generate_answer(self, question, retrieved_chunks, chat_history):
            answer_contexts.append(retrieved_chunks)
            answer_histories.append(chat_history)
            sources = build_sources(retrieved_chunks)
            if question == "Summarize these PDFs":
                cited = next(
                    source for source in sources if source["source"] == "basics.pdf"
                )
                duplicate = {**cited, "rank": len(sources) + 1}
                return {
                    "answer": (
                        "Here is the summary.\n\n"
                        f"**Sources:** [Source {cited['rank']}], [Source {duplicate['rank']}]"
                    ),
                    "sources": [*sources, duplicate],
                }
            return {
                "answer": "See [Source 1].",
                "sources": sources,
            }

    def unexpected_persistent_index():
        raise AssertionError("The web app accessed the persistent index")

    monkeypatch.setattr(embeddings, "OpenAIEmbeddingService", FakeEmbeddings)
    monkeypatch.setattr(rag_pipeline, "AnswerGenerator", FakeAnswerGenerator)
    monkeypatch.setattr(vector_store, "get_collection", unexpected_persistent_index)
    monkeypatch.setattr(config, "TOPIC_DATA_DIR", tmp_path)
    uploads = []
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploads)

    app_path = Path(__file__).resolve().parents[1] / "app/ui/streamlit_app.py"
    first_tab = AppTest.from_file(str(app_path), default_timeout=20).run()
    first_tab.text_input[0].set_value("Research")
    first_tab.button(key="FormSubmitter:create-topic-Create topic").click().run()
    assert first_tab.chat_input[0].disabled
    assert any(caption.value == "Saved PDFs (0)" for caption in first_tab.get("caption"))

    first = Upload("first", "basics.pdf", make_pdf("First tab document"))
    second = Upload("second", "details.pdf", make_pdf("More first tab details"))
    broken = Upload("broken", "broken.pdf", b"unreadable")
    uploads = [first, second, broken]
    first_tab.run()
    assert not first_tab.exception
    assert not first_tab.chat_input[0].disabled
    assert any(expander.label == "Saved PDFs (2)" for expander in first_tab.expander)
    assert any("could not be opened" in status.value for status in first_tab.text)
    first_tab.chat_input[0].set_value("Summarize these PDFs").run()
    assert chat_titles(first_tab) == ["Summarize these PDFs"]
    assert len(answer_contexts) == 1
    assert {chunk["source"] for chunk in answer_contexts[-1]} == {
        "basics.pdf",
        "details.pdf",
    }
    assistant_reply = first_tab.chat_message[-1]
    assert [element.value for element in assistant_reply.markdown] == [
        "Here is the summary."
    ]
    assert [element.value for element in assistant_reply.get("caption")] == [
        "📄 basics.pdf · Page 1"
    ]
    assert embedded_texts == ["First tab document", "More first tab details"]

    uploads = []
    st.cache_resource.clear()
    second_tab = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert not second_tab.chat_input
    next(button for button in second_tab.button if button.label == "Research").click().run()
    assert second_tab.chat_message[-1].markdown[0].value == "Here is the summary."
    assert len(list((tmp_path / "pdfs").glob("*/*.pdf"))) == 2

    next(button for button in second_tab.button if button.label == "New chat").click().run()
    assert chat_titles(second_tab) == ["Summarize these PDFs", "Chat 2"]
    assert not second_tab.chat_message
    uploads = [Upload("reupload", first.name, first.content)]
    second_tab.run()
    assert len(embedded_texts) == 2
    second_tab.chat_input[0].set_value("What is in this topic?").run()
    assert {chunk["source"] for chunk in answer_contexts[-1]} == {"basics.pdf", "details.pdf"}
    assert answer_histories[-1] == []
    assert second_tab.chat_message[0].markdown[0].value == "What is in this topic?"
    assert chat_titles(second_tab) == ["Summarize these PDFs", "What is in this topic?"]

    uploads = []
    second_tab.button(key="dashboard").click().run()
    second_tab.text_input[0].set_value("Coursework")
    second_tab.button(key="FormSubmitter:create-topic-Create topic").click().run()
    assert second_tab.chat_input[0].disabled
    uploads = [Upload("other", "basics.pdf", make_pdf("Separate topic document"))]
    second_tab.run()
    second_tab.chat_input[0].set_value("Summarize the PDF").run()
    assert [chunk["content"] for chunk in answer_contexts[-1]] == ["Separate topic document"]

    uploads = []
    store = TopicStore(tmp_path)
    research_id = store.list_topics()[0]["id"]
    second_tab.button(key="dashboard").click().run()
    second_tab.button(key=f"open-{research_id}").click().run()
    assert second_tab.chat_message[0].markdown[0].value == "What is in this topic?"
    first_chat_id = store.list_chats(research_id)[0]["id"]
    second_tab.button(key=f"select-{first_chat_id}").click().run()
    assert second_tab.chat_message[0].markdown[0].value == "Summarize these PDFs"
    next(button for button in second_tab.button if button.label == "Remove").click().run()
    second_tab.chat_input[0].set_value("What PDF is left?").run()
    assert [chunk["source"] for chunk in answer_contexts[-1]] == ["details.pdf"]

    answer_count = len(answer_contexts)
    second_tab.button(key="delete-chat").click().run()
    assert store.load_messages(first_chat_id)
    second_tab.button(key="cancel-chat-deletion").click().run()
    assert second_tab.chat_message[0].markdown[0].value == "Summarize these PDFs"

    second_tab.button(key="delete-chat").click().run()
    second_tab.button(key="confirm-chat-deletion").click().run()
    assert store.load_messages(first_chat_id) == []
    assert chat_titles(second_tab) == ["What is in this topic?"]
    assert second_tab.chat_message[0].markdown[0].value == "What is in this topic?"
    assert [document["name"] for document in store.list_documents(research_id)] == ["details.pdf"]

    second_tab.button(key="delete-chat").click().run()
    second_tab.button(key="confirm-chat-deletion").click().run()
    assert store.list_chats(research_id) == []
    assert not second_tab.chat_input
    assert any(expander.label == "Saved PDFs (1)" for expander in second_tab.expander)
    assert len(store.list_chats(store.list_topics()[1]["id"])) == 1
    next(button for button in second_tab.button if button.label == "New chat").click().run()
    assert not second_tab.chat_input[0].disabled
    assert len(answer_contexts) == answer_count


def test_dashboard_delete_topic(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TOPIC_DATA_DIR", tmp_path)
    store = TopicStore(tmp_path)
    first, second = [store.create_topic(name) for name in ("Research", "Coursework")]

    def index(content, name, document_id, collection):
        collection.add(ids=[document_id], embeddings=[[1.0, 0.0]])

    for topic_id in (first, second):
        store.add_document(topic_id, "shared.pdf", b"identical", index)
        store.save_turn(store.list_chats(topic_id)[0]["id"], "Question", "Answer", [])
    chat_id = store.list_chats(first)[0]["id"]
    app_path = Path(__file__).resolve().parents[1] / "app/ui/streamlit_app.py"
    tab = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert tab.title[0].value == "Your topics"
    assert tab.button(key=f"open-{first}").label == "Research"
    tab.button(key=f"delete-{first}").click().run()
    tab.button(key="cancel-topic").click().run()
    assert len(store.list_topics()) == 2
    tab.button(key=f"delete-{first}").click().run()
    tab.button(key="confirm-topic").click().run()
    assert not tab.exception
    assert [row["id"] for row in store.list_topics()] == [second]
    assert not store.list_documents(first)
    assert not store.list_chats(first)
    assert not store.load_messages(chat_id)
    assert not (tmp_path / "pdfs" / first).exists()
    assert [item.name for item in store._chroma.list_collections()] == [f"topic-{second}"]
    assert store.collection(second).count() == 1
    assert len(store.load_messages(store.list_chats(second)[0]["id"])) == 2
    assert next((tmp_path / "pdfs" / second).glob("*.pdf")).read_bytes() == b"identical"

    empty = store.create_topic("Empty")
    tab.run()
    tab.button(key=f"delete-{empty}").click().run()
    tab.button(key="confirm-topic").click().run()
    assert not tab.error
    assert [row["id"] for row in store.list_topics()] == [second]
    tab.query_params["topic"] = empty
    tab.run()
    assert tab.warning[0].value == "This topic is no longer available."
    assert tab.title[0].value == "Your topics"
    assert not tab.chat_input
