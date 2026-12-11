import logging
import re
import sqlite3
import sys
from collections import Counter
from functools import partial
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import TOPIC_DATA_DIR
from app.indexing.embeddings import OpenAIEmbeddingService
from app.indexing.vector_store import query_similar_chunks
from app.ingestion.document_loader import UnreadablePDFError
from app.pipelines.indexing_pipeline import DocumentIndexingPipeline
from app.pipelines.rag_pipeline import RAGPipeline
from app.retrieval.retriever import DocumentRetriever
from app.topic_store import TopicStore


logger = logging.getLogger(__name__)

SOURCE_REFERENCE = r"\[Source (\d+)\]"
SOURCE_FOOTER = re.compile(
    rf"(?:\A|\n)[ \t]*\*{{0,2}}Sources\*{{0,2}}:\*{{0,2}}[ \t]*"
    rf"(?P<references>{SOURCE_REFERENCE}(?:[ \t]*,[ \t]*{SOURCE_REFERENCE})*)\.?\s*\Z",
    re.IGNORECASE,
)


@st.cache_resource
def get_topic_store(directory: Path) -> TopicStore:
    return TopicStore(directory)


@st.cache_resource
def get_embedding_service() -> OpenAIEmbeddingService:
    return OpenAIEmbeddingService()


def index_topic_pdf(content, filename, document_id, collection):
    pipeline = DocumentIndexingPipeline(get_embedding_service())
    pipeline.index_upload(content, filename, document_id, collection)


def index_uploads(store, topic_id, uploads):
    attempts_by_topic = st.session_state.setdefault("upload_attempts", {})
    attempts = attempts_by_topic.setdefault(topic_id, {})
    for upload_id in attempts.keys() - {upload.file_id for upload in uploads}:
        del attempts[upload_id]
    for upload in uploads:
        upload_id = upload.file_id
        if upload_id not in attempts:
            status = st.empty()
            status.text(f"{upload.name} · Reading…")
            try:
                added = store.add_document(
                    topic_id, upload.name, upload.getvalue(), index_topic_pdf
                )
            except UnreadablePDFError as error:
                attempts[upload_id] = str(error)
            except Exception:
                logger.exception("Could not index an uploaded PDF")
                attempts[upload_id] = (
                    "Couldn’t prepare this PDF. Remove it and upload it again to retry."
                )
            else:
                attempts[upload_id] = None if added else "Already in this topic."
            status.empty()
        if message := attempts[upload_id]:
            st.text(f"{upload.name} · {message}")


def select_topic(store):
    topics = store.list_topics()
    with st.expander("New topic", expanded=not topics):
        with st.form("create-topic", clear_on_submit=True):
            name = st.text_input("Topic name", max_chars=80).strip()
            if st.form_submit_button("Create topic", type="primary"):
                if not name:
                    st.warning("Enter a topic name.")
                else:
                    try:
                        st.session_state["active_topic"] = store.create_topic(name)
                    except sqlite3.IntegrityError:
                        st.warning("That topic name is already in use.")
                    topics = store.list_topics()

    if not topics:
        return None

    names = {topic["id"]: topic["name"] for topic in topics}
    topic_id = st.selectbox("Topic", list(names), format_func=names.get, key="active_topic")
    return topic_id, names[topic_id]


def select_chat(store, topic_id):
    selection_key = f"selected-chat-{topic_id}"
    widget_key = f"chat-{topic_id}"
    menu, action = st.columns([3, 2], vertical_alignment="bottom")
    if action.button("New chat", type="primary", use_container_width=True):
        st.session_state[selection_key] = store.create_chat(topic_id)

    chats = store.list_chats(topic_id)
    if not chats:
        st.session_state.pop("chat_pending_deletion", None)
        return None

    titles = {}
    for chat in chats:
        title = " ".join((chat["first_question"] or chat["title"]).split())
        titles[chat["id"]] = f"{title[:39].rstrip()}…" if len(title) > 40 else title

    title_counts = Counter(titles.values())
    for chat in chats:
        chat_id = chat["id"]
        if title_counts[titles[chat_id]] > 1:
            titles[chat_id] = f"{titles[chat_id]} · {chat['title']}"

    def remember_selection():
        st.session_state[selection_key] = st.session_state[widget_key]

    selected_id = st.session_state.get(selection_key)
    st.session_state[widget_key] = selected_id if selected_id in titles else chats[0]["id"]
    chat_id = menu.selectbox(
        "Chat",
        list(titles),
        index=None,
        format_func=titles.get,
        key=widget_key,
        on_change=remember_selection,
    )
    confirm_delete_chat(store, topic_id, chat_id)
    return chat_id, titles[chat_id]


def confirm_delete_chat(store, topic_id, chat_id):
    pending_key = "chat_pending_deletion"
    if st.button("Delete chat", key="delete-chat"):
        st.session_state[pending_key] = chat_id
    elif st.session_state.get(pending_key) != chat_id:
        st.session_state.pop(pending_key, None)
        return

    with st.container(border=True):
        st.write("Delete this chat and all its messages?")
        cancel, confirm = st.columns([1, 2])
        if cancel.button("Cancel", key="cancel-chat-deletion"):
            del st.session_state[pending_key]
            st.rerun()
        if confirm.button("Delete permanently", key="confirm-chat-deletion", type="primary"):
            try:
                store.delete_chat(topic_id, chat_id)
            except sqlite3.Error:
                logger.exception("Could not delete a chat")
                st.error("Couldn’t delete this chat. Please try again.")
                return
            del st.session_state[pending_key]
            st.rerun()


def show_documents(store, topic_id):
    revision_key = f"upload-revision-{topic_id}"
    revision = st.session_state.get(revision_key, 0)
    uploads = st.file_uploader(
        "Upload PDFs", type=["pdf"], accept_multiple_files=True,
        key=f"upload-{topic_id}-{revision}",
    )
    index_uploads(store, topic_id, uploads)
    documents = store.list_documents(topic_id)
    if not documents:
        st.caption("Saved PDFs (0)")
        return documents

    with st.expander(f"Saved PDFs ({len(documents)})"):
        for document in documents:
            filename, action = st.columns([3, 2], vertical_alignment="center")
            filename.text(document["name"])
            if action.button("Remove", key=f"remove-{topic_id}-{document['id']}"):
                try:
                    store.remove_document(topic_id, document["id"])
                except Exception:
                    logger.exception("Could not finish removing a PDF")
                    st.error("Couldn’t finish removing this PDF from local storage.")
                    return store.list_documents(topic_id)
                st.session_state[revision_key] = revision + 1
                st.rerun()
    return documents


def display_message(message):
    content = message["content"]
    sources = message.get("sources", [])

    if message["role"] == "assistant":
        footer = SOURCE_FOOTER.search(content)
        if footer:
            cited_ranks = {
                int(rank)
                for rank in re.findall(
                    SOURCE_REFERENCE, footer["references"], flags=re.IGNORECASE
                )
            }
            sources = [source for source in sources if source["rank"] in cited_ranks]
            content = content[:footer.start()].rstrip()

    avatar = ":material/auto_stories:" if message["role"] == "assistant" else ":material/person:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(content)
        pages = dict.fromkeys((source["source"], source["page"]) for source in sources)
        for filename, page in pages:
            filename = re.sub(r"([\\`*_\[\]<>])", r"\\\1", filename)
            st.caption(f"📄 {filename} · Page {page}")


def main():
    st.set_page_config(page_title="Pli", page_icon=":material/auto_stories:")
    store = get_topic_store(TOPIC_DATA_DIR)
    with st.sidebar:
        st.markdown("## :material/auto_stories: Pli")
        selection = select_topic(store)
        if selection:
            topic_id, topic_name = selection
            chat = select_chat(store, topic_id)
            st.divider()
            documents = show_documents(store, topic_id)

    if selection is None:
        st.title("Ask your PDFs")
        st.write("Create a topic, add your PDFs, and ask a question with page references.")
        return

    st.title(topic_name)
    if chat is None:
        st.write("Select **New chat** to start a conversation in this topic.")
        return

    chat_id, chat_title = chat
    st.caption(chat_title)
    messages = store.load_messages(chat_id)
    for message in messages:
        display_message(message)

    question = st.chat_input(
        "Ask a question about this topic" if documents else "Upload a PDF to start",
        disabled=not documents,
    )
    if not question or not documents or not question.strip():
        return

    user_message = {"role": "user", "content": question.strip()}
    display_message(user_message)

    try:
        with st.spinner("Looking through your PDFs…"):
            embeddings = get_embedding_service()
            retriever = DocumentRetriever(
                embedding_service=embeddings,
                query_chunks=partial(
                    query_similar_chunks,
                    collection=store.collection(topic_id),
                    document_ids=[document["id"] for document in documents],
                ),
            )
            result = RAGPipeline(
                embedding_service=embeddings, retriever=retriever
            ).answer_question(question=user_message["content"], chat_history=messages)
        store.save_turn(chat_id, user_message["content"], result["answer"], result["sources"])
    except Exception:
        logger.exception("Could not answer a question about the uploaded PDFs")
        st.error("Couldn’t answer that question. Please try again.")
        return

    if not messages:
        st.rerun()

    assistant_message = {
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    }
    display_message(assistant_message)


if __name__ == "__main__":
    main()
