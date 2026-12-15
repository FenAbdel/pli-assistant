import logging
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import TOPIC_DATA_DIR
from app.indexing.embeddings import OpenAIEmbeddingService
from app.ingestion.document_loader import UnreadablePDFError
from app.pipelines.indexing_pipeline import DocumentIndexingPipeline
from app.pipelines.rag_pipeline import RAGPipeline
from app.retrieval.retriever import TopicRetriever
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


def navigate(topic_id=None):
    st.session_state.pop("chat_pending_deletion", None)
    st.session_state.pop("pending-topic", None)
    if topic_id:
        st.query_params["topic"] = topic_id
    else:
        st.query_params.pop("topic", None)


def submit_topic(store):
    name = st.session_state["topic-name"].strip()
    if not name:
        st.session_state["topic-error"] = "Enter a topic name."
        return
    try:
        navigate(store.create_topic(name))
    except sqlite3.IntegrityError:
        st.session_state["topic-error"] = "That topic name is already in use."


def create_topic_form(store):
    with st.form("create-topic"):
        st.text_input("Topic name", placeholder="e.g. Website redesign", max_chars=80, key="topic-name")
        st.form_submit_button("Create topic", type="primary", on_click=submit_topic, args=(store,))
        if error := st.session_state.pop("topic-error", None):
            st.warning(error)


def delete_topic(store, topic_id):
    try:
        store.delete_topic(topic_id)
    except Exception:
        logger.exception("Could not finish deleting topic")
        st.session_state["delete-error"] = "Couldn’t finish deleting this topic. Please retry."
        return
    for key in ("pending-topic", f"selected-chat-{topic_id}", f"upload-revision-{topic_id}"):
        st.session_state.pop(key, None)
    st.session_state.get("upload_attempts", {}).pop(topic_id, None)


def confirm_delete_topic(store, topic):
    st.markdown("**Delete this topic?**")
    st.text(topic["name"])
    st.write("All chats, messages, PDFs and the search index will be permanently deleted.")
    cancel, confirm = st.columns([1, 2])
    cancel.button("Cancel", key="cancel-topic", on_click=st.session_state.pop, args=("pending-topic",))
    confirm.button(
        "Delete permanently", key="confirm-topic", type="primary",
        on_click=delete_topic, args=(store, topic["id"]),
    )


def plain_label(value):
    return re.sub(r"([\\\x60*_\[\]<>~$:|])", r"\\\1", value)


def dashboard(store, topics):
    st.markdown("### :green[:material/auto_stories:] Pli")
    if not topics:
        st.title("Your topics")
        st.write("Create your first topic to organize PDFs and ask questions with page references.")
        create_topic_form(store)
        return

    heading, action = st.columns([4, 1], vertical_alignment="center")
    heading.title("Your topics")
    with action.popover("New topic", icon=":material/add:", use_container_width=True):
        create_topic_form(store)

    if error := st.session_state.pop("delete-error", None):
        st.error(error)
    for index, topic in enumerate(topics):
        if index % 3 == 0:
            columns = st.columns(3)
        topic_id = topic["id"]
        with columns[index % 3].container(border=True, key=f"topic-card-{topic_id}"):
            if st.session_state.get("pending-topic") == topic_id:
                confirm_delete_topic(store, topic)
                continue
            folder, menu = st.columns([4, 1], vertical_alignment="center")
            folder.markdown("## :green[:material/folder_open:]")
            menu.button(
                "", icon=":material/delete:", key=f"delete-{topic_id}",
                help=f"Delete {plain_label(topic['name'])}",
                on_click=st.session_state.update, args=({"pending-topic": topic_id},),
            )
            st.button(plain_label(topic["name"]), key=f"open-{topic_id}", use_container_width=True,
                      on_click=navigate, args=(topic_id,))
            chats, pdfs = topic["chat_count"], topic["pdf_count"]
            st.caption(f"{chats} chat{'s' if chats != 1 else ''}  ·  {pdfs} PDF{'s' if pdfs != 1 else ''}")


def select_chat(store, topic_id):
    selection_key = f"selected-chat-{topic_id}"
    st.caption("CHATS")
    if st.button("New chat", icon=":material/add:", type="primary", use_container_width=True):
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

    selected = st.session_state.get(selection_key)
    if selected not in titles:
        selected = chats[0]["id"]
    with st.container(height=200 if len(chats) > 4 else None, border=False):
        for chat_id, title in titles.items():
            if st.button(
                plain_label(title), icon=":material/chat_bubble:", key=f"select-{chat_id}",
                type="primary" if selected == chat_id else "secondary", use_container_width=True,
            ) and selected != chat_id:
                st.session_state[selection_key] = chat_id
                st.rerun()
    return selected


def confirm_delete_chat(store, topic_id, chat_id, action):
    pending_key = "chat_pending_deletion"
    if action.button("Delete chat", key="delete-chat"):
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
        confirm.button(
            "Delete permanently", key="confirm-chat-deletion", type="primary",
            on_click=delete_chat, args=(store, topic_id, chat_id),
        )


def delete_chat(store, topic_id, chat_id):
    try:
        store.delete_chat(topic_id, chat_id)
    except sqlite3.Error:
        logger.exception("Could not delete a chat")
        st.error("Couldn’t delete this chat. Please try again.")
        return
    st.session_state.pop("chat_pending_deletion", None)


def show_documents(store, topic_id):
    revision_key = f"upload-revision-{topic_id}"
    revision = st.session_state.get(revision_key, 0)
    with st.popover("Upload PDFs", icon=":material/upload:", use_container_width=True):
        uploads = st.file_uploader(
            "Upload PDFs", type=["pdf"], accept_multiple_files=True,
            key=f"upload-{topic_id}-{revision}",
        )
    index_uploads(store, topic_id, uploads)
    documents = store.list_documents(topic_id)
    if not documents:
        st.caption("Saved PDFs (0)")
        return documents

    with st.expander(f"Saved PDFs ({len(documents)})", expanded=True):
        for document in documents:
            filename, action = st.columns([2, 1], vertical_alignment="center")
            filename.markdown(plain_label(document["name"]))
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
    st.set_page_config(page_title="Pli", page_icon=":material/auto_stories:", layout="wide")
    st.html(Path(__file__).with_name("style.html"))
    store = get_topic_store(TOPIC_DATA_DIR)
    topics = store.list_topics()
    topic_id = st.query_params.get("topic")
    topic = next((item for item in topics if item["id"] == topic_id), None)
    if topic is None:
        if topic_id:
            st.warning("This topic is no longer available.")
        dashboard(store, topics)
        return

    with st.sidebar:
        st.button("All topics", icon=":material/arrow_back:", key="dashboard", on_click=navigate)
        chat_id = select_chat(store, topic_id)
        st.divider()
        st.caption("DOCUMENTS")
        documents = show_documents(store, topic_id)

    with st.container(key="topic-header"):
        heading, action = st.columns([4, 1], vertical_alignment="center")
        heading.title(plain_label(topic["name"]), anchor=False)
        if chat_id:
            confirm_delete_chat(store, topic_id, chat_id, action)
    if chat_id is None:
        st.write("Select **New chat** in the sidebar to start a conversation.")
        return
    show_chat(store, topic_id, chat_id, documents)


def show_chat(store, topic_id, chat_id, documents):
    messages = store.load_messages(chat_id)
    if not messages:
        with st.container(key="welcome"):
            st.markdown("## :green[:material/auto_stories:] Ask your PDFs")
            if documents:
                st.write("Ask about the main points, compare documents, or find a specific detail.")
            else:
                st.write("Open the sidebar and choose **Upload PDFs** to add your first document.")
    for message in messages:
        display_message(message)

    question = st.chat_input(
        "Ask a question about this topic" if documents else "Upload a PDF to start",
        disabled=not documents, key=f"question-{chat_id}",
    )
    if not question or not documents or not question.strip():
        return

    user_message = {"role": "user", "content": question.strip()}
    display_message(user_message)

    try:
        with st.spinner("Looking through your PDFs…"):
            embeddings = get_embedding_service()
            retriever = TopicRetriever(
                embedding_service=embeddings,
                collection=store.collection(topic_id),
                document_ids=[document["id"] for document in documents],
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
