# Pli architecture

The web app gives each topic a persistent document index. Chats within that topic share the index and keep their own messages. This lets users ask about the same files from several conversations after closing and reopening the app.

## From PDF to cited answer

```mermaid
flowchart TD
    PDF[Upload PDF] --> Extract[Extract text by page]
    Extract --> Chunk[Split into chunks]
    Chunk --> Embed[Embed chunks]
    Embed --> Index[(Topic index in Chroma)]
    Question[Ask in a chat] --> Search[Read short topics in full or search larger topics by similarity]
    Index --> Search
    Search --> Prompt[Build prompt with selected passages]
    History[Recent messages from this chat] --> Prompt
    Prompt --> Answer[Generate answer with page references]
    Answer --> Save[(Save messages and citations in SQLite)]
```

### Indexing

1. The topic store hashes the original file bytes with SHA-256. An identical upload within the same topic reuses the saved document record.
2. PyMuPDF preserves page numbers during text extraction. The chunker attaches the document ID, filename, page number, and chunk ID to every passage.
3. The indexing pipeline batches embedding requests and writes to the topic's Chroma collection. The topic store also saves the original PDF and its SQLite record.
4. Retrieval filters against the topic's saved document IDs. Removing a PDF removes it from future searches. The citations saved with earlier messages remain part of the chat history.

### Answering

1. The pipeline builds a single retrieval query from the question and recent messages in the selected chat.
2. The web app reads up to 65 eligible passages from Chroma. If at most 64 passages total at most 32,000 characters, it uses them all in document, page and chunk order without embedding the question. Otherwise it embeds the query and requests the closest passages using the larger of 12 and `DEFAULT_TOP_K`. The prompt asks the model to combine evidence across passages and cite only the sources it used.
3. The web app maps citation labels back to filenames and page numbers and shows repeated references to the same page once. It saves the conversation and source metadata so the answer can be reopened later.

## Storage

| Location | Contents |
| --- | --- |
| `data/topics/topics.sqlite3` | Topic names, document records, chats, messages, and citation metadata |
| `data/topics/pdfs/` | Original PDFs, organized by topic ID and saved by content hash |
| `data/topics/index/` | Persistent Chroma database with a collection per topic |
| `data/vector_store/` | Persistent index used by the CLI and live retrieval evaluation |

The app reads saved history locally. OpenAI receives extracted text for embeddings and selected passages with recent chat context for answer generation. The web interface uses single-query retrieval. The CLI also offers multi-query retrieval, which makes an extra rewrite call and embeds the additional queries.

## Code map

| Area | Entry point |
| --- | --- |
| Streamlit navigation, file upload, and chat | [`app/ui/streamlit_app.py`](../app/ui/streamlit_app.py) |
| Topic, document, and chat storage | [`app/topic_store.py`](../app/topic_store.py) |
| PDF extraction and indexing | [`app/pipelines/indexing_pipeline.py`](../app/pipelines/indexing_pipeline.py) |
| Retrieval and answer orchestration | [`app/pipelines/rag_pipeline.py`](../app/pipelines/rag_pipeline.py) |
| Command-line interface | [`run.py`](../run.py) |

See [evaluation](evaluation.md) for what the tests and retrieval score cover.
