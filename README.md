# Pli

**Organize PDFs by topic, ask questions across files, and check answers against the cited pages.**

![Pli compares the launch dates in two PDFs and cites a checklist for the follow-up question](docs/media/cited-chat.jpg)

*The Website redesign chat shows how a follow-up question draws on a third PDF. All screenshots show the running app with fictional documents and scripted answers.*

Pli is a single-user Streamlit app. It saves your workspace locally and uses the OpenAI API to index documents and answer questions. It works with PDFs that contain selectable text. Image-only scans need OCR before upload.

## Product tour

Select any screenshot to view it at full size.

| Browse your topics | Create a topic |
| --- | --- |
| [![Dashboard with six topics and their chat and PDF counts](docs/media/topics.jpg)](docs/media/topics.jpg) | [![New topic form with Customer interviews entered as the name](docs/media/create-topic.jpg)](docs/media/create-topic.jpg) |
| **Upload PDFs** | **Start a new chat** |
| [![PDF upload panel with drag and drop and Browse files options](docs/media/upload.jpg)](docs/media/upload.jpg) | [![Empty chat with two previous conversations and three shared PDFs in the sidebar](docs/media/workspace.jpg)](docs/media/workspace.jpg) |

<details>
<summary>See the same conversation on a phone</summary>

The sidebar collapses on narrow screens. Use the arrow at the top left to switch chats or manage PDFs.

<img src="docs/media/mobile-chat.jpg" width="320" alt="Phone layout showing the launch conversation, three citations, and the message box">

</details>

## From dashboard to answer

1. **Choose a topic.** The **Your topics** dashboard shows each topic’s chat and PDF counts. Enter a name to create your first topic, or select **New topic** to add another. Each topic has its own local URL that you can bookmark.
2. **Add documents.** Open **Upload PDFs** in the topic sidebar and select one or more files. Once they appear under **Saved PDFs**, every chat in the topic can use them. Uploading an identical file again in the same topic reuses its index.
3. **Ask a question.** The message box stays at the bottom of the conversation. On a small screen, use the arrow in the upper left to show or hide the sidebar. Check the filename and page number beneath a cited answer to verify it in the original PDF.
4. **Start another conversation.** Select **New chat** for a fresh history with the same documents. The first question becomes the chat title. Choose a previous chat to resume it, or **All topics** to return to the dashboard.

For example, upload several versions of a CV to one topic and ask *“Which companies did I work for? List each employer once, include the dates, and flag any differences between versions.”* You can ask in English even when the documents are in French.

### Managing saved content

| Action | What changes |
| --- | --- |
| **Remove** beside a saved PDF | Removes the file from future searches in that topic. Earlier messages and citations remain. |
| **Delete chat** | After confirmation, deletes that conversation and its messages. Other chats and shared PDFs remain. |
| Trash icon on a topic card | **Delete permanently** removes that topic’s chats, messages, PDFs, and search index. This cannot be undone. |

<details>
<summary>See the topic deletion confirmation</summary>

![The Market research card displays a deletion warning with Cancel and Delete permanently buttons](docs/media/delete-topic.jpg)

</details>

## Run locally

Use Python 3.11 and an OpenAI API key. To clone the project in PowerShell, run the following commands. Skip this step if you already have the project open.

```powershell
git clone https://github.com/FenAbdel/pli-assistant.git
cd pli-assistant
```

From the project folder, create a virtual environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `OPENAI_API_KEY` in `.env`, then launch Streamlit.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/ui/streamlit_app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. If you’re upgrading, restart the app and open an existing topic. The new retrieval logic works with previously indexed PDFs.

## How it works

PyMuPDF extracts text page by page. Pli splits the text into overlapping passages, generates embeddings with OpenAI, and stores them in Chroma. Each passage retains its filename and page number.

For each question, the web app chooses how much evidence to send to the model based on the **whole topic**.

| Indexed text in the topic | How Pli selects evidence |
| --- | --- |
| At most 64 passages **and** at most 32,000 characters | Sends every passage in document and page order. This helps with lists and comparisons where details are scattered across files. |
| Either limit exceeded | Embeds the question with recent conversation context and retrieves the closest passages. It requests 12 by default, or more if `DEFAULT_TOP_K` is higher. |

The prompt asks the model to combine repeated entries, flag conflicting details, and explain what it could verify when evidence is incomplete. Similarity search can miss relevant passages in large topics. For a more focused comparison, group just the files you want to compare in a separate topic.

### Storage, privacy, and cost

Original PDFs, SQLite records, and the Chroma index live under `data/topics/`. **Document text leaves your computer** when Pli requests embeddings or answers from OpenAI. Answer requests include the selected passages, your question, and recent messages from the active chat. For small topics, this can include the entire indexed text of every PDF.

Indexing and answering incur API usage. Sending more passages can increase input costs. Browsing topics and reading saved chats require no model calls.

<details>
<summary>Command-line workflow</summary>

The CLI uses a separate persistent index. Put a PDF in `data/raw/`. The `index` command picks the first PDF it finds.

```powershell
.\.venv\Scripts\python.exe run.py index
.\.venv\Scripts\python.exe run.py documents
.\.venv\Scripts\python.exe run.py ask "What are the main findings?" --show-context
.\.venv\Scripts\python.exe run.py chat
```

Use `run.py --help` to see the available commands. For source filtering and optional multi-query retrieval, see `run.py ask --help`.

</details>

## Project notes

| Read | What's inside |
| --- | --- |
| [Architecture](docs/architecture.md) | The indexing and answering paths, storage layout, and topic boundaries |
| [Evaluation](docs/evaluation.md) | Offline tests, the live retrieval smoke test, and how to interpret it |
| [Portfolio case study](docs/portfolio.md) | Engineering decisions, résumé copy, and a short demo outline |

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The offline suite uses temporary data and simulated OpenAI calls. It checks topic isolation and deletion, chat history, citations, and both retrieval paths. The CV regression test checks that all expected employers reach the prompt. It does not evaluate a live model’s final answer.
