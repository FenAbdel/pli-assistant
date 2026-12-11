# RAG Document Assistant

Create a topic, add PDFs, and ask questions with page-level citations. Start a new chat whenever you want a separate conversation about the same documents.

![Streamlit app showing the Website redesign topic, two saved PDFs, and an answer with page citations](docs/media/app-demo.jpg)

*The running app with a fictional project and a sample conversation.*

## What you can do

- **Organize PDFs by topic.** Upload several files at once. Each topic searches its own documents.
- **Keep separate conversations.** Open, resume, or delete chats independently. Chat titles come from the first question.
- **Check the answer against the PDF.** Source captions show the filename and page number under the answer.
- **Pick up where you left off.** Topics, original PDFs, indexes, and chat history are saved locally. Opening a new chat or uploading the same file again within a topic reuses its index.

## Run locally

Use Python 3.11 for the setup below and have an OpenAI API key ready. From the project folder in PowerShell, create an environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `OPENAI_API_KEY` in `.env`, then launch Streamlit.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/ui/streamlit_app.py --server.address 127.0.0.1
```

Open the local URL in the terminal output. Choose **New topic**, upload a text-based PDF, and ask a question once it appears under **Saved PDFs**.

## How it works

The app extracts text page by page with PyMuPDF, splits it into chunks, and indexes OpenAI embeddings in Chroma. For each question, it searches the current topic and sends selected passages and recent conversation context to OpenAI. SQLite stores the topics, document records, chats, and citations. Original PDFs, SQLite, and Chroma data live under `data/topics/`.

This version is designed for one local user and PDFs with selectable text. OpenAI API usage applies to indexing and answering. Web chats use one retrieval query per turn. Creating a topic, opening a chat, and viewing saved history require no model calls.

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

Run the automated checks with `.\.venv\Scripts\python.exe -m pytest`. The suite uses simulated OpenAI calls.
