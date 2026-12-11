# Pli evaluation

## Offline checks

From the repository root, use the Python environment created in the [README setup](../README.md#run-locally).

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests cover page and chunk metadata, conversation memory, prompt construction, citation formatting, and merging results across queries. The Streamlit integration test uses synthetic PDFs, a temporary SQLite and Chroma workspace, and simulated OpenAI calls.

The integration checks include reopening a saved chat, starting a separate conversation on the same index, skipping embeddings for duplicate uploads, isolating topics, and confirming or canceling chat deletion. It also checks that repeated citations to one page appear once.

## Live retrieval smoke test

The [evaluation fixtures](../evaluation/evaluation_questions.json) name the PDF each question expects. Use PDFs you can index, and update the fixture filenames to match. The script searches the CLI index. Place a fixture PDF in `data/raw/` and index it with the [CLI workflow](../README.md#how-it-works). Repeat for other fixture PDFs as needed, making the file to index the first PDF in that folder.

```powershell
.\.venv\Scripts\python.exe -m evaluation.run_retrieval_eval
.\.venv\Scripts\python.exe -m evaluation.run_retrieval_eval --multi-query
```

The script calls the answer pipeline, so it can incur OpenAI embedding and generation charges. Multi-query mode also generates alternative search queries.

## Reading the score

A question passes when its expected filename appears among the retrieved sources. The bundled examples all filter to the same expected PDF, so an unrelated passage from that file can pass. The fixture field `expected_keywords` is currently informational. The report measures source presence and leaves passage relevance, ranking, answer accuracy, and citation correctness unscored.

For a stronger evaluation, collect questions across several PDFs and annotate their expected pages. Run the searches without a filename filter and report page recall at a fixed retrieval depth. Score answer and citation accuracy separately on a small set reviewed by hand.
