# Portfolio case study

## RAG Document Assistant

I built a local assistant for asking questions across PDFs. Users organize documents by topic, open separate chats about the same material, and see the source filename and page underneath each answer. The Streamlit app saves topics and conversations so users can return to them later.

### Engineering decisions

- **One index per topic.** All chats in a topic use the same persistent Chroma collection. Starting a conversation uses the existing index, and identical uploads within a topic skip embedding.
- **Page metadata throughout the pipeline.** Each retrieved passage carries its original filename and page number. The chat uses that metadata to display citations and merges duplicates from the same page.
- **Local persistence and controlled API use.** SQLite stores messages and citations. Files and vectors are saved on disk. A typical web question runs one retrieval query and passes selected passages with recent chat context to the model.
- **Testable boundaries.** The Streamlit integration test uses temporary storage and simulated OpenAI calls to check persistence, topic isolation, and chat management. The CLI provides a separate workflow for inspecting retrieved context.

The current version is a single-user app for PDFs with selectable text. The next evaluation milestone is to test how often retrieval finds the right page across competing documents.

## Résumé copy

**English**

- Built a Python RAG assistant for querying PDFs by topic, with persistent multi-chat history and page-level citations in Streamlit.
- Implemented page-aware ingestion, semantic retrieval with OpenAI embeddings and Chroma, and content-based deduplication to avoid embedding the same PDF twice within a topic.

**Français**

- Développé un assistant documentaire RAG en Python et Streamlit pour interroger des PDF par thème, conserver plusieurs conversations et citer les pages sources.
- Conçu un pipeline d’extraction et de recherche sémantique avec OpenAI et Chroma. L’index est partagé entre les conversations d’un même thème et la déduplication évite de recalculer les embeddings d’un PDF déjà importé.

## 60-second demo outline

| Time | Show | Say |
| --- | --- | --- |
| 0–12 s | Create or open the **Website redesign** topic and show the two sample PDFs. | “I can keep the documents for one project together and ask questions about them.” |
| 12–32 s | Ask when the pilot review is and what to bring. Point to the PDF and page captions. | “The answer cites the brief for the date and the checklist for what to bring.” |
| 32–47 s | Open a second chat and ask what's in scope. | “A new chat has its own conversation and uses the PDFs I already uploaded.” |
| 47–60 s | Switch back to the first chat and show the saved answer. | “The topic, its PDFs, and both conversations are saved locally.” |
