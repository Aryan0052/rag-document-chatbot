# RAG-Based Document Chatbot

An intelligent document question-answering system built with Retrieval-Augmented Generation. The app ingests PDF and DOCX files, chunks document text, stores embeddings in FAISS, retrieves relevant context, and answers user questions with citations.

## Highlights

- PDF and DOCX ingestion
- Paragraph, heading, page, and table-aware metadata
- Configurable chunk size and overlap
- FAISS semantic vector search
- Hybrid semantic + keyword reranking
- Persistent FAISS index saved to `vector_store/`
- OpenAI answer mode through LangChain
- Ollama answer mode for local LLMs
- Extractive no-API fallback
- Conversation memory for follow-up questions
- Source citations with previews
- Markdown and text chat export
- Streamlit interface with index controls
- Docker and Render deployment files
- Unit tests for core RAG utilities
- Resume/document comparison mode
- Job-description matching and candidate scoring
- Document insight dashboard with skills, contacts, projects, and summaries
- SQLite-backed saved chat history when local disk permissions allow it
- Downloadable document intelligence report

## Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- OpenAI embeddings and chat models
- Sentence Transformers
- Ollama support
- PyPDF
- python-docx
- Pytest

## Project Structure

```text
rag_document_chatbot/
|-- app.py
|-- app_full.py
|-- rag_core.py
|-- rag_pipeline.py
|-- requirements.txt
|-- Dockerfile
|-- render.yaml
|-- .env.example
|-- .streamlit/
|   `-- config.toml
|-- tests/
|   `-- test_rag_core.py
`-- README_UPGRADED.md
```

`app_full.py` is the upgraded application. `rag_core.py` contains the production RAG logic. The older `app.py` and `rag_pipeline.py` are kept only because Windows/OneDrive had them locked during editing.

## Architecture

```text
Documents
  -> PDF/DOCX loaders
  -> text normalization
  -> chunking
  -> embeddings
  -> FAISS vector store
  -> semantic retrieval
  -> keyword reranking
  -> context assembly
  -> OpenAI/Ollama/extractive answer
  -> cited response in Streamlit
```

## Setup

From the project folder:

```powershell
cd "C:\Users\Aryan\OneDrive\Desktop\rag_document_chatbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional OpenAI setup:

```powershell
Copy-Item .env.example .env
```

Then add your key:

```text
OPENAI_API_KEY=your_openai_api_key_here
```

Optional Ollama setup:

```powershell
ollama pull llama3.1
```

## Run

```powershell
streamlit run app_full.py
```

Then open:

```text
http://localhost:8501
```

## Usage

1. Upload one or more PDF/DOCX files.
2. Choose an embedding provider.
3. Adjust chunk size and overlap if needed.
4. Click `Build`.
5. Ask questions in the chat box.
6. Expand `Sources` to inspect supporting passages.
7. Export the conversation as Markdown or text.

## Advanced Tabs

`Chat` is the normal RAG assistant with source citations.

`Insights` extracts document-level signals such as skills, contact details, project-like lines, word counts, and summaries.

`Compare` compares multiple uploaded documents and highlights shared and unique skills.

`JD Match` lets you paste a job description and ranks uploaded resumes/documents by match score, matched skills, missing skills, and recommendation.

`History` lists saved chat sessions. On some OneDrive-backed Windows folders, SQLite writes may be blocked; the app handles that gracefully.

The sidebar also includes a downloadable `document_intelligence_report.md` once documents are indexed.

## Retrieval Modes

`Extractive` answers work without an API key and return the most relevant sentences from retrieved chunks.

`OpenAI` answers use retrieved document context with an OpenAI chat model.

`Ollama` answers use a local model served by Ollama.

## Persistent FAISS Index

When you build a knowledge base, the app saves:

```text
vector_store/
|-- index.faiss
|-- index.pkl
`-- metadata.json
```

Use `Load Saved` to restore the index in a later session.

## Test

```powershell
pytest
```

## Deploy

Docker:

```powershell
docker build -t rag-document-chatbot .
docker run -p 8501:8501 --env-file .env rag-document-chatbot
```

Render can use the included `render.yaml`. Add `OPENAI_API_KEY` as a private environment variable in the Render dashboard.

## Resume Description

Developed a RAG-based document chatbot for PDF/DOCX question answering using LangChain, FAISS, Streamlit, and LLM integrations. Implemented document ingestion, text chunking, persistent vector indexing, hybrid semantic retrieval, source citations, conversation memory, and exportable chat sessions with OpenAI, Ollama, and extractive fallback answer modes.

## Future Scope

- Add OCR for scanned PDFs.
- Add user authentication.
- Add database-backed document history.
- Add cross-encoder reranking for larger document sets.
- Add evaluation metrics for retrieval quality and answer grounding.
