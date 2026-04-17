# RAG-Based Document Chatbot

An intelligent document question-answering system built with Retrieval-Augmented Generation. Upload PDF or DOCX files, convert them into searchable chunks, retrieve the most relevant context with FAISS, and generate grounded answers through LangChain.

## Features

- PDF and DOCX ingestion
- Text cleaning and metadata tracking
- Recursive text chunking
- Semantic search with FAISS
- OpenAI embeddings and chat models through LangChain
- Local sentence-transformer embeddings as a no-key fallback
- Streamlit chat interface for real-time document querying
- Source snippets for answer traceability

## Project Structure

```text
rag_document_chatbot/
|-- app.py
|-- rag_pipeline.py
|-- requirements.txt
|-- .env.example
`-- README.md
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r rag_document_chatbot\requirements.txt
```

Optional, for LLM-generated answers:

```powershell
Copy-Item rag_document_chatbot\.env.example rag_document_chatbot\.env
```

Then add your `OPENAI_API_KEY` to `rag_document_chatbot\.env`.

## Run

```powershell
streamlit run rag_document_chatbot\app.py
```

## How It Works

1. Uploaded documents are parsed with `pypdf` or `python-docx`.
2. Extracted text is split into overlapping chunks.
3. Chunks are embedded and stored in a FAISS vector index.
4. A user question is embedded and used to retrieve relevant chunks.
5. LangChain sends the retrieved context to the chat model for a grounded answer.
6. If no API key is available, the app returns an extractive answer from the best retrieved passages.

## Notes

- Use OpenAI mode for the strongest answers.
- Use local mode when you want to test retrieval without an API key.
- Uploaded files are processed in memory and are not saved by default.
