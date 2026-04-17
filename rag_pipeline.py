from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from docx import Document as DocxDocument
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv(Path(__file__).resolve().parent / ".env")


SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


@dataclass(frozen=True)
class DocumentStats:
    file_count: int
    page_count: int
    chunk_count: int


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def save_upload_to_temp(uploaded_file: BinaryIO, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


def load_uploaded_documents(uploaded_files: list[BinaryIO]) -> list[Document]:
    documents: list[Document] = []

    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name
        suffix = Path(file_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"{file_name} is not supported. Upload PDF or DOCX files.")

        temp_path = save_upload_to_temp(uploaded_file, suffix)
        try:
            loaded_docs = load_pdf(temp_path) if suffix == ".pdf" else load_docx(temp_path)
            for index, doc in enumerate(loaded_docs, start=1):
                doc.metadata["source"] = file_name
                doc.metadata["page"] = doc.metadata.get("page", index)
            documents.extend(loaded_docs)
        finally:
            temp_path.unlink(missing_ok=True)

    return [doc for doc in documents if doc.page_content.strip()]


def load_pdf(path: Path) -> list[Document]:
    return PyPDFLoader(str(path)).load()


def load_docx(path: Path) -> list[Document]:
    docx = DocxDocument(path)
    paragraphs = [paragraph.text.strip() for paragraph in docx.paragraphs if paragraph.text.strip()]

    for table in docx.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))

    text = "\n".join(paragraphs)
    return [Document(page_content=text, metadata={"page": 1})] if text else []


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk"] = index
    return chunks


def build_embeddings(provider: str):
    if provider == "OpenAI":
        if not has_openai_key():
            raise ValueError("OpenAI mode requires OPENAI_API_KEY.")
        return OpenAIEmbeddings(model="text-embedding-3-small")

    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vector_store(chunks: list[Document], provider: str) -> FAISS:
    embeddings = build_embeddings(provider)
    return FAISS.from_documents(chunks, embeddings)


def create_stats(documents: list[Document], chunks: list[Document]) -> DocumentStats:
    file_names = {doc.metadata.get("source", "Unknown") for doc in documents}
    return DocumentStats(
        file_count=len(file_names),
        page_count=len(documents),
        chunk_count=len(chunks),
    )


def format_context(docs: list[Document]) -> str:
    formatted_docs = []
    for doc in docs:
        source = format_source(doc)
        formatted_docs.append(f"Source: {source}\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted_docs)


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a careful document assistant. Answer only from the provided context. "
                "If the context does not contain the answer, say that the documents do not provide enough information.",
            ),
            (
                "human",
                "Question: {input}\n\nContext:\n{context}",
            ),
        ]
    )


def build_rag_chain(model_name: str = "gpt-4o-mini"):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a careful document assistant. Answer only from the provided context. "
                "If the context does not contain the answer, say that the documents do not provide enough information.",
            ),
            (
                "human",
                "Question: {input}\n\nContext:\n{context}",
            ),
        ]
    )
    llm = ChatOpenAI(model=model_name, temperature=0.1)
    return prompt | llm | StrOutputParser()


def answer_with_llm(vector_store: FAISS, question: str, model_name: str) -> tuple[str, list[Document]]:
    docs = vector_store.similarity_search(question, k=4)
    chain = build_rag_chain(model_name)
    answer = chain.invoke({"input": question, "context": format_context(docs)})
    return answer, docs


def answer_from_retrieval(vector_store: FAISS, question: str, k: int = 4) -> tuple[str, list[Document]]:
    docs = vector_store.similarity_search(question, k=k)
    if not docs:
        return "I could not find relevant information in the uploaded documents.", []

    snippets = []
    for doc in docs[:2]:
        text = " ".join(doc.page_content.split())
        snippets.append(text[:700])

    answer = (
        "I found these relevant passages in the documents. Add an OpenAI API key for a generated, "
        "context-aware response:\n\n"
        + "\n\n".join(f"- {snippet}" for snippet in snippets)
    )
    return answer, docs


def format_source(doc: Document) -> str:
    source = doc.metadata.get("source", "Unknown document")
    page = doc.metadata.get("page")
    chunk = doc.metadata.get("chunk")
    details = []
    if page is not None:
        details.append(f"page {page}")
    if chunk is not None:
        details.append(f"chunk {chunk}")
    return f"{source} ({', '.join(details)})" if details else source
