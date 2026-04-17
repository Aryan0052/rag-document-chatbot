from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

from docx import Document as DocxDocument
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "vector_store"
METADATA_PATH = INDEX_DIR / "metadata.json"
CHAT_DB_PATH = BASE_DIR / "chat_history.sqlite3"
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "with",
}
SKILL_KEYWORDS = {
    "python", "sql", "excel", "power bi", "tableau", "machine learning",
    "deep learning", "nlp", "data analysis", "data visualization", "pandas",
    "numpy", "scikit-learn", "streamlit", "fastapi", "flask", "django",
    "react", "javascript", "html", "css", "java", "c++", "git", "github",
    "docker", "aws", "azure", "statistics", "tensorflow", "pytorch",
    "langchain", "faiss", "rag", "llm", "api", "mysql", "postgresql",
}

load_dotenv(BASE_DIR / ".env")


class OfflineHashEmbeddings:
    """Small offline embedding fallback for demos when model downloads are blocked."""

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def __call__(self, text: str) -> list[float]:
        return self.embed_query(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            index = hash(token) % self.dimensions
            vector[index] += 1.0

        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0:
            return vector
        return [value / norm for value in vector]


@dataclass(frozen=True)
class DocumentStats:
    file_count: int
    page_count: int
    chunk_count: int
    embedding_provider: str
    chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True)
class DocumentProfile:
    source: str
    word_count: int
    skills: list[str]
    emails: list[str]
    phones: list[str]
    projects: list[str]
    summary: list[str]


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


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
                doc.page_content = normalize_text(doc.page_content)
                doc.metadata["source"] = file_name
                doc.metadata["file_type"] = suffix.replace(".", "")
                doc.metadata["page"] = doc.metadata.get("page", index)
            documents.extend(loaded_docs)
        finally:
            temp_path.unlink(missing_ok=True)

    return [doc for doc in documents if doc.page_content.strip()]


def load_pdf(path: Path) -> list[Document]:
    docs = PyPDFLoader(str(path)).load()
    for doc in docs:
        if "page" in doc.metadata:
            doc.metadata["page"] = int(doc.metadata["page"]) + 1
    return docs


def load_docx(path: Path) -> list[Document]:
    docx = DocxDocument(path)
    blocks: list[str] = []
    for paragraph in docx.paragraphs:
        text = paragraph.text.strip()
        if text:
            style = paragraph.style.name if paragraph.style else ""
            prefix = "# " if "Heading" in style else ""
            blocks.append(f"{prefix}{text}")

    for table_index, table in enumerate(docx.tables, start=1):
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            blocks.append(f"Table {table_index}\n" + "\n".join(rows))

    text = normalize_text("\n\n".join(blocks))
    return [Document(page_content=text, metadata={"page": 1})] if text else []


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n# ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks, start=1):
        chunk.page_content = normalize_text(chunk.page_content)
        chunk.metadata["chunk"] = index
    return chunks


def build_embeddings(provider: str):
    if provider == "OpenAI":
        if not has_openai_key():
            raise ValueError("OpenAI mode requires OPENAI_API_KEY.")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small")

    return OfflineHashEmbeddings()


def build_vector_store(chunks: list[Document], provider: str) -> FAISS:
    if not chunks:
        raise ValueError("No text could be extracted from the uploaded documents.")
    return FAISS.from_documents(chunks, build_embeddings(provider))


def create_stats(
    documents: list[Document],
    chunks: list[Document],
    embedding_provider: str = "Local",
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> DocumentStats:
    file_names = {doc.metadata.get("source", "Unknown") for doc in documents}
    return DocumentStats(
        file_count=len(file_names),
        page_count=len(documents),
        chunk_count=len(chunks),
        embedding_provider=embedding_provider,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def save_vector_store(vector_store: FAISS, stats: DocumentStats, indexed_files: list[str]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(INDEX_DIR))
    METADATA_PATH.write_text(
        json.dumps({"stats": asdict(stats), "indexed_files": indexed_files}, indent=2),
        encoding="utf-8",
    )


def load_vector_store(provider: str) -> tuple[FAISS, DocumentStats, list[str]]:
    if not INDEX_DIR.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("No saved FAISS index found. Build the knowledge base first.")
    vector_store = FAISS.load_local(
        str(INDEX_DIR),
        build_embeddings(provider),
        allow_dangerous_deserialization=True,
    )
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return vector_store, DocumentStats(**metadata["stats"]), metadata.get("indexed_files", [])


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [token for token in tokens if token not in STOP_WORDS and len(token) > 1]


def lexical_score(question_tokens: list[str], doc: Document) -> float:
    if not question_tokens:
        return 0.0
    counts = Counter(tokenize(doc.page_content))
    return sum(counts[token] for token in question_tokens) / max(len(question_tokens), 1)


def retrieve_documents(
    vector_store: FAISS,
    question: str,
    k: int = 4,
    fetch_k: int = 12,
    use_hybrid: bool = True,
) -> list[Document]:
    docs = vector_store.similarity_search(question, k=max(fetch_k, k))
    if not use_hybrid:
        return docs[:k]

    question_tokens = tokenize(question)
    scored_docs = []
    for rank, doc in enumerate(docs):
        semantic_score = 1 / (rank + 1)
        keyword_score = lexical_score(question_tokens, doc)
        scored_docs.append((semantic_score + keyword_score, doc))
    scored_docs.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored_docs[:k]]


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


def format_context(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(f"Source: {format_source(doc)}\n{doc.page_content}" for doc in docs)


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a careful RAG document assistant. Answer only from the provided context. "
                "Mention source names when helpful. If the context does not contain the answer, "
                "say that the documents do not provide enough information.",
            ),
            (
                "human",
                "Question: {question}\n\nConversation history:\n{history}\n\nContext:\n{context}",
            ),
        ]
    )


def build_chat_chain(provider: str, model_name: str):
    prompt = build_prompt()
    if provider == "OpenAI":
        if not has_openai_key():
            raise ValueError("OpenAI answers require OPENAI_API_KEY.")
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=model_name, temperature=0.1)
    elif provider == "Ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ImportError("Install langchain-ollama to use Ollama mode.") from exc

        llm = ChatOllama(model=model_name, temperature=0.1)
    else:
        raise ValueError(f"Unsupported answer provider: {provider}")
    return prompt | llm | StrOutputParser()


def build_history(messages: list[dict[str, str]], limit: int = 6) -> str:
    recent = messages[-limit:]
    lines = [f"{message.get('role', 'user').title()}: {message.get('content', '')}" for message in recent]
    return "\n".join(lines) if lines else "No previous conversation."


def answer_with_llm(
    vector_store: FAISS,
    question: str,
    answer_provider: str,
    model_name: str | None = None,
    messages: list[dict[str, str]] | None = None,
    k: int = 4,
    fetch_k: int = 12,
    use_hybrid: bool = True,
) -> tuple[str, list[Document]]:
    if answer_provider not in {"OpenAI", "Ollama"}:
        model_name = answer_provider
        answer_provider = "OpenAI"
    model_name = model_name or "gpt-4o-mini"
    docs = retrieve_documents(vector_store, question, k=k, fetch_k=fetch_k, use_hybrid=use_hybrid)
    chain = build_chat_chain(answer_provider, model_name)
    answer = chain.invoke(
        {
            "question": question,
            "context": format_context(docs),
            "history": build_history(messages or []),
        }
    )
    return answer, docs


def extract_relevant_sentences(docs: list[Document], question: str, max_sentences: int = 5) -> list[str]:
    question_tokens = tokenize(question)
    candidates: list[tuple[float, str]] = []
    for doc in docs:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", doc.page_content)
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 30:
                continue
            score = lexical_score(question_tokens, Document(page_content=sentence))
            candidates.append((score, sentence))

    candidates.sort(key=lambda item: item[0], reverse=True)
    best = [sentence for score, sentence in candidates if score > 0][:max_sentences]
    if not best:
        best = [" ".join(doc.page_content.split())[:700] for doc in docs[:2]]
    return best


def answer_from_retrieval(
    vector_store: FAISS,
    question: str,
    k: int = 4,
    fetch_k: int = 12,
    use_hybrid: bool = True,
) -> tuple[str, list[Document]]:
    docs = retrieve_documents(vector_store, question, k=k, fetch_k=fetch_k, use_hybrid=use_hybrid)
    if not docs:
        return "I could not find relevant information in the uploaded documents.", []

    sentences = extract_relevant_sentences(docs, question)
    answer = "Here are the most relevant findings from your documents:\n\n" + "\n".join(
        f"- {sentence}" for sentence in sentences
    )
    return answer, docs


def make_source_payload(docs: list[Document]) -> list[dict[str, str]]:
    payload = []
    seen = set()
    for doc in docs:
        title = format_source(doc)
        if title in seen:
            continue
        seen.add(title)
        preview = " ".join(doc.page_content.split())[:450]
        payload.append({"title": title, "preview": preview})
    return payload


def get_indexed_documents(vector_store: FAISS) -> list[Document]:
    docstore = getattr(vector_store, "docstore", None)
    raw_docs = getattr(docstore, "_dict", {})
    return list(raw_docs.values())


def group_documents_by_source(docs: list[Document]) -> dict[str, list[Document]]:
    grouped: dict[str, list[Document]] = {}
    for doc in docs:
        source = doc.metadata.get("source", "Unknown document")
        grouped.setdefault(source, []).append(doc)
    return grouped


def combine_document_text(docs: list[Document]) -> str:
    return normalize_text("\n\n".join(doc.page_content for doc in docs))


def extract_emails(text: str) -> list[str]:
    return sorted(set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)))


def extract_phones(text: str) -> list[str]:
    matches = re.findall(r"(?:\+?\d[\d\s().-]{7,}\d)", text)
    return sorted({re.sub(r"\s+", " ", match).strip() for match in matches})[:5]


def extract_skills(text: str) -> list[str]:
    lowered = text.lower()
    skills = [skill for skill in SKILL_KEYWORDS if skill in lowered]
    return sorted(skills)


def extract_project_lines(text: str, limit: int = 6) -> list[str]:
    lines = [line.strip(" -•\t") for line in re.split(r"\n+|(?<=[.!?])\s+", text)]
    project_lines = []
    markers = ("project", "built", "developed", "created", "implemented", "designed")
    for line in lines:
        if 35 <= len(line) <= 240 and any(marker in line.lower() for marker in markers):
            project_lines.append(line)
    return project_lines[:limit]


def summarize_text_extractive(text: str, focus: str = "summary", max_sentences: int = 5) -> list[str]:
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+|\n+", text) if len(sentence.strip()) > 35]
    if not sentences:
        return [text[:500]] if text else []

    focus_tokens = tokenize(focus)
    scored = []
    global_counts = Counter(tokenize(text))
    for index, sentence in enumerate(sentences):
        sentence_tokens = tokenize(sentence)
        keyword_score = sum(global_counts[token] for token in sentence_tokens[:40])
        focus_score = lexical_score(focus_tokens, Document(page_content=sentence)) if focus_tokens else 0
        position_bonus = 1.0 if index < 5 else 0.0
        scored.append((keyword_score + focus_score + position_bonus, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [sentence for _, sentence in scored[:max_sentences]]


def build_document_profiles(vector_store: FAISS) -> list[DocumentProfile]:
    docs = get_indexed_documents(vector_store)
    profiles = []
    for source, source_docs in group_documents_by_source(docs).items():
        text = combine_document_text(source_docs)
        profiles.append(
            DocumentProfile(
                source=source,
                word_count=len(tokenize(text)),
                skills=extract_skills(text),
                emails=extract_emails(text),
                phones=extract_phones(text),
                projects=extract_project_lines(text),
                summary=summarize_text_extractive(text, focus="skills projects education experience achievements"),
            )
        )
    return profiles


def compare_document_profiles(profiles: list[DocumentProfile]) -> str:
    if len(profiles) < 2:
        return "Upload and build at least two documents to compare them."

    lines = ["# Document Comparison"]
    all_skills = {profile.source: set(profile.skills) for profile in profiles}
    shared_skills = set.intersection(*all_skills.values()) if all_skills else set()

    lines.append("\n## Shared Skills")
    lines.append(", ".join(sorted(shared_skills)) if shared_skills else "No shared skills found from the configured skill list.")

    for profile in profiles:
        other_skills = set().union(*(skills for source, skills in all_skills.items() if source != profile.source))
        unique_skills = sorted(set(profile.skills) - other_skills)
        lines.append(f"\n## {profile.source}")
        lines.append(f"- Words indexed: {profile.word_count}")
        lines.append(f"- Skills: {', '.join(profile.skills) if profile.skills else 'No known skills detected'}")
        lines.append(f"- Unique skills: {', '.join(unique_skills) if unique_skills else 'None detected'}")
        if profile.projects:
            lines.append("- Projects:")
            lines.extend(f"  - {project}" for project in profile.projects[:4])
    return "\n".join(lines)


def match_job_description(job_description: str, profiles: list[DocumentProfile]) -> list[dict[str, object]]:
    jd_skills = set(extract_skills(job_description))
    jd_tokens = set(tokenize(job_description))
    results = []
    for profile in profiles:
        profile_skills = set(profile.skills)
        matched_skills = sorted(profile_skills & jd_skills)
        missing_skills = sorted(jd_skills - profile_skills)
        profile_text_tokens = set(tokenize(" ".join(profile.summary + profile.projects + profile.skills)))
        token_overlap = len(jd_tokens & profile_text_tokens) / max(len(jd_tokens), 1)
        skill_score = len(matched_skills) / max(len(jd_skills), 1)
        score = round((skill_score * 0.7 + token_overlap * 0.3) * 100, 1)
        results.append(
            {
                "source": profile.source,
                "score": score,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "recommendation": "Strong match" if score >= 70 else "Moderate match" if score >= 40 else "Needs improvement",
            }
        )
    return sorted(results, key=lambda item: item["score"], reverse=True)


def init_chat_db() -> bool:
    try:
        with sqlite3.connect(CHAT_DB_PATH) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    indexed_files TEXT NOT NULL,
                    message_count INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES chat_sessions(id)
                )
                """
            )
        return True
    except sqlite3.Error:
        return False


def save_chat_session(messages: list[dict[str, object]], indexed_files: list[str]) -> int:
    if not init_chat_db():
        raise RuntimeError("Chat history database is not writable on this machine.")
    with sqlite3.connect(CHAT_DB_PATH) as conn:
        cursor = conn.execute(
            "INSERT INTO chat_sessions (created_at, indexed_files, message_count) VALUES (?, ?, ?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(indexed_files), len(messages)),
        )
        session_id = int(cursor.lastrowid)
        for message in messages:
            conn.execute(
                "INSERT INTO chat_messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
                (
                    session_id,
                    str(message.get("role", "")),
                    str(message.get("content", "")),
                    json.dumps(message.get("sources", [])),
                ),
            )
    return session_id


def list_chat_sessions(limit: int = 10) -> list[dict[str, object]]:
    if not init_chat_db():
        return []
    with sqlite3.connect(CHAT_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, created_at, indexed_files, message_count FROM chat_sessions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "id": row[0],
            "created_at": row[1],
            "indexed_files": json.loads(row[2]),
            "message_count": row[3],
        }
        for row in rows
    ]


def build_analysis_report(
    profiles: list[DocumentProfile],
    comparison: str,
    job_matches: list[dict[str, object]] | None = None,
) -> str:
    lines = ["# RAG Document Intelligence Report", ""]
    lines.append("## Document Profiles")
    for profile in profiles:
        lines.append(f"\n### {profile.source}")
        lines.append(f"- Word count: {profile.word_count}")
        lines.append(f"- Skills: {', '.join(profile.skills) if profile.skills else 'None detected'}")
        lines.append(f"- Emails: {', '.join(profile.emails) if profile.emails else 'None detected'}")
        if profile.projects:
            lines.append("- Projects:")
            lines.extend(f"  - {project}" for project in profile.projects)
        lines.append("- Summary:")
        lines.extend(f"  - {sentence}" for sentence in profile.summary)

    lines.append("\n## Comparison")
    lines.append(comparison)

    if job_matches:
        lines.append("\n## Job Description Match")
        for match in job_matches:
            lines.append(f"\n### {match['source']}")
            lines.append(f"- Score: {match['score']}%")
            lines.append(f"- Recommendation: {match['recommendation']}")
            lines.append(f"- Matched skills: {', '.join(match['matched_skills']) if match['matched_skills'] else 'None'}")
            lines.append(f"- Missing skills: {', '.join(match['missing_skills']) if match['missing_skills'] else 'None'}")

    return "\n".join(lines)


def export_chat(messages: list[dict[str, str]], fmt: str) -> str:
    if fmt == "text":
        return "\n\n".join(f"{message['role'].upper()}: {message['content']}" for message in messages)

    lines = ["# RAG Document Chat Export"]
    for message in messages:
        lines.append(f"\n## {message['role'].title()}\n")
        lines.append(message["content"])
        sources = message.get("sources", [])
        if sources:
            lines.append("\nSources:")
            for source in sources:
                lines.append(f"- {source['title']}")
    return "\n".join(lines)
