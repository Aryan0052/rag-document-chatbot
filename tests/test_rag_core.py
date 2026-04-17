from langchain_core.documents import Document

from rag_core import (
    build_history,
    DocumentProfile,
    compare_document_profiles,
    extract_relevant_sentences,
    extract_skills,
    format_source,
    match_job_description,
    normalize_text,
    split_documents,
    tokenize,
)


def test_normalize_text_removes_extra_spacing():
    assert normalize_text("Hello   world\n\n\nagain") == "Hello world\n\nagain"


def test_tokenize_removes_stop_words():
    assert "document" in tokenize("What is the document about?")
    assert "what" not in tokenize("What is the document about?")


def test_split_documents_preserves_metadata():
    docs = [Document(page_content="alpha beta gamma " * 80, metadata={"source": "demo.pdf", "page": 2})]
    chunks = split_documents(docs, chunk_size=120, chunk_overlap=20)
    assert chunks
    assert chunks[0].metadata["source"] == "demo.pdf"
    assert "chunk" in chunks[0].metadata


def test_format_source_includes_page_and_chunk():
    doc = Document(page_content="text", metadata={"source": "demo.pdf", "page": 3, "chunk": 7})
    assert format_source(doc) == "demo.pdf (page 3, chunk 7)"


def test_extractive_answer_prefers_matching_sentence():
    docs = [
        Document(
            page_content=(
                "The budget is approved for the analytics project. "
                "The deployment risk is missing API credentials."
            )
        )
    ]
    sentences = extract_relevant_sentences(docs, "What deployment risk is mentioned?")
    assert "deployment risk" in sentences[0].lower()


def test_build_history_limits_messages():
    messages = [{"role": "user", "content": str(index)} for index in range(8)]
    history = build_history(messages, limit=3)
    assert "User: 5" in history
    assert "User: 4" not in history


def test_extract_skills_detects_known_terms():
    skills = extract_skills("Built a Python Streamlit dashboard with SQL and Power BI.")
    assert "python" in skills
    assert "streamlit" in skills
    assert "sql" in skills


def test_compare_document_profiles_finds_shared_skills():
    profiles = [
        DocumentProfile("a.pdf", 100, ["python", "sql"], [], [], ["Built dashboard"], ["Summary"]),
        DocumentProfile("b.pdf", 120, ["python", "power bi"], [], [], ["Built report"], ["Summary"]),
    ]
    comparison = compare_document_profiles(profiles)
    assert "python" in comparison
    assert "Unique skills" in comparison


def test_job_match_scores_best_candidate_first():
    profiles = [
        DocumentProfile("a.pdf", 100, ["python", "sql", "streamlit"], [], [], ["Built app"], ["Python app"]),
        DocumentProfile("b.pdf", 120, ["excel"], [], [], ["Made sheet"], ["Excel report"]),
    ]
    matches = match_job_description("Need Python SQL Streamlit developer", profiles)
    assert matches[0]["source"] == "a.pdf"
    assert matches[0]["score"] > matches[1]["score"]
