from __future__ import annotations

import streamlit as st

from rag_core import (
    answer_from_retrieval,
    answer_with_llm,
    build_analysis_report,
    build_document_profiles,
    build_vector_store,
    compare_document_profiles,
    create_stats,
    export_chat,
    has_openai_key,
    list_chat_sessions,
    load_uploaded_documents,
    load_vector_store,
    make_source_payload,
    match_job_description,
    save_vector_store,
    save_chat_session,
    split_documents,
)


st.set_page_config(page_title="RAG Document Chatbot", page_icon="RAG", layout="wide")


def initialize_state() -> None:
    defaults = {
        "vector_store": None,
        "messages": [],
        "stats": None,
        "indexed_files": [],
        "embedding_provider": "Local",
        "profiles": [],
        "job_matches": [],
        "last_report": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_chat() -> None:
    st.session_state.messages = []


def reset_index() -> None:
    st.session_state.vector_store = None
    st.session_state.stats = None
    st.session_state.indexed_files = []
    st.session_state.messages = []
    st.session_state.profiles = []
    st.session_state.job_matches = []
    st.session_state.last_report = ""


def render_sources(sources: list[dict[str, str]]) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            st.markdown(f"- **{source['title']}**")
            st.caption(source["preview"])


def render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            render_sources(message.get("sources", []))


def build_answer(
    question: str,
    answer_provider: str,
    model_name: str,
    k: int,
    fetch_k: int,
    use_hybrid: bool,
) -> tuple[str, list[dict[str, str]]]:
    vector_store = st.session_state.vector_store
    if vector_store is None:
        return "Upload documents and build or load a knowledge base first.", []

    if answer_provider == "Extractive":
        answer, docs = answer_from_retrieval(vector_store, question, k, fetch_k, use_hybrid)
    else:
        answer, docs = answer_with_llm(
            vector_store,
            question,
            answer_provider,
            model_name,
            st.session_state.messages,
            k,
            fetch_k,
            use_hybrid,
        )
    return answer, make_source_payload(docs)


initialize_state()

st.title("RAG-Based Document Chatbot")
st.caption("Ask questions across PDF and DOCX documents with FAISS retrieval, citations, and exportable chat history.")

with st.sidebar:
    st.header("Knowledge Base")

    embedding_options = ["Local"]
    if has_openai_key():
        embedding_options.insert(0, "OpenAI")

    embedding_provider = st.radio(
        "Embedding provider",
        embedding_options,
        help="Use OpenAI embeddings when an API key is configured. Local uses sentence-transformers.",
    )

    answer_options = ["Extractive"]
    if has_openai_key():
        answer_options.insert(0, "OpenAI")
    answer_options.append("Ollama")
    answer_provider = st.selectbox("Answer mode", answer_options)

    model_choices = {
        "OpenAI": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        "Ollama": ["llama3.1", "mistral", "phi3", "gemma2"],
        "Extractive": ["No LLM"],
    }
    model_name = st.selectbox("Model", model_choices[answer_provider])

    st.divider()
    uploaded_files = st.file_uploader("Upload documents", type=["pdf", "docx"], accept_multiple_files=True)
    chunk_size = st.slider("Chunk size", min_value=500, max_value=2200, value=1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", min_value=50, max_value=500, value=150, step=50)

    build_col, load_col = st.columns(2)
    with build_col:
        build_clicked = st.button("Build", type="primary", use_container_width=True)
    with load_col:
        load_clicked = st.button("Load Saved", use_container_width=True)

    if build_clicked:
        if not uploaded_files:
            st.warning("Upload at least one PDF or DOCX file.")
        else:
            with st.spinner("Reading, chunking, embedding, and saving documents..."):
                try:
                    documents = load_uploaded_documents(uploaded_files)
                    chunks = split_documents(documents, chunk_size, chunk_overlap)
                    vector_store = build_vector_store(chunks, embedding_provider)
                    stats = create_stats(documents, chunks, embedding_provider, chunk_size, chunk_overlap)
                    indexed_files = [file.name for file in uploaded_files]
                    save_vector_store(vector_store, stats, indexed_files)
                    profiles = build_document_profiles(vector_store)

                    st.session_state.vector_store = vector_store
                    st.session_state.stats = stats
                    st.session_state.indexed_files = indexed_files
                    st.session_state.embedding_provider = embedding_provider
                    st.session_state.profiles = profiles
                    st.session_state.job_matches = []
                    st.session_state.messages = []
                    st.success("Knowledge base is ready and saved.")
                except Exception as exc:
                    st.error(f"Could not build the knowledge base: {exc}")

    if load_clicked:
        with st.spinner("Loading saved FAISS index..."):
            try:
                vector_store, stats, indexed_files = load_vector_store(embedding_provider)
                st.session_state.vector_store = vector_store
                st.session_state.stats = stats
                st.session_state.indexed_files = indexed_files
                st.session_state.embedding_provider = embedding_provider
                st.session_state.profiles = build_document_profiles(vector_store)
                st.session_state.job_matches = []
                st.success("Saved knowledge base loaded.")
            except Exception as exc:
                st.error(f"Could not load saved index: {exc}")

    st.divider()
    k = st.slider("Returned sources", min_value=2, max_value=8, value=4)
    fetch_k = st.slider("Candidate chunks", min_value=6, max_value=24, value=12)
    use_hybrid = st.toggle("Hybrid semantic + keyword reranking", value=True)

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.button("Reset Chat", on_click=reset_chat, use_container_width=True)
    with col_b:
        st.button("Clear Index", on_click=reset_index, use_container_width=True)

    if st.session_state.stats:
        stats = st.session_state.stats
        st.divider()
        st.metric("Files", stats.file_count)
        st.metric("Pages / Sections", stats.page_count)
        st.metric("Chunks", stats.chunk_count)
        st.caption(f"Embeddings: {stats.embedding_provider}")
        st.caption(f"Chunking: {stats.chunk_size} / {stats.chunk_overlap}")

main_col, side_col = st.columns([0.66, 0.34], gap="large")

with main_col:
    chat_tab, insights_tab, compare_tab, jd_tab, history_tab = st.tabs(
        ["Chat", "Insights", "Compare", "JD Match", "History"]
    )

    with chat_tab:
        st.subheader("Chat")
        if st.session_state.vector_store is None:
            st.info("Upload documents and click Build, or load a saved FAISS index.")

        render_chat_history()

        question = st.chat_input("Ask a question about your documents")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving context and preparing an answer..."):
                    try:
                        answer, sources = build_answer(question, answer_provider, model_name, k, fetch_k, use_hybrid)
                    except Exception as exc:
                        answer = f"I could not answer that yet: {exc}"
                        sources = []

                st.markdown(answer)
                render_sources(sources)

            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

        if st.session_state.messages:
            if st.button("Save Chat Session", use_container_width=True):
                session_id = save_chat_session(st.session_state.messages, st.session_state.indexed_files)
                st.success(f"Saved chat session #{session_id}.")

    with insights_tab:
        st.subheader("Document Insights")
        profiles = st.session_state.profiles
        if not profiles:
            st.info("Build or load a knowledge base to generate document insights.")
        for profile in profiles:
            with st.expander(profile.source, expanded=True):
                metric_a, metric_b, metric_c = st.columns(3)
                metric_a.metric("Words", profile.word_count)
                metric_b.metric("Skills", len(profile.skills))
                metric_c.metric("Projects", len(profile.projects))
                st.markdown("**Detected skills**")
                st.write(", ".join(profile.skills) if profile.skills else "No known skills detected.")
                if profile.emails or profile.phones:
                    st.markdown("**Contact signals**")
                    st.write(", ".join(profile.emails + profile.phones))
                st.markdown("**Summary**")
                for sentence in profile.summary:
                    st.markdown(f"- {sentence}")
                if profile.projects:
                    st.markdown("**Project-like lines**")
                    for project in profile.projects:
                        st.markdown(f"- {project}")

    with compare_tab:
        st.subheader("Document Comparison")
        comparison = compare_document_profiles(st.session_state.profiles)
        st.markdown(comparison)
        if st.session_state.profiles:
            st.download_button(
                "Download Comparison",
                comparison,
                file_name="document_comparison.md",
                mime="text/markdown",
                use_container_width=True,
            )

    with jd_tab:
        st.subheader("Job Description Matcher")
        job_description = st.text_area(
            "Paste a job description",
            height=220,
            placeholder="Paste the role requirements here to score uploaded resumes/documents.",
        )
        if st.button("Match Documents To Job", type="primary", use_container_width=True):
            if not st.session_state.profiles:
                st.warning("Build or load documents first.")
            elif not job_description.strip():
                st.warning("Paste a job description first.")
            else:
                st.session_state.job_matches = match_job_description(job_description, st.session_state.profiles)

        for match in st.session_state.job_matches:
            st.markdown(f"### {match['source']}")
            st.progress(float(match["score"]) / 100)
            st.write(f"**Score:** {match['score']}%")
            st.write(f"**Recommendation:** {match['recommendation']}")
            st.write(f"**Matched skills:** {', '.join(match['matched_skills']) if match['matched_skills'] else 'None'}")
            st.write(f"**Missing skills:** {', '.join(match['missing_skills']) if match['missing_skills'] else 'None'}")

    with history_tab:
        st.subheader("Saved Chat History")
        sessions = list_chat_sessions()
        if not sessions:
            st.info("No saved chat sessions yet.")
        for session in sessions:
            with st.expander(f"Session #{session['id']} - {session['created_at']}"):
                st.write(f"Messages: {session['message_count']}")
                st.write("Files: " + (", ".join(session["indexed_files"]) if session["indexed_files"] else "None"))

with side_col:
    st.subheader("Document Status")
    if st.session_state.indexed_files:
        for file_name in st.session_state.indexed_files:
            st.markdown(f"- {file_name}")
    else:
        st.write("No documents indexed yet.")

    st.subheader("Quick Questions")
    st.markdown(
        """
- What is this document mainly about?
- Summarize the key points.
- What dates, requirements, or risks are mentioned?
- Which source supports the answer?
- What action items should I track?
"""
    )

    st.subheader("Export")
    if st.session_state.messages:
        st.download_button(
            "Download Markdown",
            export_chat(st.session_state.messages, "markdown"),
            file_name="rag_chat_export.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            "Download Text",
            export_chat(st.session_state.messages, "text"),
            file_name="rag_chat_export.txt",
            mime="text/plain",
            use_container_width=True,
        )
    else:
        st.caption("Start a chat to enable exports.")

    if st.session_state.profiles:
        comparison = compare_document_profiles(st.session_state.profiles)
        report = build_analysis_report(st.session_state.profiles, comparison, st.session_state.job_matches)
        st.download_button(
            "Download Analysis Report",
            report,
            file_name="document_intelligence_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
