from __future__ import annotations

import streamlit as st

from rag_core import (
    answer_from_retrieval,
    answer_with_llm,
    build_vector_store,
    create_stats,
    format_source,
    has_openai_key,
    load_uploaded_documents,
    split_documents,
)


st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="RAG",
    layout="wide",
)


def initialize_state() -> None:
    defaults = {
        "vector_store": None,
        "messages": [],
        "stats": None,
        "indexed_files": [],
        "provider": "Local",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources", [])
            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"- **{source['title']}**")
                        st.caption(source["preview"])


def source_payload(docs) -> list[dict[str, str]]:
    payload = []
    seen = set()
    for doc in docs:
        title = format_source(doc)
        if title in seen:
            continue
        seen.add(title)
        preview = " ".join(doc.page_content.split())[:350]
        payload.append({"title": title, "preview": preview})
    return payload


initialize_state()

st.title("RAG-Based Document Chatbot")
st.caption("Upload PDFs or DOCX files, build a FAISS index, and ask questions grounded in your documents.")

with st.sidebar:
    st.header("Document Index")
    provider_options = ["Local"]
    if has_openai_key():
        provider_options.insert(0, "OpenAI")

    provider = st.radio(
        "Embedding provider",
        provider_options,
        help="OpenAI gives strong semantic retrieval. Local mode uses sentence-transformers.",
    )

    model_name = st.selectbox(
        "Chat model",
        ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        disabled=provider != "OpenAI",
    )

    chunk_size = st.slider("Chunk size", min_value=500, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", min_value=50, max_value=400, value=150, step=50)

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )

    if st.button("Build Knowledge Base", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload at least one PDF or DOCX file.")
        else:
            with st.spinner("Reading, chunking, and indexing documents..."):
                try:
                    documents = load_uploaded_documents(uploaded_files)
                    chunks = split_documents(documents, chunk_size, chunk_overlap)
                    vector_store = build_vector_store(chunks, provider)
                    st.session_state.vector_store = vector_store
                    st.session_state.stats = create_stats(documents, chunks)
                    st.session_state.indexed_files = [file.name for file in uploaded_files]
                    st.session_state.provider = provider
                    st.session_state.messages = []
                    st.success("Knowledge base is ready.")
                except Exception as exc:
                    st.error(f"Could not build the knowledge base: {exc}")

    if st.session_state.stats:
        stats = st.session_state.stats
        st.divider()
        st.metric("Files", stats.file_count)
        st.metric("Pages / Sections", stats.page_count)
        st.metric("Chunks", stats.chunk_count)
        st.write("Indexed files")
        for file_name in st.session_state.indexed_files:
            st.caption(file_name)

    if not has_openai_key():
        st.info("No OpenAI key found. Local retrieval mode is available; generated LLM answers require `OPENAI_API_KEY`.")

left, right = st.columns([0.64, 0.36], gap="large")

with left:
    st.subheader("Chat")
    if st.session_state.vector_store is None:
        st.info("Upload documents and build the knowledge base to begin.")

    render_chat_history()

    question = st.chat_input("Ask a question about your documents")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your documents..."):
                if st.session_state.vector_store is None:
                    answer = "Please upload documents and build the knowledge base first."
                    docs = []
                elif st.session_state.provider == "OpenAI":
                    try:
                        answer, docs = answer_with_llm(st.session_state.vector_store, question, model_name)
                    except Exception as exc:
                        answer = f"I could not generate an LLM answer: {exc}"
                        docs = []
                else:
                    answer, docs = answer_from_retrieval(st.session_state.vector_store, question)

            st.markdown(answer)
            sources = source_payload(docs)
            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"- **{source['title']}**")
                        st.caption(source["preview"])

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

with right:
    st.subheader("Try Questions")
    st.write("Use questions like:")
    st.markdown(
        """
- What is this document mainly about?
- Summarize the key points.
- What decisions, dates, or requirements are mentioned?
- Which section supports this answer?
- What are the risks or action items?
"""
    )

    st.subheader("Retrieval Settings")
    st.write(
        "The app chunks uploaded documents, embeds each chunk, stores them in FAISS, and retrieves the closest matches for each query."
    )
