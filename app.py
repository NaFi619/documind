import re

import streamlit as st

from src.document_processor import process_pdfs
from src.embeddings import embed_texts
from src.rag_pipeline import answer_question
from src.vector_store import VectorStore

st.set_page_config(page_title="DocuMind", page_icon="📄")

state = st.session_state
state.setdefault("store", None)
state.setdefault("names", [])
state.setdefault("messages", [])
state.setdefault("uploader", 0)


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        for source in message.get("sources", []):
            st.caption(source)


with st.sidebar:
    st.title("📄 DocuMind")
    st.caption("Your documents. Your knowledge. Your AI assistant.")
    files = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True,
        key=f"files{state.uploader}",
    )
    if st.button("Index documents", type="primary", disabled=not files):
        try:
            with st.spinner("Indexing..."):
                chunks, warnings = process_pdfs(
                    [(f.name, f.getvalue()) for f in files]
                )
                for warning in warnings:
                    st.warning(warning)
                if chunks:
                    store = VectorStore()
                    store.add(embed_texts([c.text for c in chunks]), chunks)
                    state.store = store
                    state.names = sorted({c.source for c in chunks})
                    state.messages = []
                else:
                    st.error("No readable text found.")
        except Exception as error:
            st.error(f"Indexing failed: {error}")

    if state.store:
        st.success(
            f"{len(state.names)} document(s), "
            f"{len(state.store.chunks)} chunks indexed"
        )
        for name in state.names:
            st.text(name)

    if st.button("Reset"):
        state.store, state.names, state.messages = None, [], []
        state.uploader += 1
        st.rerun()

st.header("Ask your documents")

if not state.store:
    st.info("Upload PDFs and click 'Index documents' to begin.")

for message in state.messages:
    show(message)

question = st.chat_input("Ask a question", disabled=not state.store)
if question:
    previous = next(
        (m["text"] for m in reversed(state.messages) if m["role"] == "user"),
        "",
    )
    state.messages.append({"role": "user", "text": question})
    show(state.messages[-1])

    with st.spinner("Searching and answering..."):
        try:
            answer, chunks = answer_question(question, state.store, previous)
        except Exception as error:
            answer, chunks = f"Something went wrong: {error}", []

    # List only the sources the answer actually cites, e.g. [1] or [1, 3]
    cited = {
        int(n)
        for group in re.findall(r"\[([\d,\s]+)\]", answer)
        for n in re.findall(r"\d+", group)
    }
    sources = [
        f"[{n}] {c.source}, page {c.page}"
        for n, c in enumerate(chunks, start=1)
        if n in cited
    ]
    state.messages.append(
        {"role": "assistant", "text": answer, "sources": sources}
    )
    show(state.messages[-1])
