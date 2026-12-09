from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import APIError, IntelliDocClient  # noqa: E402

st.set_page_config(page_title="IntelliDoc AI", page_icon="📚", layout="wide")

st.markdown(
    """
    <style>
      .block-container {max-width: 1180px; padding-top: 2.3rem;}
      [data-testid="stSidebar"] {border-right: 1px solid rgba(120,130,150,.18);}
      .hero {padding: 1.45rem 1.7rem; border: 1px solid rgba(120,130,150,.22);
             border-radius: 18px; background: linear-gradient(125deg, rgba(78,111,210,.13), rgba(20,165,145,.07));}
      .hero h1 {margin: 0; letter-spacing: -.035em;}
      .hero p {margin: .45rem 0 0; opacity: .78; font-size: 1.02rem;}
      .source-card {padding: .65rem .85rem; margin: .35rem 0; border-left: 3px solid #6183df;
                     border-radius: 5px; background: rgba(110,130,170,.08);}
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "catalog_refresh" not in st.session_state:
    st.session_state.catalog_refresh = 0

client = IntelliDocClient()
backend_error: str | None = None
health: dict = {}
catalog: dict = {"documents": [], "total": 0}
try:
    health = client.health()
    catalog = client.list_documents()
except APIError as exc:
    backend_error = str(exc)

with st.sidebar:
    st.markdown("### 📚 IntelliDoc AI")
    st.caption("Your documents, ready for grounded research.")
    st.divider()
    st.markdown("**Backend connection**")
    if backend_error is None:
        st.success("API connected", icon="✅")
        st.caption(f"{health.get('indexed_chunks', 0)} indexed passages")
    else:
        st.error(backend_error, icon="🔌")
    st.divider()
    st.caption("Answers use retrieved document passages and include page citations.")

st.markdown(
    '<div class="hero"><h1>Ask your documents.</h1>'
    '<p>Upload PDFs, explore your library, and get answers grounded in the source.</p></div>',
    unsafe_allow_html=True,
)
st.write("")

upload_tab, library_tab, research_tab = st.tabs(["⬆️  Upload", "🗂️  Library", "💬  Research"])

with upload_tab:
    st.subheader("Add a PDF")
    st.write("Your file is processed locally by the IntelliDoc API and indexed for search.")
    upload = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)
    if upload is not None:
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.caption(f"**{upload.name}** · {upload.size / 1024:.0f} KB")
        if right.button("Index PDF", type="primary", use_container_width=True):
            try:
                with st.status("Reading and indexing your document…", expanded=True) as status:
                    status.write("Extracting pages, creating passages, and saving search vectors.")
                    result = client.upload(upload.name, upload.getvalue())
                    status.update(label="Document ready", state="complete", expanded=False)
                record = result["document"]
                if result.get("duplicate"):
                    st.info(f"{record['original_filename']} is already in your library.")
                else:
                    st.success(
                        f"Added **{record['original_filename']}** · {record['page_count']} pages · "
                        f"{result['chunks_indexed']} searchable passages."
                    )
                if result.get("warning"):
                    st.warning(result["warning"])
                st.session_state.catalog_refresh += 1
                catalog = client.list_documents()
            except (APIError, KeyError) as exc:
                st.error(str(exc))

with library_tab:
    title_col, refresh_col = st.columns([5, 1], vertical_alignment="center")
    title_col.subheader("Your library")
    refresh_col.button("↻ Refresh", key="refresh_library", use_container_width=True,
                        on_click=lambda: st.session_state.update(catalog_refresh=st.session_state.catalog_refresh + 1))
    documents = catalog.get("documents", [])
    if backend_error:
        st.error(backend_error)
    elif not documents:
        st.info("Your library is empty. Upload a PDF to get started.")
    else:
        st.caption(f"{catalog.get('total', len(documents))} document(s)")
        for document in documents:
            with st.container(border=True):
                name_col, meta_col, action_col = st.columns([4, 2, 1], vertical_alignment="center")
                name_col.markdown(f"**📄 {document['original_filename']}**")
                meta_col.caption(f"{document['page_count']} pages · added {document['uploaded_at'][:10]}")
                if action_col.button("Delete", key=f"delete_{document['document_id']}"):
                    try:
                        deleted = client.delete_document(document["document_id"])
                        st.success(f"Document removed ({deleted['deleted_chunks']} passages deleted).")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))

with research_tab:
    documents = catalog.get("documents", [])
    labels = {"All documents": None}
    for doc in documents:
        label = f"{doc['original_filename']} · {doc['page_count']} pages · {doc['document_id'][:8]}"
        labels[label] = doc["document_id"]
    selection = st.selectbox("Search scope", list(labels), help="Limit retrieval to one document, or search your full library.")
    if backend_error:
        st.info("Connect the API to start a research session.")
    elif not documents:
        st.info("Upload a PDF before asking a document question.")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander(f"Sources ({len(message['sources'])})"):
                    for source in message["sources"]:
                        st.markdown(
                            f'<div class="source-card">📄 <b>{source["filename"]}</b> · page {source["page_number"]}</div>',
                            unsafe_allow_html=True,
                        )
            if message.get("abstained"):
                st.caption("No sufficiently relevant passages were found in the selected scope.")
    prompt = st.chat_input("Ask a question about your documents…", disabled=not documents)
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your documents and drafting a cited answer…"):
                    result = client.ask(prompt, labels[selection])
                st.markdown(result["answer"])
                if result.get("sources"):
                    with st.expander(f"Sources ({len(result['sources'])})", expanded=True):
                        for source in result["sources"]:
                            st.markdown(
                                f'<div class="source-card">📄 <b>{source["filename"]}</b> · page {source["page_number"]}</div>',
                                unsafe_allow_html=True,
                            )
                if result.get("abstained"):
                    st.caption("No sufficiently relevant passages were found in the selected scope.")
                st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                                  "sources": result.get("sources", []),
                                                  "abstained": result.get("abstained", False)})
            except (APIError, KeyError) as exc:
                error = str(exc)
                st.error(error)
                st.session_state.messages.append({"role": "assistant", "content": error})
